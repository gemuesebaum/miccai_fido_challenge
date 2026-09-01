"""Build the final object graph from one portable ``model_1.pth`` bundle."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from fido_pipeline.benchmarking import RecipeRegistry
from fido_pipeline.training.models import (
    FundusConvNeXtUNet, FundusHighResolutionConvNeXtUNet,
    FundusNNUNetV2, FundusNNUNetV2ClassRefine, FundusNNUNetV2VesselRest,
    OCTEnfaceConvNeXtUNet,
)
from fido_pipeline.training.datasets import oct_projection_specs_from_names

from .pipeline import FidoRegistrationPipeline
from .preprocessing import FundusPreprocessor, OCTProjectionPreprocessor
from .providers import SemanticMaskProvider, TorchSegmentationPredictor


DEFAULT_CLASSES = ("vessels", "ilm", "forceps", "endoilluminator", "cannula")


class SubmissionPipelineFactory:
    """Load all neural models once and compose the production pipeline."""

    ARCHITECTURES = {
        "fundus_standard": FundusConvNeXtUNet,
        "fundus_high_resolution": FundusHighResolutionConvNeXtUNet,
        "fundus_nnunet_v2": FundusNNUNetV2,
        "fundus_nnunet_v2_vessel_rest": FundusNNUNetV2VesselRest,
        "fundus_nnunet_v2_class_refine": FundusNNUNetV2ClassRefine,
        "oct_legacy_square": OCTEnfaceConvNeXtUNet,
        "oct_high_resolution": FundusHighResolutionConvNeXtUNet,
        "oct_nnunet_v2": FundusNNUNetV2,
    }

    def __init__(self, *, roma_repository: str | Path, device: str = "auto") -> None:
        self.roma_repository = Path(roma_repository)
        self.device = device

    def from_path(self, model_path: str | Path) -> FidoRegistrationPipeline:
        bundle = torch.load(model_path, map_location="cpu", weights_only=False)
        return self.from_bundle(bundle)

    def from_bundle(self, bundle: dict) -> FidoRegistrationPipeline:
        if int(bundle.get("schema_version", 0)) != 1:
            raise ValueError("unsupported submission model bundle schema")
        configuration = dict(bundle.get("configuration", {}))
        output_classes = tuple(configuration.get("output_class_names", DEFAULT_CLASSES))
        fundus = self._provider(
            bundle["fundus_models"], preprocessor=FundusPreprocessor(),
            output_classes=output_classes,
            output_shape=tuple(configuration.get("fundus_mask_shape", (1024, 1024))),
            class_mapping=configuration.get("fundus_class_mapping"),
            source_to_mask=None,
            tta=configuration.get("fundus_tta", "none"),
        )
        oct_shape = tuple(configuration.get("oct_mask_shape", (512, 512)))
        oct_models = bundle["oct_models"]
        channel_names = oct_models[0].get("input_channel_names")
        oct_preprocessor = OCTProjectionPreprocessor(
            None if not channel_names else oct_projection_specs_from_names(channel_names)
        )
        oct_provider = self._provider(
            oct_models, preprocessor=oct_preprocessor,
            output_classes=output_classes, output_shape=oct_shape,
            class_mapping=configuration.get("oct_class_mapping"),
            source_to_mask=self._normalized_oct_to_mask,
            tta=configuration.get("oct_tta", "none"),
        )
        recipe_name = configuration.get("registration_recipe", "hpo_winner_auc06740")
        registration = RecipeRegistry().build(
            recipe_name, roma_repository=self.roma_repository, device=self.device,
        )
        return FidoRegistrationPipeline(
            fundus_mask_provider=fundus, oct_mask_provider=oct_provider,
            registration_pipeline=registration,
            fallback_homography=np.asarray(
                configuration.get("fallback_homography", np.eye(3)), dtype=np.float64,
            ),
        )

    def _provider(
        self, model_specs, *, preprocessor, output_classes, output_shape,
        class_mapping, source_to_mask, tta,
    ):
        predictors = []
        class_names = None
        thresholds = None
        for specification in model_specs:
            names = tuple(specification["class_names"])
            if class_names is None:
                class_names = names
                thresholds = specification.get("class_thresholds", .5)
            elif names != class_names:
                raise ValueError("all ensemble members must use the same class order")
            architecture = specification["architecture"]
            try:
                model_type = self.ARCHITECTURES[architecture]
            except KeyError as error:
                raise ValueError(f"unknown deployed architecture: {architecture}") from error
            model = model_type(len(names), pretrained=False)
            model.load_state_dict(specification["state_dict"], strict=True)
            roi_size = specification.get("roi_size") or output_shape
            predictors.append(TorchSegmentationPredictor(
                model, device=self.device,
                roi_size=tuple(roi_size),
                overlap=float(specification.get("overlap", .5)),
                window_batch_size=int(specification.get("window_batch_size", 4)),
                tta=tta,
            ))
        if class_names is None:
            raise ValueError("empty model ensemble")
        tool_classes = tuple(name for name in ("forceps", "endoilluminator", "cannula") if name in output_classes)
        return SemanticMaskProvider(
            preprocessor=preprocessor, predictors=predictors,
            class_names=class_names, output_class_names=output_classes,
            class_mapping=class_mapping, output_shape=output_shape,
            thresholds=self._mapped_thresholds(
                thresholds or .5, class_mapping, output_classes,
            ),
            exclusive_tool_classes=tool_classes,
            object_discovery_dilation_px=8,
            source_to_mask=source_to_mask,
        )

    @staticmethod
    def _mapped_thresholds(thresholds, class_mapping, output_classes):
        if not isinstance(thresholds, dict) or not class_mapping:
            return thresholds
        result = {name: .5 for name in output_classes}
        for source_name, target_name in class_mapping.items():
            if source_name in thresholds:
                result[target_name] = float(thresholds[source_name])
        return result

    @staticmethod
    def _normalized_oct_to_mask(source, mask_shape):
        """Official OCT unit coordinates -> horizontally mirrored mask pixels."""
        height, width = mask_shape
        return np.array([
            [-width / 2., 0., width / 2.],
            [0., height / 2., height / 2.],
            [0., 0., 1.],
        ], dtype=np.float64)
