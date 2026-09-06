"""Build the final object graph from one portable ``model_1.pth`` bundle."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from fido_pipeline.benchmarking import RecipeRegistry
from fido_pipeline.mask_registration import (
    FailureBranch, RegistrationEvidenceAnalyzer, RuleBasedMaskRegistrationPipeline,
    VesselFirstRegistrationPolicy,
)
from fido_pipeline.training.models import (
    ConvNeXtUNet, FundusConvNeXtUNet, FundusHighResolutionConvNeXtUNet,
    FundusHighResolutionToolUnionConvNeXtUNet,
    FundusHighResolutionToolExtentConvNeXtUNet, FSGNet,
    FundusNNUNetV2, FundusNNUNetV2ClassRefine, FundusNNUNetV2VesselRest,
    FundusNNUNetV2ToolExtent, OCTEnfaceConvNeXtUNet,
)
from fido_pipeline.training.datasets import oct_projection_specs_from_names

from .pipeline import FidoRegistrationPipeline
from .preprocessing import FundusPreprocessor, OCTProjectionPreprocessor
from .providers import (
    CompositeMaskProvider, PassthroughProbabilityPostprocessor, SemanticMaskProvider,
    TorchSegmentationPredictor,
)


DEFAULT_CLASSES = ("vessels", "ilm", "forceps", "endoilluminator", "cannula")


class SubmissionPipelineFactory:
    """Load all neural models once and compose the production pipeline."""

    ARCHITECTURES = {
        "fundus_standard": FundusConvNeXtUNet,
        "fundus_high_resolution": FundusHighResolutionConvNeXtUNet,
        "fundus_high_resolution_tool_union": FundusHighResolutionToolUnionConvNeXtUNet,
        "fundus_high_resolution_tool_extent": FundusHighResolutionToolExtentConvNeXtUNet,
        "fundus_fsg_net": FSGNet,
        "fundus_nnunet_v2": FundusNNUNetV2,
        "fundus_nnunet_v2_vessel_rest": FundusNNUNetV2VesselRest,
        "fundus_nnunet_v2_class_refine": FundusNNUNetV2ClassRefine,
        "fundus_nnunet_v2_tool_extent": FundusNNUNetV2ToolExtent,
        "oct_legacy_square": OCTEnfaceConvNeXtUNet,
        "oct_high_resolution": FundusHighResolutionConvNeXtUNet,
        "oct_high_resolution_tool_union": FundusHighResolutionToolUnionConvNeXtUNet,
        "oct_high_resolution_tool_extent": FundusHighResolutionToolExtentConvNeXtUNet,
        "oct_fsg_net": FSGNet,
        "oct_nnunet_v2": FundusNNUNetV2,
        "oct_nnunet_v2_tool_extent": FundusNNUNetV2ToolExtent,
    }

    def __init__(self, *, roma_repository: str | Path, device: str = "auto") -> None:
        self.roma_repository = Path(roma_repository)
        self.device = device

    def from_path(self, model_path: str | Path) -> FidoRegistrationPipeline:
        bundle = torch.load(model_path, map_location="cpu", weights_only=False)
        return self.from_bundle(bundle)

    def providers_from_bundle(self, bundle: dict):
        """Build just the two mask providers (no registration) from a bundle.

        Reused by ``from_bundle`` and by anything (e.g. FidoPipelineRecipe)
        that wants to compose its own registration pipeline around them.
        """
        if int(bundle.get("schema_version", 0)) != 1:
            raise ValueError("unsupported submission model bundle schema")
        configuration = dict(bundle.get("configuration", {}))
        output_classes = tuple(configuration.get("output_class_names", DEFAULT_CLASSES))
        # "object_consistency" (default, matches historical behavior) or
        # "passthrough" -- swappable per SemanticMaskProvider's injectable
        # ProbabilityPostprocessor; keep_largest_component layers onto either.
        postprocessing = configuration.get("postprocessing", "object_consistency")
        keep_largest_component = bool(configuration.get("keep_largest_component", False))
        tool_union_threshold = float(configuration.get("tool_union_threshold", .5))
        fundus = self._provider(
            bundle["fundus_models"], preprocessor=FundusPreprocessor(),
            output_classes=output_classes,
            output_shape=tuple(configuration.get("fundus_mask_shape", (1024, 1024))),
            class_mapping=configuration.get("fundus_class_mapping"),
            source_to_mask=None,
            tta=configuration.get("fundus_tta", "none"),
            postprocessing=postprocessing, keep_largest_component=keep_largest_component,
            tool_union_threshold=tool_union_threshold,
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
            postprocessing=postprocessing, keep_largest_component=keep_largest_component,
            tool_union_threshold=tool_union_threshold,
        )
        return fundus, oct_provider

    def from_bundle(self, bundle: dict) -> FidoRegistrationPipeline:
        fundus, oct_provider = self.providers_from_bundle(bundle)
        configuration = dict(bundle.get("configuration", {}))
        recipe_name = configuration.get("registration_recipe", "hpo_winner_auc06740")
        registration = RecipeRegistry().build(
            recipe_name, roma_repository=self.roma_repository, device=self.device,
        )
        adaptive = dict(configuration.get("adaptive_registration", {}))
        if adaptive.get("enabled", False):
            # Local import: pipeline_recipe.py imports this module, so this
            # stays a call-time dependency rather than a circular one.
            from .pipeline_recipe import default_registration_branches

            branches = default_registration_branches(
                roma_repository=self.roma_repository, device=self.device,
                dice_learning_rate=float(adaptive.get("dice_learning_rate", 0.32754202294095824)),
                dice_iterations=int(adaptive.get("dice_iterations", 320)),
                dice_regularization=float(adaptive.get("dice_regularization", 1.1968164986297455e-6)),
                dice_early_stopping_patience=int(adaptive.get("dice_early_stopping_patience", 30)),
                tool_guided_crop_size=int(adaptive.get("tool_guided_crop_size", 512)),
                tool_only_crop_size=int(adaptive.get("tool_only_crop_size", 256)),
            )
            registration = RuleBasedMaskRegistrationPipeline(
                VesselFirstRegistrationPolicy((*branches, FailureBranch())),
                evidence_analyzer=RegistrationEvidenceAnalyzer(
                    minimum_vessel_pixels=int(adaptive.get("minimum_vessel_pixels", 100)),
                    minimum_tool_pixels=int(adaptive.get("minimum_tool_pixels", 200)),
                    tool_discovery_dilation_px=int(
                        adaptive.get("tool_discovery_dilation_px", 50)
                    ),
                ),
                # tool_only/generic_tool_fallback already fit their final
                # answer directly (see default_registration_branches'
                # tool_only_homography_estimator) -- no follow-up pass needed.
                refine_tool_only="never", follow_up_refiner=None,
                verbose=bool(adaptive.get("verbose", False)),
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
        postprocessing="object_consistency", keep_largest_component=False,
        tool_union_threshold=.5,
    ):
        groups: dict[tuple[str, ...], list[dict]] = {}
        for specification in model_specs:
            groups.setdefault(tuple(specification["class_names"]), []).append(specification)
        if len(groups) == 1:
            return self._homogeneous_provider(
                model_specs, preprocessor=preprocessor,
                output_classes=output_classes, output_shape=output_shape,
                class_mapping=class_mapping, source_to_mask=source_to_mask, tta=tta,
                postprocessing=postprocessing, keep_largest_component=keep_largest_component,
                tool_union_threshold=tool_union_threshold,
            )
        specialists = []
        for names, specifications in groups.items():
            mapping = (
                {name: class_mapping[name] for name in names if name in class_mapping}
                if class_mapping else {name: name for name in names}
            )
            specialists.append(self._homogeneous_provider(
                specifications, preprocessor=preprocessor,
                output_classes=output_classes, output_shape=output_shape,
                class_mapping=mapping, source_to_mask=source_to_mask, tta=tta,
                postprocessing=postprocessing, keep_largest_component=keep_largest_component,
                tool_union_threshold=tool_union_threshold,
            ))
        return CompositeMaskProvider(specialists)

    def _homogeneous_provider(
        self, model_specs, *, preprocessor, output_classes, output_shape,
        class_mapping, source_to_mask, tta,
        postprocessing="object_consistency", keep_largest_component=False,
        tool_union_threshold=.5,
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
            model_arguments = {"pretrained": False}
            if architecture.endswith("tool_extent"):
                model_arguments["tool_indices"] = tuple(
                    index for index, name in enumerate(names)
                    if name in {"forceps", "endoilluminator", "cannula"}
                )
            if issubclass(model_type, ConvNeXtUNet):
                # Resolution/tip-robustness screen additions -- default to
                # exactly the historical construction when a run predates
                # them (see SubmissionBundleBuilder._model_spec).
                model_arguments["backbone"] = specification.get("backbone", "tiny")
                model_arguments["global_context"] = specification.get("global_context", False)
            if issubclass(model_type, FundusHighResolutionConvNeXtUNet):
                model_arguments["stem"] = specification.get("stem", "patchify")
            model = model_type(len(names), **model_arguments)
            model.load_state_dict(specification["state_dict"], strict=True)
            roi_size = specification.get("roi_size") or output_shape
            predictors.append(TorchSegmentationPredictor(
                model, device=self.device,
                roi_size=tuple(roi_size),
                overlap=float(specification.get("overlap", .5)),
                window_batch_size=int(specification.get("window_batch_size", 4)),
                tta=tta,
                activation=specification.get("activation", "sigmoid"),
                # OCT specialists were trained after deterministic square
                # resampling. Fundus sliding-window models must instead retain
                # the full native frame and are therefore left unresized.
                input_shape=(
                    (specification.get("input_shape") or output_shape)
                    if isinstance(preprocessor, OCTProjectionPreprocessor) else None
                ),
            ))
        if class_names is None:
            raise ValueError("empty model ensemble")
        mapped_outputs = set((class_mapping or {}).values()) if class_mapping else set(class_names)
        tool_classes = tuple(
            name for name in ("forceps", "endoilluminator", "cannula")
            if name in output_classes and name in mapped_outputs
        )
        if postprocessing not in ("object_consistency", "passthrough"):
            raise ValueError("postprocessing must be 'object_consistency' or 'passthrough'")
        return SemanticMaskProvider(
            preprocessor=preprocessor, predictors=predictors,
            class_names=class_names, output_class_names=output_classes,
            class_mapping=class_mapping, output_shape=output_shape,
            thresholds=self._mapped_thresholds(
                thresholds or .5, class_mapping, output_classes,
            ),
            exclusive_tool_classes=tool_classes,
            object_discovery_dilation_px=8,
            keep_largest_component=keep_largest_component,
            tool_union_threshold=tool_union_threshold,
            # None (object_consistency) lets SemanticMaskProvider build its
            # default ToolConsistencyProbabilityPostprocessor when tool
            # classes are present -- explicit Passthrough overrides that.
            postprocessor=(
                PassthroughProbabilityPostprocessor() if postprocessing == "passthrough" else None
            ),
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
