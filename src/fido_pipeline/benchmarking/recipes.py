"""Serializable recipe specifications and their production object factory."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from fido_pipeline.mask_registration import (
    BilateralClassPresenceProcessor,
    BinaryUnionRepresentation,
    ClassAwareDiceRefiner,
    FinalDiceCandidateSelector,
    FundusToolTipCropper,
    GeometricTestTimeAugmentation,
    MaskProcessorChain,
    MaskRegistrationPipeline,
    MaskRegistrationRecipe,
    NeverFallback,
    NoRefinement,
    RoMaTestTimeAugmentationProvider,
    SemanticEndpointEvidenceFilter,
    SelectClassesProcessor,
    SemanticColorRepresentation,
    TopFractionCorrespondenceFilter,
)
from fido_pipeline.matching import RoMaV2Matcher
from fido_pipeline.registration import OpenCVHomographyEstimator


@dataclass(frozen=True, slots=True)
class RecipeSpecification:
    """Serializable knobs for one mask-to-homography recipe.

    ``tier`` separates large scientific choices from later numerical tuning.
    Tier ``coarse`` is intended for the first benchmark sweep; ``fine`` and
    ``hpo`` specifications may be added after the winning structure is known.
    """

    name: str
    description: str
    tier: str = "coarse"
    active_classes: tuple[str, ...] = (
        "vessels", "forceps", "endoilluminator", "cannula"
    )
    bilateral_class_filter: bool = True
    mask_threshold: float = 0.5
    minimum_foreground_pixels: int = 25
    representation: str = "semantic_color"
    soft_representation: bool = False
    tta_rotations: tuple[float, ...] = (0, 90, 180, 270)
    tta_horizontal_flip: bool = False
    tta_vertical_flip: bool = False
    roma_setting: str = "turbo"
    roma_precise_confirmation: bool = False
    roma_precise_only_if_median_improves: bool = True
    roma_correspondences: int = 2_000
    roma_balanced_sampling: bool = True
    fundus_tool_tip_crop: bool = False
    fundus_tool_tip_crop_shape: tuple[int, int] = (512, 512)
    top_fraction: float = 0.2
    endpoint_evidence_filter: bool = True
    endpoint_evidence_radius_px: int = 8
    endpoint_evidence_same_class: bool = True
    reprojection_threshold_px: float = 20.0
    magsac_confidence: float = 0.999
    magsac_max_iterations: int = 10_000
    dice_refinement: bool = True
    dice_class_weights: tuple[tuple[str, float], ...] = (
        ("vessels", 3.0),
        ("forceps", 1.0),
        ("endoilluminator", 0.5),
        ("cannula", 0.5),
    )
    dice_iterations: int = 180
    dice_learning_rate: float = 0.75
    dice_optimization_shape: tuple[int, int] = (256, 256)
    dice_regularization: float = 1e-5
    dice_early_stopping_patience: int | None = 30
    moving_shape: tuple[int, int] = (512, 512)
    device: str = "auto"
    deadline_ms: float | None = 20_000.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_device(requested: str | None) -> str:
    """Resolve ``auto`` lazily without making torch a base dependency."""
    if requested not in (None, "auto"):
        return str(requested)
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


class RecipeRegistry:
    """Named coarse recipes and a factory for executable pipelines."""

    def __init__(self, specifications: tuple[RecipeSpecification, ...] | None = None) -> None:
        specs = specifications or self.default_specifications()
        self._specifications = {spec.name: spec for spec in specs}
        if len(self._specifications) != len(specs):
            raise ValueError("recipe names must be unique")

    @staticmethod
    def default_specifications() -> tuple[RecipeSpecification, ...]:
        base = RecipeSpecification(
            name="binary_baseline",
            description="Winning binary-union recipe from the first coarse benchmark.",
            tier="screening",
            representation="binary",
        )
        strong_dice = replace(
            base,
            name="dice_512_it120_lr050",
            description="Prior strong full-resolution Dice setting: 512, 120 iterations, LR 0.5.",
            dice_optimization_shape=(512, 512),
            dice_iterations=120,
            dice_learning_rate=0.5,
        )
        first_hpo_winner = replace(
            base,
            name="hpo_winner_auc06656",
            description="First fixed HPO winner (screening AUC 0.66561).",
            tier="fixed_hpo",
            roma_setting="turbo",
            top_fraction=0.5723283690762143,
            reprojection_threshold_px=19.941003756039716,
            dice_optimization_shape=(512, 512),
            dice_iterations=220,
            dice_learning_rate=0.4290536408204774,
            dice_regularization=2.7178975135325025e-6,
            dice_early_stopping_patience=20,
            dice_class_weights=(
                ("vessels", 4.9737287255568905), ("forceps", 1.0),
                ("endoilluminator", 0.5), ("cannula", 0.5),
            ),
        )
        latest_hpo_winner = replace(
            base,
            name="hpo_winner_auc06740",
            description="Latest fixed HPO winner (screening AUC 0.67397).",
            tier="fixed_hpo",
            roma_setting="turbo",
            top_fraction=0.6905390123985046,
            reprojection_threshold_px=22.425237327402055,
            dice_optimization_shape=(512, 512),
            dice_iterations=320,
            dice_learning_rate=0.32754202294095824,
            dice_regularization=1.1968164986297455e-6,
            dice_early_stopping_patience=30,
            dice_class_weights=(
                ("vessels", 7.32038031528287), ("forceps", 1.0),
                ("endoilluminator", 0.5), ("cannula", 0.5),
            ),
        )
        return (
            base,
            first_hpo_winner,
            latest_hpo_winner,
            replace(
                base,
                name="tta_step45",
                description="Eight rotation hypotheses in 45-degree steps.",
                tta_rotations=tuple(range(0, 360, 45)),
            ),
            replace(
                base,
                name="tta_step30",
                description="Twelve rotation hypotheses in 30-degree steps.",
                tta_rotations=tuple(range(0, 360, 30)),
            ),
            replace(
                base,
                name="tta_rot90_hflip",
                description="Baseline rotations plus horizontal-flip hypotheses.",
                tta_horizontal_flip=True,
            ),
            replace(
                base,
                name="tta_rot90_vflip",
                description="Baseline rotations plus vertical-flip hypotheses.",
                tta_vertical_flip=True,
            ),
            replace(
                base,
                name="tta_rot90_both_flips",
                description="Baseline rotations plus horizontal, vertical, and combined flips.",
                tta_horizontal_flip=True,
                tta_vertical_flip=True,
            ),
            replace(
                base,
                name="roma_precise_if_better",
                description="Turbo screens TTA; Precise replaces it only if median improves.",
                roma_precise_confirmation=True,
                roma_precise_only_if_median_improves=True,
            ),
            replace(
                base,
                name="roma_precise_always",
                description="Turbo screens TTA; always use Precise on the winning orientation.",
                roma_precise_confirmation=True,
                roma_precise_only_if_median_improves=False,
            ),
            replace(base, name="top_fraction_010", description="Retain top 10% RoMa matches.", top_fraction=0.10),
            replace(base, name="top_fraction_030", description="Retain top 30% RoMa matches.", top_fraction=0.30),
            replace(base, name="top_fraction_050", description="Retain top 50% RoMa matches.", top_fraction=0.50),
            strong_dice,
            replace(
                strong_dice, name="dice_512_it120_lr025",
                description="Full-resolution Dice with lower LR 0.25.", dice_learning_rate=0.25,
            ),
            replace(
                strong_dice, name="dice_512_it120_lr075",
                description="Full-resolution Dice with higher LR 0.75.", dice_learning_rate=0.75,
            ),
            replace(
                strong_dice, name="dice_512_it080_lr050",
                description="Full-resolution Dice with 80 iterations.", dice_iterations=80,
            ),
            replace(
                strong_dice, name="dice_512_it180_lr050",
                description="Full-resolution Dice with 180 iterations.", dice_iterations=180,
            ),
            replace(
                strong_dice, name="dice_512_reg1e6",
                description="Strong Dice setting with weaker 1e-6 regularization.",
                dice_regularization=1e-6,
            ),
            replace(
                strong_dice, name="dice_512_reg1e4",
                description="Strong Dice setting with stronger 1e-4 regularization.",
                dice_regularization=1e-4,
            ),
        )

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._specifications)

    def specification(self, name: str) -> RecipeSpecification:
        try:
            return self._specifications[name]
        except KeyError as error:
            raise KeyError(f"unknown recipe {name!r}; choose from {self.names}") from error

    def build(
        self,
        name: str,
        *,
        roma_repository: str | Path,
        device: str | None = None,
        _matcher_cache: dict[tuple[str, bool], RoMaV2Matcher] | None = None,
    ) -> MaskRegistrationPipeline:
        spec = self.specification(name)
        requested_device = spec.device if device is None else device
        resolved_device = resolve_device(requested_device)

        processors = [SelectClassesProcessor(spec.active_classes)]
        if spec.bilateral_class_filter:
            processors.append(BilateralClassPresenceProcessor(
                threshold=spec.mask_threshold,
                minimum_foreground_pixels=spec.minimum_foreground_pixels,
            ))
        representation_type = {
            "binary": BinaryUnionRepresentation,
            "semantic_color": SemanticColorRepresentation,
        }.get(spec.representation)
        if representation_type is None:
            raise ValueError("representation must be 'binary' or 'semantic_color'")
        representation = representation_type(
            threshold=spec.mask_threshold,
            moving_shape=spec.moving_shape,
            soft=spec.soft_representation,
        )
        matcher_key = (spec.roma_setting, spec.roma_balanced_sampling)
        cached = None if _matcher_cache is None else _matcher_cache.get(matcher_key)
        turbo = RoMaV2Matcher(
            repository=roma_repository if cached is None else None,
            setting=spec.roma_setting,
            num_correspondences=spec.roma_correspondences,
            balanced_sampling=spec.roma_balanced_sampling,
            model=None if cached is None else cached.model,
        )
        if _matcher_cache is not None and cached is None:
            _matcher_cache[matcher_key] = turbo
        precise = None
        if spec.roma_precise_confirmation:
            precise_key = ("precise", spec.roma_balanced_sampling)
            precise_cached = None if _matcher_cache is None else _matcher_cache.get(precise_key)
            precise = RoMaV2Matcher(
                repository=roma_repository if precise_cached is None else None,
                setting="precise",
                num_correspondences=spec.roma_correspondences,
                balanced_sampling=spec.roma_balanced_sampling,
                model=None if precise_cached is None else precise_cached.model,
            )
            if _matcher_cache is not None and precise_cached is None:
                _matcher_cache[precise_key] = precise
        provider = RoMaTestTimeAugmentationProvider(
            representation=representation,
            augmentation=GeometricTestTimeAugmentation(
                rotations_degrees=spec.tta_rotations,
                include_horizontal_flip=spec.tta_horizontal_flip,
                include_vertical_flip=spec.tta_vertical_flip,
            ),
            turbo_matcher=turbo,
            precise_matcher=precise,
            use_precise_only_if_median_improves=spec.roma_precise_only_if_median_improves,
            fixed_cropper=(
                FundusToolTipCropper(
                    spec.fundus_tool_tip_crop_shape, threshold=spec.mask_threshold,
                ) if spec.fundus_tool_tip_crop else None
            ),
        )
        refiner = NoRefinement()
        if spec.dice_refinement:
            refiner = ClassAwareDiceRefiner(
                moving_shape=spec.moving_shape,
                class_weights=dict(spec.dice_class_weights),
                iterations=spec.dice_iterations,
                learning_rate=spec.dice_learning_rate,
                optimization_shape=spec.dice_optimization_shape,
                device=resolved_device,
                regularization=spec.dice_regularization,
                early_stopping_patience=spec.dice_early_stopping_patience,
            )
        recipe = MaskRegistrationRecipe(
            name=spec.name,
            mask_processor=MaskProcessorChain(processors),
            correspondence_provider=provider,
            correspondence_filters=(
                *((SemanticEndpointEvidenceFilter(
                    radius_px=spec.endpoint_evidence_radius_px,
                    threshold=spec.mask_threshold,
                    require_same_class=spec.endpoint_evidence_same_class,
                ),) if spec.endpoint_evidence_filter else ()),
                TopFractionCorrespondenceFilter(spec.top_fraction),
            ),
            homography_estimator=OpenCVHomographyEstimator(
                reprojection_threshold=spec.reprojection_threshold_px,
                confidence=spec.magsac_confidence,
                max_iterations=spec.magsac_max_iterations,
            ),
            refiner=refiner,
            fallback_policy=NeverFallback(),
            candidate_selector=FinalDiceCandidateSelector(),
            fallback_provider=None,
            deadline_ms=spec.deadline_ms,
        )
        pipeline = MaskRegistrationPipeline(recipe)
        pipeline.benchmark_specification = spec.as_dict()
        pipeline.benchmark_specification["requested_device"] = requested_device
        pipeline.benchmark_specification["resolved_device"] = resolved_device
        return pipeline

    def build_many(
        self,
        names: tuple[str, ...] | list[str],
        *,
        roma_repository: str | Path,
        device: str = "auto",
    ) -> dict[str, MaskRegistrationPipeline]:
        matcher_cache: dict[tuple[str, bool], RoMaV2Matcher] = {}
        return {
            name: self.build(
                name,
                roma_repository=roma_repository,
                device=device,
                _matcher_cache=matcher_cache,
            )
            for name in names
        }
