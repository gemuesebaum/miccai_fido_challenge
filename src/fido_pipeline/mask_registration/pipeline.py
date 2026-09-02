"""Recipe-driven production pipeline from semantic masks to homography."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from fido_pipeline.registration import RegistrationResult

from .models import MaskPair, MaskRegistrationResult, PipelineContext
from .recipe import MaskRegistrationRecipe


class MaskRegistrationPipeline:
    def __init__(self, recipe: MaskRegistrationRecipe) -> None:
        self.recipe = recipe

    def register(self, pair: MaskPair) -> MaskRegistrationResult:
        started = perf_counter()
        diagnostics = {"recipe": self.recipe.name, "stage_runtime_ms": {}}
        candidates: list[RegistrationResult] = []
        correspondences = filtered = initial = None
        try:
            processed, elapsed = self._timed(self.recipe.mask_processor.process, pair)
            diagnostics["stage_runtime_ms"]["mask_processing"] = elapsed
            correspondences, elapsed = self._timed(
                self.recipe.correspondence_provider.provide, processed
            )
            diagnostics["stage_runtime_ms"]["correspondence_provider"] = elapsed
            matching_shape = correspondences.diagnostics.get("moving_shape")
            if matching_shape is not None:
                processed = processed.updated(metadata={
                    **processed.metadata,
                    "matching_moving_shape": tuple(matching_shape[:2]),
                })
            filtered = correspondences
            filter_times = []
            for stage in self.recipe.correspondence_filters:
                filtered, elapsed = self._timed(stage.filter_for_pair, filtered, processed)
                filter_times.append({
                    "filter": type(stage).__name__, "runtime_ms": elapsed,
                    "output_count": len(filtered.confidence),
                })
            diagnostics["correspondence_filters"] = filter_times
            initial, elapsed = self._timed(
                self.recipe.homography_estimator.estimate, filtered
            )
            diagnostics["stage_runtime_ms"]["homography_estimation"] = elapsed
            primary = initial
            if initial.success:
                primary, elapsed = self._timed(self.recipe.refiner.refine, processed, initial)
                diagnostics["stage_runtime_ms"]["primary_refinement"] = elapsed
            candidates.append(primary)
            context = PipelineContext(
                pair=processed,
                correspondences=correspondences,
                filtered_correspondences=filtered,
                initial=initial,
                primary=primary,
                elapsed_ms=(perf_counter() - started) * 1000,
            )
            remaining = None
            if self.recipe.deadline_ms is not None:
                remaining = self.recipe.deadline_ms - context.elapsed_ms
            run_fallback = (
                self.recipe.fallback_provider is not None
                and self.recipe.fallback_policy.should_run(context, remaining)
            )
            diagnostics["fallback_triggered"] = run_fallback
            if run_fallback:
                fallback_initial, elapsed = self._timed(
                    self.recipe.fallback_provider.provide, processed
                )
                diagnostics["stage_runtime_ms"]["fallback_provider"] = elapsed
                fallback = fallback_initial
                if fallback_initial.success:
                    fallback, elapsed = self._timed(
                        self.recipe.refiner.refine, processed, fallback_initial
                    )
                    diagnostics["stage_runtime_ms"]["fallback_refinement"] = elapsed
                candidates.append(fallback)
            selected = self.recipe.candidate_selector.select(processed, candidates)
            total = (perf_counter() - started) * 1000
            diagnostics.update({
                "selected_method": selected.method,
                "candidate_count": len(candidates),
                "deadline_ms": self.recipe.deadline_ms,
                "within_deadline": self.recipe.deadline_ms is None or total <= self.recipe.deadline_ms,
            })
            return MaskRegistrationResult(
                homography=selected.homography,
                success=selected.success,
                method=selected.method,
                runtime_ms=total,
                processed_pair=processed,
                correspondences=correspondences,
                filtered_correspondences=filtered,
                initial=initial,
                candidates=candidates,
                diagnostics=diagnostics,
            )
        except Exception as error:
            processed = locals().get("processed", pair)
            diagnostics["failure_reason"] = f"{type(error).__name__}: {error}"
            total = (perf_counter() - started) * 1000
            return MaskRegistrationResult(
                homography=np.eye(3, dtype=np.float64),
                success=False,
                method="mask_registration_failure",
                runtime_ms=total,
                processed_pair=processed,
                correspondences=correspondences,
                filtered_correspondences=filtered,
                initial=initial,
                candidates=candidates,
                diagnostics=diagnostics,
            )

    @staticmethod
    def _timed(function, *args):
        started = perf_counter()
        result = function(*args)
        return result, (perf_counter() - started) * 1000
