"""Classical multiresolution vessel-mask registration using SimpleITK."""

from __future__ import annotations

from time import perf_counter
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from .baseclass import RegistrationResult


class SimpleITKVesselRegistrar:
    """Register a moving vessel map to a fixed vessel map with SimpleITK.

    SimpleITK does not expose Dice as an ImageRegistrationMethod metric. Binary
    vessel masks are therefore converted to clipped signed-distance images, a
    standard smooth representation for label registration. The returned 3x3
    matrix maps original moving-image pixels to fixed-image pixels.
    """

    def __init__(
        self,
        *,
        threshold: float = 0.5,
        maximum_distance: float = 64.0,
        transform: Literal["similarity", "affine"] = "affine",
        metric: Literal["mean_squares", "correlation", "mattes"] = "mean_squares",
        optimizer: Literal["regular_step", "gradient_descent", "powell", "lbfgsb"] = "regular_step",
        shrink_factors: tuple[int, ...] = (8, 4, 2, 1),
        smoothing_sigmas: tuple[float, ...] = (4.0, 2.0, 1.0, 0.0),
        maximum_iterations: int = 300,
        learning_rate: float = 2.0,
        minimum_step: float = 1e-4,
        sampling_percentage: float = 1.0,
        random_seed: int = 17,
        number_of_threads: int | None = None,
    ) -> None:
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0,1]")
        if maximum_distance <= 0 or maximum_iterations <= 0:
            raise ValueError("maximum_distance and maximum_iterations must be positive")
        if len(shrink_factors) != len(smoothing_sigmas) or not shrink_factors:
            raise ValueError("shrink_factors and smoothing_sigmas must have equal nonzero length")
        if not 0 < sampling_percentage <= 1:
            raise ValueError("sampling_percentage must be in (0,1]")
        self.threshold = float(threshold)
        self.maximum_distance = float(maximum_distance)
        self.transform_name = transform
        self.metric_name = metric
        self.optimizer_name = optimizer
        self.shrink_factors = tuple(map(int, shrink_factors))
        self.smoothing_sigmas = tuple(map(float, smoothing_sigmas))
        self.maximum_iterations = int(maximum_iterations)
        self.learning_rate = float(learning_rate)
        self.minimum_step = float(minimum_step)
        self.sampling_percentage = float(sampling_percentage)
        self.random_seed = int(random_seed)
        self.number_of_threads = number_of_threads

    def register(
        self,
        fixed_vessels: NDArray[np.generic],
        moving_vessels: NDArray[np.generic],
    ) -> RegistrationResult:
        try:
            import SimpleITK as sitk
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError(
                "SimpleITK is required. Install the project's 'registration' extra "
                "and restart the notebook kernel."
            ) from error

        started = perf_counter()
        fixed = self._as_map(fixed_vessels, "fixed_vessels")
        moving = self._as_map(moving_vessels, "moving_vessels")
        original_moving_shape = moving.shape
        if moving.shape != fixed.shape:
            moving = cv2.resize(
                moving, (fixed.shape[1], fixed.shape[0]), interpolation=cv2.INTER_LINEAR
            )
        fixed_binary = (fixed >= self.threshold).astype(np.uint8)
        moving_binary = (moving >= self.threshold).astype(np.uint8)
        if not fixed_binary.any() or not moving_binary.any():
            raise ValueError("both vessel maps must contain foreground after thresholding")
        fixed_image = self._distance_image(sitk, fixed_binary)
        moving_image = self._distance_image(sitk, moving_binary)

        if self.number_of_threads is not None:
            sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(self.number_of_threads)
        initial = self._initial_transform(sitk, fixed_image, moving_image)
        method = sitk.ImageRegistrationMethod()
        self._configure_metric(sitk, method)
        self._configure_optimizer(sitk, method)
        method.SetInterpolator(sitk.sitkLinear)
        method.SetShrinkFactorsPerLevel(self.shrink_factors)
        method.SetSmoothingSigmasPerLevel(self.smoothing_sigmas)
        method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
        method.SetInitialTransform(initial, inPlace=True)
        if self.optimizer_name != "lbfgsb":
            method.SetOptimizerScalesFromPhysicalShift()

        metric_history: list[float] = []
        level_history: list[int] = []
        method.AddCommand(
            sitk.sitkIterationEvent,
            lambda: (metric_history.append(float(method.GetMetricValue())),
                     level_history.append(int(method.GetCurrentLevel()))),
        )
        try:
            method.Execute(fixed_image, moving_image)
            fixed_to_resized_moving = self._transform_to_homogeneous(initial)
            resized_moving_to_fixed = np.linalg.inv(fixed_to_resized_moving)
            resize = np.diag([
                fixed.shape[1] / original_moving_shape[1],
                fixed.shape[0] / original_moving_shape[0],
                1.0,
            ])
            moving_to_fixed = resized_moving_to_fixed @ resize
            success = np.isfinite(moving_to_fixed).all()
            diagnostics = {
                "metric_history": metric_history,
                "level_history": level_history,
                "final_metric": float(method.GetMetricValue()),
                "optimizer_stop_condition": method.GetOptimizerStopConditionDescription(),
                "optimizer_iterations": int(method.GetOptimizerIteration()),
                "transform": self.transform_name,
                "metric": self.metric_name,
                "optimizer": self.optimizer_name,
                "shrink_factors": self.shrink_factors,
                "smoothing_sigmas": self.smoothing_sigmas,
                "fixed_shape": fixed.shape,
                "original_moving_shape": original_moving_shape,
            }
        except RuntimeError as error:
            moving_to_fixed = resize = np.diag([
                fixed.shape[1] / original_moving_shape[1],
                fixed.shape[0] / original_moving_shape[0], 1.0,
            ])
            success = False
            diagnostics = {"failure_reason": str(error), "metric_history": metric_history}
        return RegistrationResult(
            homography=np.asarray(moving_to_fixed, dtype=np.float64),
            method=f"simpleitk_vessel_{self.transform_name}_{self.metric_name}_{self.optimizer_name}",
            runtime_ms=(perf_counter() - started) * 1000,
            success=success,
            diagnostics=diagnostics,
        )

    def _distance_image(self, sitk, binary):
        image = sitk.GetImageFromArray(binary)
        distance = sitk.SignedMaurerDistanceMap(
            image, insideIsPositive=False, squaredDistance=False, useImageSpacing=True
        )
        distance = sitk.Clamp(
            distance, lowerBound=-self.maximum_distance, upperBound=self.maximum_distance
        )
        return sitk.Cast(distance / self.maximum_distance, sitk.sitkFloat32)

    def _initial_transform(self, sitk, fixed, moving):
        if self.transform_name == "affine":
            transform = sitk.AffineTransform(2)
        elif self.transform_name == "similarity":
            transform = sitk.Similarity2DTransform()
        else:
            raise ValueError("transform must be affine or similarity")
        return sitk.CenteredTransformInitializer(
            fixed, moving, transform, sitk.CenteredTransformInitializerFilter.GEOMETRY
        )

    def _configure_metric(self, sitk, method):
        if self.metric_name == "mean_squares":
            method.SetMetricAsMeanSquares()
        elif self.metric_name == "correlation":
            method.SetMetricAsCorrelation()
        elif self.metric_name == "mattes":
            method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
        else:
            raise ValueError("metric must be mean_squares, correlation, or mattes")
        if self.sampling_percentage < 1:
            method.SetMetricSamplingStrategy(method.RANDOM)
            method.SetMetricSamplingPercentage(
                self.sampling_percentage, seed=self.random_seed
            )
        else:
            method.SetMetricSamplingStrategy(method.NONE)

    def _configure_optimizer(self, sitk, method):
        if self.optimizer_name == "regular_step":
            method.SetOptimizerAsRegularStepGradientDescent(
                learningRate=self.learning_rate,
                minStep=self.minimum_step,
                numberOfIterations=self.maximum_iterations,
                relaxationFactor=0.5,
                gradientMagnitudeTolerance=1e-8,
            )
        elif self.optimizer_name == "gradient_descent":
            method.SetOptimizerAsGradientDescent(
                learningRate=self.learning_rate,
                numberOfIterations=self.maximum_iterations,
                convergenceMinimumValue=1e-7,
                convergenceWindowSize=20,
            )
        elif self.optimizer_name == "powell":
            method.SetOptimizerAsPowell(
                numberOfIterations=self.maximum_iterations,
                maximumLineIterations=50,
                stepLength=self.learning_rate,
                stepTolerance=self.minimum_step,
                valueTolerance=1e-7,
            )
        elif self.optimizer_name == "lbfgsb":
            method.SetOptimizerAsLBFGSB(
                gradientConvergenceTolerance=1e-6,
                numberOfIterations=self.maximum_iterations,
                maximumNumberOfCorrections=7,
                maximumNumberOfFunctionEvaluations=self.maximum_iterations * 10,
                costFunctionConvergenceFactor=1e7,
            )
        else:
            raise ValueError("unknown optimizer")

    @staticmethod
    def _transform_to_homogeneous(transform) -> NDArray[np.float64]:
        matrix = np.asarray(transform.GetMatrix(), dtype=np.float64).reshape(2, 2)
        center = np.asarray(transform.GetCenter(), dtype=np.float64)
        translation = np.asarray(transform.GetTranslation(), dtype=np.float64)
        offset = center + translation - matrix @ center
        return np.array([
            [matrix[0, 0], matrix[0, 1], offset[0]],
            [matrix[1, 0], matrix[1, 1], offset[1]],
            [0.0, 0.0, 1.0],
        ])

    @staticmethod
    def _as_map(value, name):
        array = np.asarray(value, dtype=np.float32)
        if array.ndim != 2 or not np.isfinite(array).all():
            raise ValueError(f"{name} must be a finite HxW array")
        if float(array.max(initial=0)) > 1:
            array /= 255.0
        return np.clip(array, 0, 1)
