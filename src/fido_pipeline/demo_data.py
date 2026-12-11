"""Data access for the demo notebooks: frames, geometry, the metric and cached model runs.

Plotting lives in ``fido_pipeline.visualization.demo``; this module only loads and computes.

Kept next to the notebooks on purpose: these are presentation utilities, not part of
the registration pipeline in ``src/fido_pipeline``.
"""

from __future__ import annotations

import json
import os
import pickle
import warnings
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
# RoMa v2 and its DINOv3 backbone load through torch.hub: point it at the local copies
# so the notebooks run offline.
os.environ.setdefault("TORCH_HOME", str(ROOT / "weights/torch"))
# RoMa asks for CUDA autocast; on a CPU-only machine torch warns and falls back, which is fine.
warnings.filterwarnings("ignore", message="User provided device_type of 'cuda'")

DATA = ROOT / "data/raw"
PROJECTION_CACHE = ROOT / "data/processed/oct_projections_mean_std_max"
BENCHMARKS = ROOT / "outputs/benchmarks"
DEMO = ROOT / "notebooks/demo"
MEDIA = DEMO / "media"
CACHE = DEMO / "cache"
TRAINING = ROOT / "outputs/training"
SEMANTIC_MASKS = ROOT / "data/processed/semantic_masks_v1"
V1_BENCHMARK = "v1_production_ensemble_full_20260908"

ENFACE_SIZE = 512
FUNDUS_SIZE = 1024

# FIDO homographies map normalized OCT coordinates, in which the en-face spans [-1, 1]^2,
# to fundus pixels. Prepending this matrix makes them act on en-face pixels instead.
ENFACE_PIXELS_TO_NORMALIZED = np.array([
    [2 / ENFACE_SIZE, 0, -1],
    [0, 2 / ENFACE_SIZE, -1],
    [0, 0, 1],
])
FULL_FIELD = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
SCORED_SQUARE = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)

# Fundus annotation classes: file name in Segmentation/ -> (label, RGB colour 0-255)
# Drawn in this order: the ILM covers most of the retina, so it goes first as a dark background.
MASK_CLASSES = {
    "ilm": ("ILM (retina surface)", (70, 70, 70)),
    "arteriesorveins": ("vessels", (0, 230, 230)),
    "forceps": ("forceps", (235, 40, 40)),
    "cannula": ("cannula", (60, 110, 255)),
    "endoilluminator": ("endoilluminator", (40, 200, 70)),
}


# The five classes the pipeline predicts, in its channel order, with the same colours.
CLASS_NAMES = ("vessels", "ilm", "forceps", "endoilluminator", "cannula")
CLASS_COLOURS = {
    "vessels": MASK_CLASSES["arteriesorveins"][1],
    "ilm": MASK_CLASSES["ilm"][1],
    "forceps": MASK_CLASSES["forceps"][1],
    "endoilluminator": MASK_CLASSES["endoilluminator"][1],
    "cannula": MASK_CLASSES["cannula"][1],
}


def normalise(image, low=1, high=99):
    lo, hi = np.percentile(image, (low, high))
    return np.clip((image - lo) / (hi - lo + 1e-9), 0, 1).astype(np.float32)


def project(H, points):
    points = np.column_stack([points, np.ones(len(points))])
    projected = (np.asarray(H, dtype=np.float64) @ points.T).T
    return projected[:, :2] / projected[:, 2:3]


def case_dir(scenario: str) -> Path:
    return DATA / "Task 2" / scenario


def frame_ids(scenario: str) -> list[str]:
    return sorted(p.stem for p in (case_dir(scenario) / "Numerical").glob("*.json"))


def fundus_image(scenario: str, frame: str) -> np.ndarray:
    return np.asarray(Image.open(case_dir(scenario) / "Stereo Left" / frame / "microscope.png").convert("RGB"))


def ground_truth(scenario: str, frame: str) -> np.ndarray:
    data = json.loads((case_dir(scenario) / "Numerical" / f"{frame}.json").read_text())
    return np.asarray(data["Ground Truth"]["Task 2"], dtype=np.float64)


def keypoints(scenario: str, frame: str) -> dict[str, dict[str, np.ndarray]]:
    data = json.loads((case_dir(scenario) / "Numerical" / f"{frame}.json").read_text())
    return {
        tool: {name: np.asarray(xy, dtype=float) for name, xy in points.items() if xy is not None}
        for tool, points in data["Keypoints"].items()
        if tool not in ("Vasculature", "iOCT Microscope Crosshair")
    }


def enface_from_cache(scenario: str, frame: str) -> np.ndarray:
    """Mean-over-depth en-face, 512 x 512, identical to the pipeline's live projection."""
    stored = np.load(PROJECTION_CACHE / scenario / f"{frame}.npz")
    mean = stored["projections"][list(stored["projection_names"]).index("full_mean")].astype(np.float32)
    return normalise(cv2.resize(mean, (ENFACE_SIZE, ENFACE_SIZE), interpolation=cv2.INTER_LINEAR))


def annotation_rgb(scenario: str, frame: str) -> np.ndarray:
    """All fundus annotation masks of one frame as one colour image on black."""
    canvas = np.zeros((FUNDUS_SIZE, FUNDUS_SIZE, 3), dtype=np.uint8)
    for file_name, (_, colour) in MASK_CLASSES.items():
        path = case_dir(scenario) / "Stereo Left" / frame / "Segmentation" / f"{file_name}.png"
        if path.exists():
            canvas[np.asarray(Image.open(path)) > 0] = colour
    return canvas


def warp_enface(fundus: np.ndarray, enface: np.ndarray, H_normalized, alpha=0.65) -> np.ndarray:
    """Fundus image (float 0-1) with the en-face blended in at a FIDO homography."""
    H_pixels = np.asarray(H_normalized) @ ENFACE_PIXELS_TO_NORMALIZED
    size = fundus.shape[1::-1]
    warped = cv2.warpPerspective(enface, H_pixels, size)
    inside = cv2.warpPerspective(np.ones_like(enface), H_pixels, size) > 0.5
    canvas = fundus.astype(np.float32) / 255
    canvas[inside] = (1 - alpha) * canvas[inside] + alpha * warped[inside, None]
    return canvas


# ---------------------------------------------------------------- metric and benchmark

def corner_error(H_predicted, H_reference) -> tuple[float, np.ndarray]:
    """Challenge corner error: mean distance of the four mapped corners of [0, 1]^2."""
    distances = np.linalg.norm(project(H_predicted, SCORED_SQUARE) - project(H_reference, SCORED_SQUARE), axis=1)
    return float(distances.mean()), distances


def auc(errors, max_threshold=20) -> float:
    errors = np.asarray(errors, dtype=float)
    return float(np.mean([(errors <= t).mean() for t in range(max_threshold + 1)]))


def load_benchmark(name: str = V1_BENCHMARK) -> dict[str, dict]:
    """Stored benchmark rows by case id ("Scenario_03_00010")."""
    with (BENCHMARKS / name / "cases.jsonl").open() as handle:
        return {row["case_id"]: row for row in map(json.loads, handle)}


def benchmark_error(row: dict) -> float:
    """Corner error of a stored benchmark row; inf when the pipeline returned nothing."""
    if row.get("final_homography") is None:
        return float("inf")
    return corner_error(np.array(row["final_homography"]), np.array(row["reference_homography"]))[0]


# ---------------------------------------------------------------- segmentation

def colour_mask(mask: np.ndarray, class_names=CLASS_NAMES) -> np.ndarray:
    """C x H x W boolean masks -> H x W x 3 uint8 image, later classes drawn on top."""
    canvas = np.zeros((*mask.shape[1:], 3), dtype=np.uint8)
    for name, channel in zip(class_names, mask):
        canvas[channel > 0] = CLASS_COLOURS[name]
    return canvas


def ground_truth_masks(scenario: str, frame: str) -> dict[str, np.ndarray]:
    """Training targets of one frame: fundus (5, 1024, 1024) and native OCT (5, 128, 512).

    The OCT masks come from the label volume shipped with the OCT data and are in the
    orientation of the en-face from ``enface_from_cache``.
    """
    case_id = f"{scenario}_{frame}"
    masks = {}
    for modality in ("fundus", "oct"):
        with np.load(SEMANTIC_MASKS / f"{modality}_masks.npz") as data:
            index = list(map(str, data["case_ids"])).index(case_id)
            masks[modality] = np.unpackbits(
                data["masks_packed"][index], axis=-1, count=int(data["original_width"]), bitorder="little",
            ).astype(bool)
    return masks


def dice(prediction: np.ndarray, target: np.ndarray) -> float:
    """Dice of two boolean masks; nan when the class is absent from both."""
    total = prediction.sum() + target.sum()
    return float("nan") if total == 0 else float(2 * (prediction & target).sum() / total)


SEGMENTATION_TASKS = {
    # pipeline slot -> training run of split 0
    "cf_vessel_ilm": "production_ensemble_01__cf_vessel_ilm_convnext__split0",
    "cf_tools": "production_ensemble_01__cf_tools_no_ilm_convnext__split0",
    "oct_vessel_ilm": "production_ensemble_01__oct_vessel_ilm_convnext__split0",
    "oct_tools": "production_ensemble_01__oct_tools_no_ilm_convnext__split0",
}


def run_info(slot: str) -> dict:
    return json.loads((TRAINING / SEGMENTATION_TASKS[slot] / "run.json").read_text())


def split0_validation_cases() -> set[str]:
    """Frames that the split-0 models never trained on (the same 120 for all four tasks)."""
    return set(run_info("cf_vessel_ilm")["validation_case_ids"])


def single_model_recipe(device: str = "cpu"):
    """The v1 production recipe with one model (split 0) per segmentation slot.

    The submitted pipeline averages three splits per slot; on a CPU one model keeps the
    demo fast. Registration (branches, RoMa v2, filters, refinement) is unchanged.
    """
    from fido_pipeline.deployment.pipeline_recipe import SegmenterSpec, default_fido_pipeline_recipe
    from fido_pipeline.deployment.production_recipe import (
        PRODUCTION_KEEP_LARGEST_COMPONENT, PRODUCTION_POSTPROCESSING, PRODUCTION_THRESHOLD,
    )

    specs = {slot: SegmenterSpec(run=TRAINING / run, checkpoint="best", threshold=PRODUCTION_THRESHOLD)
             for slot, run in SEGMENTATION_TASKS.items()}
    recipe = default_fido_pipeline_recipe(
        "v1_single_model_demo", **specs, roma_repository=ROOT / "external/romav2", device=device,
        postprocessing=PRODUCTION_POSTPROCESSING, keep_largest_component=PRODUCTION_KEEP_LARGEST_COMPONENT,
    )
    recipe.verbose = False
    return recipe


def cached(name: str, compute, recompute: bool = False):
    """Pickle the result of ``compute()`` under cache/<name>.pkl; reuse it on the next run."""
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{name}.pkl"
    if path.exists() and not recompute:
        with path.open("rb") as handle:
            return pickle.load(handle)
    value = compute()
    with path.open("wb") as handle:
        pickle.dump(value, handle)
    return value


def load_case(scenario: str, frame: str):
    """The raw FIDO case (OCT volume, fundus image, ground truth) of one frame."""
    from fido_pipeline.data.fido_dataset import FidoDataset

    dataset = FidoDataset(DATA)
    reference = next(r for r in dataset.references if r.scenario == scenario and r.frame_id == frame)
    return dataset.load(reference)


def segment_frame(scenario: str, frame: str, recompute: bool = False) -> dict:
    """Fundus and OCT ``MaskPrediction`` of one frame from the single-model providers (cached)."""
    def compute():
        fundus_provider, oct_provider = single_model_recipe().build_providers()
        case = load_case(scenario, frame)
        return {"fundus": fundus_provider.provide(case.microscope_image),
                "oct": oct_provider.provide(case.oct_volume)}

    return cached(f"segmentation_{scenario}_{frame}", compute, recompute)


def registration_pipeline():
    """The v1 registration stage alone (decision tree, RoMa v2, filters, refinement), no segmenters."""
    from fido_pipeline.deployment.pipeline import FidoRegistrationPipeline

    return FidoRegistrationPipeline(
        fundus_mask_provider=None, oct_mask_provider=None,
        registration_pipeline=single_model_recipe().build_registration_pipeline(),
    )


def register_frame(scenario: str, frame: str, recompute: bool = False) -> dict:
    """Register the cached masks of one frame; keeps the result and the decision trace (cached)."""
    def compute():
        masks = segment_frame(scenario, frame)
        pipeline = registration_pipeline()
        result = pipeline.register_masks(masks["fundus"], masks["oct"])
        trace = pipeline.registration_pipeline.last_trace
        return {"result": result, "evidence": trace.evidence, "plan": trace.plan,
                "matching_pair": trace.matching_pair}

    return cached(f"registration_{scenario}_{frame}", compute, recompute)


def mask_to_fido(H_mask, fundus_prediction, oct_prediction) -> np.ndarray:
    """A homography between the mask frames -> the FIDO convention (normalized OCT -> fundus pixels)."""
    H = np.linalg.inv(fundus_prediction.source_to_mask) @ np.asarray(H_mask) @ oct_prediction.source_to_mask
    return H / H[2, 2]


# ---------------------------------------------------------------- one frame

SCENARIOS = tuple(f"Scenario_{index:02d}" for index in range(1, 11))


@dataclass(eq=False)
class Frame:
    """One FIDO frame; images, annotations and model results are loaded on first access."""

    scenario: str
    frame_id: str

    @property
    def name(self) -> str:
        return f"{self.scenario} {self.frame_id}"

    @property
    def case_id(self) -> str:
        return f"{self.scenario}_{self.frame_id}"

    @cached_property
    def fundus(self) -> np.ndarray:
        return fundus_image(self.scenario, self.frame_id)

    @cached_property
    def enface(self) -> np.ndarray:
        return enface_from_cache(self.scenario, self.frame_id)

    @cached_property
    def ground_truth(self) -> np.ndarray:
        return ground_truth(self.scenario, self.frame_id)

    @cached_property
    def keypoints(self) -> dict:
        return keypoints(self.scenario, self.frame_id)

    @cached_property
    def annotation(self) -> np.ndarray:
        return annotation_rgb(self.scenario, self.frame_id)

    @cached_property
    def training_labels(self) -> dict[str, np.ndarray]:
        return ground_truth_masks(self.scenario, self.frame_id)

    @cached_property
    def projections(self) -> dict[str, np.ndarray]:
        """The three native 128 x 512 OCT projections (mean, std, max over depth)."""
        stored = np.load(PROJECTION_CACHE / self.scenario / f"{self.frame_id}.npz")
        names = list(stored["projection_names"])
        return {name: stored["projections"][names.index(f"full_{name}")].astype(np.float32)
                for name in ("mean", "std", "max")}

    @property
    def oct_volume(self) -> np.ndarray:
        return load_case(self.scenario, self.frame_id).oct_volume

    @property
    def tools(self) -> list[str]:
        data = json.loads((case_dir(self.scenario) / "Numerical" / f"{self.frame_id}.json").read_text())
        return sorted(tool.lower() for tool in data["Surgical Tool"])

    @property
    def is_split0_validation(self) -> bool:
        return self.case_id in split0_validation_cases()

    def segmentation(self, recompute: bool = False) -> dict:
        return segment_frame(self.scenario, self.frame_id, recompute)

    def registration(self, recompute: bool = False) -> RegistrationRun:
        return RegistrationRun(self, register_frame(self.scenario, self.frame_id, recompute))

    def error(self, homography) -> float:
        return corner_error(homography, self.ground_truth)[0]


def sequence(scenario: str) -> list[Frame]:
    return [Frame(scenario, frame) for frame in frame_ids(scenario)]


class RegistrationRun:
    """The registration stage on the cached masks of one frame, with everything it computed."""

    def __init__(self, frame: Frame, stored: dict) -> None:
        self.frame = frame
        self.result = stored["result"]
        self.plan = stored["plan"]
        self.evidence = stored["evidence"]
        self.matching_pair = stored["matching_pair"]
        self.registration = self.result.registration
        self.masks = frame.segmentation()

    @property
    def homography(self) -> np.ndarray:
        """Final prediction in the FIDO convention."""
        return self.result.homography

    @property
    def initial_homography(self) -> np.ndarray:
        """The robust fit before refinement, in the FIDO convention."""
        return self.to_fido(self.registration.initial.homography)

    def to_fido(self, H_mask) -> np.ndarray:
        return mask_to_fido(H_mask, self.masks["fundus"], self.masks["oct"])

    @property
    def raw_matches(self):
        return self.registration.correspondences

    @property
    def filtered_matches(self):
        return self.registration.filtered_correspondences

    @property
    def crop(self) -> dict | None:
        return self.raw_matches.diagnostics.get("fundus_tool_tip_crop")

    @property
    def crop_box(self) -> tuple[int, int, int, int] | None:
        return None if self.crop is None else tuple(int(v) for v in self.crop["crop_xyxy_full"])

    @cached_property
    def rendered(self):
        """Both mask sets rendered as colour images, as RoMa sees them."""
        from fido_pipeline.mask_registration import SemanticColorRepresentation

        return SemanticColorRepresentation(moving_shape=(512, 512)).build(self.matching_pair)

    def describe(self) -> None:
        self.describe_plan()
        self.describe_matches()
        self.describe_fit()

    def describe_plan(self) -> None:
        print(f"branch:          {self.plan.branch} - {self.plan.reason}")
        print(f"active classes:  {', '.join(self.plan.active_classes)}")
        print(f"vessel pixels:   fundus {self.evidence.fixed_vessel_pixels}, OCT {self.evidence.moving_vessel_pixels}")

    def describe_matches(self) -> None:
        print(f"rotation chosen: {self.raw_matches.diagnostics['selected_augmentation']}")
        print(f"correspondences: {len(self.raw_matches.confidence)} from RoMa, "
              f"{len(self.filtered_matches.confidence)} after filtering")

    def describe_fit(self) -> None:
        fit = self.registration.initial.diagnostics
        if "inlier_mask" in fit:
            inliers = np.asarray(fit["inlier_mask"])
            print(f"MAGSAC inliers:  {inliers.sum()} of {len(inliers)} ({inliers.mean():.0%}), "
                  f"mean reprojection error {fit['mean_inlier_reprojection_error']:.1f} px")
        if "scale" in fit:
            print(f"similarity fit:  scale {fit['scale']:.3f}, rotation {fit['rotation_degrees']:.1f} deg")
        print(f"corner error:    {self.frame.error(self.initial_homography):.2f} px before refinement, "
              f"{self.frame.error(self.homography):.2f} px final")


def direct_roma_matches(frame: Frame, recompute: bool = False):
    """RoMa v2 run directly on the fundus image and the en-face, without segmentation (cached)."""
    from fido_pipeline.matching import MatchResult

    def compute():
        from fido_pipeline.matching import RoMaV2Matcher

        matcher = RoMaV2Matcher(repository=ROOT / "external/romav2", setting="turbo", num_correspondences=2000)
        result = matcher.match(frame.fundus, (frame.enface * 255).astype(np.uint8))
        return result.points_fixed, result.points_moving, result.confidence

    fixed, moving, confidence = cached(f"direct_roma_{frame.case_id}", compute, recompute)
    return MatchResult(fixed, moving, confidence, method="romav2_direct", runtime_ms=0.0)


def describe_direct_matches(frame: Frame, matches) -> None:
    """Share of matches consistent with the ground truth, and the homography fitted to all of them."""
    H_gt_pixels = frame.ground_truth @ ENFACE_PIXELS_TO_NORMALIZED
    correct = np.linalg.norm(project(H_gt_pixels, matches.points_moving) - matches.points_fixed, axis=1) < 20
    H, _ = cv2.findHomography(matches.points_moving, matches.points_fixed, cv2.USAC_MAGSAC, 20.0)
    H = H @ np.linalg.inv(ENFACE_PIXELS_TO_NORMALIZED)
    print(f"{len(correct)} matches, {correct.mean():.0%} within 20 px of the ground truth; "
          f"MAGSAC fit on them: corner error {frame.error(H):.0f} px")


def describe_prediction(frame: Frame, result) -> None:
    print("homography (normalized OCT -> fundus pixels):")
    print(np.array2string(result.homography, precision=3, suppress_small=True))
    print(f"\ncorner error: {frame.error(result.homography):.2f} px")
    print("branch:", result.registration.diagnostics["decision_branch"])
    print("\nruntime on this CPU:")
    for stage, ms in result.diagnostics["stage_runtime_ms"].items():
        print(f"  {stage:<18}{ms / 1e3:6.1f} s")
    print(f"  {'total':<18}{result.runtime_ms / 1e3:6.1f} s")


def describe_segmentation_models() -> None:
    inputs = {
        "cf_vessel_ilm": ("fundus · vessels + ILM", "512 × 512 patches of the 1024 × 1024 image"),
        "cf_tools": ("fundus · instruments", "whole 1024 × 1024 image"),
        "oct_vessel_ilm": ("OCT · vessels + ILM", "whole 128 × 512 en-face, 3 projections"),
        "oct_tools": ("OCT · instruments", "whole 128 × 512 en-face, 3 projections"),
    }
    print(f"{'model':<24}{'classes':<36}{'input':<46}{'parameters':>10}{'epochs':>8}")
    for slot, (label, model_input) in inputs.items():
        info = run_info(slot)
        print(f"{label:<24}{', '.join(info['class_names']):<36}{model_input:<46}"
              f"{info['model_parameters'] / 1e6:>9.1f}M{info['completed_epochs']:>8}")
