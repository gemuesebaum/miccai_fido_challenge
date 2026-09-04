"""Reusable construction and validation of a four-specialist FIDO submission."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import torch

from .bundle import SubmissionBundleBuilder


@dataclass(frozen=True, slots=True)
class SpecialistRun:
    directory: Path
    architecture: str
    checkpoint: str = "best.pt"

    def resolve_checkpoint(self) -> Path:
        candidates = (self.directory / self.checkpoint, self.directory / "best.pt",
                      self.directory / "final_ema.pt")
        for candidate in dict.fromkeys(candidates):
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"no checkpoint found in {self.directory}")


@dataclass(frozen=True, slots=True)
class FourSpecialistSubmission:
    fundus_vessels: SpecialistRun
    fundus_tools: SpecialistRun
    oct_vessels: SpecialistRun
    oct_tools: SpecialistRun
    recipe: str = "hpo_winner_auc06740"
    adaptive_registration: dict = field(default_factory=lambda: {
        "enabled": True,
        "minimum_vessel_pixels": 100,
        "minimum_tool_pixels": 200,
        "tool_discovery_dilation_px": 50,
        "tool_guided_crop_shape": [512, 512],
        "tool_only_crop_shape": [256, 256],
        "verbose": False,
    })


class FidoSubmissionPreparer:
    """Build the model bundle and an offline, root-correct challenge ZIP."""

    ROMA_WEIGHT = "romav2.0.1.pt"
    DINO_CACHE = "facebookresearch_dinov3_adc254450203739c8149213a7a69d8d905b4fcfa"

    def __init__(self, project_root: str | Path) -> None:
        self.root = Path(project_root).resolve()

    def prepare(
        self, specification: FourSpecialistSubmission, *, destination: str | Path,
        torch_hub: str | Path | None = None,
    ) -> Path:
        destination = Path(destination).resolve()
        hub = Path(torch_hub).resolve() if torch_hub else self.root / "weights/torch/hub"
        checkpoints = {
            name: run.resolve_checkpoint() for name, run in self._runs(specification).items()
        }
        self._validate_specialists(checkpoints)
        configuration = {
            "registration_recipe": specification.recipe,
            "adaptive_registration": dict(specification.adaptive_registration),
            "oct_class_mapping": {
                "vessels": "vessels", "ilm": "ilm", "forceps": "forceps",
                "endoilluminator": "endoilluminator", "cannula": "cannula",
            },
        }
        builder = SubmissionBundleBuilder(configuration=configuration)
        builder.add_fundus(checkpoints["fundus_vessels"], architecture=specification.fundus_vessels.architecture)
        builder.add_fundus(checkpoints["fundus_tools"], architecture=specification.fundus_tools.architecture)
        builder.add_oct(checkpoints["oct_vessels"], architecture=specification.oct_vessels.architecture)
        builder.add_oct(checkpoints["oct_tools"], architecture=specification.oct_tools.architecture)

        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="fido_submission_") as temporary:
            stage = Path(temporary)
            builder.save(stage / "model_1.pth")
            self._stage_runtime(stage, hub)
            manifest = {
                "schema_version": 1,
                "checkpoints": {name: str(path) for name, path in checkpoints.items()},
                "architectures": {
                    name: run.architecture for name, run in self._runs(specification).items()
                },
                "configuration": configuration,
            }
            (stage / "submission_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
                for path in sorted(stage.rglob("*")):
                    if path.is_file():
                        archive.write(path, path.relative_to(stage))
        self.validate(destination)
        return destination

    def _stage_runtime(self, stage: Path, hub: Path) -> None:
        for name in ("inference.py", "requirements.txt"):
            shutil.copy2(self.root / "submission" / name, stage / name)
        shutil.copytree(self.root / "src/fido_pipeline", stage / "src/fido_pipeline",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copytree(self.root / "external/romav2", stage / "external/romav2",
                        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "tests", "benchmarks"))
        weight = hub / "checkpoints" / self.ROMA_WEIGHT
        dino = hub / self.DINO_CACHE
        if not weight.is_file():
            raise FileNotFoundError(f"offline RoMaV2 weight missing: {weight}")
        if not (dino / "hubconf.py").is_file():
            raise FileNotFoundError(f"offline DINOv3 Torch Hub source missing: {dino}")
        (stage / "torch_hub/checkpoints").mkdir(parents=True, exist_ok=True)
        shutil.copy2(weight, stage / "torch_hub/checkpoints" / self.ROMA_WEIGHT)
        shutil.copytree(dino, stage / "torch_hub" / self.DINO_CACHE,
                        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "notebooks"))

    @staticmethod
    def _runs(specification):
        return {name: getattr(specification, name) for name in (
            "fundus_vessels", "fundus_tools", "oct_vessels", "oct_tools",
        )}

    @staticmethod
    def _validate_specialists(checkpoints: dict[str, Path]) -> None:
        # Two co-existing class splits: the original vessels-only /
        # tools+ilm split (older control_*/hybrid_specialists_* runs), and
        # the current vessel+ilm / tools-no-ilm split (hierarchy_redesign_01,
        # background_softmax_01, ...) this pipeline's registration decision
        # tree (RegistrationEvidenceAnalyzer's bilateral ILM handling) is
        # built around. Both remain valid so older runs still package.
        expected = {
            "fundus_vessels": ({"vessels"}, {"vessels", "ilm"}),
            "oct_vessels": ({"vessels"}, {"vessels", "ilm"}),
            "fundus_tools": (
                {"ilm", "forceps", "endoilluminator", "cannula"},
                {"forceps", "endoilluminator", "cannula"},
                {"forceps", "cannula"},
            ),
            # Native OCT semantics contain no endoilluminator examples, but a
            # future model may expose the canonical empty/learned channel.
            "oct_tools": (
                {"ilm", "forceps", "cannula"},
                {"ilm", "forceps", "endoilluminator", "cannula"},
                {"forceps", "cannula"},
                {"forceps", "endoilluminator", "cannula"},
            ),
        }
        for name, checkpoint in checkpoints.items():
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            classes = set(payload.get("configuration", {}).get("class_names", ()))
            if classes not in expected[name]:
                choices = [sorted(choice) for choice in expected[name]]
                raise ValueError(f"{name} classes {sorted(classes)} not in {choices}")
            if "model" not in payload:
                raise ValueError(f"checkpoint has no model state: {checkpoint}")

    @classmethod
    def validate(cls, archive_path: str | Path) -> None:
        with zipfile.ZipFile(archive_path) as archive:
            names = set(archive.namelist())
            required = {
                "inference.py", "requirements.txt", "model_1.pth",
                "submission_manifest.json",
                f"torch_hub/checkpoints/{cls.ROMA_WEIGHT}",
                f"torch_hub/{cls.DINO_CACHE}/hubconf.py",
            }
            missing = required - names
            if missing:
                raise RuntimeError(f"submission archive is incomplete: {sorted(missing)}")
