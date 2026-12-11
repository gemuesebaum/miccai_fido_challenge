"""Training smoke tests for the four production segmentation models.

The fast tests run each production architecture with its loss on a tiny synthetic
image, and the full training loop for one epoch, on CPU. The slow test runs the real
training launcher on six real frames from each of two scenarios; it needs data/raw and
only runs with ``pytest -m slow``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from fido_pipeline.deployment.factory import SubmissionPipelineFactory  # noqa: E402
from fido_pipeline.training import (  # noqa: E402
    MultilabelSegmentationLoss, SegmentationTrainer, TrainerConfiguration,
)

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ("forceps", "endoilluminator", "cannula")
SIZE = 64

# (submission architecture, classes, loss profile) of the four specialists
PRODUCTION_MODELS = {
    "cf_vessel_ilm": ("fundus_high_resolution", ("vessels", "ilm"), "control"),
    "cf_tools_no_ilm": ("fundus_high_resolution_tool_extent", TOOLS, "tool_extent"),
    "oct_vessel_ilm": ("oct_high_resolution", ("vessels", "ilm"), "control"),
    "oct_tools_no_ilm": ("oct_high_resolution_tool_extent", TOOLS, "tool_extent"),
}


class TinySegmentationData(torch.utils.data.Dataset):
    """Bright vertical bar = class 0, blob = last class, on noise."""

    def __init__(self, classes: int, count: int = 4) -> None:
        generator = torch.Generator().manual_seed(0)
        self.items = []
        for index in range(count):
            image = torch.rand(3, SIZE, SIZE, generator=generator) * .2
            target = torch.zeros(classes, SIZE, SIZE)
            column = 8 + 10 * index
            target[0, :, column:column + 4] = 1
            target[-1, 40:52, 20:36] = 1
            image[:, target.amax(0) > 0] += .7
            self.items.append({"input": image, "target": target, "valid": torch.ones(classes, SIZE, SIZE)})

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        return self.items[index]


def production_loss(classes: tuple[str, ...], profile: str) -> MultilabelSegmentationLoss:
    """Loss as scripts/train_production_ensemble.sh configures it."""
    tools = tuple(index for index, name in enumerate(classes) if name in TOOLS)
    extent = profile == "tool_extent"
    return MultilabelSegmentationLoss(
        class_weights=(1.,) * len(classes),
        vessel_index=0,
        vessel_cldice_weight=.1 if "vessels" in classes else 0.,
        tool_indices=tools if extent else (),
        deep_supervision_weights=(1., .5, .25, .125, .0625),
        auxiliary_cldice=False,
        structured_tool_extent_weight=.4 if extent else 0.,
        structured_tool_boundary_weight=.2 if extent else 0.,
        structured_tool_identity_weight=.2 if extent else 0.,
        structured_tool_identity_dice_weight=.2 if extent else 0.,
    )


def build(name: str):
    architecture, classes, _ = PRODUCTION_MODELS[name]
    model_class = SubmissionPipelineFactory.ARCHITECTURES[architecture]
    tool_arguments = (
        {"tool_indices": tuple(range(len(classes)))} if architecture.endswith("tool_extent") else {}
    )
    return lambda: model_class(len(classes), pretrained=False, **tool_arguments)


@pytest.mark.parametrize("name", sorted(PRODUCTION_MODELS))
def test_production_model_and_loss_backpropagate(name):
    torch.manual_seed(0)
    _, classes, profile = PRODUCTION_MODELS[name]
    model = build(name)().train()
    batch = TinySegmentationData(len(classes), count=1)[0]
    loss, _ = production_loss(classes, profile)(
        model(batch["input"][None]), batch["target"][None], batch["valid"][None],
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters() if parameter.requires_grad
    )


def test_trainer_fits_one_epoch_and_checkpoint_reloads(tmp_path):
    """Full training loop (EMA, validation, threshold calibration, checkpoints) on the tool model."""
    torch.manual_seed(0)
    name = "cf_tools_no_ilm"
    _, classes, profile = PRODUCTION_MODELS[name]
    data = TinySegmentationData(len(classes), count=2)
    loader = torch.utils.data.DataLoader(data, batch_size=2)
    trainer = SegmentationTrainer(
        build(name)(), production_loss(classes, profile),
        TrainerConfiguration(
            epochs=1, device="cpu", input_shape=(SIZE, SIZE), scheduler="cosine",
            class_names=classes, vessel_class_name=None, tool_class_names=TOOLS,
            scheduler_monitor="validation_loss",
        ),
        tmp_path,
    )
    history = trainer.fit(loader, loader)

    assert len(history) == 1
    reloaded = build(name)()
    reloaded.load_state_dict(torch.load(tmp_path / "best.pt", map_location="cpu", weights_only=False)["model"])
    with torch.no_grad():
        logits = reloaded.eval()(data[0]["input"][None])
    logits = logits["logits"] if isinstance(logits, dict) else logits
    assert logits.shape == (1, len(classes), SIZE, SIZE)


RAW = ROOT / "data" / "raw" / "Task 2"


@pytest.mark.slow
@pytest.mark.skipif(not RAW.is_dir(), reason="needs the FIDO data in data/raw")
@pytest.mark.parametrize("model", sorted(PRODUCTION_MODELS))
def test_production_training_launcher_on_real_frames(tmp_path, model):
    """One epoch of the real launcher on CPU (1-4 min per model)."""
    subset = tmp_path / "raw" / "Task 2"
    for scenario in ("Scenario_01", "Scenario_09"):
        source, destination = RAW / scenario, subset / scenario
        (destination / "iOCT Microscope" / "Volume").mkdir(parents=True)
        (destination / "Numerical").mkdir()
        (destination / "Stereo Left").mkdir()
        (destination / "iOCT Microscope" / "properties.json").symlink_to(
            source / "iOCT Microscope" / "properties.json")
        for frame in (f"{index:05d}" for index in range(6)):
            (destination / "Numerical" / f"{frame}.json").symlink_to(source / "Numerical" / f"{frame}.json")
            (destination / "Stereo Left" / frame).symlink_to(source / "Stereo Left" / frame)
            (destination / "iOCT Microscope" / "Volume" / frame).symlink_to(
                source / "iOCT Microscope" / "Volume" / frame)

    def run(command, **environment):
        result = subprocess.run(
            command, cwd=ROOT, env={**os.environ, **environment}, capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]

    masks = tmp_path / "masks"
    run([sys.executable, "scripts/prepare_semantic_mask_cache.py", "--raw", str(tmp_path / "raw"),
         "--output", str(masks)])
    run(
        ["bash", "scripts/train_production_ensemble.sh",
         "--device", "cpu", "--workers", "0", "--no-pretrained", "--batch-size", "2"],
        PYTHON=sys.executable, RAW=str(tmp_path / "raw"), MASKS=str(masks),
        OUTPUT=str(tmp_path / "out"), EPOCHS="1", SPLITS="0", MODELS=model,
    )
    assert (tmp_path / "out" / f"production_ensemble_01__{model}_convnext__split0" / "best.pt").is_file()
