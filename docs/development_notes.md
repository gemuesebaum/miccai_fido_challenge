# Development notes (technical, to be reworked)

This directory is a standalone experimental project for FIDO Task 2. It must
not import code, configuration, or data models from REMPE++. External research
repositories are isolated behind adapters under `src/fido_pipeline`.

## Current scope

The first iteration provides validated case types, structural en-face
projections, reusable visualization utilities, data preparation, and explicit
contracts for the later segmentation, matching, and registration stages.

The official FIDO reader accepts either the directory containing `Task 2/` or
`Task 2/` itself:

```python
from fido_pipeline.data import FidoDataset

dataset = FidoDataset("data/raw")
case = dataset[0]
```

The delivered Task-2 data uses OCT volumes of `128×512×512` and microscope
images of `1024×1024×3`. Shape checks are advisory by default so alternative
releases remain inspectable; pass `strict_shapes=True` to enforce this observed
contract.

## Setup

Create a dedicated CUDA 12.8/PyTorch 2.7 environment matching FIDO:

```bash
cd miccai_fido
bash scripts/create_fido_env.sh
source .venv-fido/bin/activate
```

Select the `FIDO Registration` kernel in Jupyter. The challenge runtime is
`pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime`; `Dockerfile.fido` reproduces
that base image for final compatibility testing. The project is deliberately
restricted to Python 3.11 (`>=3.11,<3.12`), and the Docker build verifies the
minor version so it cannot silently drift to Python 3.14. Codabench installs
`requirements/fido-runtime.txt`, which intentionally excludes NumPy and
PyTorch because the challenge provides both.

Challenge data must be obtained through FIDO registration. Validate a local
case or dataset directory without modifying the source data:

```bash
python scripts/prepare_data.py /path/to/downloaded/fido/data
```

Generate and save the structural projection bank for one explicit pair:

```bash
python scripts/run_projection_bank.py \
  --oct /path/to/volume.npy --fundus /path/to/fundus.png \
  --output outputs/example
```

For an official scenario directory, generate the full native en-face report:

```bash
python scripts/run_enface_case.py data/raw --index 0 --strict-shapes
```

`scripts/setup_external.py --list` prints the pinned external repositories.
Cloning is opt-in and always targets this directory's `external/` folder.

## XOCT

`OfficialXOCTBackend` wraps the volumetric generator from the external XOCT
checkout. It requires an official pretrained `latest_net_G.pth` checkpoint,
which is distributed separately through the XOCT Hugging Face repository.

```python
from fido_pipeline.enface import OfficialXOCTBackend, XOCTGenerator

backend = OfficialXOCTBackend(
    repository="external/xoct",
    checkpoint="weights/xoct/6m/latest_net_G.pth",
)
result = XOCTGenerator(backend).generate(case)
```

The adapter reproduces XOCT normalization and its 4×4 overlapping 96-pixel
sliding windows, but uses only the 3D generator. Retinal-layer masks in the
official implementation feed auxiliary projection heads and are not required
to translate the volume. XOCT remains an out-of-domain experiment because its
checkpoint was trained on clinical OCTA-500 rather than synthetic FIDO iOCT.

`3M` and `6M` denote OCTA-500 fields of view in millimetres, not model sizes.
FIDO Scenario 01 declares a nominal `50×50 mm` lateral field and `40 mm`
depth, so neither clinical checkpoint is in-domain. Start with 6M because its
field of view is closer, but compare both before selecting a model. Download
only the generator checkpoints; the discriminators are training-only:

```bash
python scripts/download_weights.py xoct-6m
python scripts/download_weights.py xoct-3m  # optional but recommended ablation
```

Once FIDO data is available, run one case with:

```bash
python scripts/run_xoct.py data/raw --index 0
```

## Coordinate convention

Official FIDO OCT is represented as `(slow_scan, axial, fast_scan)`, currently
`(128, 512, 512)`. Native structural en-face generation collapses the axial
axis and therefore returns `(slow_scan, fast_scan) = (128, 512)`. XOCT expects
axial-first input, so its adapter performs the explicit axis move and records it
in diagnostics. Readers never silently transpose a volume; every order is
declared through `VolumeGeometry`.
## Recipe benchmarks

The mask-registration track has a recipe-driven benchmark runner. Its default
registry deliberately tests large structural choices first: vessels versus all
classes, Dice refinement versus no refinement, semantic colors versus binary
union, bilateral class filtering, and rotational RoMa test-time augmentation.
Numerical thresholds and optimizer settings remain explicit in
`RecipeSpecification` for later fine sweeps or TPE-based optimization.

List the predefined recipes:

```bash
python scripts/run_mask_benchmark.py --output outputs/unused --list-recipes
```

Run or resume a GPU-server experiment. `auto` resolves to CUDA when available:

```bash
python scripts/run_mask_benchmark.py \
  --data data/fido_data \
  --roma-repository external/romav2 \
  --output outputs/coarse_001 \
  --device auto \
  --resume
```

Submit the same benchmark to the configured A100 Slurm server from the local
machine (incremental upload is enabled by default):

```bash
RUN_ID=coarse_001 scripts/remote/submit_fido_mask_benchmark.sh
```

Select recipes with a comma-separated environment variable, or use
`SAMPLE_SIZE` for a deterministic scenario-balanced smoke test:

```bash
RUN_ID=smoke SAMPLE_SIZE=20 \
RECIPES=semantic_all_classes_dice,semantic_all_classes_no_dice \
scripts/remote/submit_fido_mask_benchmark.sh
```

For refinement screening, use the completed coarse run to retain a fixed mix
of scenarios, excellent registrations, borderline registrations, failures,
and RoMa-confidence levels:

```bash
RUN_ID=screening_001 SAMPLE_SIZE=120 SAMPLE_SEED=0 \
SAMPLING_REFERENCE=outputs/coarse_246571 \
SAMPLING_REFERENCE_RECIPE=binary_union_dice \
scripts/remote/submit_fido_mask_benchmark.sh
```

The selected case IDs and stratum counts are stored once under
`benchmark_selection` in `run.json`. This subset is for comparative screening;
the winning recipes must subsequently be confirmed on all cases.

After screening, run the narrowed, resumable Optuna TPE search on the same 150
cases under three algorithm seeds:

```bash
RUN_ID=hpo_binary_001 TRIALS=50 SAMPLE_SIZE=150 \
SAMPLING_REFERENCE=outputs/coarse_246571 \
SAMPLING_REFERENCE_RECIPE=binary_union_dice \
scripts/remote/submit_fido_mask_hpo.sh
```

The continuation search varies direct RoMa mode (`turbo` or `precise`), top
match fraction (`0.45–0.70`), MAGSAC threshold (`16–24 px`), Dice iterations
(`180–320`), learning rate (`0.32–0.55`), regularization (`1e-6–1e-5`),
patience (`10–40`), and vessel weight (`4–8`). Rotation TTA stays
at 0/90/180/270 degrees; flips and finer rotations were rejected by screening.
The objective is official mean FIDO AUC over all case/seed evaluations. The
SQLite study resumes automatically when the same `RUN_ID` and study name are
reused. Every trial has a separate `trials/trial_NNNN` directory containing one
recipe file, one case JSONL, and one summary; `study.json` always identifies the
current best trial.

The remote project is kept fully separate from REMPE++ at
`$HOME/miccai_fido`; no remote REMPE++ files, environment, outputs, or external
checkouts are used.

The submitted Slurm job is defined in
`scripts/remote/run_fido_mask_benchmark.slurm`. It validates that CUDA is
actually available before running, even though the Python recipe device stays
set to `auto`.

Each case/recipe is flushed immediately to `cases.jsonl`. A case row stores
only its recipe name; complete recipe settings are stored once per run in
`run.json`, never duplicated across cases. Case records contain the
initial, final, and reference homographies, source corners, accuracy metrics,
RoMa and Dice diagnostics, stage timing, full case wall time, and peak GPU
memory. Dense per-iteration loss histories and inlier masks are omitted from
the benchmark log. `run.json` records total run time, resolved devices, environment, GPU,
CUDA, git commit, and complete recipe specifications.

Recipes run sequentially over the complete dataset rather than being
interleaved case-by-case. During each recipe, one compact progress line is
printed every 50 cases and again when that recipe finishes. It reports that
strategy's running percentage at or below 20 pixels, mean AUC, accumulated
case time, and mean time per case. Change the cadence with
`--progress-interval`; use `0` to disable it.

Create a compact summary after downloading a run:

```bash
python scripts/analyze_mask_benchmark.py outputs/coarse_001 \
  --output outputs/coarse_001/summary.json
```

## Segmentation training

Training code is isolated under `src/fido_pipeline/training`. Fundus and OCT
use independent ConvNeXt-Tiny U-Net models. The primary OCT dataset now reads
the native integer segmentation volume and collapses every nonzero label into
an independent en-face channel. The previous homography-derived microscope
targets remain available as a control. The volume is never expanded to
`512×512×512`: projections operate natively, and only collapsed 2D inputs and
targets are resized to `512×512` inside the trainer.

Prepare targets after placing all scenarios under `data/raw/Task 2`:

```bash
python scripts/prepare_oct_training_targets.py \
  --raw data/raw \
  --output data/training/oct_targets
```

First validate several inverse warps interactively in
`notebooks/12_validate_oct_training_targets.ipynb`. To extract them remotely
when raw data is already present under `$HOME/miccai_fido/data/raw`:

```bash
scripts/remote/submit_prepare_oct_targets.sh
```

For the first incremental upload of the raw PNG tree, explicitly use
`UPLOAD_RAW=1`; later submissions should leave it at its default `0`:

```bash
UPLOAD_RAW=1 scripts/remote/submit_prepare_oct_targets.sh
```

`InMemoryOCTProjectionDataset` subsequently loads the extracted native-grid
targets and eagerly caches STD, mean, and inverted P10-shadow projections in
RAM. Raw OCT volumes are released immediately after projection.

Raw en-face images require an explicit horizontal orientation correction after
inverse warping. This is enabled by default and recorded in the target
manifest. After changing orientation conventions, regenerate existing targets
with `--overwrite`.

The usual raw `ilm.png` convention is inverted relative to every other class:
black denotes ILM foreground and white denotes background. ILM is decoded
intrinsically as the smaller of its two binary regions. Normal black foreground
is inverted; an already-correct minority white foreground is retained and
emits a warning. Per-case `inverted_source_classes` and
`annotation_convention_flags` are stored in the manifest.

Train the cheap fixed-projection control or the hybrid raw-volume model:

```bash
python scripts/train_segmentation.py oct_projection \
  --validation-scenarios Scenario_08 --output outputs/training/oct_projection

python scripts/train_segmentation.py oct_hybrid \
  --validation-scenarios Scenario_08 --output outputs/training/oct_hybrid
```

The primary model uses the directly cached three-channel en-face input and the
true native OCT labels:

```bash
python scripts/train_segmentation.py oct_native_enface \
  --validation-scenarios Scenario_09 --test-scenarios Scenario_10 \
  --output outputs/training/oct_native_enface
```

It uses an ImageNet-pretrained ConvNeXt-Tiny encoder and multiscale U-Net
decoder. All layers train from epoch one with encoder LR `1e-4` and decoder LR
`5e-4`. GPU augmentation jointly resizes and warps projections, labels, and the
validity mask, then applies OCT intensity/artifact perturbations only to the
input. Projection sampling is 70% `[STD, mean, P10]` and 10% each for repeated
STD, mean, and P10. Every epoch validates all four modes; the full stack remains
the checkpoint-selection mode.
Validation history reports Dice for every native integer label. Label 3 is the
confirmed vessel correspondence and label 12 the confirmed forceps
correspondence, so best-model selection uses their vessel/topology/tool score.
After early stopping, `best.pt` is automatically restored and evaluated once
on the held-out test scenario. The result is written to `test.json` and copied
into `run.json`.

Submit it to the A100 server after target extraction:

```bash
RUN_ID=oct_native_v1 VALIDATION_SCENARIOS=Scenario_09 TEST_SCENARIOS=Scenario_10 \
scripts/remote/submit_train_oct_segmentation.sh
```

For ten scenarios this produces the requested 8/1/1 split: Scenario 09 is used
only for validation/checkpoint selection, Scenario 10 is touched only by the
final test, and the remaining eight scenarios train the model.

Upload the raw PNG tree independently and resume safely after interruptions:

```bash
scripts/remote/upload_fido_raw.sh
```

If the shared Google Drive folder is publicly readable, download it directly
on the remote host instead:

```bash
scripts/remote/download_fido_raw_gdrive.sh
```

This uses `gdown` through `uvx`, resumes partial downloads, never deletes
existing data, and deliberately fails rather than accepting a folder truncated
by Google Drive's anonymous listing limits. Restricted folders require a
one-time authenticated `rclone` setup instead.

PNG files are already compressed, so rsync deliberately avoids another local
archive/compression pass. Re-running the command transfers only missing or
changed data. Download one completed run with:

```bash
scripts/remote/download_training_run.sh oct_native_v1
```

Each training directory is self-contained: `run.json` stores configuration,
environment, Git commit, exact train/validation case IDs, cache information,
status, and best score; `metrics.jsonl` stores one durable row per epoch;
`history.json` is the convenient complete history; `tensorboard/` contains
event files; and `best.pt`/`latest.pt` contain reproducible checkpoints. View
all downloaded runs together with:

```bash
tensorboard --logdir outputs/training
```

Run the exact projection/model path locally on CPU and optionally save both
512-square and native-grid probabilities:

```bash
python scripts/run_oct_segmentation_inference.py \
  --checkpoint outputs/training/oct_native_v1/best.pt \
  --raw data/raw --case-index 0 --device cpu \
  --output outputs/inference/example.npz
```

Inference timing includes creation of STD, mean, and P10 projections. CPU is
the default, but its compliance with the FIDO time budget must be established
by benchmarking the target machine.
