# MICCAI FIDO registration track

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
