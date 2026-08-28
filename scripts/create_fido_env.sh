#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${PROJECT_DIR}/.venv-fido"

uv venv --python 3.11 --managed-python "${ENV_DIR}"
uv pip install --python "${ENV_DIR}/bin/python" \
  --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.7.0 torchvision==0.22.0
uv pip install --python "${ENV_DIR}/bin/python" \
  -e "${PROJECT_DIR}[dev,notebook,roma,lightglue,vascx]"
"${ENV_DIR}/bin/python" -m ipykernel install \
  --user --name fido-registration --display-name "FIDO Registration"

echo "Environment ready: ${ENV_DIR}"
echo "Activate with: source ${ENV_DIR}/bin/activate"
