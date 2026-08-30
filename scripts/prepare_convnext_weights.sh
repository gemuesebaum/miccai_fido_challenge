#!/usr/bin/env bash
# Download and verify TorchVision's ConvNeXt-Tiny ImageNet checkpoint locally.

set -Eeuo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DESTINATION="${DESTINATION:-$PROJECT_ROOT/weights/torch/hub/checkpoints/convnext_tiny-983f1562.pth}"
URL="https://download.pytorch.org/models/convnext_tiny-983f1562.pth"
EXPECTED_PREFIX="983f1562"

mkdir -p "$(dirname "$DESTINATION")"
if [[ ! -f "$DESTINATION" ]]; then
  command -v curl >/dev/null || { echo "curl is required" >&2; exit 1; }
  curl --fail --location --retry 5 --continue-at - "$URL" --output "$DESTINATION"
fi
ACTUAL="$(sha256sum "$DESTINATION" | cut -d' ' -f1)"
[[ "$ACTUAL" == "$EXPECTED_PREFIX"* ]] || {
  echo "Checkpoint hash mismatch: expected prefix $EXPECTED_PREFIX, got $ACTUAL" >&2
  exit 1
}
echo "Verified $DESTINATION"
echo "SHA256=$ACTUAL"
