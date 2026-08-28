#!/usr/bin/env python3
"""Download explicitly selected public model weights into the local weights folder."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen


MODELS = {
    "xoct-3m": (
        "https://huggingface.co/pooyakhosravi/xoct/resolve/main/"
        "checkpoints_3M/xoct_gn_3M/latest_net_G.pth?download=true",
        Path("weights/xoct/3m/latest_net_G.pth"),
    ),
    "xoct-6m": (
        "https://huggingface.co/pooyakhosravi/xoct/resolve/main/"
        "checkpoints_6M/xoct_gn_6M/latest_net_G.pth?download=true",
        Path("weights/xoct/6m/latest_net_G.pth"),
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=sorted(MODELS))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    url, relative_destination = MODELS[args.model]
    destination = Path(__file__).resolve().parents[1] / relative_destination
    if destination.exists() and not args.force:
        print(f"Already present: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "fido-pipeline/0.1"})
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            with urlopen(request) as response:
                shutil.copyfileobj(response, temporary)
            temporary_path.replace(destination)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise
    print(f"Downloaded {args.model}: {destination}")


if __name__ == "__main__":
    main()

