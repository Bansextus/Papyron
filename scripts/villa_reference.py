"""Prepare a bounded Zarr input and invoke a separately installed Villa reference CLI."""

import argparse
import shutil
import subprocess
from pathlib import Path

import zarr


def command(volume, output, device):
    return [
        "vesuvius.predict",
        "--model_path",
        str(Path("models").resolve()),
        "--model_type",
        "nnunet",
        "--input_dir",
        str(volume),
        "--output_dir",
        str(output / "logits"),
        "--device",
        device,
        "--num_workers",
        "0",
        "--disable_tta",
        "--blend_in_memory",
        str(output / "prediction.zarr"),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not shutil.which("vesuvius.predict"):
        parser.error("Install the pinned Villa model environment first")
    from papyron.datasets.paris import REGION, cached_scan

    scan, _, _ = cached_scan(REGION)
    args.output.mkdir(parents=True, exist_ok=False)
    volume = args.output / "input.zarr"
    group = zarr.open_group(str(volume), mode="w")
    group.create_dataset("0", data=scan, chunks=(64, 64, 64))
    subprocess.run(command(volume, args.output, args.device), check=True)
