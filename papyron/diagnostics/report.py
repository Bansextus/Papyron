import json

import numpy as np
from PIL import Image, ImageDraw


def validate(prob):
    if (
        prob.shape != (192,) * 3
        or prob.dtype != np.float32
        or not np.isfinite(prob).all()
        or prob.min() < 0
        or prob.max() > 1
    ):
        raise ValueError("Invalid probability output")


def visualize(scan, prob, folder, region):
    gray = Image.fromarray(scan[96]).convert("RGB")
    weights = Image.fromarray(np.rint(prob[96] * 255).astype("uint8"))
    overlay = Image.composite(Image.new("RGB", gray.size, "orange"), gray, weights)
    panel = Image.new("RGB", (576, 237), "white")
    draw = ImageDraw.Draw(panel)
    for i, (img, label) in enumerate(
        [
            (gray, "CT"),
            (weights, "Foreground probability 0-1"),
            (overlay, "Prediction overlay"),
        ]
    ):
        panel.paste(img, (192 * i, 22))
        draw.text((192 * i + 3, 3), label, fill="black")
    draw.text(
        (4, 217),
        f"Paris 4 | level 2 ZYX {region} | z offset 96 | 9.6 um/voxel",
        fill="black",
    )
    panel.save(folder / "inspection.png")


def write_report(folder, report):
    (folder / "benchmark.json").write_text(json.dumps(report, indent=2))
    (folder / "benchmark.md").write_text(
        "# Single-patch benchmark\n\n"
        + "\n".join(f"- **{k}** {v}" for k, v in report.items())
        + "\n"
    )
