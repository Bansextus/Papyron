"""Probability comparisons. All differences are measured in probability units."""

import json

import numpy as np
from PIL import Image, ImageDraw


def difference(a, b):
    d = np.abs(a.astype(np.float64) - b)
    return dict(
        count=int(d.size),
        differing=int(np.count_nonzero(d)),
        differing_percent=100 * np.count_nonzero(d) / d.size if d.size else None,
        maximum=float(d.max()) if d.size else None,
        mean=float(d.mean()) if d.size else None,
        rms=float(np.sqrt(np.mean(d * d))) if d.size else None,
    )


def compare(a, b, folder):
    if a.shape != b.shape or a.ndim != 3 or min(a.shape) < 3:
        raise ValueError("Expected aligned 3D arrays")
    for value in (a, b):
        if not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
            raise ValueError("Invalid probabilities")
    boundary = np.ones(a.shape, bool)
    boundary[1:-1, 1:-1, 1:-1] = False
    high = (a >= 0.9) | (b >= 0.9)
    report = dict(
        all=difference(a, b),
        boundary=difference(a[boundary], b[boundary]),
        high_probability=difference(a[high], b[high]),
        correlation=float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
        if a.min() != a.max() and b.min() != b.max()
        else None,
        binary={},
    )
    for t in (0.5, 0.9):
        x, y = a >= t, b >= t
        both = int((x & y).sum())
        union = int((x | y).sum())
        report["binary"][str(t)] = dict(
            intersection=both,
            union=union,
            dice=2 * both / (both + union) if union else None,
            iou=both / union if union else None,
        )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    z = a.shape[0] // 2
    d = np.abs(a[z] - b[z])
    panel = Image.new("RGB", (max(576, 3 * a.shape[2]), a.shape[1] + 176), "white")
    draw = ImageDraw.Draw(panel)
    for i, (arr, label) in enumerate(
        (
            (a[z], "Candidate"),
            (b[z], "Reference"),
            (d / max(float(d.max()), 1e-30), f"|Difference| max {d.max():.3g}"),
        )
    ):
        panel.paste(
            Image.fromarray(np.rint(arr * 255).astype("uint8")), (i * a.shape[2], 20)
        )
        draw.text((i * a.shape[2], 3), label, fill="black")
    top = a.shape[1] + 43
    draw.text(
        (3, top - 20),
        f"z={z}   Probability histogram   candidate blue / reference red   y=log(1+count)",
        fill="black",
    )
    hist = [np.log1p(np.histogram(v, bins=64, range=(0, 1))[0]) for v in (a, b)]
    peak = max(h.max() for h in hist)
    for h, color in zip(hist, ("blue", "red")):
        draw.line(
            [(3 + i * 8, top + 100 - 95 * val / peak) for i, val in enumerate(h)],
            fill=color,
            width=1,
        )
    draw.text((3, top + 101), "0", fill="black")
    draw.text((504, top + 101), "1", fill="black")
    panel.save(folder / "comparison.png")
    return report


def from_logits(logits):
    if (
        logits.dtype != np.float16
        or logits.ndim != 4
        or logits.shape[0] != 2
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Expected two finite float16 logit channels")
    x = logits.astype(np.float64)

    def sigmoid(delta):
        return np.exp(-np.logaddexp(0.0, -delta))

    lo = (x + np.nextafter(logits, np.float16(-np.inf)).astype(np.float64)) / 2
    hi = (x + np.nextafter(logits, np.float16(np.inf)).astype(np.float64)) / 2
    return (
        sigmoid(x[1] - x[0]).astype(np.float32),
        sigmoid(lo[1] - hi[0]),
        sigmoid(hi[1] - lo[0]),
    )
