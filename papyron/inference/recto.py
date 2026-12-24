"""Single native patch, no mirroring, no overlapping windows."""

import hashlib
import json
import pydoc
import time

import numpy as np
import torch
from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet

MODEL = "scrollprize/surface_recto"
REV = "86f026f8be537db336e2854650db0b40c004ad49"
HASHES = {
    "checkpoint_final.pth": "2e7e4be80b2e3640ad5cf6bbf84628808c67bf6ef955288b27c2b34be80c776f",
    "plans.json": "5206e47554c37403e7152ed85f19efb3bf095522544f20677e6ae963d53b080a",
    "dataset.json": "84a033feb6fa782f9be44c3b08750435cd319ccd60b6ec7d5d0fe7ace03bfdbb",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def verify_model(models):
    for name, expected in HASHES.items():
        if digest(models / name) != expected:
            raise ValueError("Model checksum mismatch: " + name)


def load_network(models, device, *, verified=False):
    if not verified:
        verify_model(models)
    plans = json.loads((models / "plans.json").read_text())
    checkpoint = torch.load(
        models / "checkpoint_final.pth",
        weights_only=False,
        mmap=True,
        map_location="cpu",
    )
    config = plans["configurations"][checkpoint["init_args"]["configuration"]]
    arch = config["architecture"]
    if (
        config["normalization_schemes"] != ["CTNormalization"]
        or arch["network_class_name"].split(".")[-1] != "ResidualEncoderUNet"
    ):
        raise ValueError("Unexpected model configuration or scan format")
    kwargs = arch["arch_kwargs"].copy()
    for key in arch["_kw_requires_import"]:
        if kwargs[key]:
            kwargs[key] = pydoc.locate(kwargs[key])
    net = ResidualEncoderUNet(
        input_channels=1, num_classes=2, deep_supervision=False, **kwargs
    )
    net.load_state_dict(checkpoint["network_weights"], strict=True)
    net.eval().to(device)
    return net, config, plans["foreground_intensity_properties_per_channel"]["0"]


def predict(scan, models, device, report):
    verify_model(models)
    start = time.perf_counter()
    net, config, stats = load_network(models, device, verified=True)
    if list(scan.shape) != config["patch_size"] or scan.dtype != np.uint8:
        raise ValueError("Unexpected scan dimensions or dtype")
    if device == "cpu":
        from papyron.inference.cpu import bound_workspace

        bound_workspace(net)
    x = torch.from_numpy(scan.astype("float32")).clamp_(
        stats["percentile_00_5"], stats["percentile_99_5"]
    )
    x.sub_(stats["mean"]).div_(stats["std"])
    report["initialization_seconds"] = time.perf_counter() - start
    print(json.dumps({"stage": "forward", "device": device}), flush=True)
    start = time.perf_counter()
    with torch.inference_mode():
        prob = net(x[None, None].to(device)).softmax(1)[0, 1].cpu().numpy()
    report["inference_seconds"] = time.perf_counter() - start
    return prob
