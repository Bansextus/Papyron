"""Local capability snapshots and scheduling policy."""

import platform, shutil
import psutil
from papyron.hardware import discover
from .storage import ROOT, total
from .platforms import memory_available


def pressure():
    b = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    m = psutil.virtual_memory()
    return dict(
        memory_percent=m.percent,
        available_mib=memory_available(m.available) // 2**20,
        cpu_percent=psutil.cpu_percent(),
        free_mib=shutil.disk_usage(".").free // 2**20,
        battery=b.percent if b else None,
        plugged=b.power_plugged if b else None,
    )


def capabilities():
    h = discover()
    known = (
        h["torch_cpu"]
        and h["cpu"] == "Apple M4"
        and h["architecture"] == "arm64"
        and h["torch"] == "2.14.1"
        and h["python"] == "3.10.22"
        and h["os"] == "macOS-26.6.2-arm64-arm-64bit"
    )
    h["backends"] = {
        "cpu": "scientifically validated" if known else "available",
        "mps": "experimental"
        if h["mps"]
        else "temporarily unavailable"
        if platform.system() == "Darwin"
        else "unsupported",
        "cuda": "experimental" if h["cuda"] else "unsupported",
    }
    return dict(h, pressure=pressure())


def check(config, work, running, stats):
    req = work["resources"]
    if not config["on_battery"] and stats["plugged"] is False:
        return "battery policy"
    if stats["available_mib"] < max(5632, req["ram_mib"]) * (running + 1):
        return "insufficient available RAM"
    if stats["free_mib"] < req["disk_mib"] + 512:
        return "insufficient free space"
    if total(ROOT) / 2**20 + req["disk_mib"] * (running + 1) > config["quota_mib"]:
        return "storage quota"
