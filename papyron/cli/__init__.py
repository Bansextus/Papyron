import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from papyron.datasets.paris import DATASET, REGION, cached_scan
from papyron.diagnostics.report import validate, visualize, write_report
from papyron.hardware import discover
from papyron.inference.recto import MODEL, REV, HASHES, predict


def main():
    if len(sys.argv) > 1 and sys.argv[1] not in ("doctor", "run", "--help", "-h"):
        from papyron_core.ipc import main as core_main

        return core_main(sys.argv[1:])
    p = argparse.ArgumentParser(
        epilog="Core commands: devices, models list, work inspect|submit|migrate, queue list|cancel|retry, worker start|stop, results list|verify|export, compare, aggregate, status, benchmark, history, progress, diagnostics, config. See docs/core.md."
    )
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("doctor")
    r = sub.add_parser("run")
    r.add_argument("--model", choices=["surface_recto"], default="surface_recto")
    r.add_argument("--dataset", choices=[DATASET], default=DATASET)
    r.add_argument("--region", default=REGION)
    r.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    r.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    try:
        hardware = discover()
        if args.action == "doctor":
            print(json.dumps(hardware, indent=2))
            return 0
        device = (
            ("cuda" if hardware["cuda"] else "cpu")
            if args.device == "auto"
            else args.device
        )
        if device == "cuda" and not hardware["cuda"]:
            raise ValueError("CUDA unavailable")
        scan, record, downloaded = cached_scan(args.region)
        folder = args.output
        folder.mkdir(parents=True, exist_ok=False)
        torch.set_num_threads(min(4, hardware["logical_cores"] or 1))
        report = dict(
            model=MODEL,
            revision=REV,
            device=device,
            hardware=hardware,
            downloaded_this_run=downloaded,
            threads=torch.get_num_threads(),
            input_bytes=scan.nbytes,
            voxels=scan.size,
            checkpoint_bytes=Path("models/checkpoint_final.pth").stat().st_size,
            acquisition_seconds=record["download_seconds"],
            acquisition_bytes=record["download_bytes"],
        )
        prob = predict(scan, Path("models"), device, report)
        start = time.perf_counter()
        validate(prob)
        np.save(folder / "foreground.npy", prob)
        visualize(scan, prob, folder, args.region)
        provenance = dict(
            record,
            model=MODEL,
            revision=REV,
            model_sha256=HASHES,
            preprocessing="CTNormalization",
            test_time_augmentation=False,
            scan_credit="Angelotti et al., Vesuvius Challenge - CT Scans of Herculaneum Papyri",
            scan_license="CC-BY-NC-4.0",
            model_license="Apache-2.0",
        )
        (folder / "provenance.json").write_text(json.dumps(provenance, indent=2))
        report.update(
            output_seconds=time.perf_counter() - start,
            voxels_per_second=scan.size / report["inference_seconds"],
            probability_range=[float(prob.min()), float(prob.max())],
            prediction_sha256=hashlib.sha256(prob.tobytes()).hexdigest(),
            prediction_bytes=(folder / "foreground.npy").stat().st_size,
        )
        if sys.platform != "win32":
            import resource

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            report["peak_process_rss_bytes"] = (
                rss if sys.platform == "darwin" else rss * 1024
            )
        report["peak_cuda_bytes"] = (
            torch.cuda.max_memory_allocated() if device == "cuda" else None
        )
        write_report(folder, report)
        print(json.dumps({"stage": "complete", "output": str(folder)}))
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, RuntimeError, KeyError) as err:
        print(json.dumps({"error": str(err)}), file=sys.stderr)
        return 1
    return 0
