"""Create a new workspace with verified cache copies and a fresh queue."""

from pathlib import Path
import argparse, subprocess, sys, shutil, time, json

p = argparse.ArgumentParser()
p.add_argument("source", type=Path)
p.add_argument("dest", type=Path)
p.add_argument("--threads", type=int, default=4)
p.add_argument("--workers", type=int, default=1)
p.add_argument("--on-battery", action="store_true")
args = p.parse_args()
args.dest.mkdir(exist_ok=True)
start = time.perf_counter()
shutil.copytree(args.source / ".papyron/cache", args.dest / ".papyron/cache")
seconds = time.perf_counter() - start


def invoke(*params):
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-m", "papyron", *params], cwd=args.dest
        )
    )


config = invoke(
    "config",
    f"workers={args.workers}",
    f"threads={args.threads}",
    f"on_battery={int(args.on_battery)}",
)
try:
    result = invoke("benchmark")
    result.update(config=config, cache_copy_s=seconds)
    (args.dest / "run.json").write_text(json.dumps(result, indent=2))
finally:
    invoke("config", "on_battery=0")
