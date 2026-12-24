"""Report the actual wheel environment and merge untested target descriptions."""

import json
from pathlib import Path

root = Path("benchmarks/p31")
installed = json.loads((root / "installation.json").read_text())
matrix = []
for system, arch in [
    ("macOS", "arm64"),
    ("macOS", "x86_64"),
    ("Windows", "x86_64"),
    ("Linux", "x86_64"),
    ("Linux", "arm64"),
]:
    entry = dict(
        os=system,
        architecture=arch,
        installation="Not tested",
        software="Not tested",
        cpu="Not tested",
        inference="Not tested",
        environment="Not tested",
        metal="Not tested",
        cuda="Not tested",
        hardware=None,
        limitations=["No independent runner available"],
    )
    if system == "macOS" and arch == "arm64":
        entry.update(
            installation=installed["status"],
            hardware=installed["capabilities"],
            environment="native physical M4, isolated venv",
            metal="Experimental",
            cuda="Blocked",
            limitations=[
                "One computer only",
                "MPS layout discrepancy",
                "Independent high-memory native CPU control pending",
            ],
        )
        if all(
            (root / name).read_text().strip().endswith("OK")
            for name in ("unit.txt", "integration.txt")
        ):
            entry["software"] = "Software execution verified"
        if (root / "comparison.json").exists():
            r = json.loads((root / "comparison.json").read_text())
            if (
                r["patch_logits_identical"]
                and r["final_identical"]
                and r["covered"] == 10616832
            ):
                entry["cpu"] = "Scientific equivalence verified"
                entry["inference"] = "Scientific inference verified"
    elif system == "macOS":
        entry.update(
            installation="Blocked",
            limitations=["No matching torch 2.14.1 CPython 3.10 Intel macOS wheel"],
        )
    matrix.append(entry)
(root / "platforms.json").write_text(json.dumps(matrix, indent=2))
