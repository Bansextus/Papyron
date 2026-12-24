"""Record wheel installation evidence from a directory outside the source tree."""

import json, platform, sys, subprocess, importlib.metadata as metadata
from papyron_core.workunits import CAT, build, validate
from papyron_core.resources import capabilities
from papyron_core.portable import REFERENCE, sha
import numpy as np

for i in range(2):
    validate(build(i))
with np.load(CAT / "prediction.npz") as reference:
    if sha(reference["prediction"]) != REFERENCE:
        raise ValueError("Reference mismatch")
subprocess.run([sys.executable, "-m", "pip", "check"], check=True, stdout=sys.stderr)
print(
    json.dumps(
        dict(
            machine=platform.machine(),
            platform=platform.platform(),
            python=platform.python_version(),
            versions={
                name: metadata.version(name)
                for name in (
                    "papyron",
                    "torch",
                    "numpy",
                    "scipy",
                    "zarr",
                    "dynamic-network-architectures",
                )
            },
            capabilities=capabilities(),
            reference=REFERENCE,
            status="Installation verified",
        ),
        indent=2,
    )
)
