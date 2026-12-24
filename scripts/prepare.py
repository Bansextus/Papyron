"""Run from the repository root after installing Papyron."""

import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

from papyron.inference.recto import HASHES, MODEL, REV, digest

root = Path("models")
root.mkdir(exist_ok=True)
for name, expected in HASHES.items():
    path = root / name
    if path.exists() and digest(path) == expected:
        continue
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as stream:
        temp = Path(stream.name)
        try:
            with urlopen(
                f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}", timeout=90
            ) as src:
                shutil.copyfileobj(src, stream)
            stream.flush()
            if digest(temp) != expected:
                raise ValueError("Checksum mismatch: " + name)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, path)
