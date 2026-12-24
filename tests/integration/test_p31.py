"""Portable scientific checks against the pinned result from Villa."""

import unittest
from pathlib import Path
import numpy as np
from papyron_core.portable import assess, blend, sha, REFERENCE
from papyron_core.workunits import build


class PortableCampaign(unittest.TestCase):
    def test_portable_aggregation(self):
        arrays = [
            np.load(
                Path(".papyron") / build(i)["id"] / "logits.npy", allow_pickle=False
            )
            for i in range(2)
        ]
        x = blend(arrays)
        result = assess(x, arrays)
        self.assertTrue(result["patch_logits_identical"])
        self.assertEqual(sha(x), REFERENCE)

    def test_exchange_rejects_duplicate_and_modified(self):
        import tempfile
        import json
        import shutil
        from papyron_core.portable import exchange

        first = Path(".papyron") / build(0)["id"]
        second = Path(".papyron") / build(1)["id"]
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "comparison"
            with self.assertRaises(ValueError):
                exchange([first, first], dest)
            damaged = Path(tmp) / "copy"
            shutil.copytree(first, damaged)
            record = json.loads((damaged / "result.json").read_text())
            record["work"]["model_revision"] = "unexpected"
            (damaged / "result.json").write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                exchange([damaged, second], dest)
            shutil.copyfile(first / "result.json", damaged / "result.json")
            with (damaged / "logits.npy").open("r+b") as stream:
                stream.seek(-1, 2)
                last = stream.read(1)[0]
                stream.seek(-1, 2)
                stream.write(bytes([last ^ 1]))
            with self.assertRaises(ValueError):
                exchange([damaged, second], dest)
            self.assertFalse(dest.exists())
