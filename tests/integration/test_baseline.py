"""Validate two independent real executions, using only on-disk scientific artifacts."""

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
from papyron.diagnostics.report import validate


class RealBaseline(unittest.TestCase):
    def test_two_runs(self):
        predictions = []
        for folder in map(Path, ["outputs/run1", "outputs/run2"]):
            prob = np.load(folder / "foreground.npy")
            validate(prob)
            self.assertGreater(prob.max(), prob.min())
            self.assertEqual(
                hashlib.sha256(prob.tobytes()).hexdigest(),
                json.loads((folder / "benchmark.json").read_text())[
                    "prediction_sha256"
                ],
            )
            self.assertEqual(
                json.loads((folder / "provenance.json").read_text())["scan_sha256"],
                "b303c39ffd62a4e1026c6cfcbe664e7f1ed0019823750511fe3c42205fa538aa",
            )
            predictions.append(prob)
        np.testing.assert_array_equal(*predictions)
