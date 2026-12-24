import unittest
from pathlib import Path
import numpy as np
from papyron_core.aggregation import final
from papyron_core.execution import verify
from papyron_core.state import connect, get, task
from papyron_core.storage import ROOT
from papyron_core.workunits import CAMPAIGN, build


class CampaignTests(unittest.TestCase):
    def test_verified_assignments(self):
        db = connect()
        self.addCleanup(db.close)
        for i in range(2):
            w = build(i)
            row = task(db, w["id"])
            self.assertEqual(row["state"], "COMPLETED")
            self.assertEqual(verify(row)["work"], w)
            with self.assertRaises(ValueError):
                verify(dict(row, result="wrong"))

    def test_cpu_reconstruction(self):
        db = connect()
        self.addCleanup(db.close)
        report = get(db, "campaign")
        self.assertTrue(report["cpu"]["patch_logits_identical"])
        self.assertEqual(report["covered"], 10616832)
        folder = ROOT / "campaigns" / (CAMPAIGN + "-" + report["sha256"])
        np.testing.assert_array_equal(
            final(folder / "final.zarr"), final(Path("outputs/p3/reference/final.zarr"))
        )
