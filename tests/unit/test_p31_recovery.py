"""Bounded failure injection. All mutable state lives in a temporary directory."""

import os, sys, subprocess, tempfile, unittest
from unittest.mock import patch
from papyron_core.engine import drain
from papyron_core.state import connect, task, submit, get
from papyron_core.workunits import build
from papyron_core.ipc import request


class CancelTests(unittest.TestCase):
    def test_inflight_cancellation_and_restart(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        db = connect()
        self.addCleanup(db.close)
        key = submit(db, build(0))
        launch = subprocess.Popen
        children = []

        def start(*args, **kwargs):
            proc = launch(
                [sys.executable, "-c", "import time; time.sleep(20)"], **kwargs
            )
            children.append(proc)
            return proc

        def monitor():
            if children and not task(db, key)["cancel"]:
                request(db, "queue cancel", [key])
            return dict(available_mib=8192, free_mib=9999, plugged=True)

        with (
            patch("papyron_core.engine.capabilities", return_value={"torch_cpu": True}),
            patch("papyron_core.engine.pressure", side_effect=monitor),
            patch("papyron_core.engine.subprocess.Popen", side_effect=start),
        ):
            drain(db, False)
        self.assertIsNotNone(children[0].poll())
        reopened = connect()
        self.addCleanup(reopened.close)
        self.assertEqual(task(reopened, key)["state"], "CANCELLED")
        self.assertIsNone(get(reopened, "pid"))
        self.assertIsNone(task(reopened, key)["result"])
