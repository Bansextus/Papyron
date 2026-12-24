import hashlib, json, os, sqlite3, sys, tempfile, unittest, subprocess
from pathlib import Path
from unittest.mock import patch
from papyron_core import workunits as protocol
from papyron_core.state import connect, task, submit, transition, DEFAULTS
from papyron_core.storage import acquire, ROOT
from papyron_core.engine import recover, drain
from papyron_core.ipc import request
from papyron_core.resources import check


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.previous = Path.cwd()
        self.units = [protocol.build(i) for i in range(2)]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, self.previous)
        catalog = patch.object(protocol, "CAT", self.previous / protocol.CAT)
        catalog.start()
        self.addCleanup(catalog.stop)
        self.db = connect()
        self.addCleanup(self.db.close)

    def test_protocol(self):
        for i, w in enumerate(self.units):
            self.assertEqual(
                protocol.migrate(protocol.read(protocol.CAT / f"work-{i}.json")), w
            )
            self.assertEqual(protocol.validate(json.loads(protocol.encode(w))), w)
            for edit in (
                {"id": "../evil"},
                {"extra": 1},
                {"model_files": {}},
                {"device": "cuda"},
                {"level": 2.0},
            ):
                with self.assertRaises(ValueError):
                    protocol.validate(dict(w, **edit))
        Path("bad").write_text('{"id":1,"id":2}')
        with self.assertRaises(ValueError):
            protocol.read("bad")

    def test_duplicate_and_restart(self):
        k = submit(self.db, self.units[0])
        with self.assertRaises(sqlite3.IntegrityError):
            submit(self.db, self.units[0])
        reopened = connect()
        self.assertEqual(task(reopened, k)["state"], "QUEUED")
        reopened.close()

    def test_cancel_retry(self):
        k = submit(self.db, self.units[0])
        request(self.db, "queue cancel", [k])
        self.assertEqual(task(self.db, k)["state"], "CANCELLED")
        request(self.db, "queue retry", [k])
        self.assertEqual(task(self.db, k)["state"], "QUEUED")

    def test_priority_fifo(self):
        for w in self.units:
            submit(self.db, w)
        self.assertEqual(request(self.db, "queue list")[0]["id"], self.units[0]["id"])
        self.db.execute(
            "UPDATE tasks SET priority=7 WHERE id=?", (self.units[1]["id"],)
        )
        self.assertEqual(request(self.db, "queue list")[0]["priority"], 7)

    def test_interrupted_and_invalid_result(self):
        k = submit(self.db, self.units[0])
        for state in ["DOWNLOADING", "RUNNING", "VALIDATING"]:
            with self.db:
                transition(self.db, k, state)
            folder = ROOT / (k + ".1.partial")
            folder.mkdir()
            (folder / "logits.npy").write_bytes(b"incomplete")
            recover(self.db)
            self.assertEqual(task(self.db, k)["state"], "QUEUED")
            self.assertFalse(folder.exists())
        with self.db:
            transition(self.db, k, "COMPLETED")
        recover(self.db)
        self.assertEqual(task(self.db, k)["state"], "FAILED")

    def test_crash_isolated_retry(self):
        k = submit(self.db, self.units[0])
        original = subprocess.Popen

        def crash(*args, **kwargs):
            return original([sys.executable, "-c", "import os;os._exit(8)"], **kwargs)

        stats = dict(available_mib=9999, free_mib=9999, plugged=True)
        with (
            patch("papyron_core.engine.capabilities", return_value={"torch_cpu": True}),
            patch("papyron_core.engine.pressure", return_value=stats),
            patch("papyron_core.engine.subprocess.Popen", side_effect=crash),
        ):
            drain(self.db, False)
        self.assertEqual(task(self.db, k)["attempt"], 2)
        self.assertEqual(task(self.db, k)["state"], "FAILED")

    def test_download_and_repair(self):
        key = hashlib.sha256(b"scan").hexdigest()
        metrics = dict(hits=0, download_bytes=0)

        def interrupt(p):
            p.write_bytes(b"s")
            raise InterruptedError

        with self.assertRaises(InterruptedError):
            acquire(key, interrupt, metrics)
        self.assertFalse((ROOT / "cache" / key).exists())
        source = lambda p: p.write_bytes(b"scan")
        entry = acquire(key, source, metrics)
        acquire(key, interrupt, metrics)
        entry.write_bytes(b"bad")
        self.assertEqual(acquire(key, source, metrics).read_bytes(), b"scan")
        self.assertEqual(metrics, dict(hits=1, download_bytes=8))

    def test_policy(self):
        stats = dict(available_mib=8000, free_mib=8000, plugged=True)
        self.assertIsNone(check(DEFAULTS, self.units[0], 0, stats))
        for edit in (dict(available_mib=1), dict(free_mib=1), dict(plugged=False)):
            self.assertTrue(check(DEFAULTS, self.units[0], 0, dict(stats, **edit)))
        self.assertTrue(check(DEFAULTS, self.units[0], 1, stats))

    def test_api(self):
        self.assertIn("scrollprize/surface_recto", request(self.db, "models list"))
        for op, args in [("config", ["threads=0"]), ("exec", [])]:
            with self.assertRaises(ValueError):
                request(self.db, op, args)
        with self.assertRaises(ValueError):
            request(self.db, "status", version=2)

    def test_cli(self):
        proc = subprocess.run(
            [sys.executable, "-m", "papyron", "status"], capture_output=True, check=True
        )
        self.assertEqual(json.loads(proc.stdout)["counts"], {})

    def test_abrupt_application_exit(self):
        key = submit(self.db, self.units[0])
        code = """import os,sqlite3
db=sqlite3.connect('.papyron/engine.sqlite')
db.execute("UPDATE tasks SET state='RUNNING'")
db.commit()
os._exit(9)"""
        self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, 9)
        recover(self.db)
        self.assertEqual(task(self.db, key)["state"], "QUEUED")
        self.assertIn("INTERRUPTED", [r["state"] for r in request(self.db, "history")])
