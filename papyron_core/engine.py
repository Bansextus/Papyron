"""Single local supervisor, persistent priority FIFO and fenced attempts."""

import fasteners, json, psutil, subprocess, sys, time, shutil, os
from importlib.metadata import version
from .state import ACTIVE, DEFAULTS, get, put, task, transition
from .storage import ROOT, total
from .resources import pressure, check, capabilities
from .workunits import validate, encode, fingerprint
from .execution import manifest, verify


def recover(db):
    for row in db.execute("SELECT * FROM tasks").fetchall():
        key = row["id"]
        if key != validate(json.loads(row["work"]))["id"]:
            raise ValueError("Invalid stored assignment")
        if row["state"] == "COMPLETED":
            try:
                verify(row)
            except (OSError, ValueError, EOFError):
                with db:
                    transition(db, key, "FAILED", "Corrupted published result")
        elif row["state"] in ACTIVE:
            owner = get(db, key)
            if owner:
                try:
                    proc = psutil.Process(owner[0])
                    if (
                        proc.create_time() == owner[1]
                        and "papyron_core.execution" in proc.cmdline()
                    ):
                        proc.kill()
                        proc.wait(10)
                except psutil.NoSuchProcess:
                    pass
            with db:
                transition(db, key, "INTERRUPTED")
                transition(db, key, "CANCELLED" if row["cancel"] else "QUEUED")
        for path in ROOT.glob(key + ".*.partial"):
            shutil.rmtree(path)


def complete(db, key, attempt, info):
    folder = ROOT / f"{key}.{attempt}.partial"
    row = task(db, key)
    result = manifest(validate(json.loads(row["work"])), folder / "logits.npy")
    if (folder / "result.json").read_text() != encode(result):
        raise ValueError("Manifest mismatch")
    metrics = json.loads((folder / "metrics.json").read_text())
    metrics.update(info)
    dest = ROOT / key
    if dest.exists():
        shutil.rmtree(dest)
    folder.replace(dest)
    db.execute(
        "UPDATE tasks SET metrics=?,result=? WHERE id=?",
        (encode(metrics), fingerprint(result), key),
    )
    transition(db, key, "COMPLETED")


def drain(db, aggregate=True):
    lock = fasteners.InterProcessLock(str(ROOT / "scheduler.lock"))
    if not lock.acquire(blocking=False):
        raise ValueError("Worker already running")
    running = {}
    start = time.perf_counter()
    config = get(db, "config", DEFAULTS)
    try:
        recover(db)
        for partial in (ROOT / "cache").rglob("*.partial"):
            partial.unlink(missing_ok=True)
        with db:
            put(db, "stop", False)
            device = capabilities()
            if not device["torch_cpu"]:
                raise ValueError("CPU backend unavailable")
            put(db, "device", device)
            put(db, "pid", os.getpid())
        while True:
            stopping = get(db, "stop")
            stats = pressure()
            for key, (proc, n, begin, metrics) in list(running.items()):
                try:
                    metrics["peak_sampled_rss"] = max(
                        metrics["peak_sampled_rss"],
                        psutil.Process(proc.pid).memory_info().rss,
                    )
                except psutil.NoSuchProcess:
                    pass
                cancelled = task(db, key)["cancel"]
                emergency = (
                    stats["free_mib"] < 256
                    or stats["available_mib"] < 512
                    or total(ROOT) > config["quota_mib"] * 2**20
                )
                if proc.poll() is None and (cancelled or stopping or emergency):
                    proc.terminate()
                    try:
                        proc.wait(4)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                if proc.poll() is None:
                    continue
                del running[key]
                metrics["wall_s"] = time.perf_counter() - begin
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    if task(db, key)["cancel"]:
                        transition(db, key, "CANCELLED")
                    elif stopping:
                        transition(db, key, "INTERRUPTED")
                        transition(db, key, "QUEUED")
                    else:
                        try:
                            if proc.returncode:
                                raise ValueError(
                                    f"Worker exit {proc.returncode}, inspect {key}.{n}.log"
                                )
                            complete(db, key, n, metrics)
                        except (ValueError, OSError, EOFError) as error:
                            transition(db, key, "FAILED", str(error))
                            if n <= config["retries"]:
                                transition(db, key, "QUEUED")
            if stopping and not running:
                break
            if not stopping and len(running) < config["workers"]:
                t = time.perf_counter()
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    row = db.execute(
                        "SELECT * FROM tasks WHERE state='QUEUED' ORDER BY priority DESC,rowid LIMIT 1"
                    ).fetchone()
                    if row:
                        w = validate(json.loads(row["work"]))
                        key, n = w["id"], row["attempt"] + 1
                        for package, expected in w["dependencies"].items():
                            if version(package).removesuffix("+cpu") != expected:
                                raise ValueError(
                                    f"Install {package}=={expected} before running this work unit"
                                )
                        reason = check(config, w, len(running), stats)
                        if not reason:
                            transition(db, key, "PREPARING")
                            db.execute(
                                "UPDATE tasks SET attempt=? WHERE id=?", (n, key)
                            )
                            with (ROOT / f"{key}.{n}.log").open("w") as log:
                                proc = subprocess.Popen(
                                    [
                                        sys.executable,
                                        "-m",
                                        "papyron_core.execution",
                                        key,
                                        str(n),
                                        str(config["threads"]),
                                    ],
                                    stdout=log,
                                    stderr=subprocess.STDOUT,
                                )
                            running[key] = (
                                proc,
                                n,
                                t,
                                dict(
                                    scheduling_s=time.perf_counter() - t,
                                    peak_sampled_rss=0,
                                ),
                            )
                            put(
                                db,
                                key,
                                [proc.pid, psutil.Process(proc.pid).create_time()],
                            )
                        elif not running:
                            raise ValueError("Queued, waiting for " + reason)
                    elif not running:
                        break
            time.sleep(0.25)
        if (
            aggregate
            and not stopping
            and db.execute(
                "SELECT count(*) FROM tasks WHERE state='COMPLETED'"
            ).fetchone()[0]
            == 2
        ):
            from .aggregation import combine

            combine(db)
        with db:
            put(db, "drain_s", time.perf_counter() - start)
    finally:
        for proc, _, _, _ in running.values():
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        with db:
            put(db, "pid", None)
        lock.release()
