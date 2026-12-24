"""Version 1 local process API. No network listener."""

import json, sqlite3, sys, time, os, subprocess
from .state import connect, get, put, task, submit, transition, DEFAULTS, ACTIVE
from .workunits import CAMPAIGN, build, read, migrate, validate, fingerprint
from .resources import capabilities, pressure
from .models import REGISTRY
from .engine import drain
from .execution import verify


def request(db, operation, args=(), version=1):
    if version != 1:
        raise ValueError("Unknown IPC version")
    if operation == "results export":
        from .storage import ROOT
        import tempfile, shutil
        from pathlib import Path

        row = task(db, args[0])
        if row["state"] != "COMPLETED":
            raise ValueError("No completed assignment")
        verify(row)
        destination = Path(args[1])
        if destination.exists():
            raise ValueError("Choose a new export directory")
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            folder = Path(tmp) / "export"
            folder.mkdir()
            for name in ("result.json", "logits.npy", "metrics.json"):
                shutil.copyfile(ROOT / row["id"] / name, folder / name)
            folder.rename(destination)
        return str(destination)
    if operation == "compare":
        from pathlib import Path
        from .portable import exchange

        return exchange([Path(args[0]), Path(args[1])], Path(args[2]))
    if operation == "devices":
        device = capabilities()
        with db:
            put(db, "device", device)
        return device
    if operation == "models list":
        return {k: v.devices for k, v in REGISTRY.items()}
    if operation == "config":
        cfg = get(db, "config", DEFAULTS.copy())
        for pair in args:
            k, v = pair.split("=")
            limits = dict(
                threads=(1, os.cpu_count() or 1),
                workers=(1, 4),
                quota_mib=(256, 1000000),
                retries=(0, 5),
                on_battery=(0, 1),
            )
            if k not in limits or not limits[k][0] <= int(v) <= limits[k][1]:
                raise ValueError("Invalid preference " + k)
            cfg[k] = int(v)
        with db:
            put(db, "config", cfg)
        return cfg
    if operation == "status":
        return dict(
            pid=get(db, "pid"),
            pressure=pressure(),
            counts=dict(db.execute("SELECT state,count(*) FROM tasks GROUP BY state")),
            campaign=get(db, "campaign", {}).get("sha256"),
        )
    if operation in ("queue list", "results list"):
        return [
            dict(r)
            for r in db.execute(
                "SELECT id,state,priority,attempt,result,metrics FROM tasks ORDER BY priority DESC,rowid"
            )
            if operation == "queue list" or r["state"] == "COMPLETED"
        ]
    if operation in ("history", "progress", "diagnostics"):
        return [
            dict(r)
            for r in db.execute("SELECT * FROM events ORDER BY rowid")
            if not args or r["id"] == args[0]
        ]
    if operation == "work inspect":
        w = validate(read(args[0]))
        return dict(work=w, fingerprint=fingerprint(w))
    if operation == "work migrate":
        return migrate(read(args[0]))
    if operation == "work submit":
        return submit(db, read(args[0]), int(args[1]) if len(args) > 1 else 0)
    if operation == "results verify":
        row = task(db, args[0])
        if row["state"] != "COMPLETED":
            raise ValueError("No accepted output")
        return verify(row)
    if operation in ("queue cancel", "queue retry"):
        key = args[0]
        with db:
            db.execute("BEGIN IMMEDIATE")
            state = task(db, key)["state"]
            if operation == "queue retry" and state in ("FAILED", "CANCELLED"):
                db.execute("UPDATE tasks SET cancel=0 WHERE id=?", (key,))
                transition(db, key, "QUEUED")
            elif operation == "queue cancel" and state in (*ACTIVE, "QUEUED"):
                db.execute("UPDATE tasks SET cancel=1 WHERE id=?", (key,))
                if state == "QUEUED":
                    transition(db, key, "CANCELLED")
            else:
                raise ValueError("Illegal state transition")
        return key
    if operation == "worker stop":
        with db:
            put(db, "stop", True)
        return "Stop requested"
    if operation == "aggregate" and args[0] == CAMPAIGN:
        from .aggregation import combine

        return combine(db)
    if operation in ("worker start", "benchmark"):
        start = time.perf_counter()
        if operation == "benchmark":
            for i in range(2):
                w = build(i)
                if not db.execute(
                    "SELECT 1 FROM tasks WHERE id=?", (w["id"],)
                ).fetchone():
                    submit(db, w)
        drain(db)
        report = dict(
            seconds=time.perf_counter() - start,
            tasks=request(db, "results list"),
            campaign=get(db, "campaign"),
            hardware=get(db, "device"),
        )
        if operation == "benchmark" and len(report["tasks"]) != 2:
            raise ValueError("Incomplete campaign. Inspect queue list and history")
        if operation == "benchmark" and not (
            report["campaign"] and "cpu" in report["campaign"]
        ):
            raise ValueError(
                "Missing CPU reference. See docs/core.md to establish the control."
            )
        return report
    raise ValueError(
        "Use devices, models list, work inspect|submit|migrate, queue list|retry|cancel, worker start|stop, results list|verify, aggregate, config, history, progress, diagnostics, status or benchmark"
    )


def main(argv):
    n = 2 if argv[0] in ("work", "queue", "worker", "models", "results") else 1
    try:
        print(json.dumps(request(connect(), " ".join(argv[:n]), argv[n:]), indent=2))
        return 0
    except KeyboardInterrupt:
        return 130
    except (
        IndexError,
        KeyError,
        TypeError,
        RuntimeError,
        ValueError,
        sqlite3.Error,
        OSError,
        subprocess.SubprocessError,
    ) as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        return 1
