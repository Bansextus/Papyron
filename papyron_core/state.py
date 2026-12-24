"""Transactional queue and append-only event stream."""

import sqlite3, json, time
from .storage import ROOT
from .workunits import validate, encode, fingerprint

DEFAULTS = dict(threads=4, workers=1, quota_mib=4096, retries=1, on_battery=False)
ACTIVE = ("PREPARING", "DOWNLOADING", "READY", "RUNNING", "VALIDATING")


def connect():
    if ROOT.is_symlink():
        raise ValueError("Refusing redirected core state")
    ROOT.mkdir(mode=0o700, exist_ok=True)
    if (ROOT / "engine.sqlite").is_symlink():
        raise ValueError("Refusing redirected database")
    db = sqlite3.connect(
        ROOT / "engine.sqlite", timeout=30, isolation_level="IMMEDIATE"
    )
    db.row_factory = sqlite3.Row
    db.executescript("""
    CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY, fingerprint TEXT UNIQUE, work TEXT, state TEXT,priority INTEGER,attempt INTEGER DEFAULT 0, cancel INTEGER DEFAULT 0, metrics TEXT,result TEXT);
    CREATE TABLE IF NOT EXISTS events(at REAL,id TEXT,state TEXT,detail TEXT);
    CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT);
    """)
    return db


def get(db, k, default=None):
    row = db.execute("SELECT value FROM settings WHERE key=?", (k,)).fetchone()
    return json.loads(row[0]) if row else default


def put(db, k, v):
    db.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (k, encode(v)))


def task(db, key):
    row = db.execute("SELECT * FROM tasks WHERE id=?", (key,)).fetchone()
    if not row:
        raise ValueError("Unknown work ID")
    return row


def transition(db, key, state, detail=""):
    db.execute("UPDATE tasks SET state=? WHERE id=?", (state, key))
    db.execute("INSERT INTO events VALUES(?,?,?,?)", (time.time(), key, state, detail))


def submit(db, w, priority=0):
    validate(w)
    with db:
        db.execute(
            "INSERT INTO tasks(id,fingerprint,work,priority) VALUES(?,?,?,?)",
            (w["id"], fingerprint(w), encode(w), priority),
        )
        transition(db, w["id"], "QUEUED")
    return w["id"]
