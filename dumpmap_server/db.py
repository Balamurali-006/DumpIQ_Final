"""
db.py — DumpIQ V2 Dump Log Database
=====================================
SQLite-backed persistent record of every dump event.

Schema (dump_log table):
  dump_id        TEXT PRIMARY KEY   e.g. "DUMP-0001"
  truck_id       TEXT               e.g. "T01"
  timestamp      TEXT               ISO-8601 UTC
  step           INTEGER            simulation step
  center_row     INTEGER
  center_col     INTEGER
  center_x_m     REAL               world X (metres)
  center_y_m     REAL               world Y (metres)
  payload_tonnes REAL
  region         TEXT               nearest region ID (or NULL)
  height_before  REAL               height at cell before dump
  height_after   REAL               height at cell after dump
"""

import sqlite3
import os
import threading
from datetime import datetime, timezone
from typing import Optional, List

_DB_PATH = os.path.join(os.path.dirname(__file__), "..", "dumpiq.db")
_lock = threading.Lock()


def _connect():
    return sqlite3.connect(_DB_PATH, check_same_thread=False)


def init_db():
    """Create table if not exists, then clear any records from previous runs.
    Only the current session's dumps are kept in the database."""
    with _lock:
        conn = _connect()
        conn.execute("""
            CREATE TABLE IF NOT EXISTS dump_log (
                dump_id        TEXT PRIMARY KEY,
                truck_id       TEXT NOT NULL,
                timestamp      TEXT NOT NULL,
                step           INTEGER NOT NULL,
                center_row     INTEGER NOT NULL,
                center_col     INTEGER NOT NULL,
                center_x_m     REAL NOT NULL,
                center_y_m     REAL NOT NULL,
                payload_tonnes REAL NOT NULL,
                region         TEXT,
                height_before  REAL NOT NULL,
                height_after   REAL NOT NULL
            )
        """)
        # Wipe previous session's data — only log the current run
        conn.execute("DELETE FROM dump_log")
        conn.commit()
        conn.close()
        print("  [DB] Cleared previous session logs. Starting fresh.")


def next_dump_id() -> str:
    """Generate next sequential dump ID (DUMP-0001, DUMP-0002, …)."""
    with _lock:
        conn = _connect()
        row = conn.execute("SELECT COUNT(*) FROM dump_log").fetchone()
        n = (row[0] if row else 0) + 1
        conn.close()
    return f"DUMP-{n:04d}"


def record_dump(dump_id: str, truck_id: str, step: int,
                center_row: int, center_col: int,
                center_x_m: float, center_y_m: float,
                payload_tonnes: float, region: Optional[str],
                height_before: float, height_after: float):
    """Insert one dump record into the database."""
    ts = datetime.now(timezone.utc).isoformat()
    with _lock:
        conn = _connect()
        conn.execute("""
            INSERT OR IGNORE INTO dump_log VALUES
            (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (dump_id, truck_id, ts, step,
              center_row, center_col,
              center_x_m, center_y_m,
              payload_tonnes, region,
              height_before, height_after))
        conn.commit()
        conn.close()


def get_all_dumps() -> List[dict]:
    """Return all dump records as a list of dicts (newest first)."""
    with _lock:
        conn = _connect()
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM dump_log ORDER BY step DESC"
        ).fetchall()
        conn.close()
    return [dict(r) for r in rows]


def get_dump_count() -> int:
    with _lock:
        conn = _connect()
        n = conn.execute("SELECT COUNT(*) FROM dump_log").fetchone()[0]
        conn.close()
    return n
