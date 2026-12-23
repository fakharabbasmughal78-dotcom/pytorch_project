"""
db_stats.py - small read-only helper to count Race sessions in a SQLite f1.db.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from src import config


def count_race_sessions(db_path: Path) -> int:
    """Count distinct Race session_keys in a validated f1.db (read-only)."""
    if not db_path.exists():
        return 0
    uri = f"file:{db_path.as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        cur = con.execute(
            "SELECT COUNT(DISTINCT session_key) FROM sessions WHERE session_name = ?",
            (config.SESSION_TYPE,),
        )
        row = cur.fetchone()
        return int(row[0]) if row and row[0] is not None else 0
    finally:
        con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Count Race sessions in an f1.db file.")
    parser.add_argument("db_path", type=Path, help="Path to SQLite f1.db")
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    args = parser.parse_args()

    count = count_race_sessions(args.db_path)
    if args.json:
        print(json.dumps({"db_path": str(args.db_path), "race_sessions": count}))
    else:
        print(count)


if __name__ == "__main__":
    main()
