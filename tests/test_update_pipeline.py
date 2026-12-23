"""
Tests for the local-only update pipeline (scripts/update_all.ps1, src/db_stats.py)
and /api/update endpoints (200 / 401 / 409 / 429) using a fake Project 1.
"""
from __future__ import annotations

import json
import sqlite3
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from src.db_stats import count_race_sessions
from src.server import UpdateManager, create_server


def _create_fake_db(db_path: Path, race_keys: list[int]) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE IF NOT EXISTS sessions (session_key TEXT, session_name TEXT)")
    con.execute("DELETE FROM sessions")
    for k in race_keys:
        con.execute("INSERT INTO sessions VALUES (?, ?)", (str(k), "Race"))
    con.commit()
    con.close()


def _http_req(url: str, method: str = "GET", body: dict | None = None, headers: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_db_stats_counts_race_sessions(tmp_path: Path):
    db = tmp_path / "f1.db"
    _create_fake_db(db, [101, 102, 103])
    assert count_race_sessions(db) == 3
    assert count_race_sessions(tmp_path / "missing.db") == 0


def test_update_script_no_new_races_stops_cleanly(tmp_path: Path):
    # Fake Project 1 with 70 races (same as Project 3's current data/f1.db)
    p1_dir = tmp_path / "p1"
    (p1_dir / "pipeline").mkdir(parents=True)
    (p1_dir / ".env").write_text("OPENF1_BASE_URL=http://localhost\n", encoding="utf-8")
    p1_db = p1_dir / "data" / "f1.db"
    p3_races = count_race_sessions(Path("data/f1.db"))
    _create_fake_db(p1_db, list(range(1, p3_races + 1)))

    # Fake loader that exits 0 without adding races
    (p1_dir / "pipeline" / "run.py").write_text("print('fake loader: 0 new races')\n", encoding="utf-8")
    p1_py = Path(r"C:\pytorch_project\.venv\Scripts\python.exe")

    env = {
        **dict(__import__("os").environ),
        "PROJECT1_DIR": str(p1_dir),
        "PROJECT1_PYTHON": str(p1_py),
        "PROJECT1_DB": str(p1_db),
    }
    res = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "scripts/update_all.ps1", "-SkipGit"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0
    assert "No new races found" in res.stdout


def test_update_script_failing_loader_keeps_old_db(tmp_path: Path):
    p1_dir = tmp_path / "p1"
    (p1_dir / "pipeline").mkdir(parents=True)
    (p1_dir / ".env").write_text("OPENF1_BASE_URL=http://localhost\n", encoding="utf-8")
    p1_db = p1_dir / "data" / "f1.db"
    p3_races = count_race_sessions(Path("data/f1.db"))
    _create_fake_db(p1_db, list(range(1, p3_races + 1)))

    # Fake loader that fails (e.g. 401/403 from OpenF1)
    (p1_dir / "pipeline" / "run.py").write_text("import sys; print('403 Forbidden'); sys.exit(1)\n", encoding="utf-8")
    p1_py = Path(r"C:\pytorch_project\.venv\Scripts\python.exe")

    env = {
        **dict(__import__("os").environ),
        "PROJECT1_DIR": str(p1_dir),
        "PROJECT1_PYTHON": str(p1_py),
        "PROJECT1_DB": str(p1_db),
    }
    res = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "scripts/update_all.ps1", "-SkipGit"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0
    assert "WARNING: Project 1 loader" in res.stdout
    assert count_race_sessions(p1_db) == p3_races


def test_api_update_200_401_409_429(monkeypatch, tmp_path: Path):
    # Tiny dummy script that sleeps 0.4s and exits 0
    dummy_ps1 = tmp_path / "dummy_update.ps1"
    dummy_ps1.write_text("Start-Sleep -Milliseconds 400; Write-Output 'done'\n", encoding="utf-8")
    mgr = UpdateManager(script_path=dummy_ps1, cooldown_s=60)

    srv = create_server(host="127.0.0.1", port=0, update_manager=mgr)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # 1. 401 when UPDATE_KEY is set and missing
        monkeypatch.setenv("UPDATE_KEY", "secret123")
        c401, _ = _http_req(f"http://127.0.0.1:{port}/api/update", method="POST", body={})
        assert c401 == 401

        # 2. 200 with valid key
        c200, b200 = _http_req(
            f"http://127.0.0.1:{port}/api/update",
            method="POST",
            body={},
            headers={"X-Update-Key": "secret123"},
        )
        assert c200 == 200 and b200["ok"] is True

        # 3. 409 while still running
        c409, _ = _http_req(
            f"http://127.0.0.1:{port}/api/update",
            method="POST",
            body={},
            headers={"X-Update-Key": "secret123"},
        )
        assert c409 == 409

        # Wait for dummy script to finish -> 429 during cooldown
        for _ in range(20):
            _, st = _http_req(f"http://127.0.0.1:{port}/api/update/status")
            if not st["running"]:
                break
            time.sleep(0.1)
        c429, _ = _http_req(
            f"http://127.0.0.1:{port}/api/update",
            method="POST",
            body={},
            headers={"X-Update-Key": "secret123"},
        )
        assert c429 == 429
    finally:
        srv.shutdown()
        srv.server_close()
