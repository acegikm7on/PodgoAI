from concurrent.futures import ThreadPoolExecutor
import json
import logging
import queue
import sqlite3

import pytest

from podgoai import diagnostics as diag
from podgoai.diagnose import diagnose


def test_context_isolation_redaction_and_bounded_details(monkeypatch):
    rows = []
    monkeypatch.setattr(diag, "_publish", rows.append)

    def worker(i):
        with diag.operation("worker", job_id="private-name", run_id=str(i)):
            with diag.operation("command", command_id=str(i), payload=b"raw", token="secret"):
                with diag.operation("handshake", channel="read", generation=i):
                    diag.event("attempt")
                    for _ in range(20):
                        with diag.operation("packet", packet_index=1):
                            with diag.operation("send"):
                                diag.event("partial", body="secret")
                    diag.event("attempt")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker, range(10)))
    assert len(rows) == 30
    assert not any(word in json.dumps(rows) for word in ("private-name", "secret", "payload"))
    for row in rows:
        if row["op"] == "handshake":
            assert row["run"] == row["command_id"] == str(row["generation"])
            assert len(row["recent"]) == 12 and row["omitted"] > 0
            assert row["counts"]["attempt"] == 2
            assert row["counts"]["partial"] == 20
            assert row["timings_ms"]["send"] >= 0
    assert diag._current.get() is None


def test_missing_drain_count_does_not_raise():
    with diag.operation("handshake", channel="write"):
        diag.event("drained", count=None)
        diag.event("drained")
        diag.event("drained", count=3)
    with diag.operation("handshake", channel="read"):
        diag.event("drained", count="skip")


def test_log_congestion_does_not_change_command_result(monkeypatch):
    monkeypatch.setattr(diag, "_writer", True)
    monkeypatch.setattr(diag, "_pending", queue.Queue(maxsize=1))
    with diag.operation("request"):
        exc = OSError()
        exc.winerror = 10054
        record = logging.makeLogRecord({"exc_info": (OSError, exc, None)})
        assert diag._Disconnect().filter(record)
        with pytest.raises(RuntimeError, match="original"):
            with diag.operation("command"):
                raise RuntimeError("original")
    assert diag._pending.get_nowait()["active_count"] == 1


def test_rotation_legacy_missing_data_and_readonly_union(tmp_path):
    log = tmp_path / "mcp.log"
    db = tmp_path / "history.sqlite"
    assert diagnose(log, db)["first_attempt"] is None
    assert not db.exists()
    first = dict(op="handshake", at=10, server="s", channel="read", failed=False)
    def line(**kw):
        return "INFO PODTRACE " + json.dumps({**first, **kw}) + "\n"
    (tmp_path / "mcp.log.3").write_text(
        "2026-12-15 00:00:00 WARNING USB handshake attempt 1/5\n" +
        line(seq=1, counts={"attempt": 2}))
    log.write_text(line(seq=3, counts={"attempt": 1, "probe_ignored": 1}) +
                   line(seq=4, op="command", run="r", command_id="c") + "PODTRACE {")
    span = dict(category="device.command", reason="configure", command="status", start_s=0)
    report = dict(run_id="r", spans=[dict(span, end_s=2, command_id="c"),
                                     dict(span, end_s=3), dict(span, end_s=1, command_id="lost")])
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE receipts(id,job_id,payload)")
    conn.execute("INSERT INTO receipts VALUES ('performance:r','private',?)", (json.dumps(report),))
    conn.commit()
    conn.close()
    before = db.read_bytes()
    result = diagnose(log, db)
    assert db.read_bytes() == before
    assert result["coverage"]["missing_sequences"] == 1
    assert result["coverage"]["truncated_lines"] == result["coverage"]["invalid_events"] == 1
    assert result["legacy_unpaired"]["handshake_warnings"] == 1
    assert result["first_attempt"]["read"]["rate"] == .5
    assert result["reset_probe"] == {"read": {"answered": 0, "ignored": 1}}
    run, = result["runs"]
    assert run["missing_command_ids"] == run["unmatched_commands"] == 1
    assert run["recovery_s"] is None
    assert run["commands"]["status:configure"] == dict(count=3, p50_s=2, p95_s=3, wall_s=3)
