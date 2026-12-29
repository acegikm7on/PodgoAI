"""Offline USB and worker diagnostics. Never start a server or initialize a store."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sqlite3

from podgoai.diagnostics import job_key
from podgoai.record.performance import union_seconds


def _stats(values):
    values = sorted(values)
    return {"count": len(values), **{
        f"p{p}_s": round(values[math.ceil(len(values) * p / 100) - 1], 6)
        for p in (50, 95)}}


def _run(job, report, command_ids):
    spans = report.get("spans") or []
    tasks = [s for s in spans if s["category"] == "output.task"]
    recovery = [s for s in tasks if s["kind"] in ("output_restore", "output_cleanup")]
    groups = defaultdict(list)
    missing = unmatched = 0
    for s in spans:
        if s["category"] != "device.command":
            continue
        key = f"{s.get('command', 'unknown')}:{s.get('reason') or 'unknown'}"
        groups[key].append((s["start_s"], s["end_s"]))
        if not s.get("command_id"):
            missing += 1
        elif (report.get("run_id"), s["command_id"]) not in command_ids:
            unmatched += 1

    def duration(items):
        return union_seconds((s["start_s"], s["end_s"]) for s in items)

    counters = report.get("counters") or {}
    # Failed tasks can also be restore tasks. These views are not additive.
    return dict(job=job_key(job), run=report.get("run_id"), started_at=report.get("started_at"),
                server=report.get("server"), build=report.get("build"),
                trace_complete=report.get("complete"), elapsed_s=report.get("elapsed_s"),
                playback_s=report.get("playback_capture_s"),
                configure_mode=("baseline" if counters.get("configure_baseline") else
                                "shared" if counters.get("configure_shared") else None),
                shared_reads=counters.get("configure_shared_reads", 0)
                if counters.get("configure_shared") or counters.get("configure_baseline") else None,
                task_scope=("recovery_only" if tasks and tasks == recovery else
                            "failed_task" if any(s.get("failed") for s in tasks) else
                            "normal" if tasks and report.get("complete") else "unknown"),
                recovery_s=duration(recovery) if tasks else None,
                failed_task_s=duration(s for s in tasks if s.get("failed")) if tasks else None,
                missing_command_ids=missing, unmatched_commands=unmatched,
                command_union_s=duration(s for s in spans if s["category"] == "device.command")
                if spans else None,
                commands={key: dict(_stats(b-a for a, b in items), wall_s=union_seconds(items))
                          for key, items in groups.items()})


def diagnose(log, database, since=0):
    coverage, legacy = Counter(), Counter()
    sequences, first, commands = defaultdict(set), defaultdict(list), set()
    resets, runs = [], []
    handshake_groups = defaultdict(list)
    probes = defaultdict(Counter)
    for suffix in (".3", ".2", ".1", ""):
        path = log.with_name(log.name + suffix)
        if not path.is_file():
            continue
        coverage["files"] += 1
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    coverage["truncated_lines"] += 1
                if "PODTRACE " not in line:
                    if "USB handshake attempt" in line or "snapshot recovery:" in line:
                        try:
                            if datetime.fromisoformat(line[:19]).timestamp() >= since:
                                legacy["handshake_warnings" if "USB handshake" in line
                                       else "snapshot_recoveries"] += 1
                        except ValueError:
                            coverage["undated"] += 1
                    continue
                try:
                    row = json.loads(line.split("PODTRACE ", 1)[1])
                    seq = int(row["seq"])
                    seen = sequences[row["server"]]
                    if seq in seen:
                        coverage["duplicates"] += 1
                        continue
                    seen.add(seq)
                    if row["at"] < since:
                        continue
                    if row["op"] == "command":
                        commands.add((row.get("run"), row["command_id"]))
                    elif row["op"] == "handshake":
                        n = row["counts"].get("attempt")
                        for outcome in ("probe_answered", "probe_ignored"):
                            probes[row["channel"]][outcome[6:]] += row["counts"].get(outcome, 0)
                        if n:
                            success = n == 1 and not row["failed"]
                            first[row["channel"]].append(success)
                            group = (row["server"], row.get("run"), row["channel"],
                                     row.get("reason"), row.get("source"))
                            handshake_groups[group].append(success)
                        else:
                            coverage["unknown_attempts"] += 1
                    elif row["op"] == "reset":
                        resets.append({"at": row["at"], "active_count": row["active_count"],
                                       "overlapping_ids": [r["id"] for r in row["active"]]})
                except (ValueError, TypeError, KeyError, AttributeError):
                    coverage["invalid_events"] += 1
    coverage["missing_sequences"] = (sum(max(s)-len(s) for s in sequences.values() if s)
                                     if sequences else None)
    coverage["rotation_limit_reached"] = log.with_name(log.name + ".3").exists()
    if database.is_file():
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for job, payload in db.execute(
                    "SELECT job_id,payload FROM receipts WHERE id LIKE 'performance:%' ORDER BY rowid"):
                try:
                    report = json.loads(payload)
                    if report.get("started_at", 0) >= since:
                        runs.append(_run(job, report, commands))
                except (ValueError, TypeError, KeyError, AttributeError):
                    coverage["invalid_reports"] += 1
    else:
        coverage["database_missing"] = 1
    return dict(coverage=dict(coverage), legacy_unpaired=dict(legacy),
                first_attempt={k: {"success": sum(v), "total": len(v), "rate": sum(v)/len(v)}
                               for k, v in first.items()} or None,
                handshake_groups=[dict(server=s, run=r, channel=c, reason=why, source=src,
                                       success=sum(v), total=len(v))
                                  for (s, r, c, why, src), v in handshake_groups.items()],
                reset_probe={k: dict(v) for k, v in probes.items() if sum(v.values())} or None,
                reset_overlap=resets, runs=runs)


def main():
    base = Path(os.getenv("LOCALAPPDATA", Path.home())) / "PodgoAI"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=base / "mcp.log")
    parser.add_argument("--database", type=Path,
                        default=Path(os.getenv("PODGOAI_TAKES", base / "takes")) / "experiments.sqlite")
    parser.add_argument("--since", type=datetime.fromisoformat, help="Local ISO date or time")
    args = parser.parse_args()
    print(json.dumps(diagnose(args.log, args.database, args.since.timestamp() if args.since else 0),
                     indent=2))


if __name__ == "__main__":
    main()
