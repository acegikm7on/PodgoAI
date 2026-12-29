"""Stored factory-profile captures -> tone_profiles.sqlite3 (P2.5); offline, no USB, no audio I/O.

Per preset and replay input:

- base (Amp+Cab on, everything else off) vs its DI -> analyze_io -> the amp_cab configuration,
  reference "di";
- each effect variant vs that same base -> analyze_ab -> the effect configuration, reference
  the amp_cab configuration id;
- the same effect recording vs its DI -> analyze_io -> the effect configuration, reference "di"
  (the measured Amp+Cab+effect combination; no extra recording). It does not need the base,
  so it is stored even when the base capture of that input is invalid; only the ON-minus-OFF
  row is then missing and listed under effects_without_valid_base;
- the optional original vs its DI -> analyze_io -> the full_chain configuration.

Writes are idempotent: the measurement key covers configuration, reference, input, relation
and the feature/vector/measurement versions, so a resumed or repeated ingest, or a second
preset with an identical Amp+Cab configuration, never duplicates a row. Feature repeat
errors come from the recorded A/A pairs of the same replay input.
"""
from __future__ import annotations

from podgoai.analyze.relations import profile_vector as pv


def versions() -> dict:
    from podgoai.analyze import MEASUREMENT_VERSION
    from podgoai.analyze.relations import FEATURES_VERSION
    return {"features_version": FEATURES_VERSION, "profile_vector_version": pv.PROFILE_VECTOR_VERSION,
            "measurement_version": MEASUREMENT_VERSION}


def _captures(job: dict) -> dict:
    """(slot, variant, take) -> completed capture result."""
    found = {}
    for task in job["tasks"]:
        result = task.get("result") or {}
        if task["kind"] == "profile_capture" and task["state"] == "completed" and result.get("cache"):
            found[(task["payload"]["slot"], task["payload"]["variant"], task["payload"]["take"])] = result
    return found


def _store_measurement(store, *, config_id, reference_id, relation, result, pair, firmware, job_id,
                       repeat, repeat_count, aligned) -> tuple[str, bool]:
    capture = pair["capture"]
    measurement_id, inserted = store.insert_measurement(
        config_id=config_id, reference_id=reference_id, input_id=capture["input_id"], relation=relation,
        result=result, versions=versions(), input_name=pair["take"], sample_rate=pair["rate"],
        firmware_version=None if firmware is None else str(firmware), alignment_verified=aligned, repeat_count=repeat_count,
        capture_path=capture.get("cache"), job_id=job_id)
    if inserted:
        store.write_features(measurement_id, pv.extract(result, relation), pv.units(), repeat)
    return measurement_id, inserted


def ingest_preset(store, job: dict, entry: dict, captures: dict, firmware=None) -> dict:
    from podgoai.analyze.relations import analyze_ab, analyze_io
    from podgoai.record import repeat_noise
    from podgoai.record.output_job import RATE, load_input
    from podgoai.record.reamp import resample
    from podgoai.record.relation_analysis import _body
    for row in entry["configurations"]:
        store.upsert_configuration(row)
    variants = {v["id"]: v for v in entry["variants"]}
    counts = {"inserted": 0, "existing": 0, "missing": [], "invalid": [], "unpaired": []}

    def note(inserted):
        counts["inserted" if inserted else "existing"] += 1

    for take in job["definition"]["takes"]:
        base_capture = captures.get((entry["slot"], "base", take))
        base_valid = base_capture is not None and not base_capture.get("error_code")
        if not base_valid:
            counts["missing" if base_capture is None else "invalid"].append(f"base:{take}")
        dry, rate, identity = load_input(take)
        if base_valid and identity != base_capture.get("input_id"):
            raise ValueError(f"replay input {take} changed since the measurement")
        di = resample(dry, rate, RATE)
        summary = repeat_noise.summary(input_id=identity)
        repeat, repeat_count = pv.repeat_errors(summary), summary.get("pairs") or 0
        common = dict(firmware=firmware, job_id=job["id"], repeat=repeat, repeat_count=repeat_count)
        base_body = base_aligned = None
        if base_valid:
            base_pair = {"take": take, "capture": base_capture, "di": di, "rate": RATE}
            base_body, base_aligned = _body(base_pair, full=True)
            note(_store_measurement(store, config_id=entry["amp_cab_config_id"], reference_id="di", relation="io",
                                    result=analyze_io(di, base_body, RATE), pair=base_pair, aligned=base_aligned,
                                    **common)[1])
        for variant_id, variant in variants.items():
            if variant_id == "base":
                continue
            capture = captures.get((entry["slot"], variant_id, take))
            if capture is None or capture.get("error_code"):
                counts["missing" if capture is None else "invalid"].append(f"{variant_id}:{take}")
                continue
            if capture.get("input_id") != identity:
                raise ValueError(f"{variant_id} of {entry['slot_label']} used a different replay input")
            pair = {"take": take, "capture": capture, "di": di, "rate": RATE}
            body, aligned = _body(pair, full=True)
            if variant["kind"] == "original":
                note(_store_measurement(store, config_id=variant["config_id"], reference_id="di", relation="io",
                                        result=analyze_io(di, body, RATE), pair=pair, aligned=aligned, **common)[1])
            else:
                if base_valid:
                    note(_store_measurement(store, config_id=variant["config_id"],
                                            reference_id=entry["amp_cab_config_id"], relation="ab",
                                            result=analyze_ab(base_body, body, RATE, di=di), pair=pair,
                                            aligned=aligned and base_aligned, **common)[1])
                else:
                    counts["unpaired"].append(f"{variant_id}:{take}")
                note(_store_measurement(store, config_id=variant["config_id"], reference_id="di", relation="io",
                                        result=analyze_io(di, body, RATE), pair=pair, aligned=aligned, **common)[1])
    return counts


def ingest_job(job: dict, persist, receipt, store_path=None) -> dict:
    """Ingest every preset whose captures finished; complete when all of them are in the database."""
    from podgoai.record.tone_profiles import ProfileStore
    captures = _captures(job)
    tasks = {t["id"]: t for t in job["tasks"]}
    done, pending, skipped = [], [], []
    totals = {"inserted": 0, "existing": 0, "missing": [], "invalid": [], "unpaired": []}
    with ProfileStore(store_path) as store:
        for entry in job["definition"]["profile"]["presets"]:
            label = entry["slot_label"]
            load = tasks.get(f"load-{label}") or {}
            if (load.get("result") or {}).get("skipped"):
                skipped.append({"slot": label, "reason": load["result"]["skipped"]})
                continue
            if receipt(f"ingested:{entry['slot']}"):
                done.append(label)
                continue
            if (tasks.get(f"discard-{label}") or {}).get("state") != "completed":
                pending.append(label)
                continue
            factory = receipt(f"factory:{entry['slot']}") or {}
            counts = ingest_preset(store, job, entry, captures, factory.get("firmware"))
            persist(f"ingested:{entry['slot']}", counts, "stored")
            for key in totals:
                totals[key] += counts.get(key, [] if key in ("missing", "invalid", "unpaired") else 0)
            done.append(label)
    return {"complete": not pending, "presets_ingested": len(done), "pending": pending, "skipped": skipped,
            "measurements_inserted": totals["inserted"], "measurements_existing": totals["existing"],
            "missing_captures": totals["missing"], "invalid_captures": totals["invalid"],
            "effects_without_valid_base": totals["unpaired"], "versions": versions()}
