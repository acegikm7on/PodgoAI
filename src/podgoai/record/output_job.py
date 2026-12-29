"""Durable single-output measurement workflow; shares the one MCP worker/lock.

Hardware side effects have write-ahead receipts. Recovery does not depend on
clearing the global session stash and never discards an unrecognized buffer.
"""
import copy
import hashlib
import json
import math
import os
import uuid
from pathlib import Path

import numpy as np
from podgoai.record.takes import takes_dir
from podgoai.tone.common import parse_slot, slot_label
from podgoai.record.device_binding import fingerprint

KIND = "measure_output"
RATE = 48000

# Spec 02 lab-notes: body keys 2 and 6 hold {26, 98}-shaped edit-buffer UI
# state (focused/selected DSP chain index). Recall and slot inspection change
# them without touching audible models, knobs, or bypass. They must not fail
# source-buffer restoration after a temporary work-slot visit.
UI_BODY_KEYS = (2, 6)


def native_id(preset, clone=False):
    from podgoai.record.finalization import canonical
    body = copy.deepcopy(preset.body)
    if clone: body.pop(7, None)  # name/metadata changes on a saved copy
    return fingerprint(canonical(body))


def strip_ui_body(body):
    """Drop edit-buffer selection cursor fields that are not part of the tone."""
    cleaned = copy.deepcopy(body)
    for key in UI_BODY_KEYS:
        cleaned.pop(key, None)
    return cleaned


def tone_native_id(preset, clone=False):
    """Identity of audible/stored tone, ignoring UI selection cursor fields."""
    from podgoai.record.finalization import canonical
    body = strip_ui_body(preset.body)
    if clone:
        body.pop(7, None)
    return fingerprint(canonical(body))


def tone_equivalent(a, b):
    return tone_native_id(a) == tone_native_id(b)


def _order_controllers(body):
    """Sort controller rows by ordinal. False when the table is ambiguous.

    Ordinals, definitions, and values stay attached to each other. A recall
    that only permutes those rows is not a controller-setting change.
    """
    table = body.get(4)
    if not table:
        return True
    if not isinstance(table, list):
        return False
    seen = set()
    for group in table:
        if not group:
            continue
        if not isinstance(group, list):
            return False
        for row in group:
            if (not isinstance(row, dict) or type(row.get(0)) is not int
                    or not 0 <= row[0] < 64 or row[0] in seen):
                return False
            seen.add(row[0])
        group.sort(key=lambda row: row[0])
    return True


def copy_equivalent(a, b):
    """Full native comparison permitting only unique controller-row ordering.

    Keep ordinal IDs, associated definitions and all snapshot value rows intact.
    UI selection cursor fields (body keys 2 and 6) are ignored.
    Name/metadata (body key 7) is ignored so a saved copy can match its source.
    """
    from podgoai.record.finalization import canonical
    bodies = [strip_ui_body(p.body) for p in (a, b)]
    for body in bodies:
        body.pop(7, None)
        if not _order_controllers(body):
            return False
    return canonical(bodies[0]) == canonical(bodies[1])


def buffer_equivalent(a, b):
    """Same audible/stored preset, allowing only UI cursor and controller row order.

    Body key 7 stays in the comparison. Snapshot values and controller settings
    that actually change still fail.
    """
    from podgoai.record.finalization import canonical
    bodies = [strip_ui_body(p.body) for p in (a, b)]
    for body in bodies:
        if not _order_controllers(body):
            return False
    return canonical(bodies[0]) == canonical(bodies[1])


def device_identity_accepted(origin, native):
    """Live hash matches the frozen backup or a previously verified equivalent buffer."""
    if native == origin.get("native_id"):
        return True
    return native in (origin.get("device_native_ids") or [])


def read_origin_backup(origin):
    """Load the captured native backup. Its hash must stay the original one."""
    import msgpack
    from podgoai.preset.l6helix import parse_body
    backup = parse_body(msgpack.unpackb(Path(origin["backup"]).read_bytes(), strict_map_key=False))
    if native_id(backup) != origin["native_id"]:
        raise RuntimeError("original native backup identity changed")
    return backup


def _field_path(parts):
    text = "body"
    for part in parts:
        text += "." + str(part)
    return text


def native_field_diff(backup_preset, live_preset, limit=40):
    """Paths that still differ after ignoring UI cursor and controller row order.

    Scalar values are included. Large nested values are expanded until `limit`.
    Returns (fields, controller_table_ambiguous).
    """
    from podgoai.record.finalization import canonical
    left_try = strip_ui_body(backup_preset.body)
    right_try = strip_ui_body(live_preset.body)
    ambiguous = not _order_controllers(left_try) or not _order_controllers(right_try)
    if ambiguous:
        left = strip_ui_body(backup_preset.body)
        right = strip_ui_body(live_preset.body)
    else:
        left, right = left_try, right_try
    fields = []

    def add(entry):
        if len(fields) < limit:
            fields.append(entry)

    def walk(a, b, path):
        if len(fields) >= limit:
            return
        if isinstance(a, float) or isinstance(b, float):
            a, b = canonical(a), canonical(b)
        if isinstance(a, dict) and isinstance(b, dict):
            for key in list(dict.fromkeys([*a.keys(), *b.keys()])):
                if key not in a or key not in b:
                    add({"path": _field_path(path + [key]), "kind": "missing",
                         "side": "backup" if key not in a else "observed"})
                else:
                    walk(a[key], b[key], path + [key])
            return
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                add({"path": _field_path(path), "kind": "length",
                     "backup": len(a), "observed": len(b)})
            for index, (item_a, item_b) in enumerate(zip(a, b)):
                walk(item_a, item_b, path + [index])
            return
        if type(a) is not type(b):
            add({"path": _field_path(path), "kind": "type",
                 "backup_type": type(a).__name__, "observed_type": type(b).__name__})
            return
        left_value, right_value = canonical(a), canonical(b)
        if left_value == right_value:
            return
        entry = {"path": _field_path(path), "kind": "value"}
        if isinstance(left_value, (str, int, float, bool)) or left_value is None:
            if isinstance(left_value, str) and len(left_value) > 80:
                left_value = left_value[:80] + "…"
            if isinstance(right_value, str) and len(right_value) > 80:
                right_value = right_value[:80] + "…"
            entry["backup"] = left_value
            entry["observed"] = right_value
        else:
            entry["backup_type"] = type(left_value).__name__
            entry["observed_type"] = type(right_value).__name__
        add(entry)

    if canonical(left) != canonical(right):
        walk(left, right, [])
    return fields, ambiguous


def native_bypass_matches(before, after, slot, enabled):
    """Validate DSP bypass plus its own snapshot/live LED side effects only."""
    from podgoai.preset.editor import (PresetEditor, FS_GROUPS, FS_TARGET,
        FST_BLOCK, FST_ENABLED, FST_LEDCOLOR)
    if before.body.get(7) != after.body.get(7): return False
    editor = PresetEditor(copy.deepcopy(before))
    editor.set_bypass(slot, enabled)
    variants = [copy.deepcopy(editor.preset)]
    editor.set_snapshot_block_enabled(editor.preset.current_snapshot, slot, enabled)
    variants.append(copy.deepcopy(editor.preset))
    for variant in variants:
        try:
            groups = (variant.body.get(3) or {}).get(FS_GROUPS) or []
            observed = (after.body.get(3) or {}).get(FS_GROUPS) or []
            for i, group in enumerate(groups):
                for j, row in enumerate(group or []):
                    target = row[FS_TARGET]
                    if target[FST_BLOCK] != slot+1: continue
                    actual = observed[i][j][FS_TARGET]
                    if actual[FST_BLOCK] != slot+1: return False
                    if actual[FST_ENABLED] not in (target[FST_ENABLED], bool(enabled)): return False
                    color = actual[FST_LEDCOLOR]
                    if type(color) is not int or not 0 <= color <= 0xffffff: return False
                    target[FST_ENABLED] = actual[FST_ENABLED]
                    target[FST_LEDCOLOR] = color
            if copy_equivalent(variant, after): return True
        except (KeyError, IndexError, TypeError):
            continue
    return False


def blank_template(reference=None):
    from podgoai.preset.editor import PresetEditor
    from podgoai.preset.preset import load_pgp
    from podgoai.preset.local_data import require_default_preset
    try:
        path = require_default_preset()
    except (FileNotFoundError, ValueError) as exc:
        raise RuntimeError(str(exc)) from exc
    from podgoai.preset.editor import require_importable_models
    document = load_pgp(path)
    try:
        require_importable_models(document)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    blank, _ = PresetEditor.from_pgp(document)
    # Firmware fills native default fields absent from the portable .pgp.
    # Use only an explicitly reset, away/back verified baseline for this exact
    # product/firmware and unchanged local template, never learn from a slot name.
    if reference is not None:
        key = fingerprint(reference.body.get(7) or {})[:16]
        profile = takes_dir() / 'default-profiles' / (key + '.json')
        if profile.is_file():
            entry = json.loads(profile.read_text(encoding='utf-8'))
            if (entry.get('stored_readback_verified') is True and
                    entry.get('template_sha256') == hashlib.sha256(path.read_bytes()).hexdigest()):
                return path, entry['clone_id']
    return path, native_id(blank.preset, True)


def register_device_default(preset, *, stored_readback_verified=False):
    """Register the readback of an explicitly authorized default reset, offline.

    Does not touch hardware. A random slot named New Preset is not evidence.
    Full portable tone, snapshot/controller/footswitch settings must match too.
    """
    if stored_readback_verified is not True:
        raise ValueError('away/back stored-default verification required')
    from podgoai.preset.editor import PresetEditor
    from podgoai.preset.preset import load_pgp
    from podgoai.preset.local_data import require_default_preset
    from podgoai.record.finalization import canonical
    path = require_default_preset()
    from podgoai.preset.editor import require_importable_models
    document = load_pgp(path)
    require_importable_models(document)
    expected, _ = PresetEditor.from_pgp(document)
    if canonical(PresetEditor(preset).to_pgp('New Preset')['data']['tone']) != canonical(
            expected.to_pgp('New Preset')['data']['tone']):
        raise ValueError('device default tone differs from shipped template')
    entry = {'clone_id': native_id(preset, True),
             'template_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
             'metadata': preset.body.get(7), 'stored_readback_verified': True}
    key = fingerprint(preset.body.get(7) or {})[:16]
    folder = takes_dir()/'default-profiles'; folder.mkdir(parents=True,exist_ok=True)
    target=folder/(key+'.json'); temporary=target.with_suffix('.tmp')
    temporary.write_text(json.dumps(entry),encoding='utf-8');os.replace(temporary,target)
    return entry


def load_input(take_id):
    """Immutable replay input: samples, rate and content identity."""
    from podgoai.record.ab_capture import load_di
    _, di, rate = load_di(take_id)
    data = np.asarray(di, dtype=np.float32).reshape(-1)
    from podgoai.analyze import CLIP_LEVEL
    if not len(data) or not np.isfinite(data).all() or np.max(np.abs(data)) >= CLIP_LEVEL:
        raise ValueError("invalid or clipped replay input")
    return data, int(rate), fingerprint({"sha256": hashlib.sha256(data.tobytes()).hexdigest(),
        "rate": int(rate), "samples": len(data)})


def reanalyze_capture(capture):
    """Offline analysis of a stored capture from its cached output; no hardware.

    The cache hash and replay input identity must still match what was measured.
    Returns the capture with current levels, alignment and event-level values.
    """
    from podgoai.record import output_levels
    from podgoai.record.reamp import resample
    dry, rate, identity = load_input(capture['take'])
    if identity != capture['input_id']: raise RuntimeError('input changed before reanalysis')
    with np.load(capture['cache'], allow_pickle=False) as cached:
        output = cached['output']; meta = json.loads(str(cached['metadata']))
    if hashlib.sha256(output.tobytes()).hexdigest() != meta['output_sha256']:
        raise RuntimeError('cached output content changed before reanalysis')
    samples = resample(dry, rate, RATE)
    if len(output) != len(samples)+round(1.5*RATE): raise RuntimeError('cached output truncated')
    stored = meta.get('alignment')
    updated = copy.deepcopy(capture)
    updated.update(output_levels.analyze(samples, output, RATE, stored))
    return updated


def reanalyze_job(store, job_id):
    """Recompute completed captures and the aggregate of a finished measurement.

    Reads cached audio only. Refuses while a job is active. Previous values are
    kept in analysis-update receipts; the device and its recovery are untouched.
    """
    from podgoai.record import output_levels
    job = store.snapshot(job_id)
    if job['definition'].get('kind') != KIND: raise ValueError('not a single-output measurement job')
    if job['state'] in ('running', 'ready', 'queued'):
        raise RuntimeError('measurement job is active; reanalyze after it stops')
    captures = []
    for t in job['tasks']:
        if t['kind'] != 'output_capture' or t['state'] != 'completed': continue
        capture = copy.deepcopy(t['result'])
        if not output_levels.current(capture):
            updated = reanalyze_capture(capture)
            store.write_receipt('output:'+job_id+':analysis-update:'+uuid.uuid4().hex, job_id, 'recorded',
                {'task': t['id'], 'before': {k: capture.get(k) for k in ('levels', 'alignment', 'event_level')}})
            with store.db:
                store.db.execute('UPDATE tasks SET result=? WHERE job_id=? AND id=?',
                                 (json.dumps(updated), job_id, t['id']))
            capture = updated
        captures.append(capture)
    if not captures: raise RuntimeError('no completed capture to analyze')
    result = aggregate_captures(captures)
    complete = len(captures) == len(job['definition']['takes'])
    if complete:
        before = next((t['result'] for t in job['tasks'] if t['kind'] == 'output_aggregate' and t['state'] == 'completed'), None)
        if before is not None:
            store.write_receipt('output:'+job_id+':analysis-update:'+uuid.uuid4().hex, job_id, 'recorded',
                {'task': 'aggregate', 'before_event_level': (before or {}).get('event_level')})
            with store.db:
                store.db.execute("UPDATE tasks SET result=? WHERE job_id=? AND kind='output_aggregate'",
                                 (json.dumps({**before, **result}), job_id))
    return {'job_id': job_id, 'state': job['state'], 'captures': len(captures), 'complete': complete,
            'measurement': result, 'hardware_accessed': False}


def aggregate_captures(captures):
    from podgoai.record import output_levels
    return {**output_levels.summarize([c["levels"] for c in captures]),
            "event_level": output_levels.summarize_events(captures),
            "takes": [c["take"] for c in captures],
            "new_outputs": sum(not c["reused_output"] for c in captures)}


def validate(definition):
    d = copy.deepcopy(definition)
    allowed = {'kind','takes','external_token','source_slot','work_slot','snapshot',
               'enabled','isolate','preflight','max_render_attempts','device','device_choice',
               'chain_mode','send_db','refresh','refresh_reason','job'}
    if set(d)-allowed: raise ValueError('unsupported output measurement fields: '+str(sorted(set(d)-allowed)))
    if d.get('snapshot') is None: d.pop('snapshot',None)
    d["kind"] = KIND
    takes = d.get("takes")
    if (not isinstance(takes, list) or not 1 <= len(takes) <= 32
            or any(not isinstance(t, str) or not t.strip() for t in takes)):
        raise ValueError("takes must contain 1..32 distinct immutable input ids")
    from podgoai.record.virtual_di import canonical
    takes = d["takes"] = [canonical(t) for t in takes]
    if len(set(takes)) != len(takes):
        raise ValueError("takes must contain 1..32 distinct immutable input ids")
    if not isinstance(d.get("external_token"), str) or not d["external_token"].strip():
        raise ValueError("nonempty external chain context is required")
    if d.get("source_slot") is not None: parse_slot(d["source_slot"])
    if d.get("work_slot") is not None: parse_slot(d["work_slot"])
    if d.get("snapshot") is not None and (type(d["snapshot"]) is not int or not 0 <= d["snapshot"] <= 3):
        raise ValueError("snapshot must be 0..3")
    d.setdefault('chain_mode','current')
    if d['chain_mode'] not in ('current','fx_loop_only'):
        raise ValueError('chain_mode must be current or fx_loop_only')
    if d['chain_mode'] == 'fx_loop_only' and d.get('enabled'):
        raise ValueError('fx_loop_only and explicit enabled overrides are mutually exclusive')
    if 'send_db' in d:
        import math
        value = d['send_db']
        if (type(value) not in (int, float) or not math.isfinite(value)
                or not -60 <= value <= 6 or d['chain_mode'] != 'fx_loop_only'):
            raise ValueError('send_db requires FX-loop-only mode and finite -60..6 dB')
        d['isolate'] = True
    bypass = d.setdefault("enabled", {})
    if not isinstance(bypass, dict): raise ValueError("enabled must map chain slots to booleans")
    if any(not str(s).isdigit() or not 0 <= int(s) <= 9 or type(v) is not bool for s,v in bypass.items()):
        raise ValueError("enabled must map slots 0..9 to booleans")
    d["enabled"] = {str(s): v for s,v in bypass.items()}
    d.setdefault("isolate", bool(bypass) or d.get("work_slot") is not None or d['chain_mode'] == 'fx_loop_only')
    d.setdefault("preflight", True)
    d.setdefault("refresh", False)
    d.setdefault("refresh_reason", "")
    if any(type(d[k]) is not bool for k in ("isolate", "preflight", "refresh")):
        raise ValueError("isolate/preflight/refresh must be boolean")
    if not isinstance(d["refresh_reason"], str):
        raise ValueError("refresh_reason must be a string")
    if d["refresh"] and not d["refresh_reason"].strip():
        raise ValueError("refresh requires an explicit refresh_reason; use cached results by default")
    if not d["refresh"]:
        d.pop("refresh_reason", None)
    if (bypass or d['chain_mode'] == 'fx_loop_only') and not d["isolate"]:
        raise ValueError("bypass edits require a job-owned WIP")
    d.setdefault("max_render_attempts", len(takes) * 2 + 2)
    if type(d["max_render_attempts"]) is not int or not 1 <= d["max_render_attempts"] <= 128:
        raise ValueError("max_render_attempts must be 1..128")
    from podgoai.record.takes import require_dedicated_dis
    required = slot_label(parse_slot(d["source_slot"])) if d.get("source_slot") is not None else None
    require_dedicated_dis(takes, required)
    from podgoai.record.device_binding import inventory, select, resolve
    d["device"] = (resolve(d["device"], inventory()) if d.get("device")
                   else select(inventory(), d.pop("device_choice", None)))
    from podgoai.record.comparison_spec import attach_job
    return attach_job(d)


def plan(d):
    tasks = [dict(id="prepare", phase="prepared", kind="output_prepare"),
             dict(id="configure", phase="prepared", kind="output_configure")]
    if d["preflight"]:
        tasks.append(dict(id="preflight", phase="prepared", kind="output_preflight"))
    for i,take in enumerate(d["takes"]):
        tasks.append(dict(id="capture-"+str(i), phase="measuring", kind="output_capture", payload={"take": take}))
    tasks += [dict(id="aggregate", phase="validating", kind="output_aggregate"),
              dict(id="restore", phase="recovering", kind="output_restore"),
              dict(id="cleanup", phase="cleaning", kind="output_cleanup")]
    return tasks


class OutputAdapter:
    def __init__(self, pedal, store, job_id, definition, audit=None):
        self.pedal, self.store, self.job_id, self.d, self.audit = pedal, store, job_id, definition, audit
        self.bundle = None

    def receipt(self, key):
        row = self.store.receipt("output:"+self.job_id+":"+key)
        return json.loads(row["payload"]) if row else None

    def persist(self, key, payload, state="recorded"):
        self.store.write_receipt("output:"+self.job_id+":"+key, self.job_id, state, payload)
        return payload

    def call(self, command, *args, reason=None):
        from podgoai.diagnostics import operation
        from podgoai.pedal.command_trace import OBSERVER
        events = []
        task = getattr(self, "current_task", None)
        phase = (task or "direct").split("-")[0]
        details = {"command_id": uuid.uuid4().hex, "command": command,
                   "phase": phase, "reason": reason or f"{phase}.{command}"}
        key = "command:"+details["command_id"]
        record = {**details, "arguments": list(args),
            "task": task, "command_sent": None,
            "completion_received": None, "readback_verified": False,
            "storage_verified": False, "communication_unstable": False}
        self.persist(key, record, "dispatching")
        device = self.pedal.device
        device.last_write_outcome = None
        token = OBSERVER.set(events.append)
        try:
            from podgoai.record.performance import span
            with operation('command', **details), span('device.command', **details):
                result = getattr(self.pedal, command)(*args)
            if isinstance(result, dict) and result.get("ok") is False:
                raise RuntimeError(result.get("error") or command+" failed")
            record["result"] = result
            return result
        except Exception as exc:
            record["error"] = str(exc)
            record["result_uncertain"] = True
            raise
        finally:
            OBSERVER.reset(token)
            sent = {(e["opcode"], e["transaction"]) for e in events if e["stage"] == "sent"}
            acked = {(e["opcode"], e["transaction"]) for e in events if e["stage"] == "acknowledged"}
            if sent:
                record["command_sent"] = True
                record["completion_received"] = sent <= acked
            record["protocol"] = events
            outcome = getattr(device, "last_write_outcome", None)
            if isinstance(outcome, dict):
                record["transport_outcome"] = outcome
                record["readback_verified"] = bool(outcome.get("readback_verified"))
            record["communication_unstable"] = bool(
                record.get("error") or (sent and not sent <= acked)
                or (outcome and not outcome.get("refresh_acknowledged", True)))
            self.persist(key, record, "finished")
            if self.audit: self.audit(record)
            if record["communication_unstable"]:
                self.persist("communication", {"unstable": True, "last_command": record})

    def read(self):
        from podgoai.record.performance import span
        with span('device.native_read'):
            return self.pedal.device.active_preset()

    def observed(self, reason="observe_native_state"):
        preset = self.read()
        return {"native_id": native_id(preset), "clone_id": native_id(preset, True),
                "state": self.call("status", reason=reason)}

    def assert_owner(self, reason="verify_ownership"):
        owner = self.receipt("owner")
        if not owner: raise RuntimeError("no measurement ownership receipt")
        observed = self.observed(reason)
        if observed['native_id'] not in owner['allowed_ids']:
            self.reconcile_bypass_readback(owner, observed)
        if (observed["state"].get("setlist") != 1 or observed["state"].get("slot") != owner["slot"]
                or observed["native_id"] not in owner["allowed_ids"]):
            raise RuntimeError("unrecognized edit buffer; refusing to discard possible user edits")
        return observed

    def reconcile_bypass_readback(self, owner, observed):
        pending = self.receipt('pending-bypass')
        if not pending or observed['state'].get('slot') != owner['slot']:
            return False
        import msgpack
        from podgoai.preset.l6helix import parse_body
        before = parse_body(msgpack.unpackb(Path(pending['before']).read_bytes(), strict_map_key=False))
        if native_id(before) != pending['before_id'] or native_id(before) not in owner['allowed_ids']:
            return False
        after = self.read()
        if native_id(after) != observed['native_id'] or not native_bypass_matches(
                before, after, pending['slot'], pending['enabled']):
            return False
        owner['allowed_ids'].append(observed['native_id'])
        self.persist('owner', owner, 'native_bypass_side_effects_verified')
        self.persist('bypass-readback', {'verified': True, 'slot': pending['slot'],
            'scope': 'only requested bypass, selected snapshot enable and that block live LED'})
        return True

    def mutate(self, command, *args):
        from podgoai.preset.editor import PresetEditor
        owner = self.receipt("owner")
        self.assert_owner(f"{command}.verify_owner_before_write")
        before = self.read()
        predicted = PresetEditor(copy.deepcopy(before))
        if command == 'set_bypass':
            import msgpack
            folder = takes_dir()/'output'/self.job_id
            path = folder/('before-bypass-'+uuid.uuid4().hex+'.msgpack')
            path.write_bytes(msgpack.packb(before.body, use_bin_type=True))
            self.persist('pending-bypass', {'before': str(path), 'before_id': native_id(before),
                'slot': int(args[0]), 'enabled': bool(args[1])}, 'pending')
        if command == "set_input_source":
            from podgoai.preset.catalog import input_source_value
            predicted.set_input_source(input_source_value(args[0]))
        elif command == "set_bypass": predicted.set_bypass(int(args[0]), bool(args[1]))
        elif command == "set_param":
            from podgoai.tone.common import _chain_param_names
            slot, name, value = args
            if name != 'Send' or self.d.get('send_db') != value:
                raise ValueError('only the defined FX Loop Send override is authorized')
            if self.call('status', reason='verify_send_model')['chain'][slot].get('model') not in ('HD2_FXLoopMono1','HD2_FXLoopStereo1_2'):
                raise ValueError('Send override requires existing supported FX Loop')
            predicted.set_param(slot, _chain_param_names(predicted, slot).index(name), value)
        elif command == "set_snapshot":
            from podgoai.preset import l6helix
            # Object 22 may retain base DSP values; accept the raw selection-only
            # representation and the known selected-snapshot projection.
            predicted.body[l6helix.BODY_SNAPSHOTS][l6helix.SNAPS_CURRENT] = int(args[0])
            owner['allowed_ids'].append(native_id(predicted.preset))
            predicted.recall_snapshot_locally(int(args[0]))
        else: raise ValueError("unsupported output-job mutation")
        owner["allowed_ids"] = list(set(owner["allowed_ids"] + [native_id(predicted.preset)]))
        self.persist("owner", owner, "pending_mutation")
        try:
            result = self.call(command, *args, reason=f"apply.{command}")
        except Exception:
            # Write-ahead predicted state enables bounded recovery after a lost ACK.
            self.assert_owner(f"{command}.uncertain_write_readback")
            raise
        observed = self.observed(f"{command}.write_readback")
        state = observed["state"]
        if command == "set_input_source" and self.call("read_input_source", reason="verify_input_write").get("source") != args[0]:
            raise RuntimeError("input source readback mismatch")
        if command == "set_snapshot" and state.get("snapshot") != args[0]:
            raise RuntimeError("snapshot readback mismatch")
        if command == "set_bypass" and state["chain"][int(args[0])]["enabled"] != args[1]:
            raise RuntimeError("bypass readback mismatch")
        if observed["native_id"] not in owner["allowed_ids"]:
            self.reconcile_bypass_readback(owner, observed)
        if observed["native_id"] not in owner["allowed_ids"]:
            raise RuntimeError("native state changed outside the measurement contract")
        owner["allowed_ids"] = [observed["native_id"]]
        self.persist("owner", owner, "readback_verified")
        self.persist("last-readback", {"command": command, "actual": state,
            "readback_verified": True, "storage_verified": False})
        return result

    def ensure_quiet_transport(self):
        if (self.receipt("communication") or {}).get("unstable"):
            raise RuntimeError("communication_unstable: measurement stopped after state readback; recovery only")

    def input(self, take_id):
        return load_input(take_id)

    def prepare(self, task, job):
        from podgoai.record.device_binding import resolve, inventory
        binding = self.d["device"]
        host = binding["input"]["host"].lower()
        resolve(binding, inventory("asio") if host == "asio" else inventory())
        info = getattr(self.pedal.device, "info", None)
        from podgoai.record.device_binding import require_control
        require_control(self.d['device'], info)
        self.persist("readiness", {"device_discovered": True, "control_verified": True,
            "audio_path_recognized": True, "stream_verified": False, "signal_received": False})
        manifest = {t: self.input(t)[2] for t in self.d["takes"]}
        previous = self.receipt("inputs")
        if previous is not None and previous != manifest:
            raise RuntimeError("replay input contents changed; create a new measurement revision")
        self.persist("inputs", manifest)
        origin = self.receipt("origin")
        if origin is None:
            initial = self.call("status", reason="prepare.identify_source")
            if initial.get("setlist") != 1: raise ValueError("User setlist source required")
            if self.d.get("source_slot") is not None and initial["slot"] != parse_slot(self.d["source_slot"]):
                raise ValueError("source must be the active preset; select it after saving any user edits")
            from podgoai.record.takes import require_dedicated_dis
            from podgoai.record.comparison_spec import job_of
            # Bind DIs to the actual measurement slot before any cache or buffer mutation.
            # A setting change replays one DI on both sides, so its tag is not the preset's.
            if job_of(self.d)["purpose"] == "preset_output":
                require_dedicated_dis(self.d["takes"], slot_label(initial["slot"]))
            import msgpack
            raw = self.read()
            folder = takes_dir()/"output"/self.job_id
            folder.mkdir(parents=True, exist_ok=True)
            path = folder/"original.msgpack"
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(msgpack.packb(raw.body, use_bin_type=True))
            os.replace(temporary, path)
            origin = self.persist("origin", {"slot": initial["slot"], "state": initial,
                "native_id": native_id(raw), "clone_id": native_id(raw, True),
                "input_source": self.call("read_input_source", reason="prepare.backup_input")["source"], "backup": str(path)})
        elif not device_identity_accepted(origin, self.observed("prepare.resume_identity")["native_id"]):
            # An existing owned WIP is reconciled below. A UI-only or controller-row
            # permutation is recorded against the frozen backup hash, not adopted as a new backup.
            owner = self.receipt("owner")
            if not owner:
                observed = self.observed("prepare.reconcile_original")
                backup = read_origin_backup(origin)
                current = self.read()
                if not buffer_equivalent(current, backup):
                    self.record_native_diff(origin, backup, current, observed,
                                            "original changed before measurement resume")
                    raise RuntimeError("original changed before measurement resume")
                self.record_equivalent_device(origin, observed, current, backup)
        work = self.receipt("work")
        if self.d["isolate"]:
            if work is None:
                listed = self.call("list_presets", "user", reason="prepare.find_work_slot")["presets"]
                if self.d.get("work_slot") is not None:
                    candidates = [p for p in listed if p["slot"] == parse_slot(self.d["work_slot"])]
                else: candidates = [p for p in listed if p.get("name") == "New Preset"]
                # An explicit work_slot is a preference, not a reason to stop
                # when another confirmed-empty slot is available.
                candidates += [p for p in sorted(listed, key=lambda p: (p.get('name') != 'New Preset', p['slot']))
                               if p not in candidates]
                candidates = [p for p in candidates if p.get('name') == 'New Preset'
                              and p['slot'] != origin['slot']]
                default_reset_path, default_reset_id = blank_template(self.read())
                reserved = {
                    work['slot']
                    for row in self.store.db.execute(
                        "SELECT payload FROM receipts WHERE job_id != ? AND id LIKE 'output:%:work'",
                        (self.job_id,),
                    )
                    if not (work := json.loads(row['payload'])).get('released')
                }
                attempts = self.receipt('slot-search') or []
                candidate = None
                for option in candidates:
                    if option['slot'] in reserved:
                        attempts.append({'slot': option['slot'], 'result': 'owned_by_another_job'})
                        self.persist('slot-search', attempts)
                        continue
                    self.persist('inspection', {'slot': option['slot'], 'empty_id': default_reset_id, 'name': option.get('name')}, 'pending')
                    try:
                        self.call('recall', 'user', option['slot'], reason="prepare.inspect_candidate")
                        empty = self.observed("prepare.verify_blank")
                        valid = (empty['state'].get('name') == 'New Preset'
                                 and empty['clone_id'] == default_reset_id)
                        if valid:
                            self.persist('inspection', {'slot':option['slot'],'empty_id':default_reset_id,'name':'New Preset'}, 'verified')
                        attempts.append({'slot': option['slot'], 'result': 'verified_blank' if valid else 'not_verified_blank',
                                         'observed_id': empty['clone_id']})
                        self.persist('slot-search', attempts)
                        if valid:
                            import msgpack
                            raw_empty = self.read()
                            if native_id(raw_empty, True) != default_reset_id:
                                raise RuntimeError('candidate changed during slot inspection')
                            folder = takes_dir()/'output'/self.job_id
                            before_path = folder/'work-before.msgpack'
                            temporary = before_path.with_suffix('.tmp')
                            temporary.write_bytes(msgpack.packb(raw_empty.body, use_bin_type=True))
                            os.replace(temporary, before_path)
                            candidate = {**option, 'empty_name': empty['state']['name'],
                                'empty_id': default_reset_id, 'reset_template': str(default_reset_path),
                                'before_clone_id':empty['clone_id'],
                                'native_backup': str(before_path)}
                    finally:
                        self.call('recall', 'user', origin['slot'], reason="prepare.return_after_inspection")
                        self.restore_source_buffer(origin)
                    if candidate is not None:
                        break
                if candidate is None:
                    self.persist('slot-search-exhausted', {'examined': attempts,
                        'request': 'select or authorize resetting a work slot; occupied preset contents were not overwritten',
                        'question': 'No empty slot is available. Which slot should be cleared for temporary work?' })
                    raise RuntimeError('no verified empty work slot; all eligible candidates examined')
                name = "WIP "+slot_label(origin["slot"])+" "+self.job_id[:8]
                if len(name.encode("utf-8")) > 16: raise ValueError("work name exceeds safe 16-byte limit")
                work = self.persist("work", {"job_id": self.job_id, "slot": candidate["slot"],
                    "name": name, "source_clone_id": origin["clone_id"], "released": False,
                    'empty_name': candidate['empty_name'], 'empty_id': candidate['empty_id'],
                    'reset_template': candidate['reset_template'], 'native_backup': candidate['native_backup'],
                    'before_clone_id': candidate['before_clone_id']}, "pending_copy")
                result = self.call("save_preset", name, "user", work["slot"], reason="prepare.copy_work")
                if not result.get("saved"): raise RuntimeError("WIP copy save was not acknowledged")
                self.call("recall", "user", origin["slot"], reason="prepare.leave_copy")
            self.call("recall", "user", work["slot"], reason="prepare.load_work")
            observed = self.observed("prepare.verify_stored_work")
            if not self.verify_work_copy(work, observed, origin):
                raise RuntimeError("WIP copy does not match its job ownership receipt")
            work["stored_id"] = observed["native_id"]
            self.persist("work", work, "storage_verified")
            owner = {"job_id": self.job_id, "slot": work["slot"], "allowed_ids": [observed["native_id"]]}
        else:
            if self.call("status", reason="prepare.check_source_slot")["slot"] != origin["slot"]:
                self.call("recall", "user", origin["slot"], reason="prepare.load_source")
            observed = self.restore_source_buffer(origin)
            owner = {"job_id": self.job_id, "slot": origin["slot"], "allowed_ids": [observed["native_id"]]}
        self.persist("owner", owner, "readback_verified")
        return {"backup": origin["backup"], "source_slot": origin["slot"], "work": work,
                "device_id": self.d["device"]["device_id"]}

    def verify_work_copy(self, work, actual, origin):
        if (work.get('job_id') != self.job_id or actual['state'].get('slot') != work['slot']
                or actual['state'].get('name') != work['name']):
            return False
        if actual['clone_id'] == work['source_clone_id']:
            return True
        source = read_origin_backup(origin)
        current = self.read()
        if native_id(current, True) != actual['clone_id'] or not copy_equivalent(source, current):
            return False
        self.persist('copy-equivalence', {'verified': True,
            'scope': 'controller entry permutation only; ordinals and values unchanged',
            'source_clone_id': origin['clone_id'], 'stored_clone_id': actual['clone_id']})
        work['source_clone_id'] = actual['clone_id']
        self.persist('work', work, 'copy_equivalence_verified')
        return True

    def record_equivalent_device(self, origin, actual, current, backup):
        """Remember a verified live hash. Never replace the backup file hash."""
        self.persist('source-ui-selection', {
            'backup_native_id': origin['native_id'],
            'observed_native_id': actual['native_id'],
            'ignored_body_keys': list(UI_BODY_KEYS),
            'backup_selection': backup.body.get(6),
            'observed_selection': current.body.get(6),
            'note': 'backup hash stays fixed; live hash is device identity only. '
                    'UI selection cursor and controller row order, ordinals and values unchanged',
        }, 'equivalent')
        ids = list(origin.get('device_native_ids') or [])
        if actual['native_id'] not in ids:
            ids.append(actual['native_id'])
        origin['device_native_ids'] = ids
        origin['device_native_id'] = actual['native_id']
        origin['device_clone_id'] = actual['clone_id']
        self.persist('origin', origin, 'device_identity_recorded')
        return origin

    def record_native_diff(self, origin, backup, live, actual, error):
        fields, ambiguous = native_field_diff(backup, live)
        self.persist('source-native-diff', {
            'error': error,
            'backup_native_id': origin['native_id'],
            'observed_native_id': actual['native_id'],
            'ignored_body_keys': list(UI_BODY_KEYS),
            'controller_table_ambiguous': ambiguous,
            'fields': fields,
            'note': 'backup file hash was not updated',
        }, 'mismatch')
        shown = ', '.join(item['path'] for item in fields[:8]) or 'no decoded field'
        extra = '' if len(fields) <= 8 else f' (+{len(fields) - 8} more)'
        return f'{error}; native fields: {shown}{extra}'

    def restore_source_buffer(self, origin):
        """Restore the exact captured source buffer without saving its preset.

        Predict every scalar write locally and require a full native-body match
        before sending anything. Never replace models/controllers as a fallback.
        The backup file hash stays fixed. A verified equivalent live hash is
        stored separately for later device checks.
        """
        actual = self.observed("source.check_buffer")
        if actual['state'].get('slot') != origin['slot']:
            raise RuntimeError('source-buffer restoration requires the original slot')
        if actual['native_id'] == origin['native_id']:
            return actual
        if origin.get('target_saved_by_job') == actual['native_id']:
            # Stored content this job saved and verified away/back; never revert it.
            return actual
        backup = read_origin_backup(origin)
        current = self.read()
        if device_identity_accepted(origin, actual['native_id']) and buffer_equivalent(current, backup):
            return actual
        if buffer_equivalent(current, backup):
            # Recall/slot inspection often moves body[6].98 (focused block) only,
            # or permutes controller rows without changing ordinals or values.
            self.record_equivalent_device(origin, actual, current, backup)
            return actual
        from podgoai.preset.editor import PresetEditor
        from podgoai.tone.common import _chain_param_names
        before = actual['state']; target = origin['state']
        if before.get('snapshot') != target.get('snapshot'):
            from podgoai.preset import l6helix
            if [b.get('model') for b in before['chain']] != [b.get('model') for b in target['chain']]:
                raise RuntimeError('source models changed before snapshot restoration')
            selection = PresetEditor(copy.deepcopy(self.read()))
            selection.body[l6helix.BODY_SNAPSHOTS][l6helix.SNAPS_CURRENT] = target['snapshot']
            allowed = {native_id(selection.preset)}
            selection.recall_snapshot_locally(target['snapshot'])
            allowed.add(native_id(selection.preset))
            self.persist('source-snapshot-repair', {'from_id': actual['native_id'],
                'target_snapshot': target['snapshot'], 'allowed_ids': list(allowed)}, 'pending')
            if native_id(self.read()) != actual['native_id']:
                raise RuntimeError('source changed before snapshot restoration')
            try:
                self.call('set_snapshot', target['snapshot'], reason="source.restore_snapshot")
            except Exception:
                if native_id(self.read()) not in allowed:
                    raise
            actual = self.observed("source.verify_snapshot")
            if actual['native_id'] not in allowed or actual['state']['snapshot'] != target['snapshot']:
                raise RuntimeError('source snapshot restoration readback mismatch')
            before = actual['state']
        predicted = PresetEditor(copy.deepcopy(self.read()))
        operations = []
        for current, wanted in zip(before['chain'], target['chain']):
            if current.get('slot') != wanted.get('slot') or current.get('model') != wanted.get('model'):
                raise RuntimeError('source model/position changed; scalar restoration refused')
            slot = wanted['slot']
            if current.get('empty'):
                continue
            names = _chain_param_names(predicted, slot)
            for name, value in wanted.get('params', {}).items():
                if current.get('params', {}).get(name) != value:
                    if name not in names:
                        raise RuntimeError('unsupported source knob restoration: '+name)
                    predicted.set_param(slot, names.index(name), value)
                    operations.append(('set_param', [slot, name, value], native_id(predicted.preset)))
            if current['enabled'] != wanted['enabled']:
                predicted.set_bypass(slot, wanted['enabled'])
                operations.append(('set_bypass', [slot, wanted['enabled']], native_id(predicted.preset)))
        from podgoai.preset import l6helix
        tempo = (backup.body.get(l6helix.BODY_GLOBAL) or {}).get(l6helix.GLOBAL_TEMPO)
        globals_ = predicted.body.get(l6helix.BODY_GLOBAL)
        if isinstance(tempo, (int, float)) and isinstance(globals_, dict) and globals_.get(l6helix.GLOBAL_TEMPO) != tempo:
            # Recall loads the stored tempo; an unsaved tap tempo in the source buffer is put back.
            globals_[l6helix.GLOBAL_TEMPO] = tempo
            operations.append(('set_tempo', [tempo], native_id(predicted.preset)))
        if native_id(predicted.preset) != origin['native_id']:
            if not buffer_equivalent(predicted.preset, backup):
                live = self.read()
                detail = self.record_native_diff(
                    origin, backup, live, actual,
                    'source differences exceed verified scalar repair; native backup retained')
                raise RuntimeError(detail)
            if not operations:
                self.record_equivalent_device(origin, actual, self.read(), backup)
                return actual
        if not operations:
            return actual
        self.persist('source-buffer-repair', {'from_id': actual['native_id'],
            'target_id': origin['native_id'], 'operations': operations, 'saved': False}, 'pending')
        expected = actual['native_id']
        for command, args, next_id in operations:
            if native_id(self.read()) != expected:
                raise RuntimeError('source changed during repair; not overwriting external edits')
            try:
                self.call(command, *args, reason="source.repair_scalar")
            except Exception:
                if native_id(self.read()) != next_id:
                    raise  # Uncertain write is read back, never blindly repeated.
            if native_id(self.read()) != next_id:
                raise RuntimeError('source scalar repair readback mismatch')
            expected = next_id
        actual = self.observed("source.verify_repair")
        if actual['native_id'] != origin['native_id']:
            live = self.read()
            if not buffer_equivalent(live, backup):
                detail = self.record_native_diff(
                    origin, backup, live, actual, 'source buffer preservation verification failed')
                raise RuntimeError(detail)
            self.record_equivalent_device(origin, actual, live, backup)
        self.persist('source-buffer-repair', {'readback_verified': True, 'saved': False})
        return actual

    def configure(self, task, job):
        from podgoai.record.performance import count
        baseline = os.getenv("PODGOAI_STATUS_BASELINE") == "1"
        count("configure_baseline" if baseline else "configure_shared")
        device = self.pedal.device
        revision = getattr(device, "notification_revision", None)
        state = self.assert_owner("configure.verify_owner")["state"]
        def decision(reason):
            nonlocal state, revision
            if device is not self.pedal.device:
                raise RuntimeError("device changed during configuration")
            current = getattr(device, "notification_revision", None)
            if revision != current:
                revision = current
                state = self.assert_owner("configure.notification")["state"]
            elif state is None or baseline:
                state = self.call("status", reason=reason)
            else:
                count("configure_shared_reads")
            return state

        snapshot = self.d.get("snapshot", state["snapshot"])
        # Only share a decision read inside this locked task until the next write.
        # Keep mutation readbacks and the final ownership check independent.
        if state["snapshot"] != snapshot:
            self.mutate("set_snapshot", snapshot)
            state = None
        # Apply bypass AFTER snapshot selection; later capture never switches snapshots.
        changes = dict(self.d['enabled'])
        if self.d['chain_mode'] == 'fx_loop_only':
            state = decision("configure.locate_loop")
            loops = [b for b in state['chain'] if b.get('model') in
                     ('HD2_FXLoopMono1','HD2_FXLoopStereo1_2')]
            if len(loops) != 1: raise ValueError('one supported existing FX Loop is required')
            changes = {str(b['slot']): b['slot'] == loops[0]['slot']
                       for b in state['chain'] if b.get('model')}
        for slot, enabled in changes.items():
            state = decision("configure.compare_bypass")
            if state["chain"][int(slot)].get("enabled") != enabled:
                self.mutate("set_bypass", int(slot), enabled)
                state = None
        if 'send_db' in self.d:
            state = decision("configure.compare_send")
            loop = [b for b in state['chain'] if b.get('model') in
                    ('HD2_FXLoopMono1','HD2_FXLoopStereo1_2')]
            if len(loop) != 1: raise ValueError('one supported existing FX Loop is required')
            if loop[0]['params']['Send'] != self.d['send_db']:
                self.mutate('set_param', loop[0]['slot'], 'Send', self.d['send_db'])
            self.persist('send-override', {'slot': loop[0]['slot'], 'send_db': self.d['send_db']})
        expected = self.call("status", reason="configure.verify_settings")
        if any(expected["chain"][int(slot)].get("enabled") != enabled for slot, enabled in changes.items()):
            raise RuntimeError("snapshot/bypass expectation mismatch")
        self.persist("expected", {"snapshot": snapshot,
            "enabled": {str(b["slot"]): b["enabled"] for b in expected["chain"] if b.get("model")}})
        input_source = self.call("read_input_source", reason="configure.check_input")["source"]
        if input_source != "USB 3/4":
            self.persist("input-source-change", {
                "slot": expected["slot"], "before": input_source, "written": "USB 3/4",
            }, "pending")
            self.mutate("set_input_source", "USB 3/4")
        self.ensure_quiet_transport()
        from podgoai.record.ab_capture import reamp_preset
        actual = self.assert_owner("configure.verify_render_state")["state"]
        verified = self._verify_expected(actual)
        self.persist('render-state', reamp_preset(actual))
        return verified

    def check_expected(self, reason="verify_expected_state"):
        return self._verify_expected(self.assert_owner(reason)["state"])

    def _verify_expected(self, actual):
        expected = self.receipt("expected")
        observed = {str(b["slot"]): b["enabled"] for b in actual["chain"] if b.get("model")}
        if expected and (actual["snapshot"] != expected["snapshot"] or observed != expected["enabled"]):
            raise RuntimeError("snapshot/bypass expectation mismatch")
        return {"expected": expected, "actual": {"snapshot": actual["snapshot"], "enabled": observed},
                "readback_verified": True, "audio_effect_proven": False}

    def reserve(self, phase):
        budget = self.receipt("attempts") or {"reserved": 0, "phases": {}}
        if budget["reserved"] >= self.d["max_render_attempts"]:
            raise RuntimeError("strict output render budget exhausted before stream open")
        budget["reserved"] += 1
        budget["phases"][phase] = budget["phases"].get(phase, 0) + 1
        self.persist("attempts", budget)

    def render(self, dry, rate, phase):
        from podgoai.record.device_binding import resolve, inventory
        from podgoai.record.reamp import reamp_di, resample, TAIL_SECONDS
        from podgoai.record.audio_sessions import require_idle
        self.ensure_quiet_transport()
        self.check_expected("render.before_audio")
        binding = self.d["device"]
        host = binding["input"]["host"].lower()
        resolve(binding, inventory("asio") if host == "asio" else inventory())
        require_idle()
        self.reserve(phase)
        samples = resample(dry, rate, RATE)
        timings = {"phase": phase, "request_sync_markers": phase == "measurement"}
        readiness = {"device_discovered": True, "control_verified": True,
            "audio_path_recognized": True, "stream_verified": False, "signal_received": False}
        self.persist("readiness", readiness)
        from podgoai.record.audio_resources import JOB
        audio_token = JOB.set(self.job_id)
        try:
            route = self.audio_route()
            output = reamp_di(samples, RATE, self.d["device"]["input"]["index"],
                              self.d["device"]["output"]["index"], timings,
                              **({"route": route} if route else {}))
            readiness["stream_verified"] = timings.get("actual_stream_rate") == RATE
            want = len(samples) + round(RATE * TAIL_SECONDS)
            if not readiness["stream_verified"] or len(output) != want or not np.isfinite(output).all():
                raise RuntimeError("truncated/invalid output or unverified actual stream rate")
            readiness["signal_received"] = bool(np.max(np.abs(output), initial=0) > 1e-5)
            if not readiness["signal_received"]: raise RuntimeError("silent output capture")
            try:
                verified = self.check_expected("render.after_audio")
            except RuntimeError as exc:
                if phase != "measurement":
                    raise
                verified = {"readback_verified": False, "error": str(exc)}
            return samples, np.asarray(output, dtype=np.float32), timings, verified
        except Exception as exc:
            readiness["error"] = str(exc)
            readiness["automatic_stream_retry"] = False
            raise
        finally:
            JOB.reset(audio_token)
            readiness['stream_opened'] = bool(timings.get('stream_opened'))
            readiness['stream_closed'] = timings.get('stream_closed')
            self.persist("readiness", readiness)

    def preflight(self, task, job):
        dry, rate, _ = self.input(self.d["takes"][0])
        active = np.flatnonzero(np.abs(dry) > 1e-5)
        if not len(active): raise ValueError("silent preflight input")
        start = max(0, int(active[0]) - round(rate * .05))
        _, _, timings, _ = self.render(dry[start:start + 2*rate], rate, "preflight")
        review = self.store.receipt('audio-review:'+self.job_id)
        fingerprint = json.loads(review['payload']).get('fingerprint') if review else None
        return {"bounded_seconds": 2, "timings": timings, "driver_fingerprint": fingerprint,
                "driver_stability_proven": False}

    def capture_key(self, identity):
        from podgoai.record.ab_capture import audible_digest
        review = self.store.receipt('audio-review:'+self.job_id)
        driver = json.loads(review['payload']).get('fingerprint') if review else None
        return fingerprint({"version": 1, "di": identity, "driver_fingerprint": driver, "chain": audible_digest(self.receipt("render-state")),
            "device_id": self.d["device"]["device_id"], "external": self.d["external_token"],
            "render_rate": RATE, "tail_seconds": 1.5, "latency_pad_seconds": 1.,
            "output_channels": [2, 3], "tone_channel": 0, "sync_markers": 1})

    def refresh_requested(self, task):
        return bool(self.d.get("refresh"))

    def audio_route(self):
        """Bound non-default audio route, or None for the binding's WDM-KS endpoints."""
        return None

    def cache_candidates(self, key):
        return [takes_dir()/"output"/"cache"/(key+".npz")]

    def cache_target(self, key, refresh):
        shared = takes_dir()/"output"/"cache"
        if not refresh:
            return shared/(key+".npz")
        # Job-scoped path keeps prior jobs pointing at their original audio.
        return shared/"jobs"/self.job_id/(key+".npz")

    def capture(self, task, job):
        from podgoai.record.reamp import resample
        from podgoai.record import output_levels
        take = task["payload"]["take"]
        dry, rate, identity = self.input(take)
        if identity != self.receipt("inputs")[take]: raise RuntimeError("DI contents changed")
        self.ensure_quiet_transport()
        key = self.capture_key(identity)
        shared = takes_dir()/"output"/"cache"
        shared.mkdir(parents=True, exist_ok=True)
        refresh = self.refresh_requested(task)
        reused = False
        for path in ([] if refresh else self.cache_candidates(key)):
            if not path.is_file():
                continue
            try:
                with np.load(path, allow_pickle=False) as cached:
                    output = cached["output"]
                    meta = json.loads(str(cached["metadata"]))
                if (meta.get("key") != key or hashlib.sha256(output.tobytes()).hexdigest() != meta.get("output_sha256")
                        or not np.isfinite(output).all()):
                    raise ValueError("invalid output cache")
                samples = resample(dry, rate, RATE)
                if len(output) != len(samples)+round(1.5*RATE): raise ValueError("truncated cache")
                timings, reused = meta["timings"], True
                break
            except (OSError, ValueError, KeyError):
                reused = False
        if not reused:
            path = self.cache_target(key, refresh)
            path.parent.mkdir(parents=True, exist_ok=True)
        from podgoai.record.performance import span
        if not reused:
            samples, output, timings, verified = self.render(dry, rate, "measurement")
            # Timing evidence is derived from this very pass and stored beside the audio.
            with span('analysis.output_alignment'):
                found = output_levels.align(samples, output, RATE)
            meta = {"key": key, "output_sha256": hashlib.sha256(output.tobytes()).hexdigest(), "timings": timings,
                    "alignment": found, "refresh": refresh, "job_id": self.job_id if refresh else None}
            if not verified["readback_verified"]:
                # This audio is useful for diagnosis, but must never be reused.
                folder = shared/"jobs"/self.job_id
                folder.mkdir(parents=True, exist_ok=True)
                path = folder/(key+".unverified-"+uuid.uuid4().hex+".npz")
            temporary = path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
            with temporary.open("wb") as handle:
                np.savez(handle, output=output, metadata=json.dumps(meta))
            os.replace(temporary, path)
        if reused:
            verified = self.check_expected("capture.verify_state")
        with span('analysis.output_levels'):
            analysis = output_levels.analyze(samples, output, RATE, meta.get("alignment"))
        if not verified["readback_verified"]:
            self.persist("unverified-capture:"+task["id"], {
                "take": take, "cache": str(path), "levels": analysis["levels"], "state": verified,
            })
            raise RuntimeError(verified["error"])
        # Phrase levels exclude the requested effect tail; retain its peak/clipping separately.
        tail = output[len(samples):]
        return {"take": take, "input_id": identity, **analysis, "reused_output": reused,
            "sync_markers": (timings or {}).get("sync_alignment"),
            "tail": {"samples": len(tail), "peak": float(np.max(np.abs(tail), initial=0)),
                     "clip_samples": int(np.count_nonzero(np.abs(tail) >= .999))},
            "cache": str(path), "timings": timings, "state": verified,
            "stream_evidence_scope": "cached_render" if reused else "this_capture",
            "stream_opened_this_call": not reused}

    def aggregate(self, task, job):
        from podgoai.record import output_levels
        captures = []
        for t in job['tasks']:
            if t['kind'] != 'output_capture' or t['state'] != 'completed': continue
            capture = copy.deepcopy(t['result'])
            if not output_levels.current(capture):
                capture = reanalyze_capture(capture)
                self.persist('analysis-update:'+uuid.uuid4().hex,{'task':t['id'],'before':{
                    k: t['result'].get(k) for k in ('levels','alignment','event_level')}})
                with self.store.db:
                    self.store.db.execute('UPDATE tasks SET result=? WHERE job_id=? AND id=?',
                        (json.dumps(capture),self.job_id,t['id']))
            captures.append(capture)
        if len(captures) != len(self.d["takes"]): raise RuntimeError("incomplete output input set")
        return {**aggregate_captures(captures),
            "render_attempts": self.receipt("attempts"), "communication": self.receipt("communication")}

    def restore(self, task, job):
        origin = self.receipt("origin")
        if origin is None: return {"attempted": False, "readback_verified": True, "reason": "no_device_mutation"}
        actual = self.observed("restore.identify_buffer")
        change = self.receipt("input-source-change")
        owner = self.receipt("owner")
        input_restored = False
        if (not self.d["isolate"] and change and actual["state"].get("setlist") == 1
                and actual["state"].get("slot") == origin["slot"] == change["slot"]
                and actual["native_id"] not in (owner or {}).get("allowed_ids", [])):
            source = self.call("read_input_source", reason="restore.check_input")["source"]
            input_restored = source == change["written"] and source != change["before"]
            if input_restored:
                self.call("set_input_source", change["before"], reason="restore.revert_input")
            verified = self.call("read_input_source", reason="restore.verify_input")["source"] == change["before"]
            self.persist("input-source-restore", {
                "readback_verified": verified, "before": change["before"], "observed_before": source,
            }, "verified" if verified else "conflict")
            if not verified:
                raise RuntimeError("input source restore could not be verified")
            actual = self.observed("restore.after_input")
        if self.d['isolate'] and actual['state']['slot'] == origin['slot'] and not device_identity_accepted(origin, actual['native_id']):
            actual = self.restore_source_buffer(origin)
        if actual["state"]["slot"] == origin["slot"] and device_identity_accepted(origin, actual["native_id"]):
            return {"attempted": input_restored, "readback_verified": True, "slot": origin["slot"]}
        if owner is None and self.d["isolate"]:
            work = self.receipt("work")
            inspection = self.receipt('inspection')
            inspecting_empty = (not work and inspection and actual['state'].get('slot') == inspection['slot']
                and actual['clone_id'] == inspection['empty_id'] and actual['state'].get('name') == inspection.get('name', 'New Preset'))
            copied_by_this_job = bool(work and self.verify_work_copy(work, actual, origin))
            if not inspecting_empty and not copied_by_this_job:
                raise RuntimeError("unverified interrupted WIP copy; no foreign edits discarded")
        else: self.assert_owner("restore.verify_owner")
        if self.d["isolate"]:
            self.call("recall", "user", origin["slot"], reason="restore.return_source")
        else:
            # Current-chain jobs only restore their input source and snapshot.
            if actual["state"]["snapshot"] != origin["state"]["snapshot"]:
                self.mutate("set_snapshot", origin["state"]["snapshot"])
            if self.call("read_input_source", reason="restore.check_source_input")["source"] != origin["input_source"]:
                self.mutate("set_input_source", origin["input_source"])
        actual = self.restore_source_buffer(origin)
        if actual["state"]["slot"] != origin["slot"] or not device_identity_accepted(origin, actual["native_id"]):
            raise RuntimeError("original return readback failed; native backup retained")
        return {"attempted": True, "readback_verified": True, "slot": origin["slot"]}

    def cleanup(self, task, job):
        origin, work = self.receipt("origin"), self.receipt("work")
        if not work or work.get("released"): return {"required": False, "readback_verified": True}
        # Never make cleanup a prerequisite for returning to the original.
        if not device_identity_accepted(origin, self.restore_source_buffer(origin)["native_id"]):
            raise RuntimeError("original return must be verified before WIP cleanup")
        if work["slot"] == origin["slot"] or work["job_id"] != self.job_id:
            raise RuntimeError("invalid WIP ownership receipt")
        if (work.get('disposable_by_name')
                or (work.get('before_clone_id') is not None
                    and work['before_clone_id'] != work.get('empty_id'))):
            raise RuntimeError("previous WIP authorization did not establish blank contents; retain native backup for recovery")
        path, blank_id = blank_template(self.read())
        path = Path(work.get('reset_template', path))
        blank_id = work.get('empty_id', blank_id)
        if work.get('native_backup') and 'before_clone_id' not in work:
            from types import SimpleNamespace
            import msgpack

            backup = Path(work['native_backup']).read_bytes()
            body = msgpack.unpackb(backup, strict_map_key=False)
            if native_id(SimpleNamespace(body=body), True) != blank_id:
                raise RuntimeError("previous WIP backup differs from reset contents; retain it for recovery")
        empty_name = work.get('empty_name', 'New Preset')
        was_owned = False
        visited = False
        try:
            self.call("recall", "user", work["slot"], reason="cleanup.load_work")
            visited = True
            actual = self.observed("cleanup.verify_work")
            if actual["state"].get("name") == empty_name and actual["clone_id"] == blank_id:
                # Copy may have failed before saving, or an earlier cleanup may
                # have finished without its ACK. Exact original contents need no write.
                was_owned = True
            elif (actual["state"].get("name") == work["name"]
                  and actual["clone_id"] == work["source_clone_id"]):
                was_owned = True
                self.persist("cleanup-intent", {"slot": work["slot"], "job_id": self.job_id}, "pending")
                try:
                    self.call("import_pgp", str(path), "user", work["slot"], reason="cleanup.reset_work")
                except Exception as import_error:
                    # The commit ACK can be lost after the new DSP body arrived.
                    # Do not resend it. Only finalize save after exact readback.
                    outcome = getattr(self.pedal.device, 'last_write_outcome', None) or {}
                    applied = self.observed("cleanup.verify_import")
                    if applied['clone_id'] != blank_id:
                        raise
                    self.persist('cleanup-import-readback', {'verified': True,
                        'import_error': str(import_error), 'reimported': False})
                    if outcome.get('operation') != 'save_preset' and applied['state'].get('name') != empty_name:
                        self.persist('cleanup-save-intent', {'slot': work['slot'], 'name': empty_name}, 'pending')
                        try:
                            self.call('save_preset', empty_name, 'user', work['slot'], reason="cleanup.save_blank")
                        except Exception as save_error:
                            self.persist('cleanup-save-uncertain', {'error': str(save_error),
                                'next': 'away_back_storage_verification_not_write_retry'})
                # Away/back verifies storage separately from import acknowledgement.
                self.call("recall", "user", origin["slot"], reason="cleanup.leave_reset")
                self.call("recall", "user", work["slot"], reason="cleanup.reload_reset")
                actual = self.observed("cleanup.verify_stored_reset")
                if actual["state"].get("name") != empty_name or actual["clone_id"] != blank_id:
                    raise RuntimeError("WIP reset stored readback mismatch")
            else: raise RuntimeError("WIP slot no longer belongs to this job; cleanup refused")
            work["released"] = True
            self.persist("work", work, "released")
            return {"required": True, "readback_verified": True, "storage_verified": True, "slot": work["slot"]}
        finally:
            # Own cleanup failure must not strand the user in a broken WIP.
            # This bypasses only this adapter's work buffer, never global _stash.
            if visited:
                self.call("recall", "user", origin["slot"], reason="cleanup.return_source")
                if not device_identity_accepted(origin, self.restore_source_buffer(origin)["native_id"]):
                    raise RuntimeError("original return after cleanup failed")


def run(store, job_id, adapter):
    """No uncertain capture is automatically reopened. Recovery always precedes cleanup."""
    job = store.snapshot(job_id)
    abort = adapter.receipt("abort")
    failure = None
    if any(t["state"] in ("uncertain", "running") for t in job["tasks"] if t["kind"] not in ("output_restore", "output_cleanup")):
        abort = abort or {"reason": "interrupted_side_effect_requires_recovery"}
    handlers = {"output_prepare": adapter.prepare, "output_configure": adapter.configure,
        "output_preflight": adapter.preflight, "output_capture": adapter.capture, "output_aggregate": adapter.aggregate}
    if not abort:
        for task in job["tasks"]:
            if task["kind"] not in handlers or task["state"] == "completed": continue
            if adapter.receipt("abort") or store.snapshot(job_id)["state"] in ("paused", "cancelled"):
                abort = {"reason": "control_requested"}; break
            with store.db:
                store.db.execute("UPDATE tasks SET state='running' WHERE job_id=? AND id=?", (job_id,task["id"]))
                store.db.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
            try:
                adapter.current_task = task['id']
                from podgoai.record.performance import span
                with span('output.task', kind=task['kind']):
                    result = handlers[task["kind"]](task, store.snapshot(job_id))
                store.finish(job_id,task["id"],result)
            except Exception as exc:
                store.uncertain(job_id,task["id"],exc)
                failure = str(exc)
                category = ('communication' if (adapter.receipt('communication') or {}).get('unstable')
                    else 'render_budget' if 'budget exhausted' in failure
                    else 'audio_stream_or_signal' if (adapter.receipt('readiness') or {}).get('error')
                    else 'work_slot_exhausted' if adapter.receipt('slot-search-exhausted')
                    else 'state_or_input_contract')
                adapter.persist('failure', {'task':task['id'],'category':category,'error':failure})
                break
    recovery = {}
    for kind, method in (("output_restore",adapter.restore),("output_cleanup",adapter.cleanup)):
        task = next(t for t in store.snapshot(job_id)["tasks"] if t["kind"] == kind)
        if task["state"] == "completed" and kind == "output_cleanup":
            recovery[kind] = task["result"]; continue
        if kind == "output_cleanup" and not recovery.get("output_restore",{}).get("readback_verified"):
            recovery[kind] = {"readback_verified": False, "error": "original recovery pending"}; continue
        with store.db:
            store.db.execute("UPDATE tasks SET state='running' WHERE job_id=? AND id=?",(job_id,task["id"]))
        try:
            adapter.current_task = task['id']
            from podgoai.record.performance import span
            with span('output.task', kind=task['kind']):
                result = method(task,store.snapshot(job_id))
            store.finish(job_id,task["id"],result)
            recovery[kind] = result
        except Exception as exc:
            store.uncertain(job_id,task["id"],exc)
            recovery[kind] = {"readback_verified": False, "error": str(exc)}
    adapter.persist("recovery", recovery)
    complete = all(t["state"] == "completed" for t in store.snapshot(job_id)["tasks"])
    state = ("completed" if complete else "recovery_required" if not all(
        r.get("readback_verified") for r in recovery.values()) else "aborted" if abort else "awaiting_work_slot" if adapter.receipt("slot-search-exhausted") else "blocked_device")
    with store.db: store.db.execute("UPDATE jobs SET state=? WHERE id=?", (state,job_id))
    store.event(job_id,state,{"error": failure, "recovery": recovery})
    return store.snapshot(job_id)


def summary(job, store):
    def receipt(key):
        row = store.receipt("output:"+job["id"]+":"+key)
        return json.loads(row["payload"]) if row else None
    aggregate = next((t["result"] for t in job["tasks"] if t["kind"] == "output_aggregate" and t["state"] == "completed"),None)
    recovery = receipt('recovery') or {}
    return {"execution_completed": job["state"] == "completed", "measurement": aggregate,
        "measurement_completed": aggregate is not None,
        "original_return_verified": bool(recovery.get('output_restore',{}).get('readback_verified')),
        "wip_cleanup_verified": bool(recovery.get('output_cleanup',{}).get('readback_verified')),
        "readiness": receipt("readiness"), "recovery": receipt("recovery"),
        "communication": receipt("communication"), "failure":receipt('failure'),
        "render_attempts": receipt("attempts"),
        "device": job["definition"]["device"], "approval": receipt("approval"),
        "storage_verified": bool((receipt("work") or {}).get("released")),
        "storage_verification_scope": "owned_WIP_reset_only",
        "source_preset_saved": False, "slot_search": receipt('slot-search'),
        "user_action": receipt('slot-search-exhausted'),
        "source_buffer_repair": receipt('source-buffer-repair'),
        "input_source_restore": receipt('input-source-restore')}
