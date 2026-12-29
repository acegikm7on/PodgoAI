"""Staged, job-scoped recovery. Device restart requires separate approval.

No stage opens an audio stream or treats enumeration as signal verification.
"""
import base64
import json
import re
import subprocess
import time
import uuid


def ps(script, timeout=45):
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    from podgoai.win_process import hidden_kwargs
    return subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-WindowStyle","Hidden","-EncodedCommand",encoded],
        capture_output=True, text=True, encoding="utf-8-sig", timeout=timeout,
        **hidden_kwargs())


def instance_state(instance):
    text = instance.replace("'", "''")
    result = ps("[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new(); "
        "$d=Get-PnpDevice -PresentOnly -InstanceId '"+text+"' -ErrorAction Stop; "
        "$d | Select-Object InstanceId,Status,Class | ConvertTo-Json -Compress", 15)
    if result.returncode: raise RuntimeError("device presence could not be verified: "+(result.stderr or result.stdout or 'no process error output')[:500])
    try:
        item = json.loads(result.stdout or 'null')
    except (TypeError, ValueError) as exc:
        raise RuntimeError('device state query returned invalid JSON') from exc
    if not isinstance(item, dict) or item.get("InstanceId", "").upper() != instance.upper():
        raise RuntimeError("ambiguous Windows device instance")
    return item


def check_instance(instance, binding):
    # Exact instance only. Never accept a USB hub, class, /deviceid or wildcard.
    if not re.fullmatch(r"USB\\VID_0E41&PID_[0-9A-F]{4}\\[A-Z0-9&_.{}-]+", instance.upper()):
        raise ValueError("exact Line 6 USB instance ID required; hubs/classes/wildcards refused")
    pid = int(re.search(r"PID_([0-9A-F]{4})",instance.upper()).group(1),16)
    if pid != binding["control"]["product_id"]: raise ValueError("Windows instance product differs from bound pedal")
    return instance


def restart_instance(instance):
    # UAC remains an OS decision. Scope is one explicitly approved exact instance.
    text = instance.replace("'", "''")
    script = ("$ErrorActionPreference='Stop'; "
        "$p=Start-Process -FilePath ($env:windir+'\\System32\\pnputil.exe') "
        "-ArgumentList @('/restart-device','\""+text+"\"') -Verb RunAs -WindowStyle Hidden -Wait -PassThru; exit $p.ExitCode")
    result = ps(script)
    if result.returncode: raise RuntimeError("administrator restart was denied or failed: "+(result.stderr or result.stdout or 'no process error output')[:500])
    observed = instance_state(instance)
    if observed.get("Status") != "OK": raise RuntimeError("device restart completion not verified")
    return {"restart_exit_code":result.returncode,"device_present":True,"windows_status":observed,
            "stream_verified":False,"signal_received":False}


def refresh_audio_inventory():
    """Explicit rescan only while the single server owns its idle-device lock."""
    from podgoai.record.audio_resources import has_registered_handles
    from podgoai.record.audio_sessions import require_idle
    import sounddevice as sd
    if has_registered_handles():
        raise RuntimeError('another job still owns an audio handle; inventory reset refused')
    last = getattr(sd, '_last_callback', None)
    last_stream = getattr(last, 'stream', None)
    if last_stream is not None and not getattr(last_stream, 'closed', False):
        raise RuntimeError('untracked process audio handle is still open; inventory reset refused')
    require_idle()
    from podgoai.record.devices import refresh_input_devices
    refresh_input_devices()


def recover(service, job_id, stage, *, instance_id="", physical_pair_confirmed=False,
            approval_token="", approved=False):
    job = service.status(job_id)
    if job["definition"].get("kind") != "measure_output": raise ValueError("not an output measurement job")
    if stage not in ("release_audio","refresh_inventory","reopen_control","restart_device"):
        raise ValueError("unknown recovery stage")
    # Claim the same server busy gate before acquiring its device lock.
    with service.gate:
        if not service.set_busy(True): return {"ok":False,"state":"busy","error":"another device job is running"}
    store = service.store()
    prefix = "output:"+job_id+":"
    binding = job["definition"]["device"]
    def load(key):
        row = store.receipt(prefix+key)
        return json.loads(row["payload"]) if row else None
    def save(key, value, state="recorded"):
        store.write_receipt(prefix+key,job_id,state,value)
        return value
    try:
        with service.lock:
            service.output_session_guard()
            if stage == "release_audio":
                from podgoai.record.audio_resources import release
                result = release(job_id)
                save("recovery-release_audio",result)
                return {"ok":result["all_registered_released"],"stage":stage,**result}
            if not (load("recovery-release_audio") or {}).get("all_registered_released"):
                raise ValueError("release this job's audio resources before later recovery stages")
            if stage == "refresh_inventory":
                from podgoai.record.device_binding import inventory
                refresh_audio_inventory()
                report = inventory()
                result = {"inventory":report,"inventory_queried":True,
                    "portaudio_reinitialized":True,"stream_verified":False,"signal_received":False,
                    "selection_required":report["inventory_id"] != binding["inventory_id"]}
                save("recovery-refresh_inventory",result)
                return {"ok":True,"stage":stage,**result}
            if not load("recovery-refresh_inventory"):
                raise ValueError("refresh inventory before reconnecting control")
            if stage == "reopen_control":
                from podgoai.record.device_binding import inventory, resolve
                result = {"attempted":True,"control_verified":False,
                          "stream_verified":False,"signal_received":False}
                save("recovery-reopen_control",result,"pending")
                try:
                    resolve(binding, inventory())
                    pedal = service.output_session(binding) if service.output_session else service.session()
                    info = getattr(pedal.device,"info",None)
                    if info is None or (info.bus,info.address)!=(binding["control"]["bus"],binding["control"]["address"]):
                        raise RuntimeError("control reconnect identity mismatch")
                    pedal.close()
                    pedal.open(bus=info.bus,address=info.address)
                    result["control_verified"] = bool(pedal.status().get("ok"))
                except Exception as exc:
                    result["error"] = str(exc)
                save("recovery-reopen_control",result)
                return {"ok":result["control_verified"],"stage":stage,**result}
            if not load("recovery-reopen_control"):
                raise ValueError("attempt the scoped control reconnect before requesting a Windows restart")
            approval = load("approval")
            if not approval_token:
                if physical_pair_confirmed is not True:
                    raise ValueError("confirm the exact Windows instance belongs to this bound physical pedal")
                check_instance(instance_id,binding)
                observed = instance_state(instance_id)
                approval = {"token":uuid.uuid4().hex,"instance_id":instance_id,
                    "device_id":binding["device_id"],"requested":time.time(),"expires":time.time()+900,
                    "state":"approval_pending","observed":observed,"scope":"one_exact_device_restart"}
                save("approval",approval,"approval_pending")
                return {"ok":False,**approval,"administrator_approval_required":True,
                        "device_restart_attempted":False}
            if (not approval or approval["token"] != approval_token or approval["expires"] < time.time()
                    or approval["state"] not in ("approval_pending","approval_denied")):
                raise ValueError("no matching unconsumed approval request")
            if not approved:
                approval["state"]="approval_denied"
                save("approval",approval,"approval_denied")
                return {"ok":False,**approval,"device_restart_attempted":False}
            # Write ahead. A timeout/crash here stays uncertain, never auto-retried.
            approval["state"]="executing"
            save("approval",approval,"pending")
            try:
                # Never restart while that interface is still held by this server.
                if service.output_disconnect:
                    service.output_disconnect(binding)
                else:
                    pedal = service.session()
                    pedal.close()
                from podgoai.record.audio_sessions import require_idle
                require_idle()
                result=restart_instance(approval["instance_id"])
            except Exception as exc:
                approval.update(state="outcome_uncertain",error=str(exc))
                save("approval",approval,"uncertain")
                return {"ok":False,**approval,"automatic_retry":False}
            approval.update(state="restart_verified",result=result)
            save("approval",approval,"verified")
            return {"ok":True,**approval,"new_pair_selection_required":True,
                    "measurement_resumed":False,"stream_verified":False}
    finally:
        store.close()
        service.note_work()
        with service.gate: service.set_busy(False)
