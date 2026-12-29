"""MCP server for PodgoAI.

Windows starts one process at logon. Cursor and other agents connect to
http://127.0.0.1:8765/mcp. They do not launch this process. A pedal tool
opens USB, and the process releases it after 3 minutes without another
pedal tool. Close POD Go Edit first: the vendor interface allows a single
program. The recorder is separate and does not open the pedal.

    python -m podgoai
    python -m podgoai.record
"""

from __future__ import annotations

import ctypes
import logging
import os
os.environ.setdefault("SD_ENABLE_ASIO","1")
import subprocess
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from podgoai.tone.clone import validate_work_name
from podgoai.tone.common import parse_setlist, parse_slot
from podgoai.tone.control import ControlError, PodGoControl, search_models
from podgoai.tone.stash import (
    SessionStash,
    remember_bypass,
    remember_input_source,
    remember_param,
    restore_session,
)
from podgoai.preset import model_names
from podgoai.pedal.session import SessionError
from podgoai.pedal.usb_transport import TransportError, list_devices
from podgoai.pedal import write_watch
from podgoai import monitor_state

log = logging.getLogger(__name__)

HOST = "127.0.0.1"
PORT = 8765
MCP_PATH = "/mcp"
MONITOR_PATH = "/monitor/state"
PREFLIGHT_PATH = "/monitor/preflight"
_SLOT_NAME = "Local\\PodgoAI-MCP"
_server_slot = None

IDLE_SECONDS = 180

_lock = threading.Lock()
_job_gate = threading.Lock()
_optimize_running = False
_pedal: PodGoControl | None = None
_last_control_identity: dict | None = None
_pedal_work_ended = 0.0
_snapshot_clip: dict | None = None
_stash = SessionStash()

INSTRUCTIONS = (
    "PodgoAI is one server. "
    "Clients use http://127.0.0.1:8765/mcp and do not launch a second process. "
    "podgo_status automatically attempts one bounded soft USB reconnect on transport failure. "
    "When USB or audio keeps failing, run podgo_preflight. Apply every non-pass check that has a "
    "fix_action yourself: directly when it is in standing_consent, otherwise after the user agrees. "
    "Guide the user only through checks without a fix_action, one at a time, re-running after each "
    "change; the Monitor window shows the same checks under Setup check. "
    "podgo_usb_recover works without a measurement job; never auto-replay edits or approve device restart. "
    "For selection_pending immediately ask which device; after 30 seconds the server uses a recorded heuristic fallback. "
    "Return the same recovery_id and bus/address for the user's choice, or stage=cancel. "
    "For edits_approval_pending ask explicit consent before edits_approved=true with its token; silence never approves edits. "
    "Its three parts are recording and playback, "
    "tone analysis, and POD Go effector control. "
    "The recorder is python -m podgoai.record, not the legacy editor. "
    "Each take is a stereo file: left is the DI and right is the processed tone. "
    "DI denotes the source signal fed into reamping and the absolute input-level reference. "
    "For pedal tuning, A is the final full-chain output with the target pedal off; "
    "B is the final full-chain output with it on, driven by the same DI. "
    "Report tuning loudness, bands and sustain relative to output A. "
    "The off cache contains rendered output A. DI identifies the replay input asset. "
    "A 0 dB TC2 target means B matches A. The +20 percent sustain target is reduction "
    "of A output's high-low gap in B. DI may also locate alignment and active windows. "
    "The analysis does not decide if the tone is good. "
    "For block recommendations, use podgo_search_tones with effect_delta for one effect or base_tone for a measured Amp+Cab pair. "
    "Present the returned block_settings as recorded, with their source preset and measurement context. "
    "For absolute final-chain levels use podgo_measure_output with all selected inputs, not an A/B workaround. "
    "A request to play or listen A/B of finished output measurements (for example two preset slots) means open the dedicated PodgoAI window with podgo_listen_outputs; do not build WAV or HTML files first and do not re-record the earlier measurement. "
    "It plays the 5 s window holding the largest peak at the measured level and graphs the ten bands of that same window; read process_started, window_visible and audio_ready separately and the user's choice with podgo_listen_outputs_result. "
    "It owns preparation, scoped WIP, capture and recovery in the durable queue; use its job_id for status/abort/resume. "
    "Recovery resume never authorizes audio retry; retry_audio needs a fresh user request and verified recovery. "
    "Device enumeration, control verification, stream validation and signal receipt are separate evidence. "
    "A Windows device restart needs separate explicit approval of its exact instance/token; never infer this from measurement consent. "
    "When a take finishes, read podgo_last_take. The analysis lists peak, RMS, crest, clipping, "
    "centroid Hz, tilt in dB/octave from 200 Hz to 5 kHz, and energy fractions. "
    "Default frequency/tone analysis uses POD Go 10 Band Graphic centers: 31.25, 62.5, 125, 250, 500, 1000, 2000, 4000, 8000, 16000 Hz. Read graphic_eq_10_db and graphic_eq_10_level_matched_db. Five guitar_bands and seven-bin shape_200_5000_log10 are legacy diagnostics only. "
    "Spectral frames follow the DI. The tone uses that mask. Guitar-band fractions use "
    "80 Hz–12 kHz as the denominator. centroid_hz is power-weighted inside that range. "
    "tilt_db_per_oct fits log-frequency bands from 200 Hz to 5 kHz. "
    "shape_delta contains ten level-matched B-minus-A octave-band dB values; shape_distance is their weighted absolute dB error using the shared conservative guitar profile, identical for clean/OD/distortion/fuzz/modulation/pitch/wah. Read frequency_weighting for exact weights; shape_distance_unweighted is diagnostic. k_weighted_spectral_delta_db is a separate K-weighted spectral energy ratio, not integrated LUFS, dBFS or a full-band masking prediction. Missing bands never count as zero or a match. These are octave summaries, not a model of the EQ filter curves. "
    "delta.tone_minus_di is this tone minus its DI. delta.tone_minus_previous is null: "
    "a later take is not the same DI. podgo_ab_measure returns tone_b_minus_a for one DI "
    "through two snapshots and does not open a window. "
    "It reuses a stored render when the take and the audible chain match. "
    "A bypassed block's knobs are not part of that chain. "
    "Do not schedule a second render of an unchanged side. "
    "Pass refresh only to record that pair again. "
    "For tuning, state the band and A/B difference, as in “80–250 Hz is 0.31 on off output A "
    "and 0.22 on on output B, difference −0.09.” Do not call the tone good, bright, or muddy. "
    "A measurement moving is not a reason to turn a knob. The user's requested change comes first. "
    "Do not infer which effect caused a crest or centroid change. "
    "Discuss those numbers with the user and the sound they want, then change only what you agreed. "
    "Project A/B listening uses podgo_ab_listen(job_id=...) or all take_ids, never an arbitrary single file. "
    "It stitches representative patches from every selected input and waits. "
    "A/B playback selects POD Go shared USB 1/2 directly; closing releases it and leaves the Windows PC-speaker default unchanged. "
    "Automatic work-slot allocation needs the New Preset name and contents matching the verified blank default; a populated New Preset slot is skipped, not reset. Back up the slot before use and reset it to the default on cleanup. Other work slots are identified by the matching job WIP name, not a numeric slot preference. "
    "TC1 assumes exclusive USB ownership: instruct the user not to touch physical buttons, knobs or pedals; verify fresh state at final boundaries instead of rereading every A snapshot. "
    "comparison_spec.validation_chain schedules full real-use A/B capture before review and gates listening on that measured state. This does not authorize original-preset saving. "
    "Default ON/OFF level is attack_common_sustain: DI-aligned 30ms attack 63% plus common voiced sustain 37%, excluding release and extra sustain. This heuristic is not calibrated for an individual listener and is not validated across effects or monitoring levels. event_level.frequency_weighted_diagnostic reports continuous K-weighted energy on the same windows; it is diagnostic, not LUFS and not the primary target. Do not substitute tone-similarity 10-band weights into loudness. RMS and BS.1770-4/EBU M,S,I are diagnostics. Tone uses ViSQOL Audio via independent visqol-python port. Read perceptual.standard; legacy spectral fields remain diagnostics. Use target.level_metric=attack_common_sustain and tone_metric=visqol_nsim with measured grid_01 for user-defined optimization targets. No claim of calibrated human preference. Never use speech mode. Score thresholds carry loss_unit and are not hearing thresholds. "
    "New jobs use attack_common_sustain; read event_level validity, attack_db, common_sustain_db and sustain_duration_delta_ms. Missing events/alignment never fall back to RMS. Explicit a_mode/bs1770/active_rms remain legacy opt-ins. "
    "The window loops the rendered files and crossfades the listen output for 10 ms "
    "when the tone changes. preference a or b is the tone left playing. "
    "preference null means the user stopped and kept neither. "
    "Keep that preference even when the measurements are closer to the other side. "
    "The returned chains were read at reamp time, not during the original take. "
    "podgo_set_snapshot switches the pedal while the user plays. It does not replace "
    "podgo_ab_listen. "
    "Call podgo_status before an edit and describe the chain and the current values. "
    "podgo_restore_session writes back the parameter, bypass, input-gate, and input-source "
    "values from before this session's edits on the same preset. It does not save, and it is "
    "not podgo_backup_preset. Model swaps, block moves, and preset saves are not undone by it. "
    "Before a chain edit, call podgo_backup_preset. If the chain comes back empty, "
    "put that .pgp back with podgo_import_pgp. Do not set model field 23 true. "
    "Immediately before a preset save, show the destination setlist and slot and summarize "
    "the changes that will be stored there. Ask once for confirmation and wait for explicit "
    "approval before invoking a tool that saves. If the user already explicitly authorized "
    "that destination and those changes, or the save is within an explicitly authorized job "
    "scope, proceed without asking again. Approval to edit the buffer does not authorize a "
    "save. Ask for fresh approval if the destination or changes fall outside the approved scope. "
    "If the ten model slots differ from the chain before the write, do not save that state. "
    "Do the work on a User slot whose name is New Preset, not on the target preset. "
    "Copy the current buffer there with podgo_save_preset and name it "
    "\"WIP <source label> <test>\", at most 16 UTF-8 bytes. "
    "The text keeps that clone unique. Do not save that buffer onto the target. "
    "A name starting with \"WIP \" is an open job: recall that exact name to resume, "
    "and do not overwrite it. An older name with only the source label "
    "stays that job. "
    "The recorder does not list WIP slots. A take inherits the source preset's tag. "
    "After the user adopts a tone, apply only the approved block changes to the target. "
    "The legacy TC finalization option is disabled. "
    "If a check is pending or fails, report the remaining step and keep the project open. "
    "For level matching, use a reference measurement and target explicitly supplied "
    "for the current task; do not assume a universal DI input level or preset target. "
    "podgo_ab_measure stores one sample per take and knob setting and, for Level only, "
    "returns suggested_level: one value on the line toward 0.0 dB. "
    "That one call does not search other knobs and does not turn a knob. "
    "Before requesting audio, use podgo_measurement_plan to return existing results and identify missing sides. "
    "Prefer external_context={rig_id,revision,settings}; task labels, dates and notes belong outside physical context. "
    "Never rotate external_token to bypass cache. Reanalyze existing WAVs when only the scoring changes. "
    "refresh requires explicit user intent and refresh_reason. Cached signal validation is not current stream-health evidence. "
    "Use podgo_experiment_start for durable TC jobs. podgo_optimize delegates to that same queue "
    "and requires fixed_gain explicitly when applicable; read the current value and pass it unchanged, never infer a default. "
    "Confirm feature ranges and external context before optimization. "
    "Start one durable job; its worker executes iterations without model calls. "
    "Do not poll status with an LLM per take. Use completion/error/listening events, "
    "then read status once for results and performance.runs/totals. "
    "Performance tracks playback, non-playback, analysis overlap and cache counters. "
    "parallel_analysis is an opt-in job definition boolean, default false until route/load validation. "
    "A completed execution or passed level constraint is not listening adoption. "
    "The local Jacobian re-identifies within budget and a measured trust radius. "
    "TC2 sustain_search fixes Bass/Mid/Treble at 0.5 and one common Output, selects Drive by sustain first, then matches only Output with Drive fixed, then probes joint EQ from ten-band analysis; recheck level and sustain after EQ. "
    "Only a tone_job can save an adopted result to the target, within its granted save scope. "
    "Record explicit listening choice separately. Scoped WIP round-save authorization is honored "
    "by the durable job; do not ask again for that already-authorized scope. "
    "blocked_device and recovery_required are not successful or automatically retried jobs. "
    "podgo_list_devices includes connected. An empty device list means the pedal is not connected. "
    "Snapshot comparisons use snapshots 0 and 1 until four snapshots are requested. "
    "podgo_set_snapshot refuses a snapshot that is not valid. "
    "podgo_export_pgp and podgo_import_pgp refuse to recall another slot while "
    "this session still has unsaved edits. "
    "podgo_list_presets defaults to the User setlist and accepts a name prefix. "
    "podgo_copy_changed_blocks writes only the differing blocks and does not save. "
    "An acknowledged current-slot save permits recall while retaining restore history until leaving. "
    "Save acknowledgement is not away/back stored-content verification. New edits block recall again. "
    "An uncertain write requires device readback before any retry; inspect transport_outcome. "
    "Out-of-order scalar snapshot assignments are refused; use podgo_snapshot_param for explicit normalization. "
    "A server restart clears the session stash and the snapshot clipboard. "
    "Do not open POD Go Edit or the legacy window while this "
    "session holds USB. After 3 minutes with no pedal work, this server releases "
    "USB and the next pedal tool opens it again. podgo_optimize_status and "
    "podgo_list_devices do not reset that wait. "
    "For multiple on/off changes use podgo_set_bypass_many with zero-based slots; it skips blocks already in the requested state. "
    "Parameter values use the same units as POD Go Edit. "
    "Chain slots start at 0. Preset slots are 0-127 or labels like 04A. "
    "podgo_set_model replaces a block and loads that model's defaults."
)


def mcp_url() -> str:
    """The localhost endpoint every agent uses."""
    return f"http://{HOST}:{PORT}{MCP_PATH}"


def http_security():
    """Accept this PC and the ChatGPT page that calls it.

    The page sends Origin https://chatgpt.com. The default localhost check
    answers 403, and the session is dropped before the tool list.
    """
    from mcp.server.transport_security import TransportSecuritySettings

    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*"],
        allowed_origins=[
            "http://127.0.0.1:*",
            "http://localhost:*",
            "http://[::1]:*",
            "https://chatgpt.com",
            "https://chat.openai.com",
        ],
    )


def claim_server_slot() -> bool:
    """Take the one Windows slot. A second process gets False and must exit."""
    global _server_slot
    if sys.platform != "win32":
        if _server_slot is not None:
            return False
        _server_slot = object()
        return True
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel32.CreateMutexW(None, False, _SLOT_NAME)
    if not handle:
        raise OSError("CreateMutexW failed")
    if ctypes.get_last_error() == 183:
        kernel32.CloseHandle(handle)
        return False
    _server_slot = handle
    return True


def release_server_slot() -> None:
    """Drop the slot. Tests use this. The running server keeps it until exit."""
    global _server_slot
    handle = _server_slot
    _server_slot = None
    if sys.platform != "win32" or not handle:
        return
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle(handle)


def log_path() -> Path:
    root = os.environ.get("LOCALAPPDATA")
    directory = Path(root) if root else Path.home()
    return directory / "PodgoAI" / "mcp.log"


def configure_logging() -> Path:
    """Write the server log to %LOCALAPPDATA%\\PodgoAI\\mcp.log."""
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    file_handler = RotatingFileHandler(
        path, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)
    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    root.addHandler(stream)
    from podgoai import diagnostics
    diagnostics.start()
    return path


def project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path(sys.prefix)


def ensure_startup_shortcut() -> Path | None:
    """Put one Startup shortcut in place when it is missing."""
    if sys.platform != "win32":
        return None
    appdata = os.environ.get("APPDATA")
    if not appdata:
        return None
    link = Path(appdata) / "Microsoft/Windows/Start Menu/Programs/Startup/PodgoAI MCP.lnk"
    if link.is_file():
        return link
    pythonw = Path(sys.prefix) / "Scripts" / "pythonw.exe"
    if not pythonw.is_file():
        log.warning("pythonw.exe is missing; the startup shortcut was not created")
        return None
    root = project_root()
    command = (
        "$shell = New-Object -ComObject WScript.Shell; "
        f"$lnk = $shell.CreateShortcut('{link}'); "
        f"$lnk.TargetPath = '{pythonw}'; "
        "$lnk.Arguments = '-m podgoai'; "
        f"$lnk.WorkingDirectory = '{root}'; "
        "$lnk.WindowStyle = 7; "
        "$lnk.Description = 'PodgoAI MCP server'; "
        "$lnk.Save()"
    )
    from podgoai.win_process import hidden_kwargs
    subprocess.run(
        ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", command],
        check=False,
        **hidden_kwargs(),
    )
    log.info("Startup shortcut %s", link)
    return link


def ensure_monitor_process() -> bool:
    """Launch the read-only Monitor once after MCP owns the server slot.

    Monitor failure must not block MCP. The Monitor process enforces its own
    single-instance lock so auto-start and manual launch do not stack windows.

    Manual start, from the PodgoAI directory, with MCP already running:

        .venv\\Scripts\\pythonw.exe -m podgoai.monitor
    """
    if sys.platform != "win32":
        return False
    if os.environ.get("PODGOAI_NO_MONITOR") == "1":
        return False
    command_text = r".venv\Scripts\pythonw.exe -m podgoai.monitor"
    try:
        import importlib.util
        if importlib.util.find_spec("PySide6") is None:
            log.info("PySide6 missing; Monitor was not started. Run: pip install -e \".[ui]\" then %s", command_text)
            _notice_monitor_failed(
                "PodgoAI Monitor needs PySide6.\n"
                "pip install -e \".[ui]\"\n"
                "Then: " + command_text
            )
            return False
    except Exception:
        log.info("PySide6 probe failed; Monitor was not started")
        return False
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    executable = pythonw if pythonw.is_file() else Path(sys.executable)
    root = project_root()
    command = [str(executable), "-m", "podgoai.monitor"]
    env = os.environ.copy()
    # An agent shell often sets this for tests. A real window must not inherit it.
    if env.get("QT_QPA_PLATFORM") == "offscreen":
        env.pop("QT_QPA_PLATFORM", None)
    log_file = log_path().with_name("monitor.log")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handle = open(log_file, "a", encoding="utf-8")
    try:
        from podgoai.win_process import hidden_kwargs
        process = subprocess.Popen(
            command,
            cwd=str(root),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=handle,
            **hidden_kwargs(),
        )
    finally:
        handle.close()
    log.info("Monitor command: %s (log %s)", " ".join(command), log_file)

    def watch() -> None:
        try:
            code = process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            return
        if code == 0:
            return
        log.error("Monitor exited %s. Start it with: %s", code, command_text)
        _notice_monitor_failed(
            "PodgoAI Monitor did not stay open.\n"
            "With MCP already running, start:\n" + command_text
        )

    threading.Thread(target=watch, name="podgo-monitor-launch", daemon=True).start()
    return True


def _notice_monitor_failed(message: str) -> None:
    try:
        from podgoai.win_notice import show_notice
        show_notice(message, "POD Go Monitor", icon="warning")
    except Exception:
        log.exception("Monitor failure notice could not be displayed")


def _session() -> PodGoControl:
    global _pedal
    if _pedal is not None and _pedal.connected:
        return _pedal
    if _pedal is not None:
        _drop()
    _pedal = PodGoControl()
    _pedal.open()
    return _pedal


def _output_session_guard():
    if _stash.dirty:
        raise ControlError("save or restore your other unsaved edits before a measurement job")


def _output_session(binding):
    """Select the bound control interface inside the existing server/worker lock."""
    global _pedal
    from podgoai.record.device_binding import resolve, inventory
    resolve(binding, inventory())
    control = binding['control']
    current = getattr(getattr(_pedal, 'device', None), 'info', None)
    if current is not None and (current.bus,current.address) != (control['bus'],control['address']):
        _drop()
    if _pedal is None or not _pedal.connected:
        _pedal = PodGoControl()
        _pedal.open(bus=control['bus'],address=control['address'])
    from podgoai.record.device_binding import require_control
    require_control(binding, _pedal.device.info)
    return _pedal


def _output_disconnect(binding):
    current = getattr(getattr(_pedal, 'device', None), 'info', None)
    if _pedal is not None and _pedal.connected:
        control = binding['control']
        if current is None or (current.bus, current.address) != (control['bus'], control['address']):
            raise ControlError('refusing to disconnect an unrelated control device')
        from podgoai.record.device_binding import require_control
        require_control(binding,current)
        _pedal.close()


def _drop() -> None:
    global _pedal, _last_control_identity
    if _pedal is not None:
        info = getattr(getattr(_pedal, 'device', None), 'info', None)
        if info is not None:
            from dataclasses import asdict
            _last_control_identity = asdict(info)
        try:
            _pedal.close()
        except Exception:
            log.exception("closing POD Go session")
        _pedal = None
        monitor_state.mark_stale("USB released")


def _note_pedal_work() -> None:
    """The idle clock starts when the pedal lock is about to be released."""
    global _pedal_work_ended
    _pedal_work_ended = time.monotonic()


def release_idle_pedal(now: float | None = None) -> bool:
    """Close USB when the last pedal work ended at least IDLE_SECONDS ago.

    The caller holds _lock. An optimization job keeps the interface.
    """
    if _optimize_running or _pedal is None:
        return False
    moment = time.monotonic() if now is None else now
    if moment - _pedal_work_ended < IDLE_SECONDS:
        return False
    _drop()
    return True


def watch_idle_once(now: float | None = None) -> bool:
    """Close an idle session without waiting for the pedal lock."""
    if _optimize_running:
        return False
    if not _lock.acquire(blocking=False):
        return False
    try:
        return release_idle_pedal(now)
    finally:
        _lock.release()


def _watch_pedal_idle(stop: threading.Event) -> None:
    while not stop.wait(15):
        try:
            watch_idle_once()
        except Exception:
            log.exception("idle USB release failed")


def start_idle_watch() -> None:
    """Release USB after idle pedal work. Started once by the server."""
    threading.Thread(
        target=_watch_pedal_idle,
        args=(threading.Event(),),
        name="podgo-usb-idle",
        daemon=True,
    ).start()


def read_optimize_status(job_id: str) -> dict:
    """Read one optimization job. Does not claim USB or move the idle clock."""
    from podgoai.record.optimize import read_job

    payload = read_job(job_id)
    if payload is None:
        return {"ok": False, "error": f"no optimization job {job_id}"}
    return payload


def _target_slot(pedal, setlist: str | None, slot: str | None):
    """Resolve a preset address. None keeps the active setlist or slot."""
    state = pedal.device.active_state()
    if setlist is None and slot is None:
        return state, state.setlist, state.slot
    names = pedal.device.list_setlists() or ["Factory", "User"]
    setlist_index = state.setlist if setlist is None else parse_setlist(setlist, names)
    slot_index = state.slot if slot is None else parse_slot(slot)
    return state, setlist_index, slot_index


def default_preset_path() -> Path:
    """The locally supplied, fingerprint-checked default template path."""
    from podgoai.preset.local_data import default_preset_path as local_path
    return local_path()


def reset_work_slot(pedal, slot: str, setlist: str = "user", path: Path | None = None) -> dict:
    """Put the default preset back on a slot whose name starts with 'WIP '."""
    listed = pedal.list_presets(setlist)
    slot_index = parse_slot(slot)
    match = next(
        (item for item in listed.get("presets", []) if item.get("slot") == slot_index),
        None,
    )
    if match is None:
        raise ControlError(f"slot {slot} is not in that setlist")
    name = str(match.get("name") or "")
    if not name.startswith("WIP "):
        raise ControlError(
            f"{name!r} is not a work slot; only a name starting with 'WIP ' can be reset"
        )
    from podgoai.preset.local_data import require_default_preset
    try:
        preset_path = require_default_preset(path)
    except (FileNotFoundError, ValueError) as exc:
        raise ControlError(str(exc)) from exc
    from podgoai.record.work_reset import verified_reset
    return verified_reset(pedal, str(preset_path), setlist, slot, listed)


def format_device_list(devices) -> dict:
    """Device listing. connected is false when the USB list is empty."""
    return {
        "ok": True,
        "connected": bool(devices),
        "devices": [
            {
                "product": item.product_name,
                "product_id": item.product_id,
                "bus": item.bus,
                "address": item.address,
            }
            for item in devices
        ],
    }


def _refuse_other_preset(pedal, setlist: str | None, slot: str | None) -> None:
    """Block a recall of a different slot while this session still has edits."""
    if not _stash.dirty:
        return
    state, setlist_index, slot_index = _target_slot(pedal, setlist, slot)
    if (setlist_index, slot_index) != (state.setlist, state.slot):
        raise ControlError("restore the session before recalling another preset")


def export_root() -> Path:
    """Folder that may receive preset export files."""
    override = os.environ.get("PODGOAI_EXPORTS")
    if override:
        path = Path(override)
    else:
        root = os.environ.get("LOCALAPPDATA", str(Path.home()))
        path = Path(root) / "PodgoAI" / "exports"
    path.mkdir(parents=True, exist_ok=True)
    return path


def confined_export_path(path: str) -> Path:
    """Resolve an export path and refuse anything outside the export folder."""
    root = export_root().resolve()
    candidate = Path(path)
    dest = candidate if candidate.is_absolute() else (root / candidate)
    dest = dest.resolve()
    try:
        dest.relative_to(root)
    except ValueError as exc:
        raise ControlError(f"export path must stay inside {root}") from exc
    if dest == root:
        raise ControlError("export path must name a file inside the export folder")
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


def _publish_monitor(result, *, edits: bool = False, tool: str | None = None) -> None:
    """Update MonitorState from a successful tool payload (no USB)."""
    if not isinstance(result, dict) or result.get("ok") is not True:
        return
    monitor_state.set_stash_dirty(_stash.dirty)
    # Full status hydrate (read path): no change events.
    if "chain" in result and not edits:
        monitor_state.publish_from_status(
            result,
            stash_dirty=_stash.dirty,
            freshness="device_applied",
            agent_action=tool,
        )
        return
    if not edits:
        return
    slot = result.get("slot")
    if isinstance(slot, str) and slot in ("input", "output"):
        slot = None
    param = result.get("param") or result.get("name")
    after = result.get("value")
    # before is taken from cache inside note_write when omitted.
    # Structural / multi-block edits without a single slot+param: hydrate only.
    if "chain" in result and (slot is None or param is None):
        monitor_state.publish_from_status(
            result,
            stash_dirty=_stash.dirty,
            freshness="device_applied",
            agent_action=tool,
        )
        return
    monitor_state.note_write(
        tool=tool or "edit",
        slot=int(slot) if isinstance(slot, int) else None,
        param=param if isinstance(param, str) else None,
        before=None,
        after=after,
        result=result,
        stash_dirty=_stash.dirty,
    )


def _call(action, *, edits: bool = False, tool: str | None = None):
    from podgoai.diagnostics import operation
    source = "monitor" if threading.current_thread().name == "podgo-monitor-refresh" else "mcp"
    with operation("request", source=source, reason=tool or ("edit" if edits else "control")):
        return _control_call(action, edits=edits, tool=tool)


def _edit_buffer_changed(result, outcome) -> bool:
    """True when an edit tool wrote, may have written, or reported success."""
    if isinstance(result, dict) and result.get("session_unsaved") is False:
        return False
    if write_watch.write_sent() or isinstance(outcome, dict):
        return True
    return isinstance(result, dict) and result.get("ok") is True


def _control_call(action, *, edits, tool):
    with _job_gate:
        if _optimize_running:
            monitor_state.mark_job_busy(True)
            return {"ok": False, "error": "an optimization job is running"}
    with _lock:
        pedal = None
        watch = write_watch.reset()
        try:
            pedal = _session()
            device = getattr(pedal, "device", None)
            if device is not None:
                device.last_write_outcome = None
            result = action(pedal)
            outcome = getattr(device, "last_write_outcome", None)
            if edits and _edit_buffer_changed(result, outcome):
                _stash.mark_untracked_edit()
            if isinstance(result, dict) and isinstance(outcome, dict):
                result = {**result, "transport_outcome": outcome}
            try:
                _publish_monitor(result, edits=edits, tool=tool)
            except Exception:
                log.exception("monitor state publish failed")
            return result
        except (TransportError, OSError, SessionError) as exc:
            outcome = getattr(getattr(pedal, "device", None), "last_write_outcome", None)
            if edits and _edit_buffer_changed(None, outcome):
                _stash.mark_untracked_edit()
            _drop()
            result = {"ok": False, "error": str(exc),
                      "connection_recovery_available": not edits and not (
                          isinstance(outcome, dict) and not outcome.get("readback_verified", False))}
            if isinstance(outcome, dict):
                result["transport_outcome"] = outcome
            return result
        except ControlError as exc:
            if edits and write_watch.write_sent():
                _stash.mark_untracked_edit()
            return {"ok": False, "error": str(exc)}
        except Exception as exc:
            log.exception("podgo tool failed")
            if edits and write_watch.write_sent():
                _stash.mark_untracked_edit()
            return {"ok": False, "error": str(exc)}
        finally:
            write_watch.restore(watch)
            _note_pedal_work()


def main() -> None:
    configure_logging()
    if not claim_server_slot():
        log.error("PodgoAI MCP is already running at %s", mcp_url())
        return
    ensure_startup_shortcut()
    try:
        ensure_monitor_process()
    except Exception:
        log.exception("Monitor auto-start failed; MCP continues without the GUI")
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError as exc:
        raise SystemExit(
            "The MCP SDK is not installed. From the PodgoAI directory run: "
            "pip install -e ."
        ) from exc

    from podgoai.record.optimize import mark_interrupted_jobs

    mark_interrupted_jobs()
    try:
        from podgoai.record.common_di import ensure_registered
        added = ensure_registered()
        if added:
            log.info("Registered bundled COMMON DIs: %s", added)
    except Exception:
        log.exception("Bundled COMMON DI registration failed; MCP continues")
    start_idle_watch()
    server = MCPServer("podgo", instructions=INSTRUCTIONS)

    @server.tool()
    def podgo_measurement_standard() -> dict:
        """Read the default ON/OFF loudness contract; no USB/audio/device access."""
        from podgoai.analyze import MEASUREMENT_VERSION
        from podgoai.analyze.event_level import MODEL, METRIC, ATTACK_WEIGHT, SUSTAIN_WEIGHT
        return {'level_metric':METRIC,'model':MODEL,'measurement_version':MEASUREMENT_VERSION,
                'attack_ms':30,'weights':{'attack':ATTACK_WEIGHT,'common_sustain':SUSTAIN_WEIGHT},'unit':'dB',
                'alignment_required':True,'extra_sustain_and_release_in_level':False,
                'missing_data_fallback':False,'clipping_constraint_retained':True,
                'diagnostics':['active_rms_db','bs1770','sustain_duration_delta_ms'],
                'scope':'relative ON/OFF level; absolute clean-output active RMS dBFS unchanged',
                'calibrated_for_user':False}

    @server.tool()
    def podgo_monitor_state() -> dict:
        """Read-only MonitorState cache for the GUI. Does not open USB by itself.

        May trigger a throttled status refresh when the cache is stale and no
        job holds the device. Prefer GET /monitor/state for the Monitor poller.
        """
        return _monitor_payload(allow_refresh=True)

    @server.tool()
    def podgo_preflight(fix: str = "", confirm: bool = False, remember: bool = False) -> dict:
        """Check local Windows setup for POD Go USB control and audio, in order.

        Never opens the vendor interface or audio. Each check is pass / warn /
        fail / unknown / manual with a fix. fix names a fix_action
        (usb_selective_suspend_off, default_output_off_podgo,
        audio_format_48k_24bit) or "all" for every pending one. A fix runs with
        confirm=true after the user agreed to that change, or without asking
        when the action is in standing_consent. confirm=true with remember=true
        records the user's standing consent for those actions. Each fix is one
        attempt verified by readback and is refused while a job runs. Apply
        consented fixes yourself instead of asking the user to change Windows
        settings. Physical fixes (port, replug) stay manual.
        """
        from podgoai import preflight
        if not fix:
            return preflight.run(_last_usb_result())
        if fix != "all" and fix not in preflight.FIX_ACTIONS:
            raise ValueError("fix must be all or one of: " + ", ".join(preflight.FIX_ACTIONS))
        requested = list(preflight.FIX_ACTIONS) if fix == "all" else [fix]
        consented = preflight.standing_consent()
        if confirm is True and remember:
            consented = preflight.remember_consent(requested)
        allowed = requested if confirm is True else [a for a in requested if a in consented]
        if not allowed:
            return {"ok": False, "state": "confirmation_required", "fix": fix,
                    "standing_consent": consented, "question": "Apply this setting change now?"}
        if _optimize_running:
            return {"ok": False, "state": "job_running", "fix": fix,
                    "error": "a job is running; Windows audio/USB settings are not changed now"}
        if fix == "all":
            return {**preflight.apply_all(allowed, _last_usb_result()), "standing_consent": consented}
        return {**preflight.apply_fix(fix), "standing_consent": consented}

    @server.tool()
    def podgo_status(auto_recover: bool = True) -> dict:
        """Read status; one bounded soft USB recovery on transport failure.

        Never replays edits or opens audio. Disconnected/ambiguous devices and
        unsaved edits remain explicit. Set auto_recover=false for diagnosis only.
        """
        recent = usb_recovery.recent_failure() if auto_recover else None
        if recent:
            return {"ok": False, "error": recent.get("error"), "usb_recovery": recent}
        result = _call(lambda pedal: pedal.status())
        if not auto_recover or not result.get("connection_recovery_available"):
            return result
        recovery = usb_recovery.run()
        if recovery.get("control_verified"):
            return {**recovery["observed_status"], "usb_recovery": {
                k:v for k,v in recovery.items() if k != "observed_status"}}
        return {**result, "usb_recovery": recovery}

    @server.tool()
    def podgo_list_setlists() -> dict:
        """List setlist names (Factory, User)."""
        return _call(lambda pedal: pedal.list_setlists())

    @server.tool()
    def podgo_list_presets(setlist: str = "user", name: str = "") -> dict:
        """List preset names. setlist is 0, 1, factory, or user.

        The default setlist is User. name keeps presets whose name starts
        with that text, such as WIP or New Preset.
        """
        return _call(lambda pedal: pedal.list_presets(setlist, name))

    @server.tool()
    def podgo_recall(setlist: str, slot: str) -> dict:
        """Load a preset. slot is 0-127 or a label like 04A."""

        def action(pedal):
            if _stash.dirty:
                raise ControlError("save or restore unsaved session edits before recalling a preset")
            result = pedal.recall(setlist, slot)
            if result.get("ok"):
                _stash.clear()
            return result

        return _call(action)

    @server.tool()
    def podgo_set_snapshot(index: int) -> dict:
        """Select snapshot 0, 1, 2, or 3 on the active preset.

        Refuses a snapshot that is not valid. Selecting one does not load
        its bypasses.
        """
        return _call(lambda pedal: pedal.set_snapshot(index))

    @server.tool()
    def podgo_list_devices() -> dict:
        """List connected Line 6 pedals. Does not claim USB."""
        try:
            devices = list_devices()
        except (TransportError, OSError) as exc:
            return {"ok": False, "connected": False, "error": str(exc), "devices": []}
        return format_device_list(devices)

    @server.tool()
    def podgo_use_device(bus: int, address: int) -> dict:
        """Claim one pedal by the bus and address from podgo_list_devices."""
        global _pedal
        with _job_gate:
            if _optimize_running:
                monitor_state.mark_job_busy(True)
                return {"ok": False, "error": "an optimization job is running"}
            with _lock:
                try:
                    if _stash.dirty:
                        return {"ok": False, "error": "save or restore unsaved session edits before switching devices"}
                    _drop()
                    try:
                        _pedal = PodGoControl()
                        return _pedal.open(bus, address)
                    except (TransportError, OSError, SessionError) as exc:
                        _drop()
                        return {"ok": False, "error": str(exc)}
                finally:
                    _note_pedal_work()

    @server.tool()
    def podgo_rename_snapshot(index: int, name: str) -> dict:
        """Rename snapshot 0-3 on the active preset and write it to the pedal."""
        return _call(lambda pedal: pedal.rename_snapshot(index, name), edits=True)

    @server.tool()
    def podgo_set_snapshot_color(index: int, color: str) -> dict:
        """Set a snapshot LED color. color is 0-11 or a name such as Red."""
        return _call(lambda pedal: pedal.set_snapshot_color(index, color), edits=True)

    @server.tool()
    def podgo_set_snapshots_meta(snapshots: list[dict]) -> dict:
        """Batch-update snapshot names and/or LED colors in one preset write.

        Each item in snapshots is {"index": 0-3, "name": "...", "color": "..."}
        with at least one of name or color provided.
        """
        return _call(lambda pedal: pedal.set_snapshots_meta(snapshots), edits=True)

    @server.tool()
    def podgo_copy_snapshot(index: int) -> dict:
        """Copy one snapshot's settings. The name and LED color are not included."""

        def action(pedal):
            global _snapshot_clip
            result = pedal.copy_snapshot(index)
            _snapshot_clip = result["settings"]
            return result

        return _call(action)

    @server.tool()
    def podgo_paste_snapshot(index: int) -> dict:
        """Paste the last copied snapshot settings. Name and LED color stay."""
        if not _snapshot_clip:
            return {"ok": False, "error": "copy a snapshot first"}
        settings = _snapshot_clip
        return _call(lambda pedal: pedal.paste_snapshot(index, settings), edits=True)

    @server.tool()
    def podgo_set_model_names(style: str) -> dict:
        """Show pedal names (podgo) or the real gear they are based on (hardware)."""
        try:
            chosen = model_names.set_style(style)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "style": chosen}

    @server.tool()
    def podgo_snapshot_enable(slot: int, index: int, enabled: bool) -> dict:
        """Turn a block on or off inside snapshot 0-3."""
        return _call(
            lambda pedal: pedal.set_snapshot_block_enabled(slot, index, enabled),
            edits=True,
        )

    @server.tool()
    def podgo_snapshot_bypass(slot: int, follows: bool) -> dict:
        """Toggle Snapshot Bypass with native op 102 and fresh readback.

        follows false shares bypass across snapshots; true follows snapshots.
        Changes the edit buffer only. Does not save or dump the chain.
        """
        return _call(lambda pedal: pedal.set_snapshot_bypass_mode(slot, follows), edits=True)

    @server.tool()
    def podgo_snapshot_param(slot: int, name: str, follows: bool) -> dict:
        """Store a separate value of this knob in each snapshot."""
        return _call(lambda pedal: pedal.set_snapshot_param(slot, name, follows), edits=True)

    @server.tool()
    def podgo_tempo_sync(slot: int, enabled: bool, note: str = "") -> dict:
        """Follow tap tempo, or use a fixed time. note is a division such as 1/8."""
        return _call(
            lambda pedal: pedal.set_tempo_sync(slot, enabled, note or None),
            edits=True,
        )

    @server.tool()
    def podgo_set_input_source(source: str) -> dict:
        """Select the input block source: Guitar or USB 3/4.

        Guitar is wire value 1 and USB 3/4 is 4. The pedal is told with
        opcode 42, field 51 on the input block.
        """
        def action(pedal):
            remember_input_source(_stash, pedal)
            return pedal.set_input_source(source)

        return _call(action)

    @server.tool()
    def podgo_restore_session() -> dict:
        """Put back parameter, bypass, and input-source values from before this session's edits.

        Does not save the preset and does not undo a model swap, block move, or preset save.
        """
        return _call(lambda pedal: restore_session(_stash, pedal))

    @server.tool()
    def podgo_set_gate(
        enabled: bool | None = None,
        threshold: float | None = None,
        decay: float | None = None,
    ) -> dict:
        """Input noise gate. Threshold is dB from -96 to 0. Decay is 0.01 to 1."""

        def action(pedal):
            if enabled is not None:
                remember_param(_stash, pedal, "input", "noiseGate")
            if threshold is not None:
                remember_param(_stash, pedal, "input", "threshold")
            if decay is not None:
                remember_param(_stash, pedal, "input", "decay")
            return pedal.set_gate(enabled, threshold, decay)

        return _call(action)

    @server.tool()
    def podgo_set_param(slot: str, name: str, value: str) -> dict:
        """Set one parameter. slot is a chain index or input/output.

        name is the parameter symbol (Drive, Bass, threshold). value is a
        number or on/off. The call reads the value back from the pedal.
        The previous value is kept for podgo_restore_session.
        """

        def action(pedal):
            remember_param(_stash, pedal, slot, name)
            return pedal.set_param(slot, name, value)

        return _call(action)

    @server.tool()
    def podgo_set_params_many(updates: list[dict]) -> dict:
        """Set multiple parameters in one MCP call with a single pre/post preset readback.

        Each item in updates is {"slot": str|int, "param": str, "value": Any}.
        Already-correct parameters are skipped. Reads the preset once before and
        once after changed parameters; sends native opcode 30 scalar writes only
        for necessary changes. Remembers originals for podgo_restore_session.
        """
        if not updates:
            return {"ok": True, "state": "no_op", "changed": [], "usb_writes": 0, "saved": False}
        from podgoai.tone.common import _json_value

        bound = False

        def remember(where, _index, original, state, param_name=""):
            nonlocal bound
            if _stash.suspended:
                return
            if not bound:
                _stash.bind_preset(state.setlist, state.slot)
                bound = True
            key_name = param_name or str(_index)
            _stash.remember(
                f"param:{where}:{key_name}",
                {"kind": "param", "slot": where, "name": key_name, "value": _json_value(original)},
            )

        return _call(lambda pedal: pedal.set_params_many(updates, remember=remember))

    @server.tool()
    def podgo_set_bypass(slot: int, enabled: bool) -> dict:
        """Turn a chain block on (enabled true) or bypass it.

        Sends opcode 41 for that block. enabled true is on, false is bypassed.
        The previous state is kept for podgo_restore_session.
        """

        def action(pedal):
            remember_bypass(_stash, pedal, slot)
            return pedal.set_bypass(slot, enabled)

        return _call(action)

    @server.tool()
    def podgo_set_bypass_many(slots: list[int], enabled: bool) -> dict:
        """Set several zero-based chain slots on/off in one MCP call, never toggle.

        Already-correct blocks are skipped. Reads the preset once before and once
        after changed blocks; sends native opcode 41 only for necessary changes.
        Preserves unlisted blocks/current snapshot and remembers originals for
        restore_session. Stops on first write failure and reports partial readback.
        Does not save or send a whole preset. Hardware writes remain sequential.
        """
        if not slots:
            return {"ok": True, "state": "no_op", "changed": [], "usb_writes": 0, "saved": False}
        bound = False
        def remember(slot, original, state):
            nonlocal bound
            if _stash.suspended:
                return
            if not bound:
                _stash.bind_preset(state.setlist, state.slot)
                bound = True
            _stash.remember(f"bypass:{slot}",
                {"kind": "bypass", "slot": slot, "enabled": original})
        return _call(lambda pedal: pedal.set_bypass_many(slots, enabled, remember=remember))

    @server.tool()
    def podgo_assign_controller(
        slot: int,
        name: str,
        source: str = "",
        clear: bool = False,
        minimum: float | None = None,
        maximum: float | None = None,
    ) -> dict:
        """Assign a knob to EXP 1, EXP 2, FS1-FS8, or Snapshots.

        clear removes it (controller number 0). minimum and maximum are
        fractions from 0 to 1. The same switch can hold more than one knob.
        """
        return _call(
            lambda pedal: pedal.assign_controller(
                slot, name, source or None, clear, minimum, maximum
            ),
            edits=True,
        )

    @server.tool()
    def podgo_global_eq(
        enabled: bool | None = None,
        low_peak_gain: float | None = None,
        reset: bool = False,
        low_peak_freq: float | None = None,
        low_peak_q: float | None = None,
        mid_gain: float | None = None,
        low_cut_freq: float | None = None,
        high_cut_freq: float | None = None,
    ) -> dict:
        """Global EQ parameters confirmed on the pedal.

        Frequencies are Hz. Gains are dB. low_peak_q is the Low Peak Q.
        reset restores the flat curve and returns the value array.
        """
        return _call(
            lambda pedal: pedal.set_global_eq(
                enabled,
                low_peak_gain,
                reset,
                low_peak_freq=low_peak_freq,
                low_peak_q=low_peak_q,
                mid_gain=mid_gain,
                low_cut_freq=low_cut_freq,
                high_cut_freq=high_cut_freq,
            )
        )

    @server.tool()
    def podgo_set_tempo(bpm: float) -> dict:
        """Set the tempo in BPM. The Tap button sends this value."""
        return _call(lambda pedal: pedal.set_tempo(bpm), edits=True)

    @server.tool()
    def podgo_assign_bypass(slot: int, target: str) -> dict:
        """Assign a block's bypass switch to FS1-FS8 or EXP Toe.

        target "none" clears it. EXP Toe is the expression-pedal toe switch.
        """
        return _call(lambda pedal: pedal.assign_bypass(slot, target), edits=True)

    @server.tool()
    def podgo_move_preset(src: str, dest: str) -> dict:
        """Insert a User preset at another slot.

        Presets between the two positions shift by one. Any slot can move.
        src and dest are bank/letter preset labels or 0-127.
        """
        def action(pedal):
            if _stash.dirty:
                raise ControlError("save or restore unsaved session edits before moving a preset")
            return pedal.reorder_presets(src, dest)

        return _call(action)

    @server.tool()
    def podgo_list_irs() -> dict:
        """List impulse responses stored on the pedal. slot is 1-based."""
        return _call(lambda pedal: pedal.list_irs())

    @server.tool()
    def podgo_clear_ir(slot: int) -> dict:
        """Delete the IR in librarian slot 1-128. Does not import a file."""
        return _call(lambda pedal: pedal.clear_ir(slot))

    @server.tool()
    def podgo_set_model(slot: int, model: str) -> dict:
        """Replace the model in a chain slot. Loads that model's defaults.

        model is a catalog symbol or a display name such as Line 6 Clarity.
        Use podgo_search_models when the name is uncertain. Putting an effect
        in place of the amp, cab, wah, volume, send/return, or preset EQ
        deletes that block through a .pgp, checks the DSP budget without it,
        then loads the effect only if it fits.
        """
        return _call(lambda pedal: pedal.set_model(slot, model), edits=True)

    @server.tool()
    def podgo_restore_amp_cab(
        amp_model: str = "HD2_PreampDelSol300",
        cab_model: str = "HD2_CabMicIr_2x12DoubleC12N",
        amp_slot: int = 5, cab_slot: int = 6,
    ) -> dict:
        """Restore empty Amp/Cab slots, bypassed in all four snapshots.

        Preserves the active native preset outside those two blocks and their
        bypass bits, verifies readback, and does not save. Use on a WIP copy.
        """
        return _call(lambda pedal: pedal.restore_amp_cab(
            amp_model, cab_model, amp_slot, cab_slot), edits=True)

    @server.tool()
    def podgo_move_block(src: int, dest: int) -> dict:
        """Move the block in chain slot src to chain slot dest."""
        return _call(lambda pedal: pedal.move_block(src, dest), edits=True)

    @server.tool()
    def podgo_clear_slot(slot: int) -> dict:
        """Remove the block in a chain slot.

        Clearing the amp, cab, wah, volume, send/return, or preset EQ deletes
        it through a .pgp and saves the slot. Wah and volume also drop the
        expression pedal bound to them.
        """
        return _call(lambda pedal: pedal.clear_slot(slot), edits=True)

    @server.tool()
    def podgo_save_preset(
        name: str = "",
        setlist: str = "",
        slot: str = "",
    ) -> dict:
        """Store the current sound in a preset slot on the pedal.

        Empty name/setlist/slot keep the active preset's name and location.
        This writes pedal memory once and verifies stored content by recalling
        another slot and returning. A verified save permits recall. Restore
        history stays available for the active slot or if verification fails.
        """

        def action(pedal):
            state, setlist_index, slot_index = _target_slot(
                pedal, setlist or None, slot or None
            )
            chosen = name or state.name
            if str(chosen or "").startswith("WIP"):
                listed = pedal.list_presets(setlist_index)
                validate_work_name(chosen, listed.get("presets", []), slot_index)
            result = pedal.save_preset(name or None, setlist or None, slot or None, verify_storage=True)
            if result.get("ok") and result.get("storage_verified"):
                if (setlist_index, slot_index) != (state.setlist, state.slot):
                    _stash.clear()
                else:
                    _stash.mark_saved()
                result["session_unsaved"] = False
            return result

        out = _call(action, tool="podgo_save_preset")
        if isinstance(out, dict):
            # ACK ≠ stored content; Saved badge only with storage_verified evidence.
            monitor_state.record_save(
                ack_ok=bool(out.get("save_acknowledged")),
                storage_verified=bool(out.get("storage_verified")),
            )
        return out

    @server.tool()
    def podgo_copy_preset_settings(
        source_setlist: str,
        source_slot: str,
        copy_snapshot_meta: bool = True,
        copy_snapshot_bypass: bool = True,
        copy_enabled: bool = False,
        exclude_slots: list[int] | None = None,
        save: bool = False,
    ) -> dict:
        """Read source preset once and batch-copy snapshot meta / bypasses to active preset.

        Refuses when the session already holds unsaved edits on the active preset.
        """

        def action(pedal):
            _refuse_other_preset(pedal, source_setlist, source_slot)
            result = pedal.copy_preset_settings(
                source_setlist,
                source_slot,
                copy_snapshot_meta=copy_snapshot_meta,
                copy_snapshot_bypass=copy_snapshot_bypass,
                copy_enabled=copy_enabled,
                exclude_slots=exclude_slots,
                save=save,
            )
            if result.get("ok"):
                if save and result.get("saved"):
                    _stash.mark_saved()
                    result["session_unsaved"] = False
                else:
                    result["session_unsaved"] = True
            return result

        return _call(action, edits=True)

    @server.tool()
    def podgo_export_pgp(path: str, setlist: str = "", slot: str = "", raw: bool = False) -> dict:
        """Write a preset to a .pgp file without changing stored pedal memory.

        raw=true exports the active native body for diagnostics without PGP conversion.
        Empty setlist and slot export the active preset. Otherwise that slot
        is recalled first. slot accepts a bank/letter preset label or a number from 0. Recalling a
        different slot is refused while this session still has edits.
        Files are written only under the PodgoAI export folder.
        """

        def action(pedal):
            _refuse_other_preset(pedal, setlist or None, slot or None)
            destination = confined_export_path(path)
            if raw:
                if setlist or slot:
                    raise ControlError('raw diagnostic export reads only the active preset')
                import msgpack
                destination.write_bytes(msgpack.packb(pedal.device.active_preset().body,use_bin_type=True))
                return {'ok':True,'path':str(destination),'format':'msgpack-body','read_only':True}
            result = pedal.export_pgp(str(destination), setlist or None, slot or None)
            if result.get("ok") and _stash.preset is not None and (setlist or slot):
                now = pedal.device.active_state()
                if _stash.preset != (now.setlist, now.slot):
                    _stash.clear()
            return result

        return _call(action)

    @server.tool()
    def podgo_import_pgp(path: str, setlist: str = "", slot: str = "") -> dict:
        """Load a .pgp into a pedal slot and save it.

        Sends the file's chain, then saves the slot. Refuses a file that
        changes the 10-slot row, removes a fixed block other than the amp or
        cab, or passes the DSP limit. Empty setlist and slot use the active
        preset. This writes pedal memory. Recalling a different slot is
        refused while this session still has edits. A successful import
        clears the session stash.
        """

        def action(pedal):
            _refuse_other_preset(pedal, setlist or None, slot or None)
            result = pedal.import_pgp(path, setlist or None, slot or None)
            if result.get("ok"):
                _stash.clear()
            return result

        return _call(action)

    @server.tool()
    def podgo_reset_work_slot(slot: str, setlist: str = "user") -> dict:
        """Replace a finished WIP slot with the local default template.

        Needs the fingerprint-matched New Preset.pgp and models.json in the
        local device-data directory (PODGOAI_DEVICE_DATA).

        The slot name must start with "WIP ". A target such as Example Preset is
        refused and is not overwritten. The import saves only when the model
        list matches the file. Call this after the job is finished.
        """

        def action(pedal):
            _refuse_other_preset(pedal, setlist, slot)
            result = reset_work_slot(pedal, slot, setlist)
            if result.get("ok"):
                _stash.clear()
            return result

        return _call(action)

    @server.tool()
    def podgo_copy_changed_blocks(
        source: str,
        dest: str,
        apply: bool = False,
        setlist: str = "user",
    ) -> dict:
        """Copy blocks that differ from source onto dest.

        Compares model, knobs, and bypasses of valid snapshots. apply false
        returns the difference and writes nothing. apply true recalls dest,
        backs it up, and writes only those blocks. It does not replace the
        preset, add or remove a block, or save. Refuses to run while this
        session still has unsaved edits. source and dest are bank/letter preset labels or 0-127.
        """

        def action(pedal):
            if _stash.dirty or _stash.entries():
                raise ControlError(
                    "restore the session before recalling another preset"
                )
            from podgoai.tone.block_copy import copy_changed_blocks

            return copy_changed_blocks(pedal, source, dest, apply, setlist)

        return _call(action)

    @server.tool()
    def podgo_backup_preset() -> dict:
        """Save the active preset as a .pgp in POD Go Edit's Backups folder.

        Does not change the pedal. A full .pgb (IRs and global settings) is
        still created with POD Go Edit's Create Backup. A setlist file is .pgs.
        """
        return _call(lambda pedal: pedal.backup_preset())

    @server.tool()
    def podgo_search_models(query: str, limit: int = 20) -> dict:
        """Search amp, cab, and effect names in the offline catalog."""
        return {"ok": True, "models": search_models(query, limit)}

    @server.tool()
    def podgo_footswitch(fs: int, on: bool = True) -> dict:
        """Send footswitch FS1-FS8 over MIDI (fs is 1-8)."""
        return _call(lambda pedal: pedal.midi_footswitch(fs, on=on))

    @server.tool()
    def podgo_tap() -> dict:
        """Send MIDI tap tempo."""
        return _call(lambda pedal: pedal.midi_tap())

    @server.tool()
    def podgo_midi_cc(cc: int, value: int) -> dict:
        """Send a MIDI control change. CC 1 and 2 are the expression pedals."""
        return _call(lambda pedal: pedal.midi_cc(cc, value))

    @server.tool()
    def podgo_list_audio_devices() -> dict:
        """List input devices. DI and the processed tone are two channels of one device."""
        try:
            from podgoai.record.devices import list_input_devices

            return {"ok": True, "devices": list_input_devices()}
        except Exception as exc:  # noqa: BLE001 — missing audio backend is a tool error
            return {"ok": False, "error": str(exc)}

    @server.tool()
    def podgo_list_takes() -> dict:
        """List takes. Left is DI and right is the processed tone.

        Each take includes di_refs: per-preset ordinals such as {preset:01A, di:3}.
        Deleting a take renumbers later ordinals for that preset.
        """
        from podgoai.record.takes import list_takes, current_take_analysis

        catalog = list_takes()
        return {"ok": True, "takes": [current_take_analysis(t, catalog=catalog) for t in catalog]}

    @server.tool()
    def podgo_last_take() -> dict:
        """Newest take, its analysis, and the take recorded just before it.

        analysis.delta.tone_minus_di compares tone with DI on the DI's active frames.
        analysis.delta.tone_minus_previous is null. A later take is not the same DI.
        """
        from podgoai.record.takes import last_take, current_take_analysis

        latest, previous = last_take()
        latest, previous = current_take_analysis(latest), current_take_analysis(previous)
        if latest is None:
            return {"ok": False, "error": "no takes yet"}
        return {"ok": True, "take": latest, "previous": previous}

    @server.tool()
    def podgo_analyze_take(take_id: str = "") -> dict:
        """Peak, RMS, crest, clipping, centroid, tilt, and POD Go ten-band spectrum.

        An empty id analyzes the newest take. The numbers do not say whether the tone is good.
        Read the ten POD Go Graphic EQ bands in graphic_eq_10_level_matched_db (31.25 Hz through 16 kHz).
        """
        from podgoai.record.takes import analyze_take

        try:
            return analyze_take(take_id or None) | {"ok": True}
        except (FileNotFoundError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}

    @server.tool()
    def podgo_abc_listen(job_b_id: str, job_c_id: str, round_b_id: str = "",
                         round_c_id: str = "", level_match: bool = True,
                         blind: bool = False, launch: bool = True,
                         prior_feedback: str = "") -> dict:
        """Prepare/open A original plus B/C measured candidates, without recording.

        Nonblocking: returns session_id immediately; read podgo_abc_result later.
        Requires full validated renders for identical complete DI sets and A/rig.
        Missing/invalid cache never triggers audio retry. Constant per-take gain
        matching preserves dynamics; it is heuristic, not verified equal perception.
        One shared playhead/USB1-2 stream and 10ms retargetable crossfades.
        Ratings compare B/C similarity to A, never imply preset adoption or saving.
        Use explicit round ids for multi-round jobs. blind swaps B/C only.
        """
        with _job_gate:
            if launch and _optimize_running:
                return {'ok':False,'state':'measurement_running','audio_opened':False}
        from podgoai.record.abc_listen import listen
        return listen(job_b_id,job_c_id,round_b_id=round_b_id,round_c_id=round_c_id,
            level_match=level_match,blind=blind,launch=launch,prior_feedback=prior_feedback)

    @server.tool()
    def podgo_abc_result(session_id: str) -> dict:
        """Read ABC ratings separately from playing side; no USB or preset edits."""
        from podgoai.record.abc_listen import result
        return result(session_id)

    @server.tool()
    def podgo_abc_feedback(session_id: str, closer_to_a: str = "",
                           notes: str = "", loudness: str = "") -> dict:
        """Record actual user feedback only: b/c/tie/neither or empty, and notes.

        Never infer a rating from the last playing button or the numeric score.
        Feedback is calibration evidence; this does not fit ten weights or save.
        """
        from podgoai.record.abc_listen import feedback
        return feedback(session_id,closer_to_a=closer_to_a,notes=notes,loudness=loudness)

    @server.tool()
    def podgo_asio_probe(take_id: str = "", seconds: int = 3, repeats: int = 2) -> dict:
        """Opt-in ASIO diagnostic on an approved scratch preset. Without take_id, play guitar during capture."""
        from podgoai.record.asio_probe import probe

        def action(pedal):
            from podgoai.tone.common import ControlError
            if _stash.dirty:
                raise ControlError("resolve unsaved edits before running the ASIO probe")
            status = pedal.status()
            if status.get("setlist") != 1 or not status.get("name", "").startswith("WIP "):
                raise ControlError("the ASIO probe requires an active, approved User WIP preset")
            chain = status.get("chain") or []
            active = {b.get("category") for b in chain if b.get("enabled") and not b.get("empty")}
            if not {"Amp", "Cab"} <= active or active.intersection({"Loop", "Send/Return"}):
                raise ControlError("enable internal Amp and Cab and bypass the FX Loop before probing")
            try:
                return probe(pedal, take_id, seconds, repeats)
            except (ValueError, RuntimeError) as exc:
                raise ControlError(str(exc)) from exc

        return _call(action, tool="podgo_asio_probe")

    @server.tool()
    def podgo_listen_outputs(slot_a: str = "", slot_b: str = "", job_a: str = "",
                             job_b: str = "", seconds: float = 5.0,
                             launch: bool = True, tone_job: str = "") -> dict:
        """Open the dedicated A/B window for two stored output measurements.

        tone_job=<id> plays that job's capture_a against capture_b instead. Same DI
        is required only for purpose setting_change; guitar_operation is labelled
        "different DI, not interpretable as a setting effect". The window toggles
        raw (as measured) and normalized playback (segment RMS of B matched to A,
        equal extra attenuation on both when peaks need headroom; gains shown).
        The toggle and a chosen segment start change only the playback buffer.

        "Play A/B" means this: open the PodgoAI window, not a WAV or HTML file.
        Give slot_a/slot_b (preset labels) or job_a/job_b. A slot uses
        its newest cleanly finished measure_output job; failed or recovery jobs
        are skipped and listed in skipped_jobs. Both must use the same external
        chain and the same DI inputs. Nothing is recorded, no preset changes and
        no USB control is opened.

        Each input plays the `seconds` (default 5) containing the largest peak of
        either side, at the measured level. The window draws the ten POD Go
        graphic-EQ bands of that same window for A and B and shows its RMS and
        peak (band dB is mean FFT power, not calibrated dBFS). The response
        reports process_started, window_visible and audio_ready separately;
        stream_opened stays false until the user presses A or B. Read the user's
        choice with podgo_listen_outputs_result. A playing side is not a rating
        and never adopts or saves a preset.
        """
        with _job_gate:
            if launch and _optimize_running:
                return {"ok": False, "state": "measurement_running", "audio_opened": False}
        from podgoai.record.output_listen import listen
        return listen(slot_a=slot_a, slot_b=slot_b, job_a=job_a, job_b=job_b,
                      seconds=seconds, launch_window=launch, tone_job=tone_job)

    @server.tool()
    def podgo_listen_outputs_result(session_id: str) -> dict:
        """Read the A/B window's state and the side the user left playing; no USB."""
        from podgoai.record.output_listen import result
        return result(session_id)

    @server.tool()
    def podgo_ab_listen(
        take_id: str = "",
        snapshot_a: int = 0,
        snapshot_b: int = 1,
        target: str = "",
        take_ids: list[str] | None = None,
        job_id: str = "",
        external_token: str = "",
        output_job_a: str = "",
        output_job_b: str = "",
    ) -> dict:
        """Render all selected takes into matched A/B patches; job_id selects its complete take list.

        Use job_id or take_ids for project listening. take_id is legacy explicit single-file listening.
        Playback uses POD Go USB 1/2 without changing the Windows default output.
        Pass output_job_a and output_job_b to compare five seconds around each
        completed output measurement's peak, with no reamp or gain matching.

        Legacy: render one DI through two snapshots, then wait for the A/B window.

        Playback loops the rendered files. It does not send audio back into
        the pedal. A tone change crossfades the listen output for 10 ms.
        The call returns when the user presses Next.
        preference is "a" or "b" when that tone is still playing, or null
        when playback is stopped. Keep it even if measurements favor the other side.
        target is the user's request for this comparison, or empty when there is none.
        The chains are read at reamp time. Project listening requires job_id or all selected take_ids.
        Close the recorder first so it is not holding the audio device.
        """
        from pathlib import Path

        from podgoai.record.ab_capture import (
            capture_pair,
            launch_window,
            listen_trial,
            load_di,
            wait_for_choice,
            write_pair,
            write_trial,
        )
        from podgoai.record.reamp import resample
        from podgoai.record.takes import read_wav

        if output_job_a or output_job_b:
            try:
                if not output_job_a or not output_job_b or job_id or take_id or take_ids:
                    raise ValueError("provide both output job IDs without other input selectors")
                from podgoai.record.ab_capture import output_peak_excerpt
                from podgoai.record.experiments import database
                from podgoai.record.jobs import JobStore
                store = JobStore(database())
                try:
                    a, rate_a, meta_a = output_peak_excerpt(store.snapshot(output_job_a))
                    b, rate_b, meta_b = output_peak_excerpt(store.snapshot(output_job_b))
                finally:
                    store.close()
                if rate_a != rate_b:
                    raise ValueError("output captures have different sample rates")
                record = {"ok": True, "target": target, "a": meta_a, "b": meta_b,
                          "seconds": 5, "level_match": False, "new_recordings": 0}
                wav = write_pair(a, b, rate_a, record)
                record["path"] = str(wav)
                record["preference"] = wait_for_choice(wav, launch_window(wav))
                write_trial(wav, record)
                return record
            except (RuntimeError, ValueError, OSError, KeyError) as exc:
                return {"ok": False, "error": str(exc)}

        if job_id or take_ids:
            try:
                selected=list(take_ids or [])
                if take_id:
                    raise ValueError('use job_id/take_ids or take_id, not both')
                if job_id:
                    from podgoai.record.jobs import JobStore
                    from podgoai.record.experiments import database
                    store=JobStore(database())
                    try:
                        job=store.snapshot(job_id)
                        definition=job['definition']
                    finally:
                        store.close()
                    if selected and selected!=definition['takes']:
                        raise ValueError('project listening must include every job take')
                    selected=definition['takes']
                    external_token=definition['external_token']
                    snapshot_a=definition.get('snapshot_a',0); snapshot_b=definition.get('snapshot_b',1)
                if not external_token.strip():
                    raise ValueError('external_token identifying the fixed external chain is required')
                if len(set(selected))!=len(selected):
                    raise ValueError('duplicate listening take')
                if job_id:
                    from podgoai.record.experiments import DeviceAdapter
                    if definition.get('input_db',[0.]) != [0.]:
                        raise ValueError('choose one input condition for listening')
                    inputs=list(DeviceAdapter(None,None,job_id,definition).inputs())
                else:
                    inputs=[]
                    for key in selected:
                        take,dry,rate=load_di(key)
                        inputs.append({'take_id':take['id'],'di':dry,'samplerate':rate})
                from podgoai.record.ab_capture import capture_montage
                def listening_capture(pedal):
                    digest=None
                    if job_id:
                        real_task=next((t for t in job['tasks'] if t['kind']=='validate_chain'),None)
                        if real_task:
                            from podgoai.record.validation_chain import require_listening_context
                            if real_task['state']!='completed': raise ValueError('real-use validation is incomplete')
                            digest=require_listening_context(pedal,real_task.get('result') or {},snapshot_a,snapshot_b,external_token)
                    result=capture_montage(pedal,inputs,snapshot_a,snapshot_b,external_token)
                    if digest: result['spec_digest']=digest
                    return result
                ready=_call(listening_capture)
                if not ready.get('ok'): return ready
                wav=Path(ready['path'])
                preference=wait_for_choice(wav,launch_window(wav))
                record={**ready,'preference':preference,'target':target,'job_id':job_id or None}
                write_trial(wav,record)
                return record
            except (RuntimeError,ValueError,FileNotFoundError,KeyError) as exc:
                return {'ok':False,'error':str(exc)}

        if not take_id:
            return {'ok':False,'error':'project listening requires job_id or all selected take_ids'}
        try:
            take, di, take_rate = load_di(take_id)
        except (FileNotFoundError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}

        def action(pedal):
            tone_a, tone_b, rate, preset_a, preset_b = capture_pair(
                pedal, di, take_rate, snapshot_a, snapshot_b
            )
            path = write_pair(tone_a, tone_b, rate, {
                "take": take["id"],
                "snapshot_a": int(snapshot_a),
                "snapshot_b": int(snapshot_b),
                "samplerate": rate,
            })
            return {
                "ok": True,
                "path": str(path),
                "take": take["id"],
                "snapshot_a": int(snapshot_a),
                "snapshot_b": int(snapshot_b),
                "preset_a": preset_a,
                "preset_b": preset_b,
            }

        try:
            ready = _call(action)
        except (RuntimeError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}
        if not ready.get("ok"):
            return ready
        wav = Path(ready["path"])
        preference = wait_for_choice(wav, launch_window(wav))
        audio, rate = read_wav(wav)
        record = listen_trial(
            take_id=ready["take"],
            target=target,
            snapshot_a=ready["snapshot_a"],
            snapshot_b=ready["snapshot_b"],
            preset_a=ready["preset_a"],
            preset_b=ready["preset_b"],
            tone_a=audio[:, 0],
            tone_b=audio[:, 1],
            di=resample(di, take_rate, rate),
            samplerate=rate,
            preference=preference,
        )
        write_trial(wav, record)
        return ready | record

    @server.tool()
    def podgo_measurement_plan(take_ids: list[str], snapshot_a: int = 0,
                               snapshot_b: int = 1, external_token: str = "",
                               external_context: dict | None = None) -> dict:
        """Read-only capture plan and existing metrics. Never opens audio or records.

        Reads the current two snapshots, then reports reuse_analysis, reanalyze_wav
        or capture for each side/input. external_context={rig_id,revision,settings}
        is the physical rig identity; put task names/dates in job labels, not here.
        Change revision/settings only when the external audible rig changes.
        A cached result is historical audio, not proof of current stream health.
        """
        from podgoai.record.ab_capture import load_di, reamp_preset
        from podgoai.record.optimize import read_sides
        from podgoai.record.measurement_cache import context_token, plan_pair
        try:
            token=context_token(external_token,external_context)
            if not take_ids: raise ValueError('take_ids must not be empty')
            inputs=[load_di(key) for key in take_ids]
            def action(pedal):
                sides=tuple(reamp_preset(x) for x in read_sides(pedal,snapshot_a,snapshot_b))
                rows=[plan_pair(di,rate,take['id'],snapshot_a,snapshot_b,sides,token)
                      for take,di,rate in inputs]
                return {'ok':True,'read_only':True,'audio_opened':False,'inputs':rows,
                        'new_renders':sum(x['new_renders'] for x in rows),
                        'physical_context_mode':'structured' if external_context is not None else 'legacy_exact_token',
                        'warning':None if external_context is not None else 'Reuse requires identical legacy external_token; prefer stable external_context.'}
            return _call(action)
        except (RuntimeError,ValueError,FileNotFoundError) as exc:
            return {'ok':False,'error':str(exc)}

    @server.tool()
    def podgo_prepare_comparison(
        spec: dict,
        apply: bool = True,
        verify: bool = True,
        dry_run: bool = False,
        validation_chain: bool = False,
    ) -> dict:
        """Prepare, diff-apply, and verify an A/B comparison specification in one call.

        Computes the diff against the active preset, applies only needed changes
        (using batch bypass when possible), verifies models, params, bypass
        states, controllers, I/O paths, and A/B allowed differences. Idempotent:
        repeating when already ready performs zero USB writes. When
        validation_chain=True, verifies the real-use chain (e.g. Delay/Reverb)
        defined in spec['validation_chain'].
        """
        from podgoai.record.comparison_spec import prepare_comparison, verify_validation_chain

        try:
            def action(pedal):
                if validation_chain:
                    return verify_validation_chain(pedal, spec, apply=bool(apply and not dry_run))
                return prepare_comparison(
                    pedal,
                    spec,
                    apply=apply,
                    verify=verify,
                    dry_run=dry_run,
                )

            return _call(action, edits=bool(apply and not dry_run))
        except (RuntimeError, ValueError, FileNotFoundError) as exc:
            return {"ok": False, "error": str(exc)}

    @server.tool()
    def podgo_ab_measure(
        take_id: str = "",
        snapshot_a: int = 0,
        snapshot_b: int = 1,
        refresh: bool = False,
        refresh_reason: str = "",
        external_token: str = "",
        external_context: dict | None = None,
        comparison_spec: dict | None = None,
        measurement_mode: str = "legacy",
    ) -> dict:
        """Reamp one DI through two snapshots and return the measurement.

        Does not open the listen window and does not ask for a preference.
        The spectra use the DI's active frames. note is the held-note sustain
        and harmonic ratio, or null when the DI does not hold one pitch.
        tone_b_minus_a.sustain_transfer compares aligned 10 ms output RMS
        windows grouped by off-side level. Its high_low reduction_pct is
        100 * (off gap in dB - on gap in dB) / off gap in dB.
        The high_mid result is separate. A uniform gain gives zero reduction.
        It is not added to shape_distance or RMS. Each side is reused from
        takes/ab/cache when that take and the audible chain match. A bypassed
        block's knobs are not part of the chain, so they do not force a new
        render. The same take and the same enabled knobs also reuse the stored
        sample, so that pair is not recorded again. The sample keeps the take,
        the snapshots, those knobs, active_rms_db, and shape_distance.
        For level matching, consult the server instructions for the standard
        DI input reference and use the reference preset output for live volume.

        suggested_level is one Level on the line through this take's
        (Level, active RMS dB) pairs toward 0.0 dB. Tone is not on that line.
        This call does not turn a knob. Repeated search is podgo_optimize.
        The returned chain lists knobs only for blocks that are on.
        refresh records both sides again. Close the recorder first so it
        is not holding the audio device.
        """
        from podgoai.record.ab_capture import compact_preset, load_di, measure_pair
        from podgoai.record.comparison_spec import parse_comparison_spec
        from podgoai.record.measurement_cache import context_token

        if refresh and not refresh_reason.strip():
            return {'ok':False,'error':'refresh requires an explicit refresh_reason; use cached results by default','audio_opened':False}
        spec_digest_val = None
        if comparison_spec is not None:
            parsed_spec = parse_comparison_spec(comparison_spec)
            spec_digest_val = parsed_spec["spec_digest"]
            snapshot_a = parsed_spec["snapshot_a"]
            snapshot_b = parsed_spec["snapshot_b"]
            if not take_id and parsed_spec["takes"]:
                take_id = parsed_spec["takes"][0]
            if external_context is None and parsed_spec["external_context"] is not None:
                external_context = parsed_spec["external_context"]
        try:
            token=context_token(external_token,external_context)
            take, di, take_rate = load_di(take_id or None)
        except (FileNotFoundError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}

        def action(pedal):
            if comparison_spec is not None:
                from podgoai.record.comparison_spec import prepare_comparison
                prepared=prepare_comparison(pedal,comparison_spec,apply=False,verify=True)
                if not prepared.get('ready'):
                    return {'ok':False,'audio_opened':False,'error':'comparison is not ready','preparation':prepared}
            if measurement_mode == "streaming":
                from podgoai.record.streaming_optimizer import measure_snapshots_streaming
                sres = measure_snapshots_streaming(
                    pedal, di, take_rate, snapshot_a, [snapshot_b], include_visqol=False
                )
                row = (sres.get("results") or {}).get(str(snapshot_b)) or {}
                return {
                    "ok": bool(sres.get("ok")),
                    "measurement_mode": "streaming",
                    "source": {"same_di": True, "clip_id": take["id"]},
                    "snapshot_a": snapshot_a,
                    "snapshot_b": snapshot_b,
                    "tone_b_minus_a": row.get("tone_b_minus_a"),
                    "ab_alignment": row.get("ab_alignment"),
                    "restoration_verified": sres.get("restoration_verified"),
                    "timings": sres.get("timings"),
                }
            measured = measure_pair(
                pedal,
                di,
                take_rate,
                take["id"],
                snapshot_a,
                snapshot_b,
                refresh=refresh,
                external_token=token,
            )
            measured['refresh_reason']=refresh_reason if refresh else None
            if spec_digest_val is not None:
                measured['spec_digest'] = spec_digest_val
            if measured.get("ok"):
                measured["preset_a"] = compact_preset(measured.get("preset_a") or {})
                measured["preset_b"] = compact_preset(measured.get("preset_b") or {})
            return measured

        try:
            return _call(action)
        except (RuntimeError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}

    @server.tool()
    def podgo_ab_measure_streaming(
        take_id: str = "",
        snapshot_a: int = 0,
        snapshots_b: list[int] | None = None,
        include_visqol: bool = False,
        settling_ms: float = 200.0,
        max_seconds: float | None = None,
        delay_spec: dict | None = None,
    ) -> dict:
        """Measure A against multiple snapshots B in a single continuous ASIO stream.

        Switches input_source to USB 3/4 once, opens one 48kHz ASIO stream,
        captures A and all B snapshots without reopening the stream, restores
        snapshot and input_source with readback verification, and skips ViSQOL
        by default during search (set include_visqol=True for final validation).
        """
        from podgoai.record.ab_capture import load_di
        from podgoai.record.streaming_optimizer import measure_snapshots_streaming

        targets_b = snapshots_b if snapshots_b is not None else [1]
        try:
            take, di, take_rate = load_di(take_id or None)
            if max_seconds is not None and max_seconds > 0:
                di = di[: int(round(float(max_seconds) * take_rate))]
        except (FileNotFoundError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}

        def action(pedal):
            res = measure_snapshots_streaming(
                pedal,
                di,
                take_rate,
                snapshot_a,
                targets_b,
                settling_ms=settling_ms,
                include_visqol=include_visqol,
                delay_spec=delay_spec,
            )
            res["take_id"] = take["id"]
            return res

        try:
            return _call(action)
        except (RuntimeError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}

    @server.tool()
    def podgo_optimize(
        takes: str, work_slot: str, snapshot_a: int = 0, snapshot_b: int = 1,
        fixed_gain: float | None = None, external_token: str = "",
        use_short_clips: bool = True, strategy: str | None = None,
        max_parameter_evaluations: int = 12, max_new_b_renders: int = 24,
        max_iterations: int = 12, target: dict | None = None,
        target_confirmed: bool = False,
        external_context: dict | None = None,
        measurement_mode: str = "streaming",
    ) -> dict:
        """Compatibility entry into the durable TC1 queue, not a separate worker.

        Provide a user-selected work_slot and explicit nonempty external condition.
        Confirmed feature intervals are required. Use experiment_start(purpose=calibration) before agreeing ranges.
        Completion/condition passage/listening adoption are separate states.
        """
        if strategy is None:
            strategy = "grid_01" if target is None else "jacobian"
        if target is None:
            target={'level_metric':'attack_common_sustain','tone_metric':'visqol_nsim','active_rms_db':0.,'tolerance_db':.5}
        return experiments.start({'tc':'tc1','takes':[x.strip() for x in takes.split(',') if x.strip()],
            'work_slot':work_slot,
            'snapshot_a':snapshot_a,'snapshot_b':snapshot_b,'fixed_gain':fixed_gain,
            'external_token':external_token,'external_context':external_context,'strategy':strategy,'use_short_clips':use_short_clips,'target':target,
            'target_confirmed':target_confirmed,'save_wip':False,'measurement_mode':measurement_mode,
            'budgets':{'max_parameter_evaluations':max_parameter_evaluations,
                       'max_new_b_renders':max_new_b_renders,'max_iterations':max_iterations}})

    from podgoai.record.experiment_service import ExperimentService
    from podgoai.record.audio_review import inventory, review, require_review

    def experiment_busy(value):
        global _optimize_running
        if value and _optimize_running:
            return False
        _optimize_running = value
        monitor_state.mark_job_busy(bool(value))
        return True

    def remember_live_buffer(original,definition):
        _stash.bind_preset(original['setlist'],original['slot'])
        slot=definition['slot'];name=definition['parameter']
        _stash.remember(f'param:{slot}:{name}',{'kind':'param','slot':slot,'name':name,
                       'value':original['chain'][slot]['params'][name]})
        for index in definition['context_off_slots']:
            _stash.remember(f'bypass:{index}',{'kind':'bypass','slot':index,'enabled':original['chain'][index]['enabled']})

    experiments = ExperimentService(_session, _lock, _job_gate, experiment_busy,
                                    _note_pedal_work, require_review,
                                    wdm_audio_guard=require_review,
                                    output_session=_output_session,
                                    output_session_guard=_output_session_guard,
                                    output_disconnect=_output_disconnect,live_edit_observer=remember_live_buffer,
                                    output_session_state=lambda: {'dirty': _stash.dirty,
                                        'untracked_dirty': _stash.untracked_dirty, 'preset': _stash.preset})
    experiments.recover()

    from podgoai.record.usb_recovery import USBRecovery
    from podgoai.record.takes import takes_dir

    def usb_disconnect():
        # Unlike _drop(), a failed close must not be swallowed during recovery.
        global _pedal
        if _pedal is not None:
            _pedal.close()
            _pedal = None

    def usb_connect(control):
        global _pedal
        from podgoai.record.device_binding import require_control
        _pedal = PodGoControl()
        _pedal.open(bus=control['bus'], address=control['address'])
        require_control({'control': control}, _pedal.device.info)
        return _pedal.status()

    def usb_device_hint():
        from dataclasses import asdict
        info = getattr(getattr(_pedal, 'device', None), 'info', None)
        return asdict(info) if info is not None else _last_control_identity

    def usb_edit_state():
        return {'dirty': _stash.dirty, 'untracked_dirty': _stash.untracked_dirty,
                'revision': _stash.revision, 'preset': _stash.preset,
                'entries': _stash.entries(), 'control': usb_device_hint()}

    usb_recovery = USBRecovery(gate=_job_gate, lock=_lock, set_busy=experiment_busy,
        guard=_output_session_guard, disconnect=usb_disconnect, connect=usb_connect,
        enumerate_devices=list_devices, note_work=_note_pedal_work,
        directory=takes_dir() / 'usb-recovery', edit_state=usb_edit_state, device_hint=usb_device_hint)

    @server.tool()
    def podgo_usb_recover(stage: str = "auto", recovery_id: str = "",
                          bus: int | None = None, address: int | None = None,
                          instance_id: str = "", physical_pair_confirmed: bool = False,
                          approval_token: str = "", approved: bool = False,
                          edits_approval_token: str = "", edits_approved: bool | None = None) -> dict:
        """Recover USB control without a measurement job ID.

        auto: enumerate, close and reopen the exact chosen control once, verify
        readback. Includes a 30s cooldown; no audio or preset write/replay/reset.
        Multiple controls return a question immediately and automatically select
        by current/last verified control and POD Go model after 30s without reply.
        Reply using the same recovery_id plus bus/address; stage=cancel stops it.
        Dirty edits return edits_approval_pending: ask the user and only pass the
        matching edits_approval_token and edits_approved=true after explicit consent.
        Silence NEVER approves edits. Approval preserves stash/buffer (no save/discard),
        applies only to the original known device, and expires on further edits.
        status reads a persisted recovery_id without hardware access.
        restart_device first returns an exact-instance approval token; approved=true
        requires separate explicit user approval of that token/instance plus UAC.
        Never infer administrator approval from a measurement/recovery request.
        """
        return usb_recovery.run(stage=stage, recovery_id=recovery_id,
            bus=bus, address=address, instance_id=instance_id,
            physical_pair_confirmed=physical_pair_confirmed,
            approval_token=approval_token, approved=approved,
            edits_approval_token=edits_approval_token, edits_approved=edits_approved)

    @server.tool()
    def podgo_measure_output(take_ids: list[str] | None = None, external_token: str = "",
                             source_slot: str = "", snapshot: int | None = None,
                             enabled: dict | None = None, work_slot: str = "",
                             preflight: bool = True, device_choice: dict | None = None,
                             job_id: str = "", chain_mode: str = "current", send_db: float | None = None,
                             di_refs: list[dict] | None = None,
                             refresh: bool = False, refresh_reason: str = "") -> dict:
        """One durable output measurement, no A/B snapshots required.

        Pass take_ids or di_refs (preset+ordinal pairs from podgo_list_takes), not both.
        Every DI must carry the measurement User slot tag (source_slot or the active
        preset) or the COMMON tag, which any preset may replay. take_ids may also be
        virtual inputs from podgo_measurement_inputs (<take>@start=,end=,gain= keeps the
        take's tags; signal:<kind>@... is COMMON); they are generated in memory and
        cached by content like any DI. refresh=True records new audio under a job-scoped path and does not
        overwrite shared cache used by prior jobs; refresh_reason is required then.

        measurement.final_output has absolute RMS/peak dBFS. measurement.event_level
        adds output-minus-DI attack dB, common sustain dB and the 63:37 value, with
        per-take alignment evidence (lag, correlation, supporting segments) and the
        valid event count. Unverified alignment leaves those values null with a reason.
        """
        from podgoai.record.takes import resolve_di_refs
        if bool(take_ids) == bool(di_refs):
            raise ValueError("provide take_ids or di_refs, not both")
        resolved = resolve_di_refs(di_refs) if di_refs else list(take_ids or [])
        if not external_token.strip():
            raise ValueError("nonempty external chain context is required")
        definition = {'kind':'measure_output', 'takes':resolved, 'external_token':external_token,
            'enabled':enabled or {}, 'preflight':preflight, 'chain_mode':chain_mode,
            'refresh':refresh, 'refresh_reason':refresh_reason}
        if send_db is not None: definition['send_db'] = send_db
        if source_slot: definition['source_slot'] = source_slot
        if work_slot: definition['work_slot'] = work_slot
        if snapshot is not None: definition['snapshot'] = snapshot
        if device_choice: definition['device_choice'] = device_choice
        return experiments.start(definition, job_id or None)

    @server.tool()
    def podgo_reanalyze_output(job_id: str) -> dict:
        """Re-analyze a finished podgo_measure_output job from its stored audio, offline.

        Opens no USB device and no audio stream, and never replays audio. Recomputes
        timing alignment and the 63:37 attack/common-sustain values (output minus DI)
        for captures made before the current analysis and updates the job's
        measurement. Missing or unverified alignment leaves those values empty with
        the reason. Previous values stay in analysis-update receipts.
        """
        job = experiments.status(job_id)
        if job['definition'].get('kind') != 'measure_output':
            raise ValueError('not a single-output measurement job')
        return experiments.reanalyze_output(job_id)

    @server.tool()
    def podgo_analyze_relation(relation: str, take_id: str = "", channel: str = "tone",
                               job_id: str = "", job_b: str = "", take: str = "",
                               repeat_job: str = "") -> dict:
        """Offline single / input-output / differential A/B features of stored audio.

        Opens no USB device and no audio stream and never records. relation:
        - single: take_id + channel (di|tone), or job_id (+ take) for a capture's
          DI-aligned output: level distribution P10/P50/P90, attack/sustain spectra,
          resonance peaks with persistence.
        - io: take_id (its DI and tone) or job_id (+ take) for replay DI and capture:
          output minus DI levels, segment spectra and transfer function.
        - ab: job_id = A and job_b = B, finished podgo_measure_output jobs with the
          same DI inputs and external chain; take limits to one input. Returns the
          level-matched 1/12-octave delta, null test, attack/sustain delta.
          repeat_job (a second render of A's setting) supplies A/A noise for
          significance.exceeds_repeat_noise only when its capture key equals A's
          and its audio differs (repeat_check); otherwise, or without it, the
          flags are None. Level changes use shared windows (DI active, else A's).
        All three add envelope (rise, overshoot, decay, sustain), spectral
        descriptors, pYIN f0 and H1-H12 harmonics, noise floor/SNR/hum/hiss, and
        resonance peaks related to played notes (fixed_resonance_candidate). io and
        ab with an aligned DI add strength_response (per-note output vs DI level by
        soft/medium/hard third, slope, gain_spread_db; not a static compressor curve)
        and separation (inter-note residual, wet tail). Descriptors, f0 and harmonics
        need the analysis extra and otherwise report librosa_not_installed.
        - repeat: job_id = A and repeat_job, A/A only (same capture key, different audio).
        - signal: job_id of a measurement of test-signal references (signal:...);
          sweep gives octave gain and H2-H5 per input octave, sine THD/THD+N,
          twotone IMD products, burst/impulse decay times and echoes.
        Verified A/A pairs (ab with repeat_job, or repeat) are added once to the
        repeat-noise record read by podgo_repeat_noise.
        Unverified alignment makes the DI-relative sections invalid with a reason,
        never estimated. Results carry features_version and are not tone ratings.
        """
        from podgoai.record.relation_analysis import RelationError, analyze_relation
        try:
            return {"ok": True, "usb_opened": False, "audio_opened": False,
                    **analyze_relation(relation, take_id=take_id, channel=channel, job_id=job_id,
                                       job_b=job_b, take=take, repeat_job=repeat_job)}
        except (RelationError, FileNotFoundError, ValueError) as error:
            return {"ok": False, "error": str(error), "usb_opened": False, "audio_opened": False}

    @server.tool()
    def podgo_measurement_inputs(take_id: str, ladder_db: list[float] | None = None) -> dict:
        """Which analyses a stored DI supports, and virtual inputs generated from it.

        Opens no USB device or audio stream and writes nothing. Returns the DI's
        notes, single notes (monophonic, stable pitch, >= 0.3 s), gaps, quiet runs
        and per-purpose support with the reason when unsupported. Suggests virtual
        input references, usable as take ids in podgo_measure_output: a digital-gain
        ladder (default -18..0 dB in 3 dB steps) of the whole DI and of its longest
        single note, single-note crops, and default test signals. Virtual inputs are
        generated in memory; the take is never changed. Digital gain changes input
        level only, not the tone change of harder picking.
        """
        from podgoai.record.virtual_di import DEFAULT_LADDER_DB, suggest
        try:
            return {"ok": True, "usb_opened": False, "audio_opened": False,
                    **suggest(take_id, tuple(ladder_db) if ladder_db else DEFAULT_LADDER_DB)}
        except (FileNotFoundError, ValueError) as error:
            return {"ok": False, "error": str(error), "usb_opened": False, "audio_opened": False}

    @server.tool()
    def podgo_repeat_noise(take: str = "", input_id: str = "") -> dict:
        """Observed A/A repeat differences accumulated from verified repeat pairs.

        Per octave band and attack/sustain segment: pairs, median, P90 and max of
        |A/A| dB, plus the null residual. Only pairs with the same capture key and
        different audio are recorded (podgo_analyze_relation ab with repeat_job, or
        relation=repeat). Observations, not tuning tolerances. No USB or audio.
        """
        from podgoai.record.repeat_noise import summary
        return {"ok": True, "usb_opened": False, "audio_opened": False, **summary(take, input_id)}

    @server.tool()
    def podgo_tone_profile_plan(pgb_path: str, take_ids: list[str], presets: list[str] | None = None,
                                include_original: bool = False) -> dict:
        """Offline dry run of factory-preset tone profiling from a POD Go backup (.pgb).

        Opens no USB device or audio stream. Parses the backup's Factory setlist into
        amp_cab (Amp+Cab vs DI), effect (ON minus OFF against that preset's Amp+Cab,
        plus the same recording vs DI) and eq_setting (settings only) configurations.
        Settings are what the native buffer carries; unverifiable_backup_fields lists
        backup fields it drops. Wah, Volume and Send/Return are off in every render;
        the input gate stays as stored. Returns counts, the render plan per
        replay input, which measurements already exist in tone_profiles.sqlite3 and a
        playback-time lower bound. presets limits to Factory slot labels (01A...).
        """
        from podgoai.record.tone_profile_job import dry_run
        try:
            return {"ok": True, "usb_opened": False, "audio_opened": False,
                    **dry_run(pgb_path, take_ids, presets, include_original)}
        except (FileNotFoundError, ValueError) as error:
            return {"ok": False, "error": str(error), "usb_opened": False, "audio_opened": False}

    @server.tool()
    def podgo_tone_profile_measure(pgb_path: str, take_ids: list[str], external_token: str,
                                   presets: list[str] | None = None, include_original: bool = False,
                                   preflight: bool = True, device_choice: dict | None = None,
                                   job_id: str = "") -> dict:
        """Durable factory-preset profiling on the POD Go; needs explicit hardware authorization.

        Start only after the user explicitly authorizes this hardware run (pilot of
        a few presets first). Per preset it recalls the Factory slot, sets input
        USB 3/4 (input gate left as stored and recorded), renders the base (Amp+Cab only) and each effect
        variant with scalar bypass writes read back, captures every take, then
        discards by recalling a neighbouring Factory slot (re-recalling the loaded
        slot keeps edits on the pedal) and reading back where it landed.
        Never saves, never uses a WIP slot, refuses save/import/structural commands.
        Returns to the original slot at the end, abort or error and verifies it.
        Analysis into tone_profiles.sqlite3 runs offline after the return. Abort with
        podgo_abort_measurement; continue a paused/blocked job with
        podgo_experiment_control(action=resume). Resume never retries an uncertain
        capture without a valid cached render.
        """
        if not external_token.strip():
            raise ValueError("nonempty external chain context is required")
        definition = {"kind": "tone_profile", "takes": list(take_ids), "external_token": external_token,
                      "pgb_path": pgb_path, "presets": presets or "all", "include_original": include_original,
                      "preflight": preflight}
        if device_choice:
            definition["device_choice"] = device_choice
        return experiments.start(definition, job_id or None)

    @server.tool()
    def podgo_search_tones(mode: str, targets: dict | None = None, tolerances: dict | None = None,
                           weights: dict | None = None, words: list[str] | None = None,
                           inputs: list[str] | None = None, top_k: int = 10, context_config_id: str = "",
                           category: str = "", model: str = "") -> dict:
        """Search measured tone profiles by weighted tolerance distance; offline, read-only.

        mode: base_tone (Amp+Cab vs DI), effect_delta (effect ON minus OFF) or
        full_chain (measured presets and measured Amp+Cab+effect outputs vs DI;
        base+effect estimates over additive features, flagged needs_measurement,
        only for combinations without that measurement). targets: {feature: value} or
        {feature: {value, tolerance?, weight?, direction?}} using the profile features
        (units in the result); direction exact (default for explicit targets),
        at_least or at_most; tolerances/weights per feature. To keep a property
        unchanged, give an exact target of 0 change (effect_delta).
        words: tone words mapped by a hypothesis table to one-sided target changes
        (from the context configuration's measurement, else the pool median); confirm
        the returned vocabulary mapping with the user. inputs: replay take names or ids.
        For block recommendations, use effect_delta for one effect or base_tone
        for a measured Amp+Cab pair. block_settings gives the recorded model and
        knob values per block, with its source position and pre/post Amp placement
        where applicable. Use sources for preset provenance and base_config_id
        for the effect's measured Amp+Cab reference. Amp+Cab evidence applies to
        the pair. full_chain results have no block recommendations.
        Each result has distance, coverage, targets_met_fraction, per-input scores,
        confidence tier, reasons, unmet targets, missing_inputs and context
        differences; match says whether any candidate meets half the target weight
        (otherwise the ranking is only closest-first). Coverage
        is over every requested input (all inputs in the pool when none are given);
        missing features or inputs lower coverage, add a ranking penalty and never
        count as a match. Distances are not tone ratings.
        """
        from podgoai.record.tone_profiles import ProfileStore
        from podgoai.record.tone_search import request
        try:
            with ProfileStore() as store:
                return {"usb_opened": False, "audio_opened": False,
                        **request(store, mode, targets=targets, tolerances=tolerances, weights=weights,
                                  words=words, context_config_id=context_config_id, inputs=inputs,
                                  category=category, model=model, top_k=top_k)}
        except ValueError as error:
            return {"ok": False, "error": str(error), "usb_opened": False, "audio_opened": False}

    @server.tool()
    def podgo_get_tone_profile(config_id: str, include_result: bool = False) -> dict:
        """One measured configuration: its settings, sources, measurements per input and features.

        Offline and read-only. Features carry value, unit, validity and the observed
        repeat error; a missing value stays null. include_result adds the stored
        analysis result of each measurement.
        """
        from podgoai.record.tone_profiles import ProfileStore
        from podgoai.record.tone_search import profile
        try:
            with ProfileStore() as store:
                found = profile(store, config_id, include_result)
            for row in found["measurements"]:
                features = row["features"]
                row["coverage"] = (sum(1 for f in features.values() if f["valid"]) / len(features)
                                   if features else 0.0)
            return {"ok": True, "usb_opened": False, "audio_opened": False, **found}
        except ValueError as error:
            return {"ok": False, "error": str(error), "usb_opened": False, "audio_opened": False}

    @server.tool()
    def podgo_abort_measurement(job_id: str) -> dict:
        """Recover only this measurement's buffer/WIP; never clear another session's edits.

        Waits for a running capture boundary. Original return is attempted before
        WIP cleanup, with independent results. Does not retry a failed audio stream.
        Also stops a tone_profile job: it returns to the original slot and ingests
        finished presets offline.
        """
        job = experiments.status(job_id)
        if job['definition'].get('kind') not in ('measure_output', 'tone_profile'):
            raise ValueError('not a single-output measurement job')
        return experiments.output_control(job_id, 'abort')

    @server.tool()
    def podgo_resume_measurement(job_id: str, retry_audio: bool = False) -> dict:
        """Resume recovery only by default; explicit retry_audio retries unfinished inputs.

        retry_audio requires a user's fresh request to retry audio, verified original
        return/WIP cleanup and the audio guard. Completed input results and the strict
        cumulative attempt budget survive. Never infer permission from enumeration.
        """
        if retry_audio:
            return experiments.retry_output_measurement(job_id)
        return experiments.output_control(job_id, 'resume')

    @server.tool()
    def podgo_measurement_recover(job_id: str, stage: str, instance_id: str = "",
                                  physical_pair_confirmed: bool = False,
                                  approval_token: str = "", approved: bool = False) -> dict:
        """Recover in stages: release_audio, refresh_inventory, reopen_control, restart_device.

        No stage opens audio. Windows restart first returns approval_pending for
        one confirmed exact USB instance. Only a separately approved token attempts
        elevation; UAC/timeout remain explicit and never trigger automatic retry.
        approved=true requires the user's explicit approval of that exact instance/token;
        normal measurement authorization is not administrator restart approval.
        """
        from podgoai.record.output_recovery import recover
        return recover(experiments, job_id, stage, instance_id=instance_id,
            physical_pair_confirmed=physical_pair_confirmed,
            approval_token=approval_token, approved=approved)

    @server.tool()
    def podgo_device_pairs(audio_route: str = "wdm-ks") -> dict:
        """Read control/audio inventory without opening a stream; names are not serial ids.

        Multiple candidates require explicit bus/address/input/output selection with
        the current inventory_id and physical_pair_confirmed=true. Never select first.
        """
        from podgoai.record.device_binding import inventory
        return inventory(audio_route)

    @server.tool()
    def podgo_audio_experiment_consent(confirmed_ready: bool, notes: str) -> dict:
        """Record explicit user's readiness and permission to run experiments, not driver safety."""
        from podgoai.record.audio_review import confirm_experiment_consent
        return confirm_experiment_consent(confirmed_ready, notes)

    @server.tool()
    def podgo_audio_recovery_guide() -> dict:
        """Recovery steps for -9996; no settings change or audio retry by itself."""
        from podgoai.record.audio_review import recovery_guide
        return recovery_guide()

    @server.tool()
    def podgo_audio_default_output(action: str = "status", device_id: str = "") -> dict:
        """Windows default playback device via Core Audio (endpoint IDs); never opens audio.

        status lists active outputs with their Windows endpoint IDs and the default per
        role (console, multimedia, communications). move_off_podgo points only the roles
        that are POD Go at another active output (device_id, or the single/previously
        chosen candidate; several candidates return selection_required) and verifies
        by readback. restore puts back the recorded previous defaults. Use it when a
        POD Go WDM-KS stream fails with -9996 Invalid device. It does not retry the
        measurement; retry only on the user's request.
        """
        from podgoai.record import default_output
        if action == "status":
            return default_output.status()
        if action == "move_off_podgo":
            return default_output.move_off_podgo(device_id)
        if action == "restore":
            return default_output.restore()
        raise ValueError("action must be status, move_off_podgo or restore")

    @server.tool()
    def podgo_audio_audit() -> dict:
        """Read Windows driver versions and dump filenames; never opens audio.

        review_status says whether the recorded audio review is valid, expired,
        void because the driver changed (with driver_changes), unreadable, or
        missing, without failing the audit.
        """
        report=inventory()
        from podgoai.record.audio_review import review_status
        report['review_status']=review_status(report)
        from podgoai.record.audio_sessions import inspect_sessions
        try: report['playback_sessions']=inspect_sessions()
        except Exception as exc: report['playback_sessions']={'query_complete':False,'error':str(exc)}
        from podgoai.record.devices import list_input_devices,list_output_devices,find_podgo_input,find_podgo_output
        try:
            inputs=[d for d in list_input_devices() if 'podgo' in d['name'].lower().replace(' ','')]
            outputs=[d for d in list_output_devices() if 'podgo' in d['name'].lower().replace(' ','')]
            report['audio_endpoints']={'inputs':inputs,'outputs':outputs,
                'selected_input':find_podgo_input(inputs),'selected_output':find_podgo_output(outputs),
                'stream_opened':False,'default_rates_are_not_active_clock':True}
        except Exception as exc:
            report['endpoint_query_error']=str(exc)
        return report

    @server.tool()
    def podgo_route_check_confirmation(confirmed_48k: bool, apps_closed: bool, notes: str) -> dict:
        """Record current user rate/apps confirmation for a 2s route-only diagnostic.

        Does not certify the driver or resolve the BSOD cause. Cannot authorize
        calibration/optimization; expires in 15 minutes or on driver change.
        """
        from podgoai.record.audio_review import confirm_route_check
        return confirm_route_check(inventory(),confirmed_48k,apps_closed,notes)

    @server.tool()
    def podgo_audio_review(confirmed_48k: bool, driver_path_reviewed: bool,
                           dump_reviewed: bool, notes: str) -> dict:
        """Record explicit human review. Never infer these flags from a 48k request.

        Confirm Windows and Line 6 24-bit/48k and review the previous crash/driver
        route before approving. This is an attestation, not proof of driver safety.
        """
        return review(inventory(), confirmed_48k=confirmed_48k,
                      driver_path_reviewed=driver_path_reviewed,
                      dump_reviewed=dump_reviewed, notes=notes)

    @server.tool()
    def podgo_live_level_tune(take_ids: list[str],source_slot: str,source_name: str,slot: int,
                              direct_source: bool=False,low: float=0.,high: float=1.,
                              max_seconds: int=60,max_updates: int=12,tolerance_lu: float=.25,
                              context_off_slots: list[int] | None=None,tolerance_db: float | None=None) -> dict:
        """One continuous duplex stream; direct edit-buffer Level pilot, never saves/clones.

        Requires explicit direct_source authorization. Reads symbol/index from the real
        model; uses bounded online attack/common-sustain dB feedback with a single USB owner and parallel audio
        callback/analysis. Context-off slots must be Delay/Reverb. Playback runs while
        parameters change; final fixed-value loop uses event level; BS1770/ViSQOL are diagnostics.
        tolerance_db is dB; tolerance_lu is the deprecated compatibility alias. Failure restores
        the controlled value and input/bypass; requested context-off remains off.
        A restart resumes recovery only, never audio. Tone ESC is not implemented here.
        Returns job_id immediately; use experiment status/events/cancel. Keep physical
        controls untouched. Saving requires separate user approval.
        """
        return experiments.start({'kind':'live_tune','takes':take_ids,'source_slot':source_slot,
            'source_name':source_name,'slot':slot,'parameter':'Level','direct_source':direct_source,
            'bounds':[low,high],'max_seconds':max_seconds,'max_updates':max_updates,
            'tolerance_lu':tolerance_lu,'tolerance_db':tolerance_lu if tolerance_db is None else tolerance_db,
            'context_off_slots':context_off_slots or []})

    @server.tool()
    def podgo_experiment_start(definition: dict, job_id: str = "") -> dict:
        """Start/resume a durable job, return immediately.

        Generic tone job: {kind:'tone_job', job:{target:{preset,snapshot}, purpose:
        setting_change|preset_output|guitar_operation, allowed_changes:[{slot,
        expected_model,param,range}|{slot,kind:'bypass'}], inputs:[{take_id|ref:{preset,di},
        side?}], scope:{wip_use,save_scope,save_original}}, changes:[{slot,param,value}],
        external_context}. Stages: prepare, capture_a, adjust, capture_b, listen,
        finalize_apply, finalize_verify, restore, cleanup. Unknown parameters are
        refused at intake; a different active model stops with model_mismatch.
        Only setting_change replays one DI on both sides. refresh=["a"] records only A.

        Legacy definition specifies tc, immutable takes, external_context={rig_id,revision,
        settings} (preferred) or stable legacy external_token, work_slot,
        target, candidates/slot for tc2/tc3, input_db and explicit save_wip.
        For level matching, use a reference and target the user supplied for
        the current task.
        Iterations run in code. Never set save_wip without scoped user authorization.
        Use podgo_measurement_plan first. Labels/notes/dates are not physical context.
        Equivalent pending requests return the existing job. grid_01 supports short
        montage exploration followed by full-input validation (use_short_clips=true).
        Cached health measurements do not establish fresh stream health.
        """
        return experiments.start(definition,job_id or None)

    @server.tool()
    def podgo_experiment_status(job_id: str, detail: str = "summary") -> dict:
        """Compact progress/results without USB; detail='full' includes raw diagnostics.

        Prefer completion events over per-take polling. Summary retains per-file
        validity/level/clipping, constraints and adoption/save/cleanup evidence.
        """
        if detail not in ('summary', 'full'):
            raise ValueError("detail must be summary or full")
        result = experiments.status(job_id)
        from podgoai.record.status_summary import status_response
        return status_response(result, detail)

    @server.tool()
    def podgo_experiment_control(job_id: str, action: str) -> dict:
        """pause/cancel at a task boundary, or resume the same durable job id."""
        return experiments.control(job_id,action)

    @server.tool()
    def podgo_experiment_listening_choice(job_id: str, preference: str, notes: str = "",
                                         accept_measurement_exceptions: bool = False) -> dict:
        """Record explicit user A/B/neither choice, separate from conditions passing.

        tone_job: preference keep_a|adopt_b|hold_both (or a|b|neither). Only adopt_b
        with scope save_scope=target and save_original saves the target; other
        choices continue to original return and WIP reset.

        Other jobs record the listening decision only.
        accept_measurement_exceptions requires explicit user acceptance notes and
        complete valid unclipped measurements. Numeric failures remain recorded. Never infer a user choice from metrics.
        """
        return experiments.listening_choice(job_id,preference,notes,accept_measurement_exceptions)

    @server.tool()
    def podgo_experiment_permission(job_id: str, action: str, target: str, fingerprint: str,
                                    approved: bool) -> dict:
        """Answer a tone job's awaiting_permission request; ask the user first.

        The request (status permissions[]) names stage, blocked_action, target preset,
        current_fingerprint and preserved backups/captures. The answer binds only to
        this job, action, target and fingerprint: consent for another preset never
        releases this one. If the buffer changed since the request, the job asks
        again. approved=false cancels before any write. The job never saves the original,
        clears session history or calls restore_session to unblock itself.
        """
        return experiments.permission(job_id, action, target, fingerprint, approved)

    @server.tool()
    def podgo_experiment_external_denial(job_id: str, stage: str, source: str, reason: str) -> dict:
        """Record an automatic denial seen by the client/runtime (e.g. a refused tool approval).

        Stored as a job event only; the job state is unchanged. Returns the last
        confirmed stage and current state.
        """
        return experiments.external_denial(job_id, stage, source, reason)

    @server.tool()
    def podgo_experiment_reconcile_save(job_id: str, receipt_id: str,
                                       confirmed_saved: bool, evidence: str) -> dict:
        """Resolve a pending save ONLY after stored-slot verification.

        Do not infer a saved preset from the current edit buffer. Record explicit
        verification evidence; then resume the same job. Never auto-confirm.
        """
        return experiments.reconcile_save(job_id,receipt_id,confirmed_saved,evidence)

    @server.tool()
    def podgo_experiment_events(after: int = 0) -> list[dict]:
        """Read durable completion/error/listening events; native desktop also notifies."""
        return experiments.events(after)

    @server.tool()
    def podgo_optimize_status(job_id: str) -> dict:
        """Read one optimization job. Does not claim USB."""
        try:
            return experiments.status(job_id)
        except KeyError:
            return read_optimize_status(job_id)

    log.info("PodgoAI MCP listening at %s (monitor %s)", mcp_url(), MONITOR_PATH)
    _run_mcp_with_monitor(server)


_monitor_refresh_guard = threading.Lock()


def _schedule_monitor_refresh() -> None:
    """Read the pedal off the poll thread. One refresh at a time."""
    if not _monitor_refresh_guard.acquire(blocking=False):
        return

    def run() -> None:
        try:
            monitor_state.note_refresh_attempt()
            result = _call(lambda pedal: pedal.status(), tool="podgo_status")
            if isinstance(result, dict) and result.get("ok") is not False and "chain" in result:
                return
            reason = result.get("error") if isinstance(result, dict) else "refresh failed"
            monitor_state.mark_refresh_failed(str(reason) if reason else "refresh failed")
        except Exception as exc:
            log.exception("monitor soft refresh failed")
            monitor_state.mark_refresh_failed(str(exc))
        finally:
            _monitor_refresh_guard.release()

    threading.Thread(target=run, name="podgo-monitor-refresh", daemon=True).start()


def _last_usb_result() -> dict | None:
    """Latest observed control result without touching USB."""
    if _pedal is not None and _pedal.connected:
        return {"connected": True}
    state = monitor_state.snapshot()
    error = state.get("last_refresh_error")
    if error:
        return {"connected": False, "error": error}
    if state.get("device", {}).get("connected"):
        return {"connected": True}
    return None


def _monitor_payload(*, allow_refresh: bool) -> dict:
    """JSON for GET /monitor/state and podgo_monitor_state.

    The poll returns the cache immediately. USB refresh runs in the background
    so a slow pedal read cannot time out the window into Disconnected.
    """
    monitor_state.mark_job_busy(_optimize_running)
    monitor_state.set_stash_dirty(_stash.dirty)
    if (
        allow_refresh
        and not _optimize_running
        and monitor_state.should_soft_refresh()
    ):
        _schedule_monitor_refresh()
    payload = monitor_state.snapshot()
    if _optimize_running:
        payload["persistence"] = {
            **payload.get("persistence", {}),
            "freshness": payload.get("persistence", {}).get("freshness") or "cached",
        }
        payload["job_busy"] = True
    return payload


class HostOriginGuard:
    """Apply the MCP Host/Origin check to every HTTP route on this server."""

    def __init__(self, app, settings):
        from mcp.server.transport_security import TransportSecurityMiddleware
        self.app = app
        self.gate = TransportSecurityMiddleware(settings)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        from starlette.requests import Request
        request = Request(scope, receive)
        denied = await self.gate.validate_request(request, is_post=False)
        if denied is not None:
            await denied(scope, receive, send)
            return
        await self.app(scope, receive, send)


def build_http_app(server):
    """MCP, Monitor, and preflight routes with one Host/Origin check."""
    from starlette.requests import Request
    from starlette.responses import JSONResponse

    async def monitor_endpoint(_request: Request):
        return JSONResponse(_monitor_payload(allow_refresh=True))

    async def preflight_endpoint(_request: Request) -> JSONResponse:
        from starlette.concurrency import run_in_threadpool
        from podgoai import preflight
        return JSONResponse(await run_in_threadpool(preflight.run, _last_usb_result()))

    app = server.streamable_http_app(
        streamable_http_path=MCP_PATH,
        transport_security=http_security(),
        host=HOST,
    )
    app.add_route(MONITOR_PATH, monitor_endpoint, methods=["GET"])
    app.add_route(PREFLIGHT_PATH, preflight_endpoint, methods=["GET"])
    return HostOriginGuard(app, http_security())


def _run_mcp_with_monitor(server) -> None:
    """Serve MCP at /mcp and MonitorState at /monitor/state on the same port."""
    import anyio
    import uvicorn

    async def serve() -> None:
        app = build_http_app(server)
        config = uvicorn.Config(app, host=HOST, port=PORT, log_level="info")
        await uvicorn.Server(config).serve()

    anyio.run(serve)


if __name__ == "__main__":
    main()
