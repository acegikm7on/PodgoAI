# Independent USB control recovery

`podgo_usb_recover()` works before a measurement job exists. The default `auto`
stage enumerates control interfaces, chooses the sole candidate or an explicit
bus/address, closes the stale server connection, opens that exact interface
once, checks its identity, and verifies readback. It does not require an audio
endpoint or a measurement job ID. It never replays a preset command, clears the
session stash, opens an audio stream or starts/resumes a measurement.

`podgo_status(auto_recover=true)` invokes the same bounded recovery after a
transport failure. Set `auto_recover=false` for diagnostics without reconnect.
A failed soft reconnect suppresses further automatic status attempts for 30
seconds. There is one new control-open attempt per recovery request; existing
transport handshake internals retain their own bounded retry policy. This is
not a promise that physically disconnected or faulty devices can be recovered.

The shared server job gate/device lock prevents overlap with other work.
Registered job-owned audio resources block independent recovery; recover the
owning measurement instead. Unsaved edits require explicit scoped approval as
described below. Multiple controls enter a 30-second question/selection flow. No drivers, USB hubs or unrelated apps are reset.

Every operation returns a recovery_id and persists its result atomically under
`%LOCALAPPDATA%/PodgoAI/takes/usb-recovery/` (or PODGOAI_TAKES override).
`stage=status` reads that result without touching hardware. Control verification,
stream verification, signal reception and measurement resumption are separate.

If soft reconnect fails, `stage=restart_device` with that recovery_id, one exact
Line 6 USB parent instance ID and physical_pair_confirmed=true creates a
separately scoped approval token. It does not restart anything yet. Only a
subsequent call with the matching token and approved=true, after explicit user
approval of that exact instance/token, requests Windows UAC. Ordinary
measurement or automatic recovery authorization is insufficient. The token
expires in 15 minutes and is written as executing before restart. A timeout or
crash remains uncertain and is not automatically repeated. Device presence
following a restart is not proof of working control/audio; select anew and
verify before continuing. There is no automatic elevated restart or power cycle.

Validation uses fake USB interfaces, fake clocks and mocked Windows operations;
physical disconnect/reconnect, UAC and real audio require separate hardware
validation. The server needs a normal restart to expose a newly registered MCP
tool; do not restart it while unrelated unsaved edits or jobs are active.


## Operator connection checklist

1. Keep one MCP server at `http://127.0.0.1:8765/mcp`. If it is
   already running, do not launch a second server or a standalone
   PodgoAI USB client. Check the existing server before restarting it.
2. Keep the POD Go powered and connected. Close POD Go Edit and any other
   application that may own the Line 6 USB interface. If Windows detects the
   pedal but PodgoAI cannot claim it, check Device Manager's POD Go interface
   (`MI_00`) uses WinUSB; do not change unrelated interfaces or drivers.
3. Call `podgo_list_devices` to inspect enumeration, then `podgo_status`.
   Device enumeration does not claim USB; status may perform one bounded soft
   reconnect after a transport failure. A first handshake timeout followed by
   a successful retry is not the same as a final connection failure.
4. If status still reports a transport failure, use `podgo_usb_recover` once
   and follow its returned stage/recovery_id. Honor device-selection and
   unsaved-edit approval prompts. Avoid rapid repeated status/recovery calls;
   never resend a write just because its acknowledgement timed out.
5. If the server itself was restarted, reconnect/reinitialize the MCP client
   and refresh its tool list. A stale client session can report `Session not
   found`; reconnect the client rather than starting another server. If a
   tool call was in flight at restart, inspect device/job state before deciding
   whether to repeat it.

An empty device list points first to physical connection, Windows enumeration,
or device power; a listed device with a failed claim points to competing USB
ownership, interface access, or driver configuration; a claimed device with
timeouts points to a transport/session response problem that should be
diagnosed from the server log at `%LOCALAPPDATA%\PodgoAI\mcp.log`.
Audio-device/ASIO routing is a separate layer: successful pedal USB control
does not validate audio streaming or signal reception.

## Offline diagnostics

Run `python -m podgoai.diagnose --since <incident-timestamp>` to inspect the
local log and experiment timings without opening USB or audio. The optional
`--log` and `--database` arguments select input files. A timing receipt is not
proof that the job succeeded. Retain diagnostic files locally.

## Device selection with an authorized timeout fallback

When several USB controls are present, auto returns selection_pending with the
recovery_id, candidate descriptors, a selection prompt and a 30-second deadline.
The MCP client must present the question immediately. The server schedules a
nonblocking daemon timer; no further client polling is needed while the server
remains running. Reply with the same recovery_id plus bus/address to select;
stage=cancel cancels a pending choice. An explicit invalid choice never silently
falls back. Cancellation/selection is checked under the shared job gate/lock.
An active device job still takes precedence; a busy deferred operation can be
resumed with its recovery_id rather than interrupting that job.

Without an answer by the deadline, rank the current control first, the last
verified control next, then a known POD Go model/name. Equal scores use stable
bus/address order. Record score, reasons, chosen descriptors and the fact that
physical identity is not proven. This is a fixed heuristic, not a
claim of measured probability. A changed inventory starts a new question window.
Selection applies to USB control recovery; it does not assert that an audio
endpoint is physically paired, approve preset writes or resume a measurement.
A server restart ends in-memory timers; the persisted recovery_id can be resumed.

## Continue despite unsaved edits, with explicit consent

When known MCP edits are dirty, return edits_approval_pending, a question and a
15-minute edits_approval.token. The client asks the user before sending the same
recovery_id, edits_approval_token and edits_approved=true. A false answer stops
continuation; silence never approves. An explicit later approval can change a
previous refusal. Further edits, including a second change to the same knob,
advance the stash revision and invalidate earlier approval. Approval is scoped
to that recovery operation, stage and original known control; it is not authority
to switch the dirty session to a different device, save or discard anything.

Soft reconnect retains the session restore history. The returned
session_history_retained flag refers to software bookkeeping;
edit_buffer_preservation_verified remains false unless independently verified.
Windows restart requires a new edit-risk approval for that stage as well as its
separate administrator token/UAC; the physical edit buffer may be invalidated.
These approvals never bypass protection for unrelated running jobs/audio handles.
