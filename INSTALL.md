# Install PodgoAI for an AI coding agent

This is a **contract for a coding agent** (or a human) to install and verify
PodgoAI on the user's Windows PC. There is no separate installer product.

## Before you install: local data

The source does not include device data, and the project provides no way to
obtain or generate it. Many features need files you supply yourself in
`%LOCALAPPDATA%\PodgoAI\device-data`, or in a directory set with
`PODGOAI_DEVICE_DATA`. The full list is in the
[README](docs/local-device-data.md).

- `models.json`: model and parameter names beyond 16 built-in models, model
  search, `.pgp` export, backup and import, and experiment jobs.
- `dsp_load.json`: required, with `models.json`, to add or replace a model.
- `controls.json`: tempo-sync note divisions and control labels.
- `based_on.json`: optional real-gear names.
- `New Preset.pgp`: required, with `models.json`, to reset a WIP slot, restore
  Amp/Cab, and run jobs that create their own WIP. Its SHA-256 must be
  `21ec121da41a1ac94772494ec303b9b341e9882fb6fe1bc1b253bf7b83e55556`.

Recorded inputs live in `takes.json` and `<take-id>.wav` under
`%LOCALAPPDATA%\PodgoAI\takes`, or in a directory set with `PODGOAI_TAKES`.
Tests that need omitted data are skipped. Offline tests do not establish live
hardware behavior.

## Supported environment

| Item | Requirement |
|---|---|
| OS | **Windows 10/11**. Monitor and recorder need the Qt UI extra. |
| Python | **3.10+** |
| Hardware | Line 6 POD Go on USB; close **POD Go Edit** and other vendor-USB clients |
| Firmware | None certified for this source. Earlier development records cover limited checks on **v2.00** and **v2.01**; see [firmware evidence](docs/feature-status.md#firmware-evidence). |
| Network | MCP binds **127.0.0.1 only** — do not expose to the LAN. `/mcp`, `/monitor/state`, and `/monitor/preflight` reject a foreign Host or Origin. |

## Steps (execute in order)

### 1. Create a venv

From the root of your checkout:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev,ui]"
```

Headless MCP-only (no Monitor/recorder GUI):

```powershell
pip install -e ".[dev]"
```

### 2. Start the single MCP server

```powershell
python -m podgoai
```

- Endpoint: `http://127.0.0.1:8765/mcp`
- Monitor JSON: `http://127.0.0.1:8765/monitor/state`
- Log: `%LOCALAPPDATA%\PodgoAI\mcp.log`
- A second `python -m podgoai` must exit (single-instance mutex).
- Do **not** start another USB client (including POD Go Edit) while MCP owns the pedal.

On Windows, starting the server creates a per-user Startup shortcut named
`PodgoAI MCP.lnk` when it is missing and the environment provides
`Scripts\pythonw.exe`. The shortcut launches the server at Windows sign-in.
Existing shortcuts are reused. If the server is already running, register the
client URL without launching another process.

### 3. Register the MCP client

Point Cursor / other MCP clients at:

```text
http://127.0.0.1:8765/mcp
```

Use HTTP/streamable MCP transport to that URL. Do **not** configure a command
that spawns another `python -m podgoai`.

Configure the client using its normal per-tool confirmation settings. Do not
disable approvals broadly. The server does not ask the user before saving a
preset, so client-side confirmation is the safeguard. Device restart needs
separate, explicit authorization.

### 4. Verify connection (read-only)

Call, in order:

1. `podgo_list_devices` — if `connected` is false, plug in the POD Go / close Edit.
2. `podgo_status` — expect firmware, preset name, and `chain`. Without
   `models.json`, most blocks have no model name.
3. Optional: `GET http://127.0.0.1:8765/monitor/state` — JSON with `revision` / `chain`.

Offline without a pedal: tools should return a clear disconnected / error payload,
not hang forever.

After restarting the MCP server to install code or expose changed tools, reconnect
the MCP client and refresh its tool list. Do not start a second server; a stale
client session may need reinitialization. See
[USB recovery and troubleshooting](docs/usb-connection-recovery.md) for the
connection checklist and recovery limits.

### 5. Monitor GUI (edit-state window)

With the `ui` extra, MCP auto-starts Monitor after it claims the single-instance lock
(`pythonw -m podgoai.monitor`). Monitor never opens USB. If MCP is down it shows
disconnected/stale. Auto-start failure does not stop MCP.

Manual launch (same single-instance lock — only one window). MCP must already be running. This window never opens USB:

```powershell
.venv\Scripts\pythonw.exe -m podgoai.monitor
# or: podgo-monitor
```

If the window does not appear, check `%LOCALAPPDATA%\PodgoAI\monitor.log`. `QT_QPA_PLATFORM=offscreen` (used for tests) hides the window; start the command above from a normal PowerShell window. Set `PODGOAI_NO_MONITOR=1` to skip auto-start.

## Operating guidance for the agent

These are rules for the agent to follow. Except where noted, the server does
not enforce them.

- **Read first.** Use `podgo_status` before edits; describe the chain to the user.
- **Do not save unless the user explicitly asks** for that save.
  `podgo_save_preset` has no consent check and writes immediately. Other tools
  can also save; see [save consent](docs/write-state-model.md#save-consent).
- Prefer a `WIP <source label> <test>` User slot (16 bytes at most) for experiments; never overwrite the
  user's target preset without authorization.
- Before structural chain writes: `podgo_backup_preset`. If the catalog is
  missing, this fails; use `podgo_export_pgp` with `raw=true` for a native copy.
- Never set model field 23 true. Experimental or direct-device utilities are not
  part of the supported installation workflow.
- One MCP server owns USB; idle release is normal — the next pedal tool reopens it.
- Device restart / UAC flows require separate explicit approval tokens, which
  the server checks.

## Docs map

| Topic | Doc |
|---|---|
| Monitor roles / schema | [docs/monitor-architecture.md](docs/monitor-architecture.md) |
| Monitor UI | [docs/monitor-ui-spec.md](docs/monitor-ui-spec.md) |
| Write / save meanings | [docs/write-state-model.md](docs/write-state-model.md) |
| Feature status | [docs/feature-status.md](docs/feature-status.md) |
| MCP tool catalog | [docs/mcp-tools.md](docs/mcp-tools.md) |
| Session behavior | [docs/mcp-session.md](docs/mcp-session.md) |
| USB recovery / troubleshooting | [docs/usb-connection-recovery.md](docs/usb-connection-recovery.md) |

## Unofficial disclaimer

Not affiliated with Yamaha Guitar Group / Line 6. Use at your own risk.
Back up presets before write experiments.
