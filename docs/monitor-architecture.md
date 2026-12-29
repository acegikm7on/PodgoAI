# PodgoAI Monitor architecture

**Status:** Current  
**Related:** [write-state-model.md](write-state-model.md), [monitor-ui-spec.md](monitor-ui-spec.md), [INSTALL.md](../INSTALL.md)

## Role split

| Actor | Responsibility |
|---|---|
| AI Agent | Intent, tone discussion, MCP tool calls |
| MCP server | Sole USB/MIDI owner, writes, jobs, **MonitorState cache** |
| Monitor GUI | Read-only visualization; never opens `PodGo()` / vendor USB. `/monitor/state` uses the same Host and Origin check as `/mcp`. |
| User | Commands the agent; watches the Monitor |

```mermaid
flowchart LR
  User --> Agent
  Agent -->|tools| MCP
  MCP -->|USB| Pedal
  MCP -->|GET_/monitor/state| Mon
  User -->|observe| Mon
```

## State ownership

| Field | Owner | Meaning |
|---|---|---|
| `selected_slot` | **Monitor GUI only** | Block the user clicked to inspect |
| `editing_slot` | MCP `focus` | Last block successfully written by an agent tool |
| `editing_params` | MCP `focus` | Recent param names on that block |
| `chain[].params` | MCP cache | Full per-block parameters for **any** slot the GUI may select |

The MCP cache must **not** store `selected_slot` / `inspector_slot`. The Inspector reads
`chain[selected_slot].params` (or empty if unknown).

## Why a cache

[write-state-model.md](write-state-model.md): there is no durable pedal mirror after idle USB
release. MonitorState is a **short-lived process cache**, not absolute device truth.

## MonitorState schema

| Field | Meaning |
|---|---|
| `ok` | Payload usable |
| `revision` | Monotonic cache revision (any update) |
| `updated_at` | Unix seconds |
| `device` | `{connected, identity}` |
| `preset` | setlist / slot / name / snapshot |
| `chain` | Blocks including **all** `params` maps |
| `focus` | `{editing_slot, editing_params[]}` only |
| `changes` | Ordered change **events** (see below); max 20 |
| `persistence` | See persistence section |
| `agent_action` | Last tool name / note |
| `job_busy` | Optimize/experiment holds the gate |

### Change event contract

Emitted **only** when a write succeeded and the new value is confirmed (tool `ok`
and readback/`value` present). `from` is the value in the cache **immediately
before** the write (or omitted if unknown — then GUI must not HP-animate).

```json
{
  "revision": 42,
  "slot": 5,
  "param": "Mix",
  "from": 0.32,
  "to": 0.24,
  "timestamp": 1795250000.0,
  "source": "mcp"
}
```

| Rule | Behavior |
|---|---|
| Failed / rejected write | No event |
| Initial status hydrate | Updates `chain`; **no** change events |
| Same event `revision` polled again | GUI must **not** restart animation |
| Soft refresh / status read | No synthetic change events |

### Persistence (align with write-state-model)

MonitorState is the GUI’s data feed; it is **not** proof of flash storage.

| UI badge | Condition |
|---|---|
| **Cached** | Values from MCP memory; not just confirmed against the pedal |
| **Device applied** | Last write/readback verified (`persistence.device_applied`) |
| **Dirty** | Session stash has unsaved edit-buffer edits (`stash_dirty`) |
| **Saved** | Only when stored-slot verification evidence exists (`storage_verified`) — **never** from a bare save ACK |
| **Stale** | USB released, disconnect, or freshness check failed |

A successful `podgo_set_param` → Device applied + Dirty, **not** Saved.
`podgo_save_preset` ACK alone does not set Saved; set `storage_verified` only after
away/back or reconcile evidence ([write-state-model.md](write-state-model.md)).

`persistence.freshness`: `device_applied` | `cached` | `stale` | `unknown`.

## Endpoints

| Path | Role |
|---|---|
| `http://127.0.0.1:8765/mcp` | MCP tools |
| `http://127.0.0.1:8765/monitor/state` | JSON for Monitor poller |
| `http://127.0.0.1:8765/monitor/preflight` | Local setup checklist for the **Setup check** dialog; read-only, never opens USB |
| `podgo_monitor_state` | Same payload via MCP |

Poll **250–500 ms**. Soft USB refresh throttled (≥2 s, doubling per consecutive failure up to 60 s until a status read succeeds), skipped while `job_busy`.

## Entry points

| Command | Role |
|---|---|
| `python -m podgoai` | MCP server |
| `podgo-monitor` | Read-only GUI (`ui` extra) |
