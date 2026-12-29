# Write state model

**Status:** Current  
**Code:** `tone/` facade, `pedal/device.py` write channel, `tone/stash.py`  
**Related:** [feature-status.md](feature-status.md), [mcp-session.md](mcp-session.md),
[amp-cab-write-safety.md](amp-cab-write-safety.md),
[monitor-architecture.md](monitor-architecture.md) (Monitor badges map here)

This document defines what a successful MCP/CLI write means. It does not add
new recovery engines. Invented state layers that do not exist in code are omitted.

## 1. States that exist in this tree

| State | Where | Persists across process restart? |
|---|---|---|
| Stored preset slot | Pedal flash for a setlist×slot | Yes |
| Edit buffer | Pedal RAM for the active preset | Lost on power-off / often on recall away |
| Session stash | MCP process memory (`SessionStash`) | No (cleared on server restart) |
| Snapshot clipboard | MCP process (copy/paste snapshot) | No |
| Durable job rows | SQLite under takes/experiments | Yes (job subsystem) |
| Local `.pgp` / backup files | Filesystem paths returned by tools | Yes |

There is no separate long-lived “MCP mirror of the whole pedal” that survives
idle USB release. After idle disconnect, the next pedal tool reopens USB and
reads the device again.

## 2. Write units

| Unit | Typical tools | Pedal effect |
|---|---|---|
| Scalar param | `podgo_set_param`, `podgo_set_params_many` | Edit buffer (opcode 30 family) |
| Bypass | `podgo_set_bypass`, `podgo_set_bypass_many` | Edit buffer |
| Controller / bypass assign | `podgo_assign_controller`, `podgo_assign_bypass` | Edit buffer (opcodes 37/65/66/…) |
| Snapshot select | `podgo_set_snapshot` | Active snapshot + buffer refresh |
| Snapshot meta / copy-paste | rename/color/copy/paste tools | Edit buffer unless saved |
| Structural chain | `podgo_set_model`, `podgo_move_block`, `podgo_clear_slot`, import | Chain blob / model ops; higher risk. Some of these save (see below) |
| Global EQ / tempo / gate / input | matching tools | Device globals or input block |
| Save | `podgo_save_preset` | Writes edit buffer into a slot |
| Session restore | `podgo_restore_session` | Replays stashed scalars/bypass/gate/input only |

## 3. Request flow (actual pattern)

Most headless writes follow:

1. Validate arguments and resolve slot/param indices (`tone/common.py`).
2. Optionally record first values in **session stash** (not a full preset backup).
3. Send vendor write on the **write channel**.
4. **Read back** the active preset or field and compare when the facade requires it.
5. Return JSON with `ok` and verified fields, or raise/`ok: false` on mismatch.

Batch tools (`set_params_many`, `set_bypass_many`) take one initial read, stop
after the first rejected/uncertain write, and finish with a single readback.

Structural / full-chain paths must be preceded by `podgo_backup_preset` when
the session contract requires it. Model field **23** must never be written true
(can empty the chain).

## 4. Consistency and durability

| Event | Meaning |
|---|---|
| Tool returns success after readback | Edit buffer matched the sent value **at readback time** |
| Save ACK | Pedal accepted save command — **not** proof the slot stores the intended chain |
| Stored verification | Recall another slot, return, re-read models/params (session contract) |
| `podgo_restore_session` | Restores stashed param/bypass/gate/input only; does **not** undo model swaps, moves, or saves |
| Leaving the preset with dirty stash | Export/import of **other** slots is refused while session edits remain |

Server restart clears stash and snapshot clipboard. Pedal edit buffer is
independent of the MCP process.

## 5. Failure and conflict

- Validation errors: no write.
- Transport timeout / uncertain outcome: **do not** blind-retry; read
  `podgo_status` / targeted readback first ([mcp-session.md](mcp-session.md)).
- Partial batch: earlier scalar writes may have applied; report
  `partial_or_uncertain` style outcomes from the facade.
- Single MCP server owns USB; a second client must not open another USB owner.
- Snapshot controller ordinals: out-of-order source-11 assigns are refused;
  value rows move with ordinals (no silent remap).

User-facing MCP and CLI saves retain a native backup before dispatch. They
confirm storage only after recalling another slot and returning to compare
the target name and native content. A missing completion leaves the save
unconfirmed and preserves the edit buffer for recovery. The command is
never sent twice automatically. Job save receipts retain their scoped
reconciliation rules.

## 6. Safety tiers

| Tier | Examples | Rule |
|---|---|---|
| Read-only | `podgo_status`, list tools, optimize status | Safe without save authorization |
| Audible edit buffer | param, bypass, snapshot select | Changes what you hear; not durable until save |
| Structural | set_model, move/clear, import chain | Agent guidance: back up first. The verified save path refuses empty chains |
| Durable slot write | `podgo_save_preset` | Agent guidance: only when the user authorized that save |
| Destructive cleanup | `podgo_reset_work_slot` | Server requires a `WIP …` name; limiting it to job-owned slots is agent guidance |

Amp/Cab restore leaves blocks bypassed and does **not** save by itself —
[amp-cab-write-safety.md](amp-cab-write-safety.md).

## Save consent

Asking the user before saving is **operating guidance for the agent**. The MCP
server instructions tell the agent to ask, but the server does not verify that
a user agreed.

- `podgo_save_preset` takes no consent argument. It writes the edit buffer to
  the chosen slot when called. The server refuses an empty or malformed chain,
  keeps a native backup, and verifies storage, but it does not ask whether the
  save was wanted.
- `podgo_import_pgp`, `podgo_reset_work_slot`, and `podgo_copy_preset_settings`
  with `save=true` also save. `podgo_move_preset` reorders stored slots.
- `podgo_clear_slot` saves the active slot when it removes an Amp, Cab, Wah,
  Volume, send/return, or preset EQ block. `podgo_set_model` saves it when it
  replaces one of those with a different kind of block.
- Durable jobs do check the scope in their definition. TC experiments save the
  WIP only with `save_wip=true`. A `tone_job` saves the target only with
  `save_scope="target"`, `save_original=true`, and an `adopt_b` listening
  choice. The client supplies these values.
- Jobs that create their own WIP save that copy to a verified blank slot and
  reset it during cleanup, as part of the job.

Keep per-tool confirmation enabled in the MCP client for tools that save.
