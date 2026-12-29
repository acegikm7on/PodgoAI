# Feature status (Headless / UI / Live)

**Status:** Current  
**Code basis:** `src/podgoai/` (MCP `mcp.py`, facade `tone/`, device `pedal/`, jobs `record/`).

## Local device-data limitation

This source omits the model catalog, DSP table, controls, hardware-name
mapping, and default `.pgp` template. The Headless column describes code paths
that exist; many of them need local files. See
[features that need local data](local-device-data.md). The project does not provide a
download or reconstruction path.

## Axes

| Axis | Meaning |
|---|---|
| **Headless** | Callable via MCP and/or `podgo` CLI / Python facade |
| **UI** | Usable in Monitor (`podgo-monitor`) and/or the recorder GUI (`ui` extra) |
| **Live** | Hardware evidence from earlier development records. Those records are not included here, and this source has not been re-verified on hardware |

### Values

| Value | Meaning |
|---|---|
| Implemented | Code path exists and is the supported route for that axis |
| Partial | Subset of Edit behavior, limited parameters, or incomplete surface |
| Not Implemented | No supported path on that axis |
| Unknown | Insufficient evidence in-repo |
| Legacy | Once explored or UI-only; not the current product path |

**Verified** vs **Not Verified** is separate from Implemented: offline tests prove structure; a Live value other than Unknown reflects earlier development evidence.

## Firmware evidence

No firmware version is certified for this source. Earlier development records,
which are not published here, tie only these observations to a version:

| Firmware | Scope observed during development |
|---|---|
| v2.00 | Decoding captured active-preset data |
| v2.01 | Decoding active-preset data; the read-channel handshake on an already-open session; the four-effect limit behind the write guard (tested with Tube Drive blocks); ordering of snapshot controller rows |

These observations do not cover every feature in the table below. Other
firmware versions have no recorded evidence.

## Address model

| Concept | Meaning in this tree |
|---|---|
| Setlist | Named list from the pedal (typically Factory=`0`, User=`1`) |
| Slot | Index `0`–`127` **within one setlist** (128 presets per setlist) |
| Label | `01A`… style bank/letter (`slot // 4 + 1` and `ABCD[slot % 4]`) |
| Chain slot | Block index in the active preset chain (0-based); not a preset label |
| IR slot | Separate librarian index `1`–`128` |

There are not “8 presets per setlist.”

## Status table

| Feature group | Detail | Headless | UI | Live | Evidence / limits |
|---|---|---|---|---|---|
| Preset | List setlists | Implemented | Legacy | Partial | `podgo_list_setlists` |
| Preset | List 128 names | Implemented | Legacy | Partial | `podgo_list_presets` |
| Preset | Recall | Implemented | Legacy | Partial | `podgo_recall` + MIDI |
| Preset | Save edit buffer to slot | Implemented | Legacy | Partial | `podgo_save_preset`; ACK ≠ stored proof — see write-state-model |
| Preset | Move User slot | Implemented | Legacy | Unknown | `podgo_move_preset` |
| Preset | Export/import `.pgp` | Implemented | Legacy | Partial | `podgo_export_pgp` / `podgo_import_pgp` |
| Preset | Active `.pgp` backup | Implemented | Not Implemented | Partial | `podgo_backup_preset`; needs `models.json` and has no native fallback |
| Preset | Full-device `.pgb` backup/restore | Not Implemented | Not Implemented | Not Implemented | Removed with deprecated editor helpers |
| Signal chain | Read chain/models/params | Implemented | Legacy | Partial | `podgo_status` |
| Signal chain | Set model / clear / move block | Implemented | Legacy | Partial | `podgo_set_model`, `podgo_clear_slot`, `podgo_move_block`; structural writes need backup |
| Signal chain | DSP / four-general-effect gate | Implemented | Not Implemented | Partial | `preset/dsp.py` + write guards |
| Parameter | Get/set scalar | Implemented | Legacy | Partial | `podgo_set_param`; snapshot-assigned knobs use native scalar + readback |
| Parameter | Batch set | Implemented | Not Implemented | Partial | `podgo_set_params_many` |
| Parameter | Bypass single/batch | Implemented | Legacy | Partial | `podgo_set_bypass`, `podgo_set_bypass_many` |
| Controller | Assign / clear / min / max | Implemented | Legacy | Partial | `podgo_assign_controller` → opcode 37/65/66 |
| Controller | Bypass footswitch assign | Implemented | Legacy | Partial | `podgo_assign_bypass` |
| Snapshot | Select 0–3 | Implemented | Legacy | Partial | `podgo_set_snapshot` (+ buffer refresh) |
| Snapshot | Rename / color / meta | Implemented | Legacy | Unknown | `podgo_rename_snapshot`, `podgo_set_snapshot_color`, `podgo_set_snapshots_meta` |
| Snapshot | Copy / paste settings | Implemented | Legacy | Unknown | Edit buffer only; not auto-save |
| Snapshot | Per-block enable / param follow / tempo sync | Implemented | Legacy | Partial | `podgo_snapshot_*`, `podgo_tempo_sync` |
| Snapshot | Native snapshot bypass flag | Implemented | Legacy | Partial | `podgo_snapshot_bypass`; model field 23 writes forbidden |
| Setlist | Address Factory/User × 128 | Implemented | Legacy | Partial | See address model above |
| Device | Enumerate / select USB | Implemented | Not Implemented | Partial | `podgo_list_devices`, `podgo_use_device` |
| Device | Soft USB recover | Implemented | Not Implemented | Partial | `podgo_usb_recover`, `podgo_status(auto_recover=…)` — [usb-connection-recovery.md](usb-connection-recovery.md) |
| Device | Global EQ (confirmed knobs) | Partial | Not Implemented | Partial | `podgo_global_eq`; graph UI ❌ |
| Device | Tempo / gate / input source | Implemented | Legacy | Partial | MCP + CLI |
| Device | MIDI FS / tap / CC | Implemented | Legacy | Partial | `pedal/midi.py` |
| IR | List / clear slot | Partial | Not Implemented | Unknown | No import/upload path |
| Amp/Cab | Restore empty Amp+Cab bypassed | Partial | Not Implemented | Unknown | `podgo_restore_amp_cab`; requires a locally supplied fingerprint-matched template; does not save — [amp-cab-write-safety.md](amp-cab-write-safety.md) |
| Measurement | Take metrics / A/B / plan | Implemented | Partial (recorder) | Partial | `analyze/` + `record/`; default level `attack_common_sustain` |
| Measurement | ABC listen | Implemented | Partial | Partial | `podgo_abc_*` (cached A/B listening) |
| Measurement | Single-output jobs | Implemented | Not Implemented | Partial | `podgo_measure_output` — [single-output-measurement.md](single-output-measurement.md) |
| Optimization | Durable experiment queue | Implemented | Not Implemented | Partial | `podgo_experiment_*`; `podgo_optimize` delegates |
| Optimization | ASIO streaming prototypes | Legacy | Not Implemented | Unknown | `record/streaming_optimizer.py`; experimental only — [Spec 10](specs/10-audio-analysis-architecture.md) |
| Jobs | Start / status / pause / cancel / resume | Implemented | Not Implemented | Partial | See [jobs-and-recovery.md](jobs-and-recovery.md) |
| Jobs | Listening choice / save reconcile | Implemented | Not Implemented | Partial | Explicit APIs; resume ≠ adopt |
| Monitor | Read-only chain/params GUI | Implemented | Implemented | Partial | `podgo-monitor` polls `/monitor/state`; no USB; Phase 1+lag bars |

## Related docs

| Topic | Document |
|---|---|
| Write / save / readback | [write-state-model.md](write-state-model.md) |
| Jobs / recovery | [jobs-and-recovery.md](jobs-and-recovery.md) |
| MCP tool catalog | [mcp-tools.md](mcp-tools.md) |
| Measurement defaults | [attack-common-sustain-level.md](attack-common-sustain-level.md), [Spec 10](specs/10-audio-analysis-architecture.md) |
| Analysis architecture | [specs/10-audio-analysis-architecture.md](specs/10-audio-analysis-architecture.md) |
