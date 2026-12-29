# MCP tool reference

**Status:** Current catalog  
**Source of truth for names, arguments, and descriptions:**
`src/podgoai/mcp.py` (`@server.tool` registrations and docstrings).  
Do not duplicate full signatures here; regenerate or re-read the module when
arguments change. Behavioral contracts:
[mcp-session.md](mcp-session.md), [write-state-model.md](write-state-model.md),
[jobs-and-recovery.md](jobs-and-recovery.md), [feature-status.md](feature-status.md).

Endpoint: `http://127.0.0.1:8765/mcp` — one server process; clients must not
spawn a second USB owner.

## Legend

| Tag | Meaning |
|---|---|
| R | Read / status (may open USB briefly) |
| W | Changes edit buffer or device globals (not necessarily saved) |
| S | Can save a preset slot |
| A | Opens or uses audio streams |
| J | Starts or controls a durable job |
| U | USB recovery / device selection |

## Device and session

| Tool | Tags | Notes |
|---|---|---|
| `podgo_status` | R U | Optional soft USB recover (`auto_recover`) |
| `podgo_monitor_state` | R | MonitorState cache; may soft-refresh status when idle |
| `GET /monitor/state` | R | Same JSON for `podgo-monitor` poller (not an MCP tool) |
| `podgo_list_devices` | R | Does not claim USB; `connected` flag |
| `podgo_use_device` | W U | Select bus/address |
| `podgo_usb_recover` | U | Independent of measurement jobs |
| `podgo_preflight` | R | Ordered local USB/audio setup checklist; `fix` + `confirm=true` applies one readback-verified setting fix |
| `GET /monitor/preflight` | R | Same checklist for the Monitor **Setup check** dialog (not an MCP tool) |
| `podgo_restore_session` | W | Stash replay only — see write-state-model |
| `podgo_measurement_standard` | R | Reports default level/tone metrics + version |

## Librarian / presets

| Tool | Tags | Notes |
|---|---|---|
| `podgo_list_setlists` | R | |
| `podgo_list_presets` | R | Default User; optional name prefix |
| `podgo_recall` | W | Loads setlist×slot |
| `podgo_save_preset` | W S | Durable slot write; no server-side consent check — [save consent](write-state-model.md#save-consent) |
| `podgo_move_preset` | W S | User setlist slot move |
| `podgo_export_pgp` / `podgo_import_pgp` | R/W S | Export writes only inside the PodgoAI export folder. Import may save after model verify |
| `podgo_backup_preset` | R | Active preset `.pgp`; needs the local catalog. Use `podgo_export_pgp` with `raw=true` for a native copy |
| `podgo_reset_work_slot` | W S | Only `WIP …` names |
| `podgo_copy_changed_blocks` | W | Diff apply; no save |
| `podgo_copy_preset_settings` | W S | Structured copy helper; saves only with `save=true` |

## Chain, parameters, controllers

| Tool | Tags | Notes |
|---|---|---|
| `podgo_set_param` / `podgo_set_params_many` | W | Readback; snapshot-assigned = scalar path |
| `podgo_set_bypass` / `podgo_set_bypass_many` | W | |
| `podgo_set_model` | W S | Loads model defaults; saves when replacing a dedicated block with another kind |
| `podgo_move_block` | W | Structural |
| `podgo_clear_slot` | W S | Structural; saves when clearing a dedicated block |
| `podgo_restore_amp_cab` | W | Empty Amp+Cab, bypassed; no auto-save |
| `podgo_assign_controller` / `podgo_assign_bypass` | W | Native opcodes; snapshot ordinal rules |
| `podgo_search_models` | R | Local catalog (`models.json`) |
| `podgo_set_model_names` | W | Display name style preference |

## Snapshots and globals

| Tool | Tags | Notes |
|---|---|---|
| `podgo_set_snapshot` | W | Refuses invalid snapshots |
| `podgo_rename_snapshot` / `podgo_set_snapshot_color` / `podgo_set_snapshots_meta` | W | |
| `podgo_copy_snapshot` / `podgo_paste_snapshot` | W | Process clipboard |
| `podgo_snapshot_enable` / `podgo_snapshot_bypass` / `podgo_snapshot_param` | W | |
| `podgo_tempo_sync` / `podgo_set_tempo` | W | |
| `podgo_set_input_source` / `podgo_set_gate` | W | |
| `podgo_global_eq` | W | Confirmed parameters only |
| `podgo_list_irs` / `podgo_clear_ir` | R/W | No IR import tool |

## MIDI

| Tool | Tags | Notes |
|---|---|---|
| `podgo_footswitch` / `podgo_tap` / `podgo_midi_cc` | W | Class-compliant MIDI port |

## Takes, A/B, ABC, measurement

| Tool | Tags | Notes |
|---|---|---|
| `podgo_list_takes` / `podgo_last_take` / `podgo_analyze_take` | R | |
| `podgo_list_audio_devices` | R | |
| `podgo_measurement_plan` | R | Cache / reanalyze / record plan |
| `podgo_prepare_comparison` | W | Comparison spec apply/verify |
| `podgo_ab_measure` / `podgo_ab_measure_streaming` | A W | Same-DI A/B |
| `podgo_ab_listen` | A | Listening UI for A/B |
| `podgo_abc_listen` / `podgo_abc_result` / `podgo_abc_feedback` | A | Cached A/B listening |
| `podgo_listen_outputs` / `podgo_listen_outputs_result` | A | Dedicated A/B window for two stored output measurements (same 5 s played and graphed; process/window/audio readiness separate) — [single-output-measurement.md](single-output-measurement.md) |
| `podgo_measure_output` | A J S | Absolute outputs + `event_level` (63:37, alignment evidence); saves only its own WIP |
| `podgo_reanalyze_output` | R | Offline re-analysis of a finished output job; no USB/audio — [single-output-measurement.md](single-output-measurement.md) |
| `podgo_analyze_relation` | R | Offline single / input-output / differential A/B, A/A repeat and test-signal analysis of stored takes or captures; no USB/audio — [audio-analysis-taxonomy.md](audio-analysis-taxonomy.md) |
| `podgo_measurement_inputs` | R | Segment selection of a stored DI (single notes, gaps, quiet runs, per-purpose support) and virtual input references: gain ladders, note crops, test signals; no USB/audio |
| `podgo_repeat_noise` | R | Accumulated A/A differences from verified repeat pairs per band and segment; observations, not tolerances |
| `podgo_tone_profile_plan` | R | Offline dry run of factory-preset profiling from a `.pgb` backup: configurations, render count, existing measurements; no USB/audio — [audio-analysis-taxonomy.md](audio-analysis-taxonomy.md) |
| `podgo_tone_profile_measure` | A J | `tone_profile` job: Factory buffer recall, skip on any device/backup knob difference, scalar bypass variants, capture, discard by recalling a neighbouring Factory slot, origin return; never saves, no WIP; agent guidance: start only with explicit user authorization |
| `podgo_search_tones` | R | Weighted tolerance search of measured profiles (base_tone / effect_delta / full_chain with measured Amp+Cab+effect), coverage over requested inputs, one-sided word targets, primary-target met share in confidence, tiers, hypothesis word mapping, recorded block settings for effect_delta and base_tone; offline |
| `podgo_get_tone_profile` | R | One configuration with its measurements and features per input; offline |
| `podgo_abort_measurement` / `podgo_resume_measurement` / `podgo_measurement_recover` | J | Output-job controls (abort also stops `tone_profile`) |
| `podgo_device_pairs` | R | Pairing inventory; no stream open |
| `podgo_audio_experiment_consent` / `podgo_audio_recovery_guide` / `podgo_audio_audit` / `podgo_audio_review` | R/J | Consent and diagnostics; review failures carry a code (`audio_review_expired`, `_driver_changed`, `_inventory_failed`, `_record_unreadable`, `_record_write_failed`) and `podgo_audio_audit` returns `review_status` |
| `podgo_route_check_confirmation` | J | Route-check gate |
| `podgo_live_level_tune` | A J | Live tune kind |
| `podgo_asio_probe` | A W | Opt-in ASIO diagnostic on a WIP |
| `podgo_audio_default_output` | R/W | Inspect or change the Windows default playback device |

## Experiments / optimize

| Tool | Tags | Notes |
|---|---|---|
| `podgo_experiment_start` | J W A S | Durable queue; saves within the job scope |
| `podgo_experiment_status` / `podgo_experiment_events` | R | USB-free status |
| `podgo_experiment_control` | J | pause/cancel/resume |
| `podgo_experiment_listening_choice` | J | Preference; for a `tone_job` with target save scope, `adopt_b` leads to a save |
| `podgo_experiment_permission` | J | Answer a tone job permission request |
| `podgo_experiment_external_denial` | J | Record a denial seen by the client |
| `podgo_experiment_reconcile_save` | J S | Saved vs not-saved from evidence |
| `podgo_optimize` | J | Compatibility entry → same queue; requires user-selected `work_slot` |
| `podgo_optimize_status` | R | Does not reset idle USB timer |

## Common identifiers

- **Setlist:** `factory`/`user`/index; **slot:** `0`–`127` or `01A`-style label.
- **Chain slot:** integer block index starting at 0.
- **Snapshot:** `0`–`3`.
- **IR slot:** `1`–`128` for librarian tools.

## Errors and side effects

Prefer structured `{ok: false, error: …}` or raised control errors from the
facade. Success after write usually means **readback matched**, not that a
slot was saved. Job tools return `job_id` immediately; poll status/events
instead of holding the client on the worker thread.
