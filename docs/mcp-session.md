# MCP session and device-safety contract

PodgoAI exposes its tools through one local MCP server. Clients connect to the configured loopback endpoint; they must not launch another server or another direct USB owner for routine operations. Do not expose the local endpoint to an untrusted network. The optional Monitor reads the server's HTTP state and never opens pedal USB.

## Reads, edits, and saves

Read the current device state before editing. Parameter and bypass changes normally affect the edit buffer; an acknowledgement is not proof of stored content. A failed edit that never sent a write does not mark the session dirty. A successful structural edit, or a failed edit after a write was sent, does. `podgo_export_pgp` writes only under `%LOCALAPPDATA%\PodgoAI\exports`, or under `PODGOAI_EXPORTS` when that variable is set. Before structural changes, back up the active preset and preserve unrelated chain, controller, snapshot, and global settings. Use a user-selected work slot for experiments.

Agents should not treat measurement success or a listening choice as permission to save, reset a work slot, or apply a candidate, and should save only after the user explicitly authorizes that operation. This is operating guidance: `podgo_save_preset` has no consent check. See [save consent](write-state-model.md#save-consent). For uncertain writes, read the device before retrying. Verify edit-buffer state, stored content, and restoration as separate outcomes.

## Measurement and jobs

Use the same user-selected DI for A/B, and hold the external chain constant or identify its context. Invalid or unavailable measurements remain invalid. A completed job, a measured improvement, a preferred sound, and approval to save are independent states, except that adopting B in a `tone_job` granted target save scope leads to a save. Resume and recovery do not authorize an audio retry or a new write.

## Local device data

Model catalogs, DSP tables, controls, hardware-name mappings, captures, and the default preset template are not included. Supply `models.json`, `dsp_load.json`, `controls.json`, optional `based_on.json`, and `New Preset.pgp` under `%LOCALAPPDATA%\PodgoAI\device-data`, or set `PODGOAI_DEVICE_DATA` to that directory. Without `models.json`, only 16 built-in models are named. A model cannot be introduced without a DSP estimate. The template must match SHA-256 `21ec121da41a1ac94772494ec303b9b341e9882fb6fe1bc1b253bf7b83e55556`. The project provides no download, provisioning, or regeneration method. See [features that need local data](local-device-data.md).

Stored-take measurement needs the local `takes.json` index and referenced `<take-id>.wav` files under `%LOCALAPPDATA%\PodgoAI\takes`, or under a directory selected with `PODGOAI_TAKES`. Jobs that create their own WIP load the template during preparation. Tests requiring omitted captures, the model catalog, or the template are skipped when those local files are absent. This source has no live hardware verification; offline tests do not establish device/audio behavior.

## Evidence limits

Offline tests and headless tool responses do not prove live USB access, audio-stream readiness, signal validity, hardware switching, save acknowledgement, or stored-preset readback. See [feature status](feature-status.md), [write-state model](write-state-model.md), [jobs and recovery](jobs-and-recovery.md), [measurement](single-output-measurement.md), and [USB recovery](usb-connection-recovery.md).
