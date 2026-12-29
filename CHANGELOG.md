# Changelog

## Unreleased

Device data and the default preset template are not included. See [features that need local data](docs/local-device-data.md).

- Mark unsaved session edits only after a successful structural change or a write that may have reached the pedal.
- Keep an unsaved `podgo_copy_preset_settings` result dirty so another preset cannot be recalled over it.
- Apply the same Host and Origin check to `/monitor/state` and `/monitor/preflight` that `/mcp` already uses.
- Refuse device switching and preset moves while the session has unsaved edits, keep a caller-supplied optimize strategy when the default target is filled in, and write `podgo_export_pgp` files only under the PodgoAI export folder.

### Preset and signal-chain editing
- Read and edit POD Go presets, signal-chain blocks, parameters, bypass states, controllers, snapshots, and supported global settings through MCP and the CLI.
- Work on a WIP slot and copy only changed blocks to a target preset.

### Write safety and preset recovery
- Validate structural writes, enforce the four-general-effect limit, and use native scalar writes with readback for snapshot-assigned parameters.
- Add verified save/readback flows, session stashing, temporary-slot protections, and recovery paths for uncertain preset or USB operations.

### Recording, measurement, and listening
- Capture DI and processed audio, measure levels and spectral features, compare A/B results, and run durable single-output measurement jobs.
- Resume, recover, and inspect measurement jobs; listen to completed output measurements in a dedicated A/B window.

### Optimization and experiment workflows
- Run durable, resumable experiment and comparison jobs with reusable measurements, flexible work slots, and bounded tuning/search workflows.
- Keep user listening preference, measured change, execution completion, and save approval as separate outcomes.

### Audio analysis and perceptual metrics
- Add shared ten-band diagnostics, BS.1770 loudness weighting, ViSQOL-based comparison, transfer-function features, and reverb analysis.
- Expand offline signal-based analysis coverage; metrics describe measured properties and do not by themselves judge tone quality.

### Device connectivity and Windows audio
- Improve single-owner USB session handling, reconnect and recovery behavior, explicit device/route selection, and Windows audio-format and routing diagnostics.
- Keep live hardware/audio behavior distinct from offline test evidence; some paths remain only partially verified on hardware.

### Read-only Monitor and setup
- Provide a read-only Monitor for the current chain, parameters, change events, and editing state, with background refresh and improved desktop behavior.
- Document installation, MCP usage, write-state boundaries, measurement defaults, recovery, and supported feature status.
