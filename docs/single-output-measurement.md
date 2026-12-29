# Single-output measurement contract

`podgo_measure_output` measures absolute chain output for user-selected takes. It is distinct from an A/B comparison and does not tune a parameter or automatically decide whether a sound is preferable. The job runs through the existing durable worker and records measurement, recovery, original-preset return, and job-owned WIP cleanup as separate outcomes.

## Inputs and requirements

Provide immutable take IDs (or supported virtual-input references), an external-chain context, and an optional source slot. Stored takes are indexed by `takes.json` and reference `<take-id>.wav` files under `%LOCALAPPDATA%\PodgoAI\takes`; `PODGOAI_TAKES` selects another directory. Missing or invalid take IDs/files make that measurement unavailable. The job refuses a source slot that differs from the active User preset or a known unrelated unsaved edit. A take must carry the tag of the measured preset or the `COMMON` tag; the tool does not invent a take list or project profile.

A measurement of the unchanged chain runs on the source preset and does not load the default template. When the request changes bypass states, names a `work_slot`, or uses `chain_mode="fx_loop_only"`, the job copies the source into its own WIP and changes only that copy. It looks for a slot named `New Preset` whose contents match the default; a requested `work_slot` is only a preference. The source preset is not saved.

WIP preparation loads local `New Preset.pgp` from `%LOCALAPPDATA%\PodgoAI\device-data` (or `PODGOAI_DEVICE_DATA`) with SHA-256 `21ec121da41a1ac94772494ec303b9b341e9882fb6fe1bc1b253bf7b83e55556`, and `models.json` to decode it. If either is missing, or the template does not match, preparation fails before the copy. Cleanup needs the same files; if they are gone by then, cleanup fails. No provisioning or regeneration method is provided.

## Durable stages and recovery

The worker records preparation, input and device identity, optional routing setup, route preflight, each capture, aggregation, restoration, and cleanup. Each stage has its own result. Measurement completion does not prove source return or WIP cleanup. The job does not blindly repeat an uncertain device operation or save.

Resume performs recovery by default. Audio is not retried automatically after a process interruption. `retry_audio` is a distinct action after verified recovery; agents should request it only with the user's explicit authorization. Completed captures, backups, and accumulated budgets are retained. If the input, source state, or route changes, create a new job definition.

## Evidence limits

Device enumeration, control response, stream opening, received signal, and valid measurement are separate evidence. Tests depending on omitted captured presets/device data or the fingerprint-matched template are skipped if approved local data is absent. The remaining offline tests do not establish live USB behavior, a working audio stream, a valid signal, or stored-preset readback; this candidate has no live hardware verification. Device restart is outside the measurement approval and requires its own explicit authorization and platform permission.

For a listening comparison of completed outputs, use `podgo_listen_outputs` to open the dedicated window. It does not re-record a clean measurement. See [jobs and recovery](jobs-and-recovery.md), [write-state model](write-state-model.md), and [MCP tools](mcp-tools.md).
