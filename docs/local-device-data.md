# Local device data and recordings

This repository publishes **source code only**. It is not a ready-to-use
release. The model catalog, DSP table, control definitions, gear-name mapping,
default preset template, device captures, and DI recordings are not included,
and many features are limited or unavailable without them.

The project provides no way to download, generate, or reconstruct the device
data. Use only files you are authorized to use.

## Where the files go

- **Device data:** the directory named by `PODGOAI_DEVICE_DATA`. If unset,
  Windows uses `%LOCALAPPDATA%\PodgoAI\device-data` (or
  `%USERPROFILE%\AppData\Local\PodgoAI\device-data` when `LOCALAPPDATA` is
  unset). Other platforms use `$XDG_DATA_HOME/PodgoAI/device-data`, falling
  back to `~/.local/share/PodgoAI/device-data`. Restart the server after
  changing these files, because the tables are cached.
- **Recordings:** the directory named by `PODGOAI_TAKES`. If unset, it is
  `%LOCALAPPDATA%\PodgoAI\takes` (or `~/PodgoAI/takes` when `LOCALAPPDATA` is
  unset). The recorder creates `takes.json` and `<take-id>.wav` files there.

## What depends on them

| Feature | Local files needed | Without them |
|---|---|---|
| Read model and parameter names (`podgo_status`, Monitor) | `models.json` | Only 16 built-in models are named. Other blocks show a numeric `model_id`, no model name, and parameters called `param0`, `param1`, … |
| Change a block parameter (`podgo_set_param`) | `models.json`, except for the 16 built-in models | Refused for blocks whose model is unknown. |
| Search models (`podgo_search_models`) | `models.json` | Returns no results. |
| Export or back up a `.pgp` (`podgo_export_pgp`, `podgo_backup_preset`) | `models.json` covering every block in the preset | Fails. `podgo_export_pgp` with `raw=true` can still save the native body of the active preset. |
| Import a `.pgp` (`podgo_import_pgp`) | `models.json`; `dsp_load.json` for models being added | Refused before anything is written. |
| Add or replace a model (`podgo_set_model`) | `models.json` and `dsp_load.json` | Refused. A model with no DSP estimate cannot be introduced. |
| Tempo-sync note divisions (`podgo_tempo_sync` with `note`) and control labels | `controls.json` and `models.json` | Note divisions are refused and control labels are unavailable. |
| Real-gear names (`podgo_set_model_names`) | `based_on.json` and `models.json` (optional) | POD Go names are shown. |
| Reset a WIP slot (`podgo_reset_work_slot`) | `New Preset.pgp` and `models.json` | Refused. |
| Restore empty Amp and Cab slots (`podgo_restore_amp_cab`) | `New Preset.pgp`, `models.json`, and `dsp_load.json` | Refused. |
| Measure or analyze stored takes | Your own `takes.json` and `<take-id>.wav` files | No recorded input is available. Generated test signals (`signal:<kind>@…`) need no recording. |
| Output measurement that changes the chain (`podgo_measure_output` with `enabled`, `work_slot`, or `chain_mode="fx_loop_only"`) | `New Preset.pgp` and `models.json`, plus the input | Preparation fails before a WIP copy is made. Measuring the unchanged chain uses no WIP and does not load the template, but the bypass check then covers only blocks with a known model. |
| Tone jobs (`podgo_experiment_start` with `kind="tone_job"`) | `New Preset.pgp` and `models.json`, plus the input | Refused or stopped during preparation. |
| TC experiments and `podgo_optimize` | `models.json`, plus the input | The tested block or its parameters cannot be found. These jobs run on an existing work slot and do not load the template. |
| Live level tuning (`podgo_live_level_tune`) | `models.json` (unless the block is a built-in model with `Level`), plus the input | The `Level` parameter cannot be found. |
| Factory tone profiling (`podgo_tone_profile_plan`, `podgo_tone_profile_measure`) | Your own `.pgb` backup and `models.json` | No supported presets are found. Tone search (`podgo_search_tones`) needs profiles measured this way. |

`New Preset.pgp` is accepted only when its SHA-256 is
`21ec121da41a1ac94772494ec303b9b341e9882fb6fe1bc1b253bf7b83e55556`. A missing
or different file is rejected.

Listing devices and presets, recalling presets, and MIDI commands do not use
these files.

## Test coverage

Offline tests that require the omitted files skip when the data is unavailable.
This limits parser, write, and recovery coverage. Offline results do not verify
live USB or audio behavior.
