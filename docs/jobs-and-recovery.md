# Jobs and recovery

**Status:** Current  
**Code:** `record/experiment_service.py`, `record/jobs.py`, `record/output_job.py`,
`record/usb_recovery.py`, `record/output_recovery.py`, `record/resume.py`  
**Related:** [optimization-runner.md](optimization-runner.md),
[single-output-measurement.md](single-output-measurement.md),
[usb-connection-recovery.md](usb-connection-recovery.md),
[write-state-model.md](write-state-model.md)

Describes **what the durable job system actually does today**. It is not a
design pitch for a new recovery engine.

## 1. What is a job

Durable work stored in SQLite (experiment store under the takes tree) and
advanced by a worker thread on the **single** MCP server.

| Kind / entry | Start API | Notes |
|---|---|---|
| Experiment / optimize | `podgo_experiment_start`, `podgo_optimize` (delegates) | TC-style definitions, budgets, WIP rules |
| Tone job | `podgo_experiment_start` with `kind=tone_job` | Job-owned WIP; optional target save |
| Tone profile | `podgo_tone_profile_measure` | Factory profiling; never saves |
| Measure output | `podgo_measure_output` | Absolute chain output; same worker/lock |
| Live level tune | `podgo_live_level_tune` / `kind=live_tune` | Separate definition validator |

Ordinary one-shot MCP pedal edits (`podgo_set_param`, …) are **not** jobs.

## 2. Lifecycle (observed states)

States seen in service/notifications include:

| State | Meaning |
|---|---|
| `prepared` / `ready` | Accepted; waiting to run or continue |
| `running` | Worker holds the device/job gate |
| `paused` | Control pause at a task boundary |
| `awaiting_listen` | Candidate ready; needs explicit listening choice |
| `awaiting_permission` | Tone job waits for `podgo_experiment_permission` |
| `completed` | Finished path for that definition |
| `cancelled` / `aborted` | Stopped by control |
| `interrupted` | Process died or worker error; not auto-replayed as success |
| `blocked_device` | Audio/device open failed; no automatic retry |
| `recovery_required` | Device recovery verification failed |

`podgo_experiment_control` supports pause/cancel/resume for experiment jobs.
`resume` after `awaiting_listen` is **not** adoption — use
`podgo_experiment_listening_choice`. Output measurement has its own
abort/cancel/pause/recovery-resume rules (`podgo_resume_measurement`,
`podgo_measurement_recover`); recovery resume does **not** silently retry audio.

## 3. What is recorded

Job definitions and task rows persist: purpose/kind, takes, budgets, external
context, receipts for renders/saves, errors, and performance totals.
`podgo_experiment_status(job_id, detail="summary"|"full")` is read-only and
does not open USB. Events via `podgo_experiment_events`.

## 4. Failure scenarios (supported behavior)

| Situation | Behavior |
|---|---|
| MCP client disconnect | Server/worker keep running; client must reattach to the same URL |
| Server process restart | `running` tasks become `interrupted`; no automatic optimize replay |
| USB drop mid-job | Job may enter recovery / blocked paths; independent soft recover is `podgo_usb_recover` |
| USB recover without job | Allowed; never replays edits or approves device restart — [usb-connection-recovery.md](usb-connection-recovery.md) |
| Invalid / silent render | Marked failed/invalid; missing metrics must not become zero/pass |
| Optimize interrupted | Start/last knobs may be on the pedal; restore from job evidence + user authorization |
| Duplicate identical definition | Start may return the existing in-flight job (`request_key`) |
| Unsaved unrelated edits | Block starting some measurement jobs until resolved |

## 5. Recovery procedures (current)

1. Read `podgo_experiment_status` / measurement status — do not assume ACK.
2. If USB is down: `podgo_status` or `podgo_usb_recover` per USB doc; unsaved
   edits need scoped approval; multi-device needs explicit bus/address.
3. Confirm pedal chain/snapshot/input against the job’s expected state before
   any retry.
4. Resume only with the APIs for that kind; `retry_audio` / device restart
   require **explicit** user authorization tokens where documented.
5. WIP cleanup (`podgo_reset_work_slot`) only for the job-owned `WIP …` slot
   after verified completion rules.

## 6. Result trust

- Completed task receipts ≠ listening preference ≠ target preset saved.
- Measurement version and analysis identity must match before reusing derived
  scores ([attack-common-sustain-level.md](attack-common-sustain-level.md)).
- Partial results may be reused only when cache keys / fingerprints allow;
  otherwise reanalyze or re-render.
- The ASIO streaming optimizer is **out of scope** for this
  recovery contract.
