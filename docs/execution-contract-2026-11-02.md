# Durable experiment execution contract

This document summarizes the offline execution contract in the candidate code. It is not evidence that a device, driver, audio stream, or preset save was tested live.

## Inputs and stages

A job must name user-selected immutable take IDs, a work slot, the test kind, a fixed gain when required, the external-chain context, allowed parameters, target, and budgets. No personal project profile or take list is bundled. `save_wip` defaults to false. The server checks that flag; getting the user's authorization before setting it is agent guidance. The legacy `finalization` option is rejected.

Jobs separate preparation, short route validation, calibration, optimization, full-input validation, review/listening, and any authorized save. A route check does not search knobs or save. Calibration does not establish a pass. Measured feasibility, best candidate, completed execution, listening preference, and save approval are separate outcomes.

## Persistence and recovery

The durable job store records definitions, task state, results, render receipts, and save receipts. A completed job can be inspected without claiming fresh device state. Interrupted or uncertain device operations are reconciled by reading state before any retry; uncertain saves are not blindly repeated. Resuming a job does not imply audio retry, listening adoption, or permission to save.

## Measurement and device evidence

A/B measurements use the same user-selected DI and fixed external context. A missing or invalid metric remains missing; it is never converted into zero or a pass. Offline tests do not establish that USB is available, a stream opened at the requested rate, a valid signal arrived, or a saved preset was stored correctly.

See [jobs-and-recovery.md](jobs-and-recovery.md), [optimization-runner.md](optimization-runner.md), [single-output-measurement.md](single-output-measurement.md), and [write-state-model.md](write-state-model.md) for user-facing contracts.
