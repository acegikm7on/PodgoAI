# Optimization runner

PodgoAI runs bounded measurement and experiment jobs through a durable worker. The worker stores a normalized definition, task plan, measurements, and recovery receipts. Jobs can be inspected and controlled through MCP; status reads do not imply that the pedal or audio path is currently available.

## User-provided definition

A job supplies the take IDs, tested slot and allowed changes, target, external-chain context, and finite budgets. TC1 also requires an explicit fixed gain. There is no bundled personal profile. WIP saving is disabled by default; enabling it is separate from selecting a candidate or listening to results. Agents should enable it only with scoped user authorization; the server checks the flag itself.

## Job outcomes

Preparation, route validation, calibration, exploration, full-input validation, review, listening choice, and saving are distinct stages. A short route check never implies a full measurement. A candidate is not a pass unless all required valid measurements satisfy the requested constraints. For TC jobs, a listening choice is not a save authorization. For a `tone_job` that was granted target save scope, adopting B leads to a save. Missing data never counts as zero or success.

The runner reuses compatible completed measurements and records budgets for new renders and evaluations. On interruption, it resumes only from recorded task state. Before repeating an uncertain device operation or save, it reads the device and reconciles the receipt; it does not blindly retry. Recovery and job resume do not imply audio retry.

ASIO streaming and related optimization prototypes are experimental/research code, not the normal supported production-tuning route. Offline tests do not prove live USB, audio-stream, signal, or stored-preset behavior. See [execution contract](execution-contract-2026-11-02.md), [jobs and recovery](jobs-and-recovery.md), and [the measurement contract](attack-common-sustain-level.md).
