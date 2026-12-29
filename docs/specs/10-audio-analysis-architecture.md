# Audio measurement pipeline

The standard workflow captures or replays a DI, aligns the output to the input,
computes metrics for valid windows, and records results in the durable job.
For an effect comparison, use the same DI and external chain in both states.
A is the output with the target effect off and B is the output with it on.

## Metrics in use

| Metric | Behavior |
|---|---|
| Peak, clipping and RMS | Peak dBFS and clipping checks; full-file and DI-masked active RMS |
| Attack and common-sustain level | 30 ms attack and common voiced sustain, with 63% attack and 37% sustain weighting |
| Spectral shape | Level-matched POD Go ten-band diagnostics |
| Tone similarity | ViSQOL NSIM when selected; loudness is measured separately |
| Detailed relations | Envelope, spectrum, harmonics, noise and test-signal metrics are available through offline analysis |

Invalid alignment or missing signal makes DI-relative results unavailable.
The measurement version in `src/podgoai/analyze/__init__.py` identifies the
derived analysis contract. Compatible raw captures can be analyzed again if
the contract changes.

## Tuning and diagnostics

Use the [durable job workflow](../jobs-and-recovery.md) for measurement and
tuning. Targets and constraints are explicit. Job completion, measured
results, and listening preference are separate outcomes.

The stand-alone continuous ASIO optimizer is experimental. Parameter indexing,
restoration after failures, and integration with durable jobs have open
limitations. A single-shot ASIO probe can test the route, stream and signal
under explicit authorization. Enumeration alone does not establish capture
or playback validity.

See the [analysis reference](../audio-analysis-taxonomy.md) and
[optimization runner](../optimization-runner.md).
