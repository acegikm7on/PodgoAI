# Attack and common-sustain level metric

New MCP on/off comparisons use `attack_common_sustain` as a relative level metric. A is the final output with the tested block off; B is the final output with it on. Both are measured from the same immutable DI under the same external-chain context.

The analysis identifies DI picking events, measures attack over the first 30 ms, and measures common sustain over the shared voiced interval after attack. It computes the A/B RMS difference for each component and combines the median component differences using the implementation's attack and sustain weights. The exact model identifier, interval boundaries, and validity evidence are returned with the measurement.

Event detection, voiced endpoints, and alignment are signal-analysis heuristics. If an event, interval, alignment, or metric is missing or invalid, the result must remain invalid rather than substituting zero. `active_rms_dbfs`, BS.1770 loudness, and perceptual similarity are distinct diagnostics or task-specific measures; they are not interchangeable with this relative A/B metric.

The score describes measured signal properties. It does not determine whether a tone is preferable, prove perceptual equality, or authorize a write. Offline numerical tests do not establish agreement with listening or live hardware behavior. See [Spec 10](specs/10-audio-analysis-architecture.md) for analysis scope.
