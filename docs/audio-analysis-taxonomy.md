# Audio analysis reference

Use `podgo_analyze_relation` to analyze stored audio without a live stream. Use
`podgo_search_tones` to search features from measured factory profiles.

| Analysis | Input | What it reports |
|---|---|---|
| Single output | A recorded take or completed output capture | Level distribution, attack and sustain, spectral and noise descriptors |
| Input to output | A take or an output capture with its replay DI | Level and spectral changes, transfer response, playing-strength response when alignment is valid |
| A/B difference | Two output measurements with identical replay inputs and external conditions | Level and spectral deltas, null test, attack and sustain changes; an eligible A/A repeat can provide repeat noise |
| Test signals | A measurement using a generated reference signal | Sweep gain and harmonics, sine THD, two-tone IMD, or burst decay and echoes, depending on the signal |
| Factory profile search | Stored measurements | Distances to requested features for Amp+Cab, effect ON/OFF, or full-chain profiles, with coverage and confidence |

A is the output with the target effect off and B is the output with it on for
an effect comparison. DI is the input to replay. Interpret differences only on
comparable, valid windows. Missing values are unavailable, and repeatability
requires independent captures under the same conditions.

Some pitch, harmonic and spectral descriptors require the `analysis` extra.
Detailed diagnostics and measured profile features can help choose an existing
setting. They do not automatically determine the next knob value or a listening
preference. See the [measurement pipeline](specs/10-audio-analysis-architecture.md),
[effect profile and analysis tools](mcp-tools.md#takes-ab-abc-measurement), and
[feature status](feature-status.md).
