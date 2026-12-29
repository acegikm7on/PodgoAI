# Supported write-safety boundaries

The application uses a local DSP estimate and an independent supported-write limit. A low estimated DSP percentage does not make an otherwise unsupported structural write safe. The current write path refuses a proposed chain with more than four general effects; removing an Amp or Cab does not increase that limit. This is a conservative software boundary based on development probes on firmware v2.01, not a claim about every firmware configuration. A model with no entry in the local `dsp_load.json` cannot be introduced, and a `.pgp` import is refused when any of its models is missing from the local `models.json`.

Structural edits must preserve the ten-slot chain and unrelated models, parameters, controller assignments, and snapshots. Read before writing, back up before structural changes, verify the edit buffer, and distinguish command acknowledgement from fresh device readback and stored-preset verification. Model field 23 must never be written as true. Snapshot-assigned parameters require native scalar writes and fresh readback; do not fall back to a full-preset write.

For the newer CabMicIR family, native category 26 and seven stored knobs are used. `IrData` is editor asset metadata, not an additional DSP knob. Legacy Cab remains category 15. These code-supported mappings do not grant rights to redistribute the catalog or editor assets.

`podgo_restore_amp_cab` is limited to two empty slots, places the requested blocks in bypass, verifies the native body, and does not save automatically. It depends on a locally supplied default template matching the reviewed fingerprint, plus `models.json` and `dsp_load.json`. None of these is included; without them, model selection and restoration are refused.

Offline tests validate code paths only. Live USB writes, device readback, storage, and firmware behavior require separate hardware validation.
