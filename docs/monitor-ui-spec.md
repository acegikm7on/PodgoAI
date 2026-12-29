# PodgoAI Monitor UI specification

**Status:** Current  
**Architecture:** [monitor-architecture.md](monitor-architecture.md)

## Product intent

Read-only monitor so a human can see **what the AI agent is changing**. Control stays on MCP.

## Layout

Warm-minimal dashboard (~980×360). Recorder Light/Dark palette via `ui_theme.py`.

| Region | Content |
|---|---|
| Header | Brand · preset path · quiet status · Follow Agent |
| Snapshots | Quiet labels; active snap has thin LED underline |
| Chain | Uniform tiles + 3px category accent bar; FS label on card |
| Inspector | 3-column compact param cells (name · value · thin bar) |
| Footswitches | Compact strip; Auto LED follows single assigned category hue |

No Recent panel, librarian, or edit controls. Design preview:
`python -m podgoai.monitor.design_preview`.

## Signal chain

Category **hue** comes from official POD Go Edit colors
(`ui_theme.CATEGORY_COLORS` / `catalog.display_category`). Saturation and value
are remapped for the recorder Light/Dark theme. Cards use a thin top accent bar
plus a lightly tinted fill — not a full neon flood fill.

| Level | Owner | Visual |
|---|---|---|
| Normal | — | Category accent bar + tinted card |
| Selected | GUI click | Ink outline; keep category bar |
| Editing | MCP `focus.editing_slot` | Category-colored border + EDITING |
| Both | Same slot | Strongest (category border) |
| Bypassed | Block off | Dimmed accent + OFF |

Inspector primary bars use the inspected block’s category accent; HP ghost bars
stay neutral beige (`theme.ghost`).

**Follow Agent** (default on): Inspector tracks `editing_slot`. A user click pins that
block and turns Follow off until the checkbox is re-enabled.

## Inspector

Shows `chain[selected_slot].params` from the MCP cache (all blocks carry params).

Bars only when the value is in 0..1 or the row carries `min`/`max`. Otherwise show
the number (and flash on change) without a fake 0–1 clamp.

### HP lag bars

Driven by **change events**, not by every poll diff:

1. Baseline hydrate → set bars, **no** lag animation.
2. New event `revision` → primary jumps to `to`, ghost eases from `from` (~500–700 ms).
3. Same revision re-polled → **no** restart; in-flight animation is not snapped.
4. Missing / out-of-range `from`→`to` → number only, no HP bar animation.

## Persistence badges

`CACHED` | `DEVICE APPLIED` | `DIRTY` | `SAVED` | `STALE` — meanings in
[monitor-architecture.md](monitor-architecture.md). Never mark Saved on a parameter write.

## Interaction

- Click block → local Selected only (no USB, no MCP write).
- No reorder / bypass / save controls.
