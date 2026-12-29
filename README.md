# PodgoAI

**Control your Line 6 POD Go from an AI chat.**

Ask your MCP client to show your signal chain or adjust a knob in the edit buffer. PodgoAI connects over USB on Windows, and the read-only Monitor shows what changes.

![Illustrated demo of an AI agent lowering Delay Mix in PodgoAI Monitor](docs/img/monitor-demo.gif)

*Illustrated demo. The agent lowers Delay Mix to 25% in the edit buffer.*

## Try it on Windows

1. Connect your POD Go over USB and close POD Go Edit. Follow the [installation guide](INSTALL.md).
2. Connect your MCP client to `http://127.0.0.1:8765/mcp`.
3. Ask **“Show my current preset and tell me which blocks are bypassed.”**

After adding the required model data, try **“Set Delay Mix to 25% in the edit buffer.”** The agent asks once before saving unless you already approved that save. Direct tool calls can save immediately.

## What you need

This repository provides source code. Listing and recalling presets work without extra device data. Model-aware editing and several experiment workflows require local catalog files or the default preset template. Follow the [local data guide](docs/local-device-data.md) for the files each feature needs.

For A/B comparisons, run `podgo-record`, select your POD Go if prompted, and hold the transport button for three seconds to start recording. Play, then stop. Give the agent your take ID to reuse its DI.

## Learn more

[Feature status](docs/feature-status.md) · [MCP tools](docs/mcp-tools.md) · [Write safety](docs/write-state-model.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)

PodgoAI is an independent project. It is not affiliated with Line 6 or Yamaha Guitar Group.
