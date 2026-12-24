# Earlier Qwen4 Prototypes (`qwen4_early`)

Before our active workflow settled cleanly into [`labs/decomposition/hyperlab/`](../../labs/decomposition/hyperlab/README.md) (6B/3B M5 cores) and [`labs/unified_smooth_lab/`](../../labs/unified_smooth_lab/README.md) (pure-BF16 GPU promotion), we ran a flurry of fast Qwen4-35B experiments here.

## What Happened Here

These 15 sub-labs tested early pieces of the puzzle—zero-text activation streaming (`zero_text_stream`), early Mac iteration (`fast_mac_lab`), routing pathway tracing (`pathways`), early purification campaigns (`purification_campaign`, `rcm_recovery`, `vector_purify_lab`), and first standalone ship attempts (`friday_core`, `friday_ship_track`).

The techniques that survived real transcript checks graduated into [`labs/`](../../labs/README.md). The ones that turned out to be dead ends—or got superseded by cleaner unified math—live here for reference.

**Status:** Read-only archive. Start new Qwen4 work in [`labs/decomposition/hyperlab/`](../../labs/decomposition/hyperlab/README.md) instead.
