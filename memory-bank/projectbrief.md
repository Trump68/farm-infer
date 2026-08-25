# Project Brief — Stylograph

Standalone **inference-only** package for the Stylograph U-Net (typography style maps from document page images).

Extracted from TypoExtract ([stylograph_train](https://git.nic.etu/farmadoc/ai-prototypes/stylograph_train)); excludes training, synthetic data generation, viewer, contextograph, and size-class models.

## Goals

- Load Stylograph checkpoint (local or Hugging Face `ros42/stylograph`)
- Run full-page inference → 5-channel mask (F, B, I, U, Size) at stride 4
- Aggregate styles per bbox → `style_code` (e.g. `T12-B`)
- Serve HTTP API on port 8090 with FIFO queue

## Non-goals

- Model training / fine-tuning
- Dataset generation
- Web viewer UI
- Other TypoExtract models
