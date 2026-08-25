# System Patterns

- Package layout: `src/stylograph/` (setuptools)
- Model: `UNet` with separate BIU + Size heads; `output_stride = downsample_factor` (4)
- Checkpoint load: `torch.load` → `cfg` from ckpt or `configs/default.yaml` → `build_model`
- HF fallback: `hub.ensure_checkpoint` copies into local path
- Service: FastAPI lifespan loads engine once; `InferenceQueue` serializes GPU work
- Aggregation: mean over pixels with F > 0.05; BIU hard-threshold then mean fraction
