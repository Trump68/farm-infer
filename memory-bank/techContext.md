# Tech Context

- Python ≥ 3.11
- torch / torchvision, opencv-headless, numpy, pyyaml
- FastAPI + uvicorn, prometheus-client, huggingface_hub
- Optional GPU (CUDA); CPU works with `device: cpu`
- Docker: `docker/Dockerfile` (cu121), compose service on `:8090`
- Weights: ~360MB, not in git; HF `ros42/stylograph` / `pytorch_model.pt`
