from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Stylograph inference HTTP service")
    parser.add_argument("--config", type=Path, default=Path("configs/stylograph_service.yaml"))
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--reload", action="store_true", default=False)
    parser.add_argument("--no-reload", action="store_false", dest="reload")
    args = parser.parse_args()

    os.environ["STYLOGRAPH_CONFIG"] = str(args.config)

    from stylograph.config import load_config

    cfg = load_config(args.config)
    service_cfg = cfg.get("service", {})

    host = args.host or service_cfg.get("host", "0.0.0.0")
    port = args.port or int(service_cfg.get("port", 8090))
    reload = args.reload if args.reload else bool(service_cfg.get("reload", False))

    logging.getLogger("stylograph.service").setLevel(logging.INFO)

    uvicorn.run(
        "stylograph.service.app:create_app",
        factory=True,
        host=host,
        port=port,
        reload=reload,
        reload_dirs=["src"] if reload else None,
        log_level="info",
    )


if __name__ == "__main__":
    main()
