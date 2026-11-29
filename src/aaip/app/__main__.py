"""CLI launcher for AAIP Phase-6 Persian RTL Web Application.

Usage:
    PYTHONPATH=src python3 -m aaip.app --host 0.0.0.0 --port 7860
"""

from __future__ import annotations

import argparse
import os

import uvicorn

from aaip.app.server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch AAIP Persian RTL Full-Stack Web App")
    parser.add_argument("--host", default=os.getenv("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "7860")))
    parser.add_argument("--data-dir", default=os.getenv("AAIP_DATA_DIR", "/tmp/aaip_runtime_data"))
    parser.add_argument("--preload-docs", default=os.getenv("AAIP_PRELOAD_DOCS", ""))
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()

    application = create_app(
        data_dir=args.data_dir,
        preload_docs_dir=args.preload_docs or None,
    )
    uvicorn.run(
        application,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        proxy_headers=True,
        forwarded_allow_ips="*",
    )


if __name__ == "__main__":
    main()
