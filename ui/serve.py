"""
Standalone static HTTP server for the DuplexKit Web UI.

Serves `ui/` static assets plus `/ui-config.json` (derived from `config.toml`)
so the browser knows the default DuplexKit API Server base URL.
"""

from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any

from duplex_kit.config import load_config

UI_DIR = Path(__file__).resolve().parent


def make_handler(api_base_url: str) -> type[SimpleHTTPRequestHandler]:
    class _UIHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(UI_DIR), **kwargs)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.split("?", 1)[0] == "/ui-config.json":
                payload = json.dumps({"api_base_url": api_base_url}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
                return
            super().do_GET()

    return _UIHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="DuplexKit Standalone Web UI Server")
    parser.add_argument("--config", type=str, default=None, help="Path to config.toml")
    parser.add_argument("--host", type=str, default=None, help="Bind host (overrides config.toml)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (overrides config.toml)")
    parser.add_argument("--api-url", type=str, default=None, help="Default DuplexKit API server URL")
    args = parser.parse_args()

    cfg = load_config(args.config)
    host = args.host or cfg.ui.host
    port = args.port or cfg.ui.port
    api_url = (args.api_url or cfg.ui.api_base_url).rstrip("/")

    server = ThreadingHTTPServer((host, port), make_handler(api_url))
    print(f"[DuplexKit UI] Open http://{host}:{port} in your browser (API: {api_url})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
