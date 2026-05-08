"""
Serve the live-trading dashboard as a real webpage.

Uses Python's built-in http.server — no extra dependencies.  Opens
your default browser on http://localhost:8000/web/

Run from the from_scratch/ directory in a separate terminal from
live_trading.py:

    python serve_dashboard.py

The browser polls /state/live_state.json every 2 seconds, which
live_trading.py rewrites every loop iteration.  Closing the page
doesn't stop trading — they're decoupled processes.
"""

import http.server
import json
import socketserver
import webbrowser
from functools import partial
from pathlib import Path

PORT = 8005
ROOT = Path(__file__).parent.resolve()
CONFIG_PATH = ROOT / "config" / "config.json"


def _deep_merge(target: dict, source: dict) -> None:
    """Recursively merge `source` into `target` in place."""
    for key, val in source.items():
        if isinstance(val, dict) and isinstance(target.get(key), dict):
            _deep_merge(target[key], val)
        else:
            target[key] = val


class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    """Add no-cache headers so the browser always re-fetches state.
    Also accepts POST to /api/config for live config edits."""

    def do_POST(self):
        if self.path != "/api/config":
            self.send_response(404)
            self.end_headers()
            return

        # Read JSON body.
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length).decode("utf-8")
            update = json.loads(body)
        except (ValueError, json.JSONDecodeError) as e:
            self._json_response(400, {"error": f"bad request: {e}"})
            return

        # Load current config, merge update, write back atomically.
        try:
            with open(CONFIG_PATH) as f:
                current = json.load(f)
            _deep_merge(current, update)

            tmp = CONFIG_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(current, indent=2))
            tmp.replace(CONFIG_PATH)

            self._json_response(200, {"status": "ok", "applied": update})
        except Exception as e:
            self._json_response(500, {"error": f"server error: {e}"})

    def _json_response(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def log_message(self, format, *args):
        # Quiet down the per-request log spam.
        if "/state/" not in self.path:
            super().log_message(format, *args)


def main():
    # Serve files from the project root so both /web/index.html and
    # /state/live_state.json are reachable via the same origin.
    handler = partial(NoCacheHandler, directory=str(ROOT))

    url = f"http://localhost:{PORT}/web/"
    with socketserver.TCPServer(("", PORT), handler) as httpd:
        httpd.allow_reuse_address = True
        print(f"Dashboard:  {url}")
        print(f"Serving:    {ROOT}")
        print("Press Ctrl+C to stop.")
        try:
            webbrowser.open(url)
        except Exception:
            pass
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down.")


if __name__ == "__main__":
    main()
