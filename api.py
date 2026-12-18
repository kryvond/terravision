"""TerraVision inference API (Kryvond Space).

Standard-library HTTP server, no extra dependencies:

    python api.py [--host 127.0.0.1] [--port 8000] [--model models/terravision_model.pkl]

    GET  /health            -> {"status": "ok", ...}
    POST /predict           -> body: raw 13-band GeoTIFF bytes
                               returns JSON prediction (calibrated confidence)
    POST /predict?geojson=1 -> returns a GeoJSON Feature (UTM polygon)

Prototype inference surface for local/demo use; put a real gateway, auth
and rate limiting in front of it before any public deployment.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import terravision as tv

MODEL = None
META: dict = {}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802 - http.server API
        if urlparse(self.path).path == "/health":
            self._send(200, {"status": "ok", "classes": META.get("classes", []),
                             "calibrated": "temperature" in META})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/predict":
            return self._send(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length") or 0)
        if length > 10 * 1024 * 1024:  # 10 MB cap
            self._send(413, {"error": "request body too large (max 10 MB)"}); return
        if not length:
            return self._send(400, {"error": "empty body: send GeoTIFF bytes"})
        data = self.rfile.read(length)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as f:
                f.write(data)
                tmp = Path(f.name)
            result = tv.predict_tile(MODEL, META["classes"], tv.load_tile(tmp),
                                     temperature=META.get("temperature", 1.0))
            if parse_qs(parsed.query).get("geojson"):
                result = tv.prediction_geojson(result, tv.tile_georeference(tmp))
            self._send(200, result)
        except Exception as exc:  # bad tile, wrong bands, unreadable TIFF
            self._send(400, {"error": f"{type(exc).__name__}: {exc}"})
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def log_message(self, *args):  # keep demo output clean
        pass


def main() -> None:
    global MODEL, META
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="models/terravision_model.pkl")
    args = ap.parse_args()
    MODEL, META = tv.load_model(args.model)
    print(f"TerraVision API on http://{args.host}:{args.port} "
          f"(POST /predict with GeoTIFF bytes)")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
