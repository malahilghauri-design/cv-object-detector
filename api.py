"""HTTP API for the CV object detector.

Endpoints:
    GET  /health        Public health check.
    POST /api/detect    Detect shapes in one uploaded image. Read or
                        admin key required.
    GET  /api/metrics   Stored run summary from output/summary.json.
                        Admin key required.

Keys come from the DETECTOR_READ_KEY and DETECTOR_ADMIN_KEY environment
variables. The defaults below are for local development only and must be
replaced before any shared or public deployment. Uploaded images are
decoded and processed in memory. Nothing uploaded is written to disk.
"""

import collections
import hmac
import json
import os
import sys
import threading
import time

import cv2
import numpy as np
from flask import Flask, jsonify, request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "src"))
from pipeline import detect  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
SUMMARY_PATH = os.path.join(ROOT, "output", "summary.json")

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MIN_WIDTH = 32
MIN_HEIGHT = 32
MAX_WIDTH = 4096
MAX_HEIGHT = 4096
MAX_PIXELS = 16 * 1024 * 1024
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
# Magic byte prefixes for the allowed formats. The decoded image is the
# real check; these reject obvious non-images before decoding.
MAGIC_PREFIXES = (
    b"\x89PNG\r\n\x1a\n",   # PNG
    b"\xff\xd8\xff",        # JPEG
    b"BM",                  # BMP
)


def _is_webp(data):
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"


def _looks_like_image(data):
    return data.startswith(MAGIC_PREFIXES) or _is_webp(data)


class RateLimiter:
    """Simple in-memory sliding window limiter, per client address."""

    def __init__(self, limit_per_minute):
        self.limit = limit_per_minute
        self.hits = collections.defaultdict(collections.deque)
        self.lock = threading.Lock()

    def allow(self, client):
        now = time.monotonic()
        with self.lock:
            window = self.hits[client]
            while window and window[0] <= now - 60:
                window.popleft()
            if len(window) >= self.limit:
                return False
            window.append(now)
            return True


def create_app(read_key=None, admin_key=None, max_upload_bytes=None,
               rate_limit_per_minute=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = (
        max_upload_bytes if max_upload_bytes is not None
        else MAX_UPLOAD_BYTES)
    keys = {
        "read": read_key or os.environ.get(
            "DETECTOR_READ_KEY", "dev-read-key-change-me"),
        "admin": admin_key or os.environ.get(
            "DETECTOR_ADMIN_KEY", "dev-admin-key-change-me"),
    }
    limit = rate_limit_per_minute
    if limit is None:
        limit = int(os.environ.get("DETECTOR_RATE_LIMIT_PER_MINUTE", "120"))
    limiter = RateLimiter(limit)

    def error(status, message):
        return jsonify({"error": message}), status

    def role():
        """Return 'admin', 'read', or None for the presented key."""
        presented = request.headers.get("X-API-Key", "")
        if not presented:
            return None
        if hmac.compare_digest(presented, keys["admin"]):
            return "admin"
        if hmac.compare_digest(presented, keys["read"]):
            return "read"
        return None

    @app.before_request
    def check_rate_limit():
        if request.path == "/health":
            return None
        if not limiter.allow(request.remote_addr or "unknown"):
            return error(429, "Too many requests.")
        return None

    @app.after_request
    def security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; frame-ancestors 'none'")
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok", "service": "cv-object-detector"})

    @app.route("/api/detect", methods=["POST"])
    @app.route("/detect", methods=["POST"])
    def detect_route():
        if role() is None:
            return error(401, "A valid API key is required.")
        upload = request.files.get("image") or request.files.get("file")
        if upload is None:
            return error(400, "An image file is required.")
        # The client filename is never used on disk. Only its extension
        # is checked, so a traversal style name has no effect.
        extension = os.path.splitext(upload.filename or "")[1].lower()
        if extension and extension not in ALLOWED_EXTENSIONS:
            return error(400, "Unsupported image type.")
        data = upload.read()
        if not data:
            return error(400, "An image file is required.")
        if len(data) > app.config["MAX_CONTENT_LENGTH"]:
            return error(413, "The uploaded file is too large.")
        if not _looks_like_image(data):
            return error(400, "The uploaded file is not a supported image.")
        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                             cv2.IMREAD_COLOR)
        if frame is None:
            return error(400, "The uploaded file is not a supported image.")
        height, width = frame.shape[:2]
        if (width < MIN_WIDTH or height < MIN_HEIGHT
                or width > MAX_WIDTH or height > MAX_HEIGHT
                or width * height > MAX_PIXELS):
            return error(400, "Image dimensions are out of range.")
        started = time.perf_counter()
        objects, counts, stage_times = detect(frame)
        timing_ms = (time.perf_counter() - started) * 1000
        detections = [
            {"label": label, "x": int(x), "y": int(y),
             "width": int(w), "height": int(h)}
            for label, _contour, x, y, w, h in objects
        ]
        return jsonify({
            "count": len(detections),
            "counts": counts,
            "detections": detections,
            "image": {"width": int(width), "height": int(height)},
            "timing_ms": round(timing_ms, 3),
            "stage_times_ms": {name: round(value, 3)
                               for name, value in stage_times.items()},
        })

    @app.route("/api/metrics", methods=["GET"])
    @app.route("/metrics", methods=["GET"])
    @app.route("/api/summary", methods=["GET"])
    def metrics_route():
        current = role()
        if current is None:
            return error(401, "A valid API key is required.")
        if current != "admin":
            return error(403, "Admin access is required.")
        try:
            with open(SUMMARY_PATH) as handle:
                summary = json.load(handle)
        except (OSError, ValueError):
            return error(503, "Metrics are not available.")
        return jsonify(summary)

    @app.errorhandler(400)
    def bad_request(_err):
        return error(400, "Bad request.")

    @app.errorhandler(404)
    def not_found(_err):
        return error(404, "Not found.")

    @app.errorhandler(405)
    def method_not_allowed(_err):
        return error(405, "Method not allowed.")

    @app.errorhandler(413)
    def too_large(_err):
        return error(413, "The uploaded file is too large.")

    @app.errorhandler(500)
    def server_error(_err):
        return error(500, "Internal server error.")

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port)
