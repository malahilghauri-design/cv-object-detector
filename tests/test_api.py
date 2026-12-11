"""Tests for the detector HTTP API.

Small synthetic images only. The full video pipeline is not run here.
Run: .venv/bin/python -m pytest tests/ -q
"""

import io
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                ".."))

from api import create_app  # noqa: E402

READ = {"X-API-Key": "test-read-key"}
ADMIN = {"X-API-Key": "test-admin-key"}


@pytest.fixture()
def client():
    app = create_app(read_key="test-read-key", admin_key="test-admin-key")
    app.config["TESTING"] = True
    return app.test_client()


def shape_image_bytes():
    """One circle, one rectangle and one triangle on a light ground."""
    img = np.full((240, 320, 3), 210, dtype=np.uint8)
    cv2.circle(img, (60, 60), 35, (40, 40, 40), -1)
    cv2.rectangle(img, (130, 30), (200, 90), (40, 40, 40), -1)
    points = np.array([[260, 30], [225, 95], [295, 95]], np.int32)
    cv2.fillPoly(img, [points], (40, 40, 40))
    ok, buffer = cv2.imencode(".png", img)
    assert ok
    return buffer.tobytes()


def post_image(client, data, filename="frame.png", headers=READ):
    return client.post(
        "/api/detect",
        data={"image": (io.BytesIO(data), filename)},
        headers=headers, content_type="multipart/form-data")


def test_health_is_public(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_detect_returns_detections(client):
    response = post_image(client, shape_image_bytes())
    assert response.status_code == 200
    body = response.get_json()
    assert body["count"] == 3
    assert body["counts"]["circle"] == 1
    assert body["counts"]["rectangle"] == 1
    assert body["counts"]["triangle"] == 1
    assert body["image"] == {"width": 320, "height": 240}
    assert body["timing_ms"] >= 0
    for detection in body["detections"]:
        assert detection["label"] in {"circle", "rectangle", "triangle",
                                      "other"}
        assert detection["width"] > 0 and detection["height"] > 0


def test_detect_allows_admin_key(client):
    response = post_image(client, shape_image_bytes(), headers=ADMIN)
    assert response.status_code == 200


def test_detect_without_key_is_401(client):
    response = client.post(
        "/api/detect",
        data={"image": (io.BytesIO(shape_image_bytes()), "frame.png")},
        content_type="multipart/form-data")
    assert response.status_code == 401
    assert "error" in response.get_json()


def test_detect_with_wrong_key_is_401(client):
    response = post_image(client, shape_image_bytes(),
                          headers={"X-API-Key": "wrong-key"})
    assert response.status_code == 401


def test_metrics_requires_admin(client):
    assert client.get("/api/metrics").status_code == 401
    assert client.get("/api/metrics", headers=READ).status_code == 403
    response = client.get("/api/metrics", headers=ADMIN)
    assert response.status_code == 200
    body = response.get_json()
    assert body["effective_fps"] == 126.58
    assert body["mean_precision"] == 0.8914
    assert body["mean_recall"] == 0.824
    assert body["exact_match_frames"] == 158
    assert body["frames"] == 300


def test_non_image_upload_is_rejected(client):
    response = post_image(client, b"this is not an image at all")
    assert response.status_code == 400


def test_wrong_extension_is_rejected(client):
    response = post_image(client, shape_image_bytes(), filename="frame.exe")
    assert response.status_code == 400


def test_missing_file_is_rejected(client):
    response = client.post("/api/detect", data={}, headers=READ,
                           content_type="multipart/form-data")
    assert response.status_code == 400


def test_oversized_upload_is_rejected():
    app = create_app(read_key="test-read-key", admin_key="test-admin-key",
                     max_upload_bytes=1024)
    app.config["TESTING"] = True
    small_client = app.test_client()
    response = post_image(small_client, shape_image_bytes())
    assert response.status_code == 413


def test_traversal_filename_is_handled_safely(client):
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    response = post_image(client, shape_image_bytes(),
                          filename="../../evil.png")
    assert response.status_code == 200
    assert not os.path.exists(os.path.join(root, "evil.png"))
    assert not os.path.exists(os.path.join(os.path.dirname(root),
                                           "evil.png"))


def test_too_small_image_is_rejected(client):
    img = np.full((16, 16, 3), 210, dtype=np.uint8)
    ok, buffer = cv2.imencode(".png", img)
    assert ok
    response = post_image(client, buffer.tobytes())
    assert response.status_code == 400


def test_too_wide_image_is_rejected(client):
    img = np.full((64, 4100, 3), 210, dtype=np.uint8)
    ok, buffer = cv2.imencode(".png", img)
    assert ok
    response = post_image(client, buffer.tobytes())
    assert response.status_code == 400


def test_security_headers_present(client):
    for response in (client.get("/health"),
                     client.get("/api/metrics"),
                     post_image(client, b"not an image")):
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["X-Frame-Options"] == "DENY"
        assert "frame-ancestors 'none'" in (
            response.headers["Content-Security-Policy"])
        assert response.headers["Cache-Control"] == "no-store"


def test_rate_limit_returns_429():
    app = create_app(read_key="test-read-key", admin_key="test-admin-key",
                     rate_limit_per_minute=2)
    app.config["TESTING"] = True
    limited = app.test_client()
    assert limited.get("/api/metrics", headers=ADMIN).status_code == 200
    assert limited.get("/api/metrics", headers=ADMIN).status_code == 200
    assert limited.get("/api/metrics", headers=ADMIN).status_code == 429
    # Health stays available while the limiter is saturated.
    assert limited.get("/health").status_code == 200
