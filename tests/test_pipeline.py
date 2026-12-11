"""Tests for the CV object detector pipeline.

Run: .venv/bin/python -m pytest tests/ -v
"""

import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))

from generate_video import generate_video
from pipeline import classify_contour, run_pipeline


def draw_shape(kind):
    """A single clean shape on a light background, as a contour."""
    img = np.full((200, 200), 210, dtype=np.uint8)
    if kind == "circle":
        cv2.circle(img, (100, 100), 40, 40, -1)
    elif kind == "rectangle":
        cv2.rectangle(img, (60, 75), (140, 125), 40, -1)
    else:
        pts = np.array([[100, 55], [60, 145], [140, 145]], np.int32)
        cv2.fillPoly(img, [pts], 40)
    _, binary = cv2.threshold(img, 150, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    assert len(contours) == 1
    return contours[0]


def test_classify_circle():
    assert classify_contour(draw_shape("circle")) == "circle"


def test_classify_rectangle():
    assert classify_contour(draw_shape("rectangle")) == "rectangle"


def test_classify_triangle():
    assert classify_contour(draw_shape("triangle")) == "triangle"


def test_generate_video_ground_truth(tmp_path):
    video = str(tmp_path / "test.mp4")
    gt = str(tmp_path / "gt.csv")
    n = generate_video(video, gt, n_frames=30)
    assert n == 30
    assert os.path.exists(video)
    with open(gt, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 30
    assert all(int(r["gt_total"]) == 6 for r in rows)


def test_pipeline_end_to_end(tmp_path):
    video = str(tmp_path / "test.mp4")
    gt = str(tmp_path / "gt.csv")
    generate_video(video, gt, n_frames=30)
    out_video = str(tmp_path / "annotated.mp4")
    metrics = str(tmp_path / "metrics.csv")
    summary_path = str(tmp_path / "summary.json")
    summary = run_pipeline(video, out_video, metrics, summary_path, gt)
    assert os.path.exists(out_video)
    assert os.path.exists(metrics)
    with open(metrics, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 30
    assert summary["frames"] == 30
    assert summary["mean_fps"] > 5
    assert 0 <= summary["mean_detected"] <= 6
    assert 0.0 <= summary["mean_precision"] <= 1.0
    assert 0.0 <= summary["mean_recall"] <= 1.0
    assert summary["mean_recall"] > 0.5
