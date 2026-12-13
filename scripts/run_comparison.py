"""Ablation comparison for the contour detection pipeline.

Scope, stated exactly: all 300 frames of the synthetic video in
data/input_video.mp4 (640 by 480, 6 shapes per frame, seed 42
generation), scored against data/ground_truth.csv. Conditions:
  B0 global Otsu threshold instead of adaptive threshold
  P1 shipped pipeline: blur, adaptive threshold, morphology opening
  P2 shipped pipeline without Gaussian blur
  P3 shipped pipeline without morphology opening

Writes output/comparison.json and output/figures/comparison.png.
Run from the project root: python3 scripts/run_comparison.py
"""
import csv
import json
import os
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import pipeline  # noqa: E402


def detect_variant(frame, blur=True, morphology=True, adaptive=True):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if blur:
        gray = cv2.GaussianBlur(gray, pipeline.BLUR_KERNEL, 0)
    if adaptive:
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, pipeline.ADAPTIVE_BLOCK,
            pipeline.ADAPTIVE_C)
    else:
        _, binary = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if morphology:
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                                  pipeline.MORPH_KERNEL)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    counts = {"circle": 0, "rectangle": 0, "triangle": 0, "other": 0}
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < pipeline.MIN_AREA or area > pipeline.MAX_AREA:
            continue
        counts[pipeline.classify_contour(contour)] += 1
    return counts


CONDITIONS = [
    ("B0 global Otsu threshold", {"adaptive": False}),
    ("P1 shipped pipeline", {}),
    ("P2 no Gaussian blur", {"blur": False}),
    ("P3 no morphology opening", {"morphology": False}),
]


def main():
    gt = {}
    with open(os.path.join(ROOT, "data", "ground_truth.csv")) as f:
        for row in csv.DictReader(f):
            gt[int(row["frame"])] = {
                "circle": int(row["gt_circles"]),
                "rectangle": int(row["gt_rectangles"]),
                "triangle": int(row["gt_triangles"])}
    cap = cv2.VideoCapture(os.path.join(ROOT, "data", "input_video.mp4"))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    rows = []
    for name, kwargs in CONDITIONS:
        start = time.perf_counter()
        precisions, recalls, exact = [], [], 0
        for i, frame in enumerate(frames):
            counts = detect_variant(frame, **kwargs)
            _, _, _, precision, recall = pipeline.score(counts, gt[i])
            precisions.append(precision)
            recalls.append(recall)
            if precision == 1.0 and recall == 1.0:
                exact += 1
        elapsed = time.perf_counter() - start
        rows.append({
            "condition": name, "frames": len(frames),
            "mean_precision": round(sum(precisions) / len(frames), 4),
            "mean_recall": round(sum(recalls) / len(frames), 4),
            "exact_match_frames": exact,
            "exact_match_rate": round(exact / len(frames), 4),
            "effective_fps": round(len(frames) / elapsed, 2),
        })
    result = {"scope": "300 synthetic frames, 640 by 480, 6 shapes per "
              "frame, seed 42 generation, exact ground truth",
              "conditions": rows}
    with open(os.path.join(ROOT, "output", "comparison.json"), "w") as f:
        json.dump(result, f, indent=2)
    labels = [r["condition"].split(" ", 1)[0] for r in rows]
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - 0.2 for i in x], [r["mean_precision"] for r in rows],
           width=0.4, label="Mean precision")
    ax.bar([i + 0.2 for i in x], [r["mean_recall"] for r in rows],
           width=0.4, label="Mean recall")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score over 300 synthetic frames")
    ax.set_title("CV detector ablation, synthetic video, seed 42")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "output", "figures", "comparison.png"),
                dpi=150)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
