"""Frame-by-frame object detection and segmentation pipeline.

Stages per frame:
1. Grayscale + Gaussian blur (5x5) to suppress sensor noise.
2. Adaptive Gaussian threshold (block 51, C 8, inverted) to separate the
   dark shapes from the light background under uneven light.
3. Morphological opening (3x3) to remove small specks.
4. External contours, filtered by pixel area (400 to 25000).
5. Shape classification from the contour polygon and circularity.
6. Overlay: bounding boxes, class labels, per-frame counts, FPS.

Every stage is timed, so the whitepaper can report where the time goes.
Detection quality is scored against the ground truth CSV: per class,
TP = min(detected, true), FP = detected above true, FN = true above
detected. Nothing is hidden: merged or missed shapes lower the score.
"""

import csv
import json
import math
import os
import time

import cv2
import numpy as np

# Pipeline settings
BLUR_KERNEL = (5, 5)
ADAPTIVE_BLOCK = 51
ADAPTIVE_C = 8
MIN_AREA = 400
MAX_AREA = 25000
MORPH_KERNEL = np.ones((3, 3), np.uint8)

# Class colours in BGR: deep red, green, blue, grey for unknown shapes
CLASS_COLOURS = {
    "circle": (50, 50, 170),
    "rectangle": (50, 130, 60),
    "triangle": (150, 70, 40),
    "other": (120, 120, 120),
}
CLASSES = ["circle", "rectangle", "triangle"]
BAR_RED = (45, 45, 180)  # deep red accent line, BGR


def classify_contour(contour):
    """Return the shape label for one contour.

    3 vertices -> triangle, 4 -> rectangle, many vertices with high
    circularity -> circle, anything else -> other.
    """
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return "other"
    approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
    vertices = len(approx)
    circularity = 4 * math.pi * area / (perimeter * perimeter)
    if vertices == 3:
        return "triangle"
    if vertices == 4:
        return "rectangle"
    if vertices >= 7 and circularity > 0.70:
        return "circle"
    if circularity > 0.85:
        return "circle"
    return "other"


def detect(frame):
    """Run stages 1 to 5 on one frame. Returns counts and stage times."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)
    t1 = time.perf_counter()
    binary = cv2.adaptiveThreshold(blurred, 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV,
                                   ADAPTIVE_BLOCK, ADAPTIVE_C)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, MORPH_KERNEL)
    t2 = time.perf_counter()
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    counts = {"circle": 0, "rectangle": 0, "triangle": 0, "other": 0}
    objects = []  # (label, contour, x, y, w, h)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < MIN_AREA or area > MAX_AREA:
            continue
        label = classify_contour(contour)
        counts[label] += 1
        x, y, w, h = cv2.boundingRect(contour)
        objects.append((label, contour, x, y, w, h))
    t3 = time.perf_counter()
    stage_times = {
        "blur_ms": (t1 - t0) * 1000,
        "threshold_ms": (t2 - t1) * 1000,
        "detect_ms": (t3 - t2) * 1000,
    }
    return objects, counts, stage_times


def overlay(frame, frame_index, n_frames, fps, counts, gt_total, objects):
    """Draw the polished overlay: top bar, labels, bottom count bar."""
    height, width = frame.shape[:2]
    out = frame.copy()
    # Top bar: dark translucent band with a deep red rule underneath
    band = out.copy()
    cv2.rectangle(band, (0, 0), (width, 44), (0, 0, 0), -1)
    cv2.addWeighted(band, 0.72, out, 0.28, 0, out)
    cv2.rectangle(out, (0, 44), (width, 47), BAR_RED, -1)
    total = counts["circle"] + counts["rectangle"] + counts["triangle"]
    left = "CV OBJECT DETECTOR"
    right = "Frame %d/%d   |   %.1f FPS   |   Objects: %d" % (
        frame_index + 1, n_frames, fps, total)
    cv2.putText(out, left, (14, 29), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, (255, 255, 255), 2, cv2.LINE_AA)
    size = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0]
    cv2.putText(out, right, (width - size[0] - 14, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
                cv2.LINE_AA)
    # Per-object boxes, contours and label chips. The chip goes above the
    # box, or below it when the box touches the top bar.
    for label, contour, x, y, w, h in objects:
        colour = CLASS_COLOURS[label]
        cv2.drawContours(out, [contour], -1, colour, 2)
        cv2.rectangle(out, (x, y), (x + w, y + h), colour, 2)
        chip_w = 12 + len(label) * 11
        if y - 22 >= 48:
            chip_y = y - 22
        else:
            chip_y = min(y + h + 4, height - 52)
        cv2.rectangle(out, (x, chip_y), (x + chip_w, chip_y + 18),
                      colour, -1)
        cv2.putText(out, label, (x + 6, chip_y + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                    cv2.LINE_AA)
    # Bottom bar: per-class counts and missed shapes
    band = out.copy()
    cv2.rectangle(band, (0, height - 34), (width, height), (0, 0, 0), -1)
    cv2.addWeighted(band, 0.72, out, 0.28, 0, out)
    missed = max(gt_total - total, 0)
    text = "Circles: %d      Rectangles: %d      Triangles: %d      Missed: %d" % (
        counts["circle"], counts["rectangle"], counts["triangle"], missed)
    cv2.putText(out, text, (14, height - 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def score(counts, gt):
    """Per-frame precision and recall against ground truth counts."""
    tp = fp = fn = 0
    for cls in CLASSES:
        det = counts[cls]
        true = gt[cls]
        tp += min(det, true)
        fp += max(det - true, 0)
        fn += max(true - det, 0)
    fp += counts["other"]
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    return tp, fp, fn, precision, recall


def run_pipeline(video_path, out_video_path, metrics_path, summary_path,
                 gt_path=None):
    """Process a whole video. Returns the summary dict."""
    gt_rows = {}
    if gt_path and os.path.exists(gt_path):
        with open(gt_path, newline="") as f:
            for row in csv.DictReader(f):
                gt_rows[int(row["frame"])] = {
                    "circle": int(row["gt_circles"]),
                    "rectangle": int(row["gt_rectangles"]),
                    "triangle": int(row["gt_triangles"]),
                }
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video " + video_path)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    os.makedirs(os.path.dirname(out_video_path), exist_ok=True)
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    writer = cv2.VideoWriter(out_video_path,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             fps_in, (width, height))
    rows = []
    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_start = time.perf_counter()
        objects, counts, stage_times = detect(frame)
        gt = gt_rows.get(frame_index, {"circle": 0, "rectangle": 0,
                                       "triangle": 0})
        gt_total = sum(gt.values())
        tp, fp, fn, precision, recall = score(counts, gt)
        total_ms = (time.perf_counter() - t_start) * 1000
        fps = 1000.0 / total_ms if total_ms > 0 else 0.0
        annotated = overlay(frame, frame_index, n_frames, fps, counts,
                            gt_total, objects)
        overlay_ms = (time.perf_counter() - t_start) * 1000 - total_ms
        writer.write(annotated)
        rows.append({
            "frame": frame_index,
            "time_ms": round(total_ms, 3),
            "fps": round(fps, 2),
            "detected_total": sum(counts[c] for c in CLASSES),
            "circles": counts["circle"],
            "rectangles": counts["rectangle"],
            "triangles": counts["triangle"],
            "other": counts["other"],
            "gt_total": gt_total,
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "blur_ms": round(stage_times["blur_ms"], 3),
            "threshold_ms": round(stage_times["threshold_ms"], 3),
            "detect_ms": round(stage_times["detect_ms"], 3),
            "overlay_ms": round(max(overlay_ms, 0.0), 3),
        })
        frame_index += 1
    cap.release()
    writer.release()

    fields = list(rows[0].keys()) if rows else []
    with open(metrics_path, "w", newline="") as f:
        writer_csv = csv.DictWriter(f, fieldnames=fields)
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    times = np.array([r["time_ms"] for r in rows])
    fpss = np.array([r["fps"] for r in rows])
    precisions = np.array([r["precision"] for r in rows])
    recalls = np.array([r["recall"] for r in rows])
    detected = np.array([r["detected_total"] for r in rows])
    exact = int(np.sum(detected == np.array([r["gt_total"] for r in rows])))
    # Effective throughput is frames divided by total time. It is the
    # honest speed number: the mean of per-frame FPS overstates throughput
    # when frame times are skewed, so both are reported.
    total_time_s = float(np.sum(times)) / 1000.0
    summary = {
        "frames": len(rows),
        "resolution": "%dx%d" % (width, height),
        "input_fps": fps_in,
        "effective_fps": round(len(rows) / total_time_s, 2),
        "mean_fps": round(float(np.mean(fpss)), 2),
        "min_fps": round(float(np.min(fpss)), 2),
        "max_fps": round(float(np.max(fpss)), 2),
        "mean_time_ms": round(float(np.mean(times)), 3),
        "median_time_ms": round(float(np.median(times)), 3),
        "min_time_ms": round(float(np.min(times)), 3),
        "max_time_ms": round(float(np.max(times)), 3),
        "std_time_ms": round(float(np.std(times)), 3),
        "slow_frames_over_50ms": int(np.sum(times > 50)),
        "mean_detected": round(float(np.mean(detected)), 3),
        "min_detected": int(np.min(detected)),
        "max_detected": int(np.max(detected)),
        "mean_precision": round(float(np.mean(precisions)), 4),
        "mean_recall": round(float(np.mean(recalls)), 4),
        "exact_match_frames": exact,
        "exact_match_rate": round(exact / max(len(rows), 1), 4),
        "mean_circles": round(float(np.mean([r["circles"] for r in rows])), 3),
        "mean_rectangles": round(float(np.mean([r["rectangles"] for r in rows])), 3),
        "mean_triangles": round(float(np.mean([r["triangles"] for r in rows])), 3),
        "mean_other": round(float(np.mean([r["other"] for r in rows])), 3),
        "mean_blur_ms": round(float(np.mean([r["blur_ms"] for r in rows])), 3),
        "mean_threshold_ms": round(float(np.mean([r["threshold_ms"] for r in rows])), 3),
        "mean_detect_ms": round(float(np.mean([r["detect_ms"] for r in rows])), 3),
        "mean_overlay_ms": round(float(np.mean([r["overlay_ms"] for r in rows])), 3),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    import argparse
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    parser = argparse.ArgumentParser(description="Run the CV pipeline")
    parser.add_argument("--input", default=os.path.join(root, "data", "input_video.mp4"))
    parser.add_argument("--output", default=os.path.join(root, "output", "annotated.mp4"))
    parser.add_argument("--metrics", default=os.path.join(root, "output", "metrics.csv"))
    parser.add_argument("--summary", default=os.path.join(root, "output", "summary.json"))
    parser.add_argument("--gt", default=os.path.join(root, "data", "ground_truth.csv"))
    args = parser.parse_args()
    summary = run_pipeline(args.input, args.output, args.metrics,
                           args.summary, args.gt)
    print("Frames:", summary["frames"])
    print("Mean FPS: %.2f (min %.2f, max %.2f)" % (
        summary["mean_fps"], summary["min_fps"], summary["max_fps"]))
    print("Mean frame time: %.3f ms (min %.3f, max %.3f)" % (
        summary["mean_time_ms"], summary["min_time_ms"], summary["max_time_ms"]))
    print("Mean precision: %.4f, mean recall: %.4f" % (
        summary["mean_precision"], summary["mean_recall"]))
