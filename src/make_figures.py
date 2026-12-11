"""Figures for the whitepaper and dashboard, drawn from metrics.csv."""

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RED = "#8B1A1A"
BLACK = "#1A1A1A"
GREY = "#666666"
LIGHT_RED = "#C0392B"


def load_metrics(metrics_path):
    rows = []
    with open(metrics_path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GREY)
    ax.spines["bottom"].set_color(GREY)
    ax.tick_params(colors=GREY, labelsize=9)
    ax.yaxis.label.set_color(BLACK)
    ax.xaxis.label.set_color(BLACK)
    ax.title.set_color(BLACK)


def make_figures(metrics_path, summary_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows = load_metrics(metrics_path)
    with open(summary_path) as f:
        summary = json.load(f)
    frames = np.array([int(r["frame"]) for r in rows])
    fps = np.array([float(r["fps"]) for r in rows])
    times = np.array([float(r["time_ms"]) for r in rows])
    detected = np.array([int(r["detected_total"]) for r in rows])
    gt = np.array([int(r["gt_total"]) for r in rows])

    plt.rcParams["font.family"] = "DejaVu Sans"

    # 1. FPS per frame
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(frames, fps, color=RED, linewidth=1.2, label="FPS per frame")
    ax.axhline(summary["effective_fps"], color=BLACK, linestyle="--",
               linewidth=1,
               label="Effective throughput %.2f FPS" % summary["effective_fps"])
    ax.set_xlabel("Frame")
    ax.set_ylabel("Frames per second")
    ax.set_title("Processing speed per frame", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, frameon=False)
    ax.set_ylim(0, max(fps) * 1.15)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fps_over_time.png"), dpi=150)
    plt.close(fig)

    # 2. Detected vs ground truth counts
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(frames, gt, color=BLACK, linestyle="--", linewidth=1.2,
            label="Ground truth (6)")
    ax.plot(frames, detected, color=RED, linewidth=1.2,
            label="Detected")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Objects")
    ax.set_title("Objects detected per frame vs ground truth",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, frameon=False)
    ax.set_ylim(0, 8)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "counts_over_time.png"), dpi=150)
    plt.close(fig)

    # 3. Frame time histogram
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(times, bins=30, color=RED, edgecolor="white", linewidth=0.5)
    ax.axvline(summary["mean_time_ms"], color=BLACK, linestyle="--",
               linewidth=1,
               label="Mean %.2f ms" % summary["mean_time_ms"])
    ax.set_xlabel("Frame processing time (ms)")
    ax.set_ylabel("Frames")
    ax.set_title("Distribution of frame processing times",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "frame_time_hist.png"), dpi=150)
    plt.close(fig)

    # 4. Mean time per pipeline stage
    stages = ["Gaussian blur", "Adaptive threshold", "Contour detection",
              "Overlay and write"]
    values = [summary["mean_blur_ms"], summary["mean_threshold_ms"],
              summary["mean_detect_ms"], summary["mean_overlay_ms"]]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.bar(stages, values, color=[GREY, RED, BLACK, "#999999"])
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                "%.2f ms" % value, ha="center", fontsize=9, color=BLACK)
    ax.set_ylabel("Mean time per frame (ms)")
    ax.set_title("Where the time goes: mean time per pipeline stage",
                 fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.3)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "stage_times.png"), dpi=150)
    plt.close(fig)
    print("Figures written to", out_dir)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    make_figures(os.path.join(root, "output", "metrics.csv"),
                 os.path.join(root, "output", "summary.json"),
                 os.path.join(root, "output", "figures"))
