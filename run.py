"""Run the whole project end to end.

1. Generate the synthetic test video and ground truth.
2. Run the detection pipeline (annotated video + metrics CSV + summary).
3. Draw the figures.
4. Build the whitepaper PDF.
5. Build the results dashboard.

Usage: python run.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "src"))

from generate_video import generate_video
from make_dashboard import build as build_dashboard
from make_figures import make_figures
from make_whitepaper import build as build_whitepaper
from pipeline import run_pipeline


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(root, "data")
    out_dir = os.path.join(root, "output")
    figures_dir = os.path.join(out_dir, "figures")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    video = os.path.join(data_dir, "input_video.mp4")
    gt = os.path.join(data_dir, "ground_truth.csv")
    print("Step 1: generating test video...")
    n = generate_video(video, gt)
    print("  %d frames written" % n)

    print("Step 2: running the pipeline...")
    summary = run_pipeline(
        video,
        os.path.join(out_dir, "annotated.mp4"),
        os.path.join(out_dir, "metrics.csv"),
        os.path.join(out_dir, "summary.json"),
        gt)
    print("  Effective FPS: %.2f, mean precision: %.4f, mean recall: %.4f" % (
        summary["effective_fps"], summary["mean_precision"],
        summary["mean_recall"]))

    print("Step 3: drawing figures...")
    make_figures(os.path.join(out_dir, "metrics.csv"),
                 os.path.join(out_dir, "summary.json"), figures_dir)

    print("Step 4: building the whitepaper...")
    build_whitepaper(os.path.join(out_dir, "summary.json"), figures_dir,
                     os.path.join(out_dir, "whitepaper.pdf"))

    print("Step 5: building the results dashboard...")
    build_dashboard(os.path.join(out_dir, "summary.json"), figures_dir,
                    os.path.join(out_dir, "annotated.mp4"),
                    os.path.join(out_dir, "results_dashboard.html"))

    print("\nDone. Outputs in", out_dir)
    with open(os.path.join(out_dir, "summary.json")) as f:
        print(json.dumps(json.load(f), indent=2))


if __name__ == "__main__":
    main()
