"""Results dashboard: a single clean HTML page.

Black background, deep red accents, metric cards, charts, sample frames
and the summary tables. All numbers come from output/summary.json.
"""

import json
import os
from string import Template

import cv2


def extract_frames(video_path, out_dir, frames):
    """Save still frames from the annotated video for the dashboard."""
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    saved = []
    for number in frames:
        if number >= total:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, number)
        ok, frame = cap.read()
        if not ok:
            continue
        path = os.path.join(out_dir, "sample_%03d.png" % number)
        cv2.imwrite(path, frame)
        saved.append((number, os.path.basename(path)))
    cap.release()
    return saved


def build(summary_path, figures_dir, video_path, out_path):
    with open(summary_path) as f:
        sm = json.load(f)
    samples = extract_frames(video_path, figures_dir, [30, 150, 270])
    cards = [
        ("Effective throughput", "%.2f FPS" % sm["effective_fps"]),
        ("Mean frame time", "%.2f ms" % sm["mean_time_ms"]),
        ("Median frame time", "%.2f ms" % sm["median_time_ms"]),
        ("Mean precision", "%.4f" % sm["mean_precision"]),
        ("Mean recall", "%.4f" % sm["mean_recall"]),
        ("Exact-match frames",
         "%d of %d (%.1f%%)" % (sm["exact_match_frames"], sm["frames"],
                                100 * sm["exact_match_rate"])),
        ("Mean objects / frame", "%.2f of 6" % sm["mean_detected"]),
        ("Frames processed", "%d" % sm["frames"]),
    ]
    card_html = "".join(
        '<div class="card"><div class="value">%s</div>'
        '<div class="label">%s</div></div>' % (value, label)
        for label, value in cards)
    sample_html = "".join(
        '<figure><img src="figures/%s" alt="Annotated frame %d">'
        "<figcaption>Annotated frame %d</figcaption></figure>"
        % (name, number, number) for number, name in samples)
    html_template = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CV Object Detector, Results</title>
<style>
  body { margin: 0; background: #0d0d0d; color: #f2f2f2;
         font-family: "Segoe UI", Helvetica, Arial, sans-serif; }
  .wrap { max-width: 960px; margin: 0 auto; padding: 40px 20px 60px; }
  header { border-bottom: 2px solid #8B1A1A; padding-bottom: 18px;
           margin-bottom: 28px; }
  h1 { font-size: 28px; margin: 0 0 8px; font-weight: 700; }
  h2 { font-size: 19px; margin: 36px 0 12px; color: #f2f2f2;
       border-left: 4px solid #8B1A1A; padding-left: 10px; }
  p.sub { color: #9a9a9a; margin: 0; font-size: 15px; line-height: 1.5; }
  .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
  .card { background: #161616; border: 1px solid #2a2a2a;
          border-radius: 8px; padding: 18px 14px; }
  .card .value { font-size: 24px; font-weight: 700; color: #ffffff; }
  .card .label { font-size: 13px; color: #9a9a9a; margin-top: 6px; }
  table { width: 100%; border-collapse: collapse; font-size: 14px;
          background: #161616; }
  th, td { text-align: left; padding: 10px 12px;
           border-bottom: 1px solid #2a2a2a; }
  th { background: #1f1f1f; color: #ffffff; }
  td.num { text-align: right; }
  figure { margin: 0 0 20px; }
  figure img { width: 100%; border-radius: 8px;
               border: 1px solid #2a2a2a; display: block; }
  figcaption { color: #9a9a9a; font-size: 13px; margin-top: 8px;
               text-align: center; }
  .samples { display: grid; grid-template-columns: repeat(3, 1fr);
             gap: 12px; }
  .samples figure img { aspect-ratio: 4 / 3; object-fit: cover; }
  .note { color: #9a9a9a; font-size: 13px; line-height: 1.6;
          border-top: 1px solid #2a2a2a; margin-top: 40px; padding-top: 16px; }
  a { color: #e06565; }
</style>
</head>
<body>
<div class="wrap">
<header>
<h1>CV Object Detector and Frame-By-Frame Segmenter</h1>
<p class="sub">Real-time contour extraction, shape classification and per-frame
inference measurement with OpenCV. Malahil Ghauri, BS Artificial
Intelligence, The Islamia University of Bahawalpur. December 2026.</p>
</header>

<h2>Measured results</h2>
<div class="grid">$card_html</div>

<h2>Per-class detection</h2>
<table>
<tr><th>Class</th><th>True per frame</th><th>Mean detected</th></tr>
<tr><td>Circle</td><td>2</td><td class="num">$mean_circles</td></tr>
<tr><td>Rectangle</td><td>2</td><td class="num">$mean_circles</td></tr>
<tr><td>Triangle</td><td>2</td><td class="num">$mean_circles</td></tr>
<tr><td>Other</td><td>0</td><td class="num">$mean_circles</td></tr>
</table>

<h2>Time per pipeline stage</h2>
<table>
<tr><th>Stage</th><th>Mean time per frame</th></tr>
<tr><td>Gaussian blur</td><td class="num">$mean_blur_ms ms</td></tr>
<tr><td>Adaptive threshold and opening</td><td class="num">$mean_threshold_ms ms</td></tr>
<tr><td>Contour detection and classification</td><td class="num">$mean_detect_ms ms</td></tr>
<tr><td>Overlay and video write</td><td class="num">$mean_overlay_ms ms</td></tr>
<tr><td><b>Total</b></td><td class="num"><b>$mean_time_ms ms</b></td></tr>
</table>

<h2>Processing speed per frame</h2>
<figure><img src="figures/fps_over_time.png" alt="FPS per frame">
<figcaption>Frames per second for every frame, dashed line is the mean.</figcaption></figure>

<h2>Objects detected per frame</h2>
<figure><img src="figures/counts_over_time.png" alt="Counts per frame">
<figcaption>Detected objects against the ground truth of 6 per frame.</figcaption></figure>

<h2>Sample annotated frames</h2>
<div class="samples">$sample_html</div>

<p class="note">Method: Gaussian blur (5 by 5), adaptive Gaussian threshold
(block 51, C 8), morphological opening, external contours filtered by area
(400 to 25000 pixels), shape classification by polygon vertices and
circularity. Evaluated on a synthetic 10 second video, $frames frames at $resolution,
with exact ground truth (6 shapes per frame). All numbers on this page are
measured from the real run; the per-frame data is in
<a href="metrics.csv">metrics.csv</a> and the full evaluation is in the
<a href="whitepaper.pdf">whitepaper (PDF)</a>. The annotated video is
<a href="annotated.mp4">annotated.mp4</a>.</p>
</div>
</body>
</html>
"""  # end of the HTML template
    html = Template(html_template).substitute(
        card_html=card_html,
        mean_circles="%.2f" % sm["mean_circles"],
        mean_rectangles="%.2f" % sm["mean_rectangles"],
        mean_triangles="%.2f" % sm["mean_triangles"],
        mean_other="%.2f" % sm["mean_other"],
        mean_blur_ms="%.2f" % sm["mean_blur_ms"],
        mean_threshold_ms="%.2f" % sm["mean_threshold_ms"],
        mean_detect_ms="%.2f" % sm["mean_detect_ms"],
        mean_overlay_ms="%.2f" % sm["mean_overlay_ms"],
        mean_time_ms="%.2f" % sm["mean_time_ms"],
        sample_html=sample_html,
        frames=sm["frames"],
        resolution=sm["resolution"])
    with open(out_path, "w") as f:
        f.write(html)
    print("Dashboard written to", out_path)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    build(os.path.join(root, "output", "summary.json"),
          os.path.join(root, "output", "figures"),
          os.path.join(root, "output", "annotated.mp4"),
          os.path.join(root, "output", "results_dashboard.html"))
