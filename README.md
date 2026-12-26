# Computer Vision Object Detector and Frame-By-Frame Segmenter Pipeline

A real-time computer vision pipeline that extracts and tracks target
contours in a video stream, classifies them by shape, and measures its own
performance frame by frame. Built with OpenCV, fully offline, no learned
model and no external service.

Author: Malahil Ghauri, BS Artificial Intelligence, The Islamia University
of Bahawalpur, Pakistan. December 2026.

## Headline comparison

Question: which pipeline stages earn their place? Ablation run
12 December 2026 with `python3 scripts/run_comparison.py` on all 300
frames of the synthetic video (640 by 480, 6 shapes per frame, seed
42 generation, exact ground truth). Full data:
`output/comparison.json`. Figure: `output/figures/comparison.png`.

| Condition | Mean precision | Mean recall | Exact match frames | Effective FPS in ablation run |
| --- | --- | --- | --- | --- |
| B0 global Otsu threshold | 0.8890 | 0.8156 | 153/300 | 65.37 |
| P1 shipped pipeline | 0.8914 | 0.8239 | 158/300 | 28.86 |
| P2 no Gaussian blur | 0.8909 | 0.8222 | 155/300 | 39.42 |
| P3 no morphology opening | 0.8897 | 0.8206 | 155/300 | 38.06 |

Honest reading: the shipped pipeline is the most accurate condition
and also the slowest in this run. The accuracy gaps are small, under
1 point of recall against every ablation. Ablation timing was
measured on a shared machine with other work running, so it is not
comparable with the 126.58 FPS headline throughput from the original
run in `output/summary.json`. Accuracy is deterministic on this
video and does reproduce. Claims and evidence:
`docs/CLAIMS_LEDGER.md`. Reproduction steps: `REPRODUCIBILITY.md`.

## Demo

Open `demo/index.html` locally, or view the raw file at
https://raw.githubusercontent.com/malahilghauri-design/cv-object-detector/main/demo/index.html
The demo replays the recorded ablation below; it does not run the detector live.

## What it does

Given a video, the pipeline:

1. Converts each frame to greyscale and applies a Gaussian blur (5 by 5).
2. Applies adaptive Gaussian thresholding (block 51, C 8, inverted) so
   dark shapes separate from a light background under uneven light.
3. Applies morphological opening (3 by 3) to remove specks.
4. Extracts external contours and filters them by pixel area
   (400 to 25000 pixels).
5. Classifies each contour by shape: 3 vertices is a triangle, 4 is a
   rectangle, 7 or more with circularity above 0.70 is a circle.
6. Overlays a top bar (frame number, FPS, total objects), a label chip
   and bounding box on every object, and a bottom bar with per-class
   counts and missed shapes.

Every frame is scored against ground truth (precision and recall), and
every stage is timed, so the results are measured, not claimed.

## Measured results

Evaluated on a synthetic 10 second video, 300 frames at 640 by 480,
30 frames per second, with exact ground truth: 6 shapes per frame
(2 circles, 2 rectangles, 2 triangles). All numbers below are from the
real run in `output/summary.json`; the per-frame data is in
`output/metrics.csv`.

| Measure | Value |
|---|---|
| Effective throughput (frames divided by total time) | 126.58 FPS |
| Mean of per-frame FPS | 211.96 |
| Mean frame time | 7.90 ms |
| Median frame time | 4.26 ms |
| Frame time range | 3.65 ms to 64.73 ms |
| Frames over 50 ms | 6 of 300 |
| Mean objects detected per frame | 4.94 of 6 |
| Mean precision | 0.8914 |
| Mean recall | 0.8240 |
| Exact match frames | 158 of 300 (52.7%) |
| Mean circles, rectangles, triangles | 1.73, 1.77, 1.45 of 2 |

Why two FPS numbers: the mean of per-frame FPS (211.96) overstates
throughput when frame times are skewed, so the headline number is the
effective throughput (126.58 FPS). The machine was shared and other work
ran at the same time; the median frame took 4.26 ms, about 235 FPS when
the CPU was free, while a few slow frames pulled the mean up. Timing
varies a little from run to run with machine load (effective throughput
measured 87 to 127 FPS across runs); detection accuracy is stable
because the video is deterministic. The whitepaper explains this in
full.

The main failure mode is honest and specific: overlapping shapes merge
into one contour, so the count drops when two shapes cross, and
triangles lose vertices on overlap (mean 1.45 of 2, the weakest class).

## How to run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
bash run.sh
```

Or run the steps directly:

```bash
.venv/bin/python run.py
```

This generates the test video, runs the pipeline, draws the figures,
builds the whitepaper and the dashboard. Outputs go to `output/`.

## HTTP API

The same detector is available as a small Flask service in `api.py`. It
runs the pipeline `detect` function on one uploaded image and returns
the detections as JSON. It does not change the batch pipeline or the
measured results above.

Start it locally:

```bash
DETECTOR_READ_KEY=choose-a-read-key DETECTOR_ADMIN_KEY=choose-an-admin-key .venv/bin/python api.py
```

The service listens on 127.0.0.1 port 5000. When the environment
variables are not set, documented local development defaults are used
(`dev-read-key-change-me` and `dev-admin-key-change-me`). Replace them
before sharing the service with anyone.

| Endpoint | Method | Access |
|---|---|---|
| `/health` | GET | Public |
| `/api/detect` | POST | Read key or admin key |
| `/api/metrics` | GET | Admin key only |

Callers send the key in the `X-API-Key` header. A missing or wrong key
returns status 401. A read key on the metrics endpoint returns status
403. The metrics endpoint returns the stored summary from
`output/summary.json`, with the same honest numbers reported above:
126.58 FPS effective throughput, mean precision 0.8914, mean recall
0.8240, and 158 exact match frames of 300.

```bash
curl http://127.0.0.1:5000/health

curl -X POST http://127.0.0.1:5000/api/detect \
  -H "X-API-Key: choose-a-read-key" \
  -F "image=@frame.png"

curl http://127.0.0.1:5000/api/metrics \
  -H "X-API-Key: choose-an-admin-key"
```

A detect response contains the total count, the count per class, one
entry per detection with its label and bounding box, the image size,
and the detection timing in milliseconds with a breakdown per pipeline
stage.

Uploads are checked before detection. The request is capped at 5 MB,
the extension and the file signature must match an allowed image type
(png, jpg, jpeg, bmp, or webp), the bytes must decode as an image with
OpenCV, and the decoded size must be between 32 and 4096 pixels on
each side. Images are processed in memory and never written to disk,
so the client filename is never used as a path. Requests are rate
limited per client address, responses carry security headers, and
error messages are generic. The full design is in `ARCHITECTURE.md`,
the requirements and limits are in `PRD.md`, and the threat model and
controls are in `SECURITY.md`.

## Outputs

| File | What it is |
|---|---|
| `output/annotated.mp4` | Annotated video with overlays |
| `output/metrics.csv` | Per-frame metrics (time, FPS, counts, precision, recall, stage times) |
| `output/summary.json` | Summary of the run |
| `output/figures/` | FPS chart, counts chart, frame-time histogram, stage-time chart, sample frames |
| `output/whitepaper.pdf` | Model performance whitepaper, 5 pages |
| `output/results_dashboard.html` | Results dashboard (open in a browser) |
| `data/input_video.mp4` | Synthetic test video (deterministic, seed 42) |
| `data/ground_truth.csv` | Exact ground truth per frame |

## Tests

```bash
.venv/bin/python -m pytest tests/ -v
```

20 tests pass. Five cover the pipeline: shape classification for
circle, rectangle, and triangle, video generation with ground truth,
and a full end to end pipeline run. Fifteen cover the API: health,
detection on a synthetic image, authentication, authorization, the
upload checks, security headers, and rate limiting. The API tests use
small synthetic images and never rerun the full video.

## Project structure

```
cv-object-detector/
  run.py                  Run everything end to end
  api.py                  HTTP API for single image detection
  ARCHITECTURE.md         System, pipeline, API, and auth design
  PRD.md                  Problem, users, requirements, limits
  SECURITY.md             Threat model and upload controls
  LICENSE                 MIT licence
  run.sh                  Shell wrapper for run.py
  requirements.txt
  src/
    generate_video.py     Synthetic video + ground truth
    pipeline.py           Detection, overlay, scoring, summary
    make_figures.py       Charts from metrics.csv
    make_whitepaper.py    Whitepaper PDF
    make_dashboard.py     Results dashboard HTML
  tests/
    test_pipeline.py
    test_api.py
  data/                   Generated test video + ground truth
  output/                 All measured outputs
```

## Limitations

1. The evaluation uses a synthetic video with solid shapes, a plain
   background, and even light. Real video with texture, shadows, and
   moving backgrounds will score lower. No real world accuracy is
   claimed.
2. Only three shapes are classified. Irregular objects are labelled
   other and counted as false positives.
3. Overlapping shapes merge into one contour. There is no tracker
   across frames to recover the count.
4. The area filter (400 to 25000 pixels) is tuned to this video and
   must be retuned for a different camera distance.
5. Speed numbers depend on the machine. The per frame CSV is published
   so the same measurement can be repeated elsewhere.

## Why no YOLO

A YOLO detector (ultralytics plus PyTorch, about 2 GB) was considered
and deliberately not used: the machine available for this work had
under 1 GB of free memory, and the brief allows an OpenCV pipeline.
The contour detector is a drop-in point, so a YOLO detector can
replace stages 2 to 5 behind the same interface without changing the
overlay, the metrics or the output format.
