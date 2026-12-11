# Architecture

This project has two parts that share one detection core. The batch
pipeline in `src/pipeline.py` processes a video frame by frame and writes
the measured outputs. The HTTP service in `api.py` runs the same
`detect` function on one uploaded image at a time. Neither part changes
the behaviour or the measured numbers of the other.

## System design

1. `src/generate_video.py` creates the synthetic test video and its exact
   ground truth. The video is deterministic, with seed 42.
2. `src/pipeline.py` detects and classifies shapes, draws the overlay,
   scores each frame against ground truth, and writes the annotated
   video, the per frame metrics file, and the summary file.
3. `src/make_figures.py`, `src/make_whitepaper.py`, and
   `src/make_dashboard.py` turn the stored metrics into charts, a PDF
   whitepaper, and an HTML dashboard. They read stored results and never
   rerun detection.
4. `run.py` runs the batch steps in order. It is not needed to serve the
   API.
5. `api.py` is a small Flask service. It imports `detect` from the
   pipeline, so an uploaded frame goes through exactly the same stages
   as a video frame.

## Pipeline design

Each frame passes through five stages. The frame is converted to
greyscale and blurred with a 5 by 5 Gaussian kernel. Adaptive Gaussian
thresholding with block 51 and constant 8 separates dark shapes from the
light background. Morphological opening with a 3 by 3 kernel removes
small specks. External contours are kept when their pixel area is
between 400 and 25000. Each kept contour is classified from its polygon
vertex count and circularity as a circle, a rectangle, a triangle, or
other.

Every stage is timed. Scoring compares detected counts with ground truth
counts per class. A true positive is the smaller of the detected and
true counts, an excess detection is a false positive, and a missed shape
is a false negative. Shapes labelled other count as false positives.

The headline speed number is effective throughput, meaning frames
divided by total processing time. The mean of per frame FPS values is
also stored, because it overstates throughput when frame times are
skewed.

## API design

The service exposes three endpoints.

| Endpoint | Method | Access | Purpose |
|---|---|---|---|
| `/health` | GET | Public | Liveness check |
| `/api/detect` | POST | Read key or admin key | Detect shapes in one uploaded image |
| `/api/metrics` | GET | Admin key | Stored summary from `output/summary.json` |

The detect endpoint accepts one multipart form file in the `image`
field. It returns JSON with the total count, the count per class, one
entry per detection with its label and bounding box, the image size, the
total detection time in milliseconds, and the time for each pipeline
stage. The metrics endpoint returns the stored summary exactly as
written by the batch run. It does not recompute anything.

Errors return a short JSON object with one `error` field and a standard
status code. Responses never contain stack traces, file paths, or other
internal detail.

## Authentication and authorization design

Callers send a key in the `X-API-Key` header. Two roles exist. The read
key may call the detect endpoint. The admin key may call the detect
endpoint and the metrics endpoint. A missing or wrong key returns status
401. A read key on the metrics endpoint returns status 403.

Keys are read from the `DETECTOR_READ_KEY` and `DETECTOR_ADMIN_KEY`
environment variables. The values in the code are local development
defaults only and must be replaced before any shared deployment. Key
comparison uses `hmac.compare_digest`, which avoids leaking key content
through timing. The health endpoint is public so that a supervisor or a
load balancer can check liveness without a key. It returns no data
beyond the service name and status.

## Upload handling design

Uploads are processed in memory and are never written to disk, so the
client filename is never used as a path. Before detection, the service
checks the request size, the file extension, the file signature bytes,
and a full OpenCV decode. It then checks the decoded image dimensions.
Only after every check passes does the image reach the pipeline. A
simple in memory rate limiter caps requests per client address per
minute. The details and the reasoning are in `SECURITY.md`.

## Data flow

A batch run reads `data/input_video.mp4` and `data/ground_truth.csv` and
writes everything under `output/`. The API reads only
`output/summary.json`, and only for the admin metrics endpoint. Uploaded
images exist only in memory for the duration of one request. No
database is used.
