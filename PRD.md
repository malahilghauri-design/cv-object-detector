# Product Requirements

## Problem

A student or researcher who wants to measure a classical computer vision
detector needs numbers that can be checked, not a demo that only looks
convincing. This project detects and classifies simple shapes in video,
scores every frame against exact ground truth, and publishes the timing
and accuracy data so the result can be repeated and questioned. A small
HTTP API exposes the same detector for single images, with access
control, so the pipeline can be tried without running the full batch
job.

## Users

1. The author, who needs a measured and honest project result for an AI
   internship task and a research portfolio.
2. A reviewer or examiner, who needs to see the method, the data, the
   failure modes, and the limits without rerunning anything.
3. A developer, who wants to send one image to the detector and read the
   detections as JSON.

## Requirements

1. Detect circles, rectangles, and triangles in each video frame with a
   classical OpenCV pipeline. No learned model and no external service.
2. Classify each contour by shape and draw bounding boxes, labels,
   counts, and FPS on the annotated video.
3. Score every frame against ground truth with precision and recall, and
   time every pipeline stage.
4. Publish the per frame metrics, the summary, the figures, the
   whitepaper, and the dashboard from the same stored run.
5. Serve single image detection over HTTP with API key authentication.
6. Restrict the stored metrics endpoint to an admin key.
7. Validate uploads before detection and return generic errors that
   reveal no internal detail.
8. Keep the whole project runnable offline on a modest machine.

## Measured results

The evaluation video is synthetic. It has 300 frames at 640 by 480 and
30 frames per second, with 6 shapes in every frame, made of 2 circles,
2 rectangles, and 2 triangles. Ground truth is exact because the video
was generated with known shapes. The numbers below come from the stored
run in `output/summary.json`.

| Measure | Value |
|---|---|
| Effective throughput | 126.58 FPS |
| Mean precision | 0.8914 |
| Mean recall | 0.8240 |
| Exact match frames | 158 of 300 |
| Mean objects detected per frame | 4.94 of 6 |
| Mean frame time | 7.90 ms |
| Median frame time | 4.26 ms |

Effective throughput means frames divided by total processing time. It
is the honest headline number. The mean of per frame FPS values is
211.96, and it overstates throughput because a few slow frames skew the
distribution. Timing depends on machine load and varies between runs.
Detection accuracy is stable because the input video is deterministic.

## Limitations

1. The evaluation scope is a synthetic video with solid shapes, a plain
   background, and even light. Real video with texture, shadows, and a
   moving background will score lower, and no real world accuracy is
   claimed.
2. Overlapping shapes merge into one contour, so the count drops when
   two shapes cross. Triangles are the weakest class because overlap
   removes vertices.
3. Only three shapes are classified. Anything else is labelled other
   and counted as a false positive.
4. There is no tracking across frames, so a merged or missed shape in
   one frame cannot be recovered from neighbouring frames.
5. The contour area filter, 400 to 25000 pixels, is tuned to this video.
   A different camera distance needs retuning.
6. The API detects shapes in still images with the same assumptions. It
   is a local service with development key defaults, not a hardened
   public deployment. TLS, key rotation, and shared rate limiting
   belong to the deployment layer.
7. Speed was measured on a shared machine. The per frame CSV is
   published so the same measurement can be repeated elsewhere.

## Out of scope

1. Learned detectors such as YOLO. The contour stage is a drop in point
   where a learned detector could replace it later behind the same
   interface.
2. User accounts, a database, and stored uploads. The API keeps nothing
   from a request after responding.
3. Real time streaming. The batch pipeline processes a stored video and
   the API processes one image per request.
