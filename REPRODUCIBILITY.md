# Reproducibility: CV Object Detector

- Python 3.12.3 on the measurement machine, 12 December 2026.
  Dependencies are pinned in `requirements.txt`, including
  opencv-python-headless 5.1.0.95.
- Synthetic video: `data/input_video.mp4`, 300 frames, 640 by 480,
  30 frames per second, 6 shapes per frame, generated with seed 42
  by `src/generate_video.py`. Ground truth:
  `data/ground_truth.csv`.
- Full pipeline: `python3 run.py` writes the annotated video,
  per-frame metrics, summary and figures under `output/`.
- Ablation: `python3 scripts/run_comparison.py` runs B0, P1, P2 and
  P3 over all 300 frames and writes `output/comparison.json` and
  `output/figures/comparison.png`.
- Timing depends on machine load. Detection accuracy on this
  deterministic video reproduces exactly.
- Tests: `python3 -m pytest tests/ -q`, 20 passed on
  12 December 2026.
