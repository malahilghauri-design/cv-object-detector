# Claims Ledger: CV Object Detector

Video is synthetic: 300 frames, 640 by 480, 6 shapes per frame, seed
42 generation, exact ground truth. Ablation run 12 December 2026.

| Claim | Evidence | Status |
| --- | --- | --- |
| P1 shipped pipeline mean precision 0.8914, mean recall 0.8239, exact 158/300 | `output/comparison.json`, `output/summary.json` | supported on synthetic video |
| B0 Otsu precision 0.8890, recall 0.8156, exact 153/300 | `output/comparison.json` | supported on synthetic video |
| P2 no blur precision 0.8909, recall 0.8222, exact 155/300 | `output/comparison.json` | supported on synthetic video |
| P3 no morphology precision 0.8897, recall 0.8206, exact 155/300 | `output/comparison.json` | supported on synthetic video |
| Original run effective throughput 126.58 FPS | `output/summary.json` | supported for that run and machine load |
| Ablation run FPS values | `output/comparison.json` | supported for that run, shared machine, not comparable with the original run |
| Test suite passes 20 tests | local run 12 December 2026 | supported |
| Accuracy on real video | no real video measured | not claimed |
