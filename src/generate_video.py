"""Generate a synthetic test video with known ground truth.

Six solid shapes (2 circles, 2 rectangles, 2 triangles) move on smooth
sinusoidal paths over a light background. Every frame contains all six
shapes, so the ground truth count is known exactly: 6 total, 2 per class.
The video is deterministic (fixed seed), so results are reproducible.

Shapes sometimes cross paths, which is realistic: the detector may merge
two overlapping shapes, and that shows up honestly in the metrics.
"""

import csv
import math
import os

import cv2
import numpy as np

WIDTH = 640
HEIGHT = 480
FPS = 30
SECONDS = 10
N_FRAMES = FPS * SECONDS
BACKGROUND = 210  # light grey background, shapes are dark

# BGR colours: dark red circles, dark green rectangles, dark blue triangles
COLOURS = {
    "circle": (50, 50, 170),
    "rectangle": (50, 130, 60),
    "triangle": (150, 70, 40),
}


class Shape:
    """One moving shape: kind, colour, centre, amplitude, speed, phase, size."""

    def __init__(self, kind, cx, cy, ax, ay, fx, fy, phase, size):
        self.kind = kind
        self.colour = COLOURS[kind]
        self.cx = cx
        self.cy = cy
        self.ax = ax
        self.ay = ay
        self.fx = fx
        self.fy = fy
        self.phase = phase
        self.size = size

    def position(self, t):
        x = self.cx + self.ax * math.sin(2 * math.pi * self.fx * t + self.phase)
        y = self.cy + self.ay * math.sin(2 * math.pi * self.fy * t + self.phase)
        return int(round(x)), int(round(y))

    def draw(self, frame, t):
        x, y = self.position(t)
        if self.kind == "circle":
            cv2.circle(frame, (x, y), self.size, self.colour, -1)
        elif self.kind == "rectangle":
            w, h = self.size
            cv2.rectangle(frame, (x - w // 2, y - h // 2),
                          (x + w // 2, y + h // 2), self.colour, -1)
        else:  # triangle, pointing up
            w = self.size
            h = int(self.size * 0.9)
            pts = np.array([[x, y - h // 2],
                            [x - w // 2, y + h // 2],
                            [x + w // 2, y + h // 2]], np.int32)
            cv2.fillPoly(frame, [pts], self.colour)


def make_shapes():
    """Six shapes, all fully inside the frame on their whole path."""
    return [
        Shape("circle", 170, 130, 90, 60, 1.0, 0.7, 0.0, 30),
        Shape("circle", 470, 330, 80, 55, 0.8, 1.1, 1.2, 26),
        Shape("rectangle", 460, 120, 85, 50, 1.2, 0.9, 2.0, (72, 46)),
        Shape("rectangle", 180, 340, 75, 55, 0.9, 1.3, 0.6, (64, 52)),
        Shape("triangle", 320, 240, 110, 80, 0.7, 0.8, 3.0, 70),
        Shape("triangle", 500, 240, 70, 90, 1.0, 0.6, 1.8, 62),
    ]


def generate_video(video_path, gt_path, n_frames=N_FRAMES, fps=FPS, seed=42):
    """Write the video and a ground truth CSV. Returns the frame count."""
    os.makedirs(os.path.dirname(video_path), exist_ok=True)
    shapes = make_shapes()
    rng = np.random.default_rng(seed)
    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError("Could not open video writer for " + video_path)
    with open(gt_path, "w", newline="") as f:
        gt = csv.writer(f)
        gt.writerow(["frame", "gt_total", "gt_circles",
                     "gt_rectangles", "gt_triangles"])
        for i in range(n_frames):
            t = i / fps
            frame = np.full((HEIGHT, WIDTH, 3), BACKGROUND, dtype=np.uint8)
            for shape in shapes:
                shape.draw(frame, t)
            noise = rng.normal(0, 4, (HEIGHT, WIDTH, 1)).astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            writer.write(frame)
            gt.writerow([i, 6, 2, 2, 2])
    writer.release()
    return n_frames


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    n = generate_video(os.path.join(root, "data", "input_video.mp4"),
                       os.path.join(root, "data", "ground_truth.csv"))
    print("Wrote", n, "frames to data/input_video.mp4")
