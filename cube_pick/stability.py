"""手扶示教与自动识别分别使用稳定门槛，保留固定锚点以拒绝持续漂移。"""
import numpy as np

TEACH_PIXEL_RADIUS = 6.0
TEACH_STABLE_SECONDS = 0.6
TEACH_MIN_FRAMES = 5
TEACH_POSITION_MM = 3.0
TEACH_ANGLE_DEG = 3.0


class StableWindow:
    def __init__(self, teaching=False, point_count=9):
        self.point_count = point_count
        self.radius = TEACH_PIXEL_RADIUS if teaching else 2.0
        self.seconds = TEACH_STABLE_SECONDS if teaching else 2.0
        self.min_frames = TEACH_MIN_FRAMES if teaching else 8
        self.reset()

    def reset(self):
        self.anchor, self.samples, self.since = None, [], None
        self.elapsed = 0.0

    def add(self, points, now):
        points = np.asarray(points, dtype=float)
        if points.shape != (self.point_count, 2) or not np.isfinite(points).all():
            self.reset()
            return None
        if self.anchor is None or np.linalg.norm(points-self.anchor, axis=1).max() > self.radius:
            self.anchor, self.samples, self.since = points.copy(), [], now
        self.samples.append(points.copy())
        self.samples = self.samples[-100:]
        self.elapsed = now-self.since
        if self.elapsed >= self.seconds and len(self.samples) >= self.min_frames:
            return np.median(self.samples, axis=0)
        return None
