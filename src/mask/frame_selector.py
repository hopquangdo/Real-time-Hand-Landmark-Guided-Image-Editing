import cv2
import numpy as np


class FrameSelector:
    """Fits a rectangle (at any rotation) to the 4 fingertip points from two
    'l_shape' hands, and reports when it has held still long enough to
    trigger an edit request."""

    def __init__(self, stability_window=8, stability_threshold_px=15, min_size_px=60):
        self.stability_window = stability_window
        self.stability_threshold_px = stability_threshold_px
        self.min_size_px = min_size_px
        self.history = []

    def update(self, points):
        flat = np.array(points, dtype=np.float32).flatten()
        self.history.append(flat)
        if len(self.history) > self.stability_window:
            self.history.pop(0)

    def reset(self):
        self.history.clear()

    @staticmethod
    def get_quad(points):
        """points: 4 (x, y) pixel coords (2 fingertips x 2 hands).
        Returns (quad, rect) where quad is the 4 corners (float32, cv2.boxPoints
        order) of the minimum-area rotated rectangle enclosing them, and rect
        is the raw ((cx, cy), (w, h), angle) from cv2.minAreaRect."""
        pts = np.array(points, dtype=np.float32)
        rect = cv2.minAreaRect(pts)
        quad = cv2.boxPoints(rect).astype(np.float32)
        return quad, rect

    def is_valid_rect(self, rect):
        (_, _), (w, h), _ = rect
        return min(w, h) >= self.min_size_px

    def is_stable(self):
        if len(self.history) < self.stability_window:
            return False
        arr = np.array(self.history, dtype=np.float32)
        spread = arr.std(axis=0).max()
        return spread < self.stability_threshold_px

    @staticmethod
    def quad_mask(frame_shape, quad):
        h, w = frame_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
        return mask

    @staticmethod
    def bounding_rect(quad, frame_shape, padding_ratio=0.15):
        """Axis-aligned bounding box of a (possibly rotated) quad, expanded by
        padding_ratio and clamped to frame bounds. Returns (x_min, y_min, x_max, y_max)."""
        h, w = frame_shape[:2]
        x_min, y_min = quad[:, 0].min(), quad[:, 1].min()
        x_max, y_max = quad[:, 0].max(), quad[:, 1].max()
        pad_x = (x_max - x_min) * padding_ratio
        pad_y = (y_max - y_min) * padding_ratio
        x_min = max(int(x_min - pad_x), 0)
        y_min = max(int(y_min - pad_y), 0)
        x_max = min(int(np.ceil(x_max + pad_x)), w)
        y_max = min(int(np.ceil(y_max + pad_y)), h)
        return x_min, y_min, x_max, y_max
