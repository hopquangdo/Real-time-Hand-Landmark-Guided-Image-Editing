import io
import sys
import time
import random
import threading
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from gesture.hand_tracker import HandTracker  # noqa: E402
from gesture.classifier import classify, l_fingertips_pixel  # noqa: E402
from mask.frame_selector import FrameSelector  # noqa: E402
from config import client_settings  # noqa: E402
from prompt import PROMPT_PRESETS  # noqa: E402

PROMPT_CHOICES = list(PROMPT_PRESETS.values())

# Reused across requests so HTTPS/TCP connections stay warm (keep-alive),
# avoiding a fresh TLS handshake on every edit call.
SESSION = requests.Session()


class EditWorker:
    """Runs the (slow) HTTP call to the server on a background thread so the
    webcam preview loop keeps running at full frame rate. Caches the last
    edited full frame + the quad it was captured at, so every display tick
    can perspective-warp it onto the *current* (possibly moved/rotated) quad."""

    def __init__(self):
        self.busy = False
        self.state = None  # (edited_frame_bgr, quad_at_capture)
        self.lock = threading.Lock()

    def submit(self, frame_bgr, quad, prompt):
        if self.busy:
            return
        self.busy = True
        threading.Thread(target=self._run, args=(frame_bgr.copy(), quad.copy(), prompt), daemon=True).start()

    def _run(self, frame_bgr, quad, prompt):
        try:
            # Send only the cropped, downscaled region around the quad instead of
            # the full webcam frame — much less data to encode/transfer/diffuse.
            x_min, y_min, x_max, y_max = FrameSelector.bounding_rect(
                quad, frame_bgr.shape, padding_ratio=client_settings.edit_crop_padding_ratio
            )
            crop = frame_bgr[y_min:y_max, x_min:x_max]
            crop_h, crop_w = crop.shape[:2]

            scale = min(client_settings.edit_target_size / max(crop_h, crop_w), 1.0)
            new_w = max(16, int(round(crop_w * scale / 16)) * 16)
            new_h = max(16, int(round(crop_h * scale / 16)) * 16)
            resized_crop = cv2.resize(crop, (new_w, new_h))

            quad_local = (quad - np.array([x_min, y_min], dtype=np.float32)) * \
                np.array([new_w / crop_w, new_h / crop_h], dtype=np.float32)
            mask = FrameSelector.quad_mask(resized_crop.shape, quad_local)

            image = Image.fromarray(cv2.cvtColor(resized_crop, cv2.COLOR_BGR2RGB))
            mask_img = Image.fromarray(mask)

            img_buf, mask_buf = io.BytesIO(), io.BytesIO()
            image.save(img_buf, format="JPEG", quality=85)  # faster encode + smaller payload than PNG
            mask_img.save(mask_buf, format="PNG")  # mask must stay lossless (binary regions)
            img_buf.seek(0)
            mask_buf.seek(0)

            files = {
                "image": ("frame.jpg", img_buf, "image/jpeg"),
                "mask": ("mask.png", mask_buf, "image/png"),
            }
            resp = SESSION.post(client_settings.api_url, files=files, data={"prompt": prompt}, timeout=120)
            resp.raise_for_status()

            result_img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            result_bgr = cv2.cvtColor(np.array(result_img), cv2.COLOR_RGB2BGR)
            print(f"Edit done in {resp.headers.get('X-Inference-Time-Ms')} ms "
                  f"(prompt='{prompt}', seed={resp.headers.get('X-Seed')})")

            edited_crop = cv2.resize(result_bgr, (crop_w, crop_h))
            full_edited = frame_bgr.copy()
            full_edited[y_min:y_max, x_min:x_max] = edited_crop

            with self.lock:
                self.state = (full_edited, quad)
        except Exception as e:
            print(f"Edit request failed: {e}")
        finally:
            self.busy = False

    def get_state(self):
        with self.lock:
            return self.state


def main():
    cap = cv2.VideoCapture(client_settings.camera_index)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Cannot open webcam")

    tracker = HandTracker(max_hands=2)
    selector = FrameSelector(
        stability_window=client_settings.frame_stability_window,
        stability_threshold_px=client_settings.frame_stability_threshold_px,
        min_size_px=client_settings.frame_min_size_px,
    )
    worker = EditWorker()
    last_request_time = 0.0
    prev_tick = time.time()
    fps = 0.0
    session_prompt = None  # picked once per framing session, kept for all throttled requests within it

    print("Gesture: hold both hands in an 'L' shape (thumb + index) to form a frame — any rotation works")
    print("Hold the frame still to trigger edits automatically. Press 'q' to quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        hands = tracker.process(frame_rgb)
        points = []
        for landmarks in hands:
            if classify(landmarks) == "l_shape":
                points.extend(l_fingertips_pixel(landmarks, frame.shape[1], frame.shape[0]))

        display = frame.copy()
        quad, rect_info = None, None
        if len(points) == 4:
            quad, rect_info = FrameSelector.get_quad(points)
            selector.update(points)
            if session_prompt is None:
                session_prompt = random.choice(PROMPT_CHOICES)
        else:
            selector.reset()
            session_prompt = None

        state = worker.get_state()
        if quad is not None and state is not None:
            last_frame_img, last_quad = state
            drift = float(np.linalg.norm(quad - last_quad, axis=1).max())
            if drift <= client_settings.overlay_max_drift_px:
                transform = cv2.getPerspectiveTransform(last_quad, quad)
                warped = cv2.warpPerspective(last_frame_img, transform, (frame.shape[1], frame.shape[0]))
                quad_mask = FrameSelector.quad_mask(frame.shape, quad)
                display[quad_mask > 0] = warped[quad_mask > 0]

        status = "idle"
        if quad is not None:
            status = "framing"
            if selector.is_valid_rect(rect_info) and selector.is_stable():
                status = "stable"
                now = time.time()
                if not worker.busy and (now - last_request_time) >= client_settings.frame_throttle_seconds:
                    worker.submit(frame, quad, session_prompt)
                    last_request_time = now
            if worker.busy:
                status = "editing..."

        now_tick = time.time()
        dt = now_tick - prev_tick
        prev_tick = now_tick
        if dt > 0:
            fps = fps * 0.9 + (1.0 / dt) * 0.1  # smoothed

        cv2.putText(display, f"status: {status}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        fps_text = f"{fps:.1f} FPS"
        (text_w, _), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.putText(display, fps_text, (display.shape[1] - text_w - 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("Gesture-Guided Image Editing (client)", display)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    tracker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
