import numpy as np

# MediaPipe hand landmark indices
WRIST = 0
FINGER_TIPS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
FINGER_PIPS = {"thumb": 2, "index": 6, "middle": 10, "ring": 14, "pinky": 18}


def _finger_extended(landmarks, finger):
    tip = landmarks[FINGER_TIPS[finger]]
    pip = landmarks[FINGER_PIPS[finger]]
    wrist = landmarks[WRIST]
    return np.linalg.norm(tip[:2] - wrist[:2]) > np.linalg.norm(pip[:2] - wrist[:2])


def classify(landmarks):
    """landmarks: (21, 3) normalized array.
    Returns one of 'open_palm', 'fist', 'point', 'l_shape', 'unknown'."""
    extended = {f: _finger_extended(landmarks, f) for f in FINGER_TIPS}
    count = sum(extended.values())

    if extended["thumb"] and extended["index"] and not extended["middle"] and not extended["ring"] and not extended["pinky"]:
        return "l_shape"
    if count >= 4:
        return "open_palm"
    if count == 0:
        return "fist"
    if extended["index"] and not extended["thumb"] and not extended["middle"] and not extended["ring"] and not extended["pinky"]:
        return "point"
    return "unknown"


def index_tip_pixel(landmarks, frame_w, frame_h):
    tip = landmarks[FINGER_TIPS["index"]]
    return int(tip[0] * frame_w), int(tip[1] * frame_h)


def l_fingertips_pixel(landmarks, frame_w, frame_h):
    """The two fingertips (thumb, index) that define an 'l_shape' hand's
    corner of the frame gesture — used as raw points to fit a rectangle
    that can sit at any rotation, not just axis-aligned."""
    thumb_tip = landmarks[FINGER_TIPS["thumb"]]
    index_tip = landmarks[FINGER_TIPS["index"]]
    return (
        (int(thumb_tip[0] * frame_w), int(thumb_tip[1] * frame_h)),
        (int(index_tip[0] * frame_w), int(index_tip[1] * frame_h)),
    )
