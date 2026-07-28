import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands


class HandTracker:
    def __init__(self, max_hands=1, detection_conf=0.7, tracking_conf=0.7):
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )

    def process(self, frame_rgb):
        """Returns list of landmark arrays (21, 3) in normalized coords, one per detected hand."""
        result = self.hands.process(frame_rgb)
        if not result.multi_hand_landmarks:
            return []
        return [
            np.array([[lm.x, lm.y, lm.z] for lm in hand.landmark])
            for hand in result.multi_hand_landmarks
        ]

    def close(self):
        self.hands.close()
