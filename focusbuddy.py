import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import cv2
import mediapipe as mp
import numpy as np
import joblib
from collections import deque

st.set_page_config(layout="wide", page_title="FocusBuddy — Real-time Attention Tracker")

MODEL_OUT = "focusbuddy_rf.pkl"
model_blob = joblib.load(MODEL_OUT)
clf = model_blob["model"]
feature_cols = model_blob["feature_columns"]

mp_face = mp.solutions.face_detection
mp_hands = mp.solutions.hands

st.title("FocusBuddy — Real-time Attention Tracker")

class VideoProcessor(VideoTransformerBase):
    def __init__(self):
        self.face_det = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5)
        self.hands = mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.frame_skip = 0

        self.pred_buffer = deque(maxlen=15)
        self.last_pred = 0
        self.last_prob = 0

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        self.frame_skip += 1

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        face_results = self.face_det.process(img_rgb)
        hands_results = self.hands.process(img_rgb)

        no_of_face = 0
        face_x = face_y = face_w = face_h = face_con = 0
        if face_results and face_results.detections:
            no_of_face = len(face_results.detections)
            d = face_results.detections[0]
            bbox = d.location_data.relative_bounding_box
            ih, iw, _ = img.shape
            face_x = bbox.xmin * iw
            face_y = bbox.ymin * ih
            face_w = bbox.width * iw
            face_h = bbox.height * ih
            face_con = d.score[0] if d.score else 0

        no_of_hands = len(hands_results.multi_hand_landmarks) if (hands_results and hands_results.multi_hand_landmarks) else 0

        feat = {
            "no_of_face": no_of_face,
            "face_x": face_x,
            "face_y": face_y,
            "face_w": face_w,
            "face_h": face_h,
            "face_con": face_con,
            "no_of_hands": no_of_hands,
            "pose_x": 0, "pose_y": 0,
            "phone": 0, "phone_x": 0, "phone_y": 0,
            "phone_w": 0, "phone_h": 0, "phone_con": 0
        }

        X_sample = np.array([feat.get(c, 0) for c in feature_cols]).reshape(1, -1)
        pred = clf.predict(X_sample)[0]
        prob = clf.predict_proba(X_sample).max() if hasattr(clf, "predict_proba") else 0

        self.pred_buffer.append(pred)
        avg_pred = int(round(sum(self.pred_buffer) / len(self.pred_buffer)))

        self.last_pred = avg_pred
        self.last_prob = prob

        label_text = "INATTENTIVE" if avg_pred == 1 else "ATTENTIVE"
        color = (0, 0, 255) if avg_pred == 1 else (0, 255, 0)

        cv2.putText(img, f"{label_text} ({prob:.2f})", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2, cv2.LINE_AA)

        return img

webrtc_streamer(
    key="focusbuddy-ultra-stable",
    video_processor_factory=VideoProcessor,
    media_stream_constraints={
        "video": {
            "width": {"ideal": 1920},
            "height": {"ideal": 1080},
            "frameRate": {"ideal": 120, "max": 120},
        },
        "audio": False,
    },
    async_processing=True,
)
