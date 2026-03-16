import streamlit as st
import cv2
import mediapipe as mp
import time
import numpy as np
from scipy.spatial import distance
import pygame

# ---------------- STREAMLIT CONFIG ----------------
st.set_page_config(page_title="Driver Drowsiness Alert", layout="centered")
st.title("Driver Drowsiness Detection (OpenCV)")
st.write("Alerts the driver if eyes remain closed for more than 2 seconds.")

# ---------------- AUDIO ----------------
pygame.mixer.init()
pygame.mixer.music.load("audio/alert.wav")

# ---------------- PARAMETERS ----------------
EYE_AR_THRESH = 0.27
DROWSY_TIME_THRESH = 2.0

# ---------------- MEDIAPIPE ----------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# ---------------- FUNCTIONS ----------------
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# ---------------- STREAMLIT STATE ----------------
if "run" not in st.session_state:
    st.session_state.run = False

if "eye_closed_start" not in st.session_state:
    st.session_state.eye_closed_start = None

if "alarm_on" not in st.session_state:
    st.session_state.alarm_on = False

# ---------------- BUTTONS ----------------
col1, col2 = st.columns(2)
with col1:
    if st.button("▶ Start Camera"):
        st.session_state.run = True

with col2:
    if st.button("⏹ Stop Camera"):
        st.session_state.run = False
        pygame.mixer.music.stop()
        st.session_state.alarm_on = False
        st.session_state.eye_closed_start = None

# ---------------- VIDEO PLACEHOLDER ----------------
frame_placeholder = st.empty()

# ---------------- CAMERA LOOP ----------------
if st.session_state.run:
    cap = cv2.VideoCapture(0)

    while st.session_state.run:
        ret, frame = cap.read()
        if not ret:
            st.error("Camera not accessible")
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:

                left_eye, right_eye = [], []

                for idx in LEFT_EYE:
                    x = int(face_landmarks.landmark[idx].x * w)
                    y = int(face_landmarks.landmark[idx].y * h)
                    left_eye.append((x, y))

                for idx in RIGHT_EYE:
                    x = int(face_landmarks.landmark[idx].x * w)
                    y = int(face_landmarks.landmark[idx].y * h)
                    right_eye.append((x, y))

                ear = (eye_aspect_ratio(left_eye) +
                       eye_aspect_ratio(right_eye)) / 2.0

                cv2.drawContours(frame, [np.array(left_eye)], -1, (0,255,0), 1)
                cv2.drawContours(frame, [np.array(right_eye)], -1, (0,255,0), 1)

                current_time = time.time()

                if ear < EYE_AR_THRESH:
                    if st.session_state.eye_closed_start is None:
                        st.session_state.eye_closed_start = current_time
                    elif (current_time - st.session_state.eye_closed_start) >= DROWSY_TIME_THRESH:
                        if not st.session_state.alarm_on:
                            pygame.mixer.music.play(-1)
                            st.session_state.alarm_on = True
                        cv2.putText(frame, "DROWSY ALERT!",
                                    (80,200),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    1.4, (0,0,255), 3)
                else:
                    st.session_state.eye_closed_start = None
                    if st.session_state.alarm_on:
                        pygame.mixer.music.stop()
                        st.session_state.alarm_on = False

                cv2.putText(frame, f"EAR: {ear:.2f}",
                            (30,40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (255,255,255), 2)

        frame_placeholder.image(frame, channels="BGR")

    cap.release()