import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
import time
from collections import deque

# ---------------------------
# SETUP
# ---------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

engine = pyttsx3.init()

# UI setup
st.set_page_config(page_title="ISL Recognition", layout="wide")
st.title("🖐️ Real-Time ISL Recognition System")

col1, col2 = st.columns([2, 1])

run = col2.toggle("Start Camera")

prediction_box = col2.empty()
confidence_box = col2.empty()
word_box = col2.empty()

if "word" not in st.session_state:
    st.session_state.word = ""

# ---------------------------
# HELPER FUNCTIONS
# ---------------------------

def speak(text):
    engine.say(text)
    engine.runAndWait()

def get_finger_states(hand_landmarks):
    tips = [8, 12, 16, 20]
    states = []

    # Fingers
    for tip in tips:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            states.append(1)
        else:
            states.append(0)

    # Thumb
    if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
        states.insert(0, 1)
    else:
        states.insert(0, 0)

    return states

def predict_letter(states):
    # states = [thumb, index, middle, ring, pinky]

    if states == [0,1,1,0,0]:
        return "H"
    if states == [0,1,0,0,0]:
        return "G"
    if states == [0,1,1,1,1]:
        return "B"
    if states == [1,1,0,0,1]:
        return "Y"
    if states == [1,1,1,0,0]:
        return "W"
    if states == [1,0,0,0,1]:
        return "I"
    if states == [0,1,1,0,1]:
        return "V"
    if states == [1,1,0,0,0]:
        return "L"

    return "-"

# Prediction smoothing
buffer = deque(maxlen=10)
last_added = ""
last_time = time.time()

# ---------------------------
# CAMERA
# ---------------------------
FRAME_WINDOW = col1.image([])

cap = cv2.VideoCapture(0)

while run:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    prediction = "-"
    confidence = 0.0

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            states = get_finger_states(hand_landmarks)
            pred = predict_letter(states)

            buffer.append(pred)

            # Smooth prediction
            prediction = max(set(buffer), key=buffer.count)
            confidence = 0.85 if prediction != "-" else 0.0

    # Word building
    if confidence > 0.7:
        if prediction != last_added and prediction != "-" and time.time() - last_time > 1:
            st.session_state.word += prediction
            last_added = prediction
            last_time = time.time()

    # UI updates
    prediction_box.markdown(f"### 🔤 Letter: {prediction}")
    confidence_box.markdown(f"### 📊 Confidence: {confidence:.2f}")
    word_box.markdown(f"### 📝 Word: {st.session_state.word}")

    # Confidence bar
    col2.progress(confidence)

    # Overlay
    cv2.putText(frame, prediction, (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 4)

    FRAME_WINDOW.image(frame, channels="BGR")

cap.release()

# ---------------------------
# BUTTONS
# ---------------------------
if st.button("🔊 Speak Word"):
    speak(st.session_state.word)

if st.button("❌ Clear Word"):
    st.session_state.word = ""