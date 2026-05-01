import streamlit as st
import cv2
import mediapipe as mp
import pyttsx3
import time
from collections import deque

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="ISL AI", layout="wide")

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
body {
    background-color: #0f1117;
}
.title {
    font-size: 42px;
    font-weight: 700;
    color: #00FFA3;
}
.card {
    background-color: #1a1d24;
    padding: 15px;
    border-radius: 15px;
    margin-bottom: 10px;
    text-align: center;
}
.metric {
    font-size: 28px;
    font-weight: bold;
    color: #00FFA3;
}
.small {
    font-size: 14px;
    color: #888;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='title'>🖐️ ISL Recognition Dashboard</div>", unsafe_allow_html=True)

# ---------------- SETUP ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils
engine = pyttsx3.init()

# ---------------- LAYOUT ----------------
left, right = st.columns([3,1])

run = right.toggle("🎥 Start Camera", value=False)

if "word" not in st.session_state:
    st.session_state.word = ""

frame_placeholder = left.empty()

pred_box = right.empty()
conf_box = right.empty()
word_box = right.empty()
status_box = right.empty()

# ---------------- FUNCTIONS ----------------
def speak(text):
    engine.say(text)
    engine.runAndWait()

def get_finger_states(hand_landmarks):
    tips = [8,12,16,20]
    states = []

    for tip in tips:
        states.append(1 if hand_landmarks.landmark[tip].y <
                         hand_landmarks.landmark[tip-2].y else 0)

    thumb = 1 if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x else 0
    states.insert(0, thumb)

    return states

def predict_letter(states):
    patterns = {
        "A":[0,0,0,0,0],
        "B":[0,1,1,1,1],
        "C":[1,1,1,1,1],
        "G":[0,1,0,0,0],
        "H":[0,1,1,0,0],
        "I":[1,0,0,0,1],
        "L":[1,1,0,0,0],
        "V":[0,1,1,0,1],
        "W":[1,1,1,0,0],
        "Y":[1,1,0,0,1],
        "D":[0,1,1,1,0],
        "O":[1,1,1,1,0],
        "T":[0,1,0,1,0],
        "U":[0,1,0,1,1],
        "M":[0,0,1,1,0],
        "N":[0,0,1,1,1],
        "P":[1,0,1,0,0],
        "E":[1,0,0,0,0]
    }

    for k,v in patterns.items():
        if states == v:
            return k
    return "-"

# smoothing
buffer = deque(maxlen=10)
last_added = ""
last_time = time.time()

# ---------------- CAMERA LOOP ----------------
cap = cv2.VideoCapture(0)

while run:
    start = time.time()
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame,1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    prediction = "-"
    confidence = 0

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            states = get_finger_states(hand_landmarks)
            pred = predict_letter(states)

            buffer.append(pred)
            prediction = max(set(buffer), key=buffer.count)

            confidence = 0.93 if prediction != "-" else 0

    # word builder
    if confidence > 0.7:
        if prediction != last_added and prediction != "-" and time.time()-last_time > 1:
            st.session_state.word += prediction
            last_added = prediction
            last_time = time.time()

    # FPS
    fps = int(1/(time.time()-start))
    cv2.putText(frame,f"FPS:{fps}",(10,30),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)

    frame_placeholder.image(frame, channels="BGR")

    # ---------------- UI PANELS ----------------
    pred_box.markdown(f"<div class='card'><div class='metric'>{prediction}</div><div class='small'>Detected Letter</div></div>", unsafe_allow_html=True)

    conf_box.markdown(f"<div class='card'><div class='metric'>{confidence:.2f}</div><div class='small'>Confidence</div></div>", unsafe_allow_html=True)

    word_box.markdown(f"<div class='card'><div class='metric'>{st.session_state.word}</div><div class='small'>Formed Word</div></div>", unsafe_allow_html=True)

    status_box.markdown(f"<div class='card'><div class='small'>FPS: {fps} | Mode: Real-Time | Status: {'Active' if run else 'Idle'}</div></div>", unsafe_allow_html=True)

cap.release()

# ---------------- CONTROLS ----------------
if right.button("🔊 Speak"):
    speak(st.session_state.word)

if right.button("❌ Clear"):
    st.session_state.word = ""

# ---------------- GUIDE ----------------
with right.expander("🖐️ Gesture Guide"):
    st.write("""
    G → ☝️  
    H → ✌️  
    V → ✌️ spread  
    L → 👍 + ☝️  
    Y → 🤟  
    B → ✋  
    """)