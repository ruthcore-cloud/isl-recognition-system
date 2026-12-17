# Real-Time Indian Sign Language (ISL) Recognition System

[![Conference](https://img.shields.io/badge/ICECSM'26-Presented-blue)](https://drive.google.com/file/d/13DQXDnjg_px_wyBt4SyvXXecWD2zH_m7/view)
[![ESP32](https://img.shields.io/badge/Hardware-ESP32--WROOM--32-red)](#hardware-setup)
[![TensorFlow Lite](https://img.shields.io/badge/ML-INT8_TFLite-orange)](#model--evaluation)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A wearable sensor-fusion glove that classifies all **26 static ISL alphabets** on-device using an **ESP32** and **INT8 TensorFlow Lite**, streaming real-time **English & Tamil** output via BLE. Eliminates the lighting sensitivity, occlusion, and latency issues of camera-only systems.

---

## Architecture & Pipeline

![System Block Diagram](assets/block%20diagram.png)
*Fig. 4 — End-to-end pipeline: Wearable Glove → ESP32 Edge ML → BLE → Smartphone/Dashboard Output.*

### Key Benchmarks

| Metric | Vision Baseline (MediaPipe) | **Sensor Fusion + Edge ML (Ours)** | Improvement |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | 88.7% | **94.3%** *(91.6% unseen users)* | **+5.6%** |
| **End-to-End Latency** | ~135 ms | **~51 ms** *(~35 ms inference)* | **2.6x faster** |
| **Model Footprint** | ~480 KB (FP32) | **~120 KB (INT8)** | **-75% RAM** |
| **Battery Life / BOM** | Host-dependent | **~8.2 hrs** (1000 mAh) / **₹8,150 (~$95)** | All-day, affordable |

---

## Hardware Setup

![Wearable Gloves System](assets/glove.png)
*Fig. 2 — Complete assembled wearable glove prototype.*

* **Sensors:** 5x Spectra Symbol 2.2" flex sensors (10kΩ voltage dividers) + 6-axis MPU6050 IMU (400 kHz I2C).
* **Compute:** ESP32-WROOM-32 (240 MHz dual-core, 520 KB SRAM) with 100 KB tensor arena.
* **Power & Comms:** 1000 mAh LiPo (TP4056) with motion-interrupt sleep; single-byte BLE GATT notifications (~5 ms).
* **Calibration:** Automatic power-on baseline (open palm vs. closed fist) normalizes readings to `[0, 1]`.

---

## Demo & Bilingual UI

![Live Recognition Dashboard](assets/dashboard.png)
*Fig. 7 — Real-time TFLite inference, confidence scoring, and sensor telemetry.*

* **Bilingual Output:** Maps gesture IDs to English alphabets and Tamil characters/phonemes.
* **Low-Latency Audio:** Pre-cached audio files keep TTS playback under **20 ms**.

---

## Model & Evaluation

![Confusion Matrix](assets/confusion%20matrix.png)
*Fig. 1 — Per-letter classification accuracy across all 26 ISL alphabets.*

* **14D Feature Vector:** `[f1..f5, Roll, Pitch, Yaw, ax, ay, az, gx, gy, gz]` sampled at 100 Hz with Kalman filtering and a 150 ms stability gate.
* **1D-CNN Architecture:** `Input(14,1) → Conv1D(16) → Conv1D(32) → GAP → Dense(64) → Dropout(0.3) → Dense(26)`.
* **Quantization:** Trained on 50,000 augmented samples (from 13,000 raw); post-training INT8 quantized (**93.8%** on-device test accuracy).

### Latency Breakdown (`~51 ms` total)
`Sensor Read (5 ms)` → `Kalman + Gate (3 ms)` → `INT8 Inference (35 ms)` → `BLE (5 ms)` → `Render (3 ms)`

---

## Quick Start (Vision Baseline & Evaluation)

Run the MediaPipe baseline (`app.py`) and evaluation scripts (`evaluate.py`) without the glove hardware:

```bash
git clone [https://github.com/ruthcore-cloud/isl-recognition-system.git](https://github.com/ruthcore-cloud/isl-recognition-system.git)
cd isl-recognition-system
python -m venv venv && source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

python -m streamlit run app.py   # Launch interactive demo
python evaluate.py               # Generate confusion matrix & metrics
```
---

## Publication & License

Presented at **ICECSM'26** (*1st International Conference on Energy Conversion, Storage and Materials*, Chennai, April 29, 2026) — [View Certificate](https://drive.google.com/file/d/13DQXDnjg_px_wyBt4SyvXXecWD2zH_m7/view).
* **Paper:** *Wearable Edge-AI Glove for Real-Time Indian Sign Language Recognition with AR*
* **Authors:** Priyadarsini S, Shriram L, Sharon S G — Dept. of ECE, SRMIST (Vadapalani Campus)
* **License:** [MIT](LICENSE)
