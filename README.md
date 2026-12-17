# Real-Time Indian Sign Language (ISL) Recognition System

[![Conference](https://img.shields.io/badge/ICECSM'26-Presented-blue)](https://drive.google.com/file/d/13DQXDnjg_px_wyBt4SyvXXecWD2zH_m7/view)
[![Hardware](https://img.shields.io/badge/Hardware-ESP32--WROOM--32-red)](#live-demo--hardware)
[![ML](https://img.shields.io/badge/ML-INT8_TFLite-orange)](#live-demo--hardware)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A wearable sensor-fusion glove that classifies static ISL alphabets on-device using an **ESP32** and **INT8 TensorFlow Lite**, streaming real-time **English & Tamil** text and audio over BLE—eliminating camera occlusion, lighting sensitivity, and high latency.

## System Architecture

![System Block Diagram](assets/block%20diagram.jpg)
*End-to-end edge pipeline: Sensor Glove → ESP32 INT8 Inference → BLE → Smartphone / Live Dashboard.*

## Key Benchmarks

| Metric | Vision Baseline (MediaPipe) | **Sensor Fusion + Edge ML** | Improvement |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | 88.7% | **94.3%** *(91.6% unseen users)* | **+5.6%** |
| **End-to-End Latency** | ~135 ms | **~51 ms** *(35 ms inference)* | **2.6x faster** |
| **Model Footprint** | ~480 KB (FP32) | **~120 KB (INT8)** | **-75% RAM** |
| **Battery / BOM Cost** | Host-dependent | **~8.2 hrs** (1000 mAh) / **₹8,150** | All-day, low-cost |

## Live Demo & Hardware

![Live Recognition Dashboard](assets/dashboard.png)

*Real-time TFLite gesture classification, confidence scoring, flex/IMU telemetry, and sub-20 ms TTS playback.*

![Wearable Gloves System](assets/glove.png)

- **Hardware:** 5x flex sensors + 6-axis MPU6050 IMU (400 kHz I²C), ESP32-WROOM-32, 1000 mAh LiPo, auto-calibration on boot.
- **Model:** INT8-quantized 1D-CNN trained on 50,000 augmented samples (**93.8% on-device accuracy**).

<details>
<summary><b>Technical Specs & Latency Breakdown</b></summary>

- **14D Feature Vector:** `[f1..f5, Roll, Pitch, Yaw, ax, ay, az, gx, gy, gz]` at 100 Hz with Kalman filtering and a 150 ms stability gate.
- **1D-CNN Layers:** `Input(14,1) → Conv1D(16) → Conv1D(32) → GAP → Dense(64) → Dropout(0.3) → Output` (100 KB tensor arena).
- **Latency (~51 ms total):** `Sensor Read (5 ms)` → `Filtering (3 ms)` → `INT8 Inference (35 ms)` → `BLE (5 ms)` → `Render (3 ms)`.

</details>

## Quick Start (Software Baseline)

```bash
git clone https://github.com/ruthcore-cloud/isl-recognition-system.git
cd isl-recognition-system
python -m venv venv && source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

python -m streamlit run app.py   # Launch interactive demo
python evaluate.py               # Generate evaluation metrics
```
## Publication & License

- **Presented at ICECSM'26** (1st International Conference on Energy Conversion, Storage and Materials, Chennai — April 29, 2026) · [View Certificate](https://drive.google.com/file/d/13DQXDnjg_px_wyBt4SyvXXecWD2zH_m7/view)
- **Paper:** *Wearable Edge-AI Glove for Real-Time Indian Sign Language Recognition with AR*
- **Authors:** Priyadarsini S, Shriram L, Sharon S G — Dept. of ECE, SRMIST (Vadapalani Campus)
- **License:** [MIT](LICENSE)
