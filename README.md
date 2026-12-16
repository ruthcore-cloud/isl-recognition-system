# 🤟 Real-Time Indian Sign Language (ISL) Recognition System
### Wearable Sensor Fusion & Edge ML (ESP32 + TFLite) with Bilingual Output

[![Conference](https://img.shields.io/badge/Presented%20at-ICECSM'26-blue)](https://drive.google.com/file/d/13DQXDnjg_px_wyBt4SyvXXecWD2zH_m7/view)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow Lite](https://img.shields.io/badge/TinyML-TensorFlow%20Lite-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/lite)
[![ESP32](https://img.shields.io/badge/Hardware-ESP32--WROOM--32-E7352C?logo=espressif&logoColor=white)](https://www.espressif.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Published Research:** Presented *"Wearable Edge-AI Glove for Real-Time Indian Sign Language Recognition with AR"* at the **1st International Conference on Energy Conversion, Storage and Materials'26 (ICECSM'26)** (April 2026).

---

## 📌 Overview
Over 18 million people in India rely on Indian Sign Language (ISL), yet existing camera-based recognition systems struggle with lighting variations, background clutter, high inference latency (200–400 ms), and English-only output. 

This project bridges that gap with a **low-cost (< ₹8,200), wearable Edge-AI smart glove** that fuses finger flexion data with wrist orientation and runs an **8-bit quantized 1D-CNN directly on an ESP32 microcontroller**. Recognized gestures are transmitted via **Bluetooth Low Energy (BLE)** to a companion application with real-time **English & Tamil** text and pre-cached audio output.

---

## ⚡ Key Performance Highlights

| Metric | Vision-Only Baseline (MediaPipe) | **Proposed Sensor Fusion + Edge ML** | Improvement |
| :--- | :---: | :---: | :---: |
| **Test Accuracy (26 ISL Letters)** | 88.7% | **94.3%** (91.6% unseen users) | **+5.6%** |
| **End-to-End Latency** | ~135 ms | **~51 ms** (~35 ms inference) | **2.6x faster** |
| **Model Memory Footprint** | ~480 KB (FP32) | **~120 KB (INT8 Quantized)** | **-75% RAM** |
| **Lighting / Occlusion Sensitivity** | High | **None (Camera-free)** | **100% robust** |
| **Battery Life (1000 mAh LiPo)** | Dependent on host | **~8.2 hours continuous** | **All-day use** |
| **Total Prototype BOM Cost** | — | **₹8,150 (~$95 USD)** | **Affordable** |

---

## 🏗️ System Architecture

```text
[Wearable Glove: 5x Flex Sensors + MPU6050 IMU] 
       │  (100 Hz Sampling + Session Baseline Calibration + Kalman Filter)
       ▼
[ESP32-WROOM-32 Edge Processor]
       │  (14-Feature Vector ──► INT8 Quantized 1D-CNN ──► ~35 ms Inference)
       ▼
[BLE GATT Notification (~5 ms)]
       │
       ▼
[Companion App / Dashboard] ──► Bilingual Output (English + Tamil) & Pre-Cached TTS (<20 ms)
