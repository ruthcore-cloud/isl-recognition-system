# REAL-TIME INDIAN SIGN LANGUAGE (ISL) RECOGNITION SYSTEM
### Wearable Sensor Fusion & Edge ML (ESP32 + TensorFlow Lite) with Bilingual Output

[![Conference](https://img.shields.io/badge/Presented%20at-ICECSM'26-blue)](https://drive.google.com/file/d/13DQXDnjg_px_wyBt4SyvXXecWD2zH_m7/view)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow Lite](https://img.shields.io/badge/TinyML-TensorFlow%20Lite-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/lite)
[![ESP32](https://img.shields.io/badge/Hardware-ESP32--WROOM--32-E7352C?logo=espressif&logoColor=white)](https://www.espressif.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Real-Time ISL Recognition is an end-to-end assistive communication system combining a wearable sensor glove with on-device Edge Machine Learning. Designed to overcome the lighting sensitivity, occlusion issues, and 200–400 ms latency of camera-only systems, the glove fuses finger flexion and wrist orientation data to classify all 26 ISL alphabets directly on an ESP32 microcontroller in ~51 ms, streaming real-time English and Tamil output to a companion interface.

---

## Publication & Verification
* **Conference:** 1st International Conference on Energy Conversion, Storage and Materials'26 (ICECSM'26), Chennai, India (April 29, 2026)
* **Paper Title:** *Wearable Edge-AI Glove for Real-Time Indian Sign Language Recognition with AR*
* **Certificate Verification:** [View Official ICECSM'26 Presentation Certificate](https://drive.google.com/file/d/13DQXDnjg_px_wyBt4SyvXXecWD2zH_m7/view)
* **Authors:** Priyadarsini S, Shriram L, Sharon S G — *Dept. of Electronics and Communication Engineering, SRM Institute of Science and Technology (Vadapalani Campus)*

---

## Key Performance Benchmarks

| Metric | Vision-Only Baseline (MediaPipe) | Proposed Sensor Fusion + Edge ML | Improvement |
| :--- | :---: | :---: | :---: |
| **Test Accuracy (26 ISL Letters)** | 88.7% | **94.3%** (91.6% unseen users) | **+5.6%** |
| **End-to-End Latency** | ~135 ms | **~51 ms** (~35 ms inference) | **2.6x faster** |
| **Model Memory Footprint** | ~480 KB (FP32) | **~120 KB (INT8 Quantized)** | **-75% RAM** |
| **Lighting / Occlusion Sensitivity** | High | **None (Camera-free)** | **100% robust** |
| **Battery Life (1000 mAh LiPo)** | Dependent on host | **~8.2 hours continuous** | **All-day use** |
| **Total Prototype BOM Cost** | — | **₹8,150 (~$95 USD)** | **Affordable** |

---

## System Modules & Capabilities

### 1. Wearable Sensor Glove (Hardware Acquisition Layer)
Captures finger bend angles and 3D wrist orientation without requiring line-of-sight cameras.
* **Hardware Components:** 5x Spectra Symbol 2.2" flex sensors (10kΩ–40kΩ variable resistance via voltage dividers) + 6-axis MPU6050 IMU over 400 kHz I2C.
* **Drift & Fit Calibration:** Runs an automatic session-baseline routine at power-on (open palm vs. closed fist) to normalize readings to `[0, 1]`, compensating for polymer sensor drift and hand-size differences.
* **Power Management:** Sustains **8.2 hours** of continuous operation on a 1000 mAh 3.7V LiPo (TP4056 protected) using MPU6050 motion-interrupt light sleep, adaptive BLE advertising intervals, and 100 Hz sampling.

## System Architecture & Hardware Prototype

![System Block Diagram](assets/block%20diagram.png)

| Wearable Glove Prototype | Flex Sensor Setup |
| :---: | :---: |
| ![Wearable Glove System](assets/glove.png) | ![Flex Sensors](assets/flex%20sensors.png) |

---

## Companion Dashboard & Evaluation Results

| Live Recognition Dashboard | Analytics Dashboard |
| :---: | :---: |
| ![Live Recognition Dashboard](assets/dashboard.png) | ![Analytics Dashboard](assets/dashboard2.png) |

| Confusion Matrix | Accuracy Report |
| :---: | :---: |
| ![Confusion Matrix](assets/confusion%20matrix.png) | ![Accuracy Report](assets/accuracy%20report.png) |

| Precision vs. Recall | F1 Score per Class |
| :---: | :---: |
| ![Precision vs Recall](assets/precision%20vs%20recall.png) | ![F1 Score per Class](assets/graph2.png) |

### 2. ESP32 Edge Inference Engine (Edge ML Layer)
Processes sensor streams locally on an ESP32-WROOM-32 (240 MHz dual-core, 520 KB SRAM) with zero cloud dependency.
* **Signal Conditioning:** Applies lookup-table ADC nonlinearity correction and a Kalman/complementary filter (50 ms time constant) to fuse accelerometer and gyroscope data into stable Roll, Pitch, and Yaw angles.
* **Gesture Boundary Detection:** Monitors sensor rate-of-change across a 150 ms stability window to trigger inference only when a sign is intentionally held, preventing false triggers during hand transitions.
* **TinyML Execution:** Runs a full INT8-quantized 1D-CNN stored in flash with a **100 KB tensor arena**, cutting inference time by **87%** (280 ms down to ~35 ms).

### 3. BLE Communication & Bilingual Companion Interface
Delivers low-latency multilingual output for regional accessibility in South India.
* **BLE GATT Service:** Transmits single-byte gesture class notifications from the ESP32 peripheral to the receiver within **~5 ms**.
* **Bilingual Output (English & Tamil):** Maps recognized gesture IDs to both English alphabets and corresponding Tamil characters/phonemes.
* **Low-Latency Audio:** Uses pre-cached audio files for all 26 letters at startup, reducing text-to-speech playback delay from 150–300 ms down to **<20 ms**.

### 4. Vision-Only Software Baseline (MediaPipe + Streamlit)
Included in the repository as an interactive software benchmark (`app.py`) to compare camera-based landmark classification against wearable sensor fusion.
* **Landmark Extraction:** Tracks 21 3D hand keypoints in real time via webcam using MediaPipe Hands.
* **Evaluation Suite:** Includes `evaluate.py` and `metrics.py` to generate per-class Precision, Recall, F1-scores, and Confusion Matrices.

---

## Feature Fusion & Model Architecture

### 14-Element Fused Feature Vector
Each 10 ms tick constructs a normalized 14-dimensional feature vector combining finger flexion and wrist kinematics:

$$\mathbf{x} = [f_1, f_2, f_3, f_4, f_5, \text{Roll}, \text{Pitch}, \text{Yaw}, a_x, a_y, a_z, g_x, g_y, g_z] \in \mathbb{R}^{14}$$

* **Flex Features ($f_1 \dots f_5$):** Normalized PIP joint bend values `[0, 1]` distinguishing finger curl states.
* **IMU Orientation & Kinematics:** Kalman-filtered Euler angles `[-1, 1]` plus normalized 3-axis accelerometer and gyroscope readings, separating orientation-dependent signs (such as **A vs. N** or **C vs. O**) that flex sensors alone misclassify (+7% accuracy gain over flex-only).

### 1D-CNN Architecture & Quantization
* **Dataset:** 13,000 raw samples across 26 ISL letters (5 volunteers × 100 repetitions), cleaned via standard-deviation outlier removal (~2% dropped) and expanded to **50,000 training samples** using Gaussian noise augmentation ($\sigma = 0.02$).
* **Network Topology:** `Input(14, 1)` → `Conv1D(16, k=3, ReLU)` → `Conv1D(32, k=3, ReLU)` → `GlobalAveragePooling1D` → `Dense(64, ReLU)` → `Dropout(0.3)` → `Dense(26, Softmax)`.
* **Quantization:** Converted via TensorFlow Lite post-training full integer quantization using 500 representative calibration samples (`96.1%` val / `94.3%` FP32 test / `93.8%` INT8 on-device test accuracy).

---

## End-to-End Latency Breakdown

Measured using a 240 fps high-speed camera from gesture stabilization to output rendering:

| Pipeline Stage | Hardware / Software Layer | Latency |
| :--- | :--- | :---: |
| **Sensor Acquisition** | 5x ADC Flex + MPU6050 I2C Read | ~5 ms |
| **Filtering & Boundary Check** | Kalman Filter + 150 ms Stability Gate | ~3 ms |
| **Model Inference** | INT8 TFLite 1D-CNN on ESP32 | ~35 ms |
| **Wireless Transmission** | BLE GATT Notification | ~5 ms |
| **App Processing & Render** | Bilingual Mapping + Output Frame | ~3 ms |
| **Total End-to-End Latency** | **Complete System** | **~51 ms** |

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Microcontroller & Hardware** | ESP32-WROOM-32, I2C, BLE GATT |
| **Sensors & Power** | Spectra Symbol 2.2" Flex Sensors, MPU6050 6-Axis IMU, 1000 mAh LiPo + TP4056 |
| **Edge ML Runtime** | TensorFlow Lite for Microcontrollers (INT8 Quantized) |
| **Model Training & Evaluation** | Python 3.9+, TensorFlow/Keras, NumPy, Pandas, Scikit-Learn |
| **Vision Baseline & UI** | MediaPipe Hands, OpenCV, Streamlit |

---

## Repository Structure

```text
isl-recognition-system/
├── assets/
│   ├── accuracy report.png
│   ├── block diagram.png
│   ├── confusion matrix.png
│   ├── dashboard.png
│   ├── dashboard2.png
│   ├── flex sensors.png
│   ├── glove.png
│   ├── graph2.png
│   └── precision vs recall.png
├── app.py                  # Interactive Streamlit application (vision baseline & demo)
├── evaluate.py             # Model evaluation script (confusion matrix & classification report)
├── metrics.py              # Precision, Recall, and F1-score calculation utilities
├── requirements.txt        # Python package dependencies
├── .gitignore              # Git ignored files and build artifacts
├── LICENSE                 # MIT License
└── README.md               # System documentation, benchmarks, and architecture
```
## Getting Started

### 1. Run the Software Baseline & Evaluation Locally
Anyone can run the vision baseline (`app.py`) and model evaluation scripts (`evaluate.py`) without the physical glove hardware:

```bash
git clone [https://github.com/ruthcore-cloud/isl-recognition-system.git](https://github.com/ruthcore-cloud/isl-recognition-system.git)
cd isl-recognition-system

python -m venv venv
venv\Scripts\activate        # Windows (use `source venv/bin/activate` on macOS/Linux)
pip install -r requirements.txt
# Launch the interactive recognition app
python -m streamlit run app.py

# Run classification metrics & confusion matrix evaluation
python evaluate.py
```
### Edge Firmware Deployment (Hardware Prototype)
1. Wire the 5x flex sensors (via 10kΩ voltage dividers) to the ESP32 ADC pins and the MPU6050 IMU to the I2C bus (`SDA`/`SCL`).
2. Flash the C++ Arduino firmware with the quantized `model_data.h` TFLite header onto the **ESP32-WROOM-32**.
3. Perform the 2-step startup calibration (open palm → closed fist) and pair via **BLE** to begin real-time inference.

---

## Future Roadmap
* **Dynamic Word & Sentence Recognition:** Extend from 26 static alphabets to continuous ISL words and phrases using temporal sequence models (CNN-LSTM / Tiny-Transformer).
* **Expanded Dravidian Language Support:** Add Malayalam, Kannada, and Telugu output mappings alongside English and Tamil.
* **Custom Miniaturized PCB:** Consolidate the ESP32, voltage dividers, and TP4056 charging circuitry onto a single compact wrist-mounted PCB.
