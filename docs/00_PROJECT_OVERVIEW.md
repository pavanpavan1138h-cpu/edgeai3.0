# 00 – Project Overview

## 1. Project Identification

| Field | Value |
|---|---|
| **Course / Module** | AI255TBD Edge AI — Module 3 (Quantised Model Deployment) & Module 4 (Motion Model and Hardware Analysis) |
| **Project Title** | EDGE AI – Smart Gesture Recognition Doorbell (*The Doorbell That Reads Your Hand*) |
| **Team Number** | 3 |
| **Team Name** | Phoenix |
| **Team Members** | Pavan R, Shreyank D K, Adarsh K R, Ankitha A (per `TEAMS.csv`) |
| **Target Hardware** | ESP32-S3-DevKitC-1 N16R8 (16 MB Flash, 8 MB OPI PSRAM) |
| **Development Environment** | Antigravity (Jupyter Notebook interface + terminal) & Arduino IDE (`esp32` by Espressif Systems 3.x) |
| **Primary Notebook** | `doorbell_gesture.ipynb` |
| **Submission Deadline** | Sunday 13 December 2026, 11:59 PM |

---

## 2. Project Objective

Build, quantise, deploy, and benchmark an on-device 6-axis IMU gesture-recognition neural network on an **ESP32-S3** microcontroller with **no cloud dependency**.

The smart doorbell classifies 2-second motion windows (100 samples × 6 channels at 50 Hz: `ax, ay, az, gx, gy, gz` as raw `int16` counts) into six gestures:

| Class Index | Gesture | Doorbell Meaning |
|---|---|---|
| 0 | `idle` | Nobody there |
| 1 | `wave` | Ring the bell |
| 2 | `circle` | Leave a message |
| 3 | `shake` | Urgent |
| 4 | `knock` | Knock-knock |
| 5 | `tilt` | Do not disturb |

The core pedagogical goal is to understand how numbers transform across the full edge AI pipeline: from `float32` training → symmetric/asymmetric integer quantisation (`int8` weights/activations, `int32` biases) → low-bit PTQ & QAT → embedded C/ESP-NN execution across Flash, internal SRAM, and external PSRAM.

---

## 3. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│ HOST (Laptop / Antigravity + Python .venv)                              │
│                                                                         │
│  scripts/team_motion.py ──▶ doorbell_gesture.ipynb ──▶ checkpoints/     │
│                                                       model_*.npz       │
│  (600 train,        (Train Float MLP, PTQ,      (float, ptq8,           │
│   120 test)          QAT, int_forward)           ptq2, qat2)            │
│                                                    │                    │
│                                                    ▼                    │
│                                      scripts/export_model.py            │
│                                                    │                    │
│                                                    ▼                    │
│                                      doorbell_gesture/model.h           │
└────────────────────────────────────────────────────┬────────────────────┘
                                                     │ Arduino IDE Upload
                                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ TARGET (ESP32-S3-DevKitC-1 N16R8)                                       │
│                                                                         │
│  doorbell_gesture.ino ──▶ mlp.h (c / ansi / simd kernels)               │
│  (Serial 921600 baud,     (Weights placed in Flash / SRAM / PSRAM)      │
│   CRC32 binary frames)                                                  │
└────────────────────────────────────────────────────┬────────────────────┘
                                                     │ USB CDC Serial
                                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ MEASUREMENT & VERIFICATION (Host)                                       │
│                                                                         │
│  scripts/board_link.py ◀──▶ scripts/run_on_board.py                     │
│                                   └──▶ results/results_<model>.json     │
│  (PING, INFO, PLACE, KERNEL, STREAM, BENCH warm/cold)                   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Assignment 3 & Assignment 4 Scope

Assignments 3 and 4 are combined into a single end-to-end experiment:

- **Assignment 3 (Tasks 1–6 — Quantised Model Deployment):**
  Explore synthetic 6-axis IMU data, train the baseline `float32` MLP (`600 → 64 → 32 → 6`), implement symmetric per-tensor weight quantisation, activation calibration, `int32` bias scaling, and integer-only inference (`int_forward`), evaluate PTQ across 8/6/4/3/2 bits, implement `fake_quant` with Straight-Through Estimator (STE) for QAT, and deploy `float`, `ptq8`, `ptq2`, and `qat2` to the ESP32-S3.
- **Assignment 4 (Tasks 7–9 — Motion Model and Hardware Analysis):**
  Measure inference latency and memory fit across three weight storage locations (**Flash**, **internal SRAM**, **external OPI PSRAM**) under **warm** (cache-hot) and **cold** (cache-evicted) conditions, compare three `int8` execution kernels (`c`, ESP-NN `ansi`, ESP-NN `simd` vector instructions), verify laptop-vs-board bit-exactness/agreement, and synthesize a final deployment recommendation.

---

## 5. Provided Source Files and Purposes

| File / Directory | Purpose | Editable? |
|---|---|---|
| `README.md` | Complete assignment specification, setup instructions, task descriptions, submission requirements, and troubleshooting table. | No |
| `TEAMS.csv` | Team roster mapping team numbers (1–30) to team names and member names. Team 3 is **Phoenix**. | No |
| `scripts/team_motion.py` | Deterministic synthetic 6-axis IMU data generator seeded by team number (`600` training windows, `120` held-out test windows; `100 × 6` `int16`). | No |
| `doorbell_gesture.ipynb` | Main 9-task Jupyter notebook containing data loading, baseline MLP, 4 TODOs (quantisation & QAT), plotting, and board result analysis. | Yes (set `TEAM = 3` and implement 4 TODOs; untouched in Stage 0) |
| `scripts/export_model.py` | Validates `checkpoints/*.npz` model files and exports C header `doorbell_gesture/model.h`. | No |
| `scripts/board_link.py` | Host-side USB serial protocol client (`921600` baud, text commands & CRC-32 binary frames). | Extendable if needed |
| `scripts/run_on_board.py` | Automated hardware benchmark script: streams 120 test windows across all supported kernels and benchmarks Flash/SRAM/PSRAM (warm & cold), outputting `results/results_<model>.json`. | No |
| `checkpoints/` | Notebook-generated `.npz` models used for board export. | Generated |
| `results/` | Per-model board accuracy, memory-placement, and timing data. | Generated |
| `doorbell_gesture/doorbell_gesture.ino` | ESP32-S3 Arduino sketch implementing serial command parser (`PING`, `INFO`, `PLACE`, `KERNEL`, `BENCH`, `STREAM`), cache eviction, and timing. | Should not need editing |
| `doorbell_gesture/mlp.h` | On-device inference runtime supporting `float32` and `int8` models, memory placement (`mlpPlace`), fixed-point requantisation, and `c`/`ansi`/`simd` kernels. | No (read-only reference) |
| `doorbell_gesture/model.h` | Generated C header containing model weights, biases, normalisation stats, and scales. | Overwritten by `scripts/export_model.py` during Task 6 |

---

## 6. The Nine Assignment Tasks

1. **Task 1 – The sensor (Completed):** Load Team 3's `600` training and `120` held-out test IMU windows (`(100, 6)` `int16`), verify balanced class counts (`100` train / `20` test per gesture) and physical channel ranges, and plot one representative window of each of the 6 gestures (`gestures.png`) to understand their time-domain accelerometer and gyroscope signatures.
2. **Task 2 – The float model (Completed):** Normalise per channel using training `MU`/`SD`, flatten to `600` features, train the baseline `float32` MLP (`600 → 64 → 32 → 6`, `40,742` parameters, `162,968` bytes) for `60` epochs with `Adam` (`lr=1e-3`, `seed=3`), and establish `FLOAT_ACC = 0.900` (`108/120`) plus confusion-matrix baseline (`task2_float_cm.png`).
3. **Task 3 – Your quantiser (Completed — TODOs 1–3):** Implemented `quantise_tensor` (symmetric per-tensor), `calibrate` (`300` training windows, `[8.98, 24.94, 36.72]`), `quantise` (`int8` weights, `int32` biases), and `int_forward` (integer-only inference matching `mlp.h`). Verified `PTQ8` achieves `0.900` accuracy and `100%` (`120/120`) prediction agreement with `float_forward`.
4. **Task 4 – How low can you go? (Completed):** Evaluated PTQ across `BITS = [8, 6, 4, 3, 2]` with 8-bit activations. Accuracy was `0.900`, `0.892`, `0.892`, `0.875`, and `0.325` respectively (`task4_ptq_tradeoff.png`, `task4_per_class_acc.png`).
5. **Task 5 – The rescue (Completed — TODO 4):** Implemented `fake_quant` with Straight-Through Estimator (`x + (q - x).detach()`) and ran QAT fine-tuning (`15` epochs, `lr=3e-4`, `seed=1003`) across `BITS = [8, 6, 4, 3, 2]`. QAT accuracies were `0.917`, `0.917`, `0.917`, `0.908`, and `0.858`; at 2 bits it improved over PTQ2 (`0.325`) by `53.3` percentage points, while remaining below the `0.900` float baseline (`ptq_vs_qat.png`).
6. **Task 6 – Onto the board (Completed):** Exported `float`, `ptq8`, `ptq2`, and `qat2` to `checkpoints/*.npz` and `doorbell_gesture/model.h`, flashed each to ESP32-S3, and ran `scripts/run_on_board.py`. Verified `120/120` laptop-vs-board `c`-kernel prediction agreement across all four models (`results/results_*.json`).
7. **Task 7 – Where does the model live? (Completed):** Benchmarked Flash, internal SRAM, and external OPI PSRAM under warm and cold cache conditions (`placement.png`). All four models fit in SRAM; `ptq8`/`ptq2`/`qat2` (`41,048 B`) run fastest in SRAM (`~3263 us` with `c`), while `float` (`162,968 B`) drops from `6465.4 us` (Flash) to `2241.5 us` (SRAM).
8. **Task 8 – Faster maths (ESP-NN) (Completed):** Compared `c`, `ansi`, and `simd` kernels for `int8` models in SRAM. ESP-NN `simd` achieved `~5.14×` speed-up over `c` (`3263.3 us → 634.9 us` for `ptq8`), with `120/120` agreement on `ptq8` and minor tie-breaking differences on `ptq2` (`113/120`) and `qat2` (`115/120`, accuracy `0.858 → 0.875`).
9. **Task 9 – The verdict (Completed):** Consolidated size, latency, and accuracy across all variants (`verdict.png`). Selected **`ptq8` (`sram + simd`)** as the shipping configuration: full `0.900` accuracy, `634.9 us` latency, and `41,048 B` footprint.

---

## 7. Development Environment

- **IDE / Notebook UI:** Antigravity IDE with built-in Jupyter Notebook support.
- **Python Environment:** Project-local `.venv` using Python 3.11 (`3.11.15`), satisfying the assignment requirement of Python 3.10–3.12.
- **Documentation:** Maintained in `docs/` (`00`–`04` and `PHASE1_PROGRESS.md`).
