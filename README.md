# Smart Gesture Recognition Doorbell — EDGE AI (Assignments 3 & 4)

**Team 3 – Phoenix** · AI255TBD Edge AI (Modules 3 & 4)  
**Members:** Pavan R, Shreyank D K, Adarsh K R, Ankitha A  
**Target Hardware:** ESP32-S3-DevKitC-1 N16R8 (16 MB Flash, 8 MB OPI PSRAM)

---

## Overview

This project implements an offline, on-device 6-axis IMU gesture recognition system running on an **ESP32-S3** microcontroller with no cloud dependency. Using 2-second motion windows (`100` samples × `6` channels at `50 Hz`: `ax, ay, az, gx, gy, gz` in raw `int16`), a compact MLP (`600 → 64 → 32 → 6`, `40,742` parameters) classifies six doorbell gestures:

| Class | Gesture | Doorbell Action |
|---:|---|---|
| `0` | `idle` | Nobody there |
| `1` | `wave` | Ring the bell |
| `2` | `circle` | Leave a message |
| `3` | `shake` | Urgent |
| `4` | `knock` | Knock-knock |
| `5` | `tilt` | Do not disturb |

---

## What We Built & Completed (Tasks 1–9)

1. **Task 1 – Sensor Data Analysis:** Loaded Team 3's balanced synthetic dataset (`600` training and `120` held-out test windows, `int16`), verified zero saturated samples, and visualised all six gesture waveforms (`plots/gestures.png`).
2. **Task 2 – Float32 Baseline MLP:** Normalised inputs per channel using training statistics (`MU`, `SD`) and trained the `600 → 64 → 32 → 6` MLP (`40,742` parameters, `162,968` bytes `float32`), achieving **`0.900`** (`108/120`) test accuracy (`plots/task2_float_cm.png`).
3. **Task 3 – Custom Integer Quantiser:** Implemented symmetric per-tensor weight quantisation (`quantise_tensor`), 300-window activation calibration (`calibrate`), `int32` bias scaling (`quantise`), and an integer-only forward pass (`int_forward`) matching `doorbell_gesture/mlp.h`. Verified `PTQ8` achieves **`0.900`** accuracy with **`120/120`** prediction agreement against the float model.
4. **Task 4 – Post-Training Quantisation (PTQ) Sweep:** Evaluated PTQ across `8, 6, 4, 3, 2`-bit weights with 8-bit activations (`0.900`, `0.892`, `0.892`, `0.875`, and `0.325`), documenting the accuracy-vs-storage trade-off (`plots/task4_ptq_tradeoff.png`, `plots/task4_per_class_acc.png`).
5. **Task 5 – Quantisation-Aware Training (QAT):** Implemented `fake_quant` with a Straight-Through Estimator (STE) and fine-tuned across all five bit widths, recovering 2-bit accuracy from `0.325` (PTQ) to **`0.858`** (`+53.3 pp`, `plots/ptq_vs_qat.png`, `plots/task5_qat2_cm.png`).
6. **Task 6 – ESP32-S3 Deployment:** Exported `float`, `ptq8`, `ptq2`, and `qat2` to `checkpoints/*.npz` and `doorbell_gesture/model.h`, flashed each to the ESP32-S3, and verified **`120/120`** laptop-vs-board `c`-kernel prediction agreement (`results/results_*.json`).
7. **Task 7 – Memory Placement Analysis:** Benchmarked Flash, internal SRAM, and external OPI PSRAM under warm and cold cache conditions (`plots/placement.png`). All four models fit in internal SRAM, where execution is fastest.
8. **Task 8 – ESP-NN Kernel Benchmarking:** Compared plain C (`c`), portable ESP-NN (`ansi`), and ESP32-S3 vector SIMD (`simd`) kernels. `simd` achieved a **`5.14×` speed-up** over `c` (`3263.3 µs → 634.9 µs` for `ptq8`), with minor fixed-point requantisation tie-breaks on `ptq2` (`113/120`) and `qat2` (`115/120`, improving `qat2` board accuracy to `0.875`).
9. **Task 9 – Final Verdict:** Selected **`ptq8` (`sram + simd`)** as the shipping configuration, retaining full **`0.900`** accuracy at **`634.9 µs`** latency and **`41,048 B`** footprint (`plots/verdict.png`).

---

## Final Results Summary (ESP32-S3-DevKitC-1 N16R8)

| Model | Weight Bits | Stored Size | Packed Model Size | Board Acc (`c`) | Best Latency | Recommended Config |
|---|---:|---:|---:|---:|---:|---|
| `float` | `32` | `162,968 B` | `162,968 B` | `0.900` | `2241.5 µs` | `sram + c` |
| **`ptq8`** | **`8`** | **`41,048 B`** | **`41,048 B`** | **`0.900`** | **`634.9 µs`** | **`sram + simd` (Ship)** |
| `ptq2` | `2` | `41,048 B` | `10,568 B` | `0.325` | `634.9 µs` | `sram + simd` |
| `qat2` | `2` | `41,048 B` | `10,568 B` | `0.858` *(ANSI/SIMD: `0.875`)* | `634.8 µs` | `sram + simd` |

---

## Repository Structure

```text
edge_ai_assignment3_4/
├── doorbell_gesture.ipynb       # Complete 9-task notebook with saved outputs
├── TEAMS.csv                    # Team roster (Team 3 = Phoenix)
├── doorbell_gesture/            # ESP32-S3 Arduino firmware
│   ├── doorbell_gesture.ino     # Serial protocol, placement, cache-eviction & benchmark loop
│   ├── mlp.h                    # On-device float32 & int8 runtime (c / ansi / simd)
│   └── model.h                  # Generated C header from scripts/export_model.py
├── scripts/                     # Host-side data, export, and board-benchmark utilities
│   ├── team_motion.py           # Deterministic 6-axis IMU dataset generator
│   ├── export_model.py          # Converts checkpoints/*.npz -> doorbell_gesture/model.h
│   ├── board_link.py            # USB CDC serial client (921600 baud, CRC-32 frames)
│   └── run_on_board.py          # Automated accuracy & Flash/SRAM/PSRAM benchmark runner
├── checkpoints/                 # Saved .npz models (float, ptq8, ptq2, qat2)
├── results/                     # Hardware benchmark outputs (results_*.json)
├── plots/                       # Saved visualisations from Tasks 1–9
└── docs/                        # Detailed engineering logs, parameter register & task reports
```

---

## Reproducing Locally

### 1. Python Environment
Using Python `3.10–3.12` (project uses `.venv` with `Python 3.11.15`):
```zsh
python3.11 -m venv .venv
.venv/bin/pip install numpy pyserial matplotlib torch jupyter
```
Open [doorbell_gesture.ipynb](doorbell_gesture.ipynb) with the `.venv` kernel (`Python 3.11 (.venv - Edge AI A3&4)`).

### 2. ESP32-S3 Firmware & Benchmarking
1. In **Arduino IDE** (with `esp32` by Espressif Systems `3.x`, e.g., `3.3.13`), open `doorbell_gesture/doorbell_gesture.ino` and configure:
   - **Board:** `ESP32S3 Dev Module`
   - **USB CDC On Boot:** `Enabled`
   - **PSRAM:** `OPI PSRAM`
2. Export a checkpoint, upload the sketch, and run the benchmark from the project root:
   ```zsh
   python scripts/export_model.py checkpoints/model_ptq8.npz
   # Upload doorbell_gesture/doorbell_gesture.ino via Arduino IDE
   python scripts/board_link.py ports
   python scripts/run_on_board.py --team 3 --port <PORT>
   ```
