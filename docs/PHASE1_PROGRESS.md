# Phase 1 Progress Tracker

Checklist for all six Phase 1 stages. Each stage tracks **Implementation**, **Execution**, **Verification**, **Documentation**, and **Understanding** separately.

> Execution durations below are from the original fresh-kernel runs; the verification metrics have been reconciled with the latest saved notebook outputs and board result files.

---

## Stage 0: Environment Setup
- [x] **Implementation:** Located project directory, verified all original files untouched, verified Team 3 (`Phoenix`) in `TEAMS.csv`, created `.venv` with Python 3.11.15, installed required packages, registered Jupyter kernel, checked Arduino IDE & ESP32 3.x package, and created `docs/` structure. *(Kernel & verification finalized at end of Stage 0).*
- [x] **Execution:** Executed Python/pip/venv checks, package installation, kernel registration, and hardware readiness checks; logged in `03_EXECUTION_LOG.md`.
- [x] **Verification:** Verified Python version (3.10–3.12), package imports/versions, `.venv` isolation, Jupyter kernel availability, and unmodified original files.
- [x] **Documentation:** Created `00_PROJECT_OVERVIEW.md`, `01_ENVIRONMENT_AND_SETUP.md`, `02_PARAMETER_REGISTER.md`, `03_EXECUTION_LOG.md`, `04_ISSUES_AND_RESOLUTIONS.md`, and `PHASE1_PROGRESS.md`.
- [x] **Understanding:** Understood the end-to-end architecture (`scripts/team_motion.py` → `doorbell_gesture.ipynb` → `scripts/export_model.py` → `doorbell_gesture/model.h` → `doorbell_gesture/doorbell_gesture.ino` / `doorbell_gesture/mlp.h` → `scripts/run_on_board.py`), the `demo` model role, and hardware configuration requirements.

---

## Stage 1: Task 1 – Sensor Data
- [x] **Implementation:** Set `TEAM = 3` in `doorbell_gesture.ipynb`, added explanatory comments to Cell 3, and added Cell 4 for dataset shape, class balance, channel range, and saturation inspection.
- [x] **Execution:** Executed Cells 0–4 in a fresh `edge_ai_assignment3_4` kernel (`Python 3.11 (.venv - Edge AI A3&4)`), generating `gestures.png` and saving notebook outputs.
- [x] **Verification:** Confirmed `(600, 100, 6)` train and `(120, 100, 6)` test `int16` arrays, balanced `100`/`20` per-class counts, `0` saturated samples, and visually inspected `gestures.png`.
- [x] **Documentation:** Updated `00_PROJECT_OVERVIEW.md`, `02_PARAMETER_REGISTER.md`, `03_EXECUTION_LOG.md`, `04_ISSUES_AND_RESOLUTIONS.md`, `PHASE1_PROGRESS.md`, and created `05_TASK1_SENSOR_DATA_ANALYSIS.md`.
- [x] **Understanding:** Explained physical signatures of `idle`, `wave`, `circle`, `shake`, `knock`, and `tilt` in `ax/ay/az` (`g`) and `gx/gy/gz` (`deg/s`), and why gravity keeps accelerometer readings non-zero during `idle`.

---

## Stage 2: Task 2 – Float Model
- [x] **Implementation:** Preserved exact `MLP` (`600 → 64 → 32 → 6`), per-channel `MU`/`SD` normalisation, and `train(epochs=60, lr=1e-3, seed=3)` in Cell 7; added Cell 8 for layer-wise parameter verification, train/test loss & accuracy, and confusion matrix (`task2_float_cm.png`).
- [x] **Execution:** Restarted fresh `edge_ai_assignment3_4` kernel and executed Cells 0–8 in `4.36 s`, saving outputs to `doorbell_gesture.ipynb`.
- [x] **Verification:** Confirmed `40,742` parameters (`162,968` bytes `float32`), train acc `1.0000` (loss `0.0033`), test acc `FLOAT_ACC = 0.900` (`108/120`, loss `0.5551`), and visually verified `task2_float_cm.png`.
- [x] **Documentation:** Created `06_TASK2_FLOAT_MODEL.md` and updated `00_PROJECT_OVERVIEW.md`, `02_PARAMETER_REGISTER.md`, `03_EXECUTION_LOG.md`, `04_ISSUES_AND_RESOLUTIONS.md`, and `PHASE1_PROGRESS.md`.
- [x] **Understanding:** Explained per-channel training-only normalisation, layer-wise parameter calculations, and why `shake`/`knock` account for all 12 test misclassifications in the flattened MLP.

---

## Stage 3: Task 3 – Quantiser (TODOs 1–3)
- [x] **Implementation:** Implemented `quantise_tensor` (TODO 1), `calibrate` (TODO 2a), `quantise` (TODO 2b), and `int_forward` (TODO 3) in `doorbell_gesture.ipynb`, plus Cell 18 detailed validation.
- [x] **Execution:** Executed Cells 0–18 in a fresh `edge_ai_assignment3_4` kernel in `4.36 s`.
- [x] **Verification:** Latest saved run passes the quantiser checks (`Wq` `int8`, `bq` `int32`, 2-bit `[-1, 0, 1]`); PTQ8 accuracy is `0.900` and agrees with float predictions on `120/120` windows.
- [x] **Documentation:** Created `07_TASK3_QUANTISER.md` and updated `00_PROJECT_OVERVIEW.md`, `02_PARAMETER_REGISTER.md`, `03_EXECUTION_LOG.md`, `04_ISSUES_AND_RESOLUTIONS.md`, and `PHASE1_PROGRESS.md`.
- [x] **Understanding:** Documented symmetric per-tensor scaling, zero point `0`, `int32` bias units (`in_scale * w_scale`), `float32` requantisation multipliers, and correspondence with `doorbell_gesture/mlp.h`.

---

## Stage 4: Task 4 – PTQ Experiments
- [x] **Implementation:** Preserved Cell 21 PTQ sweep (`BITS = [8, 6, 4, 3, 2]`) and added Cell 22 for range/dtype validation, prediction agreement, per-class accuracy, storage calculations, and comparison plots.
- [x] **Execution:** Executed Cells 0–22 in a fresh `edge_ai_assignment3_4` kernel in `4.45 s`.
- [x] **Verification:** Latest PTQ accuracies are `{8: 0.900, 6: 0.892, 4: 0.892, 3: 0.875, 2: 0.325}`; `Wq` stays within `±qmax`, `bq` is `int32`, and the PTQ plots were refreshed from the saved notebook cells.
- [x] **Documentation:** Created `08_TASK4_PTQ_EXPERIMENTS.md` and updated `00_PROJECT_OVERVIEW.md`, `02_PARAMETER_REGISTER.md`, `03_EXECUTION_LOG.md`, `04_ISSUES_AND_RESOLUTIONS.md`, and `PHASE1_PROGRESS.md`.
- [x] **Understanding:** Explained the accuracy trade-off: PTQ is `0.900` at 8-bit, `0.892` at 6/4-bit, `0.875` at 3-bit, and `0.325` at 2-bit (`20,320 B` theoretical at 4-bit; ternary `{-1, 0, +1}` at 2-bit), plus packed versus `int8` container storage.

---

## Stage 5: Task 5 – QAT (TODO 4)
- [x] **Implementation:** Implemented `fake_quant` (TODO 4) with STE (`x + (q - x).detach()`) in Cell 24 and added Cell 26 for STE gradient verification, PTQ vs QAT table, per-class recovery, and 2-bit QAT confusion matrix.
- [x] **Execution:** Executed Cells 0–26 in a fresh `edge_ai_assignment3_4` kernel in `6.54 s` (~`2.09 s` for QAT sweep).
- [x] **Verification:** Confirmed STE forward & gradient `[1, 1, 1, 1]`, QAT accuracies `{8: 0.917, 6: 0.917, 4: 0.917, 3: 0.908, 2: 0.858}`, and refreshed `ptq_vs_qat.png`, `task5_per_class_ptq_vs_qat.png`, and `task5_qat2_cm.png` from the saved notebook cells.
- [x] **Documentation:** Created `09_TASK5_QAT_EXPERIMENTS.md` and updated `00_PROJECT_OVERVIEW.md`, `02_PARAMETER_REGISTER.md`, `03_EXECUTION_LOG.md`, `04_ISSUES_AND_RESOLUTIONS.md`, and `PHASE1_PROGRESS.md`.
- [x] **Understanding:** Explained how `x + (q - x).detach()` outputs `q` in the forward pass while passing unit gradients `dy/dx = 1` in the backward pass so ternary `{-1, 0, +1}` weights adapt to quantisation noise.

---

## Stage 6: Task 6 – On-Board Deployment
- [x] **Implementation:** Exported `model_float.npz`, `model_ptq8.npz`, `model_ptq2.npz`, and `model_qat2.npz` to `checkpoints/` and converted each to `doorbell_gesture/model.h` via `scripts/export_model.py`.
- [x] **Execution:** Flashed each model to ESP32-S3-DevKitC-1 N16R8 and ran `scripts/run_on_board.py --team 3`, saving `results/results_*.json`.
- [x] **Verification:** Verified `120/120` laptop-vs-board `c`-kernel agreement for all four models (`float`: `0.900`, `ptq8`: `0.900`, `ptq2`: `0.325`, `qat2`: `0.858`).
- [x] **Documentation:** Notebook Task 6 outputs saved and `00_PROJECT_OVERVIEW.md` / `PHASE1_PROGRESS.md` updated.
- [x] **Understanding:** Confirmed `int_forward` in NumPy reproduces `mlp.h` plain-C integer arithmetic bit-for-bit.

---

## Stage 7: Task 7 – Memory Placement (Flash, SRAM, PSRAM)
- [x] **Implementation:** Executed `PLACE flash|sram|psram` warm (`n=200`) and cold (`n=100`) benchmarks via `scripts/run_on_board.py`.
- [x] **Execution:** Collected all placement timings across `float`, `ptq8`, `ptq2`, and `qat2` and generated `plots/placement.png`.
- [x] **Verification:** Confirmed all models fit in internal SRAM (`place_errors: {}`) and recorded SRAM as fastest (`2241.5 us` for `float`, `~3263 us` for `int8` `c`-kernel).
- [x] **Documentation:** Notebook Task 7 table/plot saved and `00_PROJECT_OVERVIEW.md` / `PHASE1_PROGRESS.md` updated.
- [x] **Understanding:** Explained memory hierarchy latency differences between Flash, internal SRAM, and external OPI PSRAM.

---

## Stage 8: Task 8 – Faster Maths (ESP-NN Kernels)
- [x] **Implementation:** Benchmarked `c`, `ansi`, and `simd` kernels on `ptq8`, `ptq2`, and `qat2`.
- [x] **Execution:** Recorded warm SRAM latencies and prediction agreement in `results/results_*.json` and notebook Cell 35.
- [x] **Verification:** Confirmed `5.14×` SIMD speed-up (`3263.3 us → 634.9 us` for `ptq8`) and observed `120/120` agreement on `ptq8`, `113/120` on `ptq2`, and `115/120` on `qat2` (`0.858 → 0.875`).
- [x] **Documentation:** Notebook Task 8 outputs saved and `00_PROJECT_OVERVIEW.md` / `PHASE1_PROGRESS.md` updated.
- [x] **Understanding:** Explained why ESP-NN fixed-point `(qMult, qShift)` requantisation can flip borderline predictions compared to `float32` `REQUANT`.

---

## Stage 9: Task 9 – The Verdict
- [x] **Implementation:** Consolidated size, latency, and accuracy across `float`, `ptq8`, `ptq2`, and `qat2` in Cell 38.
- [x] **Execution:** Generated `plots/verdict.png` and summary comparison table.
- [x] **Verification:** Verified final metrics (`float`: `0.900` / `2241.5 us`; `ptq8`: `0.900` / `634.9 us`; `ptq2`: `0.325` / `634.9 us`; `qat2`: `0.858` / `634.8 us`).
- [x] **Documentation:** Updated `00_PROJECT_OVERVIEW.md`, `PHASE1_PROGRESS.md`, and `README.md`.
- [x] **Understanding:** Selected `ptq8` (`sram + simd`) for deployment based on zero accuracy loss (`0.900`), fastest latency (`634.9 us`), and `41,048 B` footprint.
