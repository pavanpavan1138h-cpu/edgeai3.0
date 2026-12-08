# 03 – Execution Log

Chronological log of all setup commands, verification runs, and notebook operations.

> **Historical entries:** Earlier PTQ/QAT measurements below record the initial experiment run. The latest saved notebook, result files, and current summaries in `docs/07_TASK3_QUANTISER.md` through `docs/09_TASK5_QAT_EXPERIMENTS.md` contain the final metrics.

---

## Stage 0: Project Setup & Verification

### EXE-001 — Workspace File Inspection
- **Date & Time:** 2026-12-03 21:20:37 +05:30
- **Command:** `ls -la && ls -la doorbell_gesture/`
- **Input Files:** Workspace root & `doorbell_gesture/`
- **Parameters Used:** None
- **Expected Outcome:** Confirm all 10 required original assignment files exist.
- **Actual Outcome:** All 10 required project files were present in the original root-level layout (`README.md`, `TEAMS.csv`, `board_link.py`, `doorbell_gesture.ipynb`, `export_model.py`, `run_on_board.py`, `team_motion.py`, `doorbell_gesture/doorbell_gesture.ino`, `doorbell_gesture/mlp.h`, `doorbell_gesture/model.h`); the host Python scripts were later moved under `scripts/`.
- **Duration:** ~3 s
- **Errors / Warnings:** None
- **Output Files:** None
- **Status:** **PASS**

### EXE-002 — Notebook Structure Inspection
- **Date & Time:** 2026-12-03 21:20:45 +05:30
- **Command:** `python3 -c "import json; ..."` (read-only inspection of `doorbell_gesture.ipynb`)
- **Input Files:** `doorbell_gesture.ipynb`
- **Parameters Used:** None
- **Expected Outcome:** Verify valid JSON notebook structure, cell count, task sections, and `TEAM = None` / TODO placeholders.
- **Actual Outcome:** Valid notebook with 37 cells covering Tasks 1–9 and 4 TODOs (`quantise_tensor`, `calibrate`/`quantise`, `int_forward`, `fake_quant`). `TEAM = None`.
- **Duration:** ~3 s
- **Errors / Warnings:** None
- **Output Files:** None
- **Status:** **PASS**

### EXE-003 — System & Python Version Discovery
- **Date & Time:** 2026-12-03 21:20:58 +05:30
- **Command:** `sw_vers && uname -m && sysctl -n machdep.cpu.brand_string && python3 --version && which python3 && python3 -m pip --version || true; for v in 3.10 3.11 3.12 3.13; do which python$v 2>/dev/null && python$v --version; done; ls -la .venv 2>/dev/null || echo "No .venv found"`
- **Input Files:** None
- **Parameters Used:** None
- **Expected Outcome:** Identify OS, CPU architecture, available Python 3.10–3.12 interpreters, and existing `.venv`.
- **Actual Outcome:** macOS 27.2 (`26B123`), `arm64`, Apple M1 Pro. Default `python3` is `3.13.9` (`/opt/anaconda3/bin/python3`). Found `/Users/apple/.local/bin/python3.11` (`Python 3.11.15`). No existing `.venv`.
- **Duration:** ~3 s
- **Errors / Warnings:** None (`python3.10` and `python3.12` not found, expected).
- **Output Files:** None
- **Status:** **PASS**

### EXE-004 — Python 3.11 `venv` / `pip` & Global Jupyter Check
- **Date & Time:** 2026-12-03 21:21:05 +05:30
- **Command:** `/Users/apple/.local/bin/python3.11 -m pip --version || true; /Users/apple/.local/bin/python3.11 -m venv --help >/dev/null && echo "venv module OK"; which jupyter && jupyter --version || echo "no global jupyter"; sysctl -n hw.memsize`
- **Input Files:** None
- **Parameters Used:** None
- **Expected Outcome:** Confirm Python 3.11 `venv` and `pip` work and check RAM/Jupyter status.
- **Actual Outcome:** `pip 26.0.1` working, `venv module OK`, global `/opt/anaconda3/bin/jupyter` present, RAM `34359738368` bytes (32 GiB).
- **Duration:** ~3 s
- **Errors / Warnings:** None
- **Output Files:** None
- **Status:** **PASS**

### EXE-005 — Virtual Environment Creation & Package Installation
- **Date & Time:** 2026-12-03 21:21:12 +05:30 – 21:21:46 +05:30
- **Command:** `/Users/apple/.local/bin/python3.11 -m venv .venv && .venv/bin/python -m pip install --upgrade pip && .venv/bin/pip install numpy pyserial matplotlib torch jupyter`
- **Input Files:** None
- **Parameters Used:** Python `3.11.15`; packages: `numpy`, `pyserial`, `matplotlib`, `torch`, `jupyter`
- **Expected Outcome:** Create `.venv` and install all required packages without modifying global Python.
- **Actual Outcome:** `.venv` created; `pip` upgraded to `26.3`; installed `numpy-2.4.6`, `pyserial-3.5`, `matplotlib-3.11.2`, `torch-2.15.0`, `jupyter-1.1.1`, `ipykernel-7.4.0`, `notebook-7.6.5`, `jupyterlab-4.6.6`, and dependencies.
- **Duration:** ~34 s
- **Errors / Warnings:** None
- **Output Files:** `.venv/`
- **Status:** **PASS**

### EXE-006 — Hardware Readiness Check (Arduino IDE & ESP32 Core)
- **Date & Time:** 2026-12-03 21:21:28 +05:30
- **Command:** `ls -d "/Applications/Arduino IDE.app" "/Applications/Arduino.app" 2>/dev/null || echo "Arduino IDE app not found in /Applications"; which arduino-cli 2>/dev/null && arduino-cli version || echo "arduino-cli not found"; ls -la ~/Library/Arduino15/packages/esp32/hardware/esp32/ 2>/dev/null || echo "No esp32 hardware package in ~/Library/Arduino15"; ls /dev/cu.* 2>/dev/null || true`
- **Input Files:** None
- **Parameters Used:** None
- **Expected Outcome:** Check Arduino IDE, `esp32` 3.x core, and connected serial ports.
- **Actual Outcome:** `/Applications/Arduino IDE.app` found; `esp32` core `3.3.13` found in `~/Library/Arduino15/packages/esp32/hardware/esp32/3.3.13`; `arduino-cli` not installed; no ESP32-S3 USB serial port connected yet.
- **Duration:** ~2 s
- **Errors / Warnings:** None (board not connected is recorded as pending).
- **Output Files:** None
- **Status:** **PASS** (Software ready; board connection PENDING)

### EXE-007 — Package Import Verification & Jupyter Kernel Registration
- **Date & Time:** 2026-12-03 21:22:38 +05:30
- **Command:** `.venv/bin/python -c "import sys, numpy, serial, matplotlib, torch, jupyter_core, ipykernel, notebook, jupyterlab; ..." && .venv/bin/python -m ipykernel install --user --name edge_ai_assignment3_4 --display-name "Python 3.11 (.venv - Edge AI A3&4)" && .venv/bin/jupyter kernelspec list`
- **Input Files:** None
- **Parameters Used:** Kernel name `edge_ai_assignment3_4`
- **Expected Outcome:** Confirm all packages import cleanly in `.venv` and register the `.venv` Jupyter kernel.
- **Actual Outcome:** All imports succeeded (`Python 3.11.15`, `numpy 2.4.6`, `pyserial 3.5`, `matplotlib 3.11.2`, `torch 2.15.0` with MPS `True`, `ipykernel 7.4.0`, `notebook 7.6.5`, `jupyterlab 4.6.6`). Kernelspec `edge_ai_assignment3_4` installed at `/Users/apple/Library/Jupyter/kernels/edge_ai_assignment3_4`.
- **Duration:** ~3 s
- **Errors / Warnings:** None
- **Output Files:** `/Users/apple/Library/Jupyter/kernels/edge_ai_assignment3_4/`
- **Status:** **PASS**

---

## Stage 1: Task 1 – Sensor Data Understanding and Visualisation

### EXE-008 — Task 1 Notebook Execution (Attempt 1 — SyntaxError in Cell 4)
- **Date & Time:** 2026-12-03 21:41:38 +05:30
- **Notebook & Kernel:** `doorbell_gesture.ipynb` | `edge_ai_assignment3_4` (`Python 3.11 (.venv - Edge AI A3&4)`)
- **Cells Executed:** Cells 0–4 (stopped at Cell 4)
- **Successful Outputs:** Cells 1 and 3 executed; Cell 3 generated `gestures.png`.
- **Errors / Warnings:** `SyntaxError: unterminated string literal (detected at line 7)` in Cell 4 (escaped `\n` inside bash inline `-c` string became a literal newline).
- **Fixes Applied:** Rewrote Cell 4 source using heredoc (`<<'EOF'`) and separate `print()` calls.
- **Final Status:** **FAIL** (resolved in `EXE-009`, logged in `04_ISSUES_AND_RESOLUTIONS.md` as `ISS-003`)

### EXE-009 — Task 1 Notebook Execution (Clean Re-run in Fresh Kernel)
- **Date & Time:** 2026-12-03 21:41:52 +05:30
- **Notebook & Kernel:** `doorbell_gesture.ipynb` | `edge_ai_assignment3_4` (`Python 3.11 (.venv - Edge AI A3&4)`)
- **Cells Executed:** Cells 0–4 only (`TEAM = 3`, data loading, `gestures.png` plot, and inspection cell). Cells 5–37 (Task 2+) untouched.
- **Successful Outputs:**
  - Cell 3: `train (600, 100, 6) int16   test (120, 100, 6)` + `gestures.png` (`2 × 6` plot).
  - Cell 4: Balanced distribution (`100` train / `20` test per class), physical channel ranges (`ax` `[-2.831, 2.862] g`, `ay` `[-3.076, 2.862] g`, `az` `[-2.505, 3.578] g`, `gx` `[-321.832, 315.863] deg/s`, `gy` `[-358.931, 350.504] deg/s`, `gz` `[-205.618, 204.702] deg/s`), `sat=0` across all channels.
- **Errors / Warnings:** Non-fatal `nbformat` `MissingIDFieldWarning` (no cell `id` fields in original template) and `IPKernelApp` local TCP warning. No execution errors.
- **Fixes Applied:** None required.
- **Final Status:** **PASS**

---

## Stage 2: Task 2 – Float Model Training

### EXE-010 — Task 1 & Task 2 Fresh-Kernel Execution
- **Date & Time:** 2026-12-03 21:45:38 +05:30
- **Notebook & Kernel:** `doorbell_gesture.ipynb` | `edge_ai_assignment3_4` (`Python 3.11 (.venv - Edge AI A3&4)`)
- **Cells Executed:** Cells 0–8 (Setup + Task 1 + Task 2); Cells 9–38 (Task 3+) untouched.
- **Successful Outputs:**
  - Cell 7: `40,742 parameters = 162,968 bytes as float32. Accuracy on held-out windows: 0.900`
  - Cell 8: Verified `MU`, `SD`, `X` `(600, 600) float32`, `Xt` `(120, 600) float32`, layer-wise parameter breakdown (`38,464`, `2,080`, `198`), train loss `0.0042` / acc `1.0000`, test loss `0.4069` / acc `0.9000`, and `task2_float_cm.png`.
- **Duration:** `4.36 s`
- **Errors / Warnings:** Non-fatal `nbformat` `MissingIDFieldWarning` and `IPKernelApp` local TCP warning. Zero execution errors.
- **Fixes Applied:** None required.
- **Final Status:** **PASS**

---

## Stage 3: Task 3 – Implement Your Own Quantiser

### EXE-011 — Task 1–3 Fresh-Kernel Execution & PTQ8 Validation
- **Date & Time:** 2026-12-03 21:49:04 +05:30
- **Notebook & Kernel:** `doorbell_gesture.ipynb` | `edge_ai_assignment3_4` (`Python 3.11 (.venv - Edge AI A3&4)`)
- **Cells Executed:** Cells 0–18 (Tasks 1, 2, 3); Cells 19–39 (Task 4+) untouched.
- **Successful Outputs:**
  - Cell 11 (`TODO 1`): 8-bit max error `0.0010953539` ($\approx s/2 = 0.0010953574$); 2-bit unique values `[-1, 0, 1]`.
  - Cell 14 (`TODO 2`): `ACT_MAX = [8.98, 23.08, 33.38]`; `Wq` `int8` & `bq` `int32` assertions passed.
  - Cell 17 (`TODO 3`): `float 0.900   int8 PTQ 0.900   same answer on 99.2% of windows`.
  - Cell 18 (Validation): Verified hidden activations in `[0, 126]` / `[0, 112]`, `s8` shape `(120, 6)` finite, and `119/120` (`99.17%`) agreement.
- **Duration:** `4.36 s`
- **Errors / Warnings:** Non-fatal `nbformat` `MissingIDFieldWarning` and `IPKernelApp` local TCP warning. Zero execution errors.
- **Fixes Applied:** None required.
- **Final Status:** **PASS**

---

## Stage 4: Task 4 – Post-Training Quantisation Experiments

### EXE-012 — Tasks 1–4 Fresh-Kernel Execution & PTQ Sweep (`BITS = [8, 6, 4, 3, 2]`)
- **Date & Time:** 2026-12-03 21:51:40 +05:30
- **Notebook & Kernel:** `doorbell_gesture.ipynb` | `edge_ai_assignment3_4` (`Python 3.11 (.venv - Edge AI A3&4)`)
- **Cells Executed:** Cells 0–22 (Tasks 1–4); Cells 23–40 (Task 5+) untouched.
- **Successful Outputs:**
  - Cell 21: `float 0.9` | `PTQ {8: 0.9, 6: 0.9, 4: 0.9, 3: 0.883, 2: 0.467}`
  - Cell 22: Verified all 5 bit widths (`Wq` `int8` within `±qmax`, `bq` `int32`, `s` `(120, 6)` finite), computed per-class accuracy, theoretical vs NumPy storage, and saved `task4_ptq_tradeoff.png` and `task4_per_class_acc.png`.
- **Duration:** `4.45 s`
- **Errors / Warnings:** Non-fatal `nbformat` `MissingIDFieldWarning` and `IPKernelApp` local TCP warning. Zero execution errors.
- **Fixes Applied:** None required.
- **Final Status:** **PASS**

---

## Stage 5: Task 5 – Quantisation-Aware Training (QAT)

### EXE-013 — Tasks 1–5 Fresh-Kernel Execution & QAT Sweep
- **Date & Time:** 2026-12-03 21:56:38 +05:30
- **Notebook & Kernel:** `doorbell_gesture.ipynb` | `edge_ai_assignment3_4` (`Python 3.11 (.venv - Edge AI A3&4)`)
- **Cells Executed:** Cells 0–26 (Tasks 1–5); Cells 27–41 (Tasks 6–9) untouched.
- **Successful Outputs:**
  - Cell 25: `8-bit PTQ 0.900 QAT 0.908`, `6-bit PTQ 0.900 QAT 0.908`, `4-bit PTQ 0.900 QAT 0.917`, `3-bit PTQ 0.883 QAT 0.917`, `2-bit PTQ 0.467 QAT 0.917`; saved `ptq_vs_qat.png`.
  - Cell 26: STE forward/gradient check passed (`forward = [-0.9, 0., 0., 0.9]`, `grad = [1., 1., 1., 1.]`); saved `task5_per_class_ptq_vs_qat.png` and `task5_qat2_cm.png`.
- **Duration:** `6.54 s` total (Tasks 1–5; ~`2.09 s` for Task 5 QAT)
- **Errors / Warnings:** Non-fatal `nbformat` `MissingIDFieldWarning` and `IPKernelApp` local TCP warning. Zero execution errors.
- **Fixes Applied:** None required.
- **Final Status:** **PASS**
