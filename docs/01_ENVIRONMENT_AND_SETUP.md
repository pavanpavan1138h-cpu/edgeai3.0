# 01 – Environment and Setup

## 1. Host System & Hardware Environment

| Component | Observed Value |
|---|---|
| **Operating System** | macOS 27.2 (Build `26B123`) |
| **Architecture** | `arm64` (Apple Silicon) |
| **Processor** | Apple M1 Pro |
| **System Memory (RAM)** | 32 GiB (`34,359,738,368` bytes) |
| **IDE / Notebook UI** | Antigravity (Jupyter Notebook interface + integrated terminal) |

---

## 2. Python & Virtual Environment

| Item | Value / Status |
|---|---|
| **Default Global `python3`** | `/opt/anaconda3/bin/python3` — Python `3.13.9` *(outside required 3.10–3.12 range; not used)* |
| **Selected Base Python** | `/Users/apple/.local/bin/python3.11` — Python `3.11.15` *(satisfies 3.10–3.12 requirement)* |
| **Virtual Environment Path** | `/Users/apple/Documents/5th sem el/EDGE_AI/edge_ai_assignment3_4/.venv` |
| **Virtual Environment Python** | `.venv/bin/python` — `3.11.15 (main, Apr 14 2026, 14:45:51) [Clang 22.1.3 ]` |
| **Virtual Environment `pip`** | `pip 26.3` (upgraded from `24.0` inside `.venv`) |

---

## 3. Installed Packages (`.venv`)

All five required packages from `README.md` (`numpy`, `pyserial`, `matplotlib`, `torch`, `jupyter`) were installed strictly inside `.venv` without modifying the global Python installation.

| Package | Required By | Installed Version | Verification Status |
|---|---|---|---|
| `numpy` | `README.md` | `2.4.6` | Verified via `import numpy` |
| `pyserial` | `README.md` (`scripts/board_link.py`) | `3.5` | Verified via `import serial` |
| `matplotlib` | `README.md` (notebook plots) | `3.11.2` | Verified via `import matplotlib` |
| `torch` | `README.md` (MLP & QAT) | `2.15.0` (MPS available: `True`) | Verified via `import torch` |
| `jupyter` | `README.md` (metapackage) | `1.1.1` | Verified via `.venv/bin/jupyter` |
| `ipykernel` | Jupyter kernel support | `7.4.0` | Verified via `import ipykernel` & kernelspec install |
| `jupyter_core` | Jupyter runtime | `5.9.1` | Verified via `import jupyter_core` |
| `notebook` | Jupyter Notebook | `7.6.5` | Verified via `import notebook` |
| `jupyterlab` | JupyterLab | `4.6.6` | Verified via `import jupyterlab` |

---

## 4. Jupyter Kernel Configuration

- **Registered User Kernelspec:** `edge_ai_assignment3_4`
  - **Display Name:** `Python 3.11 (.venv - Edge AI A3&4)`
  - **Location:** `/Users/apple/Library/Jupyter/kernels/edge_ai_assignment3_4`
- **Venv Local Kernelspec:** `python3` at `.venv/share/jupyter/kernels/python3`
- **Notebook Status:** `doorbell_gesture.ipynb` retains its original `python3` metadata unmodified in Stage 0. In Antigravity's Jupyter Notebook UI, select the **`Python 3.11 (.venv - Edge AI A3&4)`** kernel (or `.venv/bin/python`) before running cells.

---

## 5. Hardware Readiness (ESP32-S3 & Arduino IDE)

| Requirement (`README.md`) | Current Status | Details |
|---|---|---|
| **Arduino IDE** | **INSTALLED** | `/Applications/Arduino IDE.app` found |
| **`esp32` by Espressif Systems 3.x** | **INSTALLED** | `~/Library/Arduino15/packages/esp32/hardware/esp32/3.3.13` |
| **Board: ESP32S3 Dev Module** | **COMPLETED** | Configured in Arduino IDE Tools menu and used to flash `float`, `ptq8`, `ptq2`, `qat2` (Task 6) |
| **USB CDC On Boot: Enabled** | **COMPLETED** | Enabled for USB CDC serial communication (`921600` baud) |
| **PSRAM: OPI PSRAM** | **COMPLETED** | Enabled (`8 MB` OPI PSRAM verified via `INFO` and `PLACE psram` / `cold=1` benchmarks) |
| **ESP32-S3 USB Serial Port** | **COMPLETED** | Board connected and benchmarked via `scripts/run_on_board.py`; outputs saved in `results/results_*.json` |

---

## 6. Commands Executed

1. System & Python discovery:
   ```zsh
   sw_vers && uname -m && sysctl -n machdep.cpu.brand_string && python3 --version && which python3 && python3 -m pip --version || true; for v in 3.10 3.11 3.12 3.13; do which python$v 2>/dev/null && python$v --version; done; ls -la .venv 2>/dev/null || echo "No .venv found"
   ```
2. Python 3.11 `venv` / `pip` / global `jupyter` / RAM check:
   ```zsh
   /Users/apple/.local/bin/python3.11 -m pip --version || true; /Users/apple/.local/bin/python3.11 -m venv --help >/dev/null && echo "venv module OK"; which jupyter && jupyter --version || echo "no global jupyter"; sysctl -n hw.memsize
   ```
3. Virtual environment creation & package installation:
   ```zsh
   /Users/apple/.local/bin/python3.11 -m venv .venv && .venv/bin/python -m pip install --upgrade pip && .venv/bin/pip install numpy pyserial matplotlib torch jupyter
   ```
4. Hardware readiness check:
   ```zsh
   ls -d "/Applications/Arduino IDE.app" "/Applications/Arduino.app" 2>/dev/null || echo "Arduino IDE app not found in /Applications"; which arduino-cli 2>/dev/null && arduino-cli version || echo "arduino-cli not found"; ls -la ~/Library/Arduino15/packages/esp32/hardware/esp32/ 2>/dev/null || echo "No esp32 hardware package in ~/Library/Arduino15"; ls /dev/cu.* 2>/dev/null || true
   ```
5. Package verification & Jupyter kernel registration:
   ```zsh
   .venv/bin/python -c "import sys, numpy, serial, matplotlib, torch, jupyter_core, ipykernel, notebook, jupyterlab; ..." && .venv/bin/python -m ipykernel install --user --name edge_ai_assignment3_4 --display-name "Python 3.11 (.venv - Edge AI A3&4)" && .venv/bin/jupyter kernelspec list
   ```

---

## 7. Installation Issues and Resolutions

- **Global Python version mismatch (`3.13.9`):** Default `python3` in `PATH` (`/opt/anaconda3/bin/python3`) is `3.13.9`, which is newer than the assignment's required `3.10–3.12`. Resolved by explicitly using `/Users/apple/.local/bin/python3.11` (`3.11.15`) to create `.venv`. (See `04_ISSUES_AND_RESOLUTIONS.md`, `ISS-001`).
- **No package installation failures:** `numpy`, `pyserial`, `matplotlib`, `torch`, and `jupyter` installed cleanly into `.venv`.
