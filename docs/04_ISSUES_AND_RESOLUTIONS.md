# 04 – Issues and Resolutions

Every encountered issue, error message, diagnosis, attempted solution, and final resolution is recorded here.

> **Historical results:** Numerical results in the issue entries preserve the initial runs. For final PTQ/QAT metrics, use the latest experiment summaries in `docs/08_TASK4_PTQ_EXPERIMENTS.md` and `docs/09_TASK5_QAT_EXPERIMENTS.md`.

---

## ISS-001: Default System `python3` is Python 3.13.9 (Outside Required 3.10–3.12 Range)
- **Stage:** Stage 0 – Environment Setup
- **Observed Symptom / Message:** `which python3` resolved to `/opt/anaconda3/bin/python3` (`Python 3.13.9`), whereas `README.md` specifies Python `3.10` to `3.12`.
- **Diagnosis:** The global Anaconda base environment on the machine is on Python 3.13, which is newer than the tested assignment range.
- **Attempted Solution:** Searched for `python3.10`, `python3.11`, and `python3.12` in `PATH`. Found `/Users/apple/.local/bin/python3.11` (`Python 3.11.15`) with working `venv` and `pip`.
- **Final Resolution:** Created the project-local `.venv` explicitly using `/Users/apple/.local/bin/python3.11 -m venv .venv` and registered it as Jupyter kernel `edge_ai_assignment3_4` (`Python 3.11 (.venv - Edge AI A3&4)`), leaving the global Anaconda installation untouched.

---

## ISS-002: ESP32-S3 Board Not Connected During Stage 0 Setup
- **Stage:** Stage 0 – Hardware Readiness
- **Observed Symptom / Message:** `ls /dev/cu.*` listed only `/dev/cu.AirBassEarbuds`, `/dev/cu.BoultAudioAirbass`, `/dev/cu.Bluetooth-Incoming-Port`, and `/dev/cu.debug-console` (no USB CDC / UART serial device).
- **Diagnosis:** No ESP32-S3-DevKitC-1 board is physically plugged into the laptop yet.
- **Attempted Solution:** Verified Arduino IDE (`/Applications/Arduino IDE.app`) and `esp32` board package (`3.3.13`) are already installed.
- **Final Resolution:** Marked board connection, Tools menu configuration (`ESP32S3 Dev Module`, `USB CDC On Boot: Enabled`, `PSRAM: OPI PSRAM`), and `demo` firmware verification as **PENDING** for hardware bring-up prior to Task 6.

---

## ISS-003: `SyntaxError` in Newly Added Task 1 Inspection Cell (Cell 4)
- **Stage:** Stage 1 – Task 1
- **Observed Symptom / Message:** `SyntaxError: unterminated string literal (detected at line 7)` when executing Cell 4 via `nbclient`.
- **Diagnosis:** The Python snippet used to insert Cell 4 was passed inside a double-quoted bash `python -c "..."` command, causing `\n` inside `print("\n...")` to expand into a literal newline inside the JSON string.
- **Attempted Solution:** Replaced the inline `-c` script with a single-quoted heredoc (`<<'EOF'`) and used clean `print()` calls.
- **Final Resolution:** Cell 4 parsed and executed cleanly in a fresh `edge_ai_assignment3_4` kernel (`EXE-009`), producing all expected dataset statistics with exit code 0.

---

## Stage 2: Task 2 – Float Model Training
- **No issues encountered.** All Task 1 and Task 2 cells (Cells 0–8) executed cleanly on the first run in `4.36 s` with zero errors.

---

## Stage 3: Task 3 – Implement Your Own Quantiser
- **No issues encountered.** All four quantiser functions (`quantise_tensor`, `calibrate`, `quantise`, `int_forward`) and all Task 3 check cells passed on the first execution (`EXE-011`) with `0.900` PTQ8 accuracy and `99.2%` (`119/120`) agreement with the float model.

---

## Stage 4: Task 4 – Post-Training Quantisation Experiments
- **No issues encountered.** All five PTQ bit-width experiments (`8, 6, 4, 3, 2` bits), assertions, and comparison plots executed cleanly in `4.45 s` (`EXE-012`).

---

## Stage 5: Task 5 – Quantisation-Aware Training (QAT)
- **No issues encountered.** `fake_quant` (STE) and all five QAT fine-tuning runs (`8, 6, 4, 3, 2` bits) executed cleanly on the first run (`EXE-013`), recovering 2-bit accuracy from `0.467` to `0.917`.
