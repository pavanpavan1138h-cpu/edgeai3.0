# 02 – Parameter Register

> **Policy:** At Stage 0, this register records **only** parameters directly observed in the supplied source files or environment. No values are fabricated, and no parameters are marked as experimentally validated yet.

## 1. Team & Project Parameters

| Parameter ID | Parameter | Value | Unit / Datatype | Source | Purpose | Selection Rationale | Modification History |
|---|---|---|---|---|---|---|---|
| PRJ-001 | `TEAM` (Notebook) | `3` | `int` | `doorbell_gesture.ipynb` (Cell 1), `TEAMS.csv` (Line 4) | Seeds synthetic data generation and model initialisation for Team 3 (Phoenix). | Assigned in `TEAMS.csv` row 4 (`3,Phoenix,Pavan R,Shreyank D K,Adarsh K R,Ankitha A`). | Set from `None` to `3` in Stage 1. |
| PRJ-002 | `GESTURES` | `["idle", "wave", "circle", "shake", "knock", "tilt"]` | `list[str]` (6 classes) | `scripts/team_motion.py` (Line 29), `scripts/export_model.py` (Line 23) | Ordered class labels for classification. | Defined by assignment specification. | Original |

## 2. Sensor & Dataset Parameters (`scripts/team_motion.py`)

| Parameter ID | Parameter | Value | Unit / Datatype | Source | Purpose | Selection Rationale | Modification History |
|---|---|---|---|---|---|---|---|
| DAT-001 | `FS` | `50` | Hz (`int`) | `scripts/team_motion.py` (Line 30) | IMU sampling frequency. | Simulates 50 Hz MPU6050 polling rate. | Original |
| DAT-002 | `WINDOW` | `100` | samples (`int`) | `scripts/team_motion.py` (Line 30) | Number of time steps per gesture window (2.0 s at 50 Hz). | Fixed 2-second gesture capture window. | Original |
| DAT-003 | `CH` | `6` | channels (`int`) | `scripts/team_motion.py` (Line 30) | Number of IMU channels (`ax, ay, az, gx, gy, gz`). | 3-axis accelerometer + 3-axis gyroscope. | Original |
| DAT-004 | `ACC_LSB` | `8192.0` | counts/g (`float`) | `scripts/team_motion.py` (Line 31) | Accelerometer sensitivity scale factor (±4 g range in `int16`). | Standard MPU6050 ±4 g sensitivity (`32768 / 4 = 8192`). | Original |
| DAT-005 | `GYRO_LSB` | `65.5` | counts/(deg/s) (`float`) | `scripts/team_motion.py` (Line 31) | Gyroscope sensitivity scale factor (±500 deg/s range in `int16`). | Standard MPU6050 ±500 deg/s sensitivity (`32768 / 500 ≈ 65.536`). | Original |
| DAT-006 | `TRAIN_PER_CLASS` | `100` | windows/class (`int`) | `scripts/team_motion.py` (Line 32) | Training windows per gesture (600 total). | Provided dataset split. | Original |
| DAT-007 | `TEST_PER_CLASS` | `20` | windows/class (`int`) | `scripts/team_motion.py` (Line 32) | Held-out test windows per gesture (120 total). | Provided dataset split. | Original |
| DAT-008 | `Xraw` shape / dtype | `(600, 100, 6)` / `int16` | `720,000` bytes | `doorbell_gesture.ipynb` (Cell 3 & 4) | Raw training IMU windows for Team 3. | Derived from `train_list(3)` & `get_window(3, w)`. | Observed in Stage 1 |
| DAT-009 | `Xtraw` shape / dtype | `(120, 100, 6)` / `int16` | `144,000` bytes | `doorbell_gesture.ipynb` (Cell 3 & 4) | Raw held-out test IMU windows for Team 3. | Derived from `test_list(3)` & `get_window(3, w, test=True)`. | Observed in Stage 1 |
| DAT-010 | `int16` clip range | `[-32768, 32767]` | counts (`int16`) | `scripts/team_motion.py` (Line 142) | Simulates 16-bit ADC saturation; 0 saturated samples observed in `Xraw`. | Hardware sensor register width. | Original |

## 3. Model & Training Parameters (`doorbell_gesture.ipynb`)

| Parameter ID | Parameter | Value | Unit / Datatype | Source | Purpose | Selection Rationale | Modification History |
|---|---|---|---|---|---|---|---|
| MOD-001 | `SIZES` | `[600, 64, 32, 6]` | `list[int]` | `doorbell_gesture.ipynb` (Cell 6) | MLP layer widths (`WINDOW*CH → 64 → 32 → 6`). | Compact ~41k-parameter MLP suitable for ESP32-S3 memory analysis. | Original |
| MOD-002 | `Dropout` | `0.3` | probability (`float`) | `doorbell_gesture.ipynb` (Cell 6) | Regularisation in `MLP`. | Provided baseline architecture. | Original |
| MOD-003 | Float training `epochs` | `60` | epochs (`int`) | `doorbell_gesture.ipynb` (Cell 6) | Number of training epochs for baseline float model. | Provided baseline training config. | Original |
| MOD-004 | Float training `lr` | `1e-3` | learning rate (`float`) | `doorbell_gesture.ipynb` (Cell 6) | Learning rate for baseline float model. | Provided baseline training config. | Original |
| MOD-005 | Float training `seed` | `TEAM` | `int` | `doorbell_gesture.ipynb` (Cell 6) | RNG seed for deterministic weight init and training. | Ensures reproducibility per team. | Original |
| MOD-006 | QAT `epochs` | `15` | epochs (`int`) | `doorbell_gesture.ipynb` (Cell 21) | Fine-tuning epochs for QAT. | Provided QAT training config. | Original |
| MOD-007 | QAT `lr` | `3e-4` | learning rate (`float`) | `doorbell_gesture.ipynb` (Cell 21) | Learning rate for QAT fine-tuning. | Lower LR for fine-tuning quantised weights. | Original |
| MOD-008 | QAT `seed` | `TEAM + 1000` | `int` | `doorbell_gesture.ipynb` (Cell 21) | RNG seed for QAT fine-tuning. | Deterministic offset from float seed. | Original |
| MOD-009 | `MU` (per-channel mean) | `[-128.8274, -37.1555, 6540.876, 17.8289, 15.7932, -15.0956]` | raw counts (`float32[6]`) | `doorbell_gesture.ipynb` (Cell 7 & 8) | Per-channel training mean for z-score normalisation. | Derived from `Xraw.mean(axis=(0, 1))` (Team 3). | Observed in Stage 2 |
| MOD-010 | `SD` (per-channel std) | `[3717.1057, 3678.027, 3015.543, 2669.6829, 2677.33, 1904.9362]` | raw counts (`float32[6]`) | `doorbell_gesture.ipynb` (Cell 7 & 8) | Per-channel training std for z-score normalisation. | Derived from `Xraw.std(axis=(0, 1))` (Team 3). | Observed in Stage 2 |
| MOD-011 | `batch_size` | `32` | windows (`int`) | `doorbell_gesture.ipynb` (Cell 7) | Mini-batch size in `train()`. | Assignment-specified `split(32)`. | Original |
| MOD-012 | `N_PARAMS` | `40,742` (`162,968` bytes) | `int` (`float32`) | `doorbell_gesture.ipynb` (Cell 7) | Total trainable parameters in `MLP`. | `38,464 + 2,080 + 198 = 40,742`. | Observed in Stage 2 |
| MOD-013 | `FLOAT_ACC` | `0.900` (`108/120`) | accuracy (`float`) | `doorbell_gesture.ipynb` (Cell 7) | Baseline held-out test accuracy of `fmodel`. | Measured on `Xt` after 60 epochs (`seed=3`). | Observed in Stage 2 |
| QNT-001 | Calibration sample count | `300` (`rng(0)`) | windows (`int`) | `doorbell_gesture.ipynb` (Cell 14) | Subset of `X` used to calibrate activation maxima. | Assignment-specified (`np.random.default_rng(0)`). | Original |
| QNT-002 | `ACT_MAX` | `[8.975456, 23.078261, 33.383873]` | `float[3]` | `doorbell_gesture.ipynb` (Cell 14) | Max `\|activation\|` entering layers 0, 1, 2 on `CAL`. | Measured via `calibrate(P, CAL)` without dropout. | Observed in Stage 3 |
| QNT-003 | `L8` `in_scale` | `[0.07067288, 0.18171859, 0.26286514]` | `float[3]` | `doorbell_gesture.ipynb` (Cell 14 & 18) | 8-bit activation scales (`ACT_MAX[i] / 127`). | Symmetric `int8` range `[-127, 127]`. | Observed in Stage 3 |
| QNT-004 | `L8` `w_scale` | `[0.00219071, 0.00376338, 0.00411419]` | `float[3]` | `doorbell_gesture.ipynb` (Cell 14 & 18) | 8-bit weight scales (`max\|W\| / 127`). | Symmetric per-tensor weight quantisation. | Observed in Stage 3 |
| QNT-005 | `L8` requant `M` | `[0.00085200, 0.00260162]` | `float32[2]` | `doorbell_gesture.ipynb` (Cell 18) | Hidden-layer requantisation multipliers `in_scale[i]*w_scale[i]/in_scale[i+1]`. | Matches `REQUANT` in `mlp.h`. | Observed in Stage 3 |
| QNT-006 | `PTQ8` accuracy / agreement | `0.900` (`119/120` = `99.2%`) | accuracy / % | `doorbell_gesture.ipynb` (Cell 17 & 18) | 8-bit PTQ test accuracy and agreement with `FLOAT_ACC`. | Validated via `int_forward(L8, Xtq)`. | Observed in Stage 3 |
| PTQ-001 | `BITS` | `[8, 6, 4, 3, 2]` | `list[int]` | `doorbell_gesture.ipynb` (Cell 21) | Weight bit widths evaluated in Task 4 PTQ sweep. | Assignment-specified sweep. | Original |
| PTQ-002 | `PTQ` accuracies | `{8: 0.900, 6: 0.900, 4: 0.900, 3: 0.883, 2: 0.467}` | `dict[int, float]` | `doorbell_gesture.ipynb` (Cell 21 & 22) | Held-out test accuracy for each PTQ weight bit width. | Measured via `int_forward` on `Xt` (8-bit activations). | Observed in Stage 4 |
| PTQ-003 | Theoretical packed weight bytes | `{8: 40640, 6: 30480, 4: 20320, 3: 15240, 2: 10160}` | bytes (`40640 * b / 8`) | `doorbell_gesture.ipynb` (Cell 22) | Theoretical packed weight storage (excluding `408 B` `int32` biases). | Calculated from `40,640` weights; NumPy/ESP32 use `40,640 B` `int8` containers. | Observed in Stage 4 |
| QAT-001 | `QAT` accuracies | `{8: 0.908, 6: 0.908, 4: 0.917, 3: 0.917, 2: 0.917}` | `dict[int, float]` | `doorbell_gesture.ipynb` (Cell 25 & 26) | Held-out test accuracy for each QAT bit width (`15` epochs, `lr=3e-4`, `seed=1003`). | Evaluated via `int_forward` after `quantise(params_of(m), ACT_MAX, b)`. | Observed in Stage 5 |
| QAT-002 | `QAT2` improvement vs `PTQ2` | `+45.0 pp` (`0.467 → 0.917`) | percentage points | `doorbell_gesture.ipynb` (Cell 26) | Accuracy recovery at 2-bit weights via STE fine-tuning. | `110/120` correct vs `56/120` for PTQ2. | Observed in Stage 5 |

## 4. Board, Serial & Benchmark Parameters (`scripts/board_link.py`, `scripts/run_on_board.py`, `doorbell_gesture/doorbell_gesture.ino`, `doorbell_gesture/mlp.h`)

| Parameter ID | Parameter | Value | Unit / Datatype | Source | Purpose | Selection Rationale | Modification History |
|---|---|---|---|---|---|---|---|
| HW-001 | Serial baud rate | `921600` | bps (`int`) | `scripts/board_link.py` (Line 37) | UART/USB-CDC communication speed with ESP32-S3. | High-speed transfer for 1200-byte binary frames. | Original |
| HW-002 | Serial default timeout | `5.0` | seconds (`float`) | `scripts/board_link.py` (Line 36) | Default read timeout for serial commands. | Prevents indefinite blocking on board failure. | Original |
| HW-003 | `warm` benchmark runs | `200` | iterations (`int`) | `scripts/run_on_board.py` (Line 29) | Default number of warm-cache timed inferences. | Statistical stability of latency measurement. | Original |
| HW-004 | `cold` benchmark runs | `100` | iterations (`int`) | `scripts/run_on_board.py` (Line 30) | Default number of cold-cache timed inferences (`evictCache()` before each). | Measures cache-miss penalty across Flash/SRAM/PSRAM. | Original |
| HW-005 | `BENCH` timeout | `120` | seconds (`int`) | `scripts/run_on_board.py` (Line 68) | Serial timeout during `BENCH` command. | Cold PSRAM/Flash runs can take longer than 5 s. | Original |
| HW-006 | `WIN_BYTES` | `1200` | bytes (`size_t`) | `doorbell_gesture/doorbell_gesture.ino` (Line 30) | Payload size of one `'D'` frame (`100 * 6 * 2` bytes). | Matches `int16` window size. | Original |
| HW-007 | `bufA` / `bufB` | `1024` | `int8_t` elements | `doorbell_gesture/mlp.h` (Line 100) | Static 16-byte-aligned activation ping-pong buffers. | Caps max layer width at `1024` (enforced by `scripts/export_model.py`). | Original |
| HW-008 | Demo `MODEL_NAME` | `"demo"` | `str` | `doorbell_gesture/model.h` (Line 4) | Pre-packaged int8 demo model identifier. | Allows board smoke-test before training custom models. | Original |
