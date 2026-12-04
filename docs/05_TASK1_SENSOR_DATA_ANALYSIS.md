# 05 – Task 1: Sensor Data Understanding and Visualisation

## 1. Dataset Source & Structure

- **Source Module:** [team_motion.py](file:///Users/apple/Documents/5th%20sem%20el/EDGE_AI/edge_ai_assignment3_4/team_motion.py)
- **Team Seed:** `TEAM = 3` (**Phoenix**, per [TEAMS.csv](file:///Users/apple/Documents/5th%20sem%20el/EDGE_AI/edge_ai_assignment3_4/TEAMS.csv))
- **Notebook:** [doorbell_gesture.ipynb](file:///Users/apple/Documents/5th%20sem%20el/EDGE_AI/edge_ai_assignment3_4/doorbell_gesture.ipynb) (Cells 0–4)
- **Kernel:** `Python 3.11 (.venv - Edge AI A3&4)` (`edge_ai_assignment3_4`)

Each example is a **2-second** 6-axis IMU window sampled at **50 Hz** (`WINDOW = 100` samples × `CH = 6` channels):
- Channels `0..2`: `ax, ay, az` — 3-axis accelerometer in raw `int16` counts (`ACC_LSB = 8192.0` counts/g, ±4 g full-scale)
- Channels `3..5`: `gx, gy, gz` — 3-axis gyroscope in raw `int16` counts (`GYRO_LSB = 65.5` counts/(deg/s), ±500 deg/s full-scale)

---

## 2. Sample Counts, Dimensions, and Data Types

| Split | Array | Shape | Dtype | Memory Size | Source Function |
|---|---|---|---|---|---|
| **Training** | `Xraw` | `(600, 100, 6)` | `int16` | `720,000` bytes | `train_list(3)` + `get_window(3, w)` |
| **Training Labels** | `y` | `(600,)` | `int64` | `4,800` bytes | `GESTURES.index(g)` |
| **Held-out Test** | `Xtraw` | `(120, 100, 6)` | `int16` | `144,000` bytes | `test_list(3)` + `get_window(3, w, test=True)` |
| **Test Labels** | `yt` | `(120,)` | `int64` | `960` bytes | `GESTURES.index(g)` |

---

## 3. Class Distribution

The dataset is **perfectly balanced** across all 6 gesture classes in both training and test splits (verified via `np.bincount(y)` and `np.bincount(yt)`):

| Class Index | Gesture | Doorbell Meaning | Train Windows | Test Windows | Total |
|---|---|---|---|---|---|
| `0` | `idle` | Nobody there | `100` | `20` | `120` |
| `1` | `wave` | Ring the bell | `100` | `20` | `120` |
| `2` | `circle` | Leave a message | `100` | `20` | `120` |
| `3` | `shake` | Urgent | `100` | `20` | `120` |
| `4` | `knock` | Knock-knock | `100` | `20` | `120` |
| `5` | `tilt` | Do not disturb | `100` | `20` | `120` |
| **Total** | **6 classes** | — | **`600`** | **`120`** | **`720`** |

---

## 4. Observed Sensor Value Ranges & Data Quality (`Xraw`, 60,000 samples/channel)

| Channel | Raw `int16` Min | Raw `int16` Max | Physical Min | Physical Max | Physical Mean | Physical Std | Saturated (`±32768/32767`) |
|---|---|---|---|---|---|---|---|
| `ax` | `-23188` | `23445` | `-2.831 g` | `2.862 g` | `-0.016 g` | `0.454 g` | `0` |
| `ay` | `-25196` | `23445` | `-3.076 g` | `2.862 g` | `-0.005 g` | `0.449 g` | `0` |
| `az` | `-20525` | `29309` | `-2.505 g` | `3.578 g` | `0.798 g` | `0.368 g` | `0` |
| `gx` | `-21080` | `20689` | `-321.832 deg/s` | `315.863 deg/s` | `0.272 deg/s` | `40.759 deg/s` | `0` |
| `gy` | `-23510` | `22958` | `-358.931 deg/s` | `350.504 deg/s` | `0.241 deg/s` | `40.875 deg/s` | `0` |
| `gz` | `-13468` | `13408` | `-205.618 deg/s` | `204.702 deg/s` | `-0.230 deg/s` | `29.083 deg/s` | `0` |

- **Missing / Invalid Data:** None (`int16` integer arrays cannot contain `NaN`/`Inf`, and `0` samples hit the `int16` saturation rails `-32768` or `32767`).

---

## 5. Visualisations Generated & Observations

### Plot: `gestures.png` (Notebook Cell 3 output)
- **File:** [gestures.png](file:///Users/apple/Documents/5th%20sem%20el/EDGE_AI/edge_ai_assignment3_4/plots/gestures.png) (also embedded in Cell 3 output of `doorbell_gesture.ipynb`).
- **Layout:** `2 × 6` subplot grid (`figsize=(16, 5)`, `dpi=120`). Top row: accelerometer (`x, y, z` in `g`, converted via `/ 8192`). Bottom row: gyroscope (`x, y, z` in `deg/s`, converted via `/ 65.5`). X-axis: time `s` (`0` to `2` s).

### Observations Supported by the Plots (and Q1 Analysis)
1. **`idle`:** Accelerometer channels remain nearly flat (`az ≈ +0.9 g`, `ax ≈ -0.1 g`, `ay ≈ -0.45 g` due to static hand orientation) with small tremor/noise; gyroscope stays near `0` (within roughly `-3` to `+9 deg/s` due to bias + tremor).
2. **`wave`:** Smooth, localized oscillation around `t ≈ 0.8–1.6 s` (~2 cycles) with `~±0.5 g` accelerometer swing and `~±100 deg/s` gyroscope swing.
3. **`circle`:** Smooth, lower-amplitude sinusoidal waves (`~0.25–0.3 g` accel, `~15–20 deg/s` gyro) with `x` and `y` channels ~90° out of phase over `t ≈ 0.3–1.7 s`.
4. **`shake`:** High-frequency, sustained periodic oscillation spanning almost the entire 2 s window (~6–7 cycles), reaching the largest magnitudes (`+2.7 g` / `-1.6 g` accel, `±180 deg/s` gyro).
5. **`knock`:** Discrete, sharp damped-ringing impulses (3 knocks between `t ≈ 0.4–0.9 s` in the plotted sample) separated by flat baseline intervals, rather than continuous oscillation.
6. **`tilt`:** Non-periodic, smooth DC step transition (`t ≈ 0.4–1.2 s`) where the gravity projection shifts permanently across axes (`az` drops from `+0.8 g` to `-0.45 g`, `ax` rises from `+0.55 g` to `+0.9 g`) accompanied by a single bell-shaped angular-rate pulse (`~+120 deg/s` on `gy`).
7. **Why accelerometer is never zero even for `idle`:** The accelerometer always senses Earth's `1 g` gravitational vector projected onto the sensor's 3D orientation (`||a|| ≈ 1 g`), plus small static bias and physiological tremor.

---

## 6. Assumptions & Limitations

- The data is **synthetic** (`team_motion.py`), deterministically generated from physics-shaped templates and seeded by `TEAM = 3`.
- Training and test windows are already shuffled (`train_list(3)` and `test_list(3)`), and `Xtraw` is held out strictly for evaluation (never used to compute normalisation statistics or train).
- No normalisation (`MU`, `SD`) or flattening (`(600, 600)`) is applied in Task 1; those preprocessing steps belong to Task 2.

---

## 7. Exact Execution Steps

1. Set `TEAM = 3` in Cell 1 of `doorbell_gesture.ipynb`.
2. Added explanatory comments to Cell 3 and added Cell 4 (data shape, class distribution, channel range, and saturation inspection).
3. Configured notebook `metadata.kernelspec` to `edge_ai_assignment3_4` (`Python 3.11 (.venv - Edge AI A3&4)`).
4. Executed Cells 0–4 in a fresh kernel via `nbclient` and saved `doorbell_gesture.ipynb` and `gestures.png`.
