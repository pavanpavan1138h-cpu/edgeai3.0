# 06 – Task 2: Float Model Training and Baseline Evaluation

## 1. Model Architecture

The baseline floating-point model is a 3-layer Multi-Layer Perceptron (`MLP`) defined in Cell 7 of [doorbell_gesture.ipynb](file:///Users/apple/Documents/5th%20sem%20el/EDGE_AI/edge_ai_assignment3_4/doorbell_gesture.ipynb) (`SIZES = [600, 64, 32, 6]`).

### Layer-Wise Architecture Table

| Layer | Module | Input Dim | Output Dim | Units | Activation | Bias | Weights | Biases | Total Params | Datatype |
|---|---|---|---|---|---|---|---|---|---|---|
| **Input** | Flattened `(Xraw - MU) / SD` | `(N, 100, 6)` | `(N, 600)` | — | — | — | `0` | `0` | `0` | `float32` |
| **Layer 0** | `fc[0]` (`nn.Linear(600, 64)`) | `600` | `64` | `64` | `ReLU` + `Dropout(0.3)` | Yes | `38,400` | `64` | `38,464` | `float32` |
| **Layer 1** | `fc[1]` (`nn.Linear(64, 32)`) | `64` | `32` | `32` | `ReLU` | Yes | `2,048` | `32` | `2,080` | `float32` |
| **Layer 2** | `fc[2]` (`nn.Linear(32, 6)`) | `32` | `6` | `6` | None (raw logits) | Yes | `192` | `6` | `198` | `float32` |
| **Total** | — | — | — | — | — | — | **`40,640`** | **`102`** | **`40,742`** | `float32` (`162,968` bytes) |

- **Model Output Format:** Raw unnormalised logits of shape `(N, 6)` (`float32`), corresponding to `["idle", "wave", "circle", "shake", "knock", "tilt"]`. Predictions use `argmax(axis=1)`.

---

## 2. Parameter Calculations

For a dense (`nn.Linear(in_features, out_features)`) layer with bias enabled:
$$\text{Params}_l = (\text{in}_l \times \text{out}_l) + \text{out}_l$$

- **Layer 0 (`600 → 64`):** $(600 \times 64) + 64 = 38{,}400 + 64 = 38{,}464$
- **Layer 1 (`64 → 32`):** $(64 \times 32) + 32 = 2{,}048 + 32 = 2{,}080$
- **Layer 2 (`32 → 6`):** $(32 \times 6) + 6 = 192 + 6 = 198$
- **Total Trainable Parameters (`N_PARAMS`):** $38{,}464 + 2{,}080 + 198 = \mathbf{40{,}742}$
- **Float32 Storage Size:** $40{,}742 \times 4\text{ bytes} = \mathbf{162{,}968\text{ bytes}}$ ($\approx 159.15\text{ KiB}$)

---

## 3. Training Configuration

| Setting | Value | Source / Classification | Purpose |
|---|---|---|---|
| **Normalisation** | Per-channel `MU`, `SD` from `Xraw` only (`float32`) | Assignment-specified (Cell 7) | Zero-mean, unit-variance scaling per IMU channel without test leakage |
| **Loss Function** | `nn.functional.cross_entropy` | Assignment-specified (Cell 7) | Multi-class classification loss on raw logits |
| **Optimiser** | `torch.optim.Adam` | Assignment-specified (Cell 7) | Adaptive gradient descent |
| **Learning Rate (`lr`)** | `1e-3` (`0.001`) | Assignment-specified (Cell 7) | Step size for float training |
| **Batch Size** | `32` (`torch.randperm(600).split(32)`) | Assignment-specified (Cell 7) | Mini-batch SGD shuffling (`19` batches/epoch: `18×32 + 1×24`) |
| **Epochs** | `60` | Assignment-specified (Cell 7) | Full training passes over `600` windows |
| **Train / Val / Test Split** | `600` train / no separate val / `120` held-out test | Assignment-specified (`team_motion.py`) | Evaluates generalisation strictly on held-out `Xt` |
| **Regularisation** | `nn.Dropout(0.3)` after Layer 0 ReLU | Assignment-specified (Cell 7) | Reduces overfitting on `600` training windows |
| **Scheduler / Early Stopping** | None | Assignment-specified (Cell 7) | Fixed 60-epoch schedule |
| **Random Seed** | `TEAM = 3` (before `MLP()` and inside `train()`) | Assignment-specified (Cell 7) | Deterministic weight initialisation & batch shuffling |
| **Training Device** | CPU (`torch.set_num_threads(2)`) | Assignment-specified (Cell 1 & 7) | Reproducible CPU execution |

---

## 4. Training & Evaluation Results

*(Note: The assignment's `train()` function executes all 60 epochs without logging intermediate per-epoch history; final post-training metrics are computed directly from `P = params_of(fmodel)` via `float_forward`.)*

| Metric | Measured Value | Notes |
|---|---|---|
| **Final Training Loss** | `0.0042` | Cross-entropy on `X` (`600` windows) |
| **Final Training Accuracy** | `1.0000` (`600 / 600`) | Complete fit on training split |
| **Held-Out Test Loss** | `0.4069` | Cross-entropy on `Xt` (`120` windows) |
| **Held-Out Test Accuracy (`FLOAT_ACC`)** | **`0.900`** (`108 / 120`) | Baseline accuracy for Tasks 3–9 |
| **Notebook Execution Duration (Cells 0–8)** | `4.36 s` | Fresh kernel end-to-end (Task 1 + Task 2) |

### Test Confusion Matrix (`Xt`, 120 Windows)

| True \ Pred | `idle` | `wave` | `circle` | `shake` | `knock` | `tilt` | Per-Class Accuracy |
|---|---|---|---|---|---|---|---|
| **`idle`** | **20** | 0 | 0 | 0 | 0 | 0 | `1.00` (`20/20`) |
| **`wave`** | 0 | **20** | 0 | 0 | 0 | 0 | `1.00` (`20/20`) |
| **`circle`** | 0 | 0 | **20** | 0 | 0 | 0 | `1.00` (`20/20`) |
| **`shake`** | 0 | 4 | 0 | **14** | 2 | 0 | `0.70` (`14/20`) |
| **`knock`** | 4 | 2 | 0 | 0 | **14** | 0 | `0.70` (`14/20`) |
| **`tilt`** | 0 | 0 | 0 | 0 | 0 | **20** | `1.00` (`20/20`) |

---

## 5. Visualisations & Observations

### Plot: `task2_float_cm.png` (Notebook Cell 8 output)
- **File:** [task2_float_cm.png](file:///Users/apple/Documents/5th%20sem%20el/EDGE_AI/edge_ai_assignment3_4/plots/task2_float_cm.png) (embedded in Cell 8 output of `doorbell_gesture.ipynb`).
- **What it shows:** `6 × 6` confusion matrix of the baseline `float32` MLP on Team 3's `120` held-out test windows (`FLOAT_ACC = 0.900`).
- **Observations supported by results:**
  1. `idle`, `wave`, `circle`, and `tilt` achieve `100%` (`20/20`) test accuracy.
  2. All `12` misclassifications occur in `shake` (`6` errors: `4` predicted `wave`, `2` predicted `knock`) and `knock` (`6` errors: `4` predicted `idle`, `2` predicted `wave`).
  3. Because the MLP flattens the `(100, 6)` window into `600` position-dependent features (without shift-invariance), `knock` windows occurring near window boundaries or with smaller amplitude can resemble `idle`, and rapid `shake` windows can overlap in per-timestep feature space with `wave`.
  4. The gap between training accuracy (`1.0000`, loss `0.0042`) and test accuracy (`0.9000`, loss `0.4069`) reflects mild overfitting on `600` windows despite `Dropout(0.3)`.

---

## 6. Reproducibility & Verification

- **Cells Executed:** Cells 0–8 of `doorbell_gesture.ipynb` in a fresh `edge_ai_assignment3_4` kernel (`Python 3.11.15`, `torch 2.15.0`, `numpy 2.4.6`).
- **Reproducibility:** `torch.manual_seed(3)` is set before `MLP()` and inside `train()`, guaranteeing identical `P`, `FLOAT_ACC = 0.900`, and `N_PARAMS = 40,742` across re-runs.
- **Limitation:** No separate validation split is used (per assignment design); `FLOAT_ACC` is measured on `Xt`.
- **Errors / Warnings:** Only non-fatal `nbformat` `MissingIDFieldWarning` and `IPKernelApp` local TCP warning; zero execution errors.
