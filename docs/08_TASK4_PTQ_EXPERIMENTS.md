# 08 – Task 4: Post-Training Quantisation (PTQ) Experiments

## A. Experimental Objective

Evaluate how far weight bit width can be reduced via **Post-Training Quantisation (PTQ)** without retraining or fine-tuning the baseline `float32` model (`P`), while keeping activations at **8 bits** (`ACT_MAX` calibrated on 300 training windows).

**Fixed across all runs:**
- Trained float parameters `P` (`40,640` weights, `102` biases; `FLOAT_ACC = 0.900`)
- Calibration set `CAL` (`300` training windows) and `ACT_MAX = [8.975456, 23.078261, 33.383873]`
- Held-out test set `Xt` (`120` windows, `20` per class)
- 8-bit activation quantisation (`in_scale = ACT_MAX[i] / 127.0`) and `int_forward()` integer-only inference

---

## B. Experimental Methodology

For each bit width $b \in \{8, 6, 4, 3, 2\}$ (`BITS = [8, 6, 4, 3, 2]`):
1. Quantise weights of each layer using `quantise(P, ACT_MAX, b)` (`Wq` in `[-qmax, +qmax]` stored as `int8`, `bq` in `int32`).
2. Quantise `Xt` with `quantise_input(Xt, L[0]['in_scale'])` (`int8`).
3. Run `int_forward(Lb, Xq)` (`int32` MACs + `float32` hidden-layer requantisation).
4. Compute test accuracy, correct predictions (`/120`), prediction agreement with `float_forward(P, Xt)`, and per-class accuracy.

---

## C. Quantisation Calculations

- **$q_{\max}$ formula:** $q_{\max}(b) = 2^{b-1} - 1 \implies \{127, 31, 7, 3, 1\}$ for $b \in \{8, 6, 4, 3, 2\}$.
- **Weight scale:** $w_{\text{scale},i} = \max|W_i| / q_{\max}(b)$.
  - *Substituted example (Layer 0, $\max|W_0| = 0.278221$, $b = 2$, $q_{\max} = 1$):*
    $$w_{\text{scale},0} = \frac{0.278221}{1} = 0.278221$$
- **Activation scale (fixed at 8-bit):** $\text{in\_scale}_0 = 8.975456 / 127 = 0.07067288$.
- **Bias scale & `int32` bias:** $\text{bias\_scale}_i = \text{in\_scale}_i \times w_{\text{scale},i}$, $b_{q,i} = \lfloor b_i / \text{bias\_scale}_i + 0.5 \rfloor$.
  - *Substituted example (Layer 0, $b_0 \in [-0.174553, 0.169940]$, $b = 2$):*
    $$\text{bias\_scale}_0 = 0.07067288 \times 0.278221 = 0.01966268 \implies b_{q,0} \in [-9, 9]$$

| Bit Width | `qmax` | `w_scale` `[L0, L1, L2]` | `bq` Ranges `[L0, L1, L2]` |
|---|---|---|---|
| **8-bit** | `127` | `[0.002191, 0.003763, 0.004114]` | `[(-1127, 1098), (-344, 592), (-202, 77)]` |
| **6-bit** | `31` | `[0.008975, 0.015418, 0.016855]` | `[(-275, 268), (-84, 145), (-49, 19)]` |
| **4-bit** | `7` | `[0.039746, 0.068279, 0.074643]` | `[(-62, 60), (-19, 33), (-11, 4)]` |
| **3-bit** | `3` | `[0.092740, 0.159317, 0.174168]` | `[(-27, 26), (-8, 14), (-5, 2)]` |
| **2-bit** | `1` | `[0.278221, 0.477950, 0.522503]` | `[(-9, 9), (-3, 5), (-2, 1)]` |

---

## D. Consolidated Results

| Metric | 8-bit | 6-bit | 4-bit | 3-bit | 2-bit |
|---|---:|---:|---:|---:|---:|
| **Test accuracy** | `0.900` | `0.900` | `0.900` | `0.883` | `0.467` |
| **Correct predictions** | `108/120` | `108/120` | `108/120` | `106/120` | `56/120` |
| **Float prediction agreement** | `119/120 (99.2%)` | `119/120 (99.2%)` | `119/120 (99.2%)` | `113/120 (94.2%)` | `56/120 (46.7%)` |
| **Accuracy change vs float (`0.900`)** | `+0.000` | `+0.000` | `+0.000` | `-0.017` | `-0.433` |
| **Theoretical weight storage** | `40,640 B` | `30,480 B` | `20,320 B` | `15,240 B` | `10,160 B` |
| **Actual NumPy weight storage (`int8`)** | `40,640 B` | `40,640 B` | `40,640 B` | `40,640 B` | `40,640 B` |

### Per-Class Test Accuracy (`20` Windows / Class)

| Gesture | 8-bit | 6-bit | 4-bit | 3-bit | 2-bit |
|---|---:|---:|---:|---:|---:|
| `idle` | `1.00` | `1.00` | `1.00` | `1.00` | `0.15` |
| `wave` | `1.00` | `1.00` | `1.00` | `1.00` | `0.95` |
| `circle` | `1.00` | `1.00` | `1.00` | `0.95` | `0.70` |
| `shake` | `0.70` | `0.70` | `0.70` | `0.75` | `0.15` |
| `knock` | `0.70` | `0.70` | `0.70` | `0.60` | `0.75` |
| `tilt` | `1.00` | `1.00` | `1.00` | `1.00` | `0.10` |

---

## E. Storage Analysis

- **Parameter Counts:** $N_W = 38{,}400 + 2{,}048 + 192 = \mathbf{40{,}640}$ weights; $N_b = 64 + 32 + 6 = \mathbf{102}$ biases.
- **Float32 Weights:** $40{,}640 \times 4 = \mathbf{162{,}560\text{ B}}$ (`158.75 KiB`); with `float32` biases ($102 \times 4 = 408\text{ B}$), total = `162,968 B`.
- **Theoretical Packed Weight Storage ($b$ bits/weight):**
  $$\text{Bytes}_{\text{packed}}(b) = \frac{N_W \times b}{8} = \frac{40{,}640 \times b}{8} = 5{,}080 \times b\text{ bytes}$$
  - 8-bit: `40,640 B` (`325,120` bits) — 4.0× smaller than `float32`
  - 6-bit: `30,480 B` (`243,840` bits) — 5.33× smaller
  - 4-bit: `20,320 B` (`162,560` bits) — 8.0× smaller
  - 3-bit: `15,240 B` (`121,920` bits) — 10.67× smaller
  - 2-bit: `10,160 B` (`81,280` bits) — 16.0× smaller
- **Actual NumPy & Embedded Deployment Storage:** Both NumPy (`Wq.dtype == int8`) and the ESP32-S3 runtime (`mlp.h` / `export_model.py`, where `LAYER{i}_W` is `int8_t[]`) store sub-8-bit weights **unpacked** in 8-bit containers (`40,640 B` weights + `408 B` `int32` biases = `41,048 B`, excluding small scalar metadata `NORM_MU`, `NORM_SD`, `REQUANT`, `IN_SCALE`, `OUT_SCALE`).

---

## F. Visualisation Analysis

1. [task4_ptq_tradeoff.png](file:///Users/apple/Documents/5th%20sem%20el/EDGE_AI/edge_ai_assignment3_4/plots/task4_ptq_tradeoff.png):
   - Shows flat accuracy (`0.900`) from 8-bit down to 4-bit (`20,320 B` theoretical), a slight drop at 3-bit (`0.883`), and a sharp cliff at 2-bit (`0.467`).
   - Contrasts linear theoretical packing savings (`40.0 KiB → 9.9 KiB`) against flat `int8` container size (`39.7 KiB`).
2. [task4_per_class_acc.png](file:///Users/apple/Documents/5th%20sem%20el/EDGE_AI/edge_ai_assignment3_4/plots/task4_per_class_acc.png):
   - Shows `8`, `6`, and `4`-bit bars are identical per class; at `3`-bit `circle` and `knock` dip slightly; at `2`-bit `idle` (`0.15`), `shake` (`0.15`), and `tilt` (`0.10`) collapse severely.

---

## G. Trade-Off Analysis & Limitations

- **Size vs Accuracy:** PTQ preserves full `0.900` accuracy down to **4-bit** (`2×` theoretical compression over `int8`, `8×` over `float32`). At **3-bit**, accuracy drops by `-0.017` (`0.883`). At **2-bit** (`qmax = 1`, ternary `{-1, 0, +1}`), naive post-training rounding destroys subtle amplitude/DC distinctions, collapsing accuracy to `0.467` (`-0.433`).
- **Simulation Limitations:** NumPy stores sub-8-bit `Wq` in `int8` containers without bit-packing; embedded `mlp.h` also uses unpacked `int8_t` arrays (no bit-unpacking overhead at runtime).
