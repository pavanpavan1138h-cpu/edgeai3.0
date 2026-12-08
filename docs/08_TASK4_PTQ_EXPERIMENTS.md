# 08 – Task 4: Post-Training Quantisation (PTQ) Experiments

## A. Experimental Objective

Evaluate how far weight bit width can be reduced via **Post-Training Quantisation (PTQ)** without retraining or fine-tuning the baseline `float32` model (`P`), while keeping activations at **8 bits** (`ACT_MAX` calibrated on 300 training windows).

**Fixed across all runs:**
- Trained float parameters `P` (`40,640` weights, `102` biases; `FLOAT_ACC = 0.900`)
- Calibration set `CAL` (`300` training windows) and `ACT_MAX = [8.975456, 24.941561, 36.720936]`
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
  - *Substituted example (Layer 0, $\max|W_0| = 0.309531$, $b = 2$, $q_{\max} = 1$):*
    $$w_{\text{scale},0} = \frac{0.309531}{1} = 0.309531$$
- **Activation scale (fixed at 8-bit):** $\text{in\_scale}_0 = 8.975456 / 127 = 0.07067288$.
- **Bias scale & `int32` bias:** $\text{bias\_scale}_i = \text{in\_scale}_i \times w_{\text{scale},i}$, $b_{q,i} = \lfloor b_i / \text{bias\_scale}_i + 0.5 \rfloor$.
  - *Substituted example (Layer 0, $b_0 \in [-0.187227, 0.217063]$, $b = 2$):*
    $$\text{bias\_scale}_0 = 0.07067288 \times 0.309531 = 0.02187545 \implies b_{q,0} \in [-9, 10]$$

| Bit Width | `qmax` | `w_scale` `[L0, L1, L2]` | `bq` Ranges `[L0, L1, L2]` |
|---|---|---|---|
| **8-bit** | `127` | `[0.002437, 0.003729, 0.004248]` | `[(-1087, 1260), (-297, 508), (-173, 48)]` |
| **6-bit** | `31` | `[0.009985, 0.015278, 0.017402]` | `[(-265, 308), (-72, 124), (-42, 12)]` |
| **4-bit** | `7` | `[0.044219, 0.067659, 0.077066]` | `[(-60, 69), (-16, 28), (-10, 3)]` |
| **3-bit** | `3` | `[0.103177, 0.157871, 0.179821]` | `[(-26, 30), (-7, 12), (-4, 1)]` |
| **2-bit** | `1` | `[0.309531, 0.473612, 0.539462]` | `[(-9, 10), (-2, 4), (-1, 0)]` |

---

## D. Consolidated Results

| Metric | 8-bit | 6-bit | 4-bit | 3-bit | 2-bit |
|---|---:|---:|---:|---:|---:|
| **Test accuracy** | `0.900` | `0.892` | `0.892` | `0.875` | `0.325` |
| **Correct predictions** | `108/120` | `107/120` | `107/120` | `105/120` | `39/120` |
| **Float prediction agreement** | `120/120 (100%)` | `119/120 (99.2%)` | `119/120 (99.2%)` | `113/120 (94.2%)` | `42/120 (35.0%)` |
| **Accuracy change vs float (`0.900`)** | `+0.000` | `-0.008` | `-0.008` | `-0.025` | `-0.575` |
| **Theoretical weight storage** | `40,640 B` | `30,480 B` | `20,320 B` | `15,240 B` | `10,160 B` |
| **Actual NumPy weight storage (`int8`)** | `40,640 B` | `40,640 B` | `40,640 B` | `40,640 B` | `40,640 B` |

### Per-Class Test Accuracy (`20` Windows / Class)

| Gesture | 8-bit | 6-bit | 4-bit | 3-bit | 2-bit |
|---|---:|---:|---:|---:|---:|
| `idle` | `1.00` | `1.00` | `1.00` | `0.90` | `0.05` |
| `wave` | `1.00` | `1.00` | `1.00` | `1.00` | `1.00` |
| `circle` | `1.00` | `1.00` | `1.00` | `1.00` | `0.35` |
| `shake` | `0.65` | `0.65` | `0.65` | `0.65` | `0.05` |
| `knock` | `0.75` | `0.70` | `0.70` | `0.70` | `0.50` |
| `tilt` | `1.00` | `1.00` | `1.00` | `1.00` | `0.00` |

### Board Accuracy for Deployed PTQ Models

These are board accuracy results by kernel from the saved result files. The C-kernel results match the notebook evaluation for both deployed PTQ models; ANSI/SIMD differ for PTQ2.

| Model | C | ANSI | SIMD |
|---|---:|---:|---:|
| `Float` | `0.900` | — | — |
| `PTQ8` | `0.900` | `0.900` | `0.900` |
| `PTQ2` | `0.325` | `0.3083` | `0.3083` |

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
- **Actual NumPy & Embedded Deployment Storage:** Both NumPy (`Wq.dtype == int8`) and the ESP32-S3 runtime (`mlp.h` / `scripts/export_model.py`, where `LAYER{i}_W` is `int8_t[]`) store sub-8-bit weights **unpacked** in 8-bit containers (`40,640 B` weights + `408 B` `int32` biases = `41,048 B`, excluding small scalar metadata `NORM_MU`, `NORM_SD`, `REQUANT`, `IN_SCALE`, `OUT_SCALE`).

---

## F. Visualisation Analysis

1. [task4_ptq_tradeoff.png](../plots/task4_ptq_tradeoff.png):
   - Shows `0.900` at 8-bit, `0.892` at 6- and 4-bit, `0.875` at 3-bit, and a drop to `0.325` at 2-bit.
   - The x-axis maps each weight width to its theoretical packed storage; actual NumPy/embedded storage remains `40,640 B` for each integer model.
2. [task4_per_class_acc.png](../plots/task4_per_class_acc.png):
   - Shows the per-class accuracy values in the table above, including the 2-bit collapse for `idle` (`0.05`), `shake` (`0.05`), and `tilt` (`0.00`).

---

## G. Trade-Off Analysis & Limitations

- **Size vs Accuracy:** PTQ preserves full `0.900` accuracy at **8-bit**. Accuracy is `0.892` at 6- and 4-bit, `0.875` at 3-bit, and `0.325` at **2-bit** (`qmax = 1`, ternary `{-1, 0, +1}`), a `-0.575` change from the float baseline.
- **Simulation Limitations:** NumPy stores sub-8-bit `Wq` in `int8` containers without bit-packing; embedded `mlp.h` also uses unpacked `int8_t` arrays (no bit-unpacking overhead at runtime).
