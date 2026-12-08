# 07 – Task 3: Custom Quantiser & Integer-Only Inference

## 1. Quantisation Method

- **Scheme:** Symmetric, per-tensor quantisation with **zero point `0`** (`z = 0`).
- **Bit Widths & Range:** For `bits` $\in [2, 8]$, $q_{\max} = 2^{\text{bits}-1} - 1$, giving symmetric integer range $[-q_{\max}, +q_{\max}]$ (e.g., `[-127, 127]` for 8-bit, `[-1, 1]` for 2-bit).
- **Scale Formula:**
  $$s_W = \frac{\max |W|}{q_{\max}}$$
  If $\max |W| = 0$, $s_W = 1.0$ and $W_q = \mathbf{0}$ (safe zero-tensor guard preventing division by zero or `NaN` while keeping `s_W > 0` for `scripts/export_model.py`).
- **Rounding & Clipping:**
  $$W_q = \text{clip}\!\left(\left\lfloor \frac{W}{s_W} + 0.5 \right\rfloor,\ -q_{\max},\ +q_{\max}\right)$$
  stored as `np.int8` (even for 2-bit weights, since C/ESP-NN expects `int8_t` arrays and `scripts/export_model.py` validates `Wq{i}.dtype == int8` within `±qmax`).
- **Why Zero Point = 0:** Weight distributions are roughly symmetric around 0, and `z = 0` eliminates zero-point offset cross-terms in integer MAC loops (`acc += w_q * a_q`), matching `mlp.h` and ESP-NN (`input_offset = 0`, `filter_offset = 0`). *(Asymmetric zero points would only help post-ReLU activations in `[0, max]`, where half the signed `[-127, 127]` range goes unused.)*

---

## 2. Weight Quantisation Calculations (8-Bit PTQ, `qmax = 127`)

| Layer | Shape | `W` Min / Max (`float32`) | `max \|W\|` | `w_scale = max\|W\| / 127` | `Wq` Range (`int8`) | Max Recon Error `max\|W - Wq*s\|` |
|---|---|---|---|---|---|---|
| **Layer 0** | `(64, 600)` | `-0.309531` / `0.286378` | `0.309531` | `0.00243725` | `[-127, 118]` | `0.00121859` ($\approx s/2$) |
| **Layer 1** | `(32, 64)` | `-0.440215` / `0.473612` | `0.473612` | `0.00372923` | `[-118, 127]` | `0.00186437` ($\approx s/2$) |
| **Layer 2** | `(6, 32)` | `-0.539462` / `0.361136` | `0.539462` | `0.00424773` | `[-127, 85]` | `0.00209805` ($\approx s/2$) |

- **Substituted Example (Layer 0, 8-bit):**
  $$q_{\max} = 2^{8-1} - 1 = 127, \quad w_{\text{scale},0} = \frac{0.309531}{127} = 0.00243725$$
  Theoretical maximum rounding error is $w_{\text{scale},0} / 2 \approx 0.00121863$; measured maximum error is `0.00121859`.
- **2-Bit Check (Layer 0, `qmax = 1`):** `np.unique(Wq)` = `[-1, 0, 1]`.

---

## 3. Activation Calibration (`calibrate`, TODO 2a)

- **Calibration Set:** `CAL = X[np.random.default_rng(0).choice(len(X), 300, replace=False)]` (`300` training windows; held-out test data `Xt` is never used).
- **Method:** Run `float_forward`-equivalent pass without `Dropout`, recording `max(|A|)` entering each layer:
  1. **Entering Layer 0 (`act_max[0]`):** `max(|CAL|) = 8.98` (`8.975456`) $\rightarrow$ `in_scale_0 = 8.975456 / 127 = 0.07067288`
  2. **Entering Layer 1 (`act_max[1]`):** `max(ReLU(CAL @ W0.T + b0)) = 24.94` (`24.941561`) $\rightarrow$ `in_scale_1 = 24.941561 / 127 = 0.19639023`
  3. **Entering Layer 2 (`act_max[2]`):** `max(ReLU(A1 @ W1.T + b1)) = 36.72` (`36.720936`) $\rightarrow$ `in_scale_2 = 36.720936 / 127 = 0.28914126`

---

## 4. Bias Quantisation (`quantise`, TODO 2b)

In layer $i$, the integer matrix-multiply accumulator computes:
$$\text{acc} = b_{q,i} + \sum_k W_{q,i}[k] \cdot A_{q,i}[k]$$
Each product $W_{q,i} \cdot A_{q,i}$ is in units of $\text{in\_scale}_i \cdot w_{\text{scale},i}$. Therefore, the bias must be quantised using:
$$\text{bias\_scale}_i = \text{in\_scale}_i \times w_{\text{scale},i}, \qquad b_{q,i} = \left\lfloor \frac{b_i}{\text{bias\_scale}_i} + 0.5 \right\rfloor \in \text{int32}$$
- **Why `int32`:** Product sums over up to `600` `int8 × int8` terms can reach $\pm 600 \times 127^2 \approx \pm 9.68 \times 10^6$ (far exceeding `int8` and `int16`), and $\text{bias\_scale}_i$ is small (`~1.5e-4`), so $b_q$ needs `int32` dynamic range.

| Layer | `b` Min / Max (`float32`) | `in_scale` | `w_scale` | `bias_scale = in_scale * w_scale` | `bq` Range (`int32`) |
|---|---|---|---|---|---|
| **Layer 0** | `-0.187227` / `0.217063` | `0.07067288` | `0.00243725` | `0.0001722476` | `[-1087, 1260]` |
| **Layer 1** | `-0.217371` / `0.371978` | `0.19639023` | `0.00372923` | `0.0007323843` | `[-297, 508]` |
| **Layer 2** | `-0.212673` / `0.059182` | `0.28914126` | `0.00424773` | `0.0012281939` | `[-173, 48]` |

- **Substituted Example (Layer 0 max bias `0.217063`):**
  $$b_{q,0} = \left\lfloor \frac{0.217063}{0.07067288 \times 0.00243725} + 0.5 \right\rfloor = \left\lfloor \frac{0.217063}{0.0001722476} + 0.5 \right\rfloor = 1260$$

---

## 5. Integer-Only Forward Pass (`int_forward`, TODO 3)

1. **Input Quantisation (`quantise_input`):** `Xq = clip(floor(Xt / in_scale_0 + 0.5), -127, 127).astype(int8)` (`(120, 600)`).
2. **Integer MAC + Bias (`int32`):** Cast `A` and `Wq` to `int32` **before** multiplying (`acc = A @ Wq.T + bq`) to prevent `int8` overflow.
3. **Hidden Layer Requantisation + ReLU (`float32` multiplier):**
   $$M_i = \text{float32}\!\left(\frac{\text{in\_scale}_i \cdot w_{\text{scale},i}}{\text{in\_scale}_{i+1}}\right), \qquad a_{i+1} = \text{clip}\!\left(\left\lfloor \text{acc} \cdot M_i + 0.5 \right\rfloor,\ 0,\ 127\right) \in \text{int8}$$
   - Layer 0 (`(120, 600) → (120, 64)`): `int32 acc [-133840, 115809]`, `M_0 = 0.00087707` $\rightarrow$ `int8 act [0, 102]`
   - Layer 1 (`(120, 64) → (120, 32)`): `int32 acc [-24752, 40969]`, `M_1 = 0.00253296` $\rightarrow$ `int8 act [0, 104]`
4. **Output Layer (`(120, 32) → (120, 6)`):** `int32 acc [-40764, 46228]`, `OUT_SCALE = 0.00122819` (`float32`), returning `scores = acc * OUT_SCALE` (`float32`, no ReLU).

---

## 6. Validation Results & Board Correspondence

| Check | Result |
|---|---|
| **Float Baseline (`FLOAT_ACC`)** | `0.900` (`108 / 120`) |
| **8-bit Integer PTQ (`PTQ8`)** | **`0.900`** (`108 / 120`) |
| **Float vs PTQ8 Prediction Agreement** | **`100%`** (`120 / 120` windows) |
| **Output Shape & Finiteness** | `(120, 6)`, all finite (`True`) |

### Correspondence with `doorbell_gesture/mlp.h`
- **`K_C` (plain C loop in `mlp.h` lines 115–125):** Matches `int_forward` **exactly**: `int32_t` MACs with `int32_t` bias, `float32` `REQUANT[l]` (`M_l`), `floorf(acc * REQUANT[l] + 0.5f)`, `[0, 127]` clamp to `int8_t`, and `OUT_SCALE` on the final layer.
- **`K_ANSI` / `K_SIMD` (ESP-NN, Task 8):** `mlpBegin()` converts `REQUANT[l]` into a fixed-point `(qMult[l], qShift[l])` pair via `frexp`/`llround`, which can introduce tiny 1-ULP rounding differences near tie boundaries compared to `float32` `REQUANT[l]`.

### Observations & Limitations
- Symmetric per-tensor 8-bit PTQ achieves **zero accuracy loss** (`0.900` vs `0.900`) and `100%` (`120/120`) prediction agreement with the float model in the latest saved run.
- Post-ReLU activations are non-negative (`[0, 102]`, `[0, 104]`), so symmetric `[-127, 127]` leaves negative codes unused (effectively 7-bit resolution for hidden activations).
