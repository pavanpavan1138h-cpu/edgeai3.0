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
| **Layer 0** | `(64, 600)` | `-0.275299` / `0.278221` | `0.278221` | `0.00219071` | `[-126, 127]` | `0.00109535` ($\approx s/2$) |
| **Layer 1** | `(32, 64)` | `-0.458542` / `0.477950` | `0.477950` | `0.00376338` | `[-122, 127]` | `0.00188028` ($\approx s/2$) |
| **Layer 2** | `(6, 32)` | `-0.522503` / `0.377218` | `0.522503` | `0.00411419` | `[-127, 92]` | `0.00204368` ($\approx s/2$) |

- **Substituted Example (Layer 0, 8-bit):**
  $$q_{\max} = 2^{8-1} - 1 = 127, \quad w_{\text{scale},0} = \frac{0.278221}{127} = 0.00219071$$
  Theoretical maximum rounding error is $w_{\text{scale},0} / 2 = 0.001095357$; measured maximum error is `0.001095354`.
- **2-Bit Check (Layer 0, `qmax = 1`):** `np.unique(Wq)` = `[-1, 0, 1]`.

---

## 3. Activation Calibration (`calibrate`, TODO 2a)

- **Calibration Set:** `CAL = X[np.random.default_rng(0).choice(len(X), 300, replace=False)]` (`300` training windows; held-out test data `Xt` is never used).
- **Method:** Run `float_forward`-equivalent pass without `Dropout`, recording `max(|A|)` entering each layer:
  1. **Entering Layer 0 (`act_max[0]`):** `max(|CAL|) = 8.98` (`8.975456`) $\rightarrow$ `in_scale_0 = 8.975456 / 127 = 0.07067288`
  2. **Entering Layer 1 (`act_max[1]`):** `max(ReLU(CAL @ W0.T + b0)) = 23.08` (`23.078261`) $\rightarrow$ `in_scale_1 = 23.078261 / 127 = 0.18171859`
  3. **Entering Layer 2 (`act_max[2]`):** `max(ReLU(A1 @ W1.T + b1)) = 33.38` (`33.383873`) $\rightarrow$ `in_scale_2 = 33.383873 / 127 = 0.26286514`

---

## 4. Bias Quantisation (`quantise`, TODO 2b)

In layer $i$, the integer matrix-multiply accumulator computes:
$$\text{acc} = b_{q,i} + \sum_k W_{q,i}[k] \cdot A_{q,i}[k]$$
Each product $W_{q,i} \cdot A_{q,i}$ is in units of $\text{in\_scale}_i \cdot w_{\text{scale},i}$. Therefore, the bias must be quantised using:
$$\text{bias\_scale}_i = \text{in\_scale}_i \times w_{\text{scale},i}, \qquad b_{q,i} = \left\lfloor \frac{b_i}{\text{bias\_scale}_i} + 0.5 \right\rfloor \in \text{int32}$$
- **Why `int32`:** Product sums over up to `600` `int8 × int8` terms can reach $\pm 600 \times 127^2 \approx \pm 9.68 \times 10^6$ (far exceeding `int8` and `int16`), and $\text{bias\_scale}_i$ is small (`~1.5e-4`), so $b_q$ needs `int32` dynamic range.

| Layer | `b` Min / Max (`float32`) | `in_scale` | `w_scale` | `bias_scale = in_scale * w_scale` | `bq` Range (`int32`) |
|---|---|---|---|---|---|
| **Layer 0** | `-0.174553` / `0.169940` | `0.07067288` | `0.00219071` | `0.0001548241` | `[-1127, 1098]` |
| **Layer 1** | `-0.235066` / `0.404851` | `0.18171859` | `0.00376338` | `0.0006838764` | `[-344, 592]` |
| **Layer 2** | `-0.218395` / `0.083043` | `0.26286514` | `0.00411419` | `0.0010814782` | `[-202, 77]` |

- **Substituted Example (Layer 0 max bias `0.169940`):**
  $$b_{q,0} = \left\lfloor \frac{0.169940}{0.07067288 \times 0.00219071} + 0.5 \right\rfloor = \left\lfloor \frac{0.169940}{0.0001548241} + 0.5 \right\rfloor = 1098$$

---

## 5. Integer-Only Forward Pass (`int_forward`, TODO 3)

1. **Input Quantisation (`quantise_input`):** `Xq = clip(floor(Xt / in_scale_0 + 0.5), -127, 127).astype(int8)` (`(120, 600)`).
2. **Integer MAC + Bias (`int32`):** Cast `A` and `Wq` to `int32` **before** multiplying (`acc = A @ Wq.T + bq`) to prevent `int8` overflow.
3. **Hidden Layer Requantisation + ReLU (`float32` multiplier):**
   $$M_i = \text{float32}\!\left(\frac{\text{in\_scale}_i \cdot w_{\text{scale},i}}{\text{in\_scale}_{i+1}}\right), \qquad a_{i+1} = \text{clip}\!\left(\left\lfloor \text{acc} \cdot M_i + 0.5 \right\rfloor,\ 0,\ 127\right) \in \text{int8}$$
   - Layer 0 (`(120, 600) → (120, 64)`): `int32 acc [-143838, 147323]`, `M_0 = 0.00085200` $\rightarrow$ `int8 act [0, 126]`
   - Layer 1 (`(120, 64) → (120, 32)`): `int32 acc [-23524, 42927]`, `M_1 = 0.00260162` $\rightarrow$ `int8 act [0, 112]`
4. **Output Layer (`(120, 32) → (120, 6)`):** `int32 acc [-42244, 49314]`, `OUT_SCALE = 0.00108148` (`float32`), returning `scores = acc * OUT_SCALE` (`float32`, no ReLU).

---

## 6. Validation Results & Board Correspondence

| Check | Result |
|---|---|
| **Float Baseline (`FLOAT_ACC`)** | `0.900` (`108 / 120`) |
| **8-bit Integer PTQ (`PTQ8`)** | **`0.900`** (`108 / 120`) |
| **Float vs PTQ8 Prediction Agreement** | **`99.2%`** (`119 / 120` windows) |
| **Output Shape & Finiteness** | `(120, 6)`, all finite (`True`) |

### Correspondence with `doorbell_gesture/mlp.h`
- **`K_C` (plain C loop in `mlp.h` lines 115–125):** Matches `int_forward` **exactly**: `int32_t` MACs with `int32_t` bias, `float32` `REQUANT[l]` (`M_l`), `floorf(acc * REQUANT[l] + 0.5f)`, `[0, 127]` clamp to `int8_t`, and `OUT_SCALE` on the final layer.
- **`K_ANSI` / `K_SIMD` (ESP-NN, Task 8):** `mlpBegin()` converts `REQUANT[l]` into a fixed-point `(qMult[l], qShift[l])` pair via `frexp`/`llround`, which can introduce tiny 1-ULP rounding differences near tie boundaries compared to `float32` `REQUANT[l]`.

### Observations & Limitations
- Symmetric per-tensor 8-bit PTQ achieves **zero accuracy loss** (`0.900` vs `0.900`) and `99.2%` (`119/120`) prediction agreement with the float model.
- One window flips class between float and PTQ8 due to small quantisation noise near a decision boundary.
- Post-ReLU activations are non-negative (`[0, 126]`, `[0, 112]`), so symmetric `[-127, 127]` leaves negative codes unused (effectively 7-bit resolution for hidden activations).
