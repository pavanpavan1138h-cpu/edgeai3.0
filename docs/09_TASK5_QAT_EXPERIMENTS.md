# 09 – Task 5: Quantisation-Aware Training (QAT) Experiments

## A. QAT Objective

In Task 4, Post-Training Quantisation (PTQ) collapsed at 2-bit weights (`0.467` vs `0.900` float) because weights were rounded to ternary `{-1, 0, +1}` *after* training without the model ever experiencing quantisation noise.

**Quantisation-Aware Training (QAT)** starts from the trained `float32` baseline (`fmodel`) and fine-tunes the weights with **fake quantisation** inside the forward pass so the network adapts its parameters to low-bit rounding, before final integer export via `quantise()`.

---

## B. Fake Quantisation & Straight-Through Estimator (STE)

Implemented in `fake_quant(x, maxabs, bits)` (Cell 24 of [doorbell_gesture.ipynb](file:///Users/apple/Documents/5th%20sem%20el/EDGE_AI/edge_ai_assignment3_4/doorbell_gesture.ipynb)):

1. **Quantisation Range & Scale:**
   $$q_{\max} = 2^{\text{bits}-1} - 1, \qquad s = \frac{\max(\text{maxabs},\ 10^{-8})}{q_{\max}}$$
2. **Rounding, Clipping & Dequantisation (Forward Pass):**
   $$q = \text{clamp}\!\left(\left\lfloor \frac{x}{s} + 0.5 \right\rfloor,\ -q_{\max},\ +q_{\max}\right) \cdot s$$
   Note: Uses `torch.floor(x / scale + 0.5)` to match NumPy (`quantise_tensor`) and C (`mlp.h`) rounding.
3. **Straight-Through Estimator (Backward Pass):**
   $$y = x + (q - x).\text{detach}()$$
   - **Forward:** $y = x + q - x = q$ (quantised-and-dequantised grid values).
   - **Backward:** $(q - x).\text{detach}()$ is treated as constant ($\nabla = 0$), so $\frac{\partial y}{\partial x} = 1$, bypassing the zero-everywhere derivative of `floor()`/`clamp()`.

### Substituted Numerical Verification (`x = [-0.6, -0.1, 0.25, 0.9]`, `maxabs = 0.9`, `bits = 2`)
- $q_{\max} = 2^{2-1} - 1 = 1$, $s = 0.9 / 1 = 0.9$
- $x / s + 0.5 = [-0.1667, 0.3889, 0.7778, 1.5000] \xrightarrow{\text{floor}} [-1, 0, 0, 1] \xrightarrow{\cdot 0.9} \mathbf{[-0.9,\ 0.0,\ 0.0,\ 0.9]}$
- Backward gradient of `y.sum()`: $\mathbf{[1.0,\ 1.0,\ 1.0,\ 1.0]}$ (verified in Cell 26).

---

## C. Training Methodology

| Setting | Value | Source |
|---|---|---|
| **Architecture** | `MLP` (`600 → 64 → 32 → 6`, `40,742` params) | Assignment-specified (Cell 7) |
| **Initialisation** | `fmodel.state_dict()` (trained Task 2 float model) | Assignment-specified (Cell 25) |
| **Weight Bit Widths** | `BITS = [8, 6, 4, 3, 2]` (separate model per bit width) | Assignment-specified (Cell 25) |
| **Activation Precision** | 8-bit (`fake_quant` using `ACT_MAX = [8.98, 23.08, 33.38]`) | Assignment-specified (Cell 7 & 25) |
| **Loss / Optimiser** | `cross_entropy` / `Adam` | Assignment-specified (Cell 7) |
| **Learning Rate / Epochs** | `lr = 3e-4`, `epochs = 15`, `batch_size = 32` | Assignment-specified (Cell 25) |
| **Random Seed / Device** | `seed = TEAM + 1000 = 1003` / CPU (`2` threads) | Assignment-specified (Cell 25) |
| **Final Quantisation** | `quantise(params_of(m), ACT_MAX, b)` + `int_forward` | Assignment-specified (Cell 25) |

- **Execution Duration:** Total fresh-kernel run for Cells 0–26 was `6.54 s` (vs `4.45 s` for Cells 0–22), so all 5 QAT fine-tuning + evaluation runs took **~2.09 s** combined.

---

## D. PTQ vs QAT Results (`120` Held-Out Test Windows, `FLOAT_ACC = 0.900`)

| Bits | PTQ Acc | QAT Acc | QAT Correct | QAT Agree w/ Float | QAT − Float | QAT − PTQ | Theo Packed Weights | NumPy `int8` Weights |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **8** | `0.900` | **`0.908`** | `109/120` | `117/120 (97.5%)` | `+0.008` | `+0.8 pp` | `40,640 B` | `40,640 B` |
| **6** | `0.900` | **`0.908`** | `109/120` | `117/120 (97.5%)` | `+0.008` | `+0.8 pp` | `30,480 B` | `40,640 B` |
| **4** | `0.900` | **`0.917`** | `110/120` | `116/120 (96.7%)` | `+0.017` | `+1.7 pp` | `20,320 B` | `40,640 B` |
| **3** | `0.883` | **`0.917`** | `110/120` | `115/120 (95.8%)` | `+0.017` | `+3.3 pp` | `15,240 B` | `40,640 B` |
| **2** | `0.467` | **`0.917`** | `110/120` | `104/120 (86.7%)` | `+0.017` | **`+45.0 pp`** | `10,160 B` | `40,640 B` |

### 2-Bit Per-Class Recovery (`PTQ2` vs `QAT2`, `20` Windows / Class)

| Gesture | `PTQ2` Acc | `QAT2` Acc | Recovery |
|---|---:|---:|---:|
| `idle` | `0.15` | **`1.00`** (`20/20`) | `+0.85` |
| `wave` | `0.95` | **`1.00`** (`20/20`) | `+0.05` |
| `circle` | `0.70` | **`0.80`** (`16/20`) | `+0.10` |
| `shake` | `0.15` | **`0.85`** (`17/20`) | `+0.70` |
| `knock` | `0.75` | **`0.90`** (`18/20`) | `+0.15` |
| `tilt` | `0.10` | **`0.95`** (`19/20`) | `+0.85` |

---

## E. Visualisations & Observations

1. [ptq_vs_qat.png](file:///Users/apple/Documents/5th%20sem%20el/EDGE_AI/edge_ai_assignment3_4/plots/ptq_vs_qat.png): Shows PTQ collapsing at 2-bit (`0.467`) while QAT stays flat above the `0.900` float baseline all the way down to **2-bit (`0.917`)**.
2. [task5_per_class_ptq_vs_qat.png](file:///Users/apple/Documents/5th%20sem%20el/EDGE_AI/edge_ai_assignment3_4/plots/task5_per_class_ptq_vs_qat.png): Highlights massive 2-bit recovery on `idle` (`0.15 → 1.00`), `tilt` (`0.10 → 0.95`), and `shake` (`0.15 → 0.85`).
3. [task5_qat2_cm.png](file:///Users/apple/Documents/5th%20sem%20el/EDGE_AI/edge_ai_assignment3_4/plots/task5_qat2_cm.png): `2-bit QAT` confusion matrix (`110/120` correct): `idle` `20/20`, `wave` `20/20`, `tilt` `19/20`, `knock` `18/20`, `shake` `17/20`, `circle` `16/20`.

---

## F. Observations & Limitations

- **Why QAT recovers 2-bit accuracy:** Even though `Wq` is restricted to `{-1, 0, +1}` with a single per-tensor scale `w_scale`, STE fine-tuning shifts weights across the `±0.5 * scale` rounding thresholds so the *joint* ternary pattern preserves class-separating hyperplanes—and acts as strong regularisation (`0.917` QAT2 vs `0.900` float).
- **Limitations:** Activation ranges `ACT_MAX` remain fixed from Task 3 calibration (`[8.98, 23.08, 33.38]`) rather than re-calibrated after QAT fine-tuning, and `QAT_LAYERS[2]` still occupies `40,640 B` in unpacked `int8` NumPy/ESP32 arrays (`10,160 B` theoretical packed).
