# 09 – Task 5: Quantisation-Aware Training (QAT) Experiments

## A. QAT Objective

In Task 4, Post-Training Quantisation (PTQ) reached `0.325` at 2-bit weights versus `0.900` for the float model. PTQ rounds weights to ternary `{-1, 0, +1}` *after* training, so the model does not adapt to quantisation noise.

**Quantisation-Aware Training (QAT)** starts from the trained `float32` baseline (`fmodel`) and fine-tunes the weights with **fake quantisation** inside the forward pass so the network adapts its parameters to low-bit rounding, before final integer export via `quantise()`.

---

## B. Fake Quantisation & Straight-Through Estimator (STE)

Implemented in `fake_quant(x, maxabs, bits)` (Cell 24 of [doorbell_gesture.ipynb](../doorbell_gesture.ipynb)):

1. **Quantisation Range & Scale:**
   $$q_{\max} = 2^{\text{bits}-1} - 1, \qquad s = \frac{\text{maxabs}}{q_{\max}} \quad (\text{or } 1.0 \text{ if } s = 0)$$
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
| **Activation Precision** | 8-bit (`fake_quant` using `ACT_MAX = [8.98, 24.94, 36.72]`) | Assignment-specified (Cell 7 & 25) |
| **Loss / Optimiser** | `cross_entropy` / `Adam` | Assignment-specified (Cell 7) |
| **Learning Rate / Epochs** | `lr = 3e-4`, `epochs = 15`, `batch_size = 32` | Assignment-specified (Cell 25) |
| **Random Seed / Device** | `seed = TEAM + 1000 = 1003` / CPU (`2` threads) | Assignment-specified (Cell 25) |
| **Final Quantisation** | `quantise(params_of(m), ACT_MAX, b)` + `int_forward` | Assignment-specified (Cell 25) |

---

## D. PTQ vs QAT Results (`120` Held-Out Test Windows, `FLOAT_ACC = 0.900`)

| Bits | PTQ Acc | QAT Acc | QAT Correct | QAT Agree w/ Float | QAT − Float | QAT − PTQ | Theo Packed Weights | NumPy `int8` Weights |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **8** | `0.900` | **`0.917`** | `110/120` | `117/120 (97.5%)` | `+0.017` | `+1.7 pp` | `40,640 B` | `40,640 B` |
| **6** | `0.892` | **`0.917`** | `110/120` | `117/120 (97.5%)` | `+0.017` | `+2.5 pp` | `30,480 B` | `40,640 B` |
| **4** | `0.892` | **`0.917`** | `110/120` | `117/120 (97.5%)` | `+0.017` | `+2.5 pp` | `20,320 B` | `40,640 B` |
| **3** | `0.875` | **`0.908`** | `109/120` | `114/120 (95.0%)` | `+0.008` | `+3.3 pp` | `15,240 B` | `40,640 B` |
| **2** | `0.325` | **`0.858`** | `103/120` | `99/120 (82.5%)` | `-0.042` | **`+53.3 pp`** | `10,160 B` | `40,640 B` |

### 2-Bit Per-Class Recovery (`PTQ2` vs `QAT2`, `20` Windows / Class)

| Gesture | `PTQ2` Acc | `QAT2` Acc | Recovery |
|---|---:|---:|---:|
| `idle` | `0.05` (`1/20`) | **`1.00`** (`20/20`) | `+0.95` |
| `wave` | `1.00` (`20/20`) | **`0.95`** (`19/20`) | `-0.05` |
| `circle` | `0.35` (`7/20`) | **`0.80`** (`16/20`) | `+0.45` |
| `shake` | `0.05` (`1/20`) | **`0.70`** (`14/20`) | `+0.65` |
| `knock` | `0.50` (`10/20`) | **`0.80`** (`16/20`) | `+0.30` |
| `tilt` | `0.00` (`0/20`) | **`0.90`** (`18/20`) | `+0.90` |

### Board Accuracy for QAT2

The board C-kernel accuracy matches the notebook QAT2 evaluation. The ANSI and SIMD kernels produce a different accuracy for this model.

| Model | C | ANSI | SIMD |
|---|---:|---:|---:|
| `QAT2` | `0.8583` | `0.875` | `0.875` |

The C-kernel QAT2 predictions match the notebook predictions on all `120` test windows. ANSI/SIMD predictions match the C-kernel on `115/120` windows.

---

## E. Visualisations & Observations

1. [ptq_vs_qat.png](../plots/ptq_vs_qat.png): Shows the updated PTQ/QAT sweep. QAT2 reaches `0.858`, recovering much of the PTQ2 accuracy loss but remaining below the `0.900` float baseline.
2. [task5_per_class_ptq_vs_qat.png](../plots/task5_per_class_ptq_vs_qat.png): Compares current PTQ2 and QAT2 per-class accuracy; the largest gains are `idle` (`0.05 → 1.00`), `tilt` (`0.00 → 0.90`), and `shake` (`0.05 → 0.70`).
3. [task5_qat2_cm.png](../plots/task5_qat2_cm.png): Current `2-bit QAT` confusion matrix (`103/120` correct): `idle` `20/20`, `wave` `19/20`, `circle` `16/20`, `shake` `14/20`, `knock` `16/20`, `tilt` `18/20`.

---

## F. Observations & Limitations

- **Why QAT recovers 2-bit accuracy:** STE fine-tuning adapts weights to the ternary `{-1, 0, +1}` grid. QAT2 improves accuracy from `0.325` to `0.858` (`+53.3 pp`), but does not reach the `0.900` float baseline.
- **Limitations:** Activation ranges `ACT_MAX` remain fixed from Task 3 calibration (`[8.98, 24.94, 36.72]`) rather than re-calibrated after QAT fine-tuning, and `QAT_LAYERS[2]` still occupies `40,640 B` in unpacked `int8` NumPy/ESP32 arrays (`10,160 B` theoretical packed).
