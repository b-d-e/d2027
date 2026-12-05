# Counterfactual Audit of $d_{2027}$ and Cross-Loop Computation in Inkling-2-Mini

> **Interactive Explorer:** [https://b-d-e.github.io/d2027/](https://b-d-e.github.io/d2027/) (local: [`index.html`](index.html))

This repository evaluates Goodfire's mechanistic claims about the outlier dimension $d_{2027}$ in `thinkingmachines/Inkling-2-Mini` (a 24-layer looped MoE transformer with $T=3$ fixed core iterations) and compares it with Thinking Machines' variable-depth sibling `thinkingmachines/TML-d24-varloop-research`. Across counterfactual ablations, path-patching, weight decompositions, and free-form evaluations, we find four main results:

| Topic | Goodfire Claim | Counterfactual Finding |
| :--- | :--- | :--- |
| **Role of $d_{2027}$** | Coordinates cross-loop block routing ($\beta_3$), signaling later loops to read Block 3 over Block 2. | **Secondary for routing; primary role is an implicit constant bias for `MessageGate`.** Flipping $d_{2027}$ in `MessageGate` alone causes `10×`–`1,500×` more loss than flipping it in routing keys (`+0.279` / `+0.515` vs `+0.028` / `+0.0003`), and adding one constant bias vector rescues `99.7%–99.8%` of flip KL and `8/8` reasoning generations. |
| **Cross-loop reading (Figs 4, 6, 8)** | Layer-18 neurons write to $d_{2027}$ so Layer-13 queries attend to Block 3. | **Routing is dense; Fig 6 writer neurons are causally dispensable.** Zeroing the top 1,000 global routing coordinates still leaves $\beta_3 = 0.471$ (`ΔNLL = +0.076`). Ablating all 64 Layer-18 neurons in Goodfire's Fig 6 gives `ΔNLL = +0.0017` (`KL = 0.0011`, `L13 Q β₃ = 1.000`). Inside later-loop self-attention, `Gate-Only` flip shifts attention `2.4×` more in TV and `5.1×` more in entropy than `Keys-Only` flip. |
| **Loop-3 sign flip (`-71.6`)** | Layer 18 erases $d_{2027}$ on Loop 3 because Block 4 (Coda) no longer needs cross-loop tags. | **Causally inert for Block 4; reflects a fixed-$T=3$ limit cycle and `sconv` scaling.** Pasting Loop 1's `+32.4` value into Block 4 gives `KL = 0.0037`. Layer 18 has no dedicated eraser head or expert: a `72.5×` median weight in `mlp_sconv[2027]` amplifies mild MoE drift (`+22.5/+11.2/-9.6`), coupled with `62/128` Loop-3-specialized Layer-18 experts. Sibling `Varloop` shrinks $d_{2027}$ to `1.23%` with no Loop-3 flip. |
| **Practical implication** | *(Not tested)* | **Outlier folding / centering unlocks 2-bit to sub-1-bit cross-loop quantization on real capability benchmarks.** Calibrated strictly on prose passages (`prompts.py`) and evaluated on held-out `MMLU-Pro`, `MMLU-STEM`, `ARC-Challenge`, `MATH-500`, and `GSM8K`, mean-centered Top-10 folding preserves full BF16 MC accuracy at **2-bit** (`69.8%` vs `67.6%` BF16; `orig = 39.3%`), holds **`62.4%` at 1-bit** (`orig = 17.1%` chance) and **`60.3%` at 0.57 bits/elem** (`90%` zeroed + 1-bit sign), and recovers `MATH-500` from `10.0% → 30.0%–36.7%` under per-token FP4 and `10.0% → 20.0%–30.0%` at 1-bit (`0-bit` control drops back to `17.1%` MC / `0.0%` MATH-500). |

---

## 1. Architecture, Setup, and Descriptive Replication

**Architecture.** `Inkling-2-Mini` (`d_model = 2304`, 24 layers, 128-expert top-8 MoE) partitions layers into Block 1 (Prelude, Layers 1–6), a looped core consisting of Block 2 (Layers 7–12) and Block 3 (Layers 13–18) executed for $T = 3$ iterations, and Block 4 (Coda, Layers 19–24). *(Layer indices below use Goodfire's 1-indexed convention; PyTorch `layers.17` = Layer 18, `layers.12` = Layer 13.)*

At the end of Loop $t \in \{1,2\}$, Block-2 and Block-3 outputs $(\mathbf{v}_2^{[t]}, \mathbf{v}_3^{[t]})$ pass through unweighted `RMSNorm` to form $(\hat{\mathbf{v}}_2^{[t]}, \hat{\mathbf{v}}_3^{[t]})$. In Loop $t+1$, every core layer has 4 readers (`Q`, `K`, `V`, `MLP`; 48 readers total) that combine the previous loop's blocks in three steps:
1. **Cross-loop routing ($\beta$):** $\beta_j = \mathrm{softmax}_j(\mathbf{u}^\top \hat{\mathbf{v}}_j / \sqrt{d})$, producing message $\mathbf{m} = \beta_2 \hat{\mathbf{v}}_2 + \beta_3 \hat{\mathbf{v}}_3$.
2. **Message gate (`bias=False`):** $\mathbf{z} = \mathbf{P}[\mathrm{RMSNorm}(\mathbf{x}); \mathrm{RMSNorm}(\mathbf{m})] \in \mathbb{R}^{64}$, giving keep gate $\boldsymbol{\kappa} = 1 - \tanh(\mathbf{F}\mathbf{z})$ and message gain $\boldsymbol{\gamma} = \tanh(\mathbf{G}\mathbf{z})$.
3. **Residual update:** $\mathbf{x}' = \boldsymbol{\kappa} \odot \mathbf{x} + \boldsymbol{\gamma} \odot \mathbf{m}$.

Each layer's attention and MoE outputs are also multiplied elementwise by learned channel scales (`attn_sconv`, `mlp_sconv`) before entering the residual stream.

**Evaluation protocol.** Both models were dequantized to `bfloat16` across 2× RTX A6000 GPUs on a single PCIe root complex, with bit-exact parity (`max_abs_diff = 0.000e+00`) between unmodified `model.forward` and our instrumented harness ([inkling_harness.py](inkling_harness.py)). Unless noted, NLL, KL, and routing metrics are evaluated on **20 passages (2,885 tokens; 2,865 predicted tokens)** covering prose, Python/algorithms, math, logic, and factual recall. Clean baseline is `NLL = 0.8741` (`T=1` is `1.5516`, so looping contributes `+0.6775` nats of NLL reduction).

**Replication of Goodfire's descriptive statistics** ([exp1_replication.json](results/exp1_replication.json)):

| Quantity | Goodfire | Ours (2,885 tokens) |
| :--- | :---: | :---: |
| $\hat{v}_{3,2027}$ in Loop 1 / Loop 2 / Loop 3 | `+32.4` (`46%` sq-norm) / `+` / `-` | `+32.40` (`45.64%`) / `+29.79` (`38.65%`) / `-5.79` (`2.55%`) |
| $\hat{v}_{2,2027}$ in Loop 1 / Loop 2 / Loop 3 | *(not reported)* | `+21.41` (`20.22%`) / `+25.16` / `+23.80` |
| Layer 18 raw write to $d_{2027}$ (L1 / L2 / L3) | `+` / `+` / `-` | `+108.94` / `+74.85` / `-71.62` |
| Layer 13 Loop-2 logit-gap share of $d_{2027}$ (Q / K / V / MLP) | `17% / 11% / 19% / 6%` | `18.9% / 11.9% / 21.0% / 6.8%` |
| Layer 13 Loop-2 Top-5 dims (`2027, 2110, 924, 2117, 378`) share | `60% / 32% / 62% / 30%` | `59.3% / 27.7% / 60.7% / 30.7%` |

Two descriptive facts immediately constrain the routing hypothesis: (i) Layer 13 Q and V logit gaps are heavily saturated ($s_3 - s_2 = +12.98$ and $+13.46$, so removing 19% still leaves $\sigma(+10.5) = 0.99997$); (ii) Block 2 also carries large positive $d_{2027}$ (`+21.41` in L1, `+25.16` in L2), shrinking the Loop-3 Block-3 vs Block-2 difference to `+4.63`.

---

## 2. Causal Role of $d_{2027}$: Implicit Bias for `MessageGate`

### 2.1 Path-Patching: Routing Keys vs. `MessageGate` vs. Linear Stream

We decomposed $\hat{\mathbf{v}}_3^{[t]}$ along its three downstream paths: **Keys-Only** (affecting only $\beta_j$), **Gate-Only** (affecting only $\mathbf{z} \to (\boldsymbol{\kappa}, \boldsymbol{\gamma})$), and **Stream-Only** (affecting only the additive vector $\mathbf{m}$ in $\boldsymbol{\gamma} \odot \mathbf{m}$). We also stratified all 2,865 tokens by loop gain ($\text{NLL}_{T=1} - \text{NLL}_{T=3}$) and evaluated on the **Top-10% hardest loop-dependent tokens** (mean loop gain `+3.607` nats).

![Steering Sweep and Path-Patching Decomposition](results/figures/fig1_steering_and_path_patching.png)

| Intervention (Loops 1 & 2, post-RMSNorm unless noted) | $\Delta\text{NLL}$ (All) | KL (All) | Top-1 Agree | $\Delta\text{NLL}$ (Top-10% Hard) | Mean $\beta_3$ (L2) | L13 Q $\beta_3$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Mean-ablate $d_{2027}$ | `+0.0011` | `0.0006` | `99.2%` | — | `0.850` | `1.000` |
| Zero Layer-18 write to $d_{2027}$ | `-0.0003` | `0.0033` | `98.1%` | — | `0.827` | `1.000` |
| Zero $d_{2027}$ in $\hat{\mathbf{v}}_3$ | `+0.0139` | `0.0192` | `96.0%` | `+0.0447` | `0.770` | `0.995` |
| Flip $d_{2027}$ (`-1×`) in $\hat{\mathbf{v}}_3$ — **Full** | `+0.1532` | `0.1587` | `87.1%` | — | `0.597` | `0.226` |
| Flip $d_{2027}$ in $\hat{\mathbf{v}}_3$ — **Keys-Only** | `+0.0277` | `0.0265` | `94.7%` | `+0.1582` | `0.597` | `0.226` |
| Flip $d_{2027}$ in $\hat{\mathbf{v}}_3$ — **Stream-Only** | `+0.0159` | `0.0312` | `94.4%` | — | `0.850` | `1.000` |
| Flip $d_{2027}$ in $\hat{\mathbf{v}}_3$ — **Gate-Only** | **`+0.2786`** | **`0.2885`** | **`82.3%`** | **`+1.4309`** | `0.850` | `1.000` |
| Flip $d_{2027}$ in **both** $\hat{\mathbf{v}}_2, \hat{\mathbf{v}}_3$ — **Keys-Only** | `+0.0003` | `0.0023` | `98.7%` | — | `0.800` | `1.000` |
| Flip $d_{2027}$ in **both** $\hat{\mathbf{v}}_2, \hat{\mathbf{v}}_3$ — **Gate-Only** | **`+0.5154`** | **`0.5124`** | **`75.5%`** | — | `0.850` | `1.000` |
| Control: random $d_{205}$ (+32.4) — Gate-Only / Stream-Only | `+0.0181` / `+0.3720` | `0.0271` / `0.3432` | `95.1%` / `81.2%` | — | `0.850` | `1.000` |
| Upper bound: force $\beta_3 \leftarrow 0$ (all 48 readers) | `+0.8037` | `0.7898` | `68.3%` | `+3.0756` | `0.000` | `0.000` |

**Findings:**
- **Gate-Only dominates Keys-Only by `10×` (B3) to `>1,500×` (B2+B3)**, and by **`9.0×`** (`12.6×` in KL) on the Top-10% hardest loop-dependent tokens. `Full Flip` (`+0.153`) is smaller than `Gate-Only Flip` (`+0.279`) because lowering $\beta_3$ (`0.85 → 0.60`) dilutes flipped Block 3 (`-32.4`) with unflipped Block 2 (`+21.4`) before the message enters `MessageGate`. Sign-flipping preserves `RMSNorm(m)` identically since $(-x)^2 = x^2$.
- **Double dissociation with a magnitude-matched control:** Flipping $d_{2027}$ breaks `Gate-Only` (`+0.279`) but not `Stream-Only` (`+0.016`); injecting `+32.4` on random $d_{205}$ breaks `Stream-Only` (`+0.372`) but not `Gate-Only` (`+0.018`).
- **Weight-space confirmation:** In `mlp_message_gate.down_proj[:, 2304:]`, column `2027` is **Rank #1 / 2,304** across Layers 10, 11, 12, 14, and 15 (`2.7×–4.4×` median column norm), Rank #2 at Layer 16, #3 at Layer 9, and #5 at Layer 13. Flipping $d_{2027}$ in `Values-Only` shifts the cross-loop gain $\boldsymbol{\gamma}$ by mean $|\Delta\gamma| = 0.498$ across all 12 layers, peaking at **`|Δγ| = 1.387` at Layer 13 MLP** (sign-inverting the incoming message). On the `x`-half (`down_proj[:, :2304]`), coordinate **`d_793`** plays the analogous Rank #1 role (`3.5×–5.3×` median across Layers 8–15).

![MessageGate Weights and Causal Gate Shifts](results/figures/fig2_message_gate_mechanism.png)

### 2.2 Implicit Bias Proof, RMSNorm Compensation, and Dynamic Gate Subspace

All three projections in `Inkling2LoopMessageGate` (`down_proj`, `forget_gate_proj`, `message_gate_proj`) have `bias=False`, and their inputs pass through `RMSNorm`. As in Sun et al. (2024), the model synthesizes constant bias terms by keeping outlier coordinates near-constant across tokens (`mean-ablation KL = 0.0006`). Unlike BOS attention sinks, $\hat{v}_{3,2027}^{[1]}$ is *smaller* at BOS (`23.73`) than across non-BOS tokens (`32.40 ± 1.41`; BOS-only flip = `+0.0072` vs non-BOS flip = `+0.4724`).

![Implicit-Bias Rescue and High-Loop-Gain Stratification](results/figures/fig5_implicit_bias_rescue.png)

| `MessageGate` Counterfactual (all 12 core layers × 4 heads) | $\Delta\text{NLL}$ | KL | Top-1 Agree | Free-Form Reasoning (6 Direct + 2 Thinking CoT) |
| :--- | :---: | :---: | :---: | :--- |
| Cut all cross-loop messages ($\kappa \leftarrow 1, \gamma \leftarrow 0$) | `+0.6775` | `0.6770` | `72.5%` | — |
| Freeze all gates $(\kappa, \gamma)$ to dataset mean (`r=0`) | `+0.0245` | `0.0207` | `95.2%` | Breaks direct math (`$34.20`) & state tracking (`A=13,B=2,C=13`) |
| Zero $d_{2027}$ in `MessageGate` — free RMS / **frozen RMS** | `+0.0206` / **`+0.0577`** | — | — | `2.8×` larger when RMSNorm cannot rescale remaining 9 outliers |
| Zero Top-10 in `MessageGate` — free RMS / **frozen RMS** | `+0.2139` / **`+0.5693`** | `0.5700` | `74.8%` | `2.7×` larger under frozen RMS |
| Flip $d_{2027}$ in `MessageGate` (no rescue) | `+0.5154` | `0.5124` | `75.5%` | Collapses logic (`A,B,C...Z,A,B`), code (`10`), state tracking |
| **Flip $d_{2027}$ + constant bias rescue** ($+2\,\bar{m}_{2027}$) | **`+0.0030`** | **`0.0017`** | **`98.7%`** | **99.7% of KL recovered** |
| Flip Top-10 in `MessageGate` (no rescue) | `+1.5988` | `1.5643` | `53.5%` | Collapses **8/8** tasks (direct + `Thinking=1` CoT) |
| **Flip Top-10 + constant bias rescue** ($+2\,\bar{m}_{\text{top10}}$) | **`+0.0017`** | **`0.0030`** | **`97.9%`** | **99.8% of KL recovered; 8/8 restored verbatim** |

- **Why zero-ablation looked mild:** Zeroing $d_{2027}$ shrinks `RMS(m)`, which automatically scales the remaining 9 bias outliers up by `+36%`, partially compensating for the missing bias (`2.8×` higher loss when `RMS(m)` is held fixed).
- **Static vs. dynamic separation inside `MessageGate`:** The Top-10 outliers supply `71%–103%` of the mean projection norm $\|\bar{\mathbf{z}}_m\|$ (purely static), while token-dependent gating in the remaining coordinates occupies a low-rank subspace: projecting $\mathbf{z} - \bar{\mathbf{z}} \in \mathbb{R}^{64}$ onto its top-$r$ principal components drops Top-10% hard-token $\Delta\text{NLL}$ from `+0.2137` (`r=0`) → `+0.1030` (`r=1`) → `+0.0416` (`r=2`) → **`+0.0159` (`r=4`, 92.6% recovered)** → `+0.0079` (`r=16`), with `r=8` restoring direct math (`$33.30`) and logic derivations (Fig 10A).

---

## 3. Direct Audit of Goodfire's Cross-Loop Reading Analyses (Figs 4, 6, 8 & Self-Attention)

We replayed Goodfire's exact metrics from *"Reading from $d_{2027}$ in later loops"* ([exp6_loop_clock_and_routing_curve.json](results/exp6_loop_clock_and_routing_curve.json), [exp13_goodfire_reading_audit.json](results/exp13_goodfire_reading_audit.json)).

![Direct Audit of Goodfire Figures 4, 6, and Later-Loop Sequence Attention](results/figures/fig12_goodfire_reading_audit.png)

1. **Cross-loop routing ($\beta_3$) is densely distributed:** Ranking all 2,304 coordinates by global mean logit-gap contribution across all 48 readers (`total mean gap = +2.990`; $d_{2027}$ accounts for `10.1%`), **zeroing the top 1,000 coordinates** in Keys-Only still leaves `mean β₃ = 0.471` and costs only `ΔNLL = +0.0760` (`Top-1 = 91.2%`). Even flipping the top 1,000 coordinates in Keys-Only yields `+0.4930` (`β₃ = 0.151`), below the `+0.8037` direct $\beta_3=0$ override (Fig 6B).
2. **Replay of Goodfire's Fig 4 ($s_w$) and Fig 8 ($\beta_3$):**
   - Clean Loop-2 mean information shares across all 48 readers are `s_curr = +0.633`, `s_prev_B2 = +0.057`, `s_prev_B3 = +0.310` (total previous-loop share `0.367`).
   - `zero_L18_write` (Goodfire's Fig 7 writer) barely changes Fig 4 (`+0.649 / +0.059 / +0.292`) or Fig 8 (`L13 Q β₃ = 1.000`, `L7 Q β₃ = 0.780` vs `0.804`, `ΔNLL = -0.0013`).
   - `keys_only_flip` lowers `mean β₃` (`0.850 → 0.597`, `L13 Q: 1.000 → 0.226`), substituting Block 2 (`+0.057 → +0.149`) for Block 3 (`+0.310 → +0.216`) while keeping total previous-loop share unchanged (`0.365`, `ΔNLL = +0.0259`).
   - **Sign-blindness of Fig 4's share metric:** Under `gate_only_flip` (`+0.2758`) and `b2b3_gate_flip` (`+0.5143`), Goodfire's metric $s_{\text{prev,B3}} = (\mathbf{c}_{\text{B3}} \cdot \mathbf{x}') / \|\mathbf{x}'\|^2$ remains positive (`+0.275`) even when $\boldsymbol{\gamma}$ flips sign (`|Δγ| = 1.39`), because $(\boldsymbol{\gamma}\odot\mathbf{m})\cdot(\boldsymbol{\gamma}\odot\mathbf{m}) = \|\boldsymbol{\gamma}\odot\mathbf{m}\|^2 > 0$ regardless of the sign of $\boldsymbol{\gamma}$. Adding the static bias rescue restores Fig 4 to `+0.635 / +0.057 / +0.308` (`ΔNLL = +0.0024`).
3. **Audit and ablation of Goodfire's Fig 6 writer–reader pairs:** Scanning all 3.5M MoE down-projection columns against all 48 cross-loop query vectors at $|\cos| > 0.30$ yields `259` pairs, of which `253 / 259` (`97.7%`) lie in Layer 18 (`64` unique neurons). For Layer 18 → Layer 13, **80% of pairs (`15 → 3`) disappear when coordinate $d_{2027}$ is removed** (`15 → 2` without Top-5). **Causally ablating all 64 Layer-18 neurons** in Loops 1–2 (or Loops 1–3) yields `ΔNLL = +0.0017`, `KL = 0.0011`, `Top-1 = 99.16%`, and `L13 Q β₃ = 1.0000` (unchanged).
4. **Later-loop token-to-token self-attention and within-loop depth attention ($\alpha$):** Measuring Total Variation (`TV`) and entropy change (`ΔH`) across Loops 2 & 3 (`Layers 7, 12, 13, 18`):
   - `zero_d2027`: `Seq-Attn TV = 0.115`, `ΔH = +0.027 nats`, `Depth-α TV = 0.022`
   - `keys_only_flip`: `Seq-Attn TV = 0.128`, `ΔH = +0.053 nats`, `Depth-α TV = 0.042`
   - **`gate_only_flip` (with $\beta_3$ held clean):** **`Seq-Attn TV = 0.307` (`2.4×` larger; `0.400` at Layer 12, `0.315` at Layer 13), `ΔH = +0.269 nats` (`5.1×` larger), `Depth-α TV = 0.066` (`1.6×` larger)**.

---

## 4. Layer 18's Loop-3 Sign Flip, MoE Loop Specialization, and Fixed vs. Variable Depth

### 4.1 Loop-3 "Cleanup" Is Inert for Block 4 and Driven by `mlp_sconv[2027]`

![Hidden sconv Amplifier and RMSNorm Compensation](results/figures/fig8_sconv_and_rmsnorm.png)

- **Block 4 (Coda) does not require $d_{2027}$ to be removed:** Zeroing Layer 18's `-71.6` write in Loop 3 gives `ΔNLL = -0.0003` (`KL = 0.0004`, `Top-1 = 99.5%`). Pasting Loop 1's `+32.4` value into Loop 3's $\mathbf{v}_3^{[3]}$ entering Block 4 gives `ΔNLL = +0.0011` (`KL = 0.0053`, raw) or `+0.0079` (`KL = 0.0037`, post-RMSNorm) and leaves all 6 free-form generations unchanged. Inside Block 4, Layers 19–20 attenuate `mlp_sconv[2027]` to ranks `#2303–#2304 / 2304` (`0.07×` median), and Block-4 depth-attention queries rank $d_{2027}$ at `#852–#1571`.
- **No dedicated eraser head or expert in Layer 18:** Decomposing all 24 attention heads and 128 MoE experts in Layer 18 *before* `sconv` shows modest summed writes: attention `+0.60 / +1.10 / -1.22` (max head `-0.51`) and MoE `+22.5 / +11.2 / -9.6` (max expert `-0.36`/tok). The `+108.9 / +74.9 / -71.6` spike is produced by **`layers.17.mlp_sconv.weight[2027] = 7.03` (`72.5×` median, Rank #1)** and `attn_sconv.weight[2027] = 44.25` (`3.34×` median, Rank #1).
- **What triggers the Loop-3 sign flip:** Patching Loop-1 vs Loop-2 cross-loop messages shows loop phase is distributed across `~100–250` dimensions (Fig 6A). Scaling Loop-1 message amplitude (`λ = 0..2.5`) never flips Layer 18 negative (`+57..+85`); interpolating along the state difference `(1-α)·m_L1 + α·m_L2` crosses a sharp threshold between `α = 0.50 (+33.9)` and `α = 0.75 (-55.2)` (Fig 10B).

### 4.2 MoE Loop Specialization and the Period-3 Cycle vs. `TML-d24-varloop-research`

![MoE Loop Specialization and 6x6 Router Matrices](results/figures/fig11_moe_loop_specialization.png)

Analyzing all `1,536` core MoE experts (`12` layers × `128` experts) across Loops 1–6 ([exp12_moe_loop_fixed.json](results/exp12_moe_loop_fixed.json), [exp12_moe_loop_varloop.json](results/exp12_moe_loop_varloop.json)):

- **Shared early core, Loop-3-specialized Layer 18:** In `Inkling-2-Mini`, Layers 7–14 are shared across loops (`60%–71%` per-token top-8 reuse; `NMI = 0.008–0.031`). Specialization rises through Layers 15–17 (`4 → 8 → 15` specialists) and peaks at **Layer 18, where `62 / 128` (`48.4%`) experts are Loop-3 specialists** (`≥70%` routing purity; `NMI = 0.467`; `L1↔L3` top-8 overlap drops to `20%`). Freezing Loops 2–3 to Loop 1's exact MoE routing (`freeze_all_to_L1_routing`) costs `ΔNLL = +0.1184` (`17.5%` of total `+0.6775` loop gain; `82.5%` survives via shared iterative refinement), and swapping Loop-2/Loop-3 routing halves Layer 18's `-71.62` write to `-36.35`.
- **Period-3 limit cycle under unrolling ($T = 1\dots9$):** Unrolling `Inkling-2-Mini` beyond $T=3$ produces a period-3 cycle rather than monotonic improvement or divergence:
  - `T = 1, 2, 3`: NLL `1.5516 → 1.2995 → 0.8741` (`L13 Q β₃: —, 1.000, 1.000`)
  - `T = 4, 5, 6`: NLL `1.2100 → 1.1123 → 0.9426` (`L13 Q β₃: 0.201, 1.000, 0.996`)
  - `T = 7, 8, 9`: NLL `1.1896 → 1.1010 → 0.9615` (`L13 Q β₃: 0.432, 1.000, 0.995`)
  - In the `6×6` MoE router cosine matrix, Loop 4 aligns with Loop 1 (`0.895`), Loop 5 with Loop 2 (`0.955`), and Loop 6 with Loop 3 (`0.983`). Damped Jacobi (`α=0.5` + $d_{2027}$ clamp) eliminates `88%` of the $T=4$ degradation (`1.2100 → 0.9143`, `β₃ = 0.9998`).

| Property | `Inkling-2-Mini` (Fixed $T=3$) | `TML-d24-varloop-research` ($T=1\dots5$) |
| :--- | :---: | :---: |
| Weight lineage (layer cosine) | Base reference | `cos = 0.80–0.999` (shared pretrained checkpoint) |
| Loop gain $\text{NLL}_{T=1} - \text{NLL}_{T=3}$ (20 passages) | `+0.6775` (`1.5516 → 0.8741`) | `+0.0618` (`0.9078 → 0.8460`; front-loaded into Pass 1) |
| $d_{2027}$ in $\hat{\mathbf{v}}_3^{[1]}$ (% sq-norm) | `+32.40` (`45.64%`, Rank #1) | `+4.70` (`1.23%`, Rank #9; steady across L1–L5) |
| #1 outlier across Loops 1–5 | `d_2027`: `[+32.0, +29.4, -5.9, +27.9, +27.5]` | `d_924` (`16.0%`): `[+19.0, +19.1, +19.2, +19.2, +19.3]` |
| Layer-18 Loop-3 specialist experts | `62 / 128` (`NMI = 0.467`) | `2 / 128` (`NMI = 0.078`; `1,493/1,536` core experts shared) |
| Unrolled $T=3\dots6$ router dynamics | Period-3 cycle (`cos(L6, L3) = 0.983`) | Fixed-point attractor (`cos = 0.994–0.999` for L3–L6) |
| Top-10 `MessageGate` static-bias rescue | `+1.5988 → +0.0017` (`99.8%` KL rescued) | `+0.1412 → +0.0071` (`92.5%` KL rescued) |

*Caveat:* Although `Varloop` shares the same pretrained base and outlier pool, variable-depth training front-loaded most capability into Pass 1 (`11×` smaller loop gain than `Inkling-2-Mini`), so its smaller per-outlier causal effect partly reflects lower loop dependence as well as distributed bias allocation.

![Fixed-Depth Inkling-2-Mini vs Variable-Loop TML-d24-varloop-research](results/figures/fig7_varloop_vs_fixed.png)

---

## 5. Practical Application: Ultra-Low-Precision Cross-Loop Quantization (4-Bit to Sub-1-Bit)

Under per-token low-bit quantization of cross-loop states $(\mathbf{v}_2, \mathbf{v}_3)$, $d_{2027} = +32.4$ and the remaining Top-10 outliers inflate dynamic range (`kurtosis 512 → 5–6`), crushing non-outlier precision at 3–4 bits and making 2-bit / 1-bit representation of both `+32.4` and `O(1)` coordinates impossible. We compare two zero-training methods, calibrated strictly on `prompts.py` with zero overlap with evaluation benchmarks:
1. **`fold_top10_zero`** (permanent channel deletion): zero the Top-10 channels before quantization and fold their mean contribution into explicit `MessageGate.down_proj` and routing biases (with closed-form `RMSNorm` rescaling).
2. **`center_top10`** (mean-centered folding): subtract a static 10-float channel mean $\boldsymbol{\mu}_{\mathcal{O}}$ from RMS-normalized $(\hat{\mathbf{v}}_2, \hat{\mathbf{v}}_3)$ before quantization, quantize the outlier-free residual, and restore $\boldsymbol{\mu}_{\mathcal{O}}$ (zero BF16 capability tax, `KL = 0.0003`, 20 static floats total).

We evaluate on **200 held-out multiple-choice questions** (`100` MMLU-Pro 10-option, `60` MMLU-STEM/Logic, `40` ARC-Challenge) and **50 held-out free-form generative math problems** (`30` MATH-500 balanced across Levels 1–5 graded via SymPy equivalence; `20` GSM8K; `Thinking effort level: 0.0`). At `T=1` (no looping), accuracy collapses to random chance (`17.1%` MC Macro; `0.0%` MATH-500 and GSM8K), confirming all evaluated capability depends directly on cross-loop state transfer.

![Ultra-Low-Precision Capability Benchmark](results/figures/fig13_ultra_low_bit_capability.png)

### 5.1 Held-Out Capability Matrix (Cross-Loop State Quantization, 16-Bit → 0-Bit)

| Precision (Cross-Loop States) | Variant | NLL | MMLU-Pro (100) | MMLU-STEM (60) | ARC-C (40) | **MC Macro** | **MATH-500 (30)** | **GSM8K (20)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T=1` (no loop) | `orig` | `1.5516` | `8.0%` | `23.3%` | `20.0%` | `17.1%` | `0.0%` | `0.0%` |
| **BF16 (16-bit)** | `orig` | `0.8741` | `41.0%` | `71.7%` | `90.0%` | `67.6%` | `33.3%` | `60.0%` |
| **BF16 (16-bit)** | `fold_d2027_zero` | `0.8741` | `47.0%` | `70.0%` | `90.0%` | `69.0%` | — | — |
| **BF16 (16-bit)** | `fold_top10_zero` | `0.9155` | `43.0%` | `61.7%` | `90.0%` | `64.9%` | `33.3%` | `85.0%`\* |
| **BF16 (16-bit)** | `center_top10` | `0.8742` | `43.0%` | `71.7%` | `90.0%` | `68.2%` | `33.3%` | `55.0%` |
| **FP4 group-16** | `orig` / `center_top10` | `0.876` / `0.876` | `41.0%` / `40.0%` | `75.0%` / `76.7%` | `90.0%` / `90.0%` | `68.7%` / `68.9%` | `33.3%` / — | `65.0%` / — |
| **FP4 per-token** | `orig` | `1.0581` | `18.0%` | `45.0%` | `70.0%` | `44.3%` | `10.0%` | `35.0%` |
| **FP4 per-token** | `fold_top10_zero` | `0.9162` | `43.0%` | `68.3%` | `85.0%` | `65.4%` | `36.7%` | `80.0%`\* |
| **FP4 per-token** | `center_top10` | `0.8773` | `42.0%` | `70.0%` | `90.0%` | **`67.3%`** | `30.0%` | `65.0%` |
| **INT4 per-token** | `orig` / `center_top10` | `1.252` / `0.882` | `11.0%` / `46.0%` | `23.3%` / `75.0%` | `35.0%` / `95.0%` | `23.1%` / **`72.0%`** | — | — |
| **INT3 per-token** | `orig` / `center_top10` | `1.494` / `0.921` | `8.0%` / `33.0%` | `23.3%` / `61.7%` | `20.0%` / `87.5%` | `17.1%` / **`60.7%`** | — | — |
| **2-bit Lloyd (tok)** | `orig` | `1.0646` | `18.0%` | `45.0%` | `55.0%` | `39.3%` | `26.7%` | `55.0%` |
| **2-bit Lloyd (tok)** | `fold_top10_zero` | `0.9357` | `39.0%` | `61.7%` | `85.0%` | `61.9%` | `30.0%` | `90.0%`\* |
| **2-bit Lloyd (tok)** | `center_top10` | `0.8888` | `41.0%` | `73.3%` | `95.0%` | **`69.8%`** | `30.0%` | `45.0%` |
| **2-bit Lloyd (g16)** | `orig` / `center_top10` | `0.939` / `0.885` | `31.0%` / `45.0%` | `55.0%` / `73.3%` | `85.0%` / `95.0%` | `57.0%` / **`71.1%`** | — | — |
| **1.58-bit Ternary** | `orig` / `center_top10` | `1.172` / `0.894` | `13.0%` / `39.0%` | `35.0%` / `68.3%` | `40.0%` / `90.0%` | `29.3%` / **`65.8%`** | — | — |
| **1-bit Sign (tok)** | `orig` | `1.2424` | `8.0%` | `23.3%` | `20.0%` | `17.1%` | `10.0%` | `5.0%` |
| **1-bit Sign (tok)** | `fold_top10_zero` | `0.9672` | `25.0%` | `51.7%` | `70.0%` | `48.9%` | `26.7%` | `40.0%` |
| **1-bit Sign (tok)** | `center_top10` | `0.9126` | `34.0%` | `68.3%` | `85.0%` | **`62.4%`** | `20.0%` | `45.0%` |
| **1-bit Sign (g16)** | `orig` / `center_top10` | `1.190` / `0.910` | `10.0%` / `33.0%` | `25.0%` / `65.0%` | `22.5%` / `87.5%` | `19.2%` / **`61.8%`** | — | — |
| **Sparse 1b (25%, 1.06b)** | `orig` / `center_top10` | `1.155` / `0.894` | `12.0%` / `38.0%` | `33.3%` / `66.7%` | `35.0%` / `92.5%` | `26.8%` / **`65.7%`** | — / **`30.0%`** | — / **`65.0%`** |
| **Sparse 1b (10%, 0.57b)** | `orig` / `center_top10` | `1.223` / `0.941` | `9.0%` / `35.0%` | `25.0%` / `53.3%` | `27.5%` / `92.5%` | `20.5%` / **`60.3%`** | — | — |
| **Sparse 1b (5%, 0.34b)** | `orig` / `center_top10` | `1.253` / `1.022` | `8.0%` / `19.0%` | `25.0%` / `38.3%` | `20.0%` / `70.0%` | `17.7%` / `42.4%` | — | — |
| **Sparse 1b (2%, 0.16b)** | `orig` / `center_top10` | `1.287` / `1.165` | `8.0%` / `11.0%` | `23.3%` / `23.3%` | `20.0%` / `25.0%` | `17.1%` / `19.8%` | — | — |
| **0-bit Control** | `orig` / `center_top10` | `1.552` / `1.491` | `9.0%` / `8.0%` | `21.7%` / `23.3%` | `20.0%` / `20.0%` | `16.9%` / `17.1%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` |

*\*Note on GSM8K (`max_new_tokens=160`): `fold_top10_zero` produces slightly terser solutions that fit under the 160-token cap more often than `orig` (`85%` vs `60%` in BF16). On `MATH-500` (`33.3%` across all BF16 variants) and single-token MC (`MMLU-Pro`, `MMLU-STEM`, `ARC-C`), there is no generation-length confound.*

### 5.2 Key Qualifications and Joint `(x + m)` Extension

1. **Group-size 16 (`FP4-g16`) vs. sub-3-bit precision:** Fine-grained Blackwell `group_size=16` already isolates outliers at 4-bit (`orig__fp4_g16` achieves `68.7%` MC Macro and `33.3%` MATH-500). However, at **2-bit and 1-bit**, even `group_size=16` fails on the unmodified model (`57.0%` at `2-bit g16`; `19.2%` at `1-bit g16`) because a 16-element block cannot simultaneously represent `+32.4` and `O(1)` values with 2–4 levels; `center_top10` restores **`71.1%` at `2-bit g16`** and **`61.8%` at `1-bit g16`**.
2. **`0-bit` control rules out static-bias coasting:** Keeping only the 10 static means (`center_top10__zero_0b`) collapses to `17.1%` MC Macro and `0.0%` MATH-500 / GSM8K — identical to `T=1`. Thus the `+45.3 pp` MC gain at 1-bit (`62.4%`) and `44.0%` combined generative math at sparse 1-bit (`1.06` bits/elem) reflect genuine token-specific cross-loop information. The true sub-1-bit physical cliff occurs between `0.57` bits/elem (`60.3%` Macro, 90% zeroed) and `0.16` bits/elem (`19.8%` Macro, 98% zeroed).
3. **Joint `(x + m)` `MessageGate` quantization:** Quantizing *both* inputs to `MessageGate` (`x` and `m`, where `x` shares 8 of the same Top-10 outlier indices, led by `d_2027 = +23.62`, `d_378 = +14.49`, `d_2230 = -12.99`) shows the same pattern ([exp14c_sub1bit_and_xgate.json](results/exp14c_sub1bit_and_xgate.json)):
   - `FP4 per-token (x + m)`: `orig = 35.9%` (`NLL = 1.103`) → `center_top10_xm = 67.3%` (`NLL = 0.874`, `+31.4 pp`)
   - `2-bit Lloyd (x + m)`: `orig = 53.5%` (`NLL = 0.985`) → `center_top10_xm = 69.9%` (`NLL = 0.897`, `+16.4 pp`)
   - `1-bit Sign (x + m)`: `orig = 19.9%` (`NLL = 1.095`) → `center_top10_xm = 54.5%` (`NLL = 0.939`, `+34.6 pp`)

### 5.3 Full-Model Quantization Audit (48-Layer KV Cache, All 24-Layer Activations, and 25.1B Weights)

To separate cross-loop compressibility from full-network serving limits, we audited outlier kurtosis across all 24 layers and benchmarked (i) the **48-layer KV cache** (`k_proj` / `v_proj` across 24 layers × 3 loops), (ii) **all 24-layer activations simultaneously** (`attn_ln`, `KV`, `o_in`, `mlp_ln`, `v2/v3`, `MessageGate x`), and (iii) **25.08B attention + MoE weights** jointly with all activations ([exp15a_full_act_and_kv.json](results/exp15a_full_act_and_kv.json), [exp15b_full_weights_and_wa.json](results/exp15b_full_weights_and_wa.json)).

- **Outlier geometry across all 24 layers:** MoE inputs (`post_attention_layernorm`) are already nearly Gaussian (`mean_kurt = 3.6`, `max = 6.4`) because their learned per-channel scale suppresses $d_{2027}$, whereas attention Q/K/V inputs (`mean_kurt = 21.5 → 8.1` centered, `max = 83.5` at L23), KV cache (`K: 13.1 → 6.4`, `V: 15.5 → 6.7`), and `o_proj` inputs (`32.7 → 19.8`, retaining token-varying outliers) carry significant kurtosis.

![Full-Model Quantization Audit: KV-48L, All-24L Activations, and Full W+A+KV](results/figures/fig14_full_model_quantization.png)

| Scope & Configuration (200 Held-Out MC Questions) | NLL (`orig` / `center`) | MC Macro (`orig` / `center`) | Takeaway |
| :--- | :---: | :---: | :--- |
| **KV-48L:** `NVFP4 (g=16)` / `FP4 (tok)` | `0.869` / `0.876` · `0.887` / `0.877` | `66.8%` / `69.1%` · `69.3%` / `66.3%` | 4-bit FP4 KV cache is already lossless |
| **KV-48L:** `INT4 (tok)` / `INT3 (tok)` | `0.911` / `0.883` · `2.342` / `0.999` | `58.8%` / **`67.4%`** · `17.9%` / **`58.9%`** | Centering rescues per-token INT4 (`+8.6 pp`) & INT3 (`+41.0 pp`) KV |
| **KV-48L:** `2-bit (g=16)` / `1-bit (tok)` | `0.945` / `0.932` · `1.395` / `1.376` | `63.6%` / `61.8%` · `25.4%` / `26.8%` | 2-bit g16 KV holds `63.6%` (8× smaller); 1-bit KV breaks |
| **ALL-ACT (24L):** `NVFP4 (g=16)` | `0.879` / `0.880` | `68.4%` / `66.9%` | Group-16 NVFP4 is lossless across all 24 layers |
| **ALL-ACT (24L):** `FP4 (tok)` / `INT4 (tok)` | `1.681` / `0.947` · `4.825` / `1.100` | `22.1%` / **`67.8%`** · `19.7%` / **`49.9%`** | Centering rescues full-model per-token FP4 (`+45.7 pp`, matches BF16) |
| **ALL-ACT (24L):** `INT3 (g=16)` / `2-bit (g=16)` | `0.993` / `0.960` · `2.554` / `1.359` | `61.2%` / `58.7%` · `18.1%` / `22.3%` | **Hard floor:** `≤2-bit` all-activations fails across 48 layer visits |
| **Full W+A+KV:** `W4(g16) A4(g16)` | `0.895` / `0.893` | **`67.0%`** / `66.7%` | End-to-end Blackwell NVFP4 (`25.1B` W + all A + KV) is lossless |
| **Full W+A+KV:** `W4(g16) A4(tok)` | `1.760` / `0.956` | `17.9%` / **`61.9%`** | Centering rescues per-token W4A4 by `+44.0 pp` |
| **Full W+A+KV:** `W3(g16) A16` / `W3(g16) A4(g16)` | `0.945` / — · `0.962` / `0.956` | `65.2%` · `62.2%` / **`63.1%`** | 3-bit weights + 4-bit activations loses only `-4.5 pp` |
| **Full W+A+KV:** `W4(g16) A3(g16)` / `W4(g16) A2(g16)` | `1.017` / `0.978` · `2.753` / `1.412` | `58.1%` / `57.3%` · `18.2%` / `25.0%` | Full W4A3 holds `58%`; W4A2 breaks despite `-1.34` nat NLL drop |
| **Weights Only:** `W3(g128)` / `W2(g16)` (RTN) | `1.009` / `1.259` | `50.6%` / `35.5%` | Naive RTN weight floor sits at 3-bit (`g=16`) |

---

## 6. Reproducibility & Artifacts

- **Harness & Prompts:** [inkling_harness.py](inkling_harness.py) · [prompts.py](prompts.py)

| Section | Scripts | Results JSON | Figures |
| :--- | :--- | :--- | :--- |
| §1 Replication | [exp1_replicate_and_verify.py](exp1_replicate_and_verify.py) | [exp1_replication.json](results/exp1_replication.json) | — |
| §2 Path-Patching & Implicit Bias | [exp2_causal_suite.py](exp2_causal_suite.py) · [exp3_fast_generations.py](exp3_fast_generations.py) · [exp4_deep_mechanisms.py](exp4_deep_mechanisms.py) · [exp5_implicit_bias_and_loop_gain.py](exp5_implicit_bias_and_loop_gain.py) · [exp8_adversarial_dissection.py](exp8_adversarial_dissection.py) · [exp11_dynamic_gate_svd_and_oscillator.py](exp11_dynamic_gate_svd_and_oscillator.py) | [exp2_causal_suite.json](results/exp2_causal_suite.json) · [exp3_weights.json](results/exp3_weights.json) · [exp3_generations.json](results/exp3_generations.json) · [exp4_deep_mechanisms.json](results/exp4_deep_mechanisms.json) · [exp5_implicit_bias_and_loop_gain.json](results/exp5_implicit_bias_and_loop_gain.json) · [exp8_adversarial_dissection.json](results/exp8_adversarial_dissection.json) · [exp11_dynamic_svd_and_oscillator.json](results/exp11_dynamic_svd_and_oscillator.json) | [fig1](results/figures/fig1_steering_and_path_patching.png) · [fig2](results/figures/fig2_message_gate_mechanism.png) · [fig4](results/figures/fig4_multi_outlier_redundancy.png) · [fig5](results/figures/fig5_implicit_bias_rescue.png) · [fig10](results/figures/fig10_dynamic_svd_and_oscillator.png) |
| §3 Goodfire Figs 4/6/8 & Routing | [exp6_loop_clock_and_routing_curve.py](exp6_loop_clock_and_routing_curve.py) · [exp13_goodfire_reading_d2027_audit.py](exp13_goodfire_reading_d2027_audit.py) | [exp6_loop_clock_and_routing_curve.json](results/exp6_loop_clock_and_routing_curve.json) · [exp13_goodfire_reading_audit.json](results/exp13_goodfire_reading_audit.json) | [fig6](results/figures/fig6_loop_clock_and_routing_curve.png) · [fig12](results/figures/fig12_goodfire_reading_audit.png) |
| §4 Loop-3, MoE, & Varloop | [exp7_varloop_comparison.py](exp7_varloop_comparison.py) · [exp9_varloop_stress_test.py](exp9_varloop_stress_test.py) · [exp12_moe_loop_specialization.py](exp12_moe_loop_specialization.py) | [exp7_varloop_comparison.json](results/exp7_varloop_comparison.json) · [exp9_varloop_stress_test.json](results/exp9_varloop_stress_test.json) · [exp12_moe_loop_fixed.json](results/exp12_moe_loop_fixed.json) · [exp12_moe_loop_varloop.json](results/exp12_moe_loop_varloop.json) | [fig3](results/figures/fig3_loop3_cleanup_and_extra_loops.png) · [fig7](results/figures/fig7_varloop_vs_fixed.png) · [fig8](results/figures/fig8_sconv_and_rmsnorm.png) · [fig11](results/figures/fig11_moe_loop_specialization.png) |
| §5 Ultra-Low-Bit & Full Quant | [exp10_outlier_surgery_and_T456_unlock.py](exp10_outlier_surgery_and_T456_unlock.py) · [quant_folding.py](quant_folding.py) · [full_quant_utils.py](full_quant_utils.py) · [exp14a_mc_ultra_low_bit.py](exp14a_mc_ultra_low_bit.py) · [exp14b_generative_math_eval.py](exp14b_generative_math_eval.py) · [exp14c_extreme_sub1bit_and_xgate.py](exp14c_extreme_sub1bit_and_xgate.py) · [exp15a_full_activations_and_kv.py](exp15a_full_activations_and_kv.py) · [exp15b_full_weights_and_w_a.py](exp15b_full_weights_and_w_a.py) | [exp10_outlier_surgery_and_T456.json](results/exp10_outlier_surgery_and_T456.json) · [exp14a_mc_ultra_low_bit.json](results/exp14a_mc_ultra_low_bit.json) · [exp14b_generative_math_merged.json](results/exp14b_generative_math_merged.json) · [exp14c_sub1bit_and_xgate.json](results/exp14c_sub1bit_and_xgate.json) · [exp15a_full_act_and_kv.json](results/exp15a_full_act_and_kv.json) · [exp15b_full_weights_and_wa.json](results/exp15b_full_weights_and_wa.json) | [fig9](results/figures/fig9_outlier_surgery_fp4_int4.png) · [fig13](results/figures/fig13_ultra_low_bit_capability.png) · [fig14](results/figures/fig14_full_model_quantization.png) |
