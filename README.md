# Counterfactual Analysis of $d_{2027}$ in Inkling 2 Mini

> **Live Interactive Explorer:** Browse all 8 interactive tabs at **[https://b-d-e.github.io/d2027/](https://b-d-e.github.io/d2027/)** (or open [`index.html`](index.html) locally).


> [!IMPORTANT]
> **Bottom-Line Verdict (Phases 1–4):** Your skepticism was well-founded. Across **160+ causal counterfactuals, adversarial stress-tests, and constructive weight surgeries** on `thinkingmachines/Inkling-2-Mini` and `thinkingmachines/TML-d24-varloop-research`, the mechanistic story is crisp and constructive:
> 1. **$d_{2027}$ (+ Top-10 outliers) is a constant `bias=False` DC wire for `MessageGate`, NOT a routing coordinator ($\beta_3$):** Path-patching shows `Gate-Only` flip (`+0.279` B3, `+0.515` B2+B3) beats `Keys-Only` (`+0.028` / `+0.0003`) by **10× to >1,500×** (and **9.0×** even on the Top-10% hardest loop-gain tokens). Because `MessageGate` has `bias=False`, adding back **1 fixed constant** rescues **99.7%–99.8% of flip KL** *and* restores **character-for-character clean reasoning across 6/6 direct tasks + 2/2 Thinking-mode CoT tasks**! (Why did zero-ablation look so mild at `+0.014`? **RMSNorm compensation**: shrinking `RMS(m)` boosts the other 9 bias wires by `+36%`; holding `RMS(m)` frozen increases zeroing loss **2.8×**.)
> 2. **Constructive Zero-Training Outlier-Removal Surgery slashes 4-bit (`NVFP4` / `INT4`) quantization error by `171×` / `74×`:** Analytically folding the Top-10 outliers into an explicit `down_proj` bias and permanently deleting them drops `v₃` kurtosis **`122×` (`598.7 → 4.9`)** and slashes marginal per-token cross-loop quantization loss from **`+0.1885 → +0.0011` (`171×` smaller!) on NVFP4** and **`+0.4243 → +0.0057` (`74×` smaller!) on INT4**, fixing broken FP4 code-tracing with **zero retraining**.
> 3. **Inside `MessageGate`, Top-10 are static DC wires while a tiny rank-4 dynamic PCA subspace drives multi-step reasoning:** Freezing *all* 2,304 dims (`r=0`) looks benign on average NLL (`+0.0245`) yet breaks direct multi-step math (`$34.20`) and state tracking (`A=13,B=2,C=13`); keeping just **`r = 4` dynamic principal components** (out of 64) recovers **92.6%** of hard-token gating loss!
> 4. **Loop 3's `-71.6` "cleanup" is a `72.5×` `sconv` amplifier + modulo-3 pipeline phase switch:** Layer 18 has no dedicated "`d_2027` eraser" head or expert—mild MoE drift (`+22.5 → +11.2 → -9.6`) is magnified by a **`72.5×` median weight on channel `2027` in `mlp_sconv`** (`44.25` in `attn_sconv`), while Coda Layers 19–20 crush `mlp_sconv[2027]` to Rank `#2303–#2304 / 2304`. Unrolling to $T=1\dots9$ reveals a **period-3 pipeline cycle** (`T=3: 0.874, T=6: 0.943, T=9: 0.962`), damped Jacobi cuts **88% of the $T=4$ crash** (`1.210 → 0.914`), and in sibling `TML-d24-varloop-research` (same checkpoint lineage, `cos = 0.80–0.999`, though 11× less reliant on loop gain), `d_2027` shrinks to `1.23%` and the Loop 3 flip vanishes.

---

## 1. Setup & Exact Replication of Goodfire's Descriptive Findings

We loaded `thinkingmachines/Inkling-2-Mini` (`Inkling2LoopForCausalLM`, dequantized to `bfloat16` across 2× RTX A6000 GPUs on the same PCIe root complex, verified bit-exact parity `max_abs_diff = 0.000e+00` between unmodified `model.forward` and our instrumented harness [inkling_harness.py](inkling_harness.py)). All loss/KL/routing metrics were evaluated across **20 diverse passages (2,885 tokens)** spanning general prose, Python/algorithms code, math proofs/problems, logic puzzles, and factual recall (clean baseline NLL = `0.8741`, PPL = `2.40`).

*(Notation: Goodfire uses 1-indexed layers 1–24; PyTorch uses 0-indexed `layers.0..23`. Below we note Goodfire layer numbers, e.g., **Layer 18** = `layers.17`, **Layer 13** = `layers.12`.)*

Every descriptive claim in Goodfire's post replicated closely ([exp1_replication.json](results/exp1_replication.json)):

| Quantity | Goodfire Blog | Our Replication (2,885 tokens) |
| :--- | :---: | :---: |
| $d_{2027}$ RMS-norm in Block 3, Loop 1 ($\hat{\mathbf{v}}_3^{[1]}$) | `+32.4` (`46%` sq-norm) | **`+32.40`** (**`45.64%`** sq-norm) |
| $d_{2027}$ RMS-norm in Block 2, Loop 1 ($\hat{\mathbf{v}}_2^{[1]}$) | *(not reported)* | **`+21.41`** (`20.22%` sq-norm) |
| $d_{2027}$ RMS-norm in Block 3, Loop 2 ($\hat{\mathbf{v}}_3^{[2]}$) | *(high positive)* | **`+29.79`** (`38.65%` sq-norm; $\hat{\mathbf{v}}_2^{[2]} = +25.16$) |
| $d_{2027}$ RMS-norm in Block 3, Loop 3 ($\hat{\mathbf{v}}_3^{[3]}$) | *(cleaned up)* | **`-5.79`** (`2.55%` sq-norm; $\hat{\mathbf{v}}_2^{[3]} = +23.80$) |
| Layer 18 (`layers.17`) raw write to $d_{2027}$ (Loops 1 / 2 / 3) | `+` / `+` / `-` | **`+108.94` / `+74.85` / `-71.62`** |
| Layer 13 (`layers.12`) Loop 2 gap share of $d_{2027}$ (Q / K / V / MLP) | `17% / 11% / 19% / 6%` | **`18.9% / 11.9% / 21.0% / 6.8%`** |
| Layer 13 Loop 2 Top-5 gap dims (`2027, 2110, 924, 2117, 378`) share | `60% / 32% / 62% / 30%` | **`59.3% / 27.7% / 60.7% / 30.7%`** |

Two critical descriptive details already foreshadow why Goodfire's routing story is incomplete:
1. **Huge logit-gap saturation at Layer 13:** At Layer 13 Q and V in Loop 2, the raw logit gap is $s_3 - s_2 = +12.98$ and $+13.46$ ($\beta_3 = 1.0000$). Removing $d_{2027}$'s 19% share still leaves $s_3 - s_2 > +10.5$, where $\sigma(10.5) = 0.99997$.
2. **Block 2 *also* carries large positive $d_{2027}$:** $\hat{v}_{2,2027} = +21.41$ (Loop 1) and $+25.16$ (Loop 2), so in Loop 3 the gap $\delta_{2027} = \hat{v}_{3,2027} - \hat{v}_{2,2027}$ shrinks to only `+4.63`, dropping $d_{2027}$'s share of Layer 13's gap to just `8.4% / 6.3% / 9.8% / 2.8%`.

---

## 2. Ablation & Steering Sweeps on $d_{2027}$

In `Inkling2LoopTextModel`, at the end of Loop $t \in \{1, 2\}$, $(\mathbf{v}_2^{[t]}, \mathbf{v}_3^{[t]})$ pass through unweighted `RMSNorm` before entering `message_input` of Loop $t+1$. Because $d_{2027}$ accounts for 46% of $\|\mathbf{v}_3\|_2^2$, we tested both **post-RMSNorm** interventions (holding the scale of the other 2,303 coordinates fixed) and **pre-RMSNorm (raw)** interventions (which also shift the RMSNorm denominator).

![Steering Sweep and Path-Patching Decomposition](results/figures/fig1_steering_and_path_patching.png)

| Condition (Loops 1 & 2, unless noted) | $\Delta\text{NLL}$ | KL | Top-1 Agree | Mean $\beta_3$ (L2 / L3) | L13 Q $\beta_3$ (L2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_clean` (NLL = `0.8741`) | `+0.0000` | `0.0000` | `100.0%` | `0.850 / 0.804` | `1.000` |
| **Mean-ablate $d_{2027}$** (replace with token mean) | `+0.0011` | `0.0006` | `99.2%` | `0.850 / 0.805` | `1.000` |
| **Zero Layer 18 write to $d_{2027}$** (L1 & L2) | **`-0.0003`** | **`0.0033`** | **`98.1%`** | `0.827 / 0.783` | `1.000` |
| **Zero $d_{2027}$ in $\mathbf{v}_3$ (pre-RMSNorm / raw)** | `+0.0044` | `0.0142` | `96.7%` | `0.799 / 0.749` | `1.000` |
| **Zero $d_{2027}$ in $\hat{\mathbf{v}}_3$ (post-RMSNorm)** | **`+0.0139`** | **`0.0192`** | **`96.0%`** | `0.770 / 0.735` | `0.995` |
| **Zero $d_{2027}$ in BOTH $\hat{\mathbf{v}}_2, \hat{\mathbf{v}}_3$** | `+0.0216` | `0.0257` | `95.9%` | `0.827 / 0.791` | `1.000` |
| Scale $d_{2027}$ in $\hat{\mathbf{v}}_3$ by `+0.5×` | `+0.0061` | `0.0042` | `98.0%` | `0.815 / 0.775` | `1.000` |
| Scale $d_{2027}$ in $\hat{\mathbf{v}}_3$ by `+1.5×` / `+2.0×` | `-0.0013` / `+0.0118` | `0.0050` / `0.0197` | `97.6%` / `95.2%` | `0.878` / `0.901` | `1.000` / `1.000` |
| Scale $d_{2027}$ in $\hat{\mathbf{v}}_3$ by **`-0.5×`** | `+0.0568` | `0.0656` | `91.7%` | `0.702 / 0.681` | `0.857` |
| **Sign-flip $d_{2027}$ (`-1.0×`) in $\hat{\mathbf{v}}_3$** | **`+0.1532`** | **`0.1587`** | **`87.1%`** | `0.597 / 0.602` | `0.226` |
| **Steer $d_{2027}$ (`-2.0×`) in $\hat{\mathbf{v}}_3$** | **`+0.3743`** | **`0.3737`** | **`80.0%`** | `0.440 / 0.460` | `0.001` |
| **Sign-flip $d_{2027}$ (`-1.0×`) in BOTH $\hat{\mathbf{v}}_2, \hat{\mathbf{v}}_3$** | **`+0.5412`** | **`0.5374`** | **`76.0%`** | `0.800 / 0.791` | `1.000` |

**Key takeaways from the sweep:**
- **Zero-ablation is surprisingly benign:** Zeroing $d_{2027}$ (whether at Layer 18's output, in raw $\mathbf{v}_3$, in post-RMSNorm $\hat{\mathbf{v}}_3$, or in both $\hat{\mathbf{v}}_2$ and $\hat{\mathbf{v}}_3$) adds at most `+0.004` to `+0.022` nats of loss and leaves `96–98%` of top-1 predictions unchanged.
- **Mean-ablation is virtually lossless (`KL = 0.0006`):** $d_{2027}$ carries almost no token-specific content—it functions as a near-constant structural/bias signal across tokens.
- **Negative steering (`-1×`, `-2×`) causes large, monotonic degradation**—and crucially, look at the last row: **flipping $d_{2027}$ in *both* Block 2 and Block 3 causes 3.5× MORE damage (`ΔNLL = +0.5412`) even though `β₃` barely moves (`0.850 → 0.800`)!** That already proves something *other* than $\beta_3$ routing is driving the failure.

---

## 3. Surgical Path-Patching: Routing vs. Message-Gate Controller vs. Linear Stream

Inside every looped layer, $\hat{\mathbf{v}}_3^{[t-1]}$ flows along **three distinct causal paths**:
1. **Keys-Only (Cross-Loop Routing $\beta$):** $\beta_j = \mathrm{softmax}_j(\mathbf{u}_s^\top \hat{\mathbf{v}}_j / \sqrt{d})$ — **Goodfire's hypothesized mechanism.**
2. **Gate-Only (`MessageGate` Controller):** $\mathbf{z} = \mathbf{P}[\mathrm{RMSNorm}(\mathbf{x}); \mathrm{RMSNorm}(\mathbf{m})]$, producing per-channel keep $\boldsymbol{\kappa} = 1 - \tanh(\mathbf{F}\mathbf{z})$ and gain $\boldsymbol{\gamma} = \tanh(\mathbf{G}\mathbf{z})$.
3. **Stream-Only (Direct Linear Value):** the additive term $\boldsymbol{\gamma} \odot \mathbf{m}$ entering `input_layernorm` / `post_attention_layernorm` and downstream Q/K/V/MoE weights.

We path-patched each pathway independently while holding the other pathways fixed to clean activations ([exp2_causal_suite.json](results/exp2_causal_suite.json), [exp4_deep_mechanisms.json](results/exp4_deep_mechanisms.json)):

| Path-Patched Intervention (Loops 1 & 2, post-RMSNorm) | $\Delta\text{NLL}$ | KL | Top-1 Agree | Mean $\beta_3$ (L2) | L13 Q $\beta_3$ (L2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **B3 $d_{2027}$ Zero** — Keys-Only (Routing) | `+0.0043` | `0.0048` | `97.9%` | `0.770` | `0.995` |
| **B3 $d_{2027}$ Zero** — Stream-Only (Linear) | `-0.0019` | `0.0062` | `97.6%` | `0.850` | `1.000` |
| **B3 $d_{2027}$ Zero** — Gate-Only (Controller) | **`+0.0146`** | **`0.0205`** | `95.8%` | `0.850` | `1.000` |
| **B3 $d_{2027}$ Flip (`-1×`)** — Keys-Only (Routing) | `+0.0277` | `0.0265` | `94.7%` | `0.597` | `0.226` |
| **B3 $d_{2027}$ Flip (`-1×`)** — Stream-Only (Linear) | `+0.0159` | `0.0312` | `94.4%` | `0.850` | `1.000` |
| **B3 $d_{2027}$ Flip (`-1×`)** — **Gate-Only (Controller)** | **`+0.2786`** | **`0.2885`** | **`82.3%`** | `0.850` | `1.000` |
| **B3 $d_{2027}$ Flip (`-1×`)** — Values-Only (Gate + Stream) | **`+0.3145`** | **`0.3203`** | **`82.0%`** | `0.850` | `1.000` |
| **B3 $d_{2027}$ Steer (`-2×`)** — Keys-Only (Routing) | `+0.0627` | `0.0593` | `91.5%` | `0.440` | `0.001` |
| **B3 $d_{2027}$ Steer (`-2×`)** — Values-Only | **`+1.2900`** | **`1.2735`** | **`58.6%`** | `0.850` | `1.000` |
| **B2+B3 $d_{2027}$ Flip (`-1×`)** — Keys-Only (Routing) | **`+0.0003`** | **`0.0023`** | **`98.7%`** | `0.800` | `1.000` |
| **B2+B3 $d_{2027}$ Flip (`-1×`)** — **Gate-Only (Controller)** | **`+0.5154`** | **`0.5124`** | **`75.5%`** | `0.850` | `1.000` |
| **Control: Random $d_{205}$ (+32.4)** — Gate-Only | **`+0.0181`** | `0.0271` | `95.1%` | `0.850` | `1.000` |
| **Control: Random $d_{205}$ (+32.4)** — Stream-Only | **`+0.3720`** | `0.3432` | `81.2%` | `0.850` | `1.000` |
| **Control: Inject B3 $d_{2027}$ into B2** (Tagging B2) | `+0.0012` | `0.0013` | `98.8%` | `0.827` | `1.000` |
| **Upper Bound: Direct Override $\beta_3 \leftarrow 0.0$ (All)** | **`+0.8037`** | `0.7898` | `68.3%` | `0.000` | `0.000` |

> [!NOTE]
> **Why is `Values-Only Flip` (`+0.315`) larger than `Full Flip` (`+0.153`)?**
> In `Full Flip`, flipping $d_{2027}$ in the keys lowers $\beta_3$ from `0.85 → 0.60`, which *dilutes* the flipped Block-3 value (`-32.4`) with unflipped Block-2 (`+21.4`) before the message reaches `MessageGate`! When you either freeze $\beta_3 = 0.85$ (`Values-Only`) or flip *both* B2 and B3 (`+0.541`), the full inverted signal hits `MessageGate` directly. And because `(-x)² == (+x)²`, **sign-flipping preserves the `RMSNorm(m)` denominator identically**, ruling out any norm-scaling artifact!

### A Textbook Double Dissociation & Direct Weight-Space Verification

Compare $d_{2027}$ against a magnitude-matched random coordinate ($d_{205} + 32.4$):
- **$d_{2027}$ Flip:** huge in **`Gate-Only` (`+0.279` / `+0.515`)**, tiny in **`Stream-Only` (`+0.016`)**.
- **Random $d_{205}$ (+32.4):** tiny in **`Gate-Only` (`+0.018`)**, huge in **`Stream-Only` (`+0.372`)**.

Weight-space inspection of `MessageGate.down_proj` (the message half, `W[:, 2304:]`) and direct measurement of $(\boldsymbol{\kappa}, \boldsymbol{\gamma})$ shifts confirm **why** ([exp3_weights.json](results/exp3_weights.json), [exp4_deep_mechanisms.json](results/exp4_deep_mechanisms.json)):

![MessageGate Weights and Causal Gate Shifts](results/figures/fig2_message_gate_mechanism.png)

- In `mlp_message_gate.down_proj`, **coordinate 2027 is literally Rank #1 out of 2,304 columns across five consecutive core layers**—Layers 10 (`4.37×` median norm), 11 (`2.94×`), 12 (`3.59×`), 14 (`2.86×`), and 15 (`2.72×`)—plus Rank #2 at Layer 16, #3 at Layer 9, and #5 at Layer 13. (By contrast, in `message_input.query`, $d_{2027}$ is only Top-3 at Layers 13–14 where the logit gap is already saturated at `+12–13`, and Rank #50–#1200 in Layers 7–12.)
- Flipping $d_{2027}$ in `Values-Only` shifts the cross-loop gain $\boldsymbol{\gamma} \in (-1, 1)$ by a mean **$|\Delta\gamma| = 0.498$ across all 2,304 dims and 12 layers**, peaking at **$|\Delta\gamma| = 1.387$ at Layer 13 MLP** (literally **sign-inverting** the incoming cross-loop message!) and `0.77–0.85` across Layers 11–15.
- Zeroing $d_{2027}$ causes a much gentler gate shift ($|\Delta\gamma| = 0.131$, $|\Delta\kappa| = 0.168$), explaining why zero-ablation is benign while negative steering is catastrophic: $d_{2027}$ acts as a **high-leverage constant bias into the `tanh` gate controller**—removing the bias softens the `tanh` without crossing zero, whereas flipping it pushes `tanh` to the opposite sign.

This pattern holds uniformly across **every domain** (prose, code, math, logic, factual): `Gate-Only Flip` exceeds `Keys-Only Flip` by **4× to 37×** in every single domain.

---

## 4. Testing Goodfire's Loop 3 "Cleanup" Hypothesis & Extra Loops ($T = 1\dots5$)

Goodfire observed that Layer 18 writes a massive negative spike (`-71.6`) to $d_{2027}$ in Loop 3 (dropping $\hat{v}_{3,2027}^{[3]}$ to `-5.79`) and speculated that *"because cross-loop communications are no longer needed, the model removes the activity on $d_{2027}$ before moving on to the final block."*

![Loop 3 Cleanup Falsification and Extra Loop Dynamics](results/figures/fig3_loop3_cleanup_and_extra_loops.png)

**Counterfactual result: Loop 3 "cleanup" is causally inert for Block 4 (Coda).**
- **Zeroing Layer 18's `-71.6` write in Loop 3** (`C_L3_layer17_zero`): $\Delta\text{NLL} = -0.0003$, $\text{KL} = 0.0004$, Top-1 = `99.5%`.
- **Copying Loop 1's massive `+32.4` $d_{2027}$ directly into Loop 3's $\mathbf{v}_3^{[3]}$ entering Block 4** (`C_L3_coda_copyL1_raw`): $\Delta\text{NLL} = +0.0011$, $\text{KL} = 0.0053$, Top-1 = `97.7%`.
- **Setting $\hat{v}_{3,2027}^{[3]} = +32.4$ post-RMSNorm**: $\Delta\text{NLL} = +0.0079$, $\text{KL} = 0.0037$, Top-1 = `98.2%` (`Keys-Only`: `KL = 0.0008`, `Values-Only`: `KL = 0.0031`).

**What happens if you actually run extra loops ($T = 4, 5$)?**
When we unrolled the model to $T = 1, 2, 3, 4, 5$ passes ([exp4_deep_mechanisms.json](results/exp4_deep_mechanisms.json)):
- **NLL across loops:** `T=1: 2.721 → T=2: 2.220 → T=3: 1.632 → T=4: 2.176 → T=5: 2.067` (confirming 3 loops genuinely deliver a massive `-1.09` nat gain!).
- **Oscillatory reset at Loop 4:** Because Loop 3 drops $\hat{v}_{3,2027}$ to `-5.9` while $\hat{v}_{2,2027}$ remains `+23.8`, an out-of-distribution **Loop 4** reads a *negative* Block-3 $d_{2027}$—crashing Layer 13 Q $\beta_3$ from `1.000 → 0.196` and mean $\beta_3$ from `0.779 → 0.544`, which causes Layer 18 to **flip back positive (`+57.1`)**, restoring $\hat{v}_{3,2027} = +27.9$ so **Loop 5 jumps right back to `L13 Q β₃ = 1.000` (`mean β₃ = 0.811`)!**

---

## 5. Multi-Outlier Redundancy: How Overdetermined Is Cross-Loop Routing?

Goodfire noted that $d_{2027}$ is the largest of **Top-5 outlier coordinates** (`[2027, 2110, 924, 2117, 378]`) contributing ~60% of Layer 13's Q/V logit gap. Does ablating the full Top-5 (or Top-10) outlier set finally break cross-loop routing?

![Multi-Outlier Redundancy and Keys vs Values](results/figures/fig4_multi_outlier_redundancy.png)

- **Individual other Top-5 dims (`2110, 924, 2117, 378`):** zeroing any of them individually gives $\Delta\text{NLL} \in [-0.001, +0.002]$ (`KL ≤ 0.004`).
- **Jointly zeroing all Top-5 gap dims (Keys-Only):** mean $\beta_3$ only drops `0.850 → 0.735` (`L13 Q β₃ = 0.945`) and **$\Delta\text{NLL} = +0.0093$ (`Top-1 = 97.4%`)**.
- **Jointly flipping all Top-5 gap dims (Keys-Only):** `L13 Q β₃` collapses `1.000 → 0.003` and mean $\beta_3 \to 0.503$, yet **$\Delta\text{NLL} = +0.0535$** (matching the direct `β₃ = 0.5` override of `+0.0596`)—compared to **$\Delta\text{NLL} = +1.0014$** when flipping those same Top-5 dims in **Values-Only**!
- **Jointly flipping all Top-10 $v_3$ outliers (Keys-Only):** mean $\beta_3 \to 0.316$, $\Delta\text{NLL} = +0.1202$—still **6.7× smaller** than forcing $\beta_3 = 0$ (`+0.8037`).
- **Why?** Cross-loop routing is heavily distributed across dozens of coordinates, *and* the downstream network is remarkably tolerant of partial mixing ($\beta_3 = 0.5$ only costs `+0.060` nats; catastrophic failure only occurs when Block 3 is nearly excluded, $\beta_3 \to 0$).

---

## 6. Counterfactual Free-Form Generations

To verify whether the NLL/KL dissociation reflects real behavioral effects, we ran greedy direct-answer generations across **6 tasks** (multi-step math, logic ordering, Python code tracing, factual explanation, `347 × 29`, and coin state tracking; full outputs in [exp3_generations.json](results/exp3_generations.json)):

| Intervention | Math (`$33.30`) | Logic (`E,A,B,D,C`) | Code (`20`) | Factual (Roman Concrete) | `347 × 29` (`10,063`) | State Track (`A=11,B=4,C=8`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_clean` | Correct | Coherent step-by-step | Coherent trace | Accurate | `10,063` | Coherent step-by-step |
| **`d2027_postrms_zero`** | **Correct** | **Coherent** | **Coherent** | **Accurate** | **`10,063`** | **Correct (`A=11, B=4, C=8`)** |
| **`d2027_keys_only_flip`** | **Correct** | **Correct (`E, A, B, D, C`)** | **Coherent** | **Accurate** | **`10063`** | **Correct (`A=11, B=4, C=8`)** |
| **`L3_coda_copyL1_postrms`** | **Correct** | **Coherent** | **Correct (`20`)** | **Accurate** | **`10,063`** | **Coherent** |
| `d2027_postrms_flip` (Full) | Correct | Coherent (terse) | Correct (`20`) | Accurate | `10,063` | Correct (`A=11, B=4, C=8`) |
| **`d2027_gate_only_flip`** | Truncated | **Collapse (`A,B,C,...,Z,A,B,...`)** | **Wrong (`10`)** | Accurate (terse) | `10063` | **Wrong (`C=11`)** |
| **`d2027_values_only_flip`** | Correct | **Wrong (`A,B,C,D,E`)** | **Wrong (`4`)** | **Repetition loop** | **Wrong (`10057`)** | **Echoes prompt verbatim** |
| **`beta_force_0.0_all`** | **Repetition loop** | **Broken (`E,B,C,D,C?`)** | **Broken** | **Gibberish (`concretes's...`)** | **Broken loop** | **Gibberish (`10-3=10`)** |

**Qualitative failure examples directly mirroring our path-patching numbers:**
- **Routing-only flip (`d2027_keys_only_flip`)** stays completely intact on every prompt (e.g., Logic: `E, A, B, D, C`; Arithmetic: `10063`; State tracking: `A=11, B=4, C=8`), and **undoing Loop 3 cleanup (`L3_coda_copyL1_postrms`)** is indistinguishable from baseline.
- **Gate-only flip (`d2027_gate_only_flip`)** collapses on Logic into an alphabet loop (`A, B, C, ..., X, Y, Z, A, B, C, ...`), outputs `The snippet prints 10.` on Code, and corrupts arithmetic state tracking (`Move 4 from C to A: C=7` → `C=11`).
- **Values-only flip (`d2027_values_only_flip`)** hallucinates `A, B, C, D, E` on Logic, `Output: 4` on Code, `6940 + 3123 = 10057` on Arithmetic, enters a repetition loop on Roman concrete, and echoes the state-tracking prompt back verbatim.
- **Forcing $\beta_3 = 0$ (`beta_force_0.0_all`)** destroys coherence on all 6 prompts (`The Roman concretes's concretes's...`, `A=10-3=10, B=10+3=10`).

---

## 7. Phase 2 — The `bias=False` Implicit-Bias Wire Proof & High-Loop-Gain Stratification

Why would an entire looped transformer dedicate its single largest activation coordinate ($d_{2027} = +32.4$) and the Rank #1 column of `MessageGate.down_proj` across five core layers to a signal that is almost constant across tokens (`mean-ablation KL = 0.0006`)?

Inspecting `Inkling2LoopMessageGate` reveals a structural clue: **`down_proj`, `forget_gate_proj`, and `message_gate_proj` all have `bias=False`!** Without explicit bias vectors, a `tanh` gate controller whose inputs pass through zero-centered `RMSNorm` has no built-in way to set a non-zero default operating point—unless it repurposes near-constant residual-stream outliers as an **implicit DC bias bus**.

We tested this directly in [exp5_implicit_bias_and_loop_gain.py](exp5_implicit_bias_and_loop_gain.py) ([exp5_implicit_bias_and_loop_gain.json](results/exp5_implicit_bias_and_loop_gain.json)):

![Implicit-Bias Wire Rescue and High-Loop-Gain Stratification](results/figures/fig5_implicit_bias_rescue.png)

### 7A. `MessageGate` Is 96.4% Static — and a Static Constant Rescues 99.8% of the Flip!

| `MessageGate` Counterfactual (all 12 core layers × 4 heads, 2,885 tokens) | $\Delta\text{NLL}$ | KL | Top-1 Agree | Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| Cut all cross-loop messages ($\kappa \leftarrow 1, \gamma \leftarrow 0$) | **`+0.6775`** | `0.6770` | `72.5%` | Total value of cross-loop messaging |
| **Freeze ALL gates $(\kappa, \gamma)$ to a single dataset mean** | **`+0.0245`** | **`0.0207`** | **`95.2%`** | **96.4% of messaging performance is static!** |
| Mean-ablate $d_{2027}$ / Top-10 inside `MessageGate` | `+0.0014` / `+0.0014` | `0.0009` / `0.0015` | `99.1%` / `98.4%` | Token variance in outliers carries ~0 information |
| Flip $d_{2027}$ in `MessageGate` (no rescue) | **`+0.5154`** | **`0.5124`** | `75.5%` | Destroys operating point of `tanh` gates |
| **Flip $d_{2027}$ + STATIC BIAS RESCUE** ($+2\,\bar{m}_{2027}$ constant) | **`+0.0030`** | **`0.0017`** | **`98.7%`** | **99.7% of KL rescued by 1 constant!** |
| Zero Top-10 outliers in `MessageGate` (frozen RMS) | `+0.5693` | `0.5700` | `74.8%` | Removing all 10 bias wires collapses the gates |
| Flip Top-10 outliers in `MessageGate` (no rescue) | **`+1.5988`** | **`1.5643`** | `53.5%` | Catastrophic gate inversion |
| **Flip Top-10 + STATIC BIAS RESCUE** ($+2\,\bar{m}_{\text{top10}}$ constant) | **`+0.0017`** | **`0.0030`** | **`97.9%`** | **99.8% of KL rescued!** |

In projection space, $d_{2027}$ alone supplies `38%–56%` of the mean pre-activation norm $\|\bar{\mathbf{z}}_m\|$ across Layers 7–18 MLP gates, and the Top-10 outliers account for `71%–103%`. Replacing every token's flipped fluctuations with a fixed, token-independent DC offset recovers **99.7%–99.8%** of the KL divergence—conclusively proving that $d_{2027}$ and its Top-10 companions act as a **constant DC bias bus compensating for `bias=False`**.

### 7B. High-Loop-Gain Token Stratification: Does Routing Matter More on Hard Tokens?

One reasonable objection to Phase 1 is that average NLL across 2,885 tokens dilutes the few hard tokens where multi-loop reasoning genuinely helps. We therefore ranked all 2,865 next-token predictions by their true **loop gain** $\text{NLL}_{T=1} - \text{NLL}_{T=3}$ (`T=1` mean = `1.5516`, `T=3` mean = `0.8741`, mean gain = `+0.6775`) and isolated the **Top-10% hardest loop-dependent tokens** (threshold `+2.243` nats, mean loop gain **`+3.607` nats**):

- Even on the **Top-10% hardest loop-dependent tokens**, the causal hierarchy is completely unchanged:
  - `d2027_zero`: `+0.0447` (`KL = 0.0460`)
  - `L3_coda_copyL1` (undo Loop 3 cleanup): `+0.0502` (`KL = 0.0098`)
  - `d2027_keys_flip`: `+0.1582` (`KL = 0.0680`)
  - `top5_keys_flip`: `+0.3003` (`KL = 0.1356`)
  - **`d2027_gate_flip`: `+1.4309` (`KL = 0.8568`)** — still **9.0× larger in $\Delta\text{NLL}$ and 12.6× larger in KL** than `d2027_keys_flip`!
  - `beta_force_0.0` (direct routing upper bound): `+3.0756` (`KL = 2.0956`).

---

## 8. Phase 2 — Distributed Loop-Phase Clock & Dense Routing Redundancy Curve

Next, we asked two complementary questions in [exp6_loop_clock_and_routing_curve.py](exp6_loop_clock_and_routing_curve.py) ([exp6_loop_clock_and_routing_curve.json](results/exp6_loop_clock_and_routing_curve.json)):
1. **How does Layer 18 know it is on Loop 3 (and write `-71.6` instead of `+74.9`)?** Is there a sparse 1-dim "loop counter" inside the cross-loop message, or is loop phase distributed?
2. **How many coordinates actually carry cross-loop routing ($\beta_3$)?** If `d_2027` (`k=1`) and Top-5 (`k=5`) aren't enough to break routing, at what $k$ does Keys-Only ablation finally approach $\beta_3 = 0$?

![Distributed Loop-Phase Clock and Routing Redundancy Curve](results/figures/fig6_loop_clock_and_routing_curve.png)

- **Loop phase is distributed across ~100–250+ coordinates (Panel A):** Patching the top-$k$ loop-differentiating coordinates from Loop 1's cross-loop message into Loop 3 ("rewinding Loop 3 → Loop 2") shifts Layer 18's raw Loop 3 write gradually: `-70.9 (k=1) → -65.6 (k=10) → -50.4 (k=50) → -23.8 (k=100) → +24.4 (k=250, flipping v₃[2027] to +21.99 with ΔNLL = +0.052) → +73.6 (k=2304)`. Fast-forwarding Loop 2 with Loop 2's message follows the exact symmetric curve (`+72.2 → +55.0 → +12.5 → -71.3` at `k=2304`, cleanly swapping Loop 2 and Loop 3!).
- **Cross-loop routing $\beta_3$ is genuinely dense across hundreds of coordinates (Panel B):** Ranking all 2,304 dims by their global mean logit-gap contribution across all 48 `(layer, head)` pairs (`total mean gap = +2.990`; `d_2027` is only `10.1%` globally):
  - **Keys-Only ZERO:** `k=1: +0.0043 (β₃=0.770)` → `k=10: +0.0230 (0.651)` → `k=100: +0.0453 (0.554)` → **even zeroing the Top-1,000 global routing coordinates yields only `ΔNLL = +0.0760` (`β₃ = 0.471`, `Top-1 = 91.2%`)!**
  - **Keys-Only FLIP:** `k=1: +0.0277 (0.597)` → `k=10: +0.0993 (0.366)` → `k=100: +0.2446 (0.222)` → `k=500: +0.4479 (0.161)` → `k=1000: +0.4930 (0.151)` — still well short of the `+0.8037` direct override.

---

## 9. Phase 2 — Fixed-Depth vs. Variable-Loop (`TML-d24-varloop-research`)

Finally, to test whether the massive $d_{2027}$ spike (`45.6%` sq-norm) and its Loop 3 negative flip (`-71.6`) are fundamental to looped transformers or an artifact of **fixed $T=3$ training**, we downloaded and ran the exact same instrumentation and counterfactuals on Thinking Machines' variable-loop sibling checkpoint `thinkingmachines/TML-d24-varloop-research` (same architecture, trained across $T=1\dots5$; verified bit-exact parity `max_abs_diff = 0.000e+00`) in [exp7_varloop_comparison.py](exp7_varloop_comparison.py) ([exp7_varloop_comparison.json](results/exp7_varloop_comparison.json)):

![Fixed-Depth Inkling 2 Mini vs Variable-Loop TML-d24-varloop-research](results/figures/fig7_varloop_vs_fixed.png)

| Property | `Inkling-2-Mini` (Fixed $T=3$) | `TML-d24-varloop-research` ($T=1\dots5$) |
| :--- | :---: | :---: |
| Top-10 `v₃_L0` outlier indices | `2027, 2230, 378, 924, 1943, 808, 758, 1896, 1206, 940` | **`924, 1896, 1943, 378, 1206, 2230, 1698, 548, 2027, 758`** *(same base pool!)* |
| $d_{2027}$ in `v₃_L0` (% sq-norm) | **`+32.40` (`45.64%`, Rank #1)** | **`+4.70` (`1.23%`, Rank #9)** — steady `[+4.7, +6.6, +4.1, +4.3, +4.2]` |
| #1 outlier in `v₃` across Loops 1–5 | `d₂₀₂₇`: `[+32.0, +29.4, -5.9, +27.9, +27.5]` (**flips negative at L3!**) | **`d₉₂₄` (`16.0%`): `[+19.0, +19.1, +19.2, +19.2, +19.3]` (rock-steady!)** |
| Layer 18 raw write to #1 outlier (L1–L5) | `[+94.7, +71.1, -68.5, +57.1, +59.8]` | **`[+23.8, +24.0, +23.7, +22.2, +22.5]` (no L3 flip!)** |
| Layer 13 Q $\beta_3$ across Loops 2–5 | `[1.000, 1.000, 0.196, 1.000]` (**crashes at L4!**) | **`[0.999, 0.999, 0.997, 0.997]` (stable through L5!)** |
| NLL across $T = 1, 2, 3, 4, 5$ (8 passages) | `2.721 → 2.220 → 1.632 → 2.176 → 2.067` | **`1.686 → 1.584 → 1.541 → 1.545 → 1.536` (monotonic!)** |
| #1 outlier rank in `mlp_message_gate.down_proj` | **Rank #1** across Layers 10, 11, 12, 14, 15 | **Ranks #96–#2045** (distributed; no single dominant bias wire) |
| Causal effect of flipping #1 outlier at $T=3$ | Full `+0.153`, Keys `+0.028`, **Gate `+0.279`** | **Full `+0.0130`, Keys `+0.0025`, Gate `+0.0034`** |

**Why this seals the story:** Both models share the exact same underlying outlier coordinates (`924, 1896, 1943, 378, 1206, 2230, 2027, 758`), proving shared pretraining lineage. Yet training for variable loop depth ($T=1\dots5$) **completely eliminates both the 45.6% $d_{2027}$ spike and the Loop 3 negative flip**, distributes the `MessageGate` bias across coordinates, preserves $\beta_3 \approx 1.0$ through Loop 5, and enables monotonic depth generalization. Goodfire's headline $d_{2027}$ spike and its Loop 3 sign-flip are therefore **fixed-depth ($T=3$) optimization artifacts** that actually *break* out-of-distribution Loop 4 generalization rather than implementing a general cross-loop coordination protocol.

---

## 10. Phase 3 Adversarial Audit — Hidden `72.5×` `sconv` Amplifier, `2.8×` RMSNorm Compensation & Behavioral CoT Rescue

To stress-test our Phase 1–2 conclusions against potential confounds, we ran [exp8_adversarial_dissection.py](exp8_adversarial_dissection.py) ([exp8_adversarial_dissection.json](results/exp8_adversarial_dissection.json)) and [exp9_varloop_stress_test.py](exp9_varloop_stress_test.py) ([exp9_varloop_stress_test.json](results/exp9_varloop_stress_test.json)):

![Hidden 72.5x sconv Amplifier and RMSNorm Compensation](results/figures/fig8_sconv_and_rmsnorm.png)

1. **How Layer 18 actually makes `+109 / +75 / -72` — a hidden `72.5×` `sconv` channel multiplier (Panel A):**
   - Decomposing all **24 attention heads** and **128 MoE experts** in Layer 18 (`layers.17`) reveals **zero dedicated "$d_{2027}$ eraser" heads or experts**: pre-`sconv`, all 24 heads sum to just `+0.60 / +1.10 / -1.22` (max head `-0.51`) and all 128 experts sum to `+22.5 / +11.2 / -9.6` (max expert `-0.36`/tok, only `4–6%` of its L2 norm).
   - Instead, `layers.17.attn_sconv.weight[2027]` carries a **`44.25` scalar (`3.34×` median, Rank #1)** and `layers.17.mlp_sconv.weight[2027]` carries **`7.03` (`72.46×` median, Rank #1!)**, magnifying ordinary sublayer drift into `+109 / +75 / -72`. Immediately inside Block 4 (Coda), **Layers 19–20 crush `mlp_sconv[2027]` to Rank `#2303` and `#2304 / 2304` (`0.07×` median, dead last)**, and Block 4's depth-attention queries ignore $d_{2027}$ (ranks `#852–#1571`).
2. **Not a Sun et al. BOS attention sink + `2.8×` RMSNorm compensation (Panel B):**
   - Unlike classic BOS-sink massive activations, $\hat{v}_{3,2027}^{[1]}$ is *smaller* at BOS (`23.73`) and razor-tight **`32.40 ± 1.41`** across all 2,865 non-BOS tokens (`BOS-only flip = +0.0072` vs `Non-BOS flip = +0.4724`).
   - Holding `RMS(m)` frozen inside `MessageGate` increases zero-ablation damage by **`2.8×`** (`+0.0206 → +0.0577` for $d_{2027}$; `+0.2139 → +0.5693` for Top-10), proving standard zero-ablation was cushioned because shrinking `RMS(m)` boosted the remaining 9 bias wires by `+36%`.
   - Meanwhile, the **`x`-half** (`hidden_states`) of `MessageGate.down_proj` has its *own* dedicated `bias=False` outlier wire: **`d_793`** (Rank #1 at `3.5×–5.3×` median across Layers 8–15).
3. **Behavioral & Thinking-Mode (CoT) Static-Bias Rescue + Two Important Refinements:**
   - **8/8 behavioral rescue:** Flipping Top-10 in `MessageGate` collapses all 6 direct tasks (`A=B=C=A=B=C=`, `The Cement Portland cement...`, `A,B,C...Z,V,W,X`) and both `Thinking=1` CoT tasks (`Need answer. Need answer...`, `. 37. 38...71`). Adding **1 fixed constant** restores **character-for-character clean reasoning on 6/6 direct tasks and both CoT tasks**.
   - **Refinement 1 (Dynamic gating in non-outlier dims):** Freezing *all* 2,304 dims (`static_mean_gates_all`) breaks direct-mode multi-step math (`$34.20` vs `$33.30`) and state tracking (`A=13, B=2, C=13`), proving the non-outlier dims carry essential dynamic gating (dissected in Section 12).
   - **Refinement 2 (Varloop lineage & loop-gain caveat):** Exact weight cosines (`0.80–0.999`) confirm `Inkling-2-Mini` and `TML-d24-varloop-research` branch from the **same pretrained checkpoint**, and `Varloop` still uses a Top-10 static gate bus (`+0.1412 → +0.0071` with static rescue, `92.5%` KL rescued)—but across all 20 passages, `Varloop` already reaches `0.9078` at $T=1$ and gains only **`+0.0618` nats** at $T=3$ (`11×` less reliant on loop gain than `Inkling-2-Mini`'s `+0.6775`).

---

## 11. Phase 4 — Constructive `bias=True` Outlier-Removal Surgery (Fixing 4-Bit Quantization) & Modulo-3 Depth Cycles ($T=1\dots9$)

In [exp10_outlier_surgery_and_T456_unlock.py](exp10_outlier_surgery_and_T456_unlock.py) ([exp10_outlier_surgery_and_T456.json](results/exp10_outlier_surgery_and_T456.json)), we turned our mechanistic diagnosis into **zero-training constructive weight surgery**:

![Constructive Outlier-Removal Surgery for FP4/INT4 Quantization and Modulo-3 Cycle](results/figures/fig9_outlier_surgery_fp4_int4.png)

### 11A. Analytic `bias=True` Folding Eliminates Massive Outliers & Slashes NVFP4/INT4 Error by `171×` / `74×`

`Inkling-2-Mini` is released in **NVFP4**. When quantizing cross-loop states $(\mathbf{v}_2, \mathbf{v}_3)$ per token in 4-bit (`NVFP4` E2M1 or `INT4`), a single `+32.4` outlier forces the per-token `amax` scale up `>5×`, crushing precision on the remaining 2,303 coordinates. By **analytically folding** the mean DC offset $\mathbf{W}_m[:,\mathcal{O}]\bar{\hat{\mathbf{m}}}_{\mathcal{O}}$ into an explicit `down_proj` bias + closed-form `RMSNorm` shrinkage scalar and **permanently zeroing the Top-10 outliers** (**zero retraining!**):

| Cross-Loop State Configuration (2,865 tokens) | Peak $\|\hat{\mathbf{v}}_3\|_\infty$ | Kurtosis | $\Delta\text{NLL}$ (All) | $\Delta\text{NLL}$ (Top-10% Hard) | Marginal Quant Overhead |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clean_bf16` (unmodified) | `32.30` | `598.7` | `+0.0000` | `+0.0000` | — |
| `clean_fp4_messages` (standard NVFP4) | `32.30` | `598.7` | **`+0.1885`** | **`+1.0307`** | **`+0.1885`** *(breaks code: `prints 10`)* |
| `clean_int4_messages` (standard INT4) | `32.30` | `598.7` | **`+0.4243`** | **`+2.0711`** | **`+0.4243`** |
| `naive_delete_top10_bf16` (no bias fold) | `6.04` | `4.9` | `+0.4376` | `+1.9677` | *(breaks model!)* |
| **`surgical_fold_d2027_bf16`** ($d_{2027}$ folded) | `27.20` | `408.2` | **`+0.0006`** | `+0.0414` | — |
| **`surgical_fold_top10_bf16`** (Top-10 folded) | **`6.04`** | **`4.9`** | **`+0.0405`** | **`+0.1437`** | — *(Gaussian-like kurtosis!)* |
| **`surgical_fold_top10_fp4_messages`** | **`6.04`** | **`4.9`** | **`+0.0416`** | **`+0.1641`** | **`+0.0011` (`171×` smaller!)** |
| **`surgical_fold_top10_int4_messages`** | **`6.04`** | **`4.9`** | **`+0.0462`** | **`+0.1584`** | **`+0.0057` (`74×` smaller!)** |

Deleting Top-10 with closed-form bias folding restores exact `E, A, B, D, C` logic and step-by-step Python code tracing under **NVFP4** where standard NVFP4 failed (`prints 10`).

### 11B. Unrolling to $T = 1\dots9$ Reveals a Modulo-3 Pipeline Limit Cycle & $T=4$ Stabilization

Unrolling `Inkling-2-Mini` past $T=5$ all the way to **$T=9$** (Panel B) reveals that it does *not* diverge chaotically—it executes a **period-3 pipeline cycle**:
- **Cycle 1 ($T=1, 2, 3$):** `1.5516 → 1.2995 → 0.8741` (`L13 Q β₃: —, 1.000, 1.000`)
- **Cycle 2 ($T=4, 5, 6$):** `1.2100 → 1.1123 → 0.9426` (`L13 Q β₃: 0.201, 1.000, 0.996`)
- **Cycle 3 ($T=7, 8, 9$):** `1.1896 → 1.1010 → 0.9615` (`L13 Q β₃: 0.432, 1.000, 0.995`)

Every Coda-aligned multiple of 3 ($T = 3, 6, 9$) snaps back below `0.96` NLL, and a `0.9·p(T=3) + 0.1·p(T=6)` two-cycle ensemble nudges slightly *below* $T=3$ (`0.8728`, `-0.0013` nats). Meanwhile, **Damped Jacobi (`α=0.5` + $d_{2027}$ clamp)** cuts **88% of the $T=4$ out-of-phase crash** (`1.2100 → 0.9143`, `β₃ = 0.9998`).

---

## 12. Phase 4 — Low-Rank Dynamic Reasoning Subspace in `MessageGate` & Subspace Phase Switch

Finally, in [exp11_dynamic_gate_svd_and_oscillator.py](exp11_dynamic_gate_svd_and_oscillator.py) ([exp11_dynamic_svd_and_oscillator.json](results/exp11_dynamic_svd_and_oscillator.json)), we isolated the **dynamic** reasoning circuit inside `MessageGate` and tested *why* Layer 18 flips sign in Loop 3:

![Dynamic MessageGate SVD Curve and Subspace Phase Switch](results/figures/fig10_dynamic_svd_and_oscillator.png)

- **Just $r = 4$ dynamic PCA directions capture 92.6% of hard-token gating (Panel A):** Projecting $\mathbf{z} - \bar{\mathbf{z}} \in \mathbb{R}^{64}$ onto its top-$r$ principal components cuts Top-10% hard-token $\Delta\text{NLL}$ from `+0.2137 (r=0)` → `+0.1030 (r=1)` → `+0.0416 (r=2)` → **`+0.0159 (r=4)`** → `+0.0079 (r=16)`. Behaviorally, `r = 8` fully restores clean step-by-step math (`$33.30`) and logic derivations, while exact 3-variable coin tracking requires the higher-rank tail (`r > 16`).
- **Loop 3's sign-flip is a sharp state-subspace phase switch, NOT amplitude saturation (Panel B):** Scaling Loop 1's cross-loop message amplitude (`λ = 0 → 2.5`) *never* flips Layer 18 negative (`+57` to `+85`). Instead, linearly interpolating along the Loop 1 → Loop 2 state vector `(1−α)·m_L1 + α·m_L2` triggers a razor-sharp **nonlinear threshold switch between `α = 0.50 (+33.9)` and `α = 0.75 (-55.2)`** (`α = 1.0: -68.6`).
- **Per-loop algorithmic emergence ($T=1 \to 2 \to 3$):** On `Inkling-2-Mini`, $T=1$ echoes/stalls on all 5 reasoning tasks (`347 * 29 = 347 * 29...`), $T=2$ attempts approximate structure with arithmetic errors (`347 * 29 = 8,023`, `sum = 17`), and **$T=3$ cleanly resolves exact multi-step reasoning (`10,063`, `20`, `$33.30`, `E,A,B,D,C`)**. By contrast, `Varloop` already computes `347 * 29 = 10,410 - 347 = 10,063` at **$T=1$**—confirming variable-depth training front-loaded computation into Pass 1.

---

## 13. Phase 5 — MoE Expert Loop Specialization: The 62-Expert Layer 18 "Loop-3 Exit Door"

To understand *how* the looped MoE core itself operates across Loops 1–3—and why fixed-$T=3$ `Inkling-2-Mini` exhibits a modulo-3 pipeline cycle ($T=3,6,9$) while `TML-d24-varloop-research` smoothly generalizes to $T=1\dots6$—we analyzed all **1,536 core MoE experts** (`12` core layers × `128` experts, top-8 routed) across all 20 passages in [exp12_moe_loop_specialization.py](exp12_moe_loop_specialization.py) ([exp12_moe_loop_fixed.json](results/exp12_moe_loop_fixed.json), [exp12_moe_loop_varloop.json](results/exp12_moe_loop_varloop.json)):

![MoE Loop Specialization: 62-Expert Layer 18 Exit Door and 6x6 Router Matrices](results/figures/fig11_moe_loop_specialization.png)

1. **Shared iterative refinement through Layers 7–14, then a 62-expert "Loop-3 Exit Door" at Layer 18 (Panel A):**
   - In `Inkling-2-Mini`, Layers 7–14 are genuinely **loop-agnostic / shared** (`60%–71%` per-token top-8 expert reuse across loops; `NMI = 0.008–0.031`).
   - Starting at Layer 15 (`4` specialists) → Layer 16 (`8`) → Layer 17 (`15`), specialization explodes at **Layer 18 (`GF18` — the exact same layer that writes `-71.6` to $d_{2027}$!)**: **`62 / 128` experts (`48.4%`!) are Loop-3-only specialists** (purity `≥ 70%`; `NMI = 0.467`; per-token `L1↔L3` expert overlap crashes to **`20%`**!). Across all 1,536 core experts, `Inkling-2-Mini` allocates `109` Loop-3 specialists (`71` at `≥ 85%` purity) vs only `12` Loop-1 and `8` Loop-2 specialists.
   - In **`TML-d24-varloop-research`**, that entire Loop-3 Exit Door disappears: **`1,493 / 1,536` core experts are shared**, Layer 18 has only **`2` Loop-3 specialists** (`NMI = 0.078`, `L1↔L3` overlap = **`77%`**!).
2. **The $6 \times 6$ MoE router cosine matrix solves the Modulo-3 cycle vs. Fixed-Point contrast (Panels B & C):**
   - **`Inkling-2-Mini` (Fixed $T=3$):** Unrolling to $T=6$ creates a crisp **period-3 diagonal stripe** inside the MoE router: Loop 4 snaps back to Loop 1 (`cos = 0.895`), Loop 5 snaps back to Loop 2 (`cos = 0.955`), and **Loop 6 snaps back to Loop 3's 62-expert Exit Door (`cos = 0.9833`!)**.
   - **`Varloop` ($T=1\dots5$):** Loops 3, 4, 5, and 6 converge to a **fixed-point attractor (`cos = 0.9940–0.9992`)**.
3. **Causal MoE routing-freeze verification:**
   - Freezing Loops 2 & 3 to use **Loop 1's exact top-8 experts & router weights** (`freeze_all_to_L1_routing`) while keeping attention, cross-loop messages, and `MessageGate` intact costs **`ΔNLL = +0.1184` (`+0.7326` on Top-10% hardest loop-gain tokens, `17.5%` of total loop gain)**, concentrated in Block 3 (`+0.0821` vs `+0.0348` in Block 2), and breaks direct logic (`E B D C A?`).
   - Crucially, **82.5% of `Inkling-2-Mini`'s `+0.6775` loop gain *still survives* with MoE routing frozen to Loop 1**: the model is *not* merely cheating by unrolling 3 disjoint MoEs—it performs genuine shared iterative refinement across Loops 1–3, then opens a **62-expert Loop-3 Exit Door at Layer 18** (`swap_L2_L3_routing` also cuts Layer 18's `-71.62` write in half to `-36.35`, and ablating Loop-3 specialists hurts **2.6×** more than ablating matched shared experts: `+0.0223` vs `+0.0086`).

---

## 14. Direct Audit of Goodfire's *"Reading from $d_{2027}$ in Later Loops"* (Figures 4, 6, 8 & Sequence Attention)

Returning directly to Goodfire's exact cross-loop attention analyses (**Figure 4** information shares $s_w$, **Figure 6** writer-reader cosine pairs, and **Figure 8** cross-loop block attention $\beta_3$), we ran [exp13_goodfire_reading_d2027_audit.py](exp13_goodfire_reading_d2027_audit.py) ([exp13_goodfire_reading_audit.json](results/exp13_goodfire_reading_audit.json)):

![Direct Counterfactual Audit of Goodfire Figures 4, 6, and Later-Loop Sequence Attention](results/figures/fig12_goodfire_reading_audit.png)

1. **Counterfactual replay of Goodfire's Figure 4 ($s_w$) & Figure 8 ($\beta_3$) (Panel A):**
   - Clean Loop 2 mean shares across all 48 readers: `s_curr = +0.633`, `s_prev_B2 = +0.057`, `s_prev_B3 = +0.310` (total previous-loop share `= 0.367`).
   - Zeroing Layer 18's write (`zero_L18_write`, Goodfire's Figure 7 writer) leaves Figure 4 (`+0.649 / +0.059 / +0.292`) and Figure 8 (`L13 Q β₃ = 1.000`, `L7 Q β₃ = 0.780` vs `0.804`) almost untouched (`ΔNLL = -0.0013`).
   - In `keys_only_flip` (Goodfire's Figure 8 routing path), $\beta_3$ drops `0.850 → 0.597` (`L13 Q: 1.000 → 0.226`), **substituting Block 2 (`+0.057 → +0.149`) for Block 3 (`+0.310 → +0.216`)** while keeping total previous-loop flow identical (`0.365` vs `0.367`, `ΔNLL = +0.0259`).
   - **Important blind spot in Goodfire's Figure 4 metric:** Under `gate_only_flip` (`ΔNLL = +0.2758`) and `b2b3_gate_flip` (`+0.5143`), Goodfire's share $s_{\text{prev,B3}} = (\mathbf{c}_{\text{B3}}\cdot \mathbf{x}') / \|\mathbf{x}'\|^2$ stays deceptively positive (`+0.275`) even while $\boldsymbol{\gamma}$ flips sign (`|Δγ| = 1.39`), because $(\boldsymbol{\gamma}\odot \mathbf{m})\cdot(\boldsymbol{\gamma}\odot \mathbf{m}) = \|\boldsymbol{\gamma}\odot\mathbf{m}\|^2 > 0$ regardless of the sign of $\boldsymbol{\gamma}$! Restoring 1 static bias (`b2b3_gate_flip_rescue`) snaps Figure 4 right back to `+0.635 / +0.057 / +0.308` (`ΔNLL = +0.0024`).
2. **Exact audit & causal ablation of Goodfire's Figure 6 ("3,490 High-Cosine Writer-Reader Pairs") (Panel B):**
   - Scanning all **3.5M** MoE down-proj columns × 48 cross-loop readers at $|\cos| > 0.30$ yields `259` pairs, with **`253 / 259` (`97.7%`) in Layer 18** (`64` unique neurons).
   - For **Layer 18 → Layer 13**, **80% of the pairs (`15 → 3`) vanish when coordinate $d_{2027}$ is removed** (`15 → 2` without Top-5).
   - **Causally ablating ALL 64 of Goodfire's Figure 6 Layer-18 "tagging neurons"** in Loops 1 & 2 (or all 3 loops) does almost nothing: **`ΔNLL = +0.0017`, `KL = 0.0011`, `Top-1 = 99.16%`, `L13 Q β₃ = 1.0000` (unchanged!)**, `mean β₃ = 0.8412`.
3. **Later-loop *sequence self-attention* & *within-loop depth-wise attention* ($\alpha$) shifts (Panel C):**
   - Measuring exact Total Variation (`TV`) and entropy shifts (`ΔH`) of token-to-token self-attention across Loops 2 & 3 (`GF7, GF12, GF13, GF18`):
     - `zero_d2027`: `TV = 0.115`, `ΔH = +0.027`, `Depth-α TV = 0.022`
     - `keys_only_flip`: `TV = 0.128`, `ΔH = +0.053`, `Depth-α TV = 0.042`
     - **`gate_only_flip` (with $\beta_3$ frozen 100% clean!):** **`TV = 0.307` (`2.4×` larger — `0.400` at Layer 12, `0.315` at Layer 13!), `ΔH = +0.269 nats` (`5.1×` larger entropy blowup!), `Depth-α TV = 0.066`!**
   - Even inside later-loop **token-to-token self-attention**, $d_{2027}$'s dominant causal lever is the `q/k/v_message_gate` controller, not cross-loop block routing $\beta_3$.

---

## 15. Summary Verdict on Goodfire's Claims

| Goodfire Claim | Counterfactual Verdict | Complete Evidence (Phases 1–4) |
| :--- | :--- | :--- |
| $d_{2027}$ is a massive outlier (`+32.4`, 46% sq-norm) written by L18 (`+/+/-`) and top contributor to L13's gap | **Confirmed (descriptive) + mechanism found** | Exact match (`+32.40`, `45.64%`). Driven by a **`72.5×` median weight on channel `2027` in `layers.17.mlp_sconv`** (`44.25` in `attn_sconv`) magnifying mild `+22.5/+11.2/-9.6` MoE drift. |
| $d_{2027}$ coordinates cross-loop block routing ($\beta_3$: telling future loops to read Block 3) | **Largely overstated / secondary** | Keys-only zeroing gives `+0.004`; flipping gives `+0.028` (B3) / `+0.0003` (B2+B3). Zeroing **Top-1,000** global routing dims gives only `+0.076` (`β₃ = 0.47`). `Gate-Flip` beats `Keys-Flip` **9.0×** on Top-10% hardest loop tokens. |
| *What $d_{2027}$ actually does causally* | **Constant `bias=False` DC wire for `MessageGate`!** | Adding 1 static constant rescues **99.7%–99.8% of flip KL** and **8/8 free-form + CoT tasks**. Analytic `bias=True` folding + deleting Top-10 drops kurtosis `599 → 4.9` and cuts **NVFP4 / INT4 quantization overhead by `171×` / `74×`**. (Meanwhile, a rank-4 dynamic PCA subspace handles token-specific gating.) |
| Layer 18 cleans up $d_{2027}$ in Loop 3 because no further loops remain before the Coda | **Causally inert for Coda; part of a modulo-3 pipeline cycle** | Coda Layers 19–20 crush `mlp_sconv[2027]` to Rank `#2303–#2304 / 2304`; pasting `+32.4` into Coda gives `KL = 0.0037`. Unrolling $T=1\dots9$ shows a **modulo-3 cycle (`T=3, 6, 9`)**, and sibling `Varloop` (`cos = 0.80–0.999`) shrinks $d_{2027}$ to `1.23%` with zero Loop 3 flip. |

### Reproducibility & Code Artifacts
- Instrumentation & path-patching harness: [inkling_harness.py](inkling_harness.py) | Prompts: [prompts.py](prompts.py)
- **Phase 1:** [exp1_replicate_and_verify.py](exp1_replicate_and_verify.py) → [exp1_replication.json](results/exp1_replication.json) | [exp2_causal_suite.py](exp2_causal_suite.py) → [exp2_causal_suite.json](results/exp2_causal_suite.json) | [exp3_fast_generations.py](exp3_fast_generations.py) → [exp3_weights.json](results/exp3_weights.json), [exp3_generations.json](results/exp3_generations.json) | [exp4_deep_mechanisms.py](exp4_deep_mechanisms.py) → [exp4_deep_mechanisms.json](results/exp4_deep_mechanisms.json)
- **Phase 2:** [exp5_implicit_bias_and_loop_gain.py](exp5_implicit_bias_and_loop_gain.py) → [exp5_implicit_bias_and_loop_gain.json](results/exp5_implicit_bias_and_loop_gain.json) | [exp6_loop_clock_and_routing_curve.py](exp6_loop_clock_and_routing_curve.py) → [exp6_loop_clock_and_routing_curve.json](results/exp6_loop_clock_and_routing_curve.json) | [exp7_varloop_comparison.py](exp7_varloop_comparison.py) → [exp7_varloop_comparison.json](results/exp7_varloop_comparison.json)
- **Phase 3 & 4:** [exp8_adversarial_dissection.py](exp8_adversarial_dissection.py) → [exp8_adversarial_dissection.json](results/exp8_adversarial_dissection.json) | [exp9_varloop_stress_test.py](exp9_varloop_stress_test.py) → [exp9_varloop_stress_test.json](results/exp9_varloop_stress_test.json) | [exp10_outlier_surgery_and_T456_unlock.py](exp10_outlier_surgery_and_T456_unlock.py) → [exp10_outlier_surgery_and_T456.json](results/exp10_outlier_surgery_and_T456.json) | [exp11_dynamic_gate_svd_and_oscillator.py](exp11_dynamic_gate_svd_and_oscillator.py) → [exp11_dynamic_svd_and_oscillator.json](results/exp11_dynamic_svd_and_oscillator.json)
- **Phase 5 (MoE Loop Specialization & Goodfire Figs 4/6/8 Audit):** [exp12_moe_loop_specialization.py](exp12_moe_loop_specialization.py) → [exp12_moe_loop_fixed.json](results/exp12_moe_loop_fixed.json), [exp12_moe_loop_varloop.json](results/exp12_moe_loop_varloop.json) | [exp13_goodfire_reading_d2027_audit.py](exp13_goodfire_reading_d2027_audit.py) → [exp13_goodfire_reading_audit.json](results/exp13_goodfire_reading_audit.json)
- Figures & Interactive Explorer: [make_figures.py](make_figures.py) | [make_phase2_figures.py](make_phase2_figures.py) | [make_phase34_figures.py](make_phase34_figures.py) | [make_fig11_moe.py](make_fig11_moe.py) | [make_fig12_goodfire_audit.py](make_fig12_goodfire_audit.py) | [build_interactive_explorer.py](build_interactive_explorer.py)
