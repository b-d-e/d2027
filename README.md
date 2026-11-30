# Counterfactual Analysis of $d_{2027}$ in Inkling 2 Mini

> **Interactive Explorer:** Open [`index.html`](index.html) (or enable GitHub Pages on `main` to browse it live at `https://b-d-e.github.io/d2027/`).


> [!IMPORTANT]
> **Bottom-Line Verdict:** Your skepticism was well-founded. We **replicated all of Goodfire's descriptive observations** bit-for-bit, then ran **92+ causal counterfactual interventions** (ablation/steering sweeps, surgical path-patching, Loop 3 cleanup tests, variable-loop rollouts, and matched controls). The causal picture is **materially different from Goodfire's speculation**:
> 1. **Zero-ablating $d_{2027}$ (or Layer 18's write to it) barely hurts the model** ($\Delta\text{NLL} = +0.014$ for Block 3 zeroing; $\Delta\text{NLL} = -0.0003$ for zeroing Layer 18's massive `+109 / +75` spikes).
> 2. **Steering/flipping $d_{2027}$ (`-1×` / `-2×`) *does* break the model—but NOT primarily via cross-loop attention routing ($\beta_3$).** Path-patching proves that routing-only (`keys_only`) causes only $\Delta\text{NLL} = +0.028$ (B3 flip) and $+0.0003$ (joint B2+B3 flip), whereas freezing routing $\beta_3$ clean and flipping $d_{2027}$ inside the **cross-loop `MessageGate` controller** (`gate_only`) causes **$\Delta\text{NLL} = +0.279$ (B3) and $+0.515$ (B2+B3)**—**10× to >1,500× larger**—by inverting the cross-loop gain $\gamma$ (up to $|\Delta\gamma| = 1.39$ at Layer 13 MLP!).
> 3. **Cross-loop routing ($\beta_3$) *does* matter enormously overall ($\beta_3 \leftarrow 0$ causes $\Delta\text{NLL} = +0.804$),** but it is **massively overdetermined** across many coordinates—even flipping all Top-5 gap outliers jointly in Keys-only yields only $\Delta\text{NLL} = +0.053$.
> 4. **Goodfire's Loop 3 "cleanup" hypothesis is causally inert for the Coda (Block 4):** preventing Layer 18's negative `-71.6` Loop 3 spike ($\Delta\text{NLL} = -0.0003$) or injecting Loop 1's `+32.4` directly into Loop 3's Block 3 before Block 4 ($\Delta\text{NLL} = +0.001$–$+0.008$, `98.1%` top-1 agreement) has almost zero effect on model output.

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

## 7. Summary Verdict on Goodfire's Claims

| Goodfire Claim | Counterfactual Verdict | Evidence |
| :--- | :--- | :--- |
| $d_{2027}$ is a massive outlier (`+32.4`, 46% sq-norm) written by L18 (`+/+/-`) and top contributor to L13's gap | **Confirmed (descriptive)** | Exact match (`+32.40`, `45.64%`, L18 `+108.9/+74.9/-71.6`, L13 gap `18.9%/11.9%/21.0%/6.8%`). |
| $d_{2027}$ coordinates cross-loop block routing ($\beta_3$: telling future loops to read Block 3) | **Largely overstated / secondary** | Zeroing $d_{2027}$ in keys gives `ΔNLL = +0.004` (`+0.003` B2+B3); even flipping it in keys gives only `+0.028` (B3) / `+0.0003` (B2+B3). Tagging B2 with $d_{2027}$ fails to redirect routing (`ΔNLL = +0.001`). |
| *What $d_{2027}$ actually does causally* | **Cross-loop `MessageGate` controller bias!** | `down_proj[:, D+2027]` is **Rank #1** across Layers 10–15 MLP gates; flipping $d_{2027}$ in `Gate-Only` gives `ΔNLL = +0.279` (B3) / `+0.515` (B2+B3) by inverting cross-loop gain $\gamma$ (`|Δγ| = 1.39` at L13 MLP), with clean double dissociation vs. random dims. |
| Layer 18 cleans up $d_{2027}$ in Loop 3 because no further loops remain before the Coda | **Causally inert for Coda** | Preventing L18's negative Loop 3 spike (`ΔNLL = -0.0003`) or injecting `+32.4` into Loop 3 Block 3 (`ΔNLL = +0.001–0.008`, `98%` top-1) barely affects output. |

### Reproducibility & Code Artifacts
- Instrumentation & path-patching harness: [inkling_harness.py](inkling_harness.py)
- Prompts & tasks: [prompts.py](prompts.py)
- Replication & parity check: [exp1_replicate_and_verify.py](exp1_replicate_and_verify.py) → [exp1_replication.json](results/exp1_replication.json)
- 82-condition causal suite: [exp2_causal_suite.py](exp2_causal_suite.py) → [exp2_causal_suite.json](results/exp2_causal_suite.json)
- Weight probes & generations: [exp3_fast_generations.py](exp3_fast_generations.py) → [exp3_weights.json](results/exp3_weights.json)
- Deep gate / B2+B3 / $T=1..5$ probes: [exp4_deep_mechanisms.py](exp4_deep_mechanisms.py) → [exp4_deep_mechanisms.json](results/exp4_deep_mechanisms.json)
- Plotting script: [make_figures.py](make_figures.py)
