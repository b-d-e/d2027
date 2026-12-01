"""Generate 3 publication-grade figures for Phase 3 & Phase 4 (fig8, fig9, fig10)."""

import json
import shutil
from pathlib import Path
from safetensors import safe_open
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES_DIR = Path("/homes/48/be/inkling_d2027_interp/results")
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR = Path("/homes/48/be/.gemini/antigravity-cli/brain/69fdcda7-e12c-46f0-986c-8b29ef188d80")
FIXED_DIR = Path("/homes/48/be/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195")

plt.rcParams.update({
    "font.size": 10.3,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

exp8 = json.load(open(RES_DIR / "exp8_adversarial_dissection.json"))
exp10 = json.load(open(RES_DIR / "exp10_outlier_surgery_and_T456.json"))
exp11 = json.load(open(RES_DIR / "exp11_dynamic_svd_and_oscillator.json"))


def save_fig(fig, name: str):
    p1 = FIG_DIR / name
    p2 = ART_DIR / name
    fig.savefig(p1, dpi=220, bbox_inches="tight")
    shutil.copy2(p1, p2)
    plt.close(fig)
    print(f"Saved {p1} and {p2}")


# ============================================================
# Figure 8: Hidden 72.5x sconv Amplifier (8A) + RMSNorm Compensation (8B)
# ============================================================
idx_map = json.load(open(FIXED_DIR / "model.safetensors.index.json"))["weight_map"]
by_file = {}
for l in range(24):
    k = f"model.llm.layers.{l}.mlp_sconv.weight"
    by_file.setdefault(idx_map[k], []).append((l, k))

mlp_sconv_ratios = [0.0] * 24
mlp_sconv_ranks = [0] * 24
for fn, items in by_file.items():
    with safe_open(FIXED_DIR / fn, framework="pt", device="cpu") as f:
        for l, k in items:
            w = f.get_tensor(k).float().reshape(2304, -1)
            n = w.norm(dim=-1)
            mlp_sconv_ratios[l] = (n[2027] / n.median()).item()
            mlp_sconv_ranks[l] = int((n > n[2027]).sum().item()) + 1

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.3, 1.0]})

layers = np.arange(1, 25)
cols_l = ["#7F8C8D" if l <= 6 else ("#C0392B" if l <= 18 else "#2980B9") for l in layers]
bars = ax1.bar(layers, mlp_sconv_ratios, color=cols_l, edgecolor="black", lw=0.45, width=0.74)
ax1.axvspan(6.5, 18.5, color="#FDEDEC", alpha=0.45, zorder=0, label="Looped Core (L7–L18)")
ax1.set_xticks(range(1, 25, 1))
ax1.set_xticklabels([f"{l}" for l in range(1, 25)], fontsize=8.2)
ax1.set_xlabel("Model Layer (1-indexed; L7–L18 = Looped Core, L19–L24 = Coda)")
ax1.set_ylabel("mlp_sconv[2027] Weight Norm / Median")
ax1.set_ylim(0, 84)
ax1.set_title("A. Hidden 72.5× sconv Amplifier at Layer 18 (& Coda Suppression)")
ax1.annotate("Layer 18: 72.5× median (#1/2304)!\nTurns -9.6 MoE → -40.0 spike",
             xy=(18, 72.46), xytext=(9.2, 62),
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#C0392B", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.2),
             fontsize=8.2, fontweight="bold", color="#922B21")
ax1.annotate("L19–20 Coda:\n#2303 & #2304\n(0.07× median!)",
             xy=(20, 0.5), xytext=(19.1, 33),
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#2980B9", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#2980B9", lw=1.2),
             fontsize=8.0, fontweight="bold", color="#1B4F72")

# Panel B: RMSNorm compensation + BOS vs Non-BOS
rc = exp8["part_8c_rmsnorm_and_x_vs_m"]["rmsnorm_compensation"]
pa = exp8["part_8a_token_pos_audit"]
b_lbls = [
    "BOS-Only Flip\n(pos = 0)",
    "Non-BOS Flip\n(pos ≥ 1)",
    "Zero d₂₀₂₇\n(Free RMS)",
    "Zero d₂₀₂₇\n(Frozen RMS: 2.8×!)",
    "Zero Top-10\n(Free RMS)",
    "Zero Top-10\n(Frozen RMS: 2.7×!)",
]
b_vals = [
    pa["causal_bos_only_flip_in_gate"]["delta_nll"],
    pa["causal_non_bos_flip_in_gate"]["delta_nll"],
    rc["zero_d2027_free_rms_in_gate"]["delta_nll"],
    rc["zero_d2027_frozen_rms_in_gate"]["delta_nll"],
    rc["zero_top10_free_rms_in_gate"]["delta_nll"],
    rc["zero_top10_frozen_rms_in_gate"]["delta_nll"],
]
b_cols = ["#27AE60", "#C0392B", "#5DADE2", "#1F618D", "#F5B041", "#B9770E"]
yb = np.arange(len(b_lbls))
bars2 = ax2.barh(yb, b_vals, color=b_cols, edgecolor="black", lw=0.5, height=0.64)
ax2.set_yticks(yb)
ax2.set_yticklabels(b_lbls, fontsize=8.4)
ax2.invert_yaxis()
ax2.set_xlabel("Next-token ΔNLL (nats)")
ax2.set_xlim(0, 0.68)
ax2.set_title("B. Not a BOS Sink + 2.8× RMSNorm Compensation")
for b, v in zip(bars2, b_vals):
    ax2.text(v + 0.012, b.get_y() + b.get_height()/2, f"+{v:.4f}", va="center", fontsize=8.2, fontweight="bold")

fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig8_sconv_and_rmsnorm.png")

# ============================================================
# Figure 9: Constructive Outlier-Removal Surgery (FP4/INT4 Win) + Modulo-3 Depth Cycle (T=1..9)
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9), gridspec_kw={"width_ratios": [1.15, 1.05]})

s10 = exp10["part_10a_outlier_surgery"]["eval_20_passages"]
s_keys = [
    "naive_delete_top10_bf16",
    "clean_int4_messages",
    "clean_fp4_messages",
    "surgical_fold_d2027_fp4_messages",
    "surgical_fold_top10_bf16",
    "surgical_fold_top10_fp4_messages",
    "surgical_fold_top10_int4_messages",
]
s_lbls = [
    "Naive Delete Top-10 (bf16)\n[no bias fold — breaks!]",
    "Standard INT4 Messages\n[+32.4 hogs dynamic range]",
    "Standard NVFP4 Messages\n[+32.4 hogs dynamic range]",
    "Fold d₂₀₂₇ → bias + NVFP4\n[3.0× lower FP4 loss]",
    "Fold Top-10 → bias (bf16)\n[kurtosis 599 → 4.9!]",
    "Fold Top-10 → bias + NVFP4\n[171× lower quant overhead!]",
    "Fold Top-10 → bias + INT4\n[74× lower quant overhead!]",
]
s_vals = [s10[k]["delta_nll"] for k in s_keys]
s_cols = ["#7F8C8D", "#922B21", "#E74C3C", "#E67E22", "#2980B9", "#27AE60", "#1E8449"]
ys = np.arange(len(s_lbls))
bs1 = ax1.barh(ys, s_vals, color=s_cols, edgecolor="black", lw=0.5, height=0.65)
ax1.set_yticks(ys)
ax1.set_yticklabels(s_lbls, fontsize=8.1)
ax1.invert_yaxis()
ax1.set_xlabel("Next-token ΔNLL vs. Clean bf16 (nats)")
ax1.set_xlim(0, 0.54)
ax1.set_title("A. Zero-Training Bias-Folding Surgery Fixes 4-Bit Quantization")
for b, v in zip(bs1, s_vals):
    ax1.text(v + 0.008, b.get_y() + b.get_height()/2, f"+{v:.4f}", va="center", fontsize=8.1, fontweight="bold")

# Panel B: Modulo-3 Depth Cycle (T=1..9) & T=4..6 Stabilizations
d10 = exp10["part_10b_T456_unlock"]
t_unmod = [1, 2, 3, 4, 5, 6, 7, 8, 9]
nll_unmod = [
    d10["T1_baseline"]["nll_all"],
    d10["T2_baseline"]["nll_all"],
    d10["T3_baseline"]["nll_all"],
] + [d10["unmodified"][f"T={t}"]["nll_all"] for t in range(4, 10)]

t_sub = [3, 4, 5, 6]
nll_anchor = [d10["T3_baseline"]["nll_all"]] + [d10["anchor_clock_k250"][f"T={t}"]["nll_all"] for t in (4, 5, 6)]
nll_jacobi = [d10["T3_baseline"]["nll_all"]] + [d10["damped_jacobi_0.5"][f"T={t}"]["nll_all"] for t in (4, 5, 6)]

ax2.plot(t_unmod, nll_unmod, "o-", color="#C0392B", lw=2.3, ms=6.2, label="Unmodified (T=1..9: period-3 cycle!)")
ax2.plot(t_sub, nll_anchor, "s--", color="#2980B9", lw=2.1, ms=5.8, label="Anchor Loop-Clock (k=250)")
ax2.plot(t_sub, nll_jacobi, "^-", color="#27AE60", lw=2.3, ms=6.5, label="Damped Jacobi (α=0.5 + d₂₀₂₇ clamp)")
ax2.axhline(d10["T3_baseline"]["nll_all"], color="#2C3E50", ls=":", lw=1.2)
for tc in (3, 6, 9):
    ax2.axvline(tc, color="#BDC3C7", ls="--", lw=0.8, zorder=0)
ax2.set_xticks(t_unmod)
ax2.set_xlabel("Loop Depth T (vertical dashed = modulo-3 Coda-aligned phases)")
ax2.set_ylabel("Next-token NLL (nats, 2,865 tokens)")
ax2.set_ylim(0.82, 1.66)
ax2.annotate("Cuts 88% of T=4 crash!\n(1.210 → 0.914)", xy=(4, nll_jacobi[1]), xytext=(4.55, 0.855),
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#27AE60", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#27AE60", lw=1.2), fontsize=8.0, fontweight="bold", color="#1E8449")
ax2.set_title("B. Modulo-3 Pipeline Cycle (T=3, 6, 9) & T=4 Stabilization")
ax2.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.95)

fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig9_outlier_surgery_fp4_int4.png")

# ============================================================
# Figure 10: Dynamic MessageGate SVD Curve (11A) + Phase-Switch Extrapolation (11B)
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.7))

rc11 = exp11["part_11a_dynamic_gate_svd"]["rank_curve"]
rs = [0, 1, 2, 4, 8, 16, 32, 64]
dnll_all = [rc11[f"r={r}"]["delta_nll_all"] for r in rs]
dnll_hard = [rc11[f"r={r}"]["delta_nll_top10_hard"] for r in rs]
x_pos = np.arange(len(rs))

ax1.plot(x_pos, dnll_hard, "o-", color="#C0392B", lw=2.4, ms=6.5, label="Top-10% Hardest Loop-Gain Tokens")
ax1.plot(x_pos, dnll_all, "s-", color="#2980B9", lw=2.2, ms=6.0, label="All 2,865 Eval Tokens")
ax1.set_xticks(x_pos)
ax1.set_xticklabels([str(r) for r in rs])
ax1.set_xlabel("Dynamic PCA/SVD Rank r Kept in MessageGate (out of 64)")
ax1.set_ylabel("Next-token ΔNLL vs. Full Rank r=64")
ax1.set_ylim(-0.008, 0.24)
ax1.annotate("Just r=4 dynamic PCs recover\n92.6% of hard-token gating!\n(and r=8 restores step-by-step math)",
             xy=(3, dnll_hard[3]), xytext=(2.6, 0.115),
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#C0392B", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.2),
             fontsize=8.1, fontweight="bold", color="#922B21")
ax1.set_title("A. Low-Rank Dynamic Reasoning Subspace in MessageGate")
ax1.legend(loc="upper right", fontsize=8.2)

# Panel B: State-Space Phase Switch vs Stream Amplitude
osc_amp = exp11["part_11b_negative_feedback_oscillator"]["stream_amplitude_sweep"]
osc_ext = exp11["part_11b_negative_feedback_oscillator"]["state_extrapolation_sweep"]

alphas = [x["alpha_L1_to_L2"] for x in osc_ext]
w_ext = [x["post_sconv_total_d2027"] for x in osc_ext]
lams = [x["lambda"] for x in osc_amp if x["lambda"] <= 1.5]
w_amp = [x["post_sconv_total_d2027"] for x in osc_amp if x["lambda"] <= 1.5]

ax2.plot(alphas, w_ext, "o-", color="#C0392B", lw=2.5, ms=6.5, label="Interpolate L1→L2 state direction α")
ax2.plot(lams, w_amp, "s--", color="#7F8C8D", lw=2.0, ms=5.8, label="Scale L1 message amplitude λ (no flip!)")
ax2.axhline(0, color="#333", ls=":", lw=1.2)
ax2.set_xlabel("Control Parameter (α along m_L2 − m_L1  vs.  amplitude scale λ)")
ax2.set_ylabel("Layer 18 Post-sconv Write to $d_{2027}$")
ax2.set_ylim(-90, 122)
ax2.annotate("Sharp nonlinear phase switch\nbetween α = 0.5 (+34) and 0.75 (-55)!",
             xy=(0.75, -55.2), xytext=(-0.42, -52),
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#C0392B", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.2),
             fontsize=8.1, fontweight="bold", color="#922B21")
ax2.set_title("B. Loop 3 Flip Is a Subspace Phase Switch, Not Amplitude Saturation")
ax2.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.95)

fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig10_dynamic_svd_and_oscillator.png")
print("All Phase 3 & 4 figures generated!")
