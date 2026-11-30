"""Generate 4 publication-grade figures for the Inkling-2-Mini D_2027 counterfactual analysis."""

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES_DIR = Path("/homes/48/be/inkling_d2027_interp/results")
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR = Path("/homes/48/be/.gemini/antigravity-cli/brain/69fdcda7-e12c-46f0-986c-8b29ef188d80")

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

exp1 = json.load(open(RES_DIR / "exp1_replication.json"))
exp2 = json.load(open(RES_DIR / "exp2_causal_suite.json"))["conditions"]
exp3w = json.load(open(RES_DIR / "exp3_weights.json"))
exp4 = json.load(open(RES_DIR / "exp4_deep_mechanisms.json"))


def save_fig(fig, name: str):
    p1 = FIG_DIR / name
    p2 = ART_DIR / name
    fig.savefig(p1, dpi=220, bbox_inches="tight")
    shutil.copy2(p1, p2)
    plt.close(fig)
    print(f"Saved {p1} and {p2}")


# ============================================================
# Figure 1: Steering Sweep + Surgical Path-Patching Decomposition
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.0, 1.25]})

# Panel A: Steering Sweep
scales_post = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
keys_post = [
    "A_postrms_scale_-2.0", "A_postrms_scale_-1.0", "A_postrms_scale_-0.5",
    "A_postrms_zero", "A_postrms_scale_+0.5", "baseline_clean",
    "A_postrms_scale_+1.5", "A_postrms_scale_+2.0",
]
dnll_post = [exp2[k]["delta_nll"] for k in keys_post]
b3_post = [exp2[k]["beta3_loop2_mean"] for k in keys_post]
l12_post = [exp2[k]["beta3_loop2_L12_GF13"][0] for k in keys_post]

scales_raw = [-2.0, -1.0, 0.0, 1.0, 2.0]
keys_raw = ["A_raw_scale_-2.0", "A_raw_scale_-1.0", "A_raw_zero", "baseline_clean", "A_raw_scale_+2.0"]
dnll_raw = [exp2[k]["delta_nll"] for k in keys_raw]

ax1.plot(scales_post, dnll_post, "o-", color="#C0392B", lw=2.3, ms=6.5, label="ΔNLL (post-RMSNorm)")
ax1.plot(scales_raw, dnll_raw, "s--", color="#E67E22", lw=1.8, ms=5.5, alpha=0.85, label="ΔNLL (pre-RMSNorm)")
ax1.axvline(0.0, color="#555555", ls=":", lw=1.2)
ax1.axvline(1.0, color="#27AE60", ls="--", lw=1.2, alpha=0.7)
ax1.annotate("Zero ablation\nΔNLL = +0.014", xy=(0.0, 0.014), xytext=(0.15, 0.12),
             arrowprops=dict(arrowstyle="->", color="#444", lw=1.0), fontsize=9, fontweight="bold")
ax1.annotate("Clean\n(1.0×)", xy=(1.0, 0.0), xytext=(1.08, 0.045), fontsize=8.5, color="#27AE60", fontweight="bold")
ax1.set_xlabel("Scale α applied to $d_{2027}$ in Block 3 (Loops 1 & 2)")
ax1.set_ylabel("Next-token ΔNLL (nats, lower = closer to clean)", color="#C0392B")
ax1.set_ylim(-0.02, 0.43)
ax1.set_title("A. $d_{2027}$ Steering Sweep: Zeroing is Mild, Flipping Hurts")

ax1_r = ax1.twinx()
ax1_r.spines["top"].set_visible(False)
ax1_r.plot(scales_post, b3_post, "^-", color="#2980B9", lw=1.7, ms=5, alpha=0.8, label="Mean β₃ (Loop 2)")
ax1_r.plot(scales_post, l12_post, "d:", color="#8E44AD", lw=1.6, ms=5, alpha=0.8, label="L13 Q β₃ (Loop 2)")
ax1_r.set_ylabel("Cross-loop attention β₃ on Block 3", color="#2980B9")
ax1_r.set_ylim(-0.05, 1.08)

lines1, labs1 = ax1.get_legend_handles_labels()
lines2, labs2 = ax1_r.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labs1 + labs2, loc="center right", bbox_to_anchor=(0.99, 0.58), fontsize=8.0, frameon=True, framealpha=0.94)

# Panel B: Path-Patching & Double Dissociation
p4a = exp4["part_4a_b2b3_and_rand"]
bar_labels = [
    "d₂₀₂₇ Flip (B3)\nKeys-Only (Routing)",
    "d₂₀₂₇ Flip (B3)\nStream-Only (Linear)",
    "d₂₀₂₇ Flip (B3)\nGate-Only (Controller)",
    "d₂₀₂₇ Flip (B3)\nValues-Only (Gate+Stream)",
    "d₂₀₂₇ Flip (B2+B3)\nKeys-Only (Routing)",
    "d₂₀₂₇ Flip (B2+B3)\nGate-Only (Controller)",
    "Rand d₂₀₅ (+32.4)\nGate-Only Control",
    "Rand d₂₀₅ (+32.4)\nStream-Only Control",
    "Direct Override\nForce β₃ = 0 (All)",
]
bar_vals = [
    exp2["B_keys_only_postrms_flip"]["delta_nll"],
    exp2["B_stream_only_postrms_flip"]["delta_nll"],
    exp2["B_gate_only_postrms_flip"]["delta_nll"],
    exp2["B_values_only_postrms_flip"]["delta_nll"],
    p4a["b2b3_postrms_flip_keys"]["delta_nll"],
    p4a["b2b3_postrms_flip_gate"]["delta_nll"],
    p4a["rand205_add+32_gate"]["delta_nll"],
    p4a["rand205_add+32_stream"]["delta_nll"],
    exp2["B_beta_force_0.0_all"]["delta_nll"],
]
bar_colors = [
    "#3498DB", "#95A5A6", "#E74C3C", "#C0392B",
    "#2980B9", "#922B21",
    "#16A085", "#1ABC9C",
    "#34495E",
]
y_pos = np.arange(len(bar_labels))
bars = ax2.barh(y_pos, bar_vals, color=bar_colors, edgecolor="black", linewidth=0.5, height=0.68)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(bar_labels, fontsize=8.6)
ax2.invert_yaxis()
ax2.set_xlabel("Next-token ΔNLL (nats)")
ax2.set_xlim(0, 0.93)
ax2.set_title("B. Path-Patching: $d_{2027}$ Acts via MessageGate, Not Routing β₃")
for b, v in zip(bars, bar_vals):
    ax2.text(v + 0.012, b.get_y() + b.get_height() / 2, f"+{v:.4f}", va="center", fontsize=8.5, fontweight="bold")

fig.tight_layout()
save_fig(fig, "fig1_steering_and_path_patching.png")

# ============================================================
# Figure 2: MessageGate Weight-Space Signature & Causal Gate Shifts
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6))

layers_gf = list(range(7, 19))  # Goodfire 1-indexed layers 7..18
gate_types = [("q_message_gate", "Q gate", "#2980B9"),
              ("k_message_gate", "K gate", "#27AE60"),
              ("v_message_gate", "V gate", "#8E44AD"),
              ("mlp_message_gate", "MLP gate", "#C0392B")]

for gn, lbl, col in gate_types:
    ratios = [exp3w["message_gates"][f"L{l-1}_GF{l}"][gn]["down_m_ratio_to_median"] for l in layers_gf]
    lw = 2.6 if gn == "mlp_message_gate" else 1.5
    alpha = 1.0 if gn == "mlp_message_gate" else 0.7
    ax1.plot(layers_gf, ratios, "o-", color=col, lw=lw, alpha=alpha, ms=5.5, label=lbl)
    if gn == "mlp_message_gate":
        for l, r in zip(layers_gf, ratios):
            rk = exp3w["message_gates"][f"L{l-1}_GF{l}"][gn]["down_m_rank"]
            if rk <= 5:
                ax1.annotate(f"#{rk}", (l, r), textcoords="offset points", xytext=(0, 7),
                             ha="center", fontsize=8.5, fontweight="bold", color="#C0392B")

ax1.axhline(1.0, color="#666", ls="--", lw=1.0, label="Median of 2,304 dims")
ax1.set_xticks(layers_gf)
ax1.set_xlabel("Core Loop Layer (Goodfire 1-indexed: Layers 7–18)")
ax1.set_ylabel("down_proj Col-Norm Ratio ($d_{2027}$ / Median)")
ax1.set_ylim(0.4, 4.95)
ax1.set_title("A. MessageGate Weights: $d_{2027}$ is Rank #1 Input to MLP Gates")
ax1.legend(loc="upper right", fontsize=8.5)

# Panel B: Per-layer Loop-2 MLP gate shifts under flip vs zero
pl = exp4["part_4b_gate_shifts"]["per_layer"]
dk_flip = [pl[f"flip_L2_layer{l-1}_mlp"]["mean_abs_dkappa"] for l in layers_gf]
dg_flip = [pl[f"flip_L2_layer{l-1}_mlp"]["mean_abs_dgamma"] for l in layers_gf]
dg_zero = [pl[f"zero_L2_layer{l-1}_mlp"]["mean_abs_dgamma"] for l in layers_gf]

x = np.arange(len(layers_gf))
w = 0.28
ax2.bar(x - w, dg_flip, width=w, color="#C0392B", label="|Δγ| (Message gain, $d_{2027}$ flip)")
ax2.bar(x, dk_flip, width=w, color="#E67E22", label="|Δκ| (Keep gate, $d_{2027}$ flip)")
ax2.bar(x + w, dg_zero, width=w, color="#5DADE2", label="|Δγ| (Message gain, $d_{2027}$ zero)")
ax2.set_xticks(x)
ax2.set_xticklabels([str(l) for l in layers_gf])
ax2.set_xlabel("Core Loop Layer (Goodfire 1-indexed: Layers 7–18)")
ax2.set_ylabel("Mean |Δ gate| across all 2,304 dims (Loop 2 MLP)")
ax2.set_ylim(0, 1.58)
ax2.annotate("L13 MLP: |Δγ| = 1.39\n(sign-inverts message!)", xy=(6 - w, 1.387), xytext=(1.5, 1.35),
             arrowprops=dict(arrowstyle="->", color="#922B21", lw=1.2), fontsize=9, fontweight="bold", color="#922B21")
ax2.set_title("B. Causal Gate Shift: Flipping $d_{2027}$ Inverts Cross-Loop Gain γ")
ax2.legend(loc="upper right", fontsize=8.3)

fig.tight_layout()
save_fig(fig, "fig2_message_gate_mechanism.png")

# ============================================================
# Figure 3: Loop 3 Cleanup Falsification & Extra-Loop Dynamics (T=1..5)
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1.05, 1.15]})

c_labels = [
    "L3: Zero Layer 18\nnegative spike",
    "L3: Zero v₃[2027]\nentering Coda",
    "L3: Inject +32.4\nCoda Keys-Only",
    "L3: Inject +32.4\nCoda Values-Only",
    "L3: Inject Loop 1\nv₃[2027] (raw)",
    "L3: Inject +32.4\n(post-RMSNorm)",
    "Ref: L1+L2 Zero\nLayer 18 spike",
    "Ref: L1+L2 Flip\nd₂₀₂₇ (Gate-Only)",
]
c_keys = [
    "C_L3_layer17_zero", "C_L3_coda_zero_postrms", "C_L3_coda_set+32_keys",
    "C_L3_coda_set+32_vals", "C_L3_coda_copyL1_raw", "C_L3_coda_set+32_postrms",
    "A_layer17_zero_L1L2", "B_gate_only_postrms_flip",
]
c_kl = [exp2[k]["kl"] for k in c_keys]
c_dnll = [exp2[k]["delta_nll"] for k in c_keys]
c_cols = ["#2ECC71"] * 6 + ["#3498DB", "#C0392B"]

y = np.arange(len(c_labels))
bars = ax1.barh(y, c_kl, color=c_cols, edgecolor="black", linewidth=0.5, height=0.65)
ax1.set_yticks(y)
ax1.set_yticklabels(c_labels, fontsize=8.6)
ax1.invert_yaxis()
ax1.set_xlabel("KL(clean || intervened) (nats)")
ax1.set_xlim(0, 0.45)
ax1.set_title("A. Loop 3 'Cleanup' Is Causally Inert for Coda (Block 4)")
for b, kl_v, dn_v in zip(bars, c_kl, c_dnll):
    ax1.text(kl_v + 0.006, b.get_y() + b.get_height() / 2, f"KL={kl_v:.4f} (ΔNLL={dn_v:+.4f})",
             va="center", fontsize=8.1, fontweight="bold")

# Panel B: Variable loop depth T=1..5
t5 = exp4["part_4c_extra_loops"]["T=5"]
loops = [1, 2, 3, 4, 5]
v3_traj = t5["v3_d2027_rms"]
l17_traj = t5["layer17_write_d2027"]
b3_loops = [2, 3, 4, 5]
b3_l12q = t5["beta3_L12_Q"]
b3_mean = t5["beta3_mean"]
nll_T = [exp4["part_4c_extra_loops"][f"T={t}"]["nll"] for t in loops]

ax2.plot(loops, v3_traj, "o-", color="#C0392B", lw=2.3, ms=7, label="v₃ RMS-norm $d_{2027}$ (end of loop)")
ax2.plot(loops, [x / 2.5 for x in l17_traj], "s--", color="#E67E22", lw=1.8, ms=6, label="Layer 18 write to $d_{2027}$ (÷ 2.5)")
ax2.axhline(0, color="#666", ls=":", lw=1.0)
ax2.axvspan(3.5, 5.2, color="#F2F3F4", alpha=0.8, label="Out-of-distribution loops (T > 3)")
ax2.set_xticks(loops)
ax2.set_xlabel("Loop Pass t (Trained depth = 3)")
ax2.set_ylabel("$d_{2027}$ activation / scaled Layer 18 write", color="#C0392B")
ax2.set_ylim(-36, 44)
ax2.set_title("B. Extra Loops (T=1..5): Loop 3's Drop Causes Loop 4 Reset")

ax2_r = ax2.twinx()
ax2_r.spines["top"].set_visible(False)
ax2_r.plot(b3_loops, b3_l12q, "D-", color="#8E44AD", lw=2.0, ms=6.5, label="L13 Q β₃ (reads loop t-1)")
ax2_r.plot(b3_loops, b3_mean, "^:", color="#2980B9", lw=1.7, ms=6, label="Mean β₃ (all loop layers)")
ax2_r.set_ylabel("Cross-loop attention β₃", color="#8E44AD")
ax2_r.set_ylim(-0.05, 1.12)
ax2_r.annotate("Loop 4 reads L3's -5.9\n→ L13 β₃ crashes to 0.20!", xy=(4, 0.196), xytext=(3.15, 0.04),
               bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#8E44AD", alpha=0.92),
               arrowprops=dict(arrowstyle="->", color="#8E44AD", lw=1.2), fontsize=8.1, fontweight="bold", color="#8E44AD")

l1, lb1 = ax2.get_legend_handles_labels()
l2, lb2 = ax2_r.get_legend_handles_labels()
ax2.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

fig.tight_layout()
save_fig(fig, "fig3_loop3_cleanup_and_extra_loops.png")

# ============================================================
# Figure 4: Multi-Outlier Redundancy & Routing Upper Bounds
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.7))

groups = [
    "d₂₀₂₇\n(Zero)",
    "Other 4\nTop-Gap\n(Zero)",
    "Top-5\nGap\n(Zero)",
    "Top-10\nv₃\n(Zero)",
    "d₂₀₂₇\n(Flip)",
    "Top-5\nGap\n(Flip)",
    "Top-10\nv₃\n(Flip)",
    "Direct\nβ₃=0.5",
    "Direct\nβ₃=0.0",
]
other4_keys_zero = np.mean([exp2[f"D_single_d{d}_keys_zero"]["delta_nll"] for d in (2110, 924, 2117, 378)])
other4_vals_zero = np.mean([exp2[f"D_single_d{d}_vals_zero"]["delta_nll"] for d in (2110, 924, 2117, 378)])
other4_b3 = np.mean([exp2[f"D_single_d{d}_keys_zero"]["beta3_loop2_mean"] for d in (2110, 924, 2117, 378)])

keys_dnll = [
    exp2["B_keys_only_postrms_zero"]["delta_nll"],
    other4_keys_zero,
    exp2["D_top5_gap_keys_zero"]["delta_nll"],
    exp2["D_top10_v3_keys_zero"]["delta_nll"],
    exp2["B_keys_only_postrms_flip"]["delta_nll"],
    exp2["D_top5_gap_keys_flip"]["delta_nll"],
    exp2["D_top10_v3_keys_flip"]["delta_nll"],
    exp2["B_beta_force_0.5_all"]["delta_nll"],
    exp2["B_beta_force_0.0_all"]["delta_nll"],
]
keys_b3 = [
    exp2["B_keys_only_postrms_zero"]["beta3_loop2_mean"],
    other4_b3,
    exp2["D_top5_gap_keys_zero"]["beta3_loop2_mean"],
    exp2["D_top10_v3_keys_zero"]["beta3_loop2_mean"],
    exp2["B_keys_only_postrms_flip"]["beta3_loop2_mean"],
    exp2["D_top5_gap_keys_flip"]["beta3_loop2_mean"],
    exp2["D_top10_v3_keys_flip"]["beta3_loop2_mean"],
    0.500,
    0.000,
]

x = np.arange(len(groups))
cols_k = ["#5DADE2", "#85C1E9", "#3498DB", "#2E86C1", "#F39C12", "#E67E22", "#D35400", "#7F8C8D", "#2C3E50"]
bars = ax1.bar(x, keys_dnll, color=cols_k, edgecolor="black", linewidth=0.5, width=0.65)
ax1.set_xticks(x)
ax1.set_xticklabels(groups, fontsize=7.8)
ax1.set_ylabel("Next-token ΔNLL (nats)")
ax1.set_ylim(0, 0.92)
ax1.set_title("A. Routing-Only (Keys) Impact: Massively Overdetermined")
for b, v, b3v in zip(bars, keys_dnll, keys_b3):
    ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"+{v:.3f}\n(β₃={b3v:.2f})",
             ha="center", va="bottom", fontsize=7.3, fontweight="bold")

# Panel B: Keys-only vs Values-only across single -> Top-5 -> Top-10
comp_labels = ["d₂₀₂₇\n(Zero)", "Top-5 Gap\n(Zero)", "Top-10 v₃\n(Zero)", "d₂₀₂₇\n(Flip -1×)", "Top-5 Gap\n(Flip -1×)"]
k_vals = [
    exp2["B_keys_only_postrms_zero"]["delta_nll"],
    exp2["D_top5_gap_keys_zero"]["delta_nll"],
    exp2["D_top10_v3_keys_zero"]["delta_nll"],
    exp2["B_keys_only_postrms_flip"]["delta_nll"],
    exp2["D_top5_gap_keys_flip"]["delta_nll"],
]
v_vals = [
    exp2["B_values_only_postrms_zero"]["delta_nll"],
    exp2["D_top5_gap_vals_zero"]["delta_nll"],
    exp2["D_top10_v3_vals_zero"]["delta_nll"],
    exp2["B_values_only_postrms_flip"]["delta_nll"],
    exp2["D_top5_gap_vals_flip"]["delta_nll"],
]
x2 = np.arange(len(comp_labels))
w = 0.35
b1 = ax2.bar(x2 - w / 2, k_vals, width=w, color="#2980B9", edgecolor="black", lw=0.5, label="Keys-Only (Cross-loop routing β₃)")
b2 = ax2.bar(x2 + w / 2, v_vals, width=w, color="#C0392B", edgecolor="black", lw=0.5, label="Values-Only (Message content & gate)")
ax2.set_xticks(x2)
ax2.set_xticklabels(comp_labels, fontsize=8.8)
ax2.set_ylabel("Next-token ΔNLL (nats)")
ax2.set_ylim(0, 1.15)
ax2.set_title("B. Even Across Top-5 & Top-10 Outliers, Values Dominate Keys")
ax2.legend(loc="upper left", fontsize=8.6)
for b in b1:
    ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.3f}", ha="center", fontsize=8, color="#1B4F72", fontweight="bold")
for b in b2:
    ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.3f}", ha="center", fontsize=8, color="#78281F", fontweight="bold")

fig.tight_layout()
save_fig(fig, "fig4_multi_outlier_redundancy.png")
print("All 4 figures generated successfully.")
