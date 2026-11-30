"""Generate 3 Phase 2 publication-grade figures (Exp 5, Exp 6, Exp 7)."""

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
    "axes.titlesize": 11.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

exp4 = json.load(open(RES_DIR / "exp4_deep_mechanisms.json"))
exp5 = json.load(open(RES_DIR / "exp5_implicit_bias_and_loop_gain.json"))
exp6 = json.load(open(RES_DIR / "exp6_loop_clock_and_routing_curve.json"))
exp7 = json.load(open(RES_DIR / "exp7_varloop_comparison.json"))


def save_fig(fig, name: str):
    p1 = FIG_DIR / name
    p2 = ART_DIR / name
    fig.savefig(p1, dpi=220, bbox_inches="tight")
    shutil.copy2(p1, p2)
    plt.close(fig)
    print(f"Saved {p1} and {p2}")


# ============================================================
# Figure 5: Implicit Bias-Wire Proof (99.8% Rescue) + High-Loop-Gain Stratification
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), gridspec_kw={"width_ratios": [1.18, 1.0]})

gc = exp5["part_5a_implicit_bias"]["gate_counterfactuals"]
labels = [
    "Cut ALL cross-loop msgs\n(κ=1, γ=0)",
    "Freeze ALL gates to\nSTATIC mean (96.4% kept!)",
    "Mean-ablate Top-10\nin MessageGate",
    "Flip d₂₀₂₇ in Gate\n(no rescue)",
    "Flip d₂₀₂₇ in Gate\n+ STATIC BIAS RESCUE",
    "Zero Top-10 in Gate\n(frozen RMS)",
    "Flip Top-10 in Gate\n(no rescue)",
    "Flip Top-10 in Gate\n+ STATIC BIAS RESCUE",
]
keys = [
    "cut_all_messages",
    "static_mean_gates_all",
    "mean_ablate_top10_in_gate",
    "flip_d2027_in_gate",
    "flip_d2027_with_static_bias_rescue",
    "zero_top10_frozen_rms_in_gate",
    "flip_top10_in_gate",
    "flip_top10_with_static_bias_rescue",
]
vals = [gc[k]["delta_nll"] for k in keys]
cols = ["#34495E", "#27AE60", "#2ECC71", "#E74C3C", "#27AE60", "#E67E22", "#922B21", "#1E8449"]

y = np.arange(len(labels))
bars = ax1.barh(y, vals, color=cols, edgecolor="black", lw=0.5, height=0.66)
ax1.set_yticks(y)
ax1.set_yticklabels(labels, fontsize=8.4)
ax1.invert_yaxis()
ax1.set_xlabel("Next-token ΔNLL (nats)")
ax1.set_xlim(0, 1.92)
ax1.set_title("A. MessageGate Is 96% Static (99.8% Rescued by Bias)")
for b, v, k in zip(bars, vals, keys):
    extra = "  ← 99.7% rescued!" if k == "flip_d2027_with_static_bias_rescue" else ("  ← 99.8% rescued!" if k == "flip_top10_with_static_bias_rescue" else "")
    ax1.text(v + 0.02, b.get_y() + b.get_height() / 2, f"+{v:.4f}{extra}", va="center",
             fontsize=8.2, fontweight="bold", color="#1E8449" if extra else "#222")

# Panel B: High-Loop-Gain Token Stratification (Top-10% vs All)
sc = exp5["part_5b_loop_gain_strat"]["conditions"]
s_keys = ["d2027_zero", "L3_coda_copyL1", "d2027_keys_flip", "d2027_stream_flip", "top5_keys_flip", "d2027_gate_flip", "beta_force_0.0"]
s_lbls = ["d₂₀₂₇\nZero", "Undo L3\nCleanup", "d₂₀₂₇\nKeys-Flip", "d₂₀₂₇\nStream-Flip", "Top-5\nKeys-Flip", "d₂₀₂₇\nGate-Flip", "Force\nβ₃=0"]
all_v = [sc[k]["all_dnll"] for k in s_keys]
top10_v = [sc[k]["top10_dnll"] for k in s_keys]

x = np.arange(len(s_keys))
w = 0.36
b1 = ax2.bar(x - w/2, all_v, width=w, color="#5DADE2", edgecolor="black", lw=0.5, label="All tokens (mean T1→T3 gain = +0.68)")
b2 = ax2.bar(x + w/2, top10_v, width=w, color="#C0392B", edgecolor="black", lw=0.5, label="Top-10% loop-gain tokens (gain = +3.61)")
ax2.set_xticks(x)
ax2.set_xticklabels(s_lbls, fontsize=8.0)
ax2.set_ylabel("Next-token ΔNLL (nats)")
ax2.set_ylim(0, 3.55)
ax2.set_title("B. Top-10% Hardest Loop Tokens: Gate-Flip Beats Keys 9×")
ax2.legend(loc="upper left", fontsize=8.1)
for b in b2:
    ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.05, f"+{b.get_height():.2f}", ha="center", fontsize=7.8, fontweight="bold", color="#78281F")

fig.tight_layout(w_pad=2.4)
save_fig(fig, "fig5_implicit_bias_rescue.png")

# ============================================================
# Figure 6: Distributed Loop-Phase Clock (6A) + Routing Redundancy Curve (6B)
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8))

# Panel A: Rewind L3->L2 and Fast-Forward L2->L3
rw = exp6["part_6a_loop_clock"]["rewind_L3_by_diff"]
ff = exp6["part_6a_loop_clock"]["ffwd_L2_by_diff"]
ks_rw = [r["k"] for r in rw]
w3_rw = [r["l18_write_L3"] for r in rw]
ks_ff = [r["k"] for r in ff]
w2_ff = [r["l18_write_L2"] for r in ff]

ax1.plot(ks_rw, w3_rw, "o-", color="#C0392B", lw=2.3, ms=6.5, label="Rewind L3 ← L1 msg: Layer 18 write in Loop 3")
ax1.plot(ks_ff, w2_ff, "s--", color="#2980B9", lw=2.1, ms=6.0, label="Fast-Fwd L2 ← L2 msg: Layer 18 write in Loop 2")
ax1.axhline(0, color="#444", ls=":", lw=1.2)
ax1.axhline(-71.6, color="#C0392B", ls=":", alpha=0.4)
ax1.axhline(+73.6, color="#2980B9", ls=":", alpha=0.4)
ax1.set_xscale("log")
ax1.set_xticks([1, 5, 10, 25, 50, 100, 250, 2304])
ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax1.set_xlabel("Number of Loop-Clock Coordinates Patched (k, log scale)")
ax1.set_ylabel("Layer 18 (layers.17) raw write to $d_{2027}$")
ax1.set_ylim(-118, 95)
ax1.annotate("k=250 flips L3\nfrom -71 → +24!", xy=(250, 24.4), xytext=(22, 30),
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#C0392B", alpha=0.92),
             arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.2), fontsize=8.3, fontweight="bold", color="#C0392B")
ax1.set_title("A. Loop-Phase Clock Is Distributed (~100–250 Coords)")
ax1.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.95)

# Panel B: Minimal Sufficient Routing Curve (Keys-Only Zero vs Flip)
rc = exp6["part_6b_routing_curve"]
ks_r = [r["k"] for r in rc["zero"]]
dnll_z = [r["delta_nll"] for r in rc["zero"]]
dnll_f = [r["delta_nll"] for r in rc["flip"]]
b3_z = [r["b3_L2"] for r in rc["zero"]]
b3_f = [r["b3_L2"] for r in rc["flip"]]

ax2.plot(ks_r, dnll_z, "o-", color="#2980B9", lw=2.2, ms=6, label="Keys-Only ZERO (ΔNLL)")
ax2.plot(ks_r, dnll_f, "s-", color="#E67E22", lw=2.3, ms=6, label="Keys-Only FLIP (ΔNLL)")
ax2.axhline(0.8037, color="#2C3E50", ls="--", lw=1.5, label="Direct Override β₃ = 0 (+0.804)")
ax2.set_xscale("log")
ax2.set_xticks([1, 5, 10, 25, 50, 100, 250, 500, 1000])
ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax2.set_xlabel("Top-k Global Routing Coordinates Intervened (k, log scale)")
ax2.set_ylabel("Next-token ΔNLL (nats)")
ax2.set_ylim(-0.02, 0.90)
ax2.annotate("Even zeroing Top-1000 dims:\nΔNLL = +0.076, β₃ = 0.47!", xy=(1000, 0.076), xytext=(12, 0.42),
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#2980B9", alpha=0.92),
             arrowprops=dict(arrowstyle="->", color="#2980B9", lw=1.2), fontsize=8.3, fontweight="bold", color="#1B4F72")
ax2.set_title("B. Cross-Loop Routing β₃ Is Dense Across Hundreds of Coords")
ax2.legend(loc="upper left", fontsize=8.0)

fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig6_loop_clock_and_routing_curve.png")

# ============================================================
# Figure 7: Fixed-Depth Inkling 2 Mini vs Variable-Loop TML-d24-varloop-research
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8))

loops = [1, 2, 3, 4, 5]
# Fixed T=3 Inkling 2 Mini (from exp4)
f_t5 = exp4["part_4c_extra_loops"]["T=5"]
f_v3 = f_t5["v3_d2027_rms"]
f_b3 = f_t5["beta3_L12_Q"]
f_nll = [exp4["part_4c_extra_loops"][f"T={t}"]["nll"] for t in loops]

# Variable-loop TML-d24-varloop-research (from exp7)
v_t5 = exp7["variable_loops_T1_T5"]["T=5"]
v_v3_top = v_t5["v3_top_rms"]      # dim 924
v_v3_2027 = exp7["dim2027_v3_traj_L1_L5"]
v_b3 = v_t5["beta3_L13_Q"]
v_nll = [exp7["variable_loops_T1_T5"][f"T={t}"]["nll"] for t in loops]

# Panel A: Outlier trajectory across Loops 1..5
ax1.plot(loops, f_v3, "o-", color="#C0392B", lw=2.5, ms=7, label="Inkling-2-Mini (fixed T=3): d₂₀₂₇ (45.6% sq-norm)")
ax1.plot(loops, v_v3_top, "s-", color="#2980B9", lw=2.3, ms=6.5, label="Varloop (T=1..5): #1 outlier d₉₂₄ (16.0% sq-norm)")
ax1.plot(loops, v_v3_2027, "^--", color="#27AE60", lw=2.0, ms=6.5, label="Varloop (T=1..5): d₂₀₂₇ shrinks to 1.23% sq-norm")
ax1.axhline(0, color="#555", ls=":", lw=1.0)
ax1.axvspan(3.5, 5.2, color="#F2F3F4", alpha=0.8)
ax1.set_xticks(loops)
ax1.set_xlabel("Loop Pass t")
ax1.set_ylabel("Block 3 RMS-Normalized Activation")
ax1.set_ylim(-14, 49)
ax1.annotate("Fixed T=3 flips negative\n→ crashes Loop 4!", xy=(3, -5.9), xytext=(1.1, -11.5),
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#C0392B", alpha=0.92),
             arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.2), fontsize=8.2, fontweight="bold", color="#C0392B")
ax1.annotate("Varloop stays rock-steady\nacross all 5 loops!", xy=(4, 19.2), xytext=(3.15, 10.2),
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#2980B9", alpha=0.92),
             arrowprops=dict(arrowstyle="->", color="#2980B9", lw=1.2), fontsize=8.2, fontweight="bold", color="#1B4F72")
ax1.set_title("A. Fixed-Depth Artifact: Varloop Eliminates the d₂₀₂₇ Spike & L3 Flip")
ax1.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.95)

# Panel B: NLL & L13 Q beta3 across T=1..5
ax2.plot(loops, f_nll, "o-", color="#C0392B", lw=2.3, ms=6.5, label="Inkling-2-Mini NLL (T=1..5)")
ax2.plot(loops, v_nll, "s-", color="#2980B9", lw=2.3, ms=6.5, label="Varloop NLL (T=1..5)")
ax2.set_xticks(loops)
ax2.set_xlabel("Loop Depth T")
ax2.set_ylabel("Next-token NLL (nats, 8-passage subset)")
ax2.set_ylim(1.3, 3.38)
ax2.set_title("B. Depth Generalization: Varloop Keeps β₃=1.0 & Monotonic NLL")

ax2_r = ax2.twinx()
ax2_r.spines["top"].set_visible(False)
ax2_r.plot([2,3,4,5], f_b3, "D:", color="#E74C3C", lw=1.9, ms=6, label="Inkling-2-Mini L13 Q β₃")
ax2_r.plot([2,3,4,5], v_b3, "^:", color="#1ABC9C", lw=1.9, ms=6, label="Varloop L13 Q β₃")
ax2_r.set_ylabel("Layer 13 Q Cross-Loop β₃", color="#117A65")
ax2_r.set_ylim(-0.05, 1.42)
ax2_r.annotate("Varloop β₃ = 0.997\nvs Fixed = 0.196!", xy=(4, 0.196), xytext=(2.15, 0.28),
               bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#C0392B", alpha=0.92),
               arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.2), fontsize=8.2, fontweight="bold", color="#C0392B")

l1, lb1 = ax2.get_legend_handles_labels()
l2, lb2 = ax2_r.get_legend_handles_labels()
ax2.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.8, frameon=True, framealpha=0.95)

fig.tight_layout(w_pad=2.2)
save_fig(fig, "fig7_varloop_vs_fixed.png")
print("All 3 Phase 2 figures generated successfully.")
