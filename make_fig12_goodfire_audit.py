"""Generate Fig 12: Direct Counterfactual Audit of Goodfire's 'Reading from d_2027' (Figs 4, 6, 8 & Seq Attention)."""

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES_DIR = Path("/homes/48/be/inkling_d2027_interp/results")
FIG_DIR = RES_DIR / "figures"
ART_DIR = Path("/homes/48/be/.gemini/antigravity-cli/brain/69fdcda7-e12c-46f0-986c-8b29ef188d80")

plt.rcParams.update({
    "font.size": 10.0,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

d = json.load(open(RES_DIR / "exp13_goodfire_reading_audit.json"))

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.6, 4.7), gridspec_kw={"width_ratios": [1.2, 0.95, 1.15]})

# Panel A: Goodfire Fig 4 Information-Flow Shares (Loop 2 mean across all 48 readers)
f4 = d["part_13a_goodfire_fig4_fig8_replay"]
conds = ["clean", "zero_L18_write", "zero_d2027", "keys_only_flip", "gate_only_flip", "b2b3_gate_flip_rescue"]
lbls = ["Clean\n(Δ=0)", "Zero L18\n(Δ=-.001)", "Zero d₂₀₂₇\n(Δ=+.014)", "Keys-Flip\n(Δ=+.026)", "Gate-Flip\n(Δ=+.276)", "B2+B3 Flip\n+Bias(+.002)"]
sc = [f4[c]["fig4_mean_L2"]["s_curr"] for c in conds]
sb2 = [f4[c]["fig4_mean_L2"]["s_prev_B2"] for c in conds]
sb3 = [f4[c]["fig4_mean_L2"]["s_prev_B3"] for c in conds]

x = np.arange(len(conds))
ax1.bar(x, sc, color="#BDC3C7", edgecolor="black", lw=0.45, label="Current loop (s_curr)")
ax1.bar(x, sb2, bottom=sc, color="#27AE60", edgecolor="black", lw=0.45, label="Prev Loop Block 2 (s_B2)")
ax1.bar(x, sb3, bottom=np.array(sc)+np.array(sb2), color="#E67E22", edgecolor="black", lw=0.45, label="Prev Loop Block 3 (s_B3)")
ax1.set_xticks(x)
ax1.set_xticklabels(lbls, fontsize=7.6)
ax1.set_ylabel("Goodfire Fig 4 Share (sums to 1.0)")
ax1.set_ylim(0, 1.28)
ax1.set_title("A. Goodfire Fig 4 Flow Shares (Loop 2)")
ax1.legend(loc="upper center", fontsize=7.4, frameon=True, framealpha=0.95, ncol=2)
for i in range(len(conds)):
    ax1.text(i, sc[i] + sb2[i] + sb3[i]/2, f"{sb3[i]:.2f}", ha="center", va="center", fontsize=7.8, fontweight="bold", color="white")

# Panel B: Goodfire Fig 6 Writer-Reader Audit (L18 -> L13 pairs & Causal Ablation of all 64 neurons)
f6 = d["part_13b_goodfire_fig6_audit"]
b_lbls = ["Intact\nCosine", "Remove d₂₀₂₇\n(-80%!)", "Remove Top-5\n(-87%!)"]
b_vals = [
    f6["intact_cos_gt_0.30"]["L18_to_L13_pairs"],
    f6["no_d2027_cos_gt_0.30"]["L18_to_L13_pairs"],
    f6["no_top5_cos_gt_0.30"]["L18_to_L13_pairs"],
]
xb = np.arange(3)
bars_b = ax2.bar(xb, b_vals, color=["#C0392B", "#5DADE2", "#2980B9"], edgecolor="black", lw=0.5, width=0.56)
ax2.set_xticks(xb)
ax2.set_xticklabels(b_lbls, fontsize=8.4)
ax2.set_ylabel("# L18 → L13 MoE Pairs (|cos| > 0.30)")
ax2.set_ylim(0, 19.5)
for b, v in zip(bars_b, b_vals):
    ax2.text(b.get_x() + b.get_width()/2, v + 0.4, str(v), ha="center", fontsize=9.2, fontweight="bold")
ab = f6["causal_ablate_L18_tagging_neurons_L1L2"]
ax2.annotate(f"Causal ablation of ALL 64\nFig-6 L18 tagging neurons:\nΔNLL = +{ab['delta_nll']:.4f}, KL = {ab['kl']:.4f}\nL13 Q β₃ = {ab['L13_Q_beta3_L2']:.3f} (unchanged!)",
             xy=(1.5, 3.0), xytext=(0.45, 11.2),
             bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#1E8449", alpha=0.95),
             fontsize=7.8, fontweight="bold", color="#1E8449")
ax2.set_title("B. Goodfire Fig 6: 80% Is d₂₀₂₇ & Inert")

# Panel C: Sequence Self-Attention TV Distance & Entropy Shift in Loops 2 & 3
f13c = d["part_13c_depth_and_seq_attention_shifts"]
c_keys = ["zero_d2027", "stream_only_flip", "keys_only_flip", "full_flip", "gate_only_flip"]
c_lbls = ["Zero\nd₂₀₂₇", "Stream-Only\nFlip", "Keys-Only\nFlip (β₃)", "Full\nFlip", "Gate-Only\nFlip (κ,γ)"]
tvs = [f13c[k]["seq_attn_mean_TV"] for k in c_keys]
ents = [f13c[k]["seq_attn_entropy_shift"] for k in c_keys]

xc = np.arange(len(c_keys))
w = 0.37
b1 = ax3.bar(xc - w/2, tvs, width=w, color="#2980B9", edgecolor="black", lw=0.5, label="Seq-Attn TV Distance")
b2 = ax3.bar(xc + w/2, ents, width=w, color="#C0392B", edgecolor="black", lw=0.5, label="Seq-Attn Entropy Shift (ΔH)")
ax3.set_xticks(xc)
ax3.set_xticklabels(c_lbls, fontsize=8.0)
ax3.set_ylabel("Shift vs. Clean Loops 2 & 3")
ax3.set_ylim(0, 0.37)
for b in b1:
    ax3.text(b.get_x()+b.get_width()/2, b.get_height()+0.007, f"{b.get_height():.2f}", ha="center", fontsize=7.6, fontweight="bold", color="#1B4F72")
for b in b2:
    ax3.text(b.get_x()+b.get_width()/2, b.get_height()+0.007, f"+{b.get_height():.2f}", ha="center", fontsize=7.6, fontweight="bold", color="#922B21")
ax3.annotate("Gate-Only scrambles\nseq-attn 2.4× harder\n& entropy 5.1× harder!",
             xy=(4, 0.307), xytext=(0.4, 0.245),
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#C0392B", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.2),
             fontsize=7.9, fontweight="bold", color="#922B21")
ax3.set_title("C. Later-Loop Sequence Self-Attention Shifts")
ax3.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.95)

fig.tight_layout(w_pad=2.0)
p1 = FIG_DIR / "fig12_goodfire_reading_audit.png"
p2 = ART_DIR / "fig12_goodfire_reading_audit.png"
fig.savefig(p1, dpi=220, bbox_inches="tight")
shutil.copy2(p1, p2)
plt.close(fig)
print(f"Saved {p1} and {p2}")
