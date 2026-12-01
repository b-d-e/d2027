"""Generate Fig 11: MoE Loop Specialization (62-Expert Layer 18 Exit Door + 6x6 Period-3 vs Fixed-Point Heatmaps)."""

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
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

f_d = json.load(open(RES_DIR / "exp12_moe_loop_fixed.json"))
v_d = json.load(open(RES_DIR / "exp12_moe_loop_varloop.json"))

fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})

# Panel A: Loop-3 Specialist Count (>=70% purity) per core layer GF7..GF18
ax1 = axes[0]
layers = np.arange(7, 19)
f_l3 = [f_d["per_layer_stats"][f"GF{l}"]["spec_ge70"]["L3"] for l in layers]
v_l3 = [v_d["per_layer_stats"][f"GF{l}"]["spec_ge70"]["L3"] for l in layers]
f_nmi = [f_d["per_layer_stats"][f"GF{l}"]["nmi"] for l in layers]

w = 0.40
ax1.bar(layers - w/2, f_l3, width=w, color="#C0392B", edgecolor="black", lw=0.5, label="Inkling-2-Mini (Fixed T=3): L3 Specialists")
ax1.bar(layers + w/2, v_l3, width=w, color="#2980B9", edgecolor="black", lw=0.5, label="Varloop (T=1..5): L3 Specialists")
ax1.set_xticks(layers)
ax1.set_xticklabels([f"L{l}" for l in layers], fontsize=8.5)
ax1.set_xlabel("Core Layer (GF7–GF18; 128 MoE Experts / Layer)")
ax1.set_ylabel("# Loop-3-Only Specialist Experts (purity ≥ 70%)")
ax1.set_ylim(0, 72)
ax1.grid(True, axis="y", alpha=0.25)
ax1.annotate("Layer 18 Exit Door:\n62 / 128 experts (48.4%)!\nNMI = 0.467, L1↔L3 ov = 20%\n(Varloop: only 2 experts!)",
             xy=(17.8, 62), xytext=(8.6, 44),
             bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#C0392B", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.3),
             fontsize=8.2, fontweight="bold", color="#922B21")
ax1.set_title("A. 62-Expert 'Loop-3 Exit Door' at Layer 18")
ax1.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.95)

# Panel B: Inkling-2-Mini 6x6 Router Cosine Matrix (Period-3 Limit Cycle!)
ax2 = axes[1]
m_f = np.array(f_d["modulo3_router_cos_6x6"])
im2 = ax2.imshow(m_f, cmap="RdYlBu_r", vmin=0.68, vmax=1.0)
ax2.set_xticks(range(6))
ax2.set_yticks(range(6))
ax2.set_xticklabels([f"L{i}" for i in range(1, 7)], fontsize=8.8)
ax2.set_yticklabels([f"L{i}" for i in range(1, 7)], fontsize=8.8)
for i in range(6):
    for j in range(6):
        val = m_f[i, j]
        txt_col = "white" if (val > 0.93 or val < 0.74) else "black"
        ax2.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color=txt_col)
ax2.set_title("B. Fixed T=3 Router (Loops 1–6):\nPeriod-3 Cycle (L6↔L3 = 0.98!)")
ax2.set_xlabel("Loop Pass")
ax2.set_ylabel("Loop Pass")

# Panel C: Varloop 6x6 Router Cosine Matrix (Fixed-Point Convergence!)
ax3 = axes[2]
m_v = np.array(v_d["modulo3_router_cos_6x6"])
im3 = ax3.imshow(m_v, cmap="RdYlBu_r", vmin=0.68, vmax=1.0)
ax3.set_xticks(range(6))
ax3.set_yticks(range(6))
ax3.set_xticklabels([f"L{i}" for i in range(1, 7)], fontsize=8.8)
ax3.set_yticklabels([f"L{i}" for i in range(1, 7)], fontsize=8.8)
for i in range(6):
    for j in range(6):
        val = m_v[i, j]
        txt_col = "white" if (val > 0.93 or val < 0.74) else "black"
        ax3.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color=txt_col)
ax3.set_title("C. Varloop Router (Loops 1–6):\nFixed-Point Attractor (L3–L6 ≥ 0.994!)")
ax3.set_xlabel("Loop Pass")

fig.tight_layout(w_pad=2.0)
p1 = FIG_DIR / "fig11_moe_loop_specialization.png"
p2 = ART_DIR / "fig11_moe_loop_specialization.png"
fig.savefig(p1, dpi=220, bbox_inches="tight")
shutil.copy2(p1, p2)
plt.close(fig)
print(f"Saved {p1} and {p2}")
