"""Merge Exp 14B shards and generate Figure 13: Ultra-Low-Precision Capability Benchmark."""

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RES_DIR = Path("/homes/48/be/inkling_d2027_interp/results")
FIG_PATH = RES_DIR / "figures/fig13_ultra_low_bit_capability.png"
ART_FIG = Path("/homes/48/be/.gemini/antigravity-cli/brain/69fdcda7-e12c-46f0-986c-8b29ef188d80/fig13_ultra_low_bit_capability.png")


def merge_exp14b():
    merged = {"n_math500": 30, "n_gsm8k": 20, "conditions": {}}
    for fn in ["exp14b_generative_math.json", "exp14b_generative_math_shard2.json", "exp14b_generative_math_shard3.json"]:
        p = RES_DIR / fn
        if p.exists():
            d = json.loads(p.read_text())
            for k, v in d.get("conditions", {}).items():
                merged["conditions"][k] = v
    (RES_DIR / "exp14b_generative_math_merged.json").write_text(json.dumps(merged, indent=2))
    return merged


def main():
    d14a = json.loads((RES_DIR / "exp14a_mc_ultra_low_bit.json").read_text())["conditions"]
    d14b = merge_exp14b()["conditions"]
    d14c = json.loads((RES_DIR / "exp14c_sub1bit_and_xgate.json").read_text())
    sub1b = d14c["sub1bit_cliff"]
    joint = d14c["joint_xm_quant"]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    })

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), dpi=200)

    # ------------------------------------------------------------------
    # Panel A: MC Macro Accuracy (200 held-out Qs) from 16-bit -> 0-bit
    # ------------------------------------------------------------------
    ax = axes[0]
    ladder = [
        ("BF16\n(16b)", "orig__bf16", "fold_top10_zero__bf16", "center_top10__bf16"),
        ("NVFP4\n(g=16)", "orig__fp4_g16", None, "center_top10__fp4_g16"),
        ("FP4\n(tok)", "orig__fp4_tok", "fold_top10_zero__fp4_tok", "center_top10__fp4_tok"),
        ("INT4\n(tok)", "orig__int4_tok", "fold_top10_zero__int4_tok", "center_top10__int4_tok"),
        ("INT3\n(tok)", "orig__int3_tok", "fold_top10_zero__int3_tok", "center_top10__int3_tok"),
        ("2-bit\nLloyd", "orig__int2_lloyd_tok", "fold_top10_zero__int2_lloyd_tok", "center_top10__int2_lloyd_tok"),
        ("1.58b\nTern.", "orig__ternary_158b_tok", "fold_top10_zero__ternary_158b_tok", "center_top10__ternary_158b_tok"),
        ("1-bit\nSign", "orig__binary_1b_tok", "fold_top10_zero__binary_1b_tok", "center_top10__binary_1b_tok"),
        ("Sp1b\n0.57b", "sub:orig__sparse1b_p10", None, "sub:center_top10__sparse1b_p10"),
        ("Sp1b\n0.34b", "sub:orig__sparse1b_p05", None, "sub:center_top10__sparse1b_p05"),
        ("Sp1b\n0.16b", "sub:orig__sparse1b_p02", None, "sub:center_top10__sparse1b_p02"),
        ("0-bit\nCtrl", "orig__zero_0b", "fold_top10_zero__zero_0b", "center_top10__zero_0b"),
    ]

    def get_macro(key):
        if key is None:
            return np.nan
        if key.startswith("sub:"):
            return sub1b[key[4:]]["acc"]["macro_avg"]
        return d14a[key]["acc"]["macro_avg"]

    xs = np.arange(len(ladder))
    y_orig = [get_macro(r[1]) for r in ladder]
    y_fold = [get_macro(r[2]) for r in ladder]
    y_cent = [get_macro(r[3]) for r in ladder]

    ax.axhline(d14a["orig__bf16"]["acc"]["macro_avg"], color="#666666", ls="--", lw=1.0, alpha=0.7, label="Clean BF16 (67.6%)")
    ax.axhline(d14a["T1_clean_bf16"]["acc"]["macro_avg"], color="#999999", ls=":", lw=1.1, alpha=0.85, label="T=1 No-Loop / Chance (17.1%)")

    ax.plot(xs, y_orig, "o-", color="#d62728", lw=2.2, ms=5.5, label="Original (no folding)")
    ax.plot(xs, y_fold, "s--", color="#ff7f0e", lw=1.9, ms=5.0, label="Fold + Zero Top-10")
    ax.plot(xs, y_cent, "D-", color="#1f77b4", lw=2.4, ms=5.5, label="Mean-Centered Top-10")

    ax.annotate("NVFP4 g=16\n(68.7%)", (1, y_orig[1]), xytext=(1.5, 78.5), fontsize=7.6, color="#d62728", fontweight="bold",
                ha="center", arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.85))
    ax.annotate("69.8%\n(2-bit)", (5, y_cent[5]), xytext=(4.8, 78), fontsize=8, color="#1f77b4", fontweight="bold",
                ha="center", arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.9))
    ax.annotate("62.4%\n(1-bit)", (7, y_cent[7]), xytext=(7.0, 75), fontsize=8, color="#1f77b4", fontweight="bold",
                ha="center", arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.9))
    ax.annotate("60.3%\n(0.57b)", (8, y_cent[8]), xytext=(9.1, 70), fontsize=8, color="#1f77b4", fontweight="bold",
                ha="center", arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.9))
    ax.annotate("17.1%\n(0-bit)", (11, y_cent[11]), xytext=(10.5, 31), fontsize=8, color="#444444",
                ha="center", arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9))

    ax.set_xticks(xs)
    ax.set_xticklabels([r[0] for r in ladder], fontsize=7.3)
    ax.set_ylim(5, 86)
    ax.set_ylabel("Macro Accuracy (%) — 200 Held-Out Questions")
    ax.set_title("A. Held-Out MC Reasoning (MMLU-Pro + STEM + ARC)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Free-Form Generative MATH-500 (30) & GSM8K (20)
    # ------------------------------------------------------------------
    ax = axes[1]
    gen_groups = [
        ("T=1", ["T1_clean_bf16"]),
        ("BF16", ["orig__bf16", "fold_top10_zero__bf16", "center_top10__bf16"]),
        ("NVFP4\n(g=16)", ["orig__fp4_g16"]),
        ("FP4\n(tok)", ["orig__fp4_tok", "fold_top10_zero__fp4_tok", "center_top10__fp4_tok"]),
        ("2-bit\nLloyd", ["orig__int2_lloyd_tok", "fold_top10_zero__int2_lloyd_tok", "center_top10__int2_lloyd_tok"]),
        ("1-bit\nSign", ["orig__binary_1b_tok", "fold_top10_zero__binary_1b_tok", "center_top10__binary_1b_tok"]),
        ("Sp1b\n1.06b", [None, None, "center_top10__sparse_1b_25_tok"]),
        ("0-bit\nCtrl", ["orig__zero_0b", None, "center_top10__zero_0b"]),
    ]

    x_g = np.arange(len(gen_groups))
    w = 0.26
    colors = ["#d62728", "#ff7f0e", "#1f77b4"]
    labels = ["Original", "Fold+Zero Top-10", "Mean-Centered Top-10"]
    seen = set()

    for gi, (gname, keys) in enumerate(gen_groups):
        if len(keys) == 1:
            k = keys[0]
            if k in d14b:
                m_val = d14b[k]["math500_acc"]
                c_val = d14b[k]["combined_acc"]
                col = "#777777" if gname == "T=1" else "#d62728"
                ax.bar(gi, m_val, width=0.35, color=col, alpha=0.88, edgecolor="black", lw=0.5)
                ax.text(gi, m_val + 1.0, f"{m_val:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        else:
            for j, k in enumerate(keys):
                if k is None or k not in d14b:
                    continue
                val = d14b[k]["math500_acc"]
                pos = gi + (j - 1) * w
                lbl = labels[j] if j not in seen else None
                seen.add(j)
                ax.bar(pos, val, width=w, color=colors[j], alpha=0.88, edgecolor="black", lw=0.45, label=lbl)
                ax.text(pos, val + 0.8, f"{val:.0f}", ha="center", va="bottom", fontsize=7.0)

    ax.axhline(d14b["orig__bf16"]["math500_acc"], color="#666666", ls="--", lw=1.0, alpha=0.7)
    ax.set_xticks(x_g)
    ax.set_xticklabels([g[0] for g in gen_groups], fontsize=8.0)
    ax.set_ylim(0, 46)
    ax.set_ylabel("MATH-500 Exact Accuracy (%) — Free-Form CoT")
    ax.set_title("B. Generative Competition Math (MATH-500, n=30)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    # ------------------------------------------------------------------
    # Panel C: Group-16 vs Per-Token & Joint (x + m) MessageGate Quant
    # ------------------------------------------------------------------
    ax = axes[2]
    comp_items = [
        ("NVFP4\ng=16 (m)", d14a["orig__fp4_g16"]["acc"]["macro_avg"], d14a["center_top10__fp4_g16"]["acc"]["macro_avg"]),
        ("2-bit\ng16 (m)", d14a["orig__int2_lloyd_g16"]["acc"]["macro_avg"], d14a["center_top10__int2_lloyd_g16"]["acc"]["macro_avg"]),
        ("1-bit\ng16 (m)", d14a["orig__binary_1b_g16"]["acc"]["macro_avg"], d14a["center_top10__binary_1b_g16"]["acc"]["macro_avg"]),
        ("FP4\nJoint x+m", joint["orig__fp4_tok"]["acc"]["macro_avg"], joint["center_top10_xm__fp4_tok"]["acc"]["macro_avg"]),
        ("2-bit\nJoint x+m", joint["orig__int2_lloyd_tok"]["acc"]["macro_avg"], joint["center_top10_xm__int2_lloyd_tok"]["acc"]["macro_avg"]),
        ("1-bit\nJoint x+m", joint["orig__binary_1b_tok"]["acc"]["macro_avg"], joint["center_top10_xm__binary_1b_tok"]["acc"]["macro_avg"]),
    ]

    xc = np.arange(len(comp_items))
    w2 = 0.34
    o_vals = [r[1] for r in comp_items]
    c_vals = [r[2] for r in comp_items]
    b1 = ax.bar(xc - w2 / 2, o_vals, width=w2, color="#d62728", alpha=0.88, edgecolor="black", lw=0.5, label="Original")
    b2 = ax.bar(xc + w2 / 2, c_vals, width=w2, color="#1f77b4", alpha=0.88, edgecolor="black", lw=0.5, label="Mean-Centered Top-10")
    ax.axvline(2.5, color="#888888", ls=":", lw=1.0)
    ax.axhline(d14a["orig__bf16"]["acc"]["macro_avg"], color="#666666", ls="--", lw=1.0, alpha=0.7)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(xc)
    ax.set_xticklabels([r[0] for r in comp_items], fontsize=8.0)
    ax.set_ylim(0, 82)
    ax.set_ylabel("Macro Accuracy (%) — 200 Held-Out Questions")
    ax.set_title("C. Group-16 (m) vs. Joint (x + m) Quantization")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    plt.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_PATH, dpi=200, bbox_inches="tight")
    shutil.copy2(FIG_PATH, ART_FIG)
    print(f"Saved {FIG_PATH} and {ART_FIG}")


if __name__ == "__main__":
    main()
