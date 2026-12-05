"""Generate Figure 14: Full-Model Quantization Audit (KV-48L, All-24L Activations, and Full W+A+KV+Loop)."""

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RES_DIR = Path("/homes/48/be/inkling_d2027_interp/results")
FIG_PATH = RES_DIR / "figures/fig14_full_model_quantization.png"
ART_FIG = Path("/homes/48/be/.gemini/antigravity-cli/brain/69fdcda7-e12c-46f0-986c-8b29ef188d80/fig14_full_model_quantization.png")


def main():
    d14a = json.loads((RES_DIR / "exp14a_mc_ultra_low_bit.json").read_text())["conditions"]
    d15a = json.loads((RES_DIR / "exp15a_full_act_and_kv.json").read_text())
    d15b = json.loads((RES_DIR / "exp15b_full_weights_and_wa.json").read_text())["conditions"]

    kv = d15a["kv_cache_48L"]
    act = d15a["full_activations_24L"]

    bf16_macro = d14a["orig__bf16"]["acc"]["macro_avg"]
    t1_macro = d14a["T1_clean_bf16"]["acc"]["macro_avg"]

    plt.rcParams.update({
        "font.size": 9.3,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    })

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), dpi=200)

    # ------------------------------------------------------------------
    # Panel A: 48-Layer KV Cache Quantization (Orig vs Centered Top-10)
    # ------------------------------------------------------------------
    ax = axes[0]
    kv_items = [
        ("NVFP4\n(g=16)", "fp4_g16"),
        ("FP4\n(tok)", "fp4_tok"),
        ("INT4\n(tok)", "int4_tok"),
        ("INT3\n(tok)", "int3_tok"),
        ("2-bit\n(g=16)", "int2_lloyd_g16"),
        ("2-bit\n(tok)", "int2_lloyd_tok"),
        ("1-bit\n(tok)", "binary_1b_tok"),
    ]
    xk = np.arange(len(kv_items))
    w = 0.35
    y_ko = [kv[f"orig__{k}"]["acc"]["macro_avg"] for _, k in kv_items]
    y_kc = [kv[f"center__{k}"]["acc"]["macro_avg"] for _, k in kv_items]

    ax.axhline(bf16_macro, color="#666666", ls="--", lw=1.0, alpha=0.7, label=f"BF16 ({bf16_macro:.1f}%)")
    ax.axhline(t1_macro, color="#999999", ls=":", lw=1.1, alpha=0.85, label=f"T=1 Chance ({t1_macro:.1f}%)")
    b1 = ax.bar(xk - w / 2, y_ko, width=w, color="#d62728", alpha=0.88, edgecolor="black", lw=0.45, label="Original")
    b2 = ax.bar(xk + w / 2, y_kc, width=w, color="#1f77b4", alpha=0.88, edgecolor="black", lw=0.45, label="Centered Top-10")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=7.4)

    ax.set_xticks(xk)
    ax.set_xticklabels([r[0] for r in kv_items], fontsize=8.0)
    ax.set_ylim(0, 82)
    ax.set_ylabel("Macro Accuracy (%) — 200 Held-Out Questions")
    ax.set_title("A. Full 48-Layer KV Cache Quantization")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: ALL 24-Layer Activations + KV + Loop vs Cross-Loop Only
    # ------------------------------------------------------------------
    ax = axes[1]
    act_items = [
        ("INT8\n(tok)", "orig__int8_tok", None, None),
        ("NVFP4\n(g=16)", "orig__fp4_g16", "center__fp4_g16", d14a["center_top10__fp4_g16"]["acc"]["macro_avg"]),
        ("FP4\n(tok)", "orig__fp4_tok", "center__fp4_tok", d14a["center_top10__fp4_tok"]["acc"]["macro_avg"]),
        ("INT4\n(tok)", "orig__int4_tok", "center__int4_tok", d14a["center_top10__int4_tok"]["acc"]["macro_avg"]),
        ("INT3\n(g=16)", "orig__int3_g16", "center__int3_g16", None),
        ("INT3\n(tok)", "orig__int3_tok", "center__int3_tok", d14a["center_top10__int3_tok"]["acc"]["macro_avg"]),
        ("2-bit\n(g=16)", "orig__int2_lloyd_g16", "center__int2_lloyd_g16", d14a["center_top10__int2_lloyd_g16"]["acc"]["macro_avg"]),
        ("2-bit\n(tok)", "orig__int2_lloyd_tok", "center__int2_lloyd_tok", d14a["center_top10__int2_lloyd_tok"]["acc"]["macro_avg"]),
        ("1-bit\n(tok)", "orig__binary_1b_tok", "center__binary_1b_tok", d14a["center_top10__binary_1b_tok"]["acc"]["macro_avg"]),
    ]
    xa = np.arange(len(act_items))
    ya_o = [act[r[1]]["acc"]["macro_avg"] for r in act_items]
    ya_c = [act[r[2]]["acc"]["macro_avg"] if r[2] else np.nan for r in act_items]
    ya_loop = [r[3] if r[3] is not None else np.nan for r in act_items]

    ax.axhline(bf16_macro, color="#666666", ls="--", lw=1.0, alpha=0.7)
    ax.axhline(t1_macro, color="#999999", ls=":", lw=1.1, alpha=0.85)
    ax.plot(xa, ya_o, "o-", color="#d62728", lw=2.1, ms=5.2, label="ALL 24L Acts — Original")
    ax.plot(xa, ya_c, "D-", color="#1f77b4", lw=2.3, ms=5.2, label="ALL 24L Acts — Centered Top-10")
    valid_l = [i for i, v in enumerate(ya_loop) if not np.isnan(v)]
    ax.plot(valid_l, [ya_loop[i] for i in valid_l], "^--", color="#2ca02c", lw=1.6, ms=5.0, alpha=0.85, label="Cross-Loop Only (Exp 14 ref)")

    ax.annotate("67.8%\n(+45.7pp)", (2, ya_c[2]), xytext=(2.4, 76.5), fontsize=7.8, color="#1f77b4", fontweight="bold",
                ha="center", arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.85))

    ax.set_xticks(xa)
    ax.set_xticklabels([r[0] for r in act_items], fontsize=7.6)
    ax.set_ylim(5, 84)
    ax.set_ylabel("Macro Accuracy (%) — 200 Held-Out Questions")
    ax.set_title("B. ALL 24L Activations + KV + Loop vs. Loop-Only")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Full-Model W + A + KV + Loop (25.1B Quantized Params)
    # ------------------------------------------------------------------
    ax = axes[2]
    wa_items = [
        ("W4(g16)\nA16", "W_fp4g16__A_bf16", None),
        ("W4(g16)\nA4(g16)", "W_fp4g16__A_fp4g16__orig", "W_fp4g16__A_fp4g16__center"),
        ("W4(g16)\nA4(tok)", "W_fp4g16__A_fp4tok__orig", "W_fp4g16__A_fp4tok__center"),
        ("W4(g128)\nI4(tok)", "W_int4g128__A_int4tok__orig", "W_int4g128__A_int4tok__center"),
        ("W4(g16)\nA3(g16)", "W_fp4g16__A_int3g16__orig", "W_fp4g16__A_int3g16__center"),
        ("W4(g16)\nA2(g16)", "W_fp4g16__A_int2g16__orig", "W_fp4g16__A_int2g16__center"),
        ("W3(g16)\nA16", "W_int3g16__A_bf16", None),
        ("W3(g16)\nA4(g16)", "W_int3g16__A_fp4g16__orig", "W_int3g16__A_fp4g16__center"),
        ("W3(g16)\nA3(g16)", "W_int3g16__A_int3g16__orig", "W_int3g16__A_int3g16__center"),
        ("W2(g16)\nA16", "W_int2g16__A_bf16", None),
    ]
    xw = np.arange(len(wa_items))
    w3 = 0.36
    ax.axhline(bf16_macro, color="#666666", ls="--", lw=1.0, alpha=0.7)
    ax.axhline(t1_macro, color="#999999", ls=":", lw=1.1, alpha=0.85)

    for i, (_, ko, kc) in enumerate(wa_items):
        vo = d15b[ko]["acc"]["macro_avg"]
        if kc is None:
            ax.bar(i, vo, width=0.44, color="#555555", alpha=0.85, edgecolor="black", lw=0.45,
                   label="Weights Only (A=BF16)" if i == 0 else None)
            ax.text(i, vo + 1.0, f"{vo:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        else:
            vc = d15b[kc]["acc"]["macro_avg"]
            ax.bar(i - w3 / 2, vo, width=w3, color="#d62728", alpha=0.88, edgecolor="black", lw=0.45,
                   label="Full W+A — Original" if i == 1 else None)
            ax.bar(i + w3 / 2, vc, width=w3, color="#1f77b4", alpha=0.88, edgecolor="black", lw=0.45,
                   label="Full W+A — Centered" if i == 1 else None)
            ax.text(i - w3 / 2, vo + 0.9, f"{vo:.0f}", ha="center", va="bottom", fontsize=6.8)
            ax.text(i + w3 / 2, vc + 0.9, f"{vc:.0f}", ha="center", va="bottom", fontsize=6.8)

    ax.set_xticks(xw)
    ax.set_xticklabels([r[0] for r in wa_items], fontsize=7.0)
    ax.set_ylim(0, 82)
    ax.set_ylabel("Macro Accuracy (%) — 200 Held-Out Questions")
    ax.set_title("C. Full 25.1B Weights + ALL Activations (W+A+KV)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.4, frameon=True)

    plt.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_PATH, dpi=200, bbox_inches="tight")
    shutil.copy2(FIG_PATH, ART_FIG)
    print(f"Saved {FIG_PATH} and {ART_FIG}")


if __name__ == "__main__":
    main()
