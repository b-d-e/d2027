"""Exp 14B Shard 2 (GPUs 0,1): Run sub-4-bit generative MATH-500 + GSM8K conditions in parallel."""

import json
import time
from pathlib import Path

from exp14b_generative_math_eval import (
    build_problems,
    grade_gsm8k,
    grade_math500,
    run_batched_gen,
)
from inkling_harness import load_inkling_model
from quant_folding import apply_quant_method, calibrate_folding

OUT_PATH = Path("/homes/48/be/inkling_d2027_interp/results/exp14b_generative_math_shard2.json")


def main():
    t0 = time.time()
    print("Loading Inkling-2-Mini on GPUs 0,1 for Exp 14B Shard 2...", flush=True)
    model, tok = load_inkling_model(device_map="auto")
    tok.padding_side = "left"
    cal = calibrate_folding(model, tok, force=False)
    math_probs, gsm_probs = build_problems()

    conditions = [
        ("orig__int2_lloyd_tok", "orig", "int2_lloyd_tok", 3),
        ("fold_top10_zero__int2_lloyd_tok", "fold_top10_zero", "int2_lloyd_tok", 3),
        ("center_top10__int2_lloyd_tok", "center_top10", "int2_lloyd_tok", 3),
        ("orig__binary_1b_tok", "orig", "binary_1b_tok", 3),
        ("fold_top10_zero__binary_1b_tok", "fold_top10_zero", "binary_1b_tok", 3),
        ("center_top10__binary_1b_tok", "center_top10", "binary_1b_tok", 3),
        ("center_top10__sparse_1b_25_tok", "center_top10", "sparse_1b_25_tok", 3),
        ("center_top10__zero_0b", "center_top10", "zero_0b", 3),
    ]

    results = {"n_math500": len(math_probs), "n_gsm8k": len(gsm_probs), "conditions": {}}

    for idx_c, (label, method, qmode, passes) in enumerate(conditions):
        tc = time.time()
        model.model.config.loop_num_passes = passes
        with apply_quant_method(model, cal, method, qmode):
            m_outs = run_batched_gen(model, tok, math_probs, max_new_tokens=192, batch_size=10)
            g_outs = run_batched_gen(model, tok, gsm_probs, max_new_tokens=160, batch_size=10)
        model.model.config.loop_num_passes = 3

        m_ok, m_by_lvl = 0, {str(l): [0, 0] for l in (1, 2, 3, 4, 5)}
        m_samples = []
        for p, txt in zip(math_probs, m_outs):
            ok, pred = grade_math500(txt, p["gold"])
            m_ok += int(ok)
            m_by_lvl[str(p["level"])][0] += int(ok)
            m_by_lvl[str(p["level"])][1] += 1
            m_samples.append({"id": p["id"], "level": p["level"], "gold": p["gold"], "pred": pred, "ok": ok})

        g_ok = 0
        g_samples = []
        for p, txt in zip(gsm_probs, g_outs):
            ok, pred = grade_gsm8k(txt, p["gold"])
            g_ok += int(ok)
            g_samples.append({"id": p["id"], "pred": pred, "ok": ok})

        row = {
            "method": method,
            "quant_mode": qmode,
            "loop_passes": passes,
            "math500_acc": round(100.0 * m_ok / len(math_probs), 2),
            "math500_by_level": {k: round(100.0 * v[0] / v[1], 1) for k, v in m_by_lvl.items()},
            "gsm8k_acc": round(100.0 * g_ok / len(gsm_probs), 2),
            "combined_acc": round(100.0 * (m_ok + g_ok) / (len(math_probs) + len(gsm_probs)), 2),
            "elapsed_s": round(time.time() - tc, 1),
            "math500_samples": m_samples[:10],
            "gsm8k_samples": g_samples[:10],
        }
        results["conditions"][label] = row
        OUT_PATH.write_text(json.dumps(results, indent=2))
        print(
            f"[S2 {idx_c+1}/{len(conditions)}] {label:32s} | MATH-500={row['math500_acc']:5.1f}% "
            f"(L1-5:{[row['math500_by_level'][str(l)] for l in range(1,6)]}) | "
            f"GSM8K={row['gsm8k_acc']:5.1f}% | Comb={row['combined_acc']:5.1f}% ({row['elapsed_s']:.0f}s)",
            flush=True,
        )

    print(f"Shard 2 done in {time.time() - t0:.1f}s. Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
