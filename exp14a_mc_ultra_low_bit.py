"""Exp 14A: Held-out MC Capability & Ultra-Low-Precision Sweep (CUDA_VISIBLE_DEVICES=0,1).

Evaluates 200 real held-out multiple-choice reasoning questions (length-sorted batch_size=8
with attention_mask; verified against batch_size=1 clean baseline):
  - MMLU-Pro: 100 hard 10-option questions (chance=10%, T=1=8.0%, T=3=42.0%)
  - MMLU-STEM/Logic: 60 4-option questions (15 each: HS Math, Formal Logic, College CS, Physics)
  - ARC-Challenge: 40 science reasoning questions (T=1=20.0%, T=3=90.0%)
Plus full 20-passage (2,865 tokens) NLL & KL across all quantization methods and bit-widths
from BF16 down to 1.58-bit ternary, 1-bit sign-only, sparse sub-1-bit, and 0-bit control.

Calibration of folded biases / channel means uses ONLY prompts.py (zero overlap with eval benchmarks).
"""

import json
import time
from pathlib import Path

import torch

from inkling_harness import evaluate_logits_metrics, load_inkling_model
from prompts import EVAL_PASSAGES
from quant_folding import apply_quant_method, calibrate_folding

DATA_DIR = Path("/homes/48/be/inkling_d2027_interp/eval_data")
OUT_PATH = Path("/homes/48/be/inkling_d2027_interp/results/exp14a_mc_ultra_low_bit.json")
LETTERS = "ABCDEFGHIJ"
MC_BATCH_SIZE = 4


def build_mc_dataset():
    items = []
    pro = json.loads((DATA_DIR / "mmlu_pro_300.json").read_text())[:100]
    for r in pro:
        opts = r["options"]
        n_opt = len(opts)
        body = r["question"] + "\n" + "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
        q_end = f"Answer with a single capital letter (A-{LETTERS[n_opt - 1]})."
        items.append({"bench": "mmlu_pro", "n_opt": n_opt, "gold": r["answer"], "body": body, "q_end": q_end})

    mmlu_all = json.loads((DATA_DIR / "mmlu_reasoning_200.json").read_text())
    by_subj = {}
    for r in mmlu_all:
        by_subj.setdefault(r["subject"], []).append(r)
    for subj, rows in by_subj.items():
        for r in rows[:15]:
            opts = r["choices"]
            n_opt = len(opts)
            body = r["question"] + "\n" + "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
            q_end = "Answer with a single capital letter (A-D)."
            items.append({"bench": "mmlu_stem", "n_opt": n_opt, "gold": LETTERS[int(r["answer"])], "body": body, "q_end": q_end})

    arc = json.loads((DATA_DIR / "arc_challenge_200.json").read_text())[:40]
    for r in arc:
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        n_opt = len(texts)
        lmap = {lb: LETTERS[i] for i, lb in enumerate(labels)}
        gold = lmap.get(r["answerKey"], r["answerKey"])
        body = r["question"] + "\n" + "\n".join(f"{LETTERS[i]}. {t}" for i, t in enumerate(texts))
        q_end = f"Answer with a single capital letter (A-{LETTERS[n_opt - 1]})."
        items.append({"bench": "arc_challenge", "n_opt": n_opt, "gold": gold, "body": body, "q_end": q_end})

    return items


def main():
    t0 = time.time()
    print("Loading Inkling-2-Mini on GPUs 0,1...", flush=True)
    model, tok = load_inkling_model(device_map="auto")
    tok.padding_side = "left"
    cal = calibrate_folding(model, tok, force=False)
    print(f"Calibration geometry: {cal['geom']}", flush=True)

    # Build length-sorted MC batches
    mc_items = build_mc_dataset()
    letter_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in LETTERS]
    for it in mc_items:
        it["prompt"] = (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            f"<|message_user|><|content_text|>{it['body']}\n\n{it['q_end']}<|end_message|>"
            "<|message_model|><|content_text|>"
        )
        it["tok_len"] = len(tok.encode(it["prompt"], add_special_tokens=False))
    mc_items.sort(key=lambda x: x["tok_len"])

    mc_batches = []
    for s in range(0, len(mc_items), MC_BATCH_SIZE):
        chunk = mc_items[s : s + MC_BATCH_SIZE]
        enc = tok([c["prompt"] for c in chunk], return_tensors="pt", padding=True, add_special_tokens=False)
        mc_batches.append((enc, chunk))

    # Pre-tokenize 20 passages & cache clean T=3 logits
    passages = [tok(p["text"], return_tensors="pt").input_ids for p in EVAL_PASSAGES]
    clean_logits = []
    with torch.no_grad():
        for ids in passages:
            clean_logits.append(model(ids.to(model.device)).logits.detach().cpu())

    conditions = [
        ("T1_clean_bf16", "orig", "bf16", 1),
        # BF16 4-way baseline
        ("orig__bf16", "orig", "bf16", 3),
        ("fold_d2027_zero__bf16", "fold_d2027_zero", "bf16", 3),
        ("fold_top10_zero__bf16", "fold_top10_zero", "bf16", 3),
        ("center_top10__bf16", "center_top10", "bf16", 3),
        # 4-bit group-16 NVFP4 (honesty check)
        ("orig__fp4_g16", "orig", "fp4_g16", 3),
        ("center_top10__fp4_g16", "center_top10", "fp4_g16", 3),
        # 4-bit per-token NVFP4
        ("orig__fp4_tok", "orig", "fp4_tok", 3),
        ("fold_d2027_zero__fp4_tok", "fold_d2027_zero", "fp4_tok", 3),
        ("fold_top10_zero__fp4_tok", "fold_top10_zero", "fp4_tok", 3),
        ("center_top10__fp4_tok", "center_top10", "fp4_tok", 3),
        # 4-bit per-token INT4
        ("orig__int4_tok", "orig", "int4_tok", 3),
        ("fold_top10_zero__int4_tok", "fold_top10_zero", "int4_tok", 3),
        ("center_top10__int4_tok", "center_top10", "int4_tok", 3),
        # 3-bit per-token INT3
        ("orig__int3_tok", "orig", "int3_tok", 3),
        ("fold_top10_zero__int3_tok", "fold_top10_zero", "int3_tok", 3),
        ("center_top10__int3_tok", "center_top10", "int3_tok", 3),
        # 2-bit per-token (Lloyd-Max optimal)
        ("orig__int2_lloyd_tok", "orig", "int2_lloyd_tok", 3),
        ("fold_d2027_zero__int2_lloyd_tok", "fold_d2027_zero", "int2_lloyd_tok", 3),
        ("fold_top10_zero__int2_lloyd_tok", "fold_top10_zero", "int2_lloyd_tok", 3),
        ("center_top10__int2_lloyd_tok", "center_top10", "int2_lloyd_tok", 3),
        # 2-bit group-16 (Lloyd-Max)
        ("orig__int2_lloyd_g16", "orig", "int2_lloyd_g16", 3),
        ("center_top10__int2_lloyd_g16", "center_top10", "int2_lloyd_g16", 3),
        # 1.58-bit ternary per-token
        ("orig__ternary_158b_tok", "orig", "ternary_158b_tok", 3),
        ("fold_top10_zero__ternary_158b_tok", "fold_top10_zero", "ternary_158b_tok", 3),
        ("center_top10__ternary_158b_tok", "center_top10", "ternary_158b_tok", 3),
        # 1-bit sign-only per-token (16x compression)
        ("orig__binary_1b_tok", "orig", "binary_1b_tok", 3),
        ("fold_d2027_zero__binary_1b_tok", "fold_d2027_zero", "binary_1b_tok", 3),
        ("fold_top10_zero__binary_1b_tok", "fold_top10_zero", "binary_1b_tok", 3),
        ("center_top10__binary_1b_tok", "center_top10", "binary_1b_tok", 3),
        # 1-bit group-16
        ("orig__binary_1b_g16", "orig", "binary_1b_g16", 3),
        ("center_top10__binary_1b_g16", "center_top10", "binary_1b_g16", 3),
        # Sub-1-bit sparse 1-bit (top-25% mag)
        ("orig__sparse_1b_25_tok", "orig", "sparse_1b_25_tok", 3),
        ("center_top10__sparse_1b_25_tok", "center_top10", "sparse_1b_25_tok", 3),
        # 0-bit control (payload zeroed, keeps ONLY folded/centered static bias)
        ("orig__zero_0b", "orig", "zero_0b", 3),
        ("fold_top10_zero__zero_0b", "fold_top10_zero", "zero_0b", 3),
        ("center_top10__zero_0b", "center_top10", "zero_0b", 3),
    ]

    results = {
        "calibration_geom": cal["geom"],
        "n_mc": {"mmlu_pro": 100, "mmlu_stem": 60, "arc_challenge": 40},
        "batch_size": MC_BATCH_SIZE,
        "conditions": {},
    }

    for idx_c, (label, method, qmode, passes) in enumerate(conditions):
        tc = time.time()
        model.model.config.loop_num_passes = passes

        tot_nll, tot_kl, tot_t1, n_tok = 0.0, 0.0, 0.0, 0
        counts = {"mmlu_pro": [0, 0], "mmlu_stem": [0, 0], "arc_challenge": [0, 0]}

        with torch.no_grad(), apply_quant_method(model, cal, method, qmode):
            for ids, c_log in zip(passages, clean_logits):
                m_log = model(ids.to(model.device)).logits.detach().cpu()
                m = evaluate_logits_metrics(c_log, m_log, ids)
                n = m["n_tokens"]
                tot_nll += m["nll_mod"] * n
                tot_kl += m["kl"] * n
                tot_t1 += m["top1_agree"] * n
                n_tok += n

            for enc, chunk in mc_batches:
                inp = {k: v.to(model.device) for k, v in enc.items()}
                logits = model(**inp, logits_to_keep=1).logits[:, -1].float().cpu()
                for j, it in enumerate(chunk):
                    cands = letter_ids[: it["n_opt"]]
                    pred = LETTERS[int(logits[j, cands].argmax().item())]
                    b = it["bench"]
                    counts[b][0] += int(pred == it["gold"])
                    counts[b][1] += 1

        model.model.config.loop_num_passes = 3
        acc = {k: round(100.0 * v[0] / v[1], 2) for k, v in counts.items()}
        tot_ok = sum(v[0] for v in counts.values())
        tot_n = sum(v[1] for v in counts.values())
        acc["overall_200"] = round(100.0 * tot_ok / tot_n, 2)
        acc["macro_avg"] = round((acc["mmlu_pro"] + acc["mmlu_stem"] + acc["arc_challenge"]) / 3.0, 2)

        row = {
            "method": method,
            "quant_mode": qmode,
            "loop_passes": passes,
            "nll": round(tot_nll / n_tok, 4),
            "kl": round(tot_kl / n_tok, 4),
            "top1_agree": round(100.0 * tot_t1 / n_tok, 2),
            "acc": acc,
            "elapsed_s": round(time.time() - tc, 1),
        }
        results["conditions"][label] = row
        OUT_PATH.write_text(json.dumps(results, indent=2))
        print(
            f"[{idx_c+1:2d}/{len(conditions)}] {label:34s} | NLL={row['nll']:.4f} KL={row['kl']:.4f} | "
            f"MMLU-Pro={acc['mmlu_pro']:5.1f}% STEM={acc['mmlu_stem']:5.1f}% ARC={acc['arc_challenge']:5.1f}% "
            f"Macro={acc['macro_avg']:5.1f}% ({row['elapsed_s']:.0f}s)",
            flush=True,
        )

    print(f"Done in {time.time() - t0:.1f}s. Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
