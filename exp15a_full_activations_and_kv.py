"""Exp 15A (GPUs 0,1): Full 48-layer KV-cache & Full 24-layer All-Activation Quantization on 200 MC questions."""

import json
import time
from pathlib import Path

import torch

from exp14a_mc_ultra_low_bit import LETTERS, build_mc_dataset
from full_quant_utils import apply_full_act_quant, apply_kv_quant, calibrate_full_model
from inkling_harness import evaluate_logits_metrics, load_inkling_model
from prompts import EVAL_PASSAGES

OUT_PATH = Path("/homes/48/be/inkling_d2027_interp/results/exp15a_full_act_and_kv.json")


def main():
    t0 = time.time()
    print("Loading Inkling-2-Mini on GPUs 0,1 for Exp 15A...", flush=True)
    model, tok = load_inkling_model(device_map="auto")
    tok.padding_side = "left"
    full_cal = calibrate_full_model(model, tok, force=True)
    print("Calibrated full-model Top-10 stats across all 24 layers.", flush=True)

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
    for s in range(0, len(mc_items), 4):
        chunk = mc_items[s : s + 4]
        enc = tok([c["prompt"] for c in chunk], return_tensors="pt", padding=True, add_special_tokens=False)
        mc_batches.append((enc, chunk))

    passages = [tok(p["text"], return_tensors="pt").input_ids for p in EVAL_PASSAGES]
    clean_logits = []
    with torch.no_grad():
        for ids in passages:
            clean_logits.append(model(ids.to(model.device)).logits.detach().cpu())

    def eval_cond(ctx_mgr):
        tc = time.time()
        tot_nll, tot_kl, n_tok = 0.0, 0.0, 0
        counts = {"mmlu_pro": [0, 0], "mmlu_stem": [0, 0], "arc_challenge": [0, 0]}
        with torch.no_grad(), ctx_mgr:
            for ids, c_log in zip(passages, clean_logits):
                m_log = model(ids.to(model.device)).logits.detach().cpu()
                m = evaluate_logits_metrics(c_log, m_log, ids)
                n = m["n_tokens"]
                tot_nll += m["nll_mod"] * n
                tot_kl += m["kl"] * n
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
        acc = {k: round(100.0 * v[0] / v[1], 2) for k, v in counts.items()}
        acc["macro_avg"] = round((acc["mmlu_pro"] + acc["mmlu_stem"] + acc["arc_challenge"]) / 3.0, 2)
        return {
            "nll": round(tot_nll / n_tok, 4),
            "kl": round(tot_kl / n_tok, 4),
            "acc": acc,
            "elapsed_s": round(time.time() - tc, 1),
        }

    out = {"kv_cache_48L": {}, "full_activations_24L": {}}

    # Part 1: Full 48-layer KV cache quantization
    kv_grid = [
        ("fp4_g16", False), ("fp4_g16", True),
        ("fp4_tok", False), ("fp4_tok", True),
        ("int4_tok", False), ("int4_tok", True),
        ("int3_tok", False), ("int3_tok", True),
        ("int2_lloyd_g16", False), ("int2_lloyd_g16", True),
        ("int2_lloyd_tok", False), ("int2_lloyd_tok", True),
        ("binary_1b_tok", False), ("binary_1b_tok", True),
    ]
    for qm, ctr in kv_grid:
        tag = f"{'center' if ctr else 'orig'}__{qm}"
        row = eval_cond(apply_kv_quant(model, full_cal, qm, ctr))
        out["kv_cache_48L"][tag] = row
        OUT_PATH.write_text(json.dumps(out, indent=2))
        a = row["acc"]
        print(
            f"[KV-48L]  {tag:24s} | NLL={row['nll']:.4f} KL={row['kl']:.4f} | "
            f"Pro={a['mmlu_pro']:5.1f}% STEM={a['mmlu_stem']:5.1f}% ARC={a['arc_challenge']:5.1f}% Macro={a['macro_avg']:5.1f}% ({row['elapsed_s']:.0f}s)",
            flush=True,
        )

    # Part 2: ALL 24-layer activations simultaneously (Attn LN + KV + o_in + MLP LN + v2/v3 + Gate x)
    act_grid = [
        ("int8_tok", False),
        ("fp4_g16", False), ("fp4_g16", True),
        ("fp4_tok", False), ("fp4_tok", True),
        ("int4_tok", False), ("int4_tok", True),
        ("int3_g16", False), ("int3_g16", True),
        ("int3_tok", False), ("int3_tok", True),
        ("int2_lloyd_g16", False), ("int2_lloyd_g16", True),
        ("int2_lloyd_tok", False), ("int2_lloyd_tok", True),
        ("binary_1b_tok", False), ("binary_1b_tok", True),
    ]
    for qm, ctr in act_grid:
        tag = f"{'center' if ctr else 'orig'}__{qm}"
        row = eval_cond(apply_full_act_quant(model, full_cal, qm, ctr))
        out["full_activations_24L"][tag] = row
        OUT_PATH.write_text(json.dumps(out, indent=2))
        a = row["acc"]
        print(
            f"[ALL-ACT] {tag:24s} | NLL={row['nll']:.4f} KL={row['kl']:.4f} | "
            f"Pro={a['mmlu_pro']:5.1f}% STEM={a['mmlu_stem']:5.1f}% ARC={a['arc_challenge']:5.1f}% Macro={a['macro_avg']:5.1f}% ({row['elapsed_s']:.0f}s)",
            flush=True,
        )

    print(f"Exp 15A done in {time.time() - t0:.1f}s. Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
