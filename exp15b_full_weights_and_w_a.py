"""Exp 15B (GPUs 2,3): Full 26B Weight Quantization & Full-Model W+A+KV+Loop Evaluation on 200 MC questions."""

import json
import time
from pathlib import Path

import torch

from exp14a_mc_ultra_low_bit import LETTERS, build_mc_dataset
from full_quant_utils import (
    FULL_CAL_CACHE,
    apply_full_act_quant,
    apply_weight_quant_inplace,
    backup_weights_cpu,
    calibrate_full_model,
)
from inkling_harness import evaluate_logits_metrics, load_inkling_model
from prompts import EVAL_PASSAGES

OUT_PATH = Path("/homes/48/be/inkling_d2027_interp/results/exp15b_full_weights_and_wa.json")


def main():
    t0 = time.time()
    print("Loading Inkling-2-Mini on GPUs 2,3 for Exp 15B...", flush=True)
    model, tok = load_inkling_model(device_map="auto")
    tok.padding_side = "left"

    # Wait briefly if 15A is writing calibration cache, otherwise calibrate directly
    if not FULL_CAL_CACHE.exists():
        full_cal = calibrate_full_model(model, tok, force=False)
    else:
        full_cal = torch.load(FULL_CAL_CACHE, map_location="cpu", weights_only=False)

    print("Backing up clean weights to host RAM...", flush=True)
    w_backup = backup_weights_cpu(model)
    n_params_q = sum(t.numel() for t in w_backup.values())
    print(f"Backed up {len(w_backup)} tensors ({n_params_q / 1e9:.2f}B parameters).", flush=True)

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

    def eval_wa(wmode, amode, center):
        tc = time.time()
        tot_nll, tot_kl, n_tok = 0.0, 0.0, 0
        counts = {"mmlu_pro": [0, 0], "mmlu_stem": [0, 0], "arc_challenge": [0, 0]}
        with torch.no_grad(), apply_full_act_quant(model, full_cal, amode, center):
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
            "wmode": wmode,
            "amode": amode,
            "center": center,
            "nll": round(tot_nll / n_tok, 4),
            "kl": round(tot_kl / n_tok, 4),
            "acc": acc,
            "elapsed_s": round(time.time() - tc, 1),
        }

    # Grouped by weight quantization mode so each in-place weight quant happens only once!
    schedule = [
        ("fp4_g16", [
            ("W_fp4g16__A_bf16", "bf16", False),
            ("W_fp4g16__A_fp4g16__orig", "fp4_g16", False),
            ("W_fp4g16__A_fp4g16__center", "fp4_g16", True),
            ("W_fp4g16__A_fp4tok__orig", "fp4_tok", False),
            ("W_fp4g16__A_fp4tok__center", "fp4_tok", True),
            ("W_fp4g16__A_int3g16__orig", "int3_g16", False),
            ("W_fp4g16__A_int3g16__center", "int3_g16", True),
            ("W_fp4g16__A_int2g16__orig", "int2_lloyd_g16", False),
            ("W_fp4g16__A_int2g16__center", "int2_lloyd_g16", True),
        ]),
        ("int4_g128", [
            ("W_int4g128__A_bf16", "bf16", False),
            ("W_int4g128__A_int4tok__orig", "int4_tok", False),
            ("W_int4g128__A_int4tok__center", "int4_tok", True),
        ]),
        ("int3_g16", [
            ("W_int3g16__A_bf16", "bf16", False),
            ("W_int3g16__A_fp4g16__orig", "fp4_g16", False),
            ("W_int3g16__A_fp4g16__center", "fp4_g16", True),
            ("W_int3g16__A_int3g16__orig", "int3_g16", False),
            ("W_int3g16__A_int3g16__center", "int3_g16", True),
        ]),
        ("int3_g128", [
            ("W_int3g128__A_bf16", "bf16", False),
        ]),
        ("int2_lloyd_g16", [
            ("W_int2g16__A_bf16", "bf16", False),
        ]),
    ]

    out = {"quantized_params_B": round(n_params_q / 1e9, 3), "conditions": {}}

    for wmode, act_list in schedule:
        tw = time.time()
        print(f"\n--- Applying weight quantization: {wmode} ---", flush=True)
        apply_weight_quant_inplace(model, w_backup, wmode)
        print(f"    Weights quantized in {time.time() - tw:.1f}s", flush=True)
        for label, amode, ctr in act_list:
            row = eval_wa(wmode, amode, ctr)
            out["conditions"][label] = row
            OUT_PATH.write_text(json.dumps(out, indent=2))
            a = row["acc"]
            print(
                f"[W+A] {label:32s} | NLL={row['nll']:.4f} KL={row['kl']:.4f} | "
                f"Pro={a['mmlu_pro']:5.1f}% STEM={a['mmlu_stem']:5.1f}% ARC={a['arc_challenge']:5.1f}% Macro={a['macro_avg']:5.1f}% ({row['elapsed_s']:.0f}s)",
                flush=True,
            )

    print(f"Exp 15B done in {time.time() - t0:.1f}s. Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
