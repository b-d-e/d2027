"""Experiment 1: Verify harness parity and replicate Goodfire's descriptive D_2027 findings."""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from inkling_harness import ForwardTrace, load_inkling_model, patch_text_model
from prompts import EVAL_PASSAGES

OUT_DIR = Path("/homes/48/be/inkling_d2027_interp/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def main():
    t0 = time.time()
    print("Loading Inkling-2-Mini (Inkling2LoopForCausalLM, bf16)...")
    model, tokenizer = load_inkling_model(device_map="auto")
    print(f"Loaded in {time.time() - t0:.1f}s")
    print("Device map summary:", {k: str(v) for k, v in model.hf_device_map.items()})

    # 1. Exact parity check
    test_text = EVAL_PASSAGES[0]["text"]
    enc = tokenizer(test_text, return_tensors="pt")
    input_ids = enc["input_ids"].to(model.device)
    logits_ref = model(input_ids=input_ids).logits
    trace0 = ForwardTrace()
    with patch_text_model(model, spec=None, trace=trace0, record_sublayer_dim=2027, record_full_blocks=True):
        logits_pat = model(input_ids=input_ids).logits
    max_diff = (logits_ref.float() - logits_pat.float()).abs().max().item()
    mean_diff = (logits_ref.float() - logits_pat.float()).abs().mean().item()
    print(f"[Parity Check] max_abs_diff={max_diff:.3e}, mean_abs_diff={mean_diff:.3e}")
    assert max_diff < 1e-3, f"Parity check failed: max_diff={max_diff}"

    # 2. Run across all EVAL_PASSAGES and accumulate stats
    D = model.config.hidden_size  # 2304
    assert D == 2304
    msg_q = model.model.message_input.query.detach().float().cpu()  # (12, 4, 2304)

    block_names = ["v0", "v1", "v2_L0", "v3_L0", "v2_L1", "v3_L1", "v2_L2", "v3_L2", "v4"]
    sum_rms = {k: torch.zeros(D, dtype=torch.float64) for k in block_names}
    sum_rms_sq = {k: torch.zeros(D, dtype=torch.float64) for k in block_names}
    sum_raw_2027 = {k: 0.0 for k in block_names}
    sum_raw_norm_sq = {k: 0.0 for k in block_names}
    sum_raw_2027_sq = {k: 0.0 for k in block_names}

    # Sublayer writes to d_2027: key = (loop_idx, layer_idx)
    attn_writes = {}
    mlp_writes = {}

    # Cross-loop beta3 & gap: loop_idx in {1, 2}, shape (12, 4)
    beta3_sum = {1: torch.zeros(12, 4, dtype=torch.float64), 2: torch.zeros(12, 4, dtype=torch.float64)}
    gap_sum = {1: torch.zeros(12, 4, dtype=torch.float64), 2: torch.zeros(12, 4, dtype=torch.float64)}
    # Coordinate-wise gap contribution: (12, 4, D) for loop 1->2 and loop 2->3
    coord_gap_sum = {1: torch.zeros(12, 4, D, dtype=torch.float64), 2: torch.zeros(12, 4, D, dtype=torch.float64)}

    # Coda depth-wise attention weights
    coda_attn_alpha_sum = {}
    coda_mlp_alpha_sum = {}
    final_alpha_sum = None

    total_tokens = 0
    for idx, p in enumerate(EVAL_PASSAGES):
        ids = tokenizer(p["text"], return_tensors="pt")["input_ids"].to(model.device)
        n_tok = ids.shape[1]
        total_tokens += n_tok
        tr = ForwardTrace()
        with patch_text_model(model, spec=None, trace=tr, record_sublayer_dim=2027, record_full_blocks=True):
            _ = model(input_ids=ids)

        for k in block_names:
            x_rms = tr.block_sums_rms[k][0].double()  # (T, D)
            x_raw = tr.block_sums_raw[k][0].double()
            sum_rms[k] += x_rms.sum(dim=0)
            sum_rms_sq[k] += x_rms.square().sum(dim=0)
            sum_raw_2027[k] += x_raw[:, 2027].sum().item()
            sum_raw_2027_sq[k] += x_raw[:, 2027].square().sum().item()
            sum_raw_norm_sq[k] += x_raw.square().sum().item()

        for key, val in tr.attn_out_d.items():
            attn_writes[key] = attn_writes.get(key, 0.0) + val[0].double().sum().item()
        for key, val in tr.mlp_out_d.items():
            mlp_writes[key] = mlp_writes.get(key, 0.0) + val[0].double().sum().item()

        for target_loop in (1, 2):
            beta3_sum[target_loop] += tr.beta3[target_loop][0].double().sum(dim=0)  # (12, 4)
            gap_sum[target_loop] += tr.logit_gap[target_loop][0].double().sum(dim=0)
            src = target_loop - 1
            delta = (tr.block_sums_rms[f"v3_L{src}"][0] - tr.block_sums_rms[f"v2_L{src}"][0]).double()  # (T, D)
            delta_sum = delta.sum(dim=0)  # (D,)
            coord_gap_sum[target_loop] += msg_q.double() * delta_sum[None, None, :] / math.sqrt(D)

        for li, a in tr.coda_attn_alpha.items():
            # shape (1, T, nq, nb)
            coda_attn_alpha_sum[li] = coda_attn_alpha_sum.get(li, torch.zeros_like(a[0, 0], dtype=torch.float64)) + a[0].double().sum(dim=0)
        for li, a in tr.coda_mlp_alpha.items():
            coda_mlp_alpha_sum[li] = coda_mlp_alpha_sum.get(li, torch.zeros_like(a[0, 0], dtype=torch.float64)) + a[0].double().sum(dim=0)
        fa = tr.final_alpha[0].double().sum(dim=0)
        final_alpha_sum = fa if final_alpha_sum is None else final_alpha_sum + fa

    print(f"\nProcessed {len(EVAL_PASSAGES)} passages, total_tokens={total_tokens}")

    # Summarize block sums & outliers
    print("\n=== Block Sums: d_2027 RMS-normalized value & % of squared norm ===")
    block_stats = {}
    for k in block_names:
        mean_rms_vec = sum_rms[k] / total_tokens
        mean_sq_vec = sum_rms_sq[k] / total_tokens
        d2027_mean = mean_rms_vec[2027].item()
        d2027_sq_frac = mean_sq_vec[2027].item() / D
        top_vals, top_idx = torch.topk(mean_sq_vec, 10)
        block_stats[k] = {
            "d2027_rms_mean": d2027_mean,
            "d2027_sq_norm_frac": d2027_sq_frac,
            "d2027_raw_mean": sum_raw_2027[k] / total_tokens,
            "d2027_raw_sq_frac": sum_raw_2027_sq[k] / sum_raw_norm_sq[k],
            "top10_dims": top_idx.tolist(),
            "top10_rms_means": [mean_rms_vec[i].item() for i in top_idx.tolist()],
            "top10_sq_fracs": [(v / D).item() for v in top_vals],
        }
        print(
            f"  {k:6s}: d2027_rms={d2027_mean:+7.2f} ({100*d2027_sq_frac:5.2f}% sq-norm) | "
            f"top3 dims={top_idx[:3].tolist()} ({[round(100*(v/D).item(), 1) for v in top_vals[:3]]}%)"
        )

    # Summarize Layer 17 (Goodfire Layer 18) and all loop layers writing to d_2027
    print("\n=== Per-layer writes to d_2027 (mean raw output, attn / mlp) ===")
    writes_summary = {}
    for loop_idx in (-1, 0, 1, 2):
        keys = sorted([k for k in attn_writes if k[0] == loop_idx], key=lambda x: x[1])
        if not keys:
            continue
        lbl = "Prelude/Coda" if loop_idx == -1 else f"Loop {loop_idx+1}"
        print(f"  -- {lbl} --")
        for key in keys:
            li = key[1]
            am = attn_writes[key] / total_tokens
            mm = mlp_writes[key] / total_tokens
            writes_summary[f"L{loop_idx}_layer{li}"] = {"attn": am, "mlp": mm, "total": am + mm}
            if abs(am) > 5 or abs(mm) > 5 or li in (11, 12, 16, 17, 18):
                print(f"    layer {li:2d} (GF {li+1:2d}): attn={am:+8.2f}, mlp={mm:+8.2f}, sum={am+mm:+8.2f}")

    # Summarize cross-loop beta3 and coordinate-wise gap decomposition
    print("\n=== Cross-loop beta_3 (weight on Block 3) & d_2027 % contribution to (s3 - s2) ===")
    crossloop_summary = {}
    head_names = ["Q", "K", "V", "MLP"]
    for target_loop in (1, 2):
        b3 = beta3_sum[target_loop] / total_tokens  # (12, 4)
        gp = gap_sum[target_loop] / total_tokens  # (12, 4)
        cg = coord_gap_sum[target_loop] / total_tokens  # (12, 4, D)
        print(f"\n  --- Target Loop {target_loop+1} (reading Loop {target_loop}'s B2 vs B3) ---")
        crossloop_summary[f"loop{target_loop+1}"] = {}
        for lli in range(12):
            phys_l = 6 + lli
            row_info = {}
            parts = []
            for hi, hn in enumerate(head_names):
                b3_v = b3[lli, hi].item()
                gp_v = gp[lli, hi].item()
                c2027 = cg[lli, hi, 2027].item()
                pct = 100.0 * c2027 / gp_v if abs(gp_v) > 1e-6 else 0.0
                top5_v, top5_i = torch.topk(cg[lli, hi], 5)
                top5_pct = 100.0 * top5_v.sum().item() / gp_v if abs(gp_v) > 1e-6 else 0.0
                row_info[hn] = {
                    "beta3": b3_v,
                    "gap": gp_v,
                    "d2027_contrib": c2027,
                    "d2027_pct": pct,
                    "top5_dims": top5_i.tolist(),
                    "top5_pct": top5_pct,
                    "u_2027": msg_q[lli, hi, 2027].item(),
                }
                parts.append(f"{hn}: b3={b3_v:.3f} gap={gp_v:+.2f} d2027={pct:+.1f}%")
            crossloop_summary[f"loop{target_loop+1}"][f"layer{phys_l}_GF{phys_l+1}"] = row_info
            print(f"    L{phys_l:2d} (GF{phys_l+1:2d}): " + " | ".join(parts))

    # Top-5 dims specifically at Layer 12 (GF Layer 13) Loop 2 (Goodfire's spotlight!)
    print("\n=== Detailed Spotlight: Layer 12 (GF Layer 13), Loop 2 (reading Loop 1) ===")
    cg_l12 = coord_gap_sum[1][6] / total_tokens  # loop_layer_idx 6 = phys layer 12 = GF 13
    gp_l12 = gap_sum[1][6] / total_tokens
    for hi, hn in enumerate(head_names):
        top10_v, top10_i = torch.topk(cg_l12[hi], 10)
        tot = gp_l12[hi].item()
        items = [(int(i), round(100.0 * v.item() / tot, 1)) for i, v in zip(top10_i, top10_v)]
        print(f"  {hn:3s} (gap={tot:+.3f}): top10 (dim, %gap) = {items}")

    # Also check Block 4 (Coda) attention weights onto [v0, v1, v2_L2, v3_L2, partial_v4]
    print("\n=== Coda (Block 4) Depth-wise Attention Weights & Query weights on d_2027 ===")
    coda_summary = {}
    for li in range(18, 24):
        aa = (coda_attn_alpha_sum[li] / total_tokens).tolist()
        ma = (coda_mlp_alpha_sum[li] / total_tokens).tolist()
        aq_2027 = model.model.layers[li].attention_input.query.detach().float().cpu()[..., 2027].tolist()
        mq_2027 = model.model.layers[li].mlp_input.query.detach().float().cpu()[..., 2027].tolist()
        coda_summary[f"layer{li}_GF{li+1}"] = {
            "attn_alpha": aa,
            "mlp_alpha": ma,
            "attn_q_2027": aq_2027,
            "mlp_q_2027": mq_2027,
        }
        print(f"  L{li} (GF{li+1}): attn_alpha={[round(x,3) for x in aa[0]]} (q2027={np.round(aq_2027,2)}) | mlp_alpha={[round(x,3) for x in ma[0]]} (q2027={np.round(mq_2027,2)})")
    fa_mean = (final_alpha_sum / total_tokens).tolist()
    fq_2027 = model.model.final_input.query.detach().float().cpu()[2027].item()
    coda_summary["final_input"] = {"alpha": fa_mean, "q_2027": fq_2027}
    print(f"  FinalInput: alpha={[round(x,3) for x in fa_mean[0]]} (q2027={fq_2027:+.2f})")

    # Save full JSON
    results = {
        "total_tokens": total_tokens,
        "parity_max_abs_diff": max_diff,
        "block_stats": block_stats,
        "writes_d2027": writes_summary,
        "crossloop": crossloop_summary,
        "coda": coda_summary,
    }
    out_path = OUT_DIR / "exp1_replication.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
