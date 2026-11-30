"""Experiment 7: Direct comparison with `thinkingmachines/TML-d24-varloop-research` (variable-loop checkpoint).
Tests:
1. Whether varloop also develops a massive outlier bias wire (same dim 2027 or different?)
2. Variable loop depth T = 1..5: NLL, top-outlier trajectory, Layer 18 writes, and cross-loop beta3
   (testing whether the Loop-3 negative flip & Loop-4 beta3 crash disappear when trained for variable depth!)
3. Weight-space check in MessageGate.down_proj and causal path-patching (keys vs gate vs stream + static-bias rescue).
"""

import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from inkling_harness import (
    ForwardTrace,
    InterventionSpec,
    evaluate_logits_metrics,
    patch_text_model,
)
from prompts import EVAL_PASSAGES

OUT_DIR = Path("/homes/48/be/inkling_d2027_interp/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_varloop_model(device_map: str = "auto"):
    os.environ["HF_HOME"] = "/homes/48/be/hf"
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    snaps = glob.glob("/homes/48/be/hf/hub/models--thinkingmachines--TML-d24-varloop-research/snapshots/*")
    assert snaps, "Varloop snapshot not found!"
    snap_dir = snaps[0]
    tokenizer = AutoTokenizer.from_pretrained(snap_dir, local_files_only=True)
    model = Inkling2LoopForCausalLM.from_pretrained(
        snap_dir,
        dtype=torch.bfloat16,
        device_map=device_map,
        local_files_only=True,
    )
    model.eval()
    return model, tokenizer, snap_dir


@torch.no_grad()
def main():
    t0 = time.time()
    print("Loading thinkingmachines/TML-d24-varloop-research (bf16)...")
    model, tokenizer, snap_dir = load_varloop_model(device_map="auto")
    print(f"Loaded from {snap_dir} in {time.time() - t0:.1f}s")
    print("Config loop_num_passes:", model.model.config.loop_num_passes)

    encoded_passages = []
    for p in EVAL_PASSAGES:
        ids = tokenizer(p["text"], return_tensors="pt")["input_ids"].to(model.device)
        encoded_passages.append({"id": p["id"], "domain": p["domain"], "input_ids": ids})

    # 1. Exact parity check
    ids0 = encoded_passages[0]["input_ids"]
    ref = model(input_ids=ids0).logits
    with patch_text_model(model, spec=None, trace=ForwardTrace(), record_sublayer_dim=None, record_full_blocks=False):
        pat = model(input_ids=ids0).logits
    max_diff = (ref.float() - pat.float()).abs().max().item()
    print(f"[Varloop Parity Check] max_abs_diff={max_diff:.3e}")
    assert max_diff < 1e-3

    # 2. Discover top outlier coordinates at T=5 across 8 diverse passages (matching exp4 subset!)
    subset = encoded_passages[:8]
    D = model.config.hidden_size
    model.model.config.loop_num_passes = 5

    v3_rms_sq_sum = {t: torch.zeros(D, dtype=torch.float64) for t in range(5)}
    v3_rms_sum = {t: torch.zeros(D, dtype=torch.float64) for t in range(5)}
    v2_rms_sum = {t: torch.zeros(D, dtype=torch.float64) for t in range(5)}
    tot_t_sub = 0
    for item in subset:
        tr = ForwardTrace()
        with patch_text_model(model, spec=None, trace=tr, record_sublayer_dim=None, record_full_blocks=True):
            _ = model(input_ids=item["input_ids"])
        nt = item["input_ids"].shape[1]
        tot_t_sub += nt
        for t in range(5):
            x3 = tr.block_sums_rms[f"v3_L{t}"][0].double()
            x2 = tr.block_sums_rms[f"v2_L{t}"][0].double()
            v3_rms_sum[t] += x3.sum(0)
            v3_rms_sq_sum[t] += x3.square().sum(0)
            v2_rms_sum[t] += x2.sum(0)

    top10_v, top10_i = torch.topk(v3_rms_sq_sum[0] / tot_t_sub, 10)
    top_dim = int(top10_i[0].item())
    top10_dims = top10_i.tolist()
    print(f"\n=== Varloop Top-10 v3_L0 Outlier Dims ===")
    for rank, (d, sqv) in enumerate(zip(top10_dims, top10_v.tolist()), 1):
        m_traj = [round((v3_rms_sum[t][d] / tot_t_sub).item(), 1) for t in range(5)]
        print(f"  #{rank:2d} dim {d:4d}: sq_frac={100*sqv/D:5.2f}% | v3_rms L1..L5 = {m_traj}")
    d2027_traj = [round((v3_rms_sum[t][2027] / tot_t_sub).item(), 1) for t in range(5)]
    print(f"  (Check dim 2027 specifically: v3_rms L1..L5 = {d2027_traj}, sq_frac_L1 = {100*(v3_rms_sq_sum[0][2027]/tot_t_sub).item()/D:.2f}%)")

    # 3. Variable Loop Passes T = 1, 2, 3, 4, 5 (exact mirror of Exp 4C!)
    print(f"\n=== Varloop Variable Passes T=1..5 (tracking top outlier dim={top_dim}) ===")
    loop_results = {}
    for T in (1, 2, 3, 4, 5):
        model.model.config.loop_num_passes = T
        tot_nll = 0.0
        tot_tok = 0
        v2_top = {t: [] for t in range(T)}
        v3_top = {t: [] for t in range(T)}
        l17_w = {t: [] for t in range(T)}
        b3_mean = {t: [] for t in range(1, T)}
        b3_l12q = {t: [] for t in range(1, T)}

        for item in subset:
            ids = item["input_ids"]
            tr = ForwardTrace()
            with patch_text_model(model, spec=None, trace=tr, record_sublayer_dim=top_dim, record_full_blocks=True):
                logits = model(input_ids=ids).logits
            logp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            targets = ids[:, 1:].to(logp.device)
            tot_nll += F.nll_loss(logp.reshape(-1, logp.size(-1)), targets.reshape(-1), reduction="sum").item()
            tot_tok += targets.numel()
            for t in range(T):
                v2_top[t].append(tr.block_sums_rms[f"v2_L{t}"][0, :, top_dim].mean().item())
                v3_top[t].append(tr.block_sums_rms[f"v3_L{t}"][0, :, top_dim].mean().item())
                l17_w[t].append((tr.attn_out_d[(t, 17)][0] + tr.mlp_out_d[(t, 17)][0]).mean().item())
            for t in range(1, T):
                b3_mean[t].append(tr.beta3[t][0].mean().item())
                b3_l12q[t].append(tr.beta3[t][0, :, 6, 0].mean().item())

        mean_nll = tot_nll / tot_tok
        r = {
            "nll": round(mean_nll, 4),
            "v2_top_rms": [round(float(np.mean(v2_top[t])), 2) for t in range(T)],
            "v3_top_rms": [round(float(np.mean(v3_top[t])), 2) for t in range(T)],
            "l18_write_top": [round(float(np.mean(l17_w[t])), 2) for t in range(T)],
            "beta3_mean": [round(float(np.mean(b3_mean[t])), 3) for t in range(1, T)],
            "beta3_L13_Q": [round(float(np.mean(b3_l12q[t])), 3) for t in range(1, T)],
        }
        loop_results[f"T={T}"] = r
        print(
            f"  T={T}: NLL={r['nll']:.4f} | v3_d{top_dim}={r['v3_top_rms']} | "
            f"L18_w={r['l18_write_top']} | b3={r['beta3_mean']} | L13Q_b3={r['beta3_L13_Q']}",
            flush=True,
        )

    # 4. Check MessageGate.down_proj rank of top_dim (and top10_dims) in varloop
    print(f"\n=== Varloop mlp_message_gate.down_proj (message half) Ranks for top_dim={top_dim} ===")
    gate_ranks = {}
    for phys in range(6, 18):
        w_m = model.model.layers[phys].mlp_message_gate.down_proj.weight.detach().float().cpu()[:, D:]
        cn = w_m.norm(dim=0)
        med = cn.median().item()
        rk = int((cn > cn[top_dim]).sum().item()) + 1
        gate_ranks[f"GF{phys+1}"] = {"rank": rk, "ratio": round(cn[top_dim].item() / med, 2)}
    print("  L7..L18:", [(k, v["rank"], f"{v['ratio']}x") for k, v in gate_ranks.items()])

    # 5. Quick causal path-patching at T=3 across all 20 passages!
    model.model.config.loop_num_passes = 3
    clean_logits = [model(input_ids=item["input_ids"]).logits.detach() for item in encoded_passages]

    specs = [
        ("varloop_top_zero", InterventionSpec(mode="block3_post_rms", dims=[top_dim], source_loops={0, 1}, op="zero")),
        ("varloop_top_flip_full", InterventionSpec(mode="block3_post_rms", dims=[top_dim], source_loops={0, 1}, op="scale", value=-1.0)),
        ("varloop_top_flip_keys", InterventionSpec(mode="crossloop_keys_only", dims=[top_dim], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("varloop_top_flip_vals", InterventionSpec(mode="crossloop_values_only", dims=[top_dim], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("varloop_top_flip_gate", InterventionSpec(mode="crossloop_gate_only", dims=[top_dim], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("varloop_top_flip_stream", InterventionSpec(mode="crossloop_stream_only", dims=[top_dim], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("varloop_L3_coda_zero", InterventionSpec(mode="coda_v3_post_rms", dims=[top_dim], source_loops={2}, op="zero", post_rms=True)),
        ("varloop_beta_force_0.0", InterventionSpec(mode="crossloop_beta_override", source_loops={0, 1}, op="beta_set", value=0.0)),
    ]

    print(f"\n=== Varloop Causal Path-Patching (T=3, top_dim={top_dim}, 20 passages) ===")
    causal_res = {}
    for cname, spec in specs:
        tot_tok = 0
        w_dnll = 0.0
        w_kl = 0.0
        w_top1 = 0.0
        b2_s = 0.0
        nt_all = 0
        for item, c_log in zip(encoded_passages, clean_logits):
            tr = ForwardTrace()
            with patch_text_model(model, spec=spec, trace=tr, record_sublayer_dim=None, record_full_blocks=False):
                m_log = model(input_ids=item["input_ids"]).logits
            m = evaluate_logits_metrics(c_log, m_log, item["input_ids"])
            n = m["n_tokens"]
            tot_tok += n
            w_dnll += m["delta_nll"] * n
            w_kl += m["kl"] * n
            w_top1 += m["top1_agree"] * n
            nt = item["input_ids"].shape[1]
            nt_all += nt
            b2_s += tr.beta3[1][0].double().mean(dim=(-2, -1)).sum().item()
        r = {
            "delta_nll": round(w_dnll / tot_tok, 4),
            "kl": round(w_kl / tot_tok, 4),
            "top1": round(100.0 * w_top1 / tot_tok, 1),
            "b3_L2": round(b2_s / nt_all, 3),
        }
        causal_res[cname] = r
        print(f"  {cname:26s} | dNLL={r['delta_nll']:+.4f} | KL={r['kl']:.4f} | Top1={r['top1']:5.1f}% | b3_L2={r['b3_L2']:.3f}", flush=True)

    out = {
        "top_outlier_dim": top_dim,
        "top10_v3_L0_dims": top10_dims,
        "dim2027_v3_traj_L1_L5": d2027_traj,
        "variable_loops_T1_T5": loop_results,
        "mlp_gate_down_m_ranks": gate_ranks,
        "causal_T3": causal_res,
    }
    out_path = OUT_DIR / "exp7_varloop_comparison.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Exp 7 results to {out_path}")


if __name__ == "__main__":
    main()
