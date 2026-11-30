"""Experiment 5:
- Part 5A: Test the MessageGate `bias=False` Implicit-Bias Wire hypothesis
  (top-10 outlier ranks, static vs dynamic gate decomposition, and bias-wire rescue of d_2027 flip!).
- Part 5B: Stratify causal effects by per-token looping gain (NLL_{T=1} - NLL_{T=3}).
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import inkling_harness as ih
from inkling_harness import (
    ForwardTrace,
    InterventionSpec,
    evaluate_logits_metrics,
    load_inkling_model,
    patch_text_model,
    unweighted_rms_norm,
)
from prompts import EVAL_PASSAGES

OUT_DIR = Path("/homes/48/be/inkling_d2027_interp/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def analyze_gate_outlier_subspace(model, outlier_dims: list[int]) -> dict:
    """Rank all target outlier dims in MessageGate.down_proj (both x and m halves)."""
    text = model.model
    D = model.config.hidden_size
    gate_names = ["q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"]

    # For each layer & gate, find top-15 column indices of down_proj[:, D:] (message half)
    # and check where each outlier dim ranks!
    per_dim_mlp_ranks = {d: [] for d in outlier_dims}
    per_dim_mlp_ratios = {d: [] for d in outlier_dims}
    top10_msg_cols_by_layer = {}

    for phys in range(6, 18):
        layer = text.layers[phys]
        g = layer.mlp_message_gate
        w = g.down_proj.weight.detach().float().cpu()  # (64, 2*D)
        w_m = w[:, D:]
        cn = w_m.norm(dim=0)  # (D,)
        med = cn.median().item()
        vals, idxs = torch.topk(cn, 10)
        top10_msg_cols_by_layer[f"GF{phys+1}"] = [
            {"dim": int(i), "ratio": round(v.item() / med, 2)} for v, i in zip(vals, idxs)
        ]
        for d in outlier_dims:
            rk = int((cn > cn[d]).sum().item()) + 1
            per_dim_mlp_ranks[d].append(rk)
            per_dim_mlp_ratios[d].append(round(cn[d].item() / med, 2))

    summary = {
        "top10_mlp_down_m_by_layer": top10_msg_cols_by_layer,
        "outlier_mlp_rank_summary": {
            str(d): {
                "mean_rank": round(float(np.mean(per_dim_mlp_ranks[d])), 1),
                "median_rank": round(float(np.median(per_dim_mlp_ranks[d])), 1),
                "min_rank": int(min(per_dim_mlp_ranks[d])),
                "mean_ratio_to_med": round(float(np.mean(per_dim_mlp_ratios[d])), 2),
                "per_layer_ranks": per_dim_mlp_ranks[d],
            }
            for d in outlier_dims
        },
    }
    print("\n=== Part 5A-1: Outlier Dim Ranks in mlp_message_gate.down_proj (message half, L7-L18) ===")
    for d in outlier_dims:
        s = summary["outlier_mlp_rank_summary"][str(d)]
        print(
            f"  dim {d:4d}: mean_rank={s['mean_rank']:6.1f}, min_rank={s['min_rank']:4d}, "
            f"mean_ratio={s['mean_ratio_to_med']:.2f}x | L10-L15 ranks={s['per_layer_ranks'][3:9]}"
        )
    return summary


@torch.no_grad()
def run_implicit_bias_experiments(model, encoded_passages, clean_logits_list, top10_dims: list[int]):
    """Run static-vs-dynamic MessageGate decomposition AND bias-wire rescue of d_2027 flip!"""
    D = model.config.hidden_size
    gate_names = ["q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"]

    # 1. First pass: collect clean dataset means of (m_normed, kappa, gamma) per (loop_num, phys_layer, gate_name)
    print("\nCollecting clean MessageGate statistics across all 20 passages...")
    m_norm_sum = {}
    x_norm_sum = {}
    kappa_sum = {}
    gamma_sum = {}
    tok_count = {}
    call_counts = {}
    handles = []

    for phys in range(6, 18):
        layer = model.model.layers[phys]
        for gn in gate_names:
            g = getattr(layer, gn)

            def make_rec(p_i, g_n, mod):
                def _hook(m_self, args, out):
                    hs, msg = args
                    dev = mod.down_proj.weight.device
                    hs_f = hs.to(dev).float()
                    msg_f = msg.to(dev).float()
                    xn = mod.norm(hs_f)
                    mn = mod.norm(msg_f)
                    gate_in = torch.cat([xn, mn], dim=-1)
                    z = mod.down_proj(gate_in.to(mod.down_proj.weight.dtype)).float()
                    kappa = 1.0 - torch.tanh(mod.forget_gate_proj(z))
                    gamma = torch.tanh(mod.message_gate_proj(z))

                    c = call_counts.get((p_i, g_n), 0)
                    call_counts[(p_i, g_n)] = c + 1
                    loop_num = 2 if (c % 2 == 0) else 3
                    key = (loop_num, p_i, g_n)

                    n_t = hs_f.shape[0] * hs_f.shape[1]
                    tok_count[key] = tok_count.get(key, 0) + n_t
                    m_norm_sum[key] = m_norm_sum.get(key, torch.zeros(D, dtype=torch.float64)) + mn.reshape(-1, D).double().sum(0).cpu()
                    x_norm_sum[key] = x_norm_sum.get(key, torch.zeros(D, dtype=torch.float64)) + xn.reshape(-1, D).double().sum(0).cpu()
                    kappa_sum[key] = kappa_sum.get(key, torch.zeros(D, dtype=torch.float64)) + kappa.reshape(-1, D).double().sum(0).cpu()
                    gamma_sum[key] = gamma_sum.get(key, torch.zeros(D, dtype=torch.float64)) + gamma.reshape(-1, D).double().sum(0).cpu()
                return _hook

            handles.append(g.register_forward_hook(make_rec(phys, gn, g)))

    try:
        for item in encoded_passages:
            with patch_text_model(model, spec=None, trace=None, record_sublayer_dim=None, record_full_blocks=False):
                _ = model(input_ids=item["input_ids"])
    finally:
        for h in handles:
            h.remove()

    mean_mn = {k: (m_norm_sum[k] / tok_count[k]).float() for k in tok_count}
    mean_xn = {k: (x_norm_sum[k] / tok_count[k]).float() for k in tok_count}
    mean_kappa = {k: (kappa_sum[k] / tok_count[k]).float() for k in tok_count}
    mean_gamma = {k: (gamma_sum[k] / tok_count[k]).float() for k in tok_count}

    # Check how much of ||z||^2 in mlp_message_gate comes from d_2027 alone vs top10 vs rest!
    z_energy_2027 = []
    z_energy_top10 = []
    for phys in range(6, 18):
        g = model.model.layers[phys].mlp_message_gate
        w_m = g.down_proj.weight.detach().float().cpu()[:, D:]  # (64, D)
        mn = mean_mn[(2, phys, "mlp_message_gate")]  # (D,)
        z_m_mean = w_m @ mn  # (64,)
        z_2027 = w_m[:, 2027] * mn[2027]
        z_t10 = w_m[:, top10_dims] @ mn[top10_dims]
        z_energy_2027.append(round((z_2027.norm() / (z_m_mean.norm() + 1e-8)).item(), 3))
        z_energy_top10.append(round((z_t10.norm() / (z_m_mean.norm() + 1e-8)).item(), 3))
    print("  L7-L18 MLP gate ||z_2027|| / ||z_m_mean||:", z_energy_2027)
    print("  L7-L18 MLP gate ||z_top10|| / ||z_m_mean||:", z_energy_top10)

    # 2. Define surgical MessageGate counterfactual modes
    top10_set = set(top10_dims)
    non_top10_dims = [i for i in range(D) if i not in top10_set]

    def eval_gate_mode(mode_name: str, spec_outer: InterventionSpec | None = None):
        # Temporarily replace MessageGate.forward across all 12 loop layers
        originals = {}
        cc = {}

        for phys in range(6, 18):
            layer = model.model.layers[phys]
            for gn in gate_names:
                g = getattr(layer, gn)
                originals[(phys, gn)] = g.forward

                def make_fwd(p_i, g_n, mod):
                    def custom_fwd(hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
                        dev = mod.down_proj.weight.device
                        hs_f = hidden_states.to(dev).float()
                        msg_f = message.to(dev).float()

                        c = cc.get((p_i, g_n), 0)
                        cc[(p_i, g_n)] = c + 1
                        loop_num = 2 if (c % 2 == 0) else 3
                        key = (loop_num, p_i, g_n)

                        if mode_name == "cut_all_messages":
                            # kappa=1, gamma=0 -> no cross-loop message mixed in!
                            return hs_f
                        elif mode_name == "static_mean_gates_all":
                            # Freeze kappa, gamma completely to dataset mean (100% token-independent gate!)
                            k_m = mean_kappa[key].to(dev)[None, None, :]
                            g_m = mean_gamma[key].to(dev)[None, None, :]
                            return k_m * hs_f + g_m * msg_f

                        xn = mod.norm(hs_f)
                        mn = mod.norm(msg_f)

                        if mode_name == "mean_ablate_d2027_in_gate":
                            mn = mn.clone()
                            mn[..., 2027] = mean_mn[key][2027].to(dev)
                        elif mode_name == "mean_ablate_top10_in_gate":
                            mn = mn.clone()
                            idx = torch.tensor(top10_dims, device=dev)
                            mn[..., idx] = mean_mn[key][top10_dims].to(dev)
                        elif mode_name == "mean_ablate_non_top10_in_gate_m":
                            # Keep ONLY top-10 outliers dynamic in m, freeze other 2294 dims of m to mean!
                            mn_new = mean_mn[key].to(dev)[None, None, :].expand_as(mn).clone()
                            idx = torch.tensor(top10_dims, device=dev)
                            mn_new[..., idx] = mn[..., idx]
                            mn = mn_new
                        elif mode_name == "mean_ablate_all_m_in_gate":
                            # Freeze ENTIRE m entering gate to mean (keep x dynamic)
                            mn = mean_mn[key].to(dev)[None, None, :].expand_as(mn)
                        elif mode_name == "mean_ablate_all_x_in_gate":
                            # Freeze ENTIRE x entering gate to mean (keep m dynamic)
                            xn = mean_xn[key].to(dev)[None, None, :].expand_as(xn)
                        elif mode_name == "zero_d2027_frozen_rms_in_gate":
                            # Zero d_2027 AFTER mod.norm(msg_f) (pure directional, RMS denom unchanged!)
                            mn = mn.clone()
                            mn[..., 2027] = 0.0
                        elif mode_name == "flip_d2027_in_gate":
                            mn = mn.clone()
                            mn[..., 2027] = -mn[..., 2027]
                        elif mode_name == "flip_d2027_with_static_bias_rescue":
                            # Flip d_2027 in mn (inverting all token-varying fluctuations!)
                            # PLUS add static constant +2 * mean_mn[2027] to rescue ONLY the constant bias wire!
                            mn = mn.clone()
                            mn[..., 2027] = -mn[..., 2027] + 2.0 * mean_mn[key][2027].to(dev)
                        elif mode_name == "zero_d2027_with_static_bias_rescue":
                            # Zero d_2027 in mn + add static constant mean_mn[2027] (identical to mean_ablate!)
                            mn = mn.clone()
                            mn[..., 2027] = mean_mn[key][2027].to(dev)
                        elif mode_name == "zero_top10_frozen_rms_in_gate":
                            mn = mn.clone()
                            idx = torch.tensor(top10_dims, device=dev)
                            mn[..., idx] = 0.0
                        elif mode_name == "flip_top10_in_gate":
                            mn = mn.clone()
                            idx = torch.tensor(top10_dims, device=dev)
                            mn[..., idx] = -mn[..., idx]
                        elif mode_name == "flip_top10_with_static_bias_rescue":
                            mn = mn.clone()
                            idx = torch.tensor(top10_dims, device=dev)
                            mn[..., idx] = -mn[..., idx] + 2.0 * mean_mn[key][top10_dims].to(dev)

                        gate_in = torch.cat([xn, mn], dim=-1)
                        z = mod.down_proj(gate_in.to(mod.down_proj.weight.dtype)).float()
                        forget_gate = torch.tanh(mod.forget_gate_proj(z))
                        message_gate = torch.tanh(mod.message_gate_proj(z))
                        return (1.0 - forget_gate) * hs_f + message_gate * msg_f

                    return custom_fwd

                g.forward = make_fwd(phys, gn, g)

        tot_tok = 0
        w_dnll = 0.0
        w_kl = 0.0
        w_top1 = 0.0
        try:
            for item, c_log in zip(encoded_passages, clean_logits_list):
                with patch_text_model(model, spec=spec_outer, trace=None, record_sublayer_dim=None, record_full_blocks=False):
                    m_log = model(input_ids=item["input_ids"]).logits
                m = evaluate_logits_metrics(c_log, m_log, item["input_ids"])
                n = m["n_tokens"]
                tot_tok += n
                w_dnll += m["delta_nll"] * n
                w_kl += m["kl"] * n
                w_top1 += m["top1_agree"] * n
        finally:
            for (phys, gn), orig_f in originals.items():
                getattr(model.model.layers[phys], gn).forward = orig_f

        res = {
            "delta_nll": round(w_dnll / tot_tok, 4),
            "kl": round(w_kl / tot_tok, 4),
            "top1_agree": round(100.0 * w_top1 / tot_tok, 1),
        }
        print(f"  {mode_name:38s} | dNLL={res['delta_nll']:+.4f} | KL={res['kl']:.4f} | Top1={res['top1_agree']:5.1f}%", flush=True)
        return res

    print("\n=== Part 5A-2: Static vs Dynamic MessageGate & Implicit Bias-Wire Rescue ===")
    modes = [
        "cut_all_messages",
        "static_mean_gates_all",
        "mean_ablate_all_m_in_gate",
        "mean_ablate_all_x_in_gate",
        "mean_ablate_non_top10_in_gate_m",
        "mean_ablate_top10_in_gate",
        "mean_ablate_d2027_in_gate",
        "zero_d2027_frozen_rms_in_gate",
        "flip_d2027_in_gate",
        "flip_d2027_with_static_bias_rescue",
        "zero_top10_frozen_rms_in_gate",
        "flip_top10_in_gate",
        "flip_top10_with_static_bias_rescue",
    ]
    out_modes = {m: eval_gate_mode(m) for m in modes}
    return {
        "z_energy_2027_vs_mean_L7_L18": z_energy_2027,
        "z_energy_top10_vs_mean_L7_L18": z_energy_top10,
        "gate_counterfactuals": out_modes,
    }


@torch.no_grad()
def run_high_loop_gain_stratification(model, encoded_passages, clean_logits_list):
    """Stratify causal effects by per-token looping gain (NLL_{T=1} - NLL_{T=3})."""
    print("\n=== Part 5B: High-Loop-Gain Token Stratification (T=1 vs T=3) ===")
    orig_passes = model.model.config.loop_num_passes

    # Compute per-token clean NLL at T=1 and T=3
    nll_t1_all = []
    nll_t3_all = []
    model.model.config.loop_num_passes = 1
    for item in encoded_passages:
        ids = item["input_ids"]
        logits = model(input_ids=ids).logits[:, :-1, :].float()
        targets = ids[:, 1:].to(logits.device)
        per_tok = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none").cpu().numpy()
        nll_t1_all.append(per_tok)
    model.model.config.loop_num_passes = orig_passes

    for item, c_log in zip(encoded_passages, clean_logits_list):
        ids = item["input_ids"]
        logits = c_log[:, :-1, :].float()
        targets = ids[:, 1:].to(logits.device)
        per_tok = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none").cpu().numpy()
        nll_t3_all.append(per_tok)

    nll_t1 = np.concatenate(nll_t1_all)
    nll_t3 = np.concatenate(nll_t3_all)
    loop_gain = nll_t1 - nll_t3  # positive means looping helped!

    q90 = np.quantile(loop_gain, 0.90)
    q75 = np.quantile(loop_gain, 0.75)
    q50 = np.quantile(loop_gain, 0.50)
    mask_top10 = loop_gain >= q90
    mask_top25 = loop_gain >= q75
    mask_bot50 = loop_gain < q50
    print(
        f"  Total tokens={len(loop_gain)} | T=1 NLL={nll_t1.mean():.4f}, T=3 NLL={nll_t3.mean():.4f}, mean gain={loop_gain.mean():+.4f} | "
        f"Top-10% gain threshold={q90:+.3f} (mean gain={loop_gain[mask_top10].mean():+.3f})"
    )

    test_specs = [
        ("d2027_zero", InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={0, 1}, op="zero")),
        ("d2027_keys_flip", InterventionSpec(mode="crossloop_keys_only", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("d2027_gate_flip", InterventionSpec(mode="crossloop_gate_only", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("d2027_stream_flip", InterventionSpec(mode="crossloop_stream_only", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("L3_coda_copyL1", InterventionSpec(mode="coda_v3_post_rms", dims=[2027], source_loops={2}, op="copy_from_loop0", post_rms=True)),
        ("top5_keys_flip", InterventionSpec(mode="crossloop_keys_only", dims=[2027, 2110, 924, 2117, 378], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("beta_force_0.0", InterventionSpec(mode="crossloop_beta_override", source_loops={0, 1}, op="beta_set", value=0.0)),
    ]

    strat_results = {
        "nll_t1_mean": round(float(nll_t1.mean()), 4),
        "nll_t3_mean": round(float(nll_t3.mean()), 4),
        "top10_gain_threshold": round(float(q90), 4),
        "top10_mean_gain": round(float(loop_gain[mask_top10].mean()), 4),
        "conditions": {},
    }

    print(f"  {'Condition':20s} | {'All dNLL':>9s} | {'Bot50%':>9s} | {'Top25%':>9s} | {'Top10%':>9s} | {'Top10 KL':>9s}")
    print("  " + "-" * 78)
    for cname, spec in test_specs:
        dnll_list = []
        kl_list = []
        for item, c_log in zip(encoded_passages, clean_logits_list):
            ids = item["input_ids"]
            with patch_text_model(model, spec=spec, trace=None, record_sublayer_dim=None, record_full_blocks=False):
                m_log = model(input_ids=ids).logits
            cl = c_log[:, :-1, :].float()
            ml = m_log[:, :-1, :].float()
            targets = ids[:, 1:].to(cl.device)
            c_lp = F.log_softmax(cl, dim=-1)
            m_lp = F.log_softmax(ml, dim=-1)
            nll_c = F.nll_loss(c_lp.reshape(-1, c_lp.size(-1)), targets.reshape(-1), reduction="none")
            nll_m = F.nll_loss(m_lp.reshape(-1, m_lp.size(-1)), targets.reshape(-1), reduction="none")
            kl_tok = (c_lp.exp() * (c_lp - m_lp)).sum(dim=-1).reshape(-1)
            dnll_list.append((nll_m - nll_c).cpu().numpy())
            kl_list.append(kl_tok.cpu().numpy())

        dnll_vec = np.concatenate(dnll_list)
        kl_vec = np.concatenate(kl_list)
        r = {
            "all_dnll": round(float(dnll_vec.mean()), 4),
            "bot50_dnll": round(float(dnll_vec[mask_bot50].mean()), 4),
            "top25_dnll": round(float(dnll_vec[mask_top25].mean()), 4),
            "top10_dnll": round(float(dnll_vec[mask_top10].mean()), 4),
            "top10_kl": round(float(kl_vec[mask_top10].mean()), 4),
            "bot50_kl": round(float(kl_vec[mask_bot50].mean()), 4),
        }
        strat_results["conditions"][cname] = r
        print(
            f"  {cname:20s} | {r['all_dnll']:+9.4f} | {r['bot50_dnll']:+9.4f} | {r['top25_dnll']:+9.4f} | "
            f"{r['top10_dnll']:+9.4f} | {r['top10_kl']:9.4f}",
            flush=True,
        )
    return strat_results


@torch.no_grad()
def main():
    exp1 = json.load(open(OUT_DIR / "exp1_replication.json"))
    top10_v3 = exp1["block_stats"]["v3_L0"]["top10_dims"]
    outlier_audit_dims = list(dict.fromkeys(top10_v3 + [2110, 2117]))

    t0 = time.time()
    model, tokenizer = load_inkling_model(device_map="auto")
    print(f"Loaded in {time.time() - t0:.1f}s")

    encoded_passages = []
    for p in EVAL_PASSAGES:
        ids = tokenizer(p["text"], return_tensors="pt")["input_ids"].to(model.device)
        encoded_passages.append({"id": p["id"], "domain": p["domain"], "input_ids": ids})
    clean_logits_list = [model(input_ids=item["input_ids"]).logits.detach() for item in encoded_passages]

    res_5a_weights = analyze_gate_outlier_subspace(model, outlier_audit_dims)
    res_5a_bias = run_implicit_bias_experiments(model, encoded_passages, clean_logits_list, top10_v3)
    res_5b_strat = run_high_loop_gain_stratification(model, encoded_passages, clean_logits_list)

    out = {
        "part_5a_weights": res_5a_weights,
        "part_5a_implicit_bias": res_5a_bias,
        "part_5b_loop_gain_strat": res_5b_strat,
    }
    out_path = OUT_DIR / "exp5_implicit_bias_and_loop_gain.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Exp 5 results to {out_path}")


if __name__ == "__main__":
    main()
