"""Experiment 4: Deep mechanistic follow-ups on the Message-Gate controller, B2+B3 joint ablation,
RMSNorm-frozen gate test, and Loop 4/5 dynamics of D_2027."""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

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
def run_b2_and_b3_experiment(model, encoded_passages, clean_logits_list):
    """Test zeroing / flipping d_2027 in BOTH Block 2 and Block 3 simultaneously
    (full, keys_only, values_only, gate_only)."""
    from inkling_harness import _patch_message_gates_for_split, apply_coord_op

    # We'll temporarily monkey-patch _compute_message_with_intervention's behavior via a lightweight wrapper
    # by directly modifying both B2 and B3 inside a custom forward helper.
    import inkling_harness as ih

    orig_fn = ih._compute_message_with_intervention
    results = {}

    configs = [
        ("b2b3_postrms_zero_full", "full", "zero", 0.0),
        ("b2b3_postrms_zero_keys", "keys", "zero", 0.0),
        ("b2b3_postrms_zero_vals", "vals", "zero", 0.0),
        ("b2b3_postrms_zero_gate", "gate", "zero", 0.0),
        ("b2b3_postrms_flip_full", "full", "scale", -1.0),
        ("b2b3_postrms_flip_keys", "keys", "scale", -1.0),
        ("b2b3_postrms_flip_vals", "vals", "scale", -1.0),
        ("b2b3_postrms_flip_gate", "gate", "scale", -1.0),
        # Also test random dim [205] gate_only vs stream_only with +32.4
        ("rand205_add+32_gate", "rand_gate", "add", 32.4),
        ("rand205_add+32_stream", "rand_stream", "add", 32.4),
    ]

    for cname, mode_kind, op, val in configs:
        dims = [205] if mode_kind.startswith("rand") else [2027]

        def make_custom_msg(mk, op_i, val_i, dims_i):
            def custom_msg(message_input_module, prev_bs, prev_hs, lli, source_loop_idx, spec, saved_loop0_v3=None):
                dev = message_input_module.query.device
                v2 = prev_bs.to(dev).float()
                v3 = prev_hs.to(dev).float().unsqueeze(-2)
                raw = torch.cat([v2, v3], dim=-2)
                clean_n = unweighted_rms_norm(raw, eps=message_input_module.norm.eps)
                D = clean_n.shape[-1]
                scale = D**-0.5
                q = message_input_module.query[lli].float().expand(*clean_n.shape[:-2], -1, -1)

                if mk.startswith("rand"):
                    # Modify only B3 with random dim
                    b3_m = apply_coord_op(clean_n[..., 1, :], dims_i, op_i, val_i)
                    mod_n = torch.stack([clean_n[..., 0, :], b3_m], dim=-2)
                else:
                    # Modify BOTH B2 and B3 on d_2027 post-RMSNorm
                    b2_m = apply_coord_op(clean_n[..., 0, :], dims_i, op_i, val_i)
                    b3_m = apply_coord_op(clean_n[..., 1, :], dims_i, op_i, val_i)
                    mod_n = torch.stack([b2_m, b3_m], dim=-2)

                logits_c = torch.matmul(q, clean_n.transpose(-2, -1)) * scale
                beta_c = F.softmax(logits_c, dim=-1)
                msg_c = torch.matmul(beta_c, clean_n)

                if mk == "full":
                    logits = torch.matmul(q, mod_n.transpose(-2, -1)) * scale
                    beta = F.softmax(logits, dim=-1)
                    return torch.matmul(beta, mod_n), beta[..., 1], logits[..., 1] - logits[..., 0], None
                elif mk == "keys":
                    logits = torch.matmul(q, mod_n.transpose(-2, -1)) * scale
                    beta = F.softmax(logits, dim=-1)
                    return torch.matmul(beta, clean_n), beta[..., 1], logits[..., 1] - logits[..., 0], None
                elif mk == "vals":
                    return torch.matmul(beta_c, mod_n), beta_c[..., 1], logits_c[..., 1] - logits_c[..., 0], None
                elif mk in ("gate", "rand_gate"):
                    msg_m = torch.matmul(beta_c, mod_n)
                    return msg_m, beta_c[..., 1], logits_c[..., 1] - logits_c[..., 0], msg_c
                elif mk == "rand_stream":
                    msg_m = torch.matmul(beta_c, mod_n)
                    return msg_c, beta_c[..., 1], logits_c[..., 1] - logits_c[..., 0], msg_m
                raise ValueError(mk)

            return custom_msg

        ih._compute_message_with_intervention = make_custom_msg(mode_kind, op, val, dims)
        tot_tok = 0
        w_dnll = 0.0
        w_kl = 0.0
        w_top1 = 0.0
        b2_sum = 0.0
        b3_sum = 0.0
        nt_all = 0
        try:
            for item, c_log in zip(encoded_passages, clean_logits_list):
                tr = ForwardTrace()
                with patch_text_model(model, spec=None, trace=tr, record_sublayer_dim=None, record_full_blocks=False):
                    m_log = model(input_ids=item["input_ids"]).logits
                m = evaluate_logits_metrics(c_log, m_log, item["input_ids"])
                n = m["n_tokens"]
                tot_tok += n
                w_dnll += m["delta_nll"] * n
                w_kl += m["kl"] * n
                w_top1 += m["top1_agree"] * n
                nt = item["input_ids"].shape[1]
                nt_all += nt
                b2_sum += tr.beta3[1][0].double().mean(dim=(-2, -1)).sum().item()
                b3_sum += tr.beta3[2][0].double().mean(dim=(-2, -1)).sum().item()
        finally:
            ih._compute_message_with_intervention = orig_fn

        results[cname] = {
            "delta_nll": w_dnll / tot_tok,
            "kl": w_kl / tot_tok,
            "top1_agree": w_top1 / tot_tok,
            "beta3_L2": b2_sum / nt_all,
            "beta3_L3": b3_sum / nt_all,
        }
        r = results[cname]
        print(
            f"  {cname:26s} | dNLL={r['delta_nll']:+.4f} | KL={r['kl']:.4f} | Top1={100*r['top1_agree']:5.1f}% | b3_L2={r['beta3_L2']:.3f} b3_L3={r['beta3_L3']:.3f}",
            flush=True,
        )
    return results


@torch.no_grad()
def measure_message_gate_shifts(model, encoded_passages):
    """Directly measure how MessageGate forget_gate (kappa=1-f) and message_gate (gamma) shift
    under clean vs values_only zero vs values_only flip vs values_only +2x."""
    subset = encoded_passages[:6]  # 6 diverse passages (~850 tokens)
    gate_names = ["q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"]

    def collect_gates(spec):
        # Record per (loop_idx, phys_layer, gate_name): mean kappa, mean gamma, and full tensors for L1 diff
        recorded = {}
        call_counts = {}
        handles = []

        for phys in range(6, 18):
            layer = model.model.layers[phys]
            for gn in gate_names:
                g = getattr(layer, gn)

                def make_hook(p_i, g_n, mod):
                    def _hook(m_self, args, out):
                        hs, msg = args
                        dev = mod.down_proj.weight.device
                        hs_f = hs.to(dev).float()
                        msg_f = msg.to(dev).float()
                        gate_in = torch.cat([mod.norm(hs_f), mod.norm(msg_f)], dim=-1)
                        z = mod.down_proj(gate_in.to(mod.down_proj.weight.dtype)).float()
                        kappa = (1.0 - torch.tanh(mod.forget_gate_proj(z))).detach().cpu()
                        gamma = torch.tanh(mod.message_gate_proj(z)).detach().cpu()
                        k_key = (p_i, g_n)
                        c = call_counts.get(k_key, 0)
                        call_counts[k_key] = c + 1
                        loop_num = 2 if (c % 2 == 0) else 3
                        recorded.setdefault((loop_num, p_i, g_n), []).append((kappa, gamma))
                    return _hook

                handles.append(g.register_forward_hook(make_hook(phys, gn, g)))

        try:
            for item in subset:
                with patch_text_model(model, spec=spec, trace=None, record_sublayer_dim=None, record_full_blocks=False):
                    _ = model(input_ids=item["input_ids"])
        finally:
            for h in handles:
                h.remove()
        return recorded

    print("\n=== Measuring MessageGate (kappa, gamma) shifts under d_2027 values-only interventions ===")
    clean_g = collect_gates(None)
    zero_g = collect_gates(InterventionSpec(mode="crossloop_values_only", dims=[2027], source_loops={0, 1}, op="zero", post_rms=True))
    flip_g = collect_gates(InterventionSpec(mode="crossloop_values_only", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True))

    summary = {"per_layer": {}, "overall": {}}
    for cond_name, cond_g in [("zero", zero_g), ("flip", flip_g)]:
        dk_all, dg_all, dk_2027, dg_2027 = [], [], [], []
        k_clean_all, k_mod_all, g_clean_all, g_mod_all = [], [], [], []
        for key, c_list in clean_g.items():
            loop_num, phys, gn = key
            m_list = cond_g[key]
            dk_l, dg_l = [], []
            for (kc, gc), (km, gm) in zip(c_list, m_list):
                dk_l.append((km - kc).abs().mean().item())
                dg_l.append((gm - gc).abs().mean().item())
                dk_2027.append((km[..., 2027] - kc[..., 2027]).abs().mean().item())
                dg_2027.append((gm[..., 2027] - gc[..., 2027]).abs().mean().item())
                k_clean_all.append(kc.mean().item())
                k_mod_all.append(km.mean().item())
                g_clean_all.append(gc.abs().mean().item())
                g_mod_all.append(gm.abs().mean().item())
            dk_all.append(float(np.mean(dk_l)))
            dg_all.append(float(np.mean(dg_l)))
            summary["per_layer"][f"{cond_name}_L{loop_num}_layer{phys}_{gn.split('_')[0]}"] = {
                "mean_abs_dkappa": float(np.mean(dk_l)),
                "mean_abs_dgamma": float(np.mean(dg_l)),
            }
        summary["overall"][cond_name] = {
            "mean_abs_dkappa_all_dims": float(np.mean(dk_all)),
            "mean_abs_dgamma_all_dims": float(np.mean(dg_all)),
            "mean_abs_dkappa_dim2027": float(np.mean(dk_2027)),
            "mean_abs_dgamma_dim2027": float(np.mean(dg_2027)),
            "kappa_mean_clean": float(np.mean(k_clean_all)),
            "kappa_mean_mod": float(np.mean(k_mod_all)),
            "gamma_abs_clean": float(np.mean(g_clean_all)),
            "gamma_abs_mod": float(np.mean(g_mod_all)),
        }
        o = summary["overall"][cond_name]
        print(
            f"  [{cond_name:4s}] mean|dkappa|={o['mean_abs_dkappa_all_dims']:.4f} (dim2027: {o['mean_abs_dkappa_dim2027']:.4f}), "
            f"mean|dgamma|={o['mean_abs_dgamma_all_dims']:.4f} (dim2027: {o['mean_abs_dgamma_dim2027']:.4f}), "
            f"kappa_mean: {o['kappa_mean_clean']:.3f}->{o['kappa_mean_mod']:.3f}, |gamma|: {o['gamma_abs_clean']:.3f}->{o['gamma_abs_mod']:.3f}"
        )

    # Also print MLP gate shifts per layer for flip (Loop 2)
    print("  Per-layer Loop-2 MLP gate mean|dkappa| / mean|dgamma| under flip:")
    for phys in range(6, 18):
        d = summary["per_layer"][f"flip_L2_layer{phys}_mlp"]
        print(f"    L{phys:2d} (GF{phys+1:2d}): |dkappa|={d['mean_abs_dkappa']:.4f}, |dgamma|={d['mean_abs_dgamma']:.4f}")
    return summary


@torch.no_grad()
def run_extra_loops_experiment(model, encoded_passages):
    """Run loop_num_passes = 1, 2, 3, 4, 5 to see what Layer 17 & d_2027 & beta3 & NLL do beyond Loop 3!"""
    print("\n=== Variable Loop Passes (T = 1, 2, 3, 4, 5): d_2027 trajectory, L17 write, beta3, and NLL ===")
    orig_passes = model.model.config.loop_num_passes
    subset = encoded_passages[:8]  # 8 diverse passages across prose, code, math, logic
    loop_results = {}

    for T in (1, 2, 3, 4, 5):
        model.model.config.loop_num_passes = T
        tot_nll = 0.0
        tot_tok = 0
        v2_2027 = {t: [] for t in range(T)}
        v3_2027 = {t: [] for t in range(T)}
        l17_write = {t: [] for t in range(T)}
        b3_mean = {t: [] for t in range(1, T)}
        b3_l12q = {t: [] for t in range(1, T)}

        for item in subset:
            ids = item["input_ids"]
            tr = ForwardTrace()
            with patch_text_model(model, spec=None, trace=tr, record_sublayer_dim=2027, record_full_blocks=True):
                logits = model(input_ids=ids).logits
            logp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            targets = ids[:, 1:].to(logp.device)
            nll = F.nll_loss(logp.reshape(-1, logp.size(-1)), targets.reshape(-1), reduction="sum").item()
            tot_nll += nll
            tot_tok += targets.numel()

            for t in range(T):
                v2_2027[t].append(tr.block_sums_rms[f"v2_L{t}"][0, :, 2027].mean().item())
                v3_2027[t].append(tr.block_sums_rms[f"v3_L{t}"][0, :, 2027].mean().item())
                w = tr.attn_out_d[(t, 17)][0].mean().item() + tr.mlp_out_d[(t, 17)][0].mean().item()
                l17_write[t].append(w)
            for t in range(1, T):
                b3_mean[t].append(tr.beta3[t][0].mean().item())
                b3_l12q[t].append(tr.beta3[t][0, :, 6, 0].mean().item())

        mean_nll = tot_nll / tot_tok
        loop_results[f"T={T}"] = {
            "nll": mean_nll,
            "v2_d2027_rms": [float(np.mean(v2_2027[t])) for t in range(T)],
            "v3_d2027_rms": [float(np.mean(v3_2027[t])) for t in range(T)],
            "layer17_write_d2027": [float(np.mean(l17_write[t])) for t in range(T)],
            "beta3_mean": [float(np.mean(b3_mean[t])) for t in range(1, T)],
            "beta3_L12_Q": [float(np.mean(b3_l12q[t])) for t in range(1, T)],
        }
        r = loop_results[f"T={T}"]
        print(
            f"  T={T}: NLL={mean_nll:.4f} | v3_d2027={[round(x,1) for x in r['v3_d2027_rms']]} | "
            f"L17_write={[round(x,1) for x in r['layer17_write_d2027']]} | "
            f"beta3={[round(x,3) for x in r['beta3_mean']]} | L12Q_b3={[round(x,3) for x in r['beta3_L12_Q']]}",
            flush=True,
        )

    model.model.config.loop_num_passes = orig_passes
    return loop_results


@torch.no_grad()
def main():
    t0 = time.time()
    model, tokenizer = load_inkling_model(device_map="auto")
    print(f"Loaded in {time.time() - t0:.1f}s")

    encoded_passages = []
    for p in EVAL_PASSAGES:
        ids = tokenizer(p["text"], return_tensors="pt")["input_ids"].to(model.device)
        encoded_passages.append({"id": p["id"], "domain": p["domain"], "input_ids": ids})

    clean_logits_list = [model(input_ids=item["input_ids"]).logits.detach() for item in encoded_passages]

    print("\n=== Part 4A: Joint Block 2 + Block 3 d_2027 interventions & random gate/stream controls ===")
    res_4a = run_b2_and_b3_experiment(model, encoded_passages, clean_logits_list)

    res_4b = measure_message_gate_shifts(model, encoded_passages)
    res_4c = run_extra_loops_experiment(model, encoded_passages)

    out = {"part_4a_b2b3_and_rand": res_4a, "part_4b_gate_shifts": res_4b, "part_4c_extra_loops": res_4c}
    out_path = OUT_DIR / "exp4_deep_mechanisms.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Exp 4 results to {out_path}")


if __name__ == "__main__":
    main()
