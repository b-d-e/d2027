"""Phase 3 Adversarial Dissection on Inkling-2-Mini (CUDA_VISIBLE_DEVICES=0,1).

Stress-tests every claim from Phases 1 & 2:
  8A. Token/Position/BOS distribution audit + BOS-only vs non-BOS-only flip
  8B. Layer 18 (`layers.17`) full mechanistic dissection:
      - Layer-by-layer (L1..L24) d_2027 trajectory across Loops 1, 2, 3, Coda
      - Per-head (24 heads) and per-MoE-expert (128 experts) exact write to d_2027 across L1/L2/L3
      - Are Loop-3 negative-writing experts dedicated d_2027 erasers or general Coda-feature writers?
      - Block 4 (Coda) query weights & depth-attention alpha shifts when undoing Loop 3 cleanup
  8C. RMSNorm compensation proof (free-RMS vs frozen-RMS zeroing), x-half vs m-half of MessageGate,
      and Loop 1->2 vs Loop 2->3 split
  8D. Behavioral generation rescue & Thinking-mode (CoT) stress-test:
      Does static_mean_gates pass multi-step reasoning + CoT?
      Does 1 static bias constant literally rescue collapsed generations from flip_d2027 / flip_top10?
"""

import json
import math
import time
from contextlib import contextmanager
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
from prompts import EVAL_PASSAGES, GEN_PROMPTS

OUT_PATH = Path("/homes/48/be/inkling_d2027_interp/results/exp8_adversarial_dissection.json")
TOP10_DIMS = [2027, 2230, 378, 924, 1943, 808, 758, 1896, 1206, 940]
GATE_NAMES = ["q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"]


@contextmanager
def patch_message_gates_custom(text_model, fn_factory):
    """Wrap all 48 MessageGates (layers 6..17 x 4 heads) with a custom forward."""
    originals = []
    for l_idx in range(6, 18):
        layer = text_model.layers[l_idx]
        for g_name in GATE_NAMES:
            mod = getattr(layer, g_name)
            originals.append((mod, mod.forward))
            mod.forward = fn_factory(l_idx, g_name, mod)
    try:
        yield
    finally:
        for mod, orig in originals:
            mod.forward = orig


def eval_custom_gates(model, tok_passages, clean_logits_list, fn_factory):
    tot_nll_c = tot_nll_m = tot_kl = tot_top1 = 0.0
    tot_tok = 0
    for item, c_log in zip(tok_passages, clean_logits_list):
        ids = item["input_ids"].to(model.device)
        with torch.no_grad(), patch_message_gates_custom(model.model, fn_factory):
            m_log = model(ids).logits.detach().cpu()
        m = evaluate_logits_metrics(c_log, m_log, ids)
        n = m["n_tokens"]
        tot_nll_c += m["nll_clean"] * n
        tot_nll_m += m["nll_mod"] * n
        tot_kl += m["kl"] * n
        tot_top1 += m["top1_agree"] * n
        tot_tok += n
    return {
        "delta_nll": round((tot_nll_m - tot_nll_c) / tot_tok, 4),
        "kl": round(tot_kl / tot_tok, 4),
        "top1_agree": round(100.0 * tot_top1 / tot_tok, 2),
    }


def main():
    t0 = time.time()
    print("Loading Inkling-2-Mini...")
    model, tokenizer = load_inkling_model(device_map="auto")
    text_model = model.model

    tok_passages = []
    for p in EVAL_PASSAGES:
        ids = tokenizer(p["text"], return_tensors="pt").input_ids
        tok_passages.append({"id": p["id"], "domain": p["domain"], "input_ids": ids})
    total_tokens = sum(x["input_ids"].shape[1] - 1 for x in tok_passages)
    print(f"Loaded {len(tok_passages)} passages ({total_tokens} pred tokens).")

    # Baseline clean logits + full traces
    clean_logits = []
    traces = []
    for item in tok_passages:
        ids = item["input_ids"].to(model.device)
        tr = ForwardTrace()
        with torch.no_grad(), patch_text_model(model, spec=None, trace=tr, record_sublayer_dim=2027, record_full_blocks=True):
            out = model(ids)
        clean_logits.append(out.logits.detach().cpu())
        traces.append(tr)

    # Also collect per-(layer, gate_name) mean normalized message m_hat, x_hat, forget_gate, message_gate
    # for Parts 8A (BOS vs non-BOS), 8C (RMSNorm comp), and 8D (behavioral generation rescue!)
    gate_stats = {}  # (l_idx, g_name) -> sums
    def collect_factory(l_idx, g_name, mod):
        key = (l_idx, g_name)
        gate_stats[key] = {"m_hat_sum": None, "f_sum": None, "g_sum": None, "n": 0}
        def fwd(hs, msg):
            dev = mod.down_proj.weight.device
            hs_f = hs.to(dev).float()
            msg_f = msg.to(dev).float()
            x_hat = mod.norm(hs_f)
            m_hat = mod.norm(msg_f)
            gate_in = torch.cat([x_hat, m_hat], dim=-1)
            z = mod.down_proj(gate_in.to(mod.down_proj.weight.dtype)).float()
            fg = torch.tanh(mod.forget_gate_proj(z))
            mg = torch.tanh(mod.message_gate_proj(z))
            st = gate_stats[key]
            mh_s = m_hat.reshape(-1, m_hat.shape[-1]).sum(dim=0).cpu()
            fg_s = fg.reshape(-1, fg.shape[-1]).sum(dim=0).cpu()
            mg_s = mg.reshape(-1, mg.shape[-1]).sum(dim=0).cpu()
            st["m_hat_sum"] = mh_s if st["m_hat_sum"] is None else st["m_hat_sum"] + mh_s
            st["f_sum"] = fg_s if st["f_sum"] is None else st["f_sum"] + fg_s
            st["g_sum"] = mg_s if st["g_sum"] is None else st["g_sum"] + mg_s
            st["n"] += m_hat.shape[0] * m_hat.shape[1]
            return (1.0 - fg) * hs_f + mg * msg_f
        return fwd

    for item in tok_passages:
        ids = item["input_ids"].to(model.device)
        with torch.no_grad(), patch_message_gates_custom(text_model, collect_factory):
            _ = model(ids)

    mean_m_hat = {k: v["m_hat_sum"] / v["n"] for k, v in gate_stats.items()}
    mean_fg = {k: v["f_sum"] / v["n"] for k, v in gate_stats.items()}
    mean_mg = {k: v["g_sum"] / v["n"] for k, v in gate_stats.items()}

    results = {}

    # ================================================================
    # PART 8A: Token / Position / BOS Distribution Audit & BOS vs Non-BOS Flip
    # ================================================================
    print("\n--- Part 8A: Token / Position / BOS Audit ---")
    v3_L0_all, v3_L1_all, v3_L2_all, v2_L0_all = [], [], [], []
    w18_L0_all, w18_L1_all, w18_L2_all = [], [], []
    pos_all, dom_all, tok_str_all, ent_all = [], [], [], []

    for item, tr, c_log in zip(tok_passages, traces, clean_logits):
        ids = item["input_ids"][0].tolist()
        T = len(ids)
        v3_0 = tr.block_sums_rms["v3_L0"][0, :, 2027].numpy()
        v3_1 = tr.block_sums_rms["v3_L1"][0, :, 2027].numpy()
        v3_2 = tr.block_sums_rms["v3_L2"][0, :, 2027].numpy()
        v2_0 = tr.block_sums_rms["v2_L0"][0, :, 2027].numpy()
        w0 = (tr.attn_out_d[(0, 17)] + tr.mlp_out_d[(0, 17)])[0].numpy()
        w1 = (tr.attn_out_d[(1, 17)] + tr.mlp_out_d[(1, 17)])[0].numpy()
        w2 = (tr.attn_out_d[(2, 17)] + tr.mlp_out_d[(2, 17)])[0].numpy()
        logp = F.log_softmax(c_log[0].float(), dim=-1)
        ent = -(logp.exp() * logp).sum(dim=-1).numpy()

        v3_L0_all.extend(v3_0.tolist())
        v3_L1_all.extend(v3_1.tolist())
        v3_L2_all.extend(v3_2.tolist())
        v2_L0_all.extend(v2_0.tolist())
        w18_L0_all.extend(w0.tolist())
        w18_L1_all.extend(w1.tolist())
        w18_L2_all.extend(w2.tolist())
        pos_all.extend(range(T))
        dom_all.extend([item["domain"]] * T)
        tok_str_all.extend([tokenizer.decode([tid]) for tid in ids])
        ent_all.extend(ent.tolist())

    def dist_stats(arr):
        a = np.array(arr)
        return {
            "mean": round(float(a.mean()), 2),
            "std": round(float(a.std()), 2),
            "min": round(float(a.min()), 2),
            "p5": round(float(np.percentile(a, 5)), 2),
            "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2),
            "max": round(float(a.max()), 2),
        }

    pos_arr = np.array(pos_all)
    v3_0_arr = np.array(v3_L0_all)
    v3_1_arr = np.array(v3_L1_all)
    v3_2_arr = np.array(v3_L2_all)
    w18_2_arr = np.array(w18_L2_all)
    ent_arr = np.array(ent_all)

    pos_buckets = {}
    for bname, mask in [
        ("pos_0_BOS", pos_arr == 0),
        ("pos_1", pos_arr == 1),
        ("pos_2_5", (pos_arr >= 2) & (pos_arr <= 5)),
        ("pos_6_20", (pos_arr >= 6) & (pos_arr <= 20)),
        ("pos_21_100", (pos_arr >= 21) & (pos_arr <= 100)),
        ("pos_gt_100", pos_arr > 100),
    ]:
        pos_buckets[bname] = {
            "count": int(mask.sum()),
            "v3_L0_mean": round(float(v3_0_arr[mask].mean()), 2),
            "v3_L0_std": round(float(v3_0_arr[mask].std()), 2),
            "v3_L2_mean": round(float(v3_2_arr[mask].mean()), 2),
            "w18_L2_mean": round(float(w18_2_arr[mask].mean()), 2),
        }

    dom_buckets = {}
    for d in ["prose", "code", "math", "logic", "factual"]:
        mask = np.array([x == d for x in dom_all])
        dom_buckets[d] = {
            "v3_L0_mean": round(float(v3_0_arr[mask].mean()), 2),
            "v3_L0_std": round(float(v3_0_arr[mask].std()), 2),
            "v3_L2_mean": round(float(v3_2_arr[mask].mean()), 2),
            "w18_L2_mean": round(float(w18_2_arr[mask].mean()), 2),
        }

    order_lo = np.argsort(v3_0_arr)[:10]
    order_hi = np.argsort(v3_0_arr)[-10:][::-1]
    order_w2_hi = np.argsort(w18_2_arr)[-10:][::-1]  # least negative / positive L3 writes

    # Causal BOS-only vs Non-BOS-only flip in MessageGate
    def make_pos_flip_factory(only_bos: bool):
        def factory(l_idx, g_name, mod):
            def fwd(hs, msg):
                dev = mod.down_proj.weight.device
                hs_f = hs.to(dev).float()
                msg_f = msg.to(dev).float()
                m_hat = mod.norm(msg_f).clone()
                if only_bos:
                    m_hat[:, 0:1, 2027] = -m_hat[:, 0:1, 2027]
                else:
                    m_hat[:, 1:, 2027] = -m_hat[:, 1:, 2027]
                gate_in = torch.cat([mod.norm(hs_f), m_hat], dim=-1)
                z = mod.down_proj(gate_in.to(mod.down_proj.weight.dtype)).float()
                fg = torch.tanh(mod.forget_gate_proj(z))
                mg = torch.tanh(mod.message_gate_proj(z))
                return (1.0 - fg) * hs_f + mg * msg_f
            return fwd
        return factory

    bos_only_flip = eval_custom_gates(model, tok_passages, clean_logits, make_pos_flip_factory(True))
    non_bos_flip = eval_custom_gates(model, tok_passages, clean_logits, make_pos_flip_factory(False))

    results["part_8a_token_pos_audit"] = {
        "distributions": {
            "v3_L0_d2027": dist_stats(v3_L0_all),
            "v3_L1_d2027": dist_stats(v3_L1_all),
            "v3_L2_d2027": dist_stats(v3_L2_all),
            "v2_L0_d2027": dist_stats(v2_L0_all),
            "l18_write_L0": dist_stats(w18_L0_all),
            "l18_write_L1": dist_stats(w18_L1_all),
            "l18_write_L2": dist_stats(w18_L2_all),
        },
        "by_position": pos_buckets,
        "by_domain": dom_buckets,
        "corr_v3_L0_with_entropy": round(float(np.corrcoef(v3_0_arr, ent_arr)[0, 1]), 4),
        "corr_w18_L2_with_entropy": round(float(np.corrcoef(w18_2_arr, ent_arr)[0, 1]), 4),
        "lowest_10_v3_L0": [
            {"pos": int(pos_all[i]), "tok": tok_str_all[i], "val": round(float(v3_0_arr[i]), 2)} for i in order_lo
        ],
        "highest_10_v3_L0": [
            {"pos": int(pos_all[i]), "tok": tok_str_all[i], "val": round(float(v3_0_arr[i]), 2)} for i in order_hi
        ],
        "most_pos_10_w18_L2": [
            {"pos": int(pos_all[i]), "tok": tok_str_all[i], "val": round(float(w18_2_arr[i]), 2)} for i in order_w2_hi
        ],
        "causal_bos_only_flip_in_gate": bos_only_flip,
        "causal_non_bos_flip_in_gate": non_bos_flip,
    }
    print("8A distributions v3_L0:", results["part_8a_token_pos_audit"]["distributions"]["v3_L0_d2027"])
    print("8A by_position:", pos_buckets)
    print("8A BOS-only flip:", bos_only_flip, "| Non-BOS flip:", non_bos_flip)

    # ================================================================
    # PART 8B: Layer 18 (layers.17) Full Expert & Head Dissection + Coda Weights
    # ================================================================
    print("\n--- Part 8B: Layer 18 MoE Experts, Attention Heads & Coda Analysis ---")
    layer17 = text_model.layers[17]
    num_experts = layer17.mlp.experts.num_experts  # 128
    num_heads = text_model.config.num_attention_heads  # 24
    head_dim = text_model.config.head_dim  # 128

    # Track per-loop expert contributions to d_2027 and total L2 norm, plus per-head attn writes to d_2027
    exp_d2027_sum = {0: np.zeros(num_experts), 1: np.zeros(num_experts), 2: np.zeros(num_experts)}
    exp_l2_sum = {0: np.zeros(num_experts), 1: np.zeros(num_experts), 2: np.zeros(num_experts)}
    exp_hit_cnt = {0: np.zeros(num_experts), 1: np.zeros(num_experts), 2: np.zeros(num_experts)}
    head_d2027_sum = {0: np.zeros(num_heads), 1: np.zeros(num_heads), 2: np.zeros(num_heads)}
    head_l2_sum = {0: np.zeros(num_heads), 1: np.zeros(num_heads), 2: np.zeros(num_heads)}
    loop_tok_cnt = {0: 0, 1: 0, 2: 0}

    # Also record raw & rms d_2027 after EVERY layer 0..23 across loops
    layer_d2027_raw = {}
    layer_d2027_rms = {}
    layer_d2027_cnt = {}

    loop_tracker = {"l17_call": 0}
    w_o = layer17.self_attn.o_proj.linear.weight.detach().float()  # (2304, 24*128)
    w_o_2027 = w_o[2027].view(num_heads, head_dim)  # (24, 128)
    w_o_heads = w_o.view(2304, num_heads, head_dim)

    def o_proj_pre_hook(mod, inp):
        lp = loop_tracker["l17_call"]
        x = inp[0].detach().float()  # (B, T, 24*128)
        B, T, _ = x.shape
        xh = x.view(B * T, num_heads, head_dim)
        # per-head contribution to d_2027
        c2027 = (xh * w_o_2027.to(x.device).unsqueeze(0)).sum(dim=-1)  # (N, 24)
        head_d2027_sum[lp] += c2027.sum(dim=0).cpu().numpy()
        # per-head total output L2 norm (approx via sampling or exact)
        # Exact: ||W_h x_h||_2
        for h in range(num_heads):
            wh = w_o_heads[:, h, :].to(x.device)  # (2304, 128)
            yh = F.linear(xh[:, h, :], wh)  # (N, 2304)
            head_l2_sum[lp][h] += yh.norm(dim=-1).sum().item()

    def mlp_hook(mod, inp, out):
        lp = loop_tracker["l17_call"]
        hs = inp[0].detach()  # (B, T, D)
        N = hs.shape[0] * hs.shape[1]
        loop_tok_cnt[lp] += N
        hs_flat = hs.view(N, -1)
        with torch.no_grad():
            _, r_w, sel = mod.gate(hs_flat)  # r_w: (N, 8), sel: (N, 8)
            experts = mod.experts
            for e in range(num_experts):
                mask = (sel == e)
                if not mask.any():
                    continue
                tok_idx, k_pos = torch.where(mask)
                cur = hs_flat[tok_idx]
                gu = F.linear(cur, experts.gate_up_proj[e])
                act = experts._apply_gate(gu)
                ew = F.linear(act, experts.down_proj[e]).float() * r_w[tok_idx, k_pos].float().unsqueeze(-1)
                exp_d2027_sum[lp][e] += ew[:, 2027].sum().item()
                exp_l2_sum[lp][e] += ew.norm(dim=-1).sum().item()
                exp_hit_cnt[lp][e] += len(tok_idx)
        loop_tracker["l17_call"] = (lp + 1) % 3

    # Layer-by-layer residual stream tracker (use first 8 passages for speed on 24 layers, full 20 for L17!)
    h_o = layer17.self_attn.o_proj.linear.register_forward_pre_hook(o_proj_pre_hook)
    h_m = layer17.mlp.register_forward_hook(mlp_hook)

    # Also track layer outputs on all 20 passages
    layer_call_idx = {i: 0 for i in range(24)}
    layer_hooks = []
    for li in range(24):
        def make_lh(idx):
            def _lh(mod, inp, out):
                c = layer_call_idx[idx]
                lp = -1 if (idx < 6 or idx >= 18) else c
                layer_call_idx[idx] = c + 1
                key = f"L{lp}_GF{idx+1}" if lp >= 0 else f"GF{idx+1}"
                t = out.detach().float()
                r_raw = t[..., 2027].sum().item()
                r_rms = unweighted_rms_norm(t)[..., 2027].sum().item()
                n = t.shape[0] * t.shape[1]
                layer_d2027_raw[key] = layer_d2027_raw.get(key, 0.0) + r_raw
                layer_d2027_rms[key] = layer_d2027_rms.get(key, 0.0) + r_rms
                layer_d2027_cnt[key] = layer_d2027_cnt.get(key, 0) + n
            return _lh
        layer_hooks.append(text_model.layers[li].register_forward_hook(make_lh(li)))

    try:
        for item in tok_passages:
            loop_tracker["l17_call"] = 0
            for i in range(24):
                layer_call_idx[i] = 0
            ids = item["input_ids"].to(model.device)
            with torch.no_grad():
                _ = model(ids)
    finally:
        h_o.remove()
        h_m.remove()
        for h in layer_hooks:
            h.remove()

    N_tot = loop_tok_cnt[0]
    exp_summary = {}
    for lp in (0, 1, 2):
        contrib = exp_d2027_sum[lp] / N_tot
        l2_avg = exp_l2_sum[lp] / np.maximum(1, exp_hit_cnt[lp])
        d2027_when_hit = exp_d2027_sum[lp] / np.maximum(1, exp_hit_cnt[lp])
        frac_of_l2 = np.abs(d2027_when_hit) / np.maximum(1e-6, l2_avg)
        top_idx = np.argsort(-np.abs(contrib))[:12]
        exp_summary[f"Loop{lp+1}"] = {
            "sum_all_experts_d2027": round(float(contrib.sum()), 2),
            "top12_experts": [
                {
                    "expert": int(e),
                    "mean_contrib_per_tok": round(float(contrib[e]), 2),
                    "hit_rate_pct": round(100.0 * float(exp_hit_cnt[lp][e]) / N_tot, 1),
                    "d2027_when_hit": round(float(d2027_when_hit[e]), 2),
                    "total_l2_when_hit": round(float(l2_avg[e]), 2),
                    "d2027_frac_of_expert_l2": round(float(frac_of_l2[e]), 3),
                }
                for e in top_idx
            ],
        }

    head_summary = {}
    for lp in (0, 1, 2):
        hc = head_d2027_sum[lp] / N_tot
        hl2 = head_l2_sum[lp] / N_tot
        top_h = np.argsort(-np.abs(hc))[:8]
        head_summary[f"Loop{lp+1}"] = {
            "sum_all_heads_d2027": round(float(hc.sum()), 2),
            "top8_heads": [
                {
                    "head": int(h),
                    "mean_contrib_d2027": round(float(hc[h]), 2),
                    "mean_head_l2": round(float(hl2[h]), 2),
                    "d2027_frac_of_head_l2": round(float(abs(hc[h]) / max(1e-6, hl2[h])), 3),
                }
                for h in top_h
            ],
        }

    # Check whether ablating the top Loop-3 negative-writing experts ENTIRELY (not just d_2027!) hurts the model!
    top_l3_neg_experts = [x["expert"] for x in exp_summary["Loop3"]["top12_experts"] if x["mean_contrib_per_tok"] < -1.0][:5]
    print("Top L3 neg experts:", top_l3_neg_experts)

    def eval_ablate_l17_experts_L3(experts_to_zero: list[int]):
        tot_nll_c = tot_nll_m = tot_kl = tot_top1 = 0.0
        tot_tok = 0
        l17_c = {"i": 0}
        orig_fwd = layer17.mlp.forward
        def custom_mlp(hs):
            lp = l17_c["i"]
            l17_c["i"] = (lp + 1) % 3
            if lp != 2:
                return orig_fwd(hs)
            bs, sl, hd = hs.shape
            hs_r = hs.view(-1, hd)
            _, rw, sel = layer17.mlp.gate(hs_r)
            rw = rw.clone()
            for e in experts_to_zero:
                rw[sel == e] = 0.0
            out = layer17.mlp.experts(hs_r, sel, rw)
            return out.reshape(bs, sl, hd)
        layer17.mlp.forward = custom_mlp
        try:
            for item, c_log in zip(tok_passages, clean_logits):
                l17_c["i"] = 0
                ids = item["input_ids"].to(model.device)
                with torch.no_grad():
                    m_log = model(ids).logits.detach().cpu()
                m = evaluate_logits_metrics(c_log, m_log, ids)
                n = m["n_tokens"]
                tot_nll_c += m["nll_clean"] * n
                tot_nll_m += m["nll_mod"] * n
                tot_kl += m["kl"] * n
                tot_top1 += m["top1_agree"] * n
                tot_tok += n
        finally:
            layer17.mlp.forward = orig_fwd
        return {
            "experts_zeroed": experts_to_zero,
            "delta_nll": round((tot_nll_m - tot_nll_c) / tot_tok, 4),
            "kl": round(tot_kl / tot_tok, 4),
            "top1_agree": round(100.0 * tot_top1 / tot_tok, 2),
        }

    ablate_l3_neg_exp_res = eval_ablate_l17_experts_L3(top_l3_neg_experts)

    # Check Block 4 (Coda: layers 18..23 and final_input) query weights on d_2027 and coda alpha shift
    coda_weights = {}
    for li in range(18, 24):
        layer = text_model.layers[li]
        entry = {}
        for name, mod in [("attn_in", layer.attention_input), ("mlp_in", layer.mlp_input)]:
            if mod is None:
                continue
            q = mod.query.detach().float().view(-1, 2304)  # (H, 2304)
            q_mean_abs = q.abs().mean(dim=0)
            rank = int((q_mean_abs > q_mean_abs[2027]).sum().item()) + 1
            entry[name] = {
                "q_2027": [round(float(x), 3) for x in q[:, 2027].tolist()],
                "abs_rank_out_of_2304": rank,
                "ratio_to_med": round(float(q_mean_abs[2027] / q_mean_abs.median()), 2),
            }
        coda_weights[f"GF{li+1}"] = entry
    fq = text_model.final_input.query.detach().float().view(-1, 2304)[0]
    coda_weights["final_input"] = {
        "q_2027": round(float(fq[2027]), 3),
        "abs_rank_out_of_2304": int((fq.abs() > fq[2027].abs()).sum().item()) + 1,
        "ratio_to_med": round(float(fq[2027].abs() / fq.abs().median()), 2),
    }

    # Measure exact Coda alpha on v3^[3] clean vs copyL1_postrms
    coda_alpha_clean = {li: [] for li in range(18, 24)}
    coda_alpha_copy = {li: [] for li in range(18, 24)}
    final_alpha_clean, final_alpha_copy = [], []
    spec_copy = InterventionSpec(mode="coda_v3_post_rms", dims=[2027], source_loops={2}, op="copy_from_loop0", post_rms=True)
    for item, tr_c in zip(tok_passages[:8], traces[:8]):
        for li in range(18, 24):
            coda_alpha_clean[li].append(tr_c.coda_mlp_alpha[li][..., 3].mean().item())
        final_alpha_clean.append(tr_c.final_alpha[..., 3].mean().item())
        tr_m = ForwardTrace()
        ids = item["input_ids"].to(model.device)
        with torch.no_grad(), patch_text_model(model, spec=spec_copy, trace=tr_m, record_sublayer_dim=None, record_full_blocks=False):
            _ = model(ids)
        for li in range(18, 24):
            coda_alpha_copy[li].append(tr_m.coda_mlp_alpha[li][..., 3].mean().item())
        final_alpha_copy.append(tr_m.final_alpha[..., 3].mean().item())

    layer_traj = {
        k: {
            "raw": round(layer_d2027_raw[k] / layer_d2027_cnt[k], 2),
            "rms": round(layer_d2027_rms[k] / layer_d2027_cnt[k], 2),
        }
        for k in layer_d2027_raw
    }

    results["part_8b_layer18_dissection"] = {
        "layer_by_layer_d2027": layer_traj,
        "l18_moe_experts": exp_summary,
        "l18_attn_heads": head_summary,
        "ablate_top_L3_neg_experts_entirely": ablate_l3_neg_exp_res,
        "coda_query_weights_d2027": coda_weights,
        "coda_v3_alpha_shift_on_copyL1": {
            f"GF{li+1}_mlp_alpha_v3": {
                "clean": round(float(np.mean(coda_alpha_clean[li])), 4),
                "copyL1": round(float(np.mean(coda_alpha_copy[li])), 4),
            }
            for li in range(18, 24)
        } | {
            "final_input_alpha_v3": {
                "clean": round(float(np.mean(final_alpha_clean)), 4),
                "copyL1": round(float(np.mean(final_alpha_copy)), 4),
            }
        },
    }
    print("8B L18 MLP sum d2027:", {k: v["sum_all_experts_d2027"] for k, v in exp_summary.items()})
    print("8B L18 Attn sum d2027:", {k: v["sum_all_heads_d2027"] for k, v in head_summary.items()})
    print("8B Top 3 L3 experts:", exp_summary["Loop3"]["top12_experts"][:3])
    print("8B Top 3 L3 heads:", head_summary["Loop3"]["top8_heads"][:3])
    print("8B Ablate top L3 neg experts entirely:", ablate_l3_neg_exp_res)

    # ================================================================
    # PART 8C: RMSNorm Compensation, x-half vs m-half, and Loop 1->2 vs Loop 2->3
    # ================================================================
    print("\n--- Part 8C: RMSNorm Compensation, x-half vs m-half, Loop 1->2 vs Loop 2->3 ---")
    x_vs_m = {}
    for li in range(6, 18):
        w = text_model.layers[li].mlp_message_gate.down_proj.weight.detach().float()  # (64, 4608)
        wx = w[:, :2304].norm(dim=0)
        wm = w[:, 2304:].norm(dim=0)
        x_top5 = torch.topk(wx, 5)
        m_top5 = torch.topk(wm, 5)
        x_vs_m[f"GF{li+1}"] = {
            "x_half_d2027_rank": int((wx > wx[2027]).sum().item()) + 1,
            "x_half_d2027_ratio": round(float(wx[2027] / wx.median()), 2),
            "x_half_top3": [(int(i), round(float(v / wx.median()), 2)) for i, v in zip(x_top5.indices[:3], x_top5.values[:3])],
            "m_half_d2027_rank": int((wm > wm[2027]).sum().item()) + 1,
            "m_half_d2027_ratio": round(float(wm[2027] / wm.median()), 2),
            "m_half_top3": [(int(i), round(float(v / wm.median()), 2)) for i, v in zip(m_top5.indices[:3], m_top5.values[:3])],
            "x_norm_total": round(float(wx.norm()), 2),
            "m_norm_total": round(float(wm.norm()), 2),
        }

    # Test free-RMS vs frozen-RMS zeroing inside MessageGate (for d_2027 and Top-10)
    def make_zero_rms_factory(dims: list[int], freeze_rms: bool):
        def factory(l_idx, g_name, mod):
            def fwd(hs, msg):
                dev = mod.down_proj.weight.device
                hs_f = hs.to(dev).float()
                msg_f = msg.to(dev).float()
                idx = torch.tensor(dims, dtype=torch.long, device=dev)
                if freeze_rms:
                    m_hat = mod.norm(msg_f).clone()
                    m_hat.index_fill_(-1, idx, 0.0)
                else:
                    msg_z = msg_f.clone()
                    msg_z.index_fill_(-1, idx, 0.0)
                    m_hat = mod.norm(msg_z)
                gate_in = torch.cat([mod.norm(hs_f), m_hat], dim=-1)
                z = mod.down_proj(gate_in.to(mod.down_proj.weight.dtype)).float()
                fg = torch.tanh(mod.forget_gate_proj(z))
                mg = torch.tanh(mod.message_gate_proj(z))
                return (1.0 - fg) * hs_f + mg * msg_f
            return fwd
        return factory

    rms_comp = {
        "zero_d2027_free_rms_in_gate": eval_custom_gates(model, tok_passages, clean_logits, make_zero_rms_factory([2027], False)),
        "zero_d2027_frozen_rms_in_gate": eval_custom_gates(model, tok_passages, clean_logits, make_zero_rms_factory([2027], True)),
        "zero_top10_free_rms_in_gate": eval_custom_gates(model, tok_passages, clean_logits, make_zero_rms_factory(TOP10_DIMS, False)),
        "zero_top10_frozen_rms_in_gate": eval_custom_gates(model, tok_passages, clean_logits, make_zero_rms_factory(TOP10_DIMS, True)),
    }

    # Loop 1->2 only vs Loop 2->3 only
    def eval_spec(spec):
        tot_nll_c = tot_nll_m = tot_kl = tot_top1 = 0.0
        tot_tok = 0
        for item, c_log in zip(tok_passages, clean_logits):
            ids = item["input_ids"].to(model.device)
            with torch.no_grad(), patch_text_model(model, spec=spec, trace=None, record_sublayer_dim=None, record_full_blocks=False):
                m_log = model(ids).logits.detach().cpu()
            m = evaluate_logits_metrics(c_log, m_log, ids)
            n = m["n_tokens"]
            tot_nll_c += m["nll_clean"] * n
            tot_nll_m += m["nll_mod"] * n
            tot_kl += m["kl"] * n
            tot_top1 += m["top1_agree"] * n
            tot_tok += n
        return {
            "delta_nll": round((tot_nll_m - tot_nll_c) / tot_tok, 4),
            "kl": round(tot_kl / tot_tok, 4),
            "top1_agree": round(100.0 * tot_top1 / tot_tok, 2),
        }

    loop_split = {
        "gate_flip_L1_to_L2_only": eval_spec(InterventionSpec(mode="crossloop_gate_only", dims=[2027], source_loops={0}, op="scale", value=-1.0)),
        "gate_flip_L2_to_L3_only": eval_spec(InterventionSpec(mode="crossloop_gate_only", dims=[2027], source_loops={1}, op="scale", value=-1.0)),
        "keys_flip_L1_to_L2_only": eval_spec(InterventionSpec(mode="crossloop_keys_only", dims=[2027], source_loops={0}, op="scale", value=-1.0)),
        "keys_flip_L2_to_L3_only": eval_spec(InterventionSpec(mode="crossloop_keys_only", dims=[2027], source_loops={1}, op="scale", value=-1.0)),
    }

    results["part_8c_rmsnorm_and_x_vs_m"] = {
        "x_vs_m_down_proj": x_vs_m,
        "rmsnorm_compensation": rms_comp,
        "loop_split": loop_split,
    }
    print("8C RMSNorm compensation:", rms_comp)
    print("8C Loop split:", loop_split)

    # ================================================================
    # PART 8D: Behavioral Free-Form Generation Rescue & Thinking-Mode Stress-Test
    # ================================================================
    print("\n--- Part 8D: Behavioral Generation Rescue & Thinking-Mode Stress-Test ---")

    def make_gen_factory(mode: str):
        if mode == "clean":
            return None
        def factory(l_idx, g_name, mod):
            key = (l_idx, g_name)
            fg_c = mean_fg[key]
            mg_c = mean_mg[key]
            mh_c = mean_m_hat[key]
            def fwd(hs, msg):
                dev = mod.down_proj.weight.device
                hs_f = hs.to(dev).float()
                msg_f = msg.to(dev).float()
                if mode == "static_mean_gates_all":
                    fg = fg_c.to(dev).view(1, 1, -1)
                    mg = mg_c.to(dev).view(1, 1, -1)
                    return (1.0 - fg) * hs_f + mg * msg_f
                m_hat = mod.norm(msg_f).clone()
                if mode in ("flip_d2027_in_gate", "flip_d2027_with_static_bias_rescue"):
                    m_hat[..., 2027] = -m_hat[..., 2027]
                    if mode == "flip_d2027_with_static_bias_rescue":
                        m_hat[..., 2027] = m_hat[..., 2027] + 2.0 * mh_c[2027].to(dev)
                elif mode in ("flip_top10_in_gate", "flip_top10_with_static_bias_rescue"):
                    idx = torch.tensor(TOP10_DIMS, dtype=torch.long, device=dev)
                    m_hat[..., idx] = -m_hat[..., idx]
                    if mode == "flip_top10_with_static_bias_rescue":
                        m_hat[..., idx] = m_hat[..., idx] + 2.0 * mh_c.to(dev)[idx]
                gate_in = torch.cat([mod.norm(hs_f), m_hat], dim=-1)
                z = mod.down_proj(gate_in.to(mod.down_proj.weight.dtype)).float()
                fg = torch.tanh(mod.forget_gate_proj(z))
                mg = torch.tanh(mod.message_gate_proj(z))
                return (1.0 - fg) * hs_f + mg * msg_f
            return fwd
        return factory

    gen_modes = [
        "clean",
        "static_mean_gates_all",
        "flip_d2027_in_gate",
        "flip_d2027_with_static_bias_rescue",
        "flip_top10_in_gate",
        "flip_top10_with_static_bias_rescue",
    ]

    direct_gens = {}
    for gp in GEN_PROMPTS:
        chat = (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            f"<|message_user|><|content_text|>{gp['prompt']}<|end_message|>"
            "<|message_model|><|content_text|>"
        )
        inp = tokenizer(chat, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        outs = {}
        for gm in gen_modes:
            fac = make_gen_factory(gm)
            if fac is None:
                with torch.no_grad():
                    g = model.generate(inp, max_new_tokens=90, do_sample=False, eos_token_id=[200006, 200010], pad_token_id=200006)
            else:
                with torch.no_grad(), patch_message_gates_custom(text_model, fac):
                    g = model.generate(inp, max_new_tokens=90, do_sample=False, eos_token_id=[200006, 200010], pad_token_id=200006)
            txt = tokenizer.decode(g[0, inp.shape[1]:], skip_special_tokens=True).strip()
            outs[gm] = txt
        direct_gens[gp["id"]] = {"prompt": gp["prompt"], "expected": gp["expected"], "outputs": outs}
        print(f"  [Direct] {gp['id']}:")
        for gm in gen_modes:
            print(f"    {gm:36s} -> {outs[gm][:100]!r}")

    # Thinking-mode (CoT) stress test on 2 hard reasoning prompts!
    cot_gens = {}
    cot_targets = [gp for gp in GEN_PROMPTS if gp["id"] in ("gen_logic_order", "gen_state_track")]
    for gp in cot_targets:
        chat = (
            "<|message_system|><|content_text|>Thinking effort level: 1<|end_message|>"
            f"<|message_user|><|content_text|>{gp['prompt']}<|end_message|>"
            "<|message_model|>"
        )
        inp = tokenizer(chat, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        outs = {}
        for gm in ["clean", "static_mean_gates_all", "flip_top10_in_gate", "flip_top10_with_static_bias_rescue"]:
            fac = make_gen_factory(gm)
            if fac is None:
                with torch.no_grad():
                    g = model.generate(inp, max_new_tokens=220, do_sample=False, eos_token_id=[200006, 200010], pad_token_id=200006)
            else:
                with torch.no_grad(), patch_message_gates_custom(text_model, fac):
                    g = model.generate(inp, max_new_tokens=220, do_sample=False, eos_token_id=[200006, 200010], pad_token_id=200006)
            txt = tokenizer.decode(g[0, inp.shape[1]:], skip_special_tokens=False).strip()
            outs[gm] = txt
        cot_gens[gp["id"]] = {"prompt": gp["prompt"], "expected": gp["expected"], "outputs": outs}
        print(f"  [CoT Thinking=1] {gp['id']}:")
        for gm, txt in outs.items():
            print(f"    {gm:36s} -> {txt[-140:]!r}")

    results["part_8d_behavioral_rescue"] = {
        "direct_6_tasks": direct_gens,
        "thinking_mode_2_tasks": cot_gens,
    }

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {OUT_PATH} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
