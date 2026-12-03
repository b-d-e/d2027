"""Exp 13: Direct Counterfactual Audit of Goodfire's 'Reading from d_2027 in later loops' (Figs 4, 6, 8).

Directly probes every cross-loop attention mechanism Goodfire measured:
  13A. Goodfire Fig 8 (cross-loop block attention beta3 across all 12 layers x 4 heads x Loops 2 & 3)
       AND Goodfire Fig 4 (effective directional information-flow shares s_curr, s_prev_B2, s_prev_B3
       where x' = kappa*x + gamma*(beta2*v2_hat + beta3*v3_hat)) under:
         - clean
         - zero_d2027 (B3)
         - zero_L18_write (Goodfire Fig 7 writer!)
         - keys_only_flip (only changes beta3!)
         - gate_only_flip (freezes beta3 clean; only changes kappa, gamma!)
         - full_flip (B3)
         - b2b3_gate_flip & b2b3_gate_flip_static_rescue
  13B. Exact replication & counterfactual ablation of Goodfire's Fig 6 (3.5M MoE down_proj columns
       vs 48 cross-loop readers u_s, |cos| > 0.30):
         - How many high-cos pairs survive when coord 2027 (or Top-5) is zeroed from the cosine?
         - Causal counterfactual: ablate ONLY those high-cos Layer-18 'tagging neurons' in Loops 1 & 2
           and measure exact shift in Layer 13 beta3, mean beta3, and NLL!
  13C. Within-loop depth-wise attention alpha (Goodfire's blue arrows) AND token-to-token sequence
       self-attention shifts (TV distance, JSD, entropy) in Loops 2 & 3 under zero / keys_flip /
       gate_flip / stream_flip!
"""

import json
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
from prompts import EVAL_PASSAGES

OUT_PATH = Path("/homes/48/be/inkling_d2027_interp/results/exp13_goodfire_reading_audit.json")
GATE_NAMES = ["q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"]
TOP5_GAP = [2027, 2110, 924, 2117, 378]


def main():
    t0 = time.time()
    print("Loading Inkling-2-Mini...")
    model, tokenizer = load_inkling_model(device_map="auto")
    tm = model.model

    tok_passages = []
    for p in EVAL_PASSAGES:
        ids = tokenizer(p["text"], return_tensors="pt").input_ids
        tok_passages.append({"id": p["id"], "domain": p["domain"], "input_ids": ids})
    # Use all 20 passages for fast NLL/Fig4/Fig8, and first 8 passages for heavy sequence attn maps
    clean_logits = []
    for item in tok_passages:
        with torch.no_grad():
            clean_logits.append(model(item["input_ids"].to(model.device)).logits.detach().cpu())

    # =========================================================================
    # PART 13B FIRST (Pure Weight-Space Scan + Causal Ablation of Goodfire Fig 6)
    # =========================================================================
    print("\n--- Part 13B: Exact Audit & Counterfactual Ablation of Goodfire Fig 6 (3.5M Writers x 48 Readers) ---")
    # Cross-loop readers: tm.message_input.query shape (12, 4, 2304) -> (48, 2304)
    U_cross = tm.message_input.query.detach().float().reshape(48, 2304)  # (48, 2304)
    # Also depth-wise readers q across all 24 layers + final_input
    q_depth_list = []
    for li in range(24):
        lay = tm.layers[li]
        if lay.attention_input is not None:
            q_depth_list.append(lay.attention_input.query.detach().float().reshape(-1, 2304).cpu())
        q_depth_list.append(lay.mlp_input.query.detach().float().reshape(-1, 2304).cpu())
    q_depth_list.append(tm.final_input.query.detach().float().reshape(-1, 2304).cpu())
    U_depth = torch.cat(q_depth_list, dim=0)  # (56, 2304) or similar
    print(f"Readers: cross-loop={U_cross.shape[0]}, depth-wise={U_depth.shape[0]}")

    def scan_fig6(zero_dims: list[int] | None = None, thresh: float = 0.30):
        u_c = U_cross.clone()
        if zero_dims:
            u_c[:, zero_dims] = 0.0
        u_c_n = F.normalize(u_c, dim=-1)  # (48, D)
        per_writer_layer = {}
        l18_to_l13_count = 0
        l18_tagging_neurons = {}  # expert_idx -> set of neuron_idx (0..1151) with |cos| > thresh to ANY cross-loop reader!
        total_pairs = 0

        for li in range(24):
            # down_proj: (128, 2304, 1152) -> transpose to (128*1152, 2304)
            dp = tm.layers[li].mlp.experts.down_proj.detach().float()
            dev = dp.device
            W = dp.permute(0, 2, 1).reshape(-1, 2304)  # (147456, 2304)
            if zero_dims:
                W = W.clone()
                W[:, zero_dims] = 0.0
            W_n = F.normalize(W, dim=-1)
            uc_d = u_c_n.to(dev)
            # Chunked matmul to keep peak VRAM tiny
            layer_cnt = 0
            l13_cnt = 0
            chunk = 16384
            for st in range(0, W_n.shape[0], chunk):
                end = min(W_n.shape[0], st + chunk)
                sim = (W_n[st:end] @ uc_d.T).abs()  # (chunk, 48)
                hits = sim > thresh
                layer_cnt += int(hits.sum().item())
                # Layer 13 GF = loop_layer_idx 6 -> readers 24..27
                l13_cnt += int(hits[:, 24:28].sum().item())
                if li == 17 and zero_dims is None:
                    any_hit = hits.any(dim=-1).nonzero(as_tuple=False).squeeze(-1).cpu().tolist()
                    for local_i in any_hit:
                        g_i = st + local_i
                        e_idx = g_i // 1152
                        n_idx = g_i % 1152
                        l18_tagging_neurons.setdefault(e_idx, []).append(n_idx)
            per_writer_layer[f"GF{li+1}"] = {"total_pairs": layer_cnt, "to_L13_pairs": l13_cnt}
            total_pairs += layer_cnt
            if li == 17:
                l18_to_l13_count = l13_cnt

        return {
            "total_crossloop_pairs_gt_0.30": total_pairs,
            "L18_total_pairs": per_writer_layer["GF18"]["total_pairs"],
            "L18_to_L13_pairs": l18_to_l13_count,
            "per_writer_layer": per_writer_layer,
            "l18_unique_neurons": sum(len(v) for v in l18_tagging_neurons.values()),
        }, l18_tagging_neurons

    fig6_intact, l18_tag_map = scan_fig6(None, 0.30)
    fig6_no2027, _ = scan_fig6([2027], 0.30)
    fig6_noTop5, _ = scan_fig6(TOP5_GAP, 0.30)
    print(f"Fig 6 cross-loop pairs (|cos|>0.30): intact={fig6_intact['total_crossloop_pairs_gt_0.30']} (L18={fig6_intact['L18_total_pairs']}, L18->L13={fig6_intact['L18_to_L13_pairs']}, L18 unique neurons={fig6_intact['l18_unique_neurons']})")
    print(f"  After removing d_2027 from cosine: total={fig6_no2027['total_crossloop_pairs_gt_0.30']} (L18={fig6_no2027['L18_total_pairs']}, L18->L13={fig6_no2027['L18_to_L13_pairs']})")
    print(f"  After removing Top-5 from cosine : total={fig6_noTop5['total_crossloop_pairs_gt_0.30']} (L18={fig6_noTop5['L18_total_pairs']}, L18->L13={fig6_noTop5['L18_to_L13_pairs']})")

    # Causal counterfactual: ablate ONLY Goodfire's Fig 6 Layer-18 high-cos tagging neurons in Loops 1 & 2!
    def eval_ablate_fig6_l18_neurons(ablate_loops: set[int]):
        l17_mlp = tm.layers[17].mlp
        orig_mlp_fwd = l17_mlp.forward
        dev = l17_mlp.experts.down_proj.device
        # Build binary mask (128, 1152) where 0 = ablated Fig-6 tagging neuron
        neuron_mask = torch.ones((128, 1152), device=dev, dtype=torch.float32)
        for e_idx, n_list in l18_tag_map.items():
            neuron_mask[e_idx, n_list] = 0.0
        lp_state = {"i": 0}

        def custom_l17_mlp(hs):
            lp = lp_state["i"]
            lp_state["i"] = (lp + 1) % 3
            if lp not in ablate_loops:
                return orig_mlp_fwd(hs)
            bs, sl, hd = hs.shape
            hs_r = hs.view(-1, hd)
            _, rw, sel = l17_mlp.gate(hs_r)
            experts = l17_mlp.experts
            out = torch.zeros_like(hs_r, dtype=torch.float32)
            with torch.no_grad():
                emask = F.one_hot(sel, num_classes=129).permute(2, 1, 0)
                ehit = (emask.sum(dim=(-1, -2)) > 0).nonzero()
            for e_t in ehit:
                e = int(e_t[0].item())
                if e == 128:
                    continue
                k_pos, tok_idx = torch.where(emask[e])
                cur = hs_r[tok_idx]
                act = experts._apply_gate(F.linear(cur, experts.gate_up_proj[e]))
                act = act * neuron_mask[e].to(act.dtype)
                ew = F.linear(act, experts.down_proj[e]).float() * rw[tok_idx, k_pos].float().unsqueeze(-1)
                out.index_add_(0, tok_idx, ew)
            return out.reshape(bs, sl, hd).to(hs.dtype)

        l17_mlp.forward = custom_l17_mlp
        tot_nll_c = tot_nll_m = tot_kl = tot_t1 = 0.0
        n_all = 0
        b3_l2_all, b3_l13q_l2, v3_d2027_l0 = [], [], []
        try:
            for item, c_log in zip(tok_passages, clean_logits):
                lp_state["i"] = 0
                ids = item["input_ids"].to(model.device)
                tr = ForwardTrace()
                with torch.no_grad(), patch_text_model(model, spec=None, trace=tr, record_sublayer_dim=None, record_full_blocks=True):
                    m_log = model(ids).logits.detach().cpu()
                m = evaluate_logits_metrics(c_log, m_log, ids)
                n = m["n_tokens"]
                tot_nll_c += m["nll_clean"] * n
                tot_nll_m += m["nll_mod"] * n
                tot_kl += m["kl"] * n
                tot_t1 += m["top1_agree"] * n
                n_all += n
                b3_l2_all.append(tr.beta3[1].mean().item())
                b3_l13q_l2.append(tr.beta3[1][..., 6, 0].mean().item())
                v3_d2027_l0.append(tr.block_sums_rms["v3_L0"][..., 2027].mean().item())
        finally:
            l17_mlp.forward = orig_mlp_fwd
        return {
            "n_neurons_ablated": fig6_intact["l18_unique_neurons"],
            "delta_nll": round((tot_nll_m - tot_nll_c) / n_all, 4),
            "kl": round(tot_kl / n_all, 4),
            "top1_agree": round(100.0 * tot_t1 / n_all, 2),
            "mean_beta3_L2": round(float(np.mean(b3_l2_all)), 4),
            "L13_Q_beta3_L2": round(float(np.mean(b3_l13q_l2)), 4),
            "v3_L0_d2027_rms": round(float(np.mean(v3_d2027_l0)), 2),
        }

    fig6_ablate_L1L2 = eval_ablate_fig6_l18_neurons({0, 1})
    fig6_ablate_all3 = eval_ablate_fig6_l18_neurons({0, 1, 2})
    print("Fig 6 Causal Ablation (L18 high-cos neurons, L1&L2):", fig6_ablate_L1L2)
    print("Fig 6 Causal Ablation (L18 high-cos neurons, L1-L3):", fig6_ablate_all3)

    # =========================================================================
    # PART 13A: Direct Counterfactual Replay of Goodfire Fig 4 (s_w) & Fig 8 (beta3)
    # =========================================================================
    print("\n--- Part 13A: Direct Replay of Goodfire Fig 4 (Information Share s_w) & Fig 8 (beta3) ---")
    # Compute per-condition:
    #   - beta3 (12 x 4) for Loop 2 & Loop 3
    #   - Goodfire Fig 4 directional shares s_curr, s_prev_B2, s_prev_B3 for all 12 layers x 4 heads x Loops 2 & 3!
    # Note: s_curr = ((kappa*x) . x') / ||x'||^2, s_prev_B2 = ((gamma*beta2*v2_hat) . x') / ||x'||^2,
    #       s_prev_B3 = ((gamma*beta3*v3_hat) . x') / ||x'||^2  -> sum = 1.000 exactly!

    # First collect mean m_hat for static bias rescue in b2b3_gate_flip_rescue
    cal_m = {(li, gn): {"s": torch.zeros(2304), "n": 0} for li in range(6, 18) for gn in GATE_NAMES}
    orig_g = []
    for li in range(6, 18):
        for gn in GATE_NAMES:
            mod = getattr(tm.layers[li], gn)
            orig_g.append((mod, mod.forward))
            def mk_cal(k, m):
                def fwd(hs, msg):
                    dev = m.down_proj.weight.device
                    mh = m.norm(msg.to(dev).float())
                    cal_m[k]["s"] += mh.reshape(-1, 2304).sum(dim=0).cpu()
                    cal_m[k]["n"] += mh.shape[0] * mh.shape[1]
                    gi = torch.cat([m.norm(hs.to(dev).float()), mh], dim=-1)
                    z = m.down_proj(gi.to(m.down_proj.weight.dtype)).float()
                    return (1.0 - torch.tanh(m.forget_gate_proj(z))) * hs.to(dev).float() + torch.tanh(m.message_gate_proj(z)) * msg.to(dev).float()
                return fwd
            mod.forward = mk_cal((li, gn), mod)
    try:
        for item in tok_passages:
            with torch.no_grad():
                _ = model(item["input_ids"].to(model.device))
    finally:
        for m, o in orig_g:
            m.forward = o
    mean_m_2027 = {k: float((v["s"] / v["n"])[2027]) for k, v in cal_m.items()}

    def measure_fig4_fig8(cond_name: str):
        """Measure Goodfire Fig 4 (s_curr, s_prev_B2, s_prev_B3), Fig 8 (beta3), and NLL/KL."""
        # Arrays: [2 loops (L2,L3), 12 layers, 4 heads]
        s_curr = np.zeros((2, 12, 4), dtype=np.float64)
        s_b2 = np.zeros((2, 12, 4), dtype=np.float64)
        s_b3 = np.zeros((2, 12, 4), dtype=np.float64)
        b3_arr = np.zeros((2, 12, 4), dtype=np.float64)
        alpha_prev_b2 = np.zeros((2, 12), dtype=np.float64)  # within-loop depth-wise alpha on last slot!
        cnt = np.zeros((2, 12, 4), dtype=np.float64)

        mi = tm.message_input
        orig_mi = mi.forward
        orig_gates = []
        orig_l17_hooks = []

        # Store current-step (beta2, beta3, v2_hat_stream, v3_hat_stream, m_gate) per layer call!
        step_buf = {}  # (li, head_idx) -> dict
        mi_loop_tracker = {lli: 0 for lli in range(12)}  # 0 = Loop 2, 1 = Loop 3

        if cond_name == "zero_L18_write":
            l17_lp = {"i": 0}
            def h_a(mod, inp, out):
                if l17_lp["i"] in (0, 1):
                    o = out.clone(); o[..., 2027] = 0.0; return o
                return out
            def h_m(mod, inp, out):
                lp = l17_lp["i"]; l17_lp["i"] = (lp + 1) % 3
                if lp in (0, 1):
                    o = out.clone(); o[..., 2027] = 0.0; return o
                return out
            orig_l17_hooks.append(tm.layers[17].post_attention_convolution.register_forward_hook(h_a))
            orig_l17_hooks.append(tm.layers[17].post_mlp_convolution.register_forward_hook(h_m))

        def custom_mi(prev_bs, prev_hs, lli):
            lp_idx = mi_loop_tracker[lli]  # 0 for Loop 2, 1 for Loop 3
            mi_loop_tracker[lli] = (lp_idx + 1) % 2
            dev = mi.query.device
            v2_raw = prev_bs.to(dev).float()                  # (B, T, 1, D)
            v3_raw = prev_hs.to(dev).float().unsqueeze(-2)    # (B, T, 1, D)
            stacked = torch.cat([v2_raw, v3_raw], dim=-2)     # (B, T, 2, D)
            normed = unweighted_rms_norm(stacked, eps=mi.norm.eps)

            k_st = normed.clone()
            v_st_gate = normed.clone()
            v_st_stream = normed.clone()

            if cond_name == "zero_d2027":
                k_st[..., 1, 2027] = 0.0
                v_st_gate[..., 1, 2027] = 0.0
                v_st_stream[..., 1, 2027] = 0.0
            elif cond_name == "keys_only_flip":
                k_st[..., 1, 2027] = -k_st[..., 1, 2027]
            elif cond_name == "gate_only_flip":
                v_st_gate[..., 1, 2027] = -v_st_gate[..., 1, 2027]
            elif cond_name == "stream_only_flip":
                v_st_stream[..., 1, 2027] = -v_st_stream[..., 1, 2027]
            elif cond_name == "full_flip":
                k_st[..., 1, 2027] = -k_st[..., 1, 2027]
                v_st_gate[..., 1, 2027] = -v_st_gate[..., 1, 2027]
                v_st_stream[..., 1, 2027] = -v_st_stream[..., 1, 2027]
            elif cond_name in ("b2b3_gate_flip", "b2b3_gate_flip_rescue"):
                v_st_gate[..., :, 2027] = -v_st_gate[..., :, 2027]

            q = mi.query[lli].float().expand(*normed.shape[:-2], -1, -1)
            logits = torch.matmul(q, k_st.transpose(-2, -1)) * (2304**-0.5)
            beta = F.softmax(logits, dim=-1)  # (B, T, 4, 2)
            msg_gate = torch.matmul(beta, v_st_gate)
            msg_stream = torch.matmul(beta, v_st_stream)

            li = lli + 6
            for hi in range(4):
                step_buf[(li, hi)] = {
                    "lp": lp_idx,
                    "beta2": beta[..., hi, 0].detach(),
                    "beta3": beta[..., hi, 1].detach(),
                    "v2_s": v_st_stream[..., 0, :].detach(),
                    "v3_s": v_st_stream[..., 1, :].detach(),
                    "m_gate": msg_gate[..., hi, :].detach(),
                    "m_stream": msg_stream[..., hi, :].detach(),
                }
            return msg_stream.to(prev_hs.dtype)

        mi.forward = custom_mi

        for li in range(6, 18):
            for hi, gn in enumerate(GATE_NAMES):
                mod = getattr(tm.layers[li], gn)
                orig_gates.append((mod, mod.forward))
                def mk_g(l_i, h_i, g_n, m):
                    def fwd(hs, msg):
                        dev = m.down_proj.weight.device
                        hs_f = hs.to(dev).float()
                        info = step_buf[(l_i, h_i)]
                        m_g = info["m_gate"].to(dev).float()
                        m_s = info["m_stream"].to(dev).float()
                        mh = m.norm(m_g)
                        if cond_name == "b2b3_gate_flip_rescue":
                            mh = mh.clone()
                            mh[..., 2027] = mh[..., 2027] + 2.0 * mean_m_2027[(l_i, g_n)]
                        gi = torch.cat([m.norm(hs_f), mh], dim=-1)
                        z = m.down_proj(gi.to(m.down_proj.weight.dtype)).float()
                        kappa = 1.0 - torch.tanh(m.forget_gate_proj(z))
                        gamma = torch.tanh(m.message_gate_proj(z))

                        # Exact Goodfire Fig 4 decomposition!
                        c_curr = kappa * hs_f
                        c_b2 = gamma * (info["beta2"].to(dev).unsqueeze(-1) * info["v2_s"].to(dev))
                        c_b3 = gamma * (info["beta3"].to(dev).unsqueeze(-1) * info["v3_s"].to(dev))
                        x_out = c_curr + c_b2 + c_b3
                        denom = x_out.square().sum(dim=-1).clamp(min=1e-9)

                        lp = info["lp"]
                        n_tok = denom.numel()
                        s_curr[lp, l_i - 6, h_i] += ((c_curr * x_out).sum(dim=-1) / denom).sum().item()
                        s_b2[lp, l_i - 6, h_i] += ((c_b2 * x_out).sum(dim=-1) / denom).sum().item()
                        s_b3[lp, l_i - 6, h_i] += ((c_b3 * x_out).sum(dim=-1) / denom).sum().item()
                        b3_arr[lp, l_i - 6, h_i] += info["beta3"].sum().item()
                        cnt[lp, l_i - 6, h_i] += n_tok
                        return x_out.to(hs.dtype)
                    return fwd
                mod.forward = mk_g(li, hi, gn, mod)

        tot_c = tot_m = tot_kl = tot_t1 = 0.0
        n_all = 0
        try:
            for item, c_log in zip(tok_passages, clean_logits):
                for lli in range(12):
                    mi_loop_tracker[lli] = 0
                if cond_name == "zero_L18_write":
                    l17_lp["i"] = 0
                ids = item["input_ids"].to(model.device)
                with torch.no_grad():
                    m_log = model(ids).logits.detach().cpu()
                m = evaluate_logits_metrics(c_log, m_log, ids)
                n = m["n_tokens"]
                tot_c += m["nll_clean"] * n
                tot_m += m["nll_mod"] * n
                tot_kl += m["kl"] * n
                tot_t1 += m["top1_agree"] * n
                n_all += n
        finally:
            mi.forward = orig_mi
            for m, o in orig_gates:
                m.forward = o
            for h in orig_l17_hooks:
                h.remove()

        s_curr /= cnt
        s_b2 /= cnt
        s_b3 /= cnt
        b3_arr /= cnt
        return {
            "delta_nll": round((tot_m - tot_c) / n_all, 4),
            "kl": round(tot_kl / n_all, 4),
            "top1_agree": round(100.0 * tot_t1 / n_all, 2),
            "mean_beta3_L2": round(float(b3_arr[0].mean()), 4),
            "mean_beta3_L3": round(float(b3_arr[1].mean()), 4),
            "L13_beta3_L2": [round(float(x), 4) for x in b3_arr[0, 6]],
            "L7_beta3_L2": [round(float(x), 4) for x in b3_arr[0, 0]],
            "fig4_mean_L2": {
                "s_curr": round(float(s_curr[0].mean()), 4),
                "s_prev_B2": round(float(s_b2[0].mean()), 4),
                "s_prev_B3": round(float(s_b3[0].mean()), 4),
                "s_prev_total": round(float((s_b2[0] + s_b3[0]).mean()), 4),
            },
            "fig4_mean_L3": {
                "s_curr": round(float(s_curr[1].mean()), 4),
                "s_prev_B2": round(float(s_b2[1].mean()), 4),
                "s_prev_B3": round(float(s_b3[1].mean()), 4),
                "s_prev_total": round(float((s_b2[1] + s_b3[1]).mean()), 4),
            },
            "fig4_L13_L2_Q_K_V_MLP": {
                "s_curr": [round(float(x), 4) for x in s_curr[0, 6]],
                "s_prev_B2": [round(float(x), 4) for x in s_b2[0, 6]],
                "s_prev_B3": [round(float(x), 4) for x in s_b3[0, 6]],
            },
            "fig4_L13_MLP_L2": {
                "s_curr": round(float(s_curr[0, 6, 3]), 4),
                "s_prev_B2": round(float(s_b2[0, 6, 3]), 4),
                "s_prev_B3": round(float(s_b3[0, 6, 3]), 4),
            },
            "fig4_per_layer_L2_s_prev_B3": [round(float(x), 4) for x in s_b3[0].mean(axis=1)],
            "fig4_per_layer_L2_s_prev_B2": [round(float(x), 4) for x in s_b2[0].mean(axis=1)],
            "fig4_per_layer_L2_s_curr": [round(float(x), 4) for x in s_curr[0].mean(axis=1)],
        }

    fig4_8_results = {}
    for cn in [
        "clean",
        "zero_L18_write",
        "zero_d2027",
        "keys_only_flip",
        "stream_only_flip",
        "gate_only_flip",
        "full_flip",
        "b2b3_gate_flip",
        "b2b3_gate_flip_rescue",
    ]:
        fig4_8_results[cn] = measure_fig4_fig8(cn)
        r = fig4_8_results[cn]
        print(
            f"  13A {cn:24s}: dNLL={r['delta_nll']:+.4f} | b3_L2={r['mean_beta3_L2']:.3f} | "
            f"Fig4 L2(curr/B2/B3)={r['fig4_mean_L2']['s_curr']:+.3f}/{r['fig4_mean_L2']['s_prev_B2']:+.3f}/{r['fig4_mean_L2']['s_prev_B3']:+.3f} | "
            f"L13-MLP s_B3={r['fig4_L13_MLP_L2']['s_prev_B3']:+.3f}"
        )

    # =========================================================================
    # PART 13C: Within-Loop Depth-Wise Attention (alpha) & Sequence Self-Attention Shifts
    # =========================================================================
    print("\n--- Part 13C: Within-Loop Depth-Wise (alpha) & Token-to-Token Sequence Attention Shifts ---")
    # Capture depth-wise alpha on GF13 & GF18 (Loops 2 & 3) AND token-to-token self-attention weights
    # on GF7 (sliding), GF12 (full), GF13 (sliding), GF18 (full) across 8 passages!
    probe_layers = [6, 11, 12, 17]  # GF7, GF12, GF13, GF18

    def capture_depth_and_seq_attn(spec: InterventionSpec | None):
        seq_attn = {(li, lp): [] for li in probe_layers for lp in (1, 2)}  # Loop 2 (1) & Loop 3 (2)
        depth_alpha = {(li, lp): [] for li in [12, 17] for lp in (1, 2)}
        l_call = {li: 0 for li in probe_layers}
        d_call = {li: 0 for li in [12, 17]}
        hooks = []

        for li in probe_layers:
            def mk_sa(idx):
                def _h(mod, inp, out):
                    lp = l_call[idx]
                    l_call[idx] = (lp + 1) % 3
                    if lp in (1, 2) and out[1] is not None:
                        seq_attn[(idx, lp)].append(out[1].detach().float().cpu())  # (1, H, T, T)
                return _h
            hooks.append(tm.layers[li].self_attn.register_forward_hook(mk_sa(li)))

        orig_bar = []
        for li in [12, 17]:
            mod = tm.layers[li].mlp_input
            orig_bar.append((mod, mod.forward))
            def mk_ba(idx, m, orig_f):
                def cf(block_states, partial_block_states):
                    lp = d_call[idx]
                    d_call[idx] = (lp + 1) % 3
                    if lp in (1, 2):
                        dev = m.query.device
                        st = torch.cat([block_states.to(dev), partial_block_states.to(dev).unsqueeze(-2)], dim=-2).float()
                        kn = unweighted_rms_norm(st, eps=m.norm.eps)
                        q = m.query.float().view(-1, 2304).expand(*kn.shape[:-2], -1, -1)
                        al = F.softmax(torch.matmul(q, kn.transpose(-2, -1)) * (2304**-0.5), dim=-1)
                        depth_alpha[(idx, lp)].append(al.detach().cpu())
                    return orig_f(block_states, partial_block_states)
                return cf
            mod.forward = mk_ba(li, mod, mod.forward)

        # Force eager attention temporarily so output_attentions=True returns exact weights
        orig_impl = model.config._attn_implementation
        model.config._attn_implementation = "eager"
        tm.config._attn_implementation = "eager"
        try:
            for item in tok_passages[:8]:
                for li in probe_layers:
                    l_call[li] = 0
                for li in [12, 17]:
                    d_call[li] = 0
                ids = item["input_ids"].to(model.device)
                with torch.no_grad(), patch_text_model(model, spec=spec, trace=None, record_sublayer_dim=None, record_full_blocks=False):
                    _ = model(ids, output_attentions=True)
        finally:
            model.config._attn_implementation = orig_impl
            tm.config._attn_implementation = orig_impl
            for h in hooks:
                h.remove()
            for m, o in orig_bar:
                m.forward = o

        return seq_attn, depth_alpha

    clean_sa, clean_da = capture_depth_and_seq_attn(None)

    def compare_attn(mod_sa, mod_da):
        sa_tv_all, sa_ent_shift = [], []
        per_layer_tv = {}
        for li in probe_layers:
            tvs = []
            for lp in (1, 2):
                for c_a, m_a in zip(clean_sa[(li, lp)], mod_sa[(li, lp)]):
                    # Total Variation distance 0.5 * sum |p - q| per head & query token
                    tv = 0.5 * (c_a - m_a).abs().sum(dim=-1).mean().item()
                    tvs.append(tv)
                    sa_tv_all.append(tv)
                    ent_c = -(c_a.clamp(min=1e-9) * c_a.clamp(min=1e-9).log()).sum(dim=-1).mean().item()
                    ent_m = -(m_a.clamp(min=1e-9) * m_a.clamp(min=1e-9).log()).sum(dim=-1).mean().item()
                    sa_ent_shift.append(ent_m - ent_c)
            per_layer_tv[f"GF{li+1}"] = round(float(np.mean(tvs)), 4)

        da_tv_all = []
        for li in [12, 17]:
            for lp in (1, 2):
                for c_d, m_d in zip(clean_da[(li, lp)], mod_da[(li, lp)]):
                    da_tv_all.append(0.5 * (c_d - m_d).abs().sum(dim=-1).mean().item())

        return {
            "seq_attn_mean_TV": round(float(np.mean(sa_tv_all)), 4),
            "seq_attn_entropy_shift": round(float(np.mean(sa_ent_shift)), 4),
            "seq_attn_TV_by_layer": per_layer_tv,
            "depth_alpha_mean_TV": round(float(np.mean(da_tv_all)), 4),
        }

    attn_shift_results = {}
    for tag, spec in [
        ("zero_d2027", InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={0, 1}, op="zero", post_rms=True)),
        ("keys_only_flip", InterventionSpec(mode="crossloop_keys_only", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("stream_only_flip", InterventionSpec(mode="crossloop_stream_only", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("gate_only_flip", InterventionSpec(mode="crossloop_gate_only", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("full_flip", InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
    ]:
        msa, mda = capture_depth_and_seq_attn(spec)
        attn_shift_results[tag] = compare_attn(msa, mda)
        print(f"  13C {tag:18s}: {attn_shift_results[tag]}")

    payload = {
        "part_13a_goodfire_fig4_fig8_replay": fig4_8_results,
        "part_13b_goodfire_fig6_audit": {
            "intact_cos_gt_0.30": fig6_intact,
            "no_d2027_cos_gt_0.30": fig6_no2027,
            "no_top5_cos_gt_0.30": fig6_noTop5,
            "causal_ablate_L18_tagging_neurons_L1L2": fig6_ablate_L1L2,
            "causal_ablate_L18_tagging_neurons_all3": fig6_ablate_all3,
        },
        "part_13c_depth_and_seq_attention_shifts": attn_shift_results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {OUT_PATH} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
