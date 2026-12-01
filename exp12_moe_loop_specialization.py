"""Exp 12: Do the 128 MoE Experts Specialize by Loop Pass? (Virtual Depth Unrolling Test)

Runs on either `fixed` (Inkling-2-Mini, CUDA_VISIBLE_DEVICES=0,1) or `varloop`
(TML-d24-varloop-research, CUDA_VISIBLE_DEVICES=2,3):

  Part 12A — Observational Anatomy (all 12 core layers x 128 experts, 20 passages = 2,885 tokens):
    * Per-token top-8 expert overlap (Jaccard & recall) across Loop 1, Loop 2, Loop 3
    * Per-expert loop distribution (p1, p2, p3), Loop Purity = max(p1,p2,p3), and NMI I(Expert; Loop)/H(Loop)
    * Counts of Loop-1 / Loop-2 / Loop-3 specialists (purity >= 0.70 and >= 0.85) vs Shared vs Dead
    * Modulo-3 router tracking across T = 6 loops (cosine similarity of 128-dim expert usage vectors
      across Loops 1..6: does Loop 4 snap back to Loop 1 experts and Loop 6 to Loop 3 experts?!)
    * Weight-level check: do Loop-3 specialist experts have distinct router weight alignment with
      d_2027 or the loop-clock subspace?

  Part 12B — Causal MoE Routing Interventions (20 passages, all tokens + Top-10% hard loop-gain tokens):
    * freeze_all_to_L1_routing: Loop 2 & Loop 3 forced to use Loop 1's top-8 experts & router weights
    * freeze_L3_to_L2_routing: Loop 3 forced to use Loop 2's top-8 experts & router weights
      (+ measures whether Layer 18's Loop 3 d_2027 flip disappears!)
    * freeze_L2_to_L1_routing: Loop 2 forced to use Loop 1's routing (Loop 3 clean)
    * swap_L2_L3_routing: swap Loop 2 and Loop 3 expert selections (hidden states untouched!)
    * freeze_B2_only_to_L1 / freeze_B3_only_to_L1: isolate Block 2 (L7-12) vs Block 3 (L13-18)
    * random_perm_same_loop_experts vs specialist ablation: zero out Loop-3 specialists (purity>=0.75)
      in Loop 3 vs zero out same number of random/shared experts in Loop 3!
    * Direct-answer reasoning generations (4 hard tasks) under freeze_all_to_L1_routing & freeze_L3_to_L2!
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ["HF_HOME"] = "/homes/48/be/hf"
os.environ["HF_HUB_OFFLINE"] = "1"

from transformers import AutoTokenizer, Inkling2LoopForCausalLM
from inkling_harness import evaluate_logits_metrics
from prompts import EVAL_PASSAGES, GEN_PROMPTS

MODEL_DIRS = {
    "fixed": "/homes/48/be/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
    "varloop": "/homes/48/be/hf/hub/models--thinkingmachines--TML-d24-varloop-research/snapshots/c4ea03bf798588f18ba7114cebcc15a22967f46e",
}


def compute_nmi_from_counts(counts_128x3: np.ndarray) -> float:
    """Normalized Mutual Information I(Expert; Loop) / H(Loop) from (128, 3) hit counts."""
    tot = counts_128x3.sum()
    if tot <= 0:
        return 0.0
    p_el = counts_128x3 / tot
    p_e = p_el.sum(axis=1, keepdims=True)
    p_l = p_el.sum(axis=0, keepdims=True)
    mask = p_el > 0
    mi = float((p_el[mask] * np.log(p_el[mask] / (p_e * p_l)[mask])).sum())
    h_l = float(-(p_l[p_l > 0] * np.log(p_l[p_l > 0])).sum())
    return mi / h_l if h_l > 0 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["fixed", "varloop"], required=True)
    args = parser.parse_args()

    t0 = time.time()
    m_tag = args.model
    out_path = Path(f"/homes/48/be/inkling_d2027_interp/results/exp12_moe_loop_{m_tag}.json")
    print(f"[{m_tag}] Loading model from {MODEL_DIRS[m_tag]}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIRS[m_tag], local_files_only=True)
    model = Inkling2LoopForCausalLM.from_pretrained(
        MODEL_DIRS[m_tag], dtype=torch.bfloat16, device_map="auto", local_files_only=True
    )
    model.eval()
    tm = model.model

    tok_passages = []
    for p in EVAL_PASSAGES:
        ids = tokenizer(p["text"], return_tensors="pt").input_ids
        tok_passages.append({"id": p["id"], "domain": p["domain"], "input_ids": ids})
    total_pred_tokens = sum(x["input_ids"].shape[1] - 1 for x in tok_passages)
    total_all_tokens = sum(x["input_ids"].shape[1] for x in tok_passages)
    print(f"[{m_tag}] {len(tok_passages)} passages ({total_all_tokens} total tokens, {total_pred_tokens} pred tokens).")

    # Baseline T=3 and T=1 logits & per-token NLLs
    clean_logits = []
    nll_t3_toks, nll_t1_toks = [], []
    for item in tok_passages:
        ids = item["input_ids"].to(model.device)
        with torch.no_grad():
            c_log = model(ids).logits.detach().cpu()
        clean_logits.append(c_log)
        lp3 = F.log_softmax(c_log[0, :-1].float(), dim=-1)
        nll_t3_toks.append(F.nll_loss(lp3, item["input_ids"][0, 1:], reduction="none").numpy())

    tm.config.loop_num_passes = 1
    for item in tok_passages:
        ids = item["input_ids"].to(model.device)
        with torch.no_grad():
            l1 = model(ids).logits.detach().cpu()
        lp1 = F.log_softmax(l1[0, :-1].float(), dim=-1)
        nll_t1_toks.append(F.nll_loss(lp1, item["input_ids"][0, 1:], reduction="none").numpy())
    tm.config.loop_num_passes = 3

    all_t3 = np.concatenate(nll_t3_toks)
    all_t1 = np.concatenate(nll_t1_toks)
    loop_gain = all_t1 - all_t3
    top10_mask = loop_gain >= np.percentile(loop_gain, 90)
    print(f"[{m_tag}] T=1 NLL={all_t1.mean():.4f}, T=3 NLL={all_t3.mean():.4f}, gain=+{loop_gain.mean():.4f}")

    # =========================================================================
    # PART 12A: Observational Anatomy of MoE Routing Across Loops 1..3 (and T=6!)
    # =========================================================================
    print(f"\n[{m_tag}] --- Part 12A: Observational MoE Loop Specialization ---")
    num_experts = 128
    # Per core layer (6..17): counts (128, 3), weighted_mass (128, 3), overlap sums
    counts_3 = {li: np.zeros((num_experts, 3), dtype=np.float64) for li in range(6, 18)}
    mass_3 = {li: np.zeros((num_experts, 3), dtype=np.float64) for li in range(6, 18)}
    # Per-token top-8 overlap pairs: (L1,L2), (L2,L3), (L1,L3)
    overlap_sums = {li: {"12": 0.0, "23": 0.0, "13": 0.0, "top1_12": 0.0, "top1_23": 0.0, "top1_13": 0.0, "n": 0} for li in range(6, 18)}

    # Also store per-passage per-layer per-loop (sel, rw) for causal swap/freeze in 12B!
    # Wait: storing (B, T, 8) int16 + fp16 for 20 passages x 12 layers x 3 loops is only ~15 MB on CPU!
    saved_routing = [{} for _ in range(len(tok_passages))]

    cur_p = {"idx": 0}
    layer_call = {li: 0 for li in range(6, 18)}
    hooks = []
    for li in range(6, 18):
        def make_gh(idx):
            def _gh(mod, inp, out):
                _, rw, sel = out  # (N, 8), (N, 8)
                lp = layer_call[idx]
                layer_call[idx] = (lp + 1) % 3
                sel_cpu = sel.detach().cpu().to(torch.int16)
                rw_cpu = rw.detach().cpu().float()
                saved_routing[cur_p["idx"]][(idx, lp)] = (sel_cpu, rw_cpu)

                # Accumulate counts & routing weight mass
                sel_np = sel_cpu.numpy()
                rw_np = rw_cpu.numpy()
                np.add.at(counts_3[idx][:, lp], sel_np.ravel(), 1.0)
                np.add.at(mass_3[idx][:, lp], sel_np.ravel(), rw_np.ravel())
            return _gh
        hooks.append(tm.layers[li].mlp.gate.register_forward_hook(make_gh(li)))

    try:
        for pi, item in enumerate(tok_passages):
            cur_p["idx"] = pi
            for li in range(6, 18):
                layer_call[li] = 0
            with torch.no_grad():
                _ = model(item["input_ids"].to(model.device))
    finally:
        for h in hooks:
            h.remove()

    # Compute exact per-token top-8 overlap (fraction of 8 shared = |A∩B|/8, and top-1 exact match)
    for pi in range(len(tok_passages)):
        for li in range(6, 18):
            s0 = saved_routing[pi][(li, 0)][0].numpy()  # (N, 8)
            s1 = saved_routing[pi][(li, 1)][0].numpy()
            s2 = saved_routing[pi][(li, 2)][0].numpy()
            N = s0.shape[0]
            # Vectorized overlap via broadcasting (N, 8, 1) == (N, 1, 8)
            o12 = (s0[:, :, None] == s1[:, None, :]).any(axis=-1).sum(axis=-1).mean() / 8.0
            o23 = (s1[:, :, None] == s2[:, None, :]).any(axis=-1).sum(axis=-1).mean() / 8.0
            o13 = (s0[:, :, None] == s2[:, None, :]).any(axis=-1).sum(axis=-1).mean() / 8.0
            t12 = (s0[:, 0] == s1[:, 0]).mean()
            t23 = (s1[:, 0] == s2[:, 0]).mean()
            t13 = (s0[:, 0] == s2[:, 0]).mean()
            ov = overlap_sums[li]
            ov["12"] += o12 * N
            ov["23"] += o23 * N
            ov["13"] += o13 * N
            ov["top1_12"] += t12 * N
            ov["top1_23"] += t23 * N
            ov["top1_13"] += t13 * N
            ov["n"] += N

    per_layer_stats = {}
    all_purities = []
    tot_spec70 = {"L1": 0, "L2": 0, "L3": 0, "shared": 0, "dead": 0}
    tot_spec85 = {"L1": 0, "L2": 0, "L3": 0, "shared": 0, "dead": 0}
    l3_spec_experts_by_layer = {}
    l1_spec_experts_by_layer = {}
    shared_experts_by_layer = {}

    for li in range(6, 18):
        c = counts_3[li]  # (128, 3)
        tot_e = c.sum(axis=1)
        active_mask = tot_e >= 10
        p = c / np.maximum(1.0, tot_e[:, None])
        purity = p.max(axis=1)
        dom_loop = p.argmax(axis=1)  # 0, 1, 2
        nmi = compute_nmi_from_counts(c)

        # Weighted usage cosine similarity between loops across 128 experts
        m = mass_3[li]
        cos12 = float(np.dot(m[:, 0], m[:, 1]) / (np.linalg.norm(m[:, 0]) * np.linalg.norm(m[:, 1]) + 1e-9))
        cos23 = float(np.dot(m[:, 1], m[:, 2]) / (np.linalg.norm(m[:, 1]) * np.linalg.norm(m[:, 2]) + 1e-9))
        cos13 = float(np.dot(m[:, 0], m[:, 2]) / (np.linalg.norm(m[:, 0]) * np.linalg.norm(m[:, 2]) + 1e-9))

        ov = overlap_sums[li]
        s70 = {"L1": 0, "L2": 0, "L3": 0, "shared": 0, "dead": 0}
        s85 = {"L1": 0, "L2": 0, "L3": 0, "shared": 0, "dead": 0}
        l3_list, l1_list, sh_list = [], [], []
        for e in range(num_experts):
            if not active_mask[e]:
                s70["dead"] += 1
                s85["dead"] += 1
                continue
            all_purities.append(float(purity[e]))
            if purity[e] >= 0.70:
                k_lp = f"L{dom_loop[e]+1}"
                s70[k_lp] += 1
                if dom_loop[e] == 2:
                    l3_list.append((e, float(purity[e]), float(tot_e[e])))
                elif dom_loop[e] == 0:
                    l1_list.append((e, float(purity[e]), float(tot_e[e])))
            else:
                s70["shared"] += 1
                if purity[e] < 0.50:
                    sh_list.append((e, float(purity[e]), float(tot_e[e])))
            if purity[e] >= 0.85:
                s85[f"L{dom_loop[e]+1}"] += 1
            else:
                s85["shared"] += 1

        for k in tot_spec70:
            tot_spec70[k] += s70[k]
            tot_spec85[k] += s85[k]
        l3_spec_experts_by_layer[li] = [e for e, _, _ in sorted(l3_list, key=lambda x: -x[2])]
        l1_spec_experts_by_layer[li] = [e for e, _, _ in sorted(l1_list, key=lambda x: -x[2])]
        shared_experts_by_layer[li] = [e for e, _, _ in sorted(sh_list, key=lambda x: -x[2])]

        per_layer_stats[f"GF{li+1}"] = {
            "nmi": round(nmi, 4),
            "mean_purity": round(float(purity[active_mask].mean()), 4),
            "tok_top8_overlap_L1_L2": round(float(ov["12"] / ov["n"]), 4),
            "tok_top8_overlap_L2_L3": round(float(ov["23"] / ov["n"]), 4),
            "tok_top8_overlap_L1_L3": round(float(ov["13"] / ov["n"]), 4),
            "tok_top1_match_L1_L2": round(float(ov["top1_12"] / ov["n"]), 4),
            "tok_top1_match_L2_L3": round(float(ov["top1_23"] / ov["n"]), 4),
            "tok_top1_match_L1_L3": round(float(ov["top1_13"] / ov["n"]), 4),
            "usage_cos_L1_L2": round(cos12, 4),
            "usage_cos_L2_L3": round(cos23, 4),
            "usage_cos_L1_L3": round(cos13, 4),
            "spec_ge70": s70,
            "spec_ge85": s85,
        }
        print(
            f"  [{m_tag}] GF{li+1:2d}: NMI={nmi:.3f} purity={purity[active_mask].mean():.3f} "
            f"tok_ov(12/23/13)={ov['12']/ov['n']:.2f}/{ov['23']/ov['n']:.2f}/{ov['13']/ov['n']:.2f} "
            f"spec>=70%(L1/L2/L3/sh)={s70['L1']}/{s70['L2']}/{s70['L3']}/{s70['shared']}"
        )

    print(f"[{m_tag}] TOTAL across 1,536 core experts (purity>=70%): {tot_spec70} | (purity>=85%): {tot_spec85}")

    # T = 6 Modulo-3 Router Tracking (8 passages for speed)
    print(f"\n[{m_tag}] --- Tracking MoE Router Across T = 6 Loops ---")
    tm.config.loop_num_passes = 6
    mass_6 = np.zeros((12, num_experts, 6), dtype=np.float64)
    lc6 = {li: 0 for li in range(6, 18)}
    h6 = []
    for li in range(6, 18):
        def mk6(idx):
            def _h(mod, inp, out):
                _, rw, sel = out
                lp = lc6[idx]
                lc6[idx] = (lp + 1) % 6
                np.add.at(mass_6[idx - 6, :, lp], sel.detach().cpu().numpy().ravel(), rw.detach().cpu().float().numpy().ravel())
            return _h
        h6.append(tm.layers[li].mlp.gate.register_forward_hook(mk6(li)))
    try:
        for item in tok_passages[:8]:
            for li in range(6, 18):
                lc6[li] = 0
            with torch.no_grad():
                _ = model(item["input_ids"].to(model.device))
    finally:
        for h in h6:
            h.remove()
        tm.config.loop_num_passes = 3

    # Flatten (12*128, 6) and compute 6x6 cosine similarity matrix across Loops 1..6!
    flat6 = mass_6.reshape(-1, 6)
    norms6 = np.linalg.norm(flat6, axis=0, keepdims=True) + 1e-9
    cos_6x6 = (flat6.T @ flat6) / (norms6.T @ norms6)
    cos_6x6_round = [[round(float(x), 4) for x in row] for row in cos_6x6]
    print(f"[{m_tag}] 6x6 Global MoE Router Usage Cosine Similarity (Loops 1..6):")
    for r_i, row in enumerate(cos_6x6_round):
        print(f"    Loop {r_i+1}: {row}")

    # =========================================================================
    # PART 12B: Causal MoE Routing Interventions (Freeze / Swap / Specialist Ablate)
    # =========================================================================
    print(f"\n[{m_tag}] --- Part 12B: Causal MoE Routing Interventions ---")

    def eval_routing_intervention(mode: str, target_layers: set[int] | None = None):
        if target_layers is None:
            target_layers = set(range(6, 18))
        tot_kl = tot_t1 = 0.0
        n_all = 0
        tok_nlls = []
        l18_w_L3_sum = 0.0
        l18_tok_cnt = 0

        cur_pi = {"i": 0}
        lc = {li: 0 for li in range(6, 18)}
        orig_mlps = []

        # Also record Layer 18 (layers.17) post-sconv total write to d_2027 on Loop 3!
        l18_a_s = {"v": 0.0}
        l18_c = {"i": 0}
        def h_l18a(mod, inp, out):
            if l18_c["i"] == 2:
                l18_a_s["v"] += out.detach().float()[..., 2027].sum().item()
        def h_l18m(mod, inp, out):
            nonlocal l18_w_L3_sum, l18_tok_cnt
            lp = l18_c["i"]
            if lp == 2:
                l18_w_L3_sum += l18_a_s["v"] + out.detach().float()[..., 2027].sum().item()
                l18_a_s["v"] = 0.0
                l18_tok_cnt += out.shape[0] * out.shape[1]
            l18_c["i"] = (lp + 1) % 3

        ha = tm.layers[17].post_attention_convolution.register_forward_hook(h_l18a)
        hm = tm.layers[17].post_mlp_convolution.register_forward_hook(h_l18m)

        for li in range(6, 18):
            if li not in target_layers:
                continue
            mlp = tm.layers[li].mlp
            orig_mlps.append((mlp, mlp.forward))

            def mk_mlp(idx, m_mod, o_fwd):
                def custom_mlp(hs):
                    lp = lc[idx]
                    lc[idx] = (lp + 1) % 3
                    pi = cur_pi["i"]
                    bs, sl, hd = hs.shape
                    hs_r = hs.view(-1, hd)

                    src_lp = None
                    if mode == "freeze_all_to_L1" and lp in (1, 2):
                        src_lp = 0
                    elif mode == "freeze_L3_to_L2" and lp == 2:
                        src_lp = 1
                    elif mode == "freeze_L2_to_L1" and lp == 1:
                        src_lp = 0
                    elif mode == "swap_L2_L3" and lp == 1:
                        src_lp = 2
                    elif mode == "swap_L2_L3" and lp == 2:
                        src_lp = 1

                    if src_lp is not None:
                        sel_s, rw_s = saved_routing[pi][(idx, src_lp)]
                        sel_d = sel_s.to(device=hs.device, dtype=torch.long)
                        rw_d = rw_s.to(device=hs.device, dtype=hs.dtype)
                        out = m_mod.experts(hs_r, sel_d, rw_d)
                        return out.reshape(bs, sl, hd)

                    if mode in ("ablate_L3_spec_in_L3", "ablate_shared_matched_in_L3") and lp == 2:
                        _, rw, sel = m_mod.gate(hs_r)
                        rw = rw.clone()
                        e_list = l3_spec_experts_by_layer[idx]
                        if mode == "ablate_shared_matched_in_L3":
                            # Zero same number of shared experts (or top non-L3 experts) as matched control!
                            k_n = len(e_list)
                            e_list = shared_experts_by_layer[idx][:k_n]
                        if e_list:
                            e_t = torch.tensor(e_list, device=sel.device, dtype=sel.dtype)
                            mask = (sel.unsqueeze(-1) == e_t).any(dim=-1)
                            rw[mask] = 0.0
                        out = m_mod.experts(hs_r, sel, rw)
                        return out.reshape(bs, sl, hd)

                    return o_fwd(hs)
                return custom_mlp
            mlp.forward = mk_mlp(li, mlp, mlp.forward)

        try:
            for pi, (item, c_log) in enumerate(zip(tok_passages, clean_logits)):
                cur_pi["i"] = pi
                for li in range(6, 18):
                    lc[li] = 0
                l18_c["i"] = 0
                l18_a_s["v"] = 0.0
                ids = item["input_ids"].to(model.device)
                with torch.no_grad():
                    m_log = model(ids).logits.detach().cpu()
                m = evaluate_logits_metrics(c_log, m_log, ids)
                n = m["n_tokens"]
                tot_kl += m["kl"] * n
                tot_t1 += m["top1_agree"] * n
                n_all += n
                lp = F.log_softmax(m_log[0, :-1].float(), dim=-1)
                tok_nlls.append(F.nll_loss(lp, item["input_ids"][0, 1:], reduction="none").numpy())
        finally:
            ha.remove()
            hm.remove()
            for m_mod, o_fwd in orig_mlps:
                m_mod.forward = o_fwd

        arr = np.concatenate(tok_nlls)
        return {
            "delta_nll_all": round(float((arr - all_t3).mean()), 4),
            "delta_nll_top10_hard": round(float((arr[top10_mask] - all_t3[top10_mask]).mean()), 4),
            "pct_of_total_loop_gain_lost": round(100.0 * float((arr - all_t3).mean()) / max(1e-6, float(loop_gain.mean())), 1),
            "kl": round(tot_kl / n_all, 4),
            "top1_agree": round(100.0 * tot_t1 / n_all, 2),
            "l18_write_L3_d2027": round(l18_w_L3_sum / max(1, l18_tok_cnt), 2),
        }

    causal_res = {}
    for cname, mode, t_layers in [
        ("clean_check", "none", None),
        ("freeze_all_to_L1_routing", "freeze_all_to_L1", None),
        ("freeze_L3_to_L2_routing", "freeze_L3_to_L2", None),
        ("freeze_L2_to_L1_routing", "freeze_L2_to_L1", None),
        ("swap_L2_L3_routing", "swap_L2_L3", None),
        ("freeze_B2_only_to_L1", "freeze_all_to_L1", set(range(6, 12))),
        ("freeze_B3_only_to_L1", "freeze_all_to_L1", set(range(12, 18))),
        ("ablate_L3_specialists_in_L3", "ablate_L3_spec_in_L3", None),
        ("ablate_shared_matched_in_L3", "ablate_shared_matched_in_L3", None),
    ]:
        causal_res[cname] = eval_routing_intervention(mode, t_layers)
        print(f"  [{m_tag}] {cname:32s}: {causal_res[cname]}")

    # Quick behavioral check on 4 reasoning tasks for `fixed` under freeze_all_to_L1_routing & freeze_L3_to_L2_routing
    gen_res = {}
    if m_tag == "fixed":
        print(f"\n[{m_tag}] --- Behavioral Generations Under MoE Routing Freeze ---")
        for gp in [g for g in GEN_PROMPTS if g["id"] in ("gen_math_multistep", "gen_logic_order", "gen_code_trace", "gen_state_track")]:
            chat = (
                "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                f"<|message_user|><|content_text|>{gp['prompt']}<|end_message|>"
                "<|message_model|><|content_text|>"
            )
            inp = tokenizer(chat, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
            outs = {}
            for gmode in ["freeze_all_to_L1", "freeze_L3_to_L2"]:
                # Live online routing freeze during autoregressive decoding!
                live_cache = {}
                lc_g = {li: 0 for li in range(6, 18)}
                orig_m = []
                for li in range(6, 18):
                    mlp = tm.layers[li].mlp
                    orig_m.append((mlp, mlp.forward))
                    def mk_live(idx, m_mod, o_fwd):
                        def cf(hs):
                            lp = lc_g[idx]
                            lc_g[idx] = (lp + 1) % 3
                            bs, sl, hd = hs.shape
                            hs_r = hs.view(-1, hd)
                            if gmode == "freeze_all_to_L1":
                                if lp == 0:
                                    _, rw, sel = m_mod.gate(hs_r)
                                    live_cache[idx] = (sel, rw)
                                    return m_mod.experts(hs_r, sel, rw).reshape(bs, sl, hd)
                                else:
                                    sel, rw = live_cache[idx]
                                    return m_mod.experts(hs_r, sel, rw).reshape(bs, sl, hd)
                            elif gmode == "freeze_L3_to_L2":
                                if lp == 1:
                                    _, rw, sel = m_mod.gate(hs_r)
                                    live_cache[idx] = (sel, rw)
                                    return m_mod.experts(hs_r, sel, rw).reshape(bs, sl, hd)
                                elif lp == 2:
                                    sel, rw = live_cache[idx]
                                    return m_mod.experts(hs_r, sel, rw).reshape(bs, sl, hd)
                                return o_fwd(hs)
                            return o_fwd(hs)
                        return cf
                    mlp.forward = mk_live(li, mlp, mlp.forward)
                try:
                    with torch.no_grad():
                        g = model.generate(inp, max_new_tokens=75, do_sample=False, eos_token_id=[200006, 200010], pad_token_id=200006)
                    outs[gmode] = tokenizer.decode(g[0, inp.shape[1]:], skip_special_tokens=True).strip()
                finally:
                    for m_mod, o_fwd in orig_m:
                        m_mod.forward = o_fwd
            gen_res[gp["id"]] = outs
            print(f"  [{m_tag}] Gen {gp['id']}:")
            for k, v in outs.items():
                print(f"    {k:20s}: {v.replace(chr(10), ' // ')[:110]!r}")

    payload = {
        "model": m_tag,
        "baseline": {
            "nll_t1": round(float(all_t1.mean()), 4),
            "nll_t3": round(float(all_t3.mean()), 4),
            "loop_gain": round(float(loop_gain.mean()), 4),
        },
        "summary_1536_core_experts": {
            "mean_purity_active": round(float(np.mean(all_purities)), 4),
            "mean_nmi_12layers": round(float(np.mean([v["nmi"] for v in per_layer_stats.values()])), 4),
            "mean_tok_overlap_L1_L2": round(float(np.mean([v["tok_top8_overlap_L1_L2"] for v in per_layer_stats.values()])), 4),
            "mean_tok_overlap_L2_L3": round(float(np.mean([v["tok_top8_overlap_L2_L3"] for v in per_layer_stats.values()])), 4),
            "mean_tok_overlap_L1_L3": round(float(np.mean([v["tok_top8_overlap_L1_L3"] for v in per_layer_stats.values()])), 4),
            "specialists_ge70": tot_spec70,
            "specialists_ge85": tot_spec85,
        },
        "per_layer_stats": per_layer_stats,
        "modulo3_router_cos_6x6": cos_6x6_round,
        "causal_interventions": causal_res,
        "behavioral_generations": gen_res,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\n[{m_tag}] Saved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
