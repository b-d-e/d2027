"""Phase 4 (Exp 10): Constructive Outlier-Removal Weight Surgery & T=4..6 Depth Unlock (CUDA_VISIBLE_DEVICES=0,1).

Part 10A — Constructive "bias=True" Weight-Folding Surgery & INT4/FP4 Quantization Test:
  - Permanently delete d_2027 (or all Top-10 outliers) from cross-loop messages (v2, v3)
  - Analytically fold their mean DC offset into an explicit `bias` vector on MessageGate.down_proj
    + closed-form RMSNorm shrinkage scalar c = E[RMS(m_stripped) / RMS(m_clean)] (ZERO retraining!)
  - Measure:
      1. Peak activation outlier reduction (max |v3_hat|, crest factor, kurtosis)
      2. bf16 NLL / KL / Top-1 across all 2,885 tokens (naive deletion vs analytical bias-folded surgery)
      3. Simulated 4-bit per-token symmetric activation quantization (INT4 [-7..7] & NVFP4 E2M1 grid)
         on cross-loop state vectors (v2, v3) BEFORE vs AFTER outlier-removal surgery!
      4. Free-form reasoning verification on multi-step math, logic, code, and state tracking.

Part 10B — Inference-Time Surgery to Unlock Out-of-Distribution Depth (T = 4, 5, 6):
  - Compare unmodified Inkling-2-Mini at T = 1..6 against 3 zero-training inference surgeries:
      1. clamp_d2027_loop2: hold (v2[2027], v3[2027]) at Loop 2's values for handoffs t >= 3
      2. anchor_clock_k250: shift top-250 loop-clock coords back to Loop 2's mean offset for t >= 3
      3. damped_jacobi_0.5: 0.5-damped state update on t >= 3 + d_2027 clamp
  - Measure NLL on all 2,865 tokens AND on the Top-10% hardest loop-gain tokens, plus generations!
"""

import copy
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

from inkling_harness import evaluate_logits_metrics, load_inkling_model, unweighted_rms_norm
from prompts import EVAL_PASSAGES, GEN_PROMPTS

OUT_PATH = Path("/homes/48/be/inkling_d2027_interp/results/exp10_outlier_surgery_and_T456.json")
TOP10_DIMS = [2027, 2230, 378, 924, 1943, 808, 758, 1896, 1206, 940]
GATE_NAMES = ["q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"]

# Exact positive representable values of FP4 (E2M1): 0, 0.5, 1, 1.5, 2, 3, 4, 6
FP4_GRID = torch.tensor([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def quantize_per_token_int4(x: torch.Tensor) -> torch.Tensor:
    """Per-token symmetric INT4 quantization (15 levels: -7..+7)."""
    amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = amax / 7.0
    q = torch.clamp(torch.round(x / scale), -7.0, 7.0)
    return q * scale


def quantize_per_token_fp4(x: torch.Tensor) -> torch.Tensor:
    """Per-token symmetric FP4 (E2M1, max=6.0) quantization."""
    amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = amax / 6.0
    x_norm = x / scale
    grid = FP4_GRID.to(device=x.device, dtype=x.dtype)
    # nearest neighbor on FP4_GRID
    diffs = (x_norm.unsqueeze(-1) - grid).abs()
    idx = diffs.argmin(dim=-1)
    return grid[idx] * scale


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

    # Clean T=3 and T=1 per-token NLLs (for Top-10% loop-gain token stratification in Part 10B)
    clean_logits = []
    nll_t3_toks, nll_t1_toks = [], []
    for item in tok_passages:
        ids = item["input_ids"].to(model.device)
        with torch.no_grad():
            c_log = model(ids).logits.detach().cpu()
        clean_logits.append(c_log)
        lp3 = F.log_softmax(c_log[0, :-1].float(), dim=-1)
        tgt = item["input_ids"][0, 1:]
        nll_t3_toks.append(F.nll_loss(lp3, tgt, reduction="none").numpy())

    text_model.config.loop_num_passes = 1
    for item in tok_passages:
        ids = item["input_ids"].to(model.device)
        with torch.no_grad():
            l1 = model(ids).logits.detach().cpu()
        lp1 = F.log_softmax(l1[0, :-1].float(), dim=-1)
        tgt = item["input_ids"][0, 1:]
        nll_t1_toks.append(F.nll_loss(lp1, tgt, reduction="none").numpy())
    text_model.config.loop_num_passes = 3

    all_t3 = np.concatenate(nll_t3_toks)
    all_t1 = np.concatenate(nll_t1_toks)
    loop_gain = all_t1 - all_t3
    q90 = np.percentile(loop_gain, 90)
    top10_mask = loop_gain >= q90
    print(f"Baseline T=3 NLL: {all_t3.mean():.4f}, T=1 NLL: {all_t1.mean():.4f}, Top-10% threshold: +{q90:.3f}")

    # =========================================================================
    # PART 10A: Constructive Outlier-Removal Weight Surgery & Quantization Test
    # =========================================================================
    print("\n--- Part 10A: Constructive Outlier-Removal Surgery & INT4/FP4 Quantization ---")

    # Step 1: Collect calibration statistics (mean m_hat[dims], RMS shrinkage ratios, and outlier stats)
    # Also collect Loop 1 vs Loop 2 normalized (v2, v3) means for Part 10B's clock-anchoring!
    cal_gate = {}
    v2_l0_sum = torch.zeros(2304)
    v3_l0_sum = torch.zeros(2304)
    v2_l1_sum = torch.zeros(2304)
    v3_l1_sum = torch.zeros(2304)
    v_cnt = 0
    outlier_stats_accum = {"clean_max_abs": [], "no2027_max_abs": [], "notop10_max_abs": [],
                           "clean_kurt": [], "no2027_kurt": [], "notop10_kurt": []}

    orig_fwd = text_model.forward

    def make_collect_gates():
        originals = []
        for li in range(6, 18):
            layer = text_model.layers[li]
            for gn in GATE_NAMES:
                mod = getattr(layer, gn)
                originals.append((mod, mod.forward))
                key = (li, gn)
                cal_gate[key] = {"m_hat_sum": torch.zeros(2304), "c_2027_sum": 0.0, "c_top10_sum": 0.0, "n": 0}

                def mk(k, m):
                    def fwd(hs, msg):
                        dev = m.down_proj.weight.device
                        hs_f = hs.to(dev).float()
                        msg_f = msg.to(dev).float()
                        m_hat = m.norm(msg_f)
                        # Compute RMS shrinkage ratio when dim 2027 or TOP10 are zeroed raw in msg_f
                        rms_clean = msg_f.square().mean(dim=-1).add(1e-6).sqrt()
                        msg_no1 = msg_f.clone()
                        msg_no1[..., 2027] = 0.0
                        rms_no1 = msg_no1.square().mean(dim=-1).add(1e-6).sqrt()
                        msg_no10 = msg_f.clone()
                        msg_no10.index_fill_(-1, torch.tensor(TOP10_DIMS, device=dev), 0.0)
                        rms_no10 = msg_no10.square().mean(dim=-1).add(1e-6).sqrt()

                        st = cal_gate[k]
                        st["m_hat_sum"] += m_hat.reshape(-1, 2304).sum(dim=0).cpu()
                        st["c_2027_sum"] += (rms_no1 / rms_clean).sum().item()
                        st["c_top10_sum"] += (rms_no10 / rms_clean).sum().item()
                        st["n"] += m_hat.shape[0] * m_hat.shape[1]

                        gate_in = torch.cat([m.norm(hs_f), m_hat], dim=-1)
                        z = m.down_proj(gate_in.to(m.down_proj.weight.dtype)).float()
                        fg = torch.tanh(m.forget_gate_proj(z))
                        mg = torch.tanh(m.message_gate_proj(z))
                        return (1.0 - fg) * hs_f + mg * msg_f
                    return fwd
                mod.forward = mk(key, mod)
        return originals

    # Also record v2/v3 Loop 1 & Loop 2 stats via message_input hook
    mi_orig = text_model.message_input.forward
    mi_call = {"step": 0}
    def mi_record(prev_bs, prev_hs, loop_layer_idx):
        nonlocal v2_l0_sum, v3_l0_sum, v2_l1_sum, v3_l1_sum, v_cnt
        if loop_layer_idx == 0:
            dev = text_model.message_input.query.device
            v2_raw = prev_bs.to(dev).float()[..., 0, :]
            v3_raw = prev_hs.to(dev).float()
            v2_n = unweighted_rms_norm(v2_raw)
            v3_n = unweighted_rms_norm(v3_raw)
            if mi_call["step"] == 0:
                v2_l0_sum += v2_n.reshape(-1, 2304).sum(dim=0).cpu()
                v3_l0_sum += v3_n.reshape(-1, 2304).sum(dim=0).cpu()
                v_cnt += v3_n.shape[0] * v3_n.shape[1]
                # Outlier peak & kurtosis stats on v3_L0
                outlier_stats_accum["clean_max_abs"].append(v3_n.abs().amax(dim=-1).mean().item())
                outlier_stats_accum["clean_kurt"].append((v3_n.pow(4).mean(dim=-1)).mean().item())
                v3_no1 = v3_raw.clone(); v3_no1[..., 2027] = 0.0
                v3_no1_n = unweighted_rms_norm(v3_no1)
                outlier_stats_accum["no2027_max_abs"].append(v3_no1_n.abs().amax(dim=-1).mean().item())
                outlier_stats_accum["no2027_kurt"].append((v3_no1_n.pow(4).mean(dim=-1)).mean().item())
                v3_no10 = v3_raw.clone(); v3_no10.index_fill_(-1, torch.tensor(TOP10_DIMS, device=dev), 0.0)
                v3_no10_n = unweighted_rms_norm(v3_no10)
                outlier_stats_accum["notop10_max_abs"].append(v3_no10_n.abs().amax(dim=-1).mean().item())
                outlier_stats_accum["notop10_kurt"].append((v3_no10_n.pow(4).mean(dim=-1)).mean().item())
                mi_call["step"] = 1
            else:
                v2_l1_sum += v2_n.reshape(-1, 2304).sum(dim=0).cpu()
                v3_l1_sum += v3_n.reshape(-1, 2304).sum(dim=0).cpu()
                mi_call["step"] = 0
        return mi_orig(prev_bs, prev_hs, loop_layer_idx)

    origs = make_collect_gates()
    text_model.message_input.forward = mi_record
    try:
        for item in tok_passages:
            mi_call["step"] = 0
            with torch.no_grad():
                _ = model(item["input_ids"].to(model.device))
    finally:
        text_model.message_input.forward = mi_orig
        for m, o in origs:
            m.forward = o

    v2_l0_mean = v2_l0_sum / v_cnt
    v3_l0_mean = v3_l0_sum / v_cnt
    v2_l1_mean = v2_l1_sum / v_cnt
    v3_l1_mean = v3_l1_sum / v_cnt

    outlier_reduction = {
        "clean_v3": {
            "mean_per_tok_max_abs_rms": round(float(np.mean(outlier_stats_accum["clean_max_abs"])), 2),
            "mean_kurtosis": round(float(np.mean(outlier_stats_accum["clean_kurt"])), 1),
        },
        "after_d2027_deleted": {
            "mean_per_tok_max_abs_rms": round(float(np.mean(outlier_stats_accum["no2027_max_abs"])), 2),
            "mean_kurtosis": round(float(np.mean(outlier_stats_accum["no2027_kurt"])), 1),
        },
        "after_top10_deleted": {
            "mean_per_tok_max_abs_rms": round(float(np.mean(outlier_stats_accum["notop10_max_abs"])), 2),
            "mean_kurtosis": round(float(np.mean(outlier_stats_accum["notop10_kurt"])), 1),
        },
    }
    print("Outlier geometry before vs after deletion:", outlier_reduction)

    # Precompute closed-form folded biases & RMS scales for (d_2027) and (Top-10)
    folded_params = {}
    for mode_name, dims, c_key in [("d2027", [2027], "c_2027_sum"), ("top10", TOP10_DIMS, "c_top10_sum")]:
        folded_params[mode_name] = {}
        for li in range(6, 18):
            layer = text_model.layers[li]
            for gn in GATE_NAMES:
                mod = getattr(layer, gn)
                st = cal_gate[(li, gn)]
                mh_mean = st["m_hat_sum"] / st["n"]  # (2304,)
                c_scale = st[c_key] / st["n"]        # scalar E[RMS_stripped / RMS_clean]
                wm = mod.down_proj.weight.detach().float().cpu()[:, 2304:]  # (64, 2304)
                idx = torch.tensor(dims, dtype=torch.long)
                b_fold = wm[:, idx] @ mh_mean[idx]   # (64,) exact folded DC bias!
                folded_params[mode_name][(li, gn)] = {"bias": b_fold, "c_scale": c_scale}

        # Also fold routing query bias s_bias = q[:, idx] @ (v3_mean[idx] - v2_mean[idx]) / sqrt(D) if desired!
        q_w = text_model.message_input.query.detach().float().cpu()  # (12, 4, 2304)
        idx = torch.tensor(dims, dtype=torch.long)
        # Average L0 and L1 normalized v2, v3 means for a single static routing bias per (layer, head)
        v2_avg = 0.5 * (v2_l0_mean + v2_l1_mean)
        v3_avg = 0.5 * (v3_l0_mean + v3_l1_mean)
        c_v2 = float((1.0 - (v2_avg[idx].square().sum() / 2304.0)).clamp(min=0.1).sqrt())
        c_v3 = float((1.0 - (v3_avg[idx].square().sum() / 2304.0)).clamp(min=0.1).sqrt())
        b2_q = (q_w[..., idx] @ v2_avg[idx]) * (2304**-0.5)  # (12, 4)
        b3_q = (q_w[..., idx] @ v3_avg[idx]) * (2304**-0.5)  # (12, 4)
        folded_params[mode_name]["routing"] = {"b2": b2_q, "b3": b3_q, "c_v2": c_v2, "c_v3": c_v3}

    @contextmanager
    def apply_surgery_and_quant(
        delete_mode: str | None,      # None, "d2027", "top10"
        fold_bias: bool,              # True = analytical bias=True fold, False = naive deletion
        quant_mode: str | None = None # None, "int4", "fp4" on cross-loop (v2, v3) states!
    ):
        mi = text_model.message_input
        orig_mi = mi.forward
        orig_gates = []

        dims = [] if delete_mode is None else ([2027] if delete_mode == "d2027" else TOP10_DIMS)

        def custom_mi(prev_bs, prev_hs, loop_layer_idx):
            dev = mi.query.device
            v2 = prev_bs.to(dev).float()                   # (B, T, 1, D)
            v3 = prev_hs.to(dev).float().unsqueeze(-2)     # (B, T, 1, D)
            stacked = torch.cat([v2, v3], dim=-2)          # (B, T, 2, D)

            # 1. Permanently delete outlier channels from raw cross-loop state (v2, v3) BEFORE quantization!
            if dims:
                idx = torch.tensor(dims, dtype=torch.long, device=dev)
                stacked = stacked.clone()
                stacked.index_fill_(-1, idx, 0.0)

            # 2. Optional 4-bit activation quantization of cross-loop state (v2, v3)!
            if quant_mode == "int4":
                stacked = quantize_per_token_int4(stacked)
            elif quant_mode == "fp4":
                stacked = quantize_per_token_fp4(stacked)

            normed = unweighted_rms_norm(stacked, eps=mi.norm.eps)
            q = mi.query[loop_layer_idx].float().expand(*normed.shape[:-2], -1, -1)
            scale = normed.shape[-1] ** -0.5

            if dims and fold_bias:
                rt = folded_params[delete_mode]["routing"]
                k_scaled = normed.clone()
                k_scaled[..., 0, :] *= rt["c_v2"]
                k_scaled[..., 1, :] *= rt["c_v3"]
                logits = torch.matmul(q, k_scaled.transpose(-2, -1)) * scale
                logits[..., 0] += rt["b2"][loop_layer_idx].to(dev)
                logits[..., 1] += rt["b3"][loop_layer_idx].to(dev)
                # Also rescale value norm back to clean non-outlier scale so stream gain*m isn't inflated
                v_scaled = k_scaled
            else:
                logits = torch.matmul(q, normed.transpose(-2, -1)) * scale
                v_scaled = normed

            beta = F.softmax(logits, dim=-1)
            return torch.matmul(beta, v_scaled).to(prev_hs.dtype)

        mi.forward = custom_mi

        if dims and fold_bias:
            for li in range(6, 18):
                layer = text_model.layers[li]
                for gn in GATE_NAMES:
                    mod = getattr(layer, gn)
                    orig_gates.append((mod, mod.forward))
                    fp = folded_params[delete_mode][(li, gn)]

                    def mk_g(m, bias_vec, c_sc):
                        def fwd_g(hs, msg):
                            dev = m.down_proj.weight.device
                            hs_f = hs.to(dev).float()
                            msg_f = msg.to(dev).float()
                            # msg_f already has outlier dims = 0! Rescale m_hat by c_sc and add folded bias_vec!
                            m_hat = m.norm(msg_f) * c_sc
                            gate_in = torch.cat([m.norm(hs_f), m_hat], dim=-1)
                            z = m.down_proj(gate_in.to(m.down_proj.weight.dtype)).float() + bias_vec.to(dev)
                            fg = torch.tanh(m.forget_gate_proj(z))
                            mg = torch.tanh(m.message_gate_proj(z))
                            return (1.0 - fg) * hs_f + mg * msg_f
                        return fwd_g
                    mod.forward = mk_g(mod, fp["bias"], fp["c_scale"])

        try:
            yield
        finally:
            mi.forward = orig_mi
            for m, o in orig_gates:
                m.forward = o

    def eval_10a(delete_mode, fold_bias, quant_mode):
        tot_m = 0.0
        tot_kl = 0.0
        tot_t1 = 0.0
        n_all = 0
        tok_nlls = []
        for item, c_log in zip(tok_passages, clean_logits):
            ids = item["input_ids"].to(model.device)
            with torch.no_grad(), apply_surgery_and_quant(delete_mode, fold_bias, quant_mode):
                m_log = model(ids).logits.detach().cpu()
            m = evaluate_logits_metrics(c_log, m_log, ids)
            n = m["n_tokens"]
            tot_m += m["nll_mod"] * n
            tot_kl += m["kl"] * n
            tot_t1 += m["top1_agree"] * n
            n_all += n
            lp = F.log_softmax(m_log[0, :-1].float(), dim=-1)
            tok_nlls.append(F.nll_loss(lp, item["input_ids"][0, 1:], reduction="none").numpy())
        arr = np.concatenate(tok_nlls)
        return {
            "nll": round(tot_m / n_all, 4),
            "delta_nll": round(float((arr - all_t3).mean()), 4),
            "top10_loop_gain_dnll": round(float((arr[top10_mask] - all_t3[top10_mask]).mean()), 4),
            "kl": round(tot_kl / n_all, 4),
            "top1_agree": round(100.0 * tot_t1 / n_all, 2),
        }

    surgery_results = {}
    configs_10a = [
        ("clean_bf16", None, False, None),
        ("clean_fp4_messages", None, False, "fp4"),
        ("clean_int4_messages", None, False, "int4"),
        ("naive_delete_d2027_bf16", "d2027", False, None),
        ("surgical_fold_d2027_bf16", "d2027", True, None),
        ("surgical_fold_d2027_fp4_messages", "d2027", True, "fp4"),
        ("surgical_fold_d2027_int4_messages", "d2027", True, "int4"),
        ("naive_delete_top10_bf16", "top10", False, None),
        ("surgical_fold_top10_bf16", "top10", True, None),
        ("surgical_fold_top10_fp4_messages", "top10", True, "fp4"),
        ("surgical_fold_top10_int4_messages", "top10", True, "int4"),
    ]
    for cname, dm, fb, qm in configs_10a:
        surgery_results[cname] = eval_10a(dm, fb, qm)
        print(f"  10A {cname:36s}: {surgery_results[cname]}")

    # Behavioral generation check on surgical_fold_top10_bf16 & surgical_fold_top10_fp4 vs clean_fp4!
    surgery_gens = {}
    for gp in [g for g in GEN_PROMPTS if g["id"] in ("gen_math_multistep", "gen_logic_order", "gen_code_trace", "gen_state_track")]:
        chat = (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            f"<|message_user|><|content_text|>{gp['prompt']}<|end_message|>"
            "<|message_model|><|content_text|>"
        )
        inp = tokenizer(chat, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        outs = {}
        for tag, dm, fb, qm in [
            ("clean_fp4_messages", None, False, "fp4"),
            ("naive_delete_top10_bf16", "top10", False, None),
            ("surgical_fold_top10_bf16", "top10", True, None),
            ("surgical_fold_top10_fp4_messages", "top10", True, "fp4"),
        ]:
            with torch.no_grad(), apply_surgery_and_quant(dm, fb, qm):
                g = model.generate(inp, max_new_tokens=65, do_sample=False, eos_token_id=[200006, 200010], pad_token_id=200006)
            outs[tag] = tokenizer.decode(g[0, inp.shape[1]:], skip_special_tokens=True).strip()
        surgery_gens[gp["id"]] = outs
        print(f"  10A Gen [{gp['id']}]:")
        for k, v in outs.items():
            print(f"    {k:34s}: {v[:95]!r}")

    # =========================================================================
    # PART 10B: Inference-Time Surgery to Unlock T = 4, 5, 6 Depth Generalization
    # =========================================================================
    print("\n--- Part 10B: Unlocking T = 4, 5, 6 Depth Generalization ---")
    # Compute Top-250 loop-clock dims from |v3_l1_mean - v3_l0_mean| + |v2_l1_mean - v2_l0_mean|
    clock_score = (v3_l1_mean - v3_l0_mean).abs() + (v2_l1_mean - v2_l0_mean).abs()
    clock_k250 = torch.topk(clock_score, 250).indices

    def eval_var_depth(num_passes: int, mode: str):
        """Run T = num_passes with optional stabilization on inter-loop handoffs t >= 3 (loop_idx >= 3)."""
        tot_nll = 0.0
        n_all = 0
        tok_nlls = []
        b3_last_list = []

        def custom_fwd(
            input_ids=None, attention_mask=None, position_ids=None, cache=None,
            inputs_embeds=None, use_cache=None, **kwargs
        ):
            if "past_key_values" in kwargs and cache is None:
                cache = kwargs.pop("past_key_values")
            if inputs_embeds is None:
                inputs_embeds = text_model.embed_tokens(input_ids)
            if use_cache and cache is None:
                cache = DynamicCache(config=text_model.config)
            if position_ids is None:
                past = cache.get_seq_length() if cache is not None else 0
                position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past).unsqueeze(0)
            if not isinstance(causal_mask_mapping := attention_mask, dict):
                mkw = {"config": text_model.config, "inputs_embeds": inputs_embeds, "attention_mask": attention_mask, "cache": cache, "position_ids": position_ids}
                causal_mask_mapping = {
                    "full_attention": create_causal_mask(**mkw),
                    "sliding_attention": create_sliding_window_causal_mask(**mkw),
                    "linear_attention": create_recurrent_attention_mask(**mkw),
                }
            rel_map = {
                "full_attention": get_relative_distance(inputs_embeds, cache, is_sliding=False),
                "sliding_attention": get_relative_distance(inputs_embeds, cache, is_sliding=True),
            }
            ls, le = text_model.config.loop_layer_index_start, text_model.config.loop_layer_index_end
            n_ll = le - ls
            if cache is not None and len(cache.layers) == text_model.config.num_hidden_layers:
                loop_cl = cache.layers[ls:le]
                cache.layers += [copy.deepcopy(layer) for layer in loop_cl * (num_passes - 1)]

            hs = inputs_embeds
            bs = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
            for dl in text_model.layers[:ls]:
                nhs = dl(hs, bs, attention_mask=causal_mask_mapping[dl.attention_type], relative_distance=rel_map[dl.attention_type], conv_mask=causal_mask_mapping["linear_attention"], cache=cache, position_ids=position_ids, **kwargs)
                if dl.is_block_boundary:
                    bs = torch.cat([bs.to(hs.device), hs.unsqueeze(-2)], dim=-2)
                hs = nhs
            pre_hs, pre_bs = hs, bs
            n_pre = pre_bs.shape[-2]

            # Loop 1 (loop_idx = 0)
            for dl in text_model.layers[ls:le]:
                nhs = dl(hs, bs, attention_mask=causal_mask_mapping[dl.attention_type], relative_distance=rel_map[dl.attention_type], conv_mask=causal_mask_mapping["linear_attention"], cache=cache, position_ids=position_ids, **kwargs)
                if dl.is_block_boundary:
                    bs = torch.cat([bs.to(hs.device), hs.unsqueeze(-2)], dim=-2)
                hs = nhs

            saved_l1_v2 = None
            saved_l1_v3 = None

            for loop_idx in range(1, num_passes):
                prev_bs_loop = bs[..., n_pre + 1 :, :]  # (B, T, 1, D)
                prev_hs_loop = hs                        # (B, T, D)

                if loop_idx == 2:
                    # Save Loop 2's output (which cleanly feeds Loop 3 in standard T=3!)
                    saved_l1_v2 = prev_bs_loop.clone()
                    saved_l1_v3 = prev_hs_loop.clone()

                if loop_idx >= 3 and mode != "unmodified":
                    # Intervene on the inter-loop message source for OOD loops 4, 5, 6!
                    if mode == "clamp_d2027_loop2":
                        prev_bs_loop = prev_bs_loop.clone()
                        prev_hs_loop = prev_hs_loop.clone()
                        prev_bs_loop[..., 2027] = saved_l1_v2.to(prev_bs_loop.device)[..., 2027]
                        prev_hs_loop[..., 2027] = saved_l1_v3.to(prev_hs_loop.device)[..., 2027]
                    elif mode == "anchor_clock_k250":
                        prev_bs_loop = prev_bs_loop.clone()
                        prev_hs_loop = prev_hs_loop.clone()
                        idx_b = clock_k250.to(prev_bs_loop.device)
                        idx_h = clock_k250.to(prev_hs_loop.device)
                        prev_bs_loop[..., idx_b] = saved_l1_v2.to(prev_bs_loop.device)[..., idx_b]
                        prev_hs_loop[..., idx_h] = saved_l1_v3.to(prev_hs_loop.device)[..., idx_h]
                    elif mode == "damped_jacobi_0.5":
                        prev_bs_loop = (0.5 * saved_l1_v2.to(prev_bs_loop.device) + 0.5 * prev_bs_loop).to(prev_bs_loop.dtype)
                        prev_hs_loop = (0.5 * saved_l1_v3.to(prev_hs_loop.device) + 0.5 * prev_hs_loop).to(prev_hs_loop.dtype)
                        prev_bs_loop[..., 2027] = saved_l1_v2.to(prev_bs_loop.device)[..., 2027]
                        prev_hs_loop[..., 2027] = saved_l1_v3.to(prev_hs_loop.device)[..., 2027]

                hs, bs = pre_hs, pre_bs
                coff = text_model.config.num_hidden_layers + (loop_idx - 1) * n_ll - ls
                for lli, dl in enumerate(text_model.layers[ls:le]):
                    # Record L13 Q beta3 on the last loop
                    if loop_idx == num_passes - 1 and lli == 6 and cache is None:
                        dev_m = text_model.message_input.query.device
                        st_m = unweighted_rms_norm(torch.cat([prev_bs_loop.to(dev_m).float(), prev_hs_loop.to(dev_m).float().unsqueeze(-2)], dim=-2))
                        qm = text_model.message_input.query[6, 0].float()
                        lg = torch.matmul(st_m, qm) * (2304**-0.5)
                        b3_last_list.append(F.softmax(lg, dim=-1)[..., 1].mean().item())

                    msgs = text_model.message_input(prev_bs_loop, prev_hs_loop, lli)
                    nhs = dl(hs, bs, msgs.to(hs.device), attention_mask=causal_mask_mapping[dl.attention_type], relative_distance=rel_map[dl.attention_type], conv_mask=causal_mask_mapping["linear_attention"], cache=cache, cache_offset=coff, position_ids=position_ids, **kwargs)
                    if dl.is_block_boundary:
                        bs = torch.cat([bs.to(hs.device), hs.unsqueeze(-2)], dim=-2)
                    hs = nhs

                if loop_idx >= 3 and mode == "damped_jacobi_0.5":
                    # Update moving reference smoothly
                    saved_l1_v2 = prev_bs_loop.clone()
                    saved_l1_v3 = prev_hs_loop.clone()

            # Coda (Block 4)
            for dl in text_model.layers[le:]:
                nhs = dl(hs, bs, attention_mask=causal_mask_mapping[dl.attention_type], relative_distance=rel_map[dl.attention_type], conv_mask=causal_mask_mapping["linear_attention"], cache=cache, position_ids=position_ids, **kwargs)
                if dl.is_block_boundary:
                    bs = torch.cat([bs.to(hs.device), hs.unsqueeze(-2)], dim=-2)
                hs = nhs
            hs = text_model.final_input(bs, hs)[0]
            hs = text_model.norm(hs).to(inputs_embeds.dtype)
            return MoeModelOutputWithPast(last_hidden_state=hs, cache=cache)

        text_model.forward = custom_fwd
        try:
            for item in tok_passages:
                ids = item["input_ids"].to(model.device)
                with torch.no_grad():
                    m_log = model(ids).logits.detach().cpu()
                lp = F.log_softmax(m_log[0, :-1].float(), dim=-1)
                nlls = F.nll_loss(lp, item["input_ids"][0, 1:], reduction="none").numpy()
                tok_nlls.append(nlls)
                tot_nll += float(nlls.sum())
                n_all += len(nlls)
        finally:
            text_model.forward = orig_fwd

        arr = np.concatenate(tok_nlls)
        return {
            "nll_all": round(tot_nll / n_all, 4),
            "nll_top10_hard": round(float(arr[top10_mask].mean()), 4),
            "l13_q_beta3_last_loop": round(float(np.mean(b3_last_list)), 4) if b3_last_list else None,
        }

    depth_results = {"T1_baseline": {"nll_all": round(float(all_t1.mean()), 4), "nll_top10_hard": round(float(all_t1[top10_mask].mean()), 4)},
                     "T2_baseline": eval_var_depth(2, "unmodified"),
                     "T3_baseline": eval_var_depth(3, "unmodified")}
    print("  T=1..3 baselines:", depth_results)

    for m_name in ["unmodified", "clamp_d2027_loop2", "anchor_clock_k250", "damped_jacobi_0.5"]:
        depth_results[m_name] = {}
        T_list = [4, 5, 6, 7, 8, 9] if m_name == "unmodified" else [4, 5, 6]
        for T in T_list:
            depth_results[m_name][f"T={T}"] = eval_var_depth(T, m_name)
            print(f"  10B {m_name:20s} T={T}: {depth_results[m_name][f'T={T}']}")

    # Test Cycle-1 (T=3) + Cycle-2 (T=6) multi-cycle logit/state ensembling (does T=3+T=6 beat T=3 alone?!)
    logits_t6 = []
    orig_p = text_model.config.loop_num_passes
    text_model.config.loop_num_passes = 6
    try:
        for item in tok_passages:
            with torch.no_grad():
                logits_t6.append(model(item["input_ids"].to(model.device)).logits.detach().cpu())
    finally:
        text_model.config.loop_num_passes = orig_p

    cycle_ensemble = {}
    for w6 in [0.1, 0.2, 0.3, 0.5]:
        tok_nlls = []
        for item, l3, l6 in zip(tok_passages, clean_logits, logits_t6):
            p3 = F.softmax(l3[0, :-1].float(), dim=-1)
            p6 = F.softmax(l6[0, :-1].float(), dim=-1)
            lp_mix = ((1.0 - w6) * p3 + w6 * p6).clamp(min=1e-12).log()
            tok_nlls.append(F.nll_loss(lp_mix, item["input_ids"][0, 1:], reduction="none").numpy())
        arr = np.concatenate(tok_nlls)
        cycle_ensemble[f"w_T6={w6}"] = {
            "nll_all": round(float(arr.mean()), 4),
            "delta_vs_T3_all": round(float((arr - all_t3).mean()), 4),
            "nll_top10_hard": round(float(arr[top10_mask].mean()), 4),
            "delta_vs_T3_top10_hard": round(float((arr[top10_mask] - all_t3[top10_mask]).mean()), 4),
        }
        print(f"  10B Cycle1(T=3)+Cycle2(T=6) w6={w6}: {cycle_ensemble[f'w_T6={w6}']}")
    depth_results["cycle_T3_T6_ensemble"] = cycle_ensemble

    results = {
        "part_10a_outlier_surgery": {
            "outlier_geometry": outlier_reduction,
            "eval_20_passages": surgery_results,
            "generations_4_tasks": surgery_gens,
        },
        "part_10b_T456_unlock": depth_results,
    }
    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {OUT_PATH} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
