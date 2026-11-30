"""Experiment 6:
- Part 6A: Find the Loop-Phase Clock (how does Loop 3 know it is Loop 3 and flip Layer 18 to -71.6?)
  via coordinate-wise Loop-2 vs Loop-1 separation + causal loop-clock patching (rewind L3->L2 and fast-forward L2->L3).
- Part 6B: Minimal Sufficient Routing Curve — sweep top-k routing coordinates in Keys-Only (zero & flip).
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import inkling_harness as ih
from inkling_harness import (
    ForwardTrace,
    evaluate_logits_metrics,
    load_inkling_model,
    patch_text_model,
    unweighted_rms_norm,
)
from prompts import EVAL_PASSAGES

OUT_DIR = Path("/homes/48/be/inkling_d2027_interp/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def run_loop_clock_experiment(model, encoded_passages, clean_logits_list):
    """Discover the loop-phase clock coordinates separating Loop 1's message from Loop 2's message,
    and causally patch top-k clock coordinates to rewind Loop 3 -> Loop 2 or fast-forward Loop 2 -> Loop 3!"""
    D = model.config.hidden_size
    print("\n=== Part 6A: Discovering the Loop-Phase Clock (Loop 1 vs Loop 2 messages) ===")

    # Record per-passage clean (v2_L0, v3_L0, v2_L1, v3_L1) RMS-normalized AND clean Layer 17 Loop 2 / Loop 3 writes
    clean_cache = []
    v2_l0_list, v3_l0_list, v2_l1_list, v3_l1_list = [], [], [], []
    clean_l17_w = {0: [], 1: [], 2: []}

    for item in encoded_passages:
        tr = ForwardTrace()
        with patch_text_model(model, spec=None, trace=tr, record_sublayer_dim=2027, record_full_blocks=True):
            _ = model(input_ids=item["input_ids"])
        v2_0 = tr.block_sums_rms["v2_L0"][0]  # (T, D)
        v3_0 = tr.block_sums_rms["v3_L0"][0]
        v2_1 = tr.block_sums_rms["v2_L1"][0]
        v3_1 = tr.block_sums_rms["v3_L1"][0]
        clean_cache.append({"v2_0": v2_0, "v3_0": v3_0, "v2_1": v2_1, "v3_1": v3_1})
        v2_l0_list.append(v2_0)
        v3_l0_list.append(v3_0)
        v2_l1_list.append(v2_1)
        v3_l1_list.append(v3_1)
        for t in (0, 1, 2):
            w = (tr.attn_out_d[(t, 17)][0] + tr.mlp_out_d[(t, 17)][0]).mean().item()
            clean_l17_w[t].append(w)

    V2_0 = torch.cat(v2_l0_list, dim=0).double()  # (N, D)
    V3_0 = torch.cat(v3_l0_list, dim=0).double()
    V2_1 = torch.cat(v2_l1_list, dim=0).double()
    V3_1 = torch.cat(v3_l1_list, dim=0).double()

    # Compute Cohen's d and mean diff for v3 (Loop 2 vs Loop 1) and v2 (Loop 2 vs Loop 1)
    diff_v3 = V3_1 - V3_0
    cohen_v3 = diff_v3.mean(0) / (diff_v3.std(0) + 1e-8)
    diff_v2 = V2_1 - V2_0
    cohen_v2 = diff_v2.mean(0) / (diff_v2.std(0) + 1e-8)
    # Combined loop-clock discriminability score: |mean_diff| and |cohen_d|
    # Use |mean_diff| in RMS-normed units AND |cohen_d|
    combined_abs_diff = diff_v3.mean(0).abs() + diff_v2.mean(0).abs()
    combined_cohen = cohen_v3.abs() + cohen_v2.abs()

    top15_diff_vals, top15_diff_idx = torch.topk(combined_abs_diff, 15)
    top15_coh_vals, top15_coh_idx = torch.topk(combined_cohen, 15)

    print(f"  Clean Layer 18 (layers.17) writes to d_2027: L1={np.mean(clean_l17_w[0]):+.1f}, L2={np.mean(clean_l17_w[1]):+.1f}, L3={np.mean(clean_l17_w[2]):+.1f}")
    print("  Top-15 Loop-Clock dims by |E[v3_L2 - v3_L1]| + |E[v2_L2 - v2_L1]|:")
    top15_diff_info = []
    for d in top15_diff_idx.tolist():
        info = {
            "dim": d,
            "v3_L1": round(V3_0[:, d].mean().item(), 2),
            "v3_L2": round(V3_1[:, d].mean().item(), 2),
            "v3_cohen": round(cohen_v3[d].item(), 2),
            "v2_L1": round(V2_0[:, d].mean().item(), 2),
            "v2_L2": round(V2_1[:, d].mean().item(), 2),
            "v2_cohen": round(cohen_v2[d].item(), 2),
        }
        top15_diff_info.append(info)
        print(
            f"    dim {d:4d}: v3: {info['v3_L1']:+6.2f} -> {info['v3_L2']:+6.2f} (d={info['v3_cohen']:+5.2f}) | "
            f"v2: {info['v2_L1']:+6.2f} -> {info['v2_L2']:+6.2f} (d={info['v2_cohen']:+5.2f})"
        )

    print("  Top-10 Loop-Clock dims by Cohen's |d| (most consistent across every token!):")
    top10_coh_info = []
    for d in top15_coh_idx[:10].tolist():
        info = {
            "dim": d,
            "v3_L1": round(V3_0[:, d].mean().item(), 2),
            "v3_L2": round(V3_1[:, d].mean().item(), 2),
            "v3_cohen": round(cohen_v3[d].item(), 2),
            "v2_cohen": round(cohen_v2[d].item(), 2),
        }
        top10_coh_info.append(info)
        print(f"    dim {d:4d}: v3 {info['v3_L1']:+6.2f}->{info['v3_L2']:+6.2f} (cohen v3={info['v3_cohen']:+5.2f}, v2={info['v2_cohen']:+5.2f})")

    # Causal Loop-Clock Patching!
    # Rank coordinates by |E[v3_L2 - v3_L1]| (also test ranking by Cohen's d!)
    ranked_by_diff = torch.argsort(combined_abs_diff, descending=True).tolist()
    ranked_by_cohen = torch.argsort(combined_cohen, descending=True).tolist()

    orig_msg_fn = ih._compute_message_with_intervention

    def run_clock_patch(direction: str, rank_list: list[int], k: int):
        """
        direction='rewind_L3_to_L2': into Loop 3 (source_loop_idx==1), replace top-k dims of (v2, v3) with Loop 1's clean (v2_0, v3_0).
        direction='ffwd_L2_to_L3': into Loop 2 (source_loop_idx==0), replace top-k dims of (v2, v3) with Loop 2's clean (v2_1, v3_1).
        """
        dims_k = rank_list[:k]
        tot_tok = 0
        w_dnll = 0.0
        w_kl = 0.0
        w_top1 = 0.0
        l17_w_l2 = []
        l17_w_l3 = []
        v3_l2_2027 = []
        v3_l3_2027 = []

        for p_idx, (item, c_log) in enumerate(zip(encoded_passages, clean_logits_list)):
            cc = clean_cache[p_idx]

            def custom_msg(message_input_module, prev_bs, prev_hs, lli, source_loop_idx, spec, saved_loop0_v3=None):
                dev = message_input_module.query.device
                v2 = prev_bs.to(dev).float()
                v3 = prev_hs.to(dev).float().unsqueeze(-2)
                raw = torch.cat([v2, v3], dim=-2)
                normed = unweighted_rms_norm(raw, eps=message_input_module.norm.eps)

                if direction == "rewind_L3_to_L2" and source_loop_idx == 1:
                    normed = normed.clone()
                    idx = torch.tensor(dims_k, device=dev)
                    normed[0, :, 0, idx] = cc["v2_0"].to(dev)[:, idx]
                    normed[0, :, 1, idx] = cc["v3_0"].to(dev)[:, idx]
                elif direction == "ffwd_L2_to_L3" and source_loop_idx == 0:
                    normed = normed.clone()
                    idx = torch.tensor(dims_k, device=dev)
                    normed[0, :, 0, idx] = cc["v2_1"].to(dev)[:, idx]
                    normed[0, :, 1, idx] = cc["v3_1"].to(dev)[:, idx]

                D_h = normed.shape[-1]
                q = message_input_module.query[lli].float().expand(*normed.shape[:-2], -1, -1)
                logits = torch.matmul(q, normed.transpose(-2, -1)) * (D_h**-0.5)
                beta = F.softmax(logits, dim=-1)
                return torch.matmul(beta, normed), beta[..., 1], logits[..., 1] - logits[..., 0], None

            ih._compute_message_with_intervention = custom_msg
            try:
                tr = ForwardTrace()
                with patch_text_model(model, spec=None, trace=tr, record_sublayer_dim=2027, record_full_blocks=True):
                    m_log = model(input_ids=item["input_ids"]).logits
            finally:
                ih._compute_message_with_intervention = orig_msg_fn

            m = evaluate_logits_metrics(c_log, m_log, item["input_ids"])
            n = m["n_tokens"]
            tot_tok += n
            w_dnll += m["delta_nll"] * n
            w_kl += m["kl"] * n
            w_top1 += m["top1_agree"] * n
            l17_w_l2.append((tr.attn_out_d[(1, 17)][0] + tr.mlp_out_d[(1, 17)][0]).mean().item())
            l17_w_l3.append((tr.attn_out_d[(2, 17)][0] + tr.mlp_out_d[(2, 17)][0]).mean().item())
            v3_l2_2027.append(tr.block_sums_rms["v3_L1"][0, :, 2027].mean().item())
            v3_l3_2027.append(tr.block_sums_rms["v3_L2"][0, :, 2027].mean().item())

        res = {
            "k": k,
            "delta_nll": round(w_dnll / tot_tok, 4),
            "kl": round(w_kl / tot_tok, 4),
            "top1": round(100.0 * w_top1 / tot_tok, 1),
            "l18_write_L2": round(float(np.mean(l17_w_l2)), 1),
            "l18_write_L3": round(float(np.mean(l17_w_l3)), 1),
            "v3_L2_d2027": round(float(np.mean(v3_l2_2027)), 2),
            "v3_L3_d2027": round(float(np.mean(v3_l3_2027)), 2),
        }
        print(
            f"  [{direction:16s} k={k:4d}] dNLL={res['delta_nll']:+.4f} KL={res['kl']:.4f} | "
            f"L18_w(L2/L3)={res['l18_write_L2']:+6.1f}/{res['l18_write_L3']:+6.1f} | "
            f"v3_2027(L2/L3)={res['v3_L2_d2027']:+6.2f}/{res['v3_L3_d2027']:+6.2f}",
            flush=True,
        )
        return res

    print("\n  --- Rewinding Loop 3 -> Loop 2 (patching top-k dims by |mean_diff| from L1 into L3's message) ---")
    rewind_diff = [run_clock_patch("rewind_L3_to_L2", ranked_by_diff, k) for k in (1, 5, 10, 25, 50, 100, 250, 2304)]

    print("\n  --- Rewinding Loop 3 -> Loop 2 (patching top-k dims by Cohen's |d|) ---")
    rewind_cohen = [run_clock_patch("rewind_L3_to_L2", ranked_by_cohen, k) for k in (5, 25, 100, 250)]

    print("\n  --- Fast-Forwarding Loop 2 -> Loop 3 (patching top-k dims by |mean_diff| from L2 into L2's message) ---")
    ffwd_diff = [run_clock_patch("ffwd_L2_to_L3", ranked_by_diff, k) for k in (5, 25, 100, 250, 2304)]

    return {
        "top15_by_mean_diff": top15_diff_info,
        "top10_by_cohen_d": top10_coh_info,
        "rewind_L3_by_diff": rewind_diff,
        "rewind_L3_by_cohen": rewind_cohen,
        "ffwd_L2_by_diff": ffwd_diff,
    }


@torch.no_grad()
def run_routing_redundancy_curve(model, encoded_passages, clean_logits_list):
    """Sweep top-k routing coordinates ranked by mean |u_s * (v_hat_3 - v_hat_2)| in Keys-Only (zero & flip)."""
    print("\n=== Part 6B: Minimal Sufficient Routing Curve (Keys-Only Top-k Sweep) ===")
    D = model.config.hidden_size
    msg_q = model.model.message_input.query.detach().float().cpu()  # (12, 4, D)

    # Compute global average |u_s * (v3 - v2)| across all 12 layers, 4 heads, and Loop 1->2 & 2->3
    delta_sum = torch.zeros(D, dtype=torch.float64)
    tot_t = 0
    for item in encoded_passages:
        tr = ForwardTrace()
        with patch_text_model(model, spec=None, trace=tr, record_sublayer_dim=None, record_full_blocks=True):
            _ = model(input_ids=item["input_ids"])
        d1 = (tr.block_sums_rms["v3_L0"][0] - tr.block_sums_rms["v2_L0"][0]).double().sum(0)
        d2 = (tr.block_sums_rms["v3_L1"][0] - tr.block_sums_rms["v2_L1"][0]).double().sum(0)
        delta_sum += d1 + d2
        tot_t += 2 * item["input_ids"].shape[1]
    mean_delta = delta_sum / tot_t  # (D,)
    # Average positive contribution across all 48 cross-loop readers (12 layers x 4 heads)
    contrib = (msg_q.double() * mean_delta[None, None, :] / math.sqrt(D)).mean(dim=(0, 1))  # (D,)
    # Sort descending by positive contribution to s3 - s2
    ranked_routing_dims = torch.argsort(contrib, descending=True).tolist()
    total_gap = contrib.sum().item()
    print(f"  Mean cross-loop gap across all 48 readers = {total_gap:+.3f}")
    print("  Top-15 global routing dims:", [(d, round(100 * contrib[d].item() / total_gap, 1)) for d in ranked_routing_dims[:15]])

    ks = [1, 5, 10, 25, 50, 100, 250, 500, 1000]
    curve = {"total_mean_gap": round(total_gap, 4), "top15_global_routing_dims": ranked_routing_dims[:15], "zero": [], "flip": []}

    for op_name, op_type, op_val in [("zero", "zero", 0.0), ("flip", "scale", -1.0)]:
        print(f"  --- Keys-Only {op_name.upper()} sweep (B3 post-RMSNorm) ---")
        for k in ks:
            dims_k = ranked_routing_dims[:k]
            gap_share_pct = round(100.0 * sum(contrib[d].item() for d in dims_k) / total_gap, 1)
            spec = ih.InterventionSpec(
                mode="crossloop_keys_only", dims=dims_k, source_loops={0, 1}, op=op_type, value=op_val, post_rms=True
            )
            tot_tok = 0
            w_dnll = 0.0
            w_kl = 0.0
            w_top1 = 0.0
            b2_s = 0.0
            b3_s = 0.0
            nt_all = 0
            for item, c_log in zip(encoded_passages, clean_logits_list):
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
                b3_s += tr.beta3[2][0].double().mean(dim=(-2, -1)).sum().item()
            r = {
                "k": k,
                "gap_share_pct": gap_share_pct,
                "delta_nll": round(w_dnll / tot_tok, 4),
                "kl": round(w_kl / tot_tok, 4),
                "top1": round(100.0 * w_top1 / tot_tok, 1),
                "b3_L2": round(b2_s / nt_all, 3),
                "b3_L3": round(b3_s / nt_all, 3),
            }
            curve[op_name].append(r)
            print(
                f"    k={k:4d} (gap_share={gap_share_pct:5.1f}%) | dNLL={r['delta_nll']:+.4f} | KL={r['kl']:.4f} | "
                f"Top1={r['top1']:5.1f}% | b3_L2={r['b3_L2']:.3f} b3_L3={r['b3_L3']:.3f}",
                flush=True,
            )
    return curve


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

    res_6a = run_loop_clock_experiment(model, encoded_passages, clean_logits_list)
    res_6b = run_routing_redundancy_curve(model, encoded_passages, clean_logits_list)

    out = {"part_6a_loop_clock": res_6a, "part_6b_routing_curve": res_6b}
    out_path = OUT_DIR / "exp6_loop_clock_and_routing_curve.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Exp 6 results to {out_path}")


if __name__ == "__main__":
    main()
