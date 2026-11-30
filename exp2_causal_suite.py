"""Experiment 2: Comprehensive Causal Ablation, Steering, Path-Patching, Loop-3 Cleanup, and Controls."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from inkling_harness import (
    ForwardTrace,
    InterventionSpec,
    evaluate_logits_metrics,
    load_inkling_model,
    patch_text_model,
)
from prompts import EVAL_PASSAGES

OUT_DIR = Path("/homes/48/be/inkling_d2027_interp/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def run_condition(
    model,
    encoded_passages: list[dict],
    clean_logits_list: list[torch.Tensor],
    spec: InterventionSpec | None,
    record_beta: bool = True,
) -> dict:
    """Evaluate a single intervention condition across all passages."""
    tot_tokens = 0
    weighted_nll_clean = 0.0
    weighted_nll_mod = 0.0
    weighted_kl = 0.0
    weighted_top1 = 0.0
    per_domain = {}

    beta3_l2_sum = torch.zeros(12, 4, dtype=torch.float64)
    beta3_l3_sum = torch.zeros(12, 4, dtype=torch.float64)
    coda_v3_alpha_sum = 0.0
    final_v3_alpha_sum = 0.0
    tot_all_tokens = 0

    for item, c_logits in zip(encoded_passages, clean_logits_list):
        ids = item["input_ids"]
        tr = ForwardTrace() if record_beta else None
        with patch_text_model(model, spec=spec, trace=tr, record_sublayer_dim=None, record_full_blocks=False):
            m_logits = model(input_ids=ids).logits

        m = evaluate_logits_metrics(c_logits, m_logits, ids)
        n = m["n_tokens"]
        tot_tokens += n
        weighted_nll_clean += m["nll_clean"] * n
        weighted_nll_mod += m["nll_mod"] * n
        weighted_kl += m["kl"] * n
        weighted_top1 += m["top1_agree"] * n

        dom = item["domain"]
        if dom not in per_domain:
            per_domain[dom] = {"n": 0, "delta_nll": 0.0, "kl": 0.0, "top1": 0.0}
        per_domain[dom]["n"] += n
        per_domain[dom]["delta_nll"] += m["delta_nll"] * n
        per_domain[dom]["kl"] += m["kl"] * n
        per_domain[dom]["top1"] += m["top1_agree"] * n

        if record_beta and tr is not None:
            nt = ids.shape[1]
            tot_all_tokens += nt
            beta3_l2_sum += tr.beta3[1][0].double().sum(dim=0)
            beta3_l3_sum += tr.beta3[2][0].double().sum(dim=0)
            # Coda attention weight on slot 3 (= v3^[3]) averaged over layers 18..23 attn_input
            c_v3 = sum(tr.coda_attn_alpha[li][0, :, 0, 3].double().sum().item() for li in range(18, 24)) / 6.0
            coda_v3_alpha_sum += c_v3
            final_v3_alpha_sum += tr.final_alpha[0, :, 0, 3].double().sum().item()

    dom_summary = {
        d: {
            "delta_nll": v["delta_nll"] / v["n"],
            "kl": v["kl"] / v["n"],
            "top1_agree": v["top1"] / v["n"],
        }
        for d, v in per_domain.items()
    }

    res = {
        "nll_clean": weighted_nll_clean / tot_tokens,
        "nll_mod": weighted_nll_mod / tot_tokens,
        "delta_nll": (weighted_nll_mod - weighted_nll_clean) / tot_tokens,
        "ppl_ratio": float(np.exp((weighted_nll_mod - weighted_nll_clean) / tot_tokens)),
        "kl": weighted_kl / tot_tokens,
        "top1_agree": weighted_top1 / tot_tokens,
        "per_domain": dom_summary,
    }
    if record_beta and tot_all_tokens > 0:
        b2 = beta3_l2_sum / tot_all_tokens
        b3 = beta3_l3_sum / tot_all_tokens
        res["beta3_loop2_mean"] = b2.mean().item()
        res["beta3_loop3_mean"] = b3.mean().item()
        res["beta3_loop2_L12_GF13"] = b2[6].tolist()  # Q, K, V, MLP at phys layer 12 (GF 13)
        res["beta3_loop3_L12_GF13"] = b3[6].tolist()
        res["beta3_loop2_all"] = b2.tolist()
        res["beta3_loop3_all"] = b3.tolist()
        res["coda_v3_alpha_mean"] = coda_v3_alpha_sum / tot_all_tokens
        res["final_v3_alpha_mean"] = final_v3_alpha_sum / tot_all_tokens
    return res


@torch.no_grad()
def main():
    # Load exp1 replication results to automatically get the true top outlier coordinates
    exp1_path = OUT_DIR / "exp1_replication.json"
    with open(exp1_path) as f:
        exp1 = json.load(f)

    # Top outlier dims from v3_L0 (Block 3 end of Loop 1) and top gap contributors at L12 (GF 13)
    top10_v3 = exp1["block_stats"]["v3_L0"]["top10_dims"]
    l12_q_top5 = exp1["crossloop"]["loop2"]["layer12_GF13"]["Q"]["top5_dims"]
    l12_v_top5 = exp1["crossloop"]["loop2"]["layer12_GF13"]["V"]["top5_dims"]
    # Union preserving order for top-5 gap dims
    gap_top5 = []
    for d in l12_q_top5 + l12_v_top5 + top10_v3:
        if d not in gap_top5:
            gap_top5.append(d)
        if len(gap_top5) == 5:
            break
    print(f"Top-10 v3_L0 outlier dims: {top10_v3}")
    print(f"Top-5 gap dims (L12/GF13): {gap_top5}")

    # Pick 5 random non-outlier dims (fixed seed)
    rng = np.random.default_rng(42)
    excluded = set(top10_v3) | set(gap_top5) | {2027}
    rand_dims = []
    while len(rand_dims) < 5:
        c = int(rng.integers(0, 2304))
        if c not in excluded and c not in rand_dims:
            rand_dims.append(c)
    print(f"Random control dims: {rand_dims}")

    t0 = time.time()
    model, tokenizer = load_inkling_model(device_map="auto")
    print(f"Model loaded in {time.time() - t0:.1f}s")

    encoded_passages = []
    for p in EVAL_PASSAGES:
        ids = tokenizer(p["text"], return_tensors="pt")["input_ids"].to(model.device)
        encoded_passages.append({"id": p["id"], "domain": p["domain"], "input_ids": ids})

    # Compute clean logits once
    print("Computing clean baseline logits...")
    clean_logits_list = []
    for item in encoded_passages:
        clean_logits_list.append(model(input_ids=item["input_ids"]).logits.detach())

    conditions: list[tuple[str, InterventionSpec | None]] = [
        ("baseline_clean", None),
        # --- Part A: Steering & Ablation Sweeps on d_2027 (Loops 1 & 2) ---
        ("A_postrms_scale_-2.0", InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={0, 1}, op="scale", value=-2.0)),
        ("A_postrms_scale_-1.0", InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0)),
        ("A_postrms_scale_-0.5", InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={0, 1}, op="scale", value=-0.5)),
        ("A_postrms_zero",       InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={0, 1}, op="zero")),
        ("A_postrms_scale_+0.5", InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={0, 1}, op="scale", value=0.5)),
        ("A_postrms_scale_+1.5", InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={0, 1}, op="scale", value=1.5)),
        ("A_postrms_scale_+2.0", InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={0, 1}, op="scale", value=2.0)),
        ("A_postrms_mean_ablate", InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={0, 1}, op="mean_ablate")),
        # Raw (pre-RMSNorm) sweep (includes RMSNorm denominator rescaling!)
        ("A_raw_scale_-2.0",     InterventionSpec(mode="block3_raw", dims=[2027], source_loops={0, 1}, op="scale", value=-2.0)),
        ("A_raw_scale_-1.0",     InterventionSpec(mode="block3_raw", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0)),
        ("A_raw_zero",           InterventionSpec(mode="block3_raw", dims=[2027], source_loops={0, 1}, op="zero")),
        ("A_raw_scale_+2.0",     InterventionSpec(mode="block3_raw", dims=[2027], source_loops={0, 1}, op="scale", value=2.0)),
        # Loop-specific breakdown
        ("A_postrms_zero_L1only", InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={0}, op="zero")),
        ("A_postrms_zero_L2only", InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={1}, op="zero")),
        ("A_postrms_flip_L1only", InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={0}, op="scale", value=-1.0)),
        ("A_postrms_flip_L2only", InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={1}, op="scale", value=-1.0)),
        # Direct Layer 17 (GF Layer 18) output ablation on Loops 1 & 2
        ("A_layer17_zero_L1L2",  InterventionSpec(mode="layer17_out", dims=[2027], source_loops={0, 1}, op="zero")),
        ("A_layer17_flip_L1L2",  InterventionSpec(mode="layer17_out", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0)),

        # --- Part B: Surgical Path-Patching (Keys/Routing vs Values vs Gate vs Stream vs RMSNorm) ---
        ("B_keys_only_postrms_zero",    InterventionSpec(mode="crossloop_keys_only", dims=[2027], source_loops={0, 1}, op="zero", post_rms=True)),
        ("B_keys_only_postrms_flip",    InterventionSpec(mode="crossloop_keys_only", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("B_keys_only_postrms_neg2",    InterventionSpec(mode="crossloop_keys_only", dims=[2027], source_loops={0, 1}, op="scale", value=-2.0, post_rms=True)),
        ("B_keys_only_raw_zero",        InterventionSpec(mode="crossloop_keys_only", dims=[2027], source_loops={0, 1}, op="zero", post_rms=False)),
        ("B_keys_only_raw_flip",        InterventionSpec(mode="crossloop_keys_only", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=False)),

        ("B_values_only_postrms_zero",  InterventionSpec(mode="crossloop_values_only", dims=[2027], source_loops={0, 1}, op="zero", post_rms=True)),
        ("B_values_only_postrms_flip",  InterventionSpec(mode="crossloop_values_only", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("B_values_only_postrms_neg2",  InterventionSpec(mode="crossloop_values_only", dims=[2027], source_loops={0, 1}, op="scale", value=-2.0, post_rms=True)),
        ("B_values_only_raw_zero",      InterventionSpec(mode="crossloop_values_only", dims=[2027], source_loops={0, 1}, op="zero", post_rms=False)),
        ("B_values_only_raw_flip",      InterventionSpec(mode="crossloop_values_only", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=False)),

        # Deeper split of values-only: message gate controller vs linear stream addition
        ("B_gate_only_postrms_zero",    InterventionSpec(mode="crossloop_gate_only", dims=[2027], source_loops={0, 1}, op="zero", post_rms=True)),
        ("B_gate_only_postrms_flip",    InterventionSpec(mode="crossloop_gate_only", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("B_stream_only_postrms_zero",  InterventionSpec(mode="crossloop_stream_only", dims=[2027], source_loops={0, 1}, op="zero", post_rms=True)),
        ("B_stream_only_postrms_flip",  InterventionSpec(mode="crossloop_stream_only", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),

        # Direct Beta Routing Overrides (Upper Bound on Routing Effect!)
        ("B_beta_force_0.0_all",        InterventionSpec(mode="crossloop_beta_override", source_loops={0, 1}, op="beta_set", value=0.0)),
        ("B_beta_force_0.5_all",        InterventionSpec(mode="crossloop_beta_override", source_loops={0, 1}, op="beta_set", value=0.5)),
        ("B_beta_force_1.0_all",        InterventionSpec(mode="crossloop_beta_override", source_loops={0, 1}, op="beta_set", value=1.0)),
        ("B_beta_swap_all",             InterventionSpec(mode="crossloop_beta_override", source_loops={0, 1}, op="beta_swap")),
        ("B_beta_force_0.0_L12only",    InterventionSpec(mode="crossloop_beta_override", source_loops={0, 1}, op="beta_set", value=0.0, target_loop_layers={6})),
        ("B_beta_force_0.0_B3only",     InterventionSpec(mode="crossloop_beta_override", source_loops={0, 1}, op="beta_set", value=0.0, target_loop_layers={6, 7, 8, 9, 10, 11})),
        ("B_beta_force_0.0_B2only",     InterventionSpec(mode="crossloop_beta_override", source_loops={0, 1}, op="beta_set", value=0.0, target_loop_layers={0, 1, 2, 3, 4, 5})),

        # Block 2 Injection (Tagging Block 2 with Block 3's d_2027!)
        ("B_b2_inject_postrms_full",    InterventionSpec(mode="block2_inject", dims=[2027], source_loops={0, 1}, post_rms=True)),
        ("B_b2_inject_postrms_keys",    InterventionSpec(mode="block2_inject_keys_only", dims=[2027], source_loops={0, 1}, post_rms=True)),
        ("B_b2_inject_postrms_vals",    InterventionSpec(mode="block2_inject_values_only", dims=[2027], source_loops={0, 1}, post_rms=True)),

        # --- Part C: Testing Goodfire's Loop 3 "Cleanup" Hypothesis ---
        ("C_L3_layer17_zero",           InterventionSpec(mode="layer17_out", dims=[2027], source_loops={2}, op="zero")),
        ("C_L3_layer17_flip",           InterventionSpec(mode="layer17_out", dims=[2027], source_loops={2}, op="scale", value=-1.0)),
        ("C_L3_coda_copyL1_raw",        InterventionSpec(mode="coda_v3_raw", dims=[2027], source_loops={2}, op="copy_from_loop0")),
        ("C_L3_coda_copyL1_postrms",    InterventionSpec(mode="coda_v3_post_rms", dims=[2027], source_loops={2}, op="copy_from_loop0", post_rms=True)),
        ("C_L3_coda_copyL1_keys",       InterventionSpec(mode="coda_keys_only", dims=[2027], source_loops={2}, op="copy_from_loop0", post_rms=True)),
        ("C_L3_coda_copyL1_vals",       InterventionSpec(mode="coda_values_only", dims=[2027], source_loops={2}, op="copy_from_loop0", post_rms=True)),
        ("C_L3_coda_zero_raw",          InterventionSpec(mode="coda_v3_raw", dims=[2027], source_loops={2}, op="zero")),
        ("C_L3_coda_zero_postrms",      InterventionSpec(mode="coda_v3_post_rms", dims=[2027], source_loops={2}, op="zero", post_rms=True)),
        ("C_L3_coda_set+32_postrms",    InterventionSpec(mode="coda_v3_post_rms", dims=[2027], source_loops={2}, op="set_const", value=32.4, post_rms=True)),
        ("C_L3_coda_set+32_keys",       InterventionSpec(mode="coda_keys_only", dims=[2027], source_loops={2}, op="set_const", value=32.4, post_rms=True)),
        ("C_L3_coda_set+32_vals",       InterventionSpec(mode="coda_values_only", dims=[2027], source_loops={2}, op="set_const", value=32.4, post_rms=True)),

        # --- Part D: Multi-Outlier & Random Controls ---
        ("D_top5_gap_postrms_zero",     InterventionSpec(mode="block3_post_rms", dims=gap_top5, source_loops={0, 1}, op="zero")),
        ("D_top5_gap_postrms_flip",     InterventionSpec(mode="block3_post_rms", dims=gap_top5, source_loops={0, 1}, op="scale", value=-1.0)),
        ("D_top5_gap_keys_zero",        InterventionSpec(mode="crossloop_keys_only", dims=gap_top5, source_loops={0, 1}, op="zero", post_rms=True)),
        ("D_top5_gap_keys_flip",        InterventionSpec(mode="crossloop_keys_only", dims=gap_top5, source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("D_top5_gap_vals_zero",        InterventionSpec(mode="crossloop_values_only", dims=gap_top5, source_loops={0, 1}, op="zero", post_rms=True)),
        ("D_top5_gap_vals_flip",        InterventionSpec(mode="crossloop_values_only", dims=gap_top5, source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("D_top5_gap_raw_zero",         InterventionSpec(mode="block3_raw", dims=gap_top5, source_loops={0, 1}, op="zero")),
        ("D_top10_v3_postrms_zero",     InterventionSpec(mode="block3_post_rms", dims=top10_v3, source_loops={0, 1}, op="zero")),
        ("D_top10_v3_keys_zero",        InterventionSpec(mode="crossloop_keys_only", dims=top10_v3, source_loops={0, 1}, op="zero", post_rms=True)),
        ("D_top10_v3_vals_zero",        InterventionSpec(mode="crossloop_values_only", dims=top10_v3, source_loops={0, 1}, op="zero", post_rms=True)),
        ("D_top10_v3_keys_flip",        InterventionSpec(mode="crossloop_keys_only", dims=top10_v3, source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("D_rand1_postrms_zero",        InterventionSpec(mode="block3_post_rms", dims=[rand_dims[0]], source_loops={0, 1}, op="zero")),
        ("D_rand5_postrms_zero",        InterventionSpec(mode="block3_post_rms", dims=rand_dims, source_loops={0, 1}, op="zero")),
        # Norm-matched random dim control: add +32.4 (or -32.4) to a random dim in post-rms v3!
        ("D_rand1_add+32_postrms",      InterventionSpec(mode="block3_post_rms", dims=[rand_dims[0]], source_loops={0, 1}, op="add", value=32.4)),
        ("D_rand1_add+32_keys",         InterventionSpec(mode="crossloop_keys_only", dims=[rand_dims[0]], source_loops={0, 1}, op="add", value=32.4, post_rms=True)),
        ("D_rand1_add+32_vals",         InterventionSpec(mode="crossloop_values_only", dims=[rand_dims[0]], source_loops={0, 1}, op="add", value=32.4, post_rms=True)),
    ]

    # Also test each of the other 4 dims in gap_top5 individually (post_rms zero & keys_only zero)
    for d in gap_top5:
        if d == 2027:
            continue
        conditions.append((f"D_single_d{d}_postrms_zero", InterventionSpec(mode="block3_post_rms", dims=[d], source_loops={0, 1}, op="zero")))
        conditions.append((f"D_single_d{d}_keys_zero", InterventionSpec(mode="crossloop_keys_only", dims=[d], source_loops={0, 1}, op="zero", post_rms=True)))
        conditions.append((f"D_single_d{d}_vals_zero", InterventionSpec(mode="crossloop_values_only", dims=[d], source_loops={0, 1}, op="zero", post_rms=True)))

    all_results = {
        "meta": {
            "top10_v3_dims": top10_v3,
            "top5_gap_dims": gap_top5,
            "rand_dims": rand_dims,
            "num_passages": len(encoded_passages),
        },
        "conditions": {},
    }

    print(f"\nRunning {len(conditions)} experimental conditions across {len(encoded_passages)} passages...")
    print(f"{'Condition':32s} | {'dNLL':>8s} | {'KL':>8s} | {'Top1%':>6s} | {'b3_L2':>6s} | {'b3_L3':>6s} | {'L12_Q_b3':>8s} | {'CodaV3':>6s}")
    print("-" * 105)

    for idx, (name, spec) in enumerate(conditions):
        t_c = time.time()
        res = run_condition(model, encoded_passages, clean_logits_list, spec, record_beta=True)
        all_results["conditions"][name] = res
        print(
            f"{name:32s} | {res['delta_nll']:+8.4f} | {res['kl']:8.4f} | {100*res['top1_agree']:5.1f}% | "
            f"{res['beta3_loop2_mean']:6.3f} | {res['beta3_loop3_mean']:6.3f} | "
            f"{res['beta3_loop2_L12_GF13'][0]:8.3f} | {res['coda_v3_alpha_mean']:6.3f}  ({time.time()-t_c:.1f}s)",
            flush=True,
        )

    out_path = OUT_DIR / "exp2_causal_suite.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved all causal results to {out_path}")


if __name__ == "__main__":
    main()
