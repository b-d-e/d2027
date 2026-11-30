"""Experiment 3: Qualitative & exact-match generation tests + weight-space inspection of D_2027."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from inkling_harness import InterventionSpec, load_inkling_model, patch_text_model
from prompts import GEN_PROMPTS

OUT_DIR = Path("/homes/48/be/inkling_d2027_interp/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def inspect_weights(model) -> dict:
    """Inspect how model weights interact with coordinate 2027 across message_input, message_gates, and coda."""
    text = model.model
    D = model.config.hidden_size
    info = {}

    # 1. message_input.query: (12, 4, D)
    mq = text.message_input.query.detach().float().cpu()
    head_names = ["Q", "K", "V", "MLP"]
    mq_stats = {}
    for lli in range(12):
        phys = 6 + lli
        mq_stats[f"L{phys}_GF{phys+1}"] = {}
        for hi, hn in enumerate(head_names):
            v = mq[lli, hi]
            val = v[2027].item()
            rank = int((v.abs() > abs(val)).sum().item()) + 1
            rms = v.square().mean().sqrt().item()
            mq_stats[f"L{phys}_GF{phys+1}"][hn] = {
                "u_2027": val,
                "abs_rank_out_of_2304": rank,
                "z_score_vs_rms": val / (rms + 1e-12),
            }
    info["message_input_query"] = mq_stats

    # 2. Message gate down_proj weights reading coordinate 2027 from hidden_states (idx 2027) vs message (idx D+2027)
    gate_read_stats = {}
    for lli in range(12):
        phys = 6 + lli
        layer = text.layers[phys]
        gate_read_stats[f"L{phys}_GF{phys+1}"] = {}
        for gname in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
            g = getattr(layer, gname)
            w = g.down_proj.weight.detach().float().cpu()  # (64, 2*D)
            w_x = w[:, :D]
            w_m = w[:, D:]
            col_norms_x = w_x.norm(dim=0)  # (D,)
            col_norms_m = w_m.norm(dim=0)  # (D,)
            nx = col_norms_x[2027].item()
            nm = col_norms_m[2027].item()
            rx = int((col_norms_x > nx).sum().item()) + 1
            rm = int((col_norms_m > nm).sum().item()) + 1
            # Also check output row norms of forget_gate_proj and message_gate_proj at row 2027
            fg = g.forget_gate_proj.weight.detach().float().cpu()  # (D, 64)
            mg = g.message_gate_proj.weight.detach().float().cpu()  # (D, 64)
            fg_norms = fg.norm(dim=1)
            mg_norms = mg.norm(dim=1)
            gate_read_stats[f"L{phys}_GF{phys+1}"][gname] = {
                "down_x_2027_norm": nx,
                "down_x_rank": rx,
                "down_x_ratio_to_median": nx / col_norms_x.median().item(),
                "down_m_2027_norm": nm,
                "down_m_rank": rm,
                "down_m_ratio_to_median": nm / col_norms_m.median().item(),
                "forget_row2027_ratio_to_med": fg_norms[2027].item() / fg_norms.median().item(),
                "gain_row2027_ratio_to_med": mg_norms[2027].item() / mg_norms.median().item(),
            }
    info["message_gates"] = gate_read_stats

    # 3. Coda (Block 4) depth-wise query ranks on d_2027
    coda_q = {}
    for li in range(18, 24):
        layer = text.layers[li]
        aq = layer.attention_input.query.detach().float().cpu().reshape(-1, D)
        mq_l = layer.mlp_input.query.detach().float().cpu().reshape(-1, D)
        a_ranks = [int((row.abs() > row[2027].abs()).sum().item()) + 1 for row in aq]
        m_ranks = [int((row.abs() > row[2027].abs()).sum().item()) + 1 for row in mq_l]
        coda_q[f"L{li}_GF{li+1}"] = {
            "attn_q_2027": aq[:, 2027].tolist(),
            "attn_q_rank": a_ranks,
            "mlp_q_2027": mq_l[:, 2027].tolist(),
            "mlp_q_rank": m_ranks,
        }
    fq = text.final_input.query.detach().float().cpu()
    coda_q["final_input"] = {
        "q_2027": fq[2027].item(),
        "q_rank": int((fq.abs() > fq[2027].abs()).sum().item()) + 1,
    }
    info["coda_queries"] = coda_q
    return info


@torch.no_grad()
def main():
    exp1_path = OUT_DIR / "exp1_replication.json"
    with open(exp1_path) as f:
        exp1 = json.load(f)
    top10_v3 = exp1["block_stats"]["v3_L0"]["top10_dims"]
    l12_q_top5 = exp1["crossloop"]["loop2"]["layer12_GF13"]["Q"]["top5_dims"]
    l12_v_top5 = exp1["crossloop"]["loop2"]["layer12_GF13"]["V"]["top5_dims"]
    gap_top5 = []
    for d in l12_q_top5 + l12_v_top5 + top10_v3:
        if d not in gap_top5:
            gap_top5.append(d)
        if len(gap_top5) == 5:
            break

    t0 = time.time()
    model, tokenizer = load_inkling_model(device_map="auto")
    print(f"Loaded in {time.time() - t0:.1f}s")

    print("Running weight-space inspection...")
    w_info = inspect_weights(model)
    with open(OUT_DIR / "exp3_weights.json", "w") as f:
        json.dump(w_info, f, indent=2)

    # Print quick weight summary
    print("\n=== Message Gate down_proj column norm rank for d_2027 (message half) ===")
    for k, v in w_info["message_gates"].items():
        s = " | ".join(
            f"{gn.split('_')[0]}: rank={d['down_m_rank']:4d} ({d['down_m_ratio_to_median']:.2f}x med)"
            for gn, d in v.items()
        )
        print(f"  {k:10s}: {s}")

    gen_conditions = [
        ("baseline_clean", None),
        ("d2027_postrms_zero", InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={0, 1}, op="zero")),
        ("d2027_postrms_flip", InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0)),
        ("d2027_raw_zero", InterventionSpec(mode="block3_raw", dims=[2027], source_loops={0, 1}, op="zero")),
        ("d2027_keys_only_zero", InterventionSpec(mode="crossloop_keys_only", dims=[2027], source_loops={0, 1}, op="zero", post_rms=True)),
        ("d2027_keys_only_flip", InterventionSpec(mode="crossloop_keys_only", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("d2027_values_only_zero", InterventionSpec(mode="crossloop_values_only", dims=[2027], source_loops={0, 1}, op="zero", post_rms=True)),
        ("d2027_values_only_flip", InterventionSpec(mode="crossloop_values_only", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("beta_force_0.0_all", InterventionSpec(mode="crossloop_beta_override", source_loops={0, 1}, op="beta_set", value=0.0)),
        ("L3_coda_copyL1_postrms", InterventionSpec(mode="coda_v3_post_rms", dims=[2027], source_loops={2}, op="copy_from_loop0", post_rms=True)),
        ("top5_gap_keys_flip", InterventionSpec(mode="crossloop_keys_only", dims=gap_top5, source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("top5_gap_postrms_zero", InterventionSpec(mode="block3_post_rms", dims=gap_top5, source_loops={0, 1}, op="zero")),
    ]

    gen_results = {}
    for p in GEN_PROMPTS:
        pid = p["id"]
        gen_results[pid] = {"prompt": p["prompt"], "expected": p["expected"], "outputs": {}}
        messages = [{"role": "user", "content": p["prompt"]}]
        try:
            enc = tokenizer.apply_chat_template(
                messages,
                reasoning_effort="none",
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
        except TypeError:
            enc = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
        input_ids = enc["input_ids"].to(model.device)
        in_len = input_ids.shape[1]
        print(f"\n=== Prompt: {pid} (in_len={in_len}, expected={p['expected']}) ===")
        for cname, spec in gen_conditions:
            with patch_text_model(model, spec=spec, trace=None, record_sublayer_dim=None, record_full_blocks=False):
                out_ids = model.generate(
                    input_ids=input_ids,
                    max_new_tokens=160,
                    do_sample=False,
                    use_cache=True,
                )
            gen_text = tokenizer.decode(out_ids[0][in_len:], skip_special_tokens=True).strip()
            hit = p["expected"].lower() in gen_text.lower()
            gen_results[pid]["outputs"][cname] = {"text": gen_text, "expected_hit": hit}
            short = gen_text.replace("\n", " ")[:120]
            print(f"  [{cname:24s}] hit={str(hit):5s} | {short}")

    with open(OUT_DIR / "exp3_generations.json", "w") as f:
        json.dump(gen_results, f, indent=2)
    print(f"\nSaved generation results to {OUT_DIR / 'exp3_generations.json'}")


if __name__ == "__main__":
    main()
