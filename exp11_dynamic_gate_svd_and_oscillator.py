"""Phase 4 (Exp 11): Dynamic MessageGate SVD Subspace, Upstream Oscillator & Per-Loop Readout (CUDA_VISIBLE_DEVICES=2,3).

Part 11A — SVD / Rank-r Discovery of the Dynamic Reasoning Subspace in MessageGate:
  - Decompose every MessageGate's bottleneck z = z_mean + (z - z_mean) in R^64 across 2,885 tokens
  - Project (z - z_mean) onto its top-r PCA/SVD directions for r in [0, 1, 2, 4, 8, 16, 32, 64]
  - Measure NLL/KL on all tokens + Top-10% hardest loop-gain tokens
  - Find the EXACT minimal dynamic rank r* that fixes the broken r=0 free-form generations
    (gen_math_multistep: $34.20 -> $33.30; gen_state_track: A=13,B=2,C=13 -> A=11,B=4,C=8)!
  - Inspect top tokens firing PC1 & PC2 at Layer 13 MLP MessageGate.

Part 11B — Upstream Negative-Feedback Oscillator Proof (+22.5 -> +11.2 -> -9.6):
  - Scale the cross-loop message entering Loop 2 by lambda in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
  - Record Layer 18's pre-sconv (attn + MoE) and post-sconv writes to d_2027!
  - Tests whether stronger cross-loop input monotonically pushes Layer 18's d_2027 write downward
    from +109 -> +75 -> negative (proving a continuous negative-feedback saturation curve!).

Part 11C — Latent Multi-Hop Readout Across T = 1, 2, 3 (Inkling-2-Mini vs TML-d24-varloop-research):
  - Run the 6 reasoning/code/math/state-tracking generations at T=1, T=2, and T=3 on BOTH models
    to watch step-by-step algorithmic emergence across loops vs Varloop's T=1 front-loading!
"""

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ["HF_HOME"] = "/homes/48/be/hf"
os.environ["HF_HUB_OFFLINE"] = "1"

from transformers import AutoTokenizer, Inkling2LoopForCausalLM
from inkling_harness import evaluate_logits_metrics, load_inkling_model
from prompts import EVAL_PASSAGES, GEN_PROMPTS

VARLOOP_DIR = "/homes/48/be/hf/hub/models--thinkingmachines--TML-d24-varloop-research/snapshots/c4ea03bf798588f18ba7114cebcc15a22967f46e"
OUT_PATH = Path("/homes/48/be/inkling_d2027_interp/results/exp11_dynamic_svd_and_oscillator.json")
GATE_NAMES = ["q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"]


@contextmanager
def patch_gates(text_model, fn_factory):
    originals = []
    for li in range(6, 18):
        layer = text_model.layers[li]
        for gn in GATE_NAMES:
            mod = getattr(layer, gn)
            originals.append((mod, mod.forward))
            mod.forward = fn_factory(li, gn, mod)
    try:
        yield
    finally:
        for m, o in originals:
            m.forward = o


def main():
    t0 = time.time()
    print("Loading Inkling-2-Mini...")
    model, tokenizer = load_inkling_model(device_map="auto")
    text_model = model.model

    tok_passages = []
    for p in EVAL_PASSAGES:
        ids = tokenizer(p["text"], return_tensors="pt").input_ids
        tok_passages.append({"id": p["id"], "domain": p["domain"], "input_ids": ids})

    # Clean T=3 and T=1 per-token NLLs
    clean_logits = []
    nll_t3_toks, nll_t1_toks = [], []
    for item in tok_passages:
        ids = item["input_ids"].to(model.device)
        with torch.no_grad():
            c_log = model(ids).logits.detach().cpu()
        clean_logits.append(c_log)
        lp3 = F.log_softmax(c_log[0, :-1].float(), dim=-1)
        nll_t3_toks.append(F.nll_loss(lp3, item["input_ids"][0, 1:], reduction="none").numpy())

    text_model.config.loop_num_passes = 1
    for item in tok_passages:
        ids = item["input_ids"].to(model.device)
        with torch.no_grad():
            l1 = model(ids).logits.detach().cpu()
        lp1 = F.log_softmax(l1[0, :-1].float(), dim=-1)
        nll_t1_toks.append(F.nll_loss(lp1, item["input_ids"][0, 1:], reduction="none").numpy())
    text_model.config.loop_num_passes = 3

    all_t3 = np.concatenate(nll_t3_toks)
    all_t1 = np.concatenate(nll_t1_toks)
    top10_mask = (all_t1 - all_t3) >= np.percentile(all_t1 - all_t3, 90)

    # =========================================================================
    # PART 11A: SVD / Rank-r Discovery of Dynamic Subspace Inside MessageGate
    # =========================================================================
    print("\n--- Part 11A: MessageGate Dynamic Bottleneck SVD (r = 0..64) ---")
    z_buffers = {(li, gn): [] for li in range(6, 18) for gn in GATE_NAMES}
    l12_mlp_tok_meta = []  # (tok_str, loop_pass) for Loop 2 & Loop 3

    def collect_z(li, gn, mod):
        def fwd(hs, msg):
            dev = mod.down_proj.weight.device
            hs_f = hs.to(dev).float()
            msg_f = msg.to(dev).float()
            gate_in = torch.cat([mod.norm(hs_f), mod.norm(msg_f)], dim=-1)
            z = mod.down_proj(gate_in.to(mod.down_proj.weight.dtype)).float()
            z_buffers[(li, gn)].append(z.detach().reshape(-1, 64).cpu())
            fg = torch.tanh(mod.forget_gate_proj(z))
            mg = torch.tanh(mod.message_gate_proj(z))
            return (1.0 - fg) * hs_f + mg * msg_f
        return fwd

    for item in tok_passages:
        ids = item["input_ids"].to(model.device)
        toks = [tokenizer.decode([tid]) for tid in item["input_ids"][0].tolist()]
        # Each passage triggers Loop 2 and Loop 3 inside patch_gates -> 2 * T rows per passage!
        for lp_name in ("Loop2", "Loop3"):
            for ix, ts in enumerate(toks):
                l12_mlp_tok_meta.append((lp_name, ix, ts, item["domain"]))
        with torch.no_grad(), patch_gates(text_model, collect_z):
            _ = model(ids)

    svd_bank = {}
    var_explained_summary = {}
    for key, chunks in z_buffers.items():
        Z = torch.cat(chunks, dim=0)  # (2*N_tok, 64)
        z_mean = Z.mean(dim=0)
        Zc = Z - z_mean
        U, S, Vh = torch.linalg.svd(Zc, full_matrices=False)
        ev = (S.square() / S.square().sum()).cumsum(0).tolist()
        svd_bank[key] = {"mean": z_mean, "Vh": Vh}  # Vh: (64, 64)
        if key == (12, "mlp_message_gate"):
            var_explained_summary["GF13_mlp"] = {f"r={r}": round(100.0 * ev[r - 1], 1) for r in [1, 2, 4, 8, 16, 32, 64]}
            # Inspect top tokens on PC1 and PC2 of GF13_mlp!
            scores = Zc @ Vh[:2].T  # (2*N_tok, 2)
            pc_tokens = {}
            for pc_i in (0, 1):
                sc = scores[:, pc_i].numpy()
                hi = np.argsort(sc)[-8:][::-1]
                lo = np.argsort(sc)[:8]
                pc_tokens[f"PC{pc_i+1}_top_pos"] = [
                    {"loop": l12_mlp_tok_meta[i][0], "pos": l12_mlp_tok_meta[i][1], "tok": l12_mlp_tok_meta[i][2], "dom": l12_mlp_tok_meta[i][3], "score": round(float(sc[i]), 2)}
                    for i in hi
                ]
                pc_tokens[f"PC{pc_i+1}_top_neg"] = [
                    {"loop": l12_mlp_tok_meta[i][0], "pos": l12_mlp_tok_meta[i][1], "tok": l12_mlp_tok_meta[i][2], "dom": l12_mlp_tok_meta[i][3], "score": round(float(sc[i]), 2)}
                    for i in lo
                ]
    del z_buffers

    mean_ev_by_r = {r: [] for r in [1, 2, 4, 8, 16, 32]}
    for key, bk in svd_bank.items():
        pass
    print("GF13 MLP cumulative dynamic variance explained:", var_explained_summary["GF13_mlp"])

    def make_rank_r_factory(r: int):
        def factory(li, gn, mod):
            bk = svd_bank[(li, gn)]
            zm = bk["mean"]
            Vr = bk["Vh"][:r]  # (r, 64)
            def fwd(hs, msg):
                dev = mod.down_proj.weight.device
                hs_f = hs.to(dev).float()
                msg_f = msg.to(dev).float()
                gate_in = torch.cat([mod.norm(hs_f), mod.norm(msg_f)], dim=-1)
                z = mod.down_proj(gate_in.to(mod.down_proj.weight.dtype)).float()
                zm_d = zm.to(dev)
                if r == 0:
                    z_proj = zm_d.expand_as(z)
                elif r < 64:
                    V = Vr.to(dev)  # (r, 64)
                    zc = z - zm_d
                    z_proj = zm_d + (zc @ V.T) @ V
                else:
                    z_proj = z
                fg = torch.tanh(mod.forget_gate_proj(z_proj))
                mg = torch.tanh(mod.message_gate_proj(z_proj))
                return (1.0 - fg) * hs_f + mg * msg_f
            return fwd
        return factory

    svd_rank_curve = {}
    for r in [0, 1, 2, 4, 8, 16, 32, 64]:
        tot_kl = tot_t1 = 0.0
        n_all = 0
        tok_nlls = []
        for item, c_log in zip(tok_passages, clean_logits):
            ids = item["input_ids"].to(model.device)
            with torch.no_grad(), patch_gates(text_model, make_rank_r_factory(r)):
                m_log = model(ids).logits.detach().cpu()
            m = evaluate_logits_metrics(c_log, m_log, ids)
            n = m["n_tokens"]
            tot_kl += m["kl"] * n
            tot_t1 += m["top1_agree"] * n
            n_all += n
            lp = F.log_softmax(m_log[0, :-1].float(), dim=-1)
            tok_nlls.append(F.nll_loss(lp, item["input_ids"][0, 1:], reduction="none").numpy())
        arr = np.concatenate(tok_nlls)
        svd_rank_curve[f"r={r}"] = {
            "r": r,
            "delta_nll_all": round(float((arr - all_t3).mean()), 4),
            "delta_nll_top10_hard": round(float((arr[top10_mask] - all_t3[top10_mask]).mean()), 4),
            "kl": round(tot_kl / n_all, 4),
            "top1_agree": round(100.0 * tot_t1 / n_all, 2),
        }
        print(f"  SVD rank r={r:2d}: {svd_rank_curve[f'r={r}']}")

    # Find exact minimal rank r* that fixes the 3 multi-step reasoning tasks where r=0 failed!
    svd_gen_rescue = {}
    target_gps = [g for g in GEN_PROMPTS if g["id"] in ("gen_math_multistep", "gen_logic_order", "gen_state_track")]
    for gp in target_gps:
        chat = (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            f"<|message_user|><|content_text|>{gp['prompt']}<|end_message|>"
            "<|message_model|><|content_text|>"
        )
        inp = tokenizer(chat, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        outs = {}
        for r in [0, 1, 2, 4, 8, 16, 64]:
            with torch.no_grad(), patch_gates(text_model, make_rank_r_factory(r)):
                g = model.generate(inp, max_new_tokens=95, do_sample=False, eos_token_id=[200006, 200010], pad_token_id=200006)
            outs[f"r={r}"] = tokenizer.decode(g[0, inp.shape[1]:], skip_special_tokens=True).strip()
        svd_gen_rescue[gp["id"]] = outs
        print(f"  11A SVD Gen [{gp['id']}]:")
        for k, v in outs.items():
            print(f"    {k:6s}: {v[:95]!r}")

    # =========================================================================
    # PART 11B: Upstream Negative-Feedback Oscillator Proof (+22.5 -> +11.2 -> -9.6)
    # =========================================================================
    print("\n--- Part 11B: Upstream Negative-Feedback Oscillator Sweep ---")
    # Scale the cross-loop message entering Loop 2 by lambda in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    # and record Layer 18 (layers.17) pre-sconv & post-sconv writes to d_2027 in Loop 2!
    layer17 = text_model.layers[17]
    osc_curve = []
    mi_orig = text_model.message_input.forward

    for lam in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5]:
        pre_attn_s, post_attn_s, pre_mlp_s, post_mlp_s, n_t = 0.0, 0.0, 0.0, 0.0, 0
        call_c = {"i": 0}

        def h_pa(mod, inp, out):
            nonlocal pre_attn_s, post_attn_s
            if call_c["i"] == 1:  # Loop 2!
                pre_attn_s += inp[0].detach().float()[..., 2027].sum().item()
                post_attn_s += out.detach().float()[..., 2027].sum().item()

        def h_pm(mod, inp, out):
            nonlocal pre_mlp_s, post_mlp_s, n_t
            lp = call_c["i"]
            if lp == 1:  # Loop 2!
                pre_mlp_s += inp[0].detach().float()[..., 2027].sum().item()
                post_mlp_s += out.detach().float()[..., 2027].sum().item()
                n_t += out.shape[0] * out.shape[1]
            call_c["i"] = (lp + 1) % 3

        mi_loop = {"cnt": 0}
        def mi_scaled(prev_bs, prev_hs, lli):
            out_m = mi_orig(prev_bs, prev_hs, lli)
            # Only scale Loop 2's incoming message (first 12 calls per forward pass)
            step = mi_loop["cnt"]
            mi_loop["cnt"] = (step + 1) % 24
            if step < 12:
                return out_m * lam
            return out_m

        ha = layer17.post_attention_convolution.register_forward_hook(h_pa)
        hm = layer17.post_mlp_convolution.register_forward_hook(h_pm)
        text_model.message_input.forward = mi_scaled
        try:
            for item in tok_passages[:8]:
                call_c["i"] = 0
                mi_loop["cnt"] = 0
                with torch.no_grad():
                    _ = model(item["input_ids"].to(model.device))
        finally:
            ha.remove()
            hm.remove()
            text_model.message_input.forward = mi_orig

        row = {
            "lambda": lam,
            "pre_sconv_attn_d2027": round(pre_attn_s / n_t, 3),
            "pre_sconv_mlp_d2027": round(pre_mlp_s / n_t, 2),
            "post_sconv_attn_d2027": round(post_attn_s / n_t, 2),
            "post_sconv_mlp_d2027": round(post_mlp_s / n_t, 2),
            "post_sconv_total_d2027": round((post_attn_s + post_mlp_s) / n_t, 2),
        }
        osc_curve.append(row)
        print(f"  lambda={lam:4.2f} -> {row}")

    # Also test linear interpolation/extrapolation along (m_L1 - m_L0) fed into Loop 2!
    extrap_curve = []
    # First capture clean (prev_bs, prev_hs) at Loop 1 end and Loop 2 end per passage
    saved_states = []
    for item in tok_passages[:8]:
        st_pair = []
        def mi_cap(prev_bs, prev_hs, lli):
            if lli == 0:
                st_pair.append((prev_bs.detach().cpu(), prev_hs.detach().cpu()))
            return mi_orig(prev_bs, prev_hs, lli)
        text_model.message_input.forward = mi_cap
        try:
            with torch.no_grad():
                _ = model(item["input_ids"].to(model.device))
        finally:
            text_model.message_input.forward = mi_orig
        saved_states.append(st_pair)  # [(bs_L0, hs_L0), (bs_L1, hs_L1)]

    for alpha in [-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]:
        pre_m_s, post_tot_s, n_t = 0.0, 0.0, 0
        call_c = {"i": 0}
        cur_p = {"idx": 0}
        def h_pa2(mod, inp, out):
            nonlocal post_tot_s
            if call_c["i"] == 1:
                post_tot_s += out.detach().float()[..., 2027].sum().item()
        def h_pm2(mod, inp, out):
            nonlocal pre_m_s, post_tot_s, n_t
            lp = call_c["i"]
            if lp == 1:
                pre_m_s += inp[0].detach().float()[..., 2027].sum().item()
                post_tot_s += out.detach().float()[..., 2027].sum().item()
                n_t += out.shape[0] * out.shape[1]
            call_c["i"] = (lp + 1) % 3
        mi_lp = {"cnt": 0}
        def mi_extrap(prev_bs, prev_hs, lli):
            step = mi_lp["cnt"]
            mi_lp["cnt"] = (step + 1) % 24
            if step < 12:
                (b0, h0), (b1, h1) = saved_states[cur_p["idx"]]
                b_mix = ((1.0 - alpha) * b0.float() + alpha * b1.float()).to(device=prev_bs.device, dtype=prev_bs.dtype)
                h_mix = ((1.0 - alpha) * h0.float() + alpha * h1.float()).to(device=prev_hs.device, dtype=prev_hs.dtype)
                return mi_orig(b_mix, h_mix, lli)
            return mi_orig(prev_bs, prev_hs, lli)
        ha2 = layer17.post_attention_convolution.register_forward_hook(h_pa2)
        hm2 = layer17.post_mlp_convolution.register_forward_hook(h_pm2)
        text_model.message_input.forward = mi_extrap
        try:
            for pi, item in enumerate(tok_passages[:8]):
                cur_p["idx"] = pi
                call_c["i"] = 0
                mi_lp["cnt"] = 0
                with torch.no_grad():
                    _ = model(item["input_ids"].to(model.device))
        finally:
            ha2.remove()
            hm2.remove()
            text_model.message_input.forward = mi_orig
        erow = {"alpha_L1_to_L2": alpha, "pre_sconv_mlp_d2027": round(pre_m_s / n_t, 2), "post_sconv_total_d2027": round(post_tot_s / n_t, 2)}
        extrap_curve.append(erow)
        print(f"  extrap alpha={alpha:+5.2f} -> {erow}")

    # =========================================================================
    # PART 11C: Per-Loop Algorithmic Readout (T = 1, 2, 3 on Inkling vs Varloop)
    # =========================================================================
    print("\n--- Part 11C: Per-Loop Generations (T = 1, 2, 3) on Inkling-2-Mini vs Varloop ---")

    def run_t123_gens(m_obj, tok_obj):
        res_g = {}
        orig_p = m_obj.model.config.loop_num_passes
        try:
            for gp in GEN_PROMPTS:
                chat = (
                    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                    f"<|message_user|><|content_text|>{gp['prompt']}<|end_message|>"
                    "<|message_model|><|content_text|>"
                )
                inp = tok_obj(chat, return_tensors="pt", add_special_tokens=False).input_ids.to(m_obj.device)
                outs = {}
                for T in (1, 2, 3):
                    m_obj.model.config.loop_num_passes = T
                    with torch.no_grad():
                        g = m_obj.generate(inp, max_new_tokens=95, do_sample=False, eos_token_id=[200006, 200010], pad_token_id=200006)
                    outs[f"T={T}"] = tok_obj.decode(g[0, inp.shape[1]:], skip_special_tokens=True).strip()
                res_g[gp["id"]] = outs
        finally:
            m_obj.model.config.loop_num_passes = orig_p
        return res_g

    inkling_t123 = run_t123_gens(model, tokenizer)
    for pid, o in inkling_t123.items():
        print(f"  [Inkling] {pid}: T=1={o['T=1'][:60]!r} | T=2={o['T=2'][:60]!r} | T=3={o['T=3'][:60]!r}")

    del model, text_model
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    print("Loading Varloop for T=1..3 generation comparison...")
    v_tok = AutoTokenizer.from_pretrained(VARLOOP_DIR, local_files_only=True)
    v_model = Inkling2LoopForCausalLM.from_pretrained(VARLOOP_DIR, dtype=torch.bfloat16, device_map="auto", local_files_only=True)
    v_model.eval()
    varloop_t123 = run_t123_gens(v_model, v_tok)
    for pid, o in varloop_t123.items():
        print(f"  [Varloop] {pid}: T=1={o['T=1'][:60]!r} | T=2={o['T=2'][:60]!r} | T=3={o['T=3'][:60]!r}")

    results = {
        "part_11a_dynamic_gate_svd": {
            "gf13_mlp_cum_var_pct": var_explained_summary["GF13_mlp"],
            "gf13_mlp_pc_tokens": pc_tokens,
            "rank_curve": svd_rank_curve,
            "reasoning_rescue_by_rank": svd_gen_rescue,
        },
        "part_11b_negative_feedback_oscillator": {
            "stream_amplitude_sweep": osc_curve,
            "state_extrapolation_sweep": extrap_curve,
        },
        "part_11c_per_loop_generations": {
            "inkling_2_mini": inkling_t123,
            "varloop": varloop_t123,
        },
    }
    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {OUT_PATH} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
