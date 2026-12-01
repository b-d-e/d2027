"""Phase 3 Varloop Stress-Test (CUDA_VISIBLE_DEVICES=2,3).

Tests two critical adversarial critiques of Exp 7:
  9A. Weight lineage check: exact cosine similarity between Inkling-2-Mini and TML-d24-varloop-research
      across embed_tokens, message_input.query, mlp_message_gate.down_proj, and layers.17!
  9B. Full 20-passage (2,885 tokens) Exp 5A Static-Gate & Bias-Rescue suite on TML-d24-varloop-research:
      Does Varloop ALSO have a static bias=False MessageGate bus (just distributed instead of in d_2027)?
      And how much total loop gain (T=1 -> T=3) does Varloop get on all 20 passages?
"""

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

os.environ["HF_HOME"] = "/homes/48/be/hf"
os.environ["HF_HUB_OFFLINE"] = "1"

from transformers import AutoTokenizer, Inkling2LoopForCausalLM
from inkling_harness import evaluate_logits_metrics
from prompts import EVAL_PASSAGES

FIXED_DIR = "/homes/48/be/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
VARLOOP_DIR = "/homes/48/be/hf/hub/models--thinkingmachines--TML-d24-varloop-research/snapshots/c4ea03bf798588f18ba7114cebcc15a22967f46e"
OUT_PATH = Path("/homes/48/be/inkling_d2027_interp/results/exp9_varloop_stress_test.json")
GATE_NAMES = ["q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"]
VARLOOP_TOP10 = [924, 1896, 1943, 378, 1206, 2230, 1698, 548, 2027, 758]


@contextmanager
def patch_message_gates_custom(text_model, fn_factory):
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
    print("Loading TML-d24-varloop-research...")
    tokenizer = AutoTokenizer.from_pretrained(VARLOOP_DIR, local_files_only=True)
    v_model = Inkling2LoopForCausalLM.from_pretrained(
        VARLOOP_DIR, dtype=torch.bfloat16, device_map="auto", local_files_only=True
    )
    v_model.eval()
    v_tm = v_model.model

    tok_passages = []
    for p in EVAL_PASSAGES:
        ids = tokenizer(p["text"], return_tensors="pt").input_ids
        tok_passages.append({"id": p["id"], "domain": p["domain"], "input_ids": ids})
    total_tokens = sum(x["input_ids"].shape[1] - 1 for x in tok_passages)
    print(f"Evaluating Varloop on all {len(tok_passages)} passages ({total_tokens} pred tokens)...")

    # Clean T=3 baseline + T=1 baseline on ALL 20 passages
    clean_logits = []
    tot_nll_t3 = 0.0
    for item in tok_passages:
        ids = item["input_ids"].to(v_model.device)
        with torch.no_grad():
            out = v_model(ids)
        c_log = out.logits.detach().cpu()
        clean_logits.append(c_log)
        m = evaluate_logits_metrics(c_log, c_log, ids)
        tot_nll_t3 += m["nll_clean"] * m["n_tokens"]
    nll_t3 = tot_nll_t3 / total_tokens

    orig_passes = v_tm.config.loop_num_passes
    v_tm.config.loop_num_passes = 1
    tot_nll_t1 = 0.0
    for item, c_log in zip(tok_passages, clean_logits):
        ids = item["input_ids"].to(v_model.device)
        with torch.no_grad():
            m_log = v_model(ids).logits.detach().cpu()
        m = evaluate_logits_metrics(c_log, m_log, ids)
        tot_nll_t1 += m["nll_mod"] * m["n_tokens"]
    v_tm.config.loop_num_passes = orig_passes
    nll_t1 = tot_nll_t1 / total_tokens
    print(f"Varloop 20-passage NLL: T=1 = {nll_t1:.4f}, T=3 = {nll_t3:.4f} (loop gain = +{nll_t1 - nll_t3:.4f})")

    # Collect per-(layer, gate_name) mean m_hat, fg, mg on Varloop
    gate_stats = {}
    def collect_factory(l_idx, g_name, mod):
        key = (l_idx, g_name)
        gate_stats[key] = {"m_hat_sum": None, "f_sum": None, "g_sum": None, "n": 0}
        def fwd(hs, msg):
            dev = mod.down_proj.weight.device
            hs_f = hs.to(dev).float()
            msg_f = msg.to(dev).float()
            m_hat = mod.norm(msg_f)
            gate_in = torch.cat([mod.norm(hs_f), m_hat], dim=-1)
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
        ids = item["input_ids"].to(v_model.device)
        with torch.no_grad(), patch_message_gates_custom(v_tm, collect_factory):
            _ = v_model(ids)

    mean_m_hat = {k: v["m_hat_sum"] / v["n"] for k, v in gate_stats.items()}
    mean_fg = {k: v["f_sum"] / v["n"] for k, v in gate_stats.items()}
    mean_mg = {k: v["g_sum"] / v["n"] for k, v in gate_stats.items()}

    # Static-gate & bias-rescue tests on Varloop
    def make_cf(mode: str):
        def factory(l_idx, g_name, mod):
            key = (l_idx, g_name)
            fg_c = mean_fg[key]
            mg_c = mean_mg[key]
            mh_c = mean_m_hat[key]
            def fwd(hs, msg):
                dev = mod.down_proj.weight.device
                hs_f = hs.to(dev).float()
                msg_f = msg.to(dev).float()
                if mode == "cut_all_messages":
                    return hs_f
                if mode == "static_mean_gates_all":
                    return (1.0 - fg_c.to(dev).view(1, 1, -1)) * hs_f + mg_c.to(dev).view(1, 1, -1) * msg_f
                m_hat = mod.norm(msg_f).clone()
                if mode == "flip_top10_in_gate":
                    idx = torch.tensor(VARLOOP_TOP10, dtype=torch.long, device=dev)
                    m_hat[..., idx] = -m_hat[..., idx]
                elif mode == "flip_top10_with_static_bias_rescue":
                    idx = torch.tensor(VARLOOP_TOP10, dtype=torch.long, device=dev)
                    m_hat[..., idx] = -m_hat[..., idx] + 2.0 * mh_c.to(dev)[idx]
                elif mode == "flip_all_m_with_static_bias_rescue":
                    m_hat = -m_hat + 2.0 * mh_c.to(dev).view(1, 1, -1)
                gate_in = torch.cat([mod.norm(hs_f), m_hat], dim=-1)
                z = mod.down_proj(gate_in.to(mod.down_proj.weight.dtype)).float()
                fg = torch.tanh(mod.forget_gate_proj(z))
                mg = torch.tanh(mod.message_gate_proj(z))
                return (1.0 - fg) * hs_f + mg * msg_f
            return fwd
        return factory

    varloop_gate_cfs = {}
    for mode in [
        "cut_all_messages",
        "static_mean_gates_all",
        "flip_top10_in_gate",
        "flip_top10_with_static_bias_rescue",
        "flip_all_m_with_static_bias_rescue",
    ]:
        varloop_gate_cfs[mode] = eval_custom_gates(v_model, tok_passages, clean_logits, make_cf(mode))
        print(f"  Varloop {mode:36s}: {varloop_gate_cfs[mode]}")

    # Check which dims ARE Rank #1 in Varloop's mlp_message_gate.down_proj (m-half and x-half)
    varloop_gate_top = {}
    for li in range(6, 18):
        w = v_tm.layers[li].mlp_message_gate.down_proj.weight.detach().float()
        wx = w[:, :2304].norm(dim=0)
        wm = w[:, 2304:].norm(dim=0)
        mt = torch.topk(wm, 5)
        xt = torch.topk(wx, 5)
        varloop_gate_top[f"GF{li+1}"] = {
            "m_top5": [(int(i), round(float(v / wm.median()), 2)) for i, v in zip(mt.indices, mt.values)],
            "x_top3": [(int(i), round(float(v / wx.median()), 2)) for i, v in zip(xt.indices[:3], xt.values[:3])],
            "m_d2027_rank": int((wm > wm[2027]).sum().item()) + 1,
            "m_d2027_ratio": round(float(wm[2027] / wm.median()), 2),
        }

    # Compute exact weight-lineage cosine similarity directly from safetensors on CPU (no GPU reload needed!)
    from safetensors import safe_open

    def load_st(model_dir: str, keys: list[str]) -> dict[str, torch.Tensor]:
        idx = json.load(open(Path(model_dir) / "model.safetensors.index.json"))["weight_map"]
        by_file = {}
        for k in keys:
            if k in idx:
                by_file.setdefault(idx[k], []).append(k)
        out = {}
        for fn, ks in by_file.items():
            with safe_open(Path(model_dir) / fn, framework="pt", device="cpu") as f:
                for k in ks:
                    out[k] = f.get_tensor(k).float()
        return out

    idx_f = json.load(open(Path(FIXED_DIR) / "model.safetensors.index.json"))["weight_map"]
    st_keys = [
        "model.llm.embed.weight",
        "model.llm.attn_res.output_query",
        "model.llm.layers.9.controllers.mlp.down_weight",
        "model.llm.layers.12.controllers.mlp.down_weight",
        "model.llm.layers.17.attn_sconv.weight",
        "model.llm.layers.17.mlp_sconv.weight",
        "model.llm.layers.17.mlp.gate.weight",
    ] + [k for k in idx_f if "message" in k or "unembed" in k or "lm_head" in k or "loop_queries" in k or "attn_res.loop" in k]
    f_st = load_st(FIXED_DIR, st_keys)
    v_st = load_st(VARLOOP_DIR, st_keys)
    lineage_cos = {}
    for k in f_st:
        if k in v_st and f_st[k].shape == v_st[k].shape:
            lineage_cos[k] = round(float(F.cosine_similarity(f_st[k].reshape(1, -1), v_st[k].reshape(1, -1)).item()), 4)
    print("Weight lineage cosine similarities (Varloop vs Fixed Inkling-2-Mini):", lineage_cos)

    results = {
        "varloop_20passage_nll": {
            "T1": round(nll_t1, 4),
            "T3": round(nll_t3, 4),
            "loop_gain_T1_to_T3": round(nll_t1 - nll_t3, 4),
        },
        "varloop_gate_counterfactuals": varloop_gate_cfs,
        "varloop_mlp_gate_top_dims": varloop_gate_top,
        "weight_lineage_cosine_vs_fixed": lineage_cos,
    }
    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"Saved {OUT_PATH} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
