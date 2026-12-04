"""Exp 14C (GPUs 0,1): Sub-1-bit cross-loop compression cliff + Full MessageGate (x + m) quantization.

1. Sub-1-bit cliff on 200 MC questions (MMLU-Pro 100 + MMLU-STEM 60 + ARC 40) + NLL:
   Push cross-loop states below 1 bit/element using sparse 1-bit sign coding at
   p in {0.50, 0.25, 0.10, 0.05, 0.02} (Shannon entropy H(1-p, p/2, p/2) = 1.50 .. 0.16 bits/elem)
   for both orig and center_top10.
2. Full MessageGate input quantization (BOTH x and m quantized at fp4_tok / int2_lloyd_tok / binary_1b_tok):
   Tests whether centering Top-10 outliers on x (including d_793) + Top-10 on m rescues
   joint (x, m) ultra-low-bit activation quantization.
"""

import json
import math
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

from exp14a_mc_ultra_low_bit import LETTERS, build_mc_dataset
from inkling_harness import evaluate_logits_metrics, load_inkling_model, unweighted_rms_norm
from prompts import EVAL_PASSAGES
from quant_folding import GATE_NAMES, TOP10_DIMS, calibrate_folding, quantize_tensor

OUT_PATH = Path("/homes/48/be/inkling_d2027_interp/results/exp14c_sub1bit_and_xgate.json")


def quantize_sparse_1b(x: torch.Tensor, keep_frac: float) -> torch.Tensor:
    q_prob = 1.0 - keep_frac
    thresh = x.abs().quantile(q_prob, dim=-1, keepdim=True)
    mask = x.abs() >= thresh
    kept = x.abs() * mask
    alpha = (kept.sum(dim=-1, keepdim=True) / mask.sum(dim=-1, keepdim=True).clamp(min=1)).clamp(min=1e-6)
    return torch.where(mask, torch.sign(x) * alpha, torch.zeros_like(x))


def shannon_bits(p: float) -> float:
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    return -(1.0 - p) * math.log2(1.0 - p) - p * math.log2(p / 2.0)


def main():
    t0 = time.time()
    print("Loading Inkling-2-Mini on GPUs 0,1 for Exp 14C...", flush=True)
    model, tok = load_inkling_model(device_map="auto")
    tok.padding_side = "left"
    cal = calibrate_folding(model, tok, force=False)
    text_model = model.model

    # Calibrate per-layer x_hat mean across prompts.py to identify Top-10 x outliers (incl. d_793)
    x_sums = {}
    x_cnts = {}
    orig_g = []
    for li in range(6, 18):
        layer = text_model.layers[li]
        for gn in GATE_NAMES:
            mod = getattr(layer, gn)
            orig_g.append((mod, mod.forward))
            key = (li, gn)
            x_sums[key] = torch.zeros(2304)
            x_cnts[key] = 0

            def mk(k, m):
                def fwd(hs, msg):
                    dev = m.down_proj.weight.device
                    hs_f = hs.to(dev).float()
                    msg_f = msg.to(dev).float()
                    x_hat = m.norm(hs_f)
                    x_sums[k] += x_hat.reshape(-1, 2304).sum(dim=0).cpu()
                    x_cnts[k] += x_hat.shape[0] * x_hat.shape[1]
                    gate_in = torch.cat([x_hat, m.norm(msg_f)], dim=-1)
                    z = m.down_proj(gate_in.to(m.down_proj.weight.dtype)).float()
                    fg = torch.tanh(m.forget_gate_proj(z))
                    mg = torch.tanh(m.message_gate_proj(z))
                    return (1.0 - fg) * hs_f + mg * msg_f
                return fwd
            mod.forward = mk(key, mod)

    try:
        for p in EVAL_PASSAGES:
            ids = tok(p["text"], return_tensors="pt").input_ids.to(model.device)
            with torch.no_grad():
                _ = model(ids)
    finally:
        for m, o in orig_g:
            m.forward = o

    x_means = {k: x_sums[k] / x_cnts[k] for k in x_sums}
    global_x_mean = torch.stack(list(x_means.values())).mean(dim=0)
    top10_x_dims = global_x_mean.abs().topk(10).indices.tolist()
    print(f"Top-10 x_hat outlier dims: {top10_x_dims} (vals={[round(global_x_mean[d].item(), 2) for d in top10_x_dims]})", flush=True)

    # Build MC batches & passages
    mc_items = build_mc_dataset()
    letter_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in LETTERS]
    for it in mc_items:
        it["prompt"] = (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            f"<|message_user|><|content_text|>{it['body']}\n\n{it['q_end']}<|end_message|>"
            "<|message_model|><|content_text|>"
        )
        it["tok_len"] = len(tok.encode(it["prompt"], add_special_tokens=False))
    mc_items.sort(key=lambda x: x["tok_len"])
    mc_batches = []
    for s in range(0, len(mc_items), 4):
        chunk = mc_items[s : s + 4]
        enc = tok([c["prompt"] for c in chunk], return_tensors="pt", padding=True, add_special_tokens=False)
        mc_batches.append((enc, chunk))

    passages = [tok(p["text"], return_tensors="pt").input_ids for p in EVAL_PASSAGES]
    clean_logits = []
    with torch.no_grad():
        for ids in passages:
            clean_logits.append(model(ids.to(model.device)).logits.detach().cpu())

    v2_mu = cal["v2_mean"]
    v3_mu = cal["v3_mean"]

    @contextmanager
    def apply_sub1bit(center: bool, keep_frac: float):
        mi = text_model.message_input
        orig_mi = mi.forward

        def custom_mi(prev_bs, prev_hs, loop_layer_idx):
            dev = mi.query.device
            v2 = prev_bs.to(dev).float()
            v3 = prev_hs.to(dev).float().unsqueeze(-2)
            normed = unweighted_rms_norm(torch.cat([v2, v3], dim=-2), eps=mi.norm.eps)
            if center:
                idx = torch.tensor(TOP10_DIMS, dtype=torch.long, device=dev)
                mu2, mu3 = v2_mu[TOP10_DIMS].to(dev), v3_mu[TOP10_DIMS].to(dev)
                c = normed.clone()
                c[..., 0, idx] -= mu2
                c[..., 1, idx] -= mu3
                qc = quantize_sparse_1b(c, keep_frac)
                rec = qc.clone()
                rec[..., 0, idx] += mu2
                rec[..., 1, idx] += mu3
            else:
                rec = quantize_sparse_1b(normed, keep_frac)
            q = mi.query[loop_layer_idx].float().expand(*rec.shape[:-2], -1, -1)
            logits = torch.matmul(q, rec.transpose(-2, -1)) * (rec.shape[-1] ** -0.5)
            beta = F.softmax(logits, dim=-1)
            return torch.matmul(beta, rec)

        mi.forward = custom_mi
        try:
            yield
        finally:
            mi.forward = orig_mi

    @contextmanager
    def apply_joint_xm_quant(center: bool, qmode: str):
        mi = text_model.message_input
        orig_mi = mi.forward
        orig_gates = []

        def custom_mi(prev_bs, prev_hs, loop_layer_idx):
            dev = mi.query.device
            v2 = prev_bs.to(dev).float()
            v3 = prev_hs.to(dev).float().unsqueeze(-2)
            normed = unweighted_rms_norm(torch.cat([v2, v3], dim=-2), eps=mi.norm.eps)
            if center:
                idx = torch.tensor(TOP10_DIMS, dtype=torch.long, device=dev)
                mu2, mu3 = v2_mu[TOP10_DIMS].to(dev), v3_mu[TOP10_DIMS].to(dev)
                c = normed.clone()
                c[..., 0, idx] -= mu2
                c[..., 1, idx] -= mu3
                qc = quantize_tensor(c, qmode)
                rec = qc.clone()
                rec[..., 0, idx] += mu2
                rec[..., 1, idx] += mu3
            else:
                rec = quantize_tensor(normed, qmode)
            q = mi.query[loop_layer_idx].float().expand(*rec.shape[:-2], -1, -1)
            logits = torch.matmul(q, rec.transpose(-2, -1)) * (rec.shape[-1] ** -0.5)
            beta = F.softmax(logits, dim=-1)
            return torch.matmul(beta, rec)

        mi.forward = custom_mi

        for li in range(6, 18):
            layer = text_model.layers[li]
            for gn in GATE_NAMES:
                mod = getattr(layer, gn)
                orig_gates.append((mod, mod.forward))
                xm = x_means[(li, gn)]

                def mk_g(m, x_mu_vec):
                    def fwd_g(hs, msg):
                        dev = m.down_proj.weight.device
                        hs_f = hs.to(dev).float()
                        msg_f = msg.to(dev).float()
                        x_hat = m.norm(hs_f)
                        if center:
                            idx_x = torch.tensor(top10_x_dims, dtype=torch.long, device=dev)
                            mux = x_mu_vec[top10_x_dims].to(dev)
                            xc = x_hat.clone()
                            xc[..., idx_x] -= mux
                            qxc = quantize_tensor(xc, qmode)
                            x_hat_q = qxc.clone()
                            x_hat_q[..., idx_x] += mux
                        else:
                            x_hat_q = quantize_tensor(x_hat, qmode)
                        m_hat = m.norm(msg_f)
                        gate_in = torch.cat([x_hat_q, m_hat], dim=-1)
                        z = m.down_proj(gate_in.to(m.down_proj.weight.dtype)).float()
                        fg = torch.tanh(m.forget_gate_proj(z))
                        mg = torch.tanh(m.message_gate_proj(z))
                        return (1.0 - fg) * hs_f + mg * msg_f
                    return fwd_g
                mod.forward = mk_g(mod, xm)

        try:
            yield
        finally:
            mi.forward = orig_mi
            for m, o in orig_gates:
                m.forward = o

    def run_eval(ctx_mgr):
        tc = time.time()
        tot_nll, tot_kl, n_tok = 0.0, 0.0, 0
        counts = {"mmlu_pro": [0, 0], "mmlu_stem": [0, 0], "arc_challenge": [0, 0]}
        with torch.no_grad(), ctx_mgr:
            for ids, c_log in zip(passages, clean_logits):
                m_log = model(ids.to(model.device)).logits.detach().cpu()
                m = evaluate_logits_metrics(c_log, m_log, ids)
                n = m["n_tokens"]
                tot_nll += m["nll_mod"] * n
                tot_kl += m["kl"] * n
                n_tok += n
            for enc, chunk in mc_batches:
                inp = {k: v.to(model.device) for k, v in enc.items()}
                logits = model(**inp, logits_to_keep=1).logits[:, -1].float().cpu()
                for j, it in enumerate(chunk):
                    cands = letter_ids[: it["n_opt"]]
                    pred = LETTERS[int(logits[j, cands].argmax().item())]
                    b = it["bench"]
                    counts[b][0] += int(pred == it["gold"])
                    counts[b][1] += 1
        acc = {k: round(100.0 * v[0] / v[1], 2) for k, v in counts.items()}
        acc["macro_avg"] = round((acc["mmlu_pro"] + acc["mmlu_stem"] + acc["arc_challenge"]) / 3.0, 2)
        return {
            "nll": round(tot_nll / n_tok, 4),
            "kl": round(tot_kl / n_tok, 4),
            "acc": acc,
            "elapsed_s": round(time.time() - tc, 1),
        }

    out = {"top10_x_dims": top10_x_dims, "sub1bit_cliff": {}, "joint_xm_quant": {}}

    # Part 1: Sub-1-bit cliff
    for p in (0.50, 0.25, 0.10, 0.05, 0.02):
        h_bits = round(shannon_bits(p), 3)
        for cname, ctr in [("orig", False), ("center_top10", True)]:
            key = f"{cname}__sparse1b_p{int(p*100):02d}"
            row = run_eval(apply_sub1bit(ctr, p))
            row["keep_frac"] = p
            row["shannon_bits_per_elem"] = h_bits
            out["sub1bit_cliff"][key] = row
            OUT_PATH.write_text(json.dumps(out, indent=2))
            a = row["acc"]
            print(
                f"[Sub1b H={h_bits:.2f}b] {key:28s} | NLL={row['nll']:.4f} KL={row['kl']:.4f} | "
                f"Pro={a['mmlu_pro']:5.1f}% STEM={a['mmlu_stem']:5.1f}% ARC={a['arc_challenge']:5.1f}% Macro={a['macro_avg']:5.1f}% ({row['elapsed_s']:.0f}s)",
                flush=True,
            )

    # Part 2: Joint (x + m) MessageGate quantization
    for qmode in ("fp4_tok", "int2_lloyd_tok", "binary_1b_tok"):
        for cname, ctr in [("orig", False), ("center_top10_xm", True)]:
            key = f"{cname}__{qmode}"
            row = run_eval(apply_joint_xm_quant(ctr, qmode))
            out["joint_xm_quant"][key] = row
            OUT_PATH.write_text(json.dumps(out, indent=2))
            a = row["acc"]
            print(
                f"[Joint x+m] {key:32s} | NLL={row['nll']:.4f} KL={row['kl']:.4f} | "
                f"Pro={a['mmlu_pro']:5.1f}% STEM={a['mmlu_stem']:5.1f}% ARC={a['arc_challenge']:5.1f}% Macro={a['macro_avg']:5.1f}% ({row['elapsed_s']:.0f}s)",
                flush=True,
            )

    print(f"Exp 14C done in {time.time() - t0:.1f}s. Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
