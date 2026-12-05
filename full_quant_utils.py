"""Shared full-model activation, KV-cache, and weight quantization utilities for Exp 15."""

from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

from inkling_harness import unweighted_rms_norm
from prompts import EVAL_PASSAGES
from quant_folding import (
    FP4_GRID,
    GATE_NAMES,
    LLOYD2_LEVELS,
    TOP10_DIMS,
    calibrate_folding,
    quantize_tensor,
)

FULL_CAL_CACHE = Path("/homes/48/be/inkling_d2027_interp/results/exp15_full_calibration.pt")


def quantize_general(x: torch.Tensor, mode: str | None) -> torch.Tensor:
    """Quantize along last dimension D (supports arbitrary D divisible by 16 for g16/g128)."""
    if mode is None or mode == "bf16":
        return x
    if mode in (
        "int8_tok", "fp4_g16", "fp4_tok", "int4_g16", "int4_tok",
        "int3_g16", "int3_tok", "int2_lloyd_tok", "int2_lloyd_g16",
        "ternary_158b_tok", "binary_1b_tok", "binary_1b_g16",
    ):
        return quantize_tensor(x, mode)
    # Extra group-128 weight quantizers
    orig_shape = x.shape
    D = orig_shape[-1]
    if mode == "int4_g128":
        g = 128 if D % 128 == 0 else (64 if D % 64 == 0 else 16)
        xg = x.reshape(*orig_shape[:-1], D // g, g)
        scale = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
        return (torch.clamp(torch.round(xg / scale), -7.0, 7.0) * scale).reshape(orig_shape)
    if mode == "int3_g128":
        g = 128 if D % 128 == 0 else (64 if D % 64 == 0 else 16)
        xg = x.reshape(*orig_shape[:-1], D // g, g)
        scale = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 3.0
        return (torch.clamp(torch.round(xg / scale), -3.0, 3.0) * scale).reshape(orig_shape)
    if mode == "int2_lloyd_g128":
        g = 128 if D % 128 == 0 else (64 if D % 64 == 0 else 16)
        xg = x.reshape(*orig_shape[:-1], D // g, g)
        sigma = xg.square().mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        lvl = LLOYD2_LEVELS.to(device=x.device, dtype=x.dtype)
        idx = ((xg / sigma).unsqueeze(-1) - lvl).abs().argmin(dim=-1)
        return (lvl[idx] * sigma).reshape(orig_shape)
    raise ValueError(f"Unknown quant mode: {mode}")


def _center_quant(x: torch.Tensor, qmode: str, mu_info: dict | None) -> torch.Tensor:
    """Subtract static Top-10 channel means, quantize residual, restore static means."""
    orig_dtype = x.dtype
    xf = x.float()
    if mu_info is None:
        return quantize_general(xf, qmode).to(orig_dtype)
    idx = mu_info["idx"].to(xf.device)
    mu = mu_info["mu"].to(xf.device)
    xc = xf.clone()
    xc[..., idx] -= mu
    qxc = quantize_general(xc, qmode)
    rec = qxc.clone()
    rec[..., idx] += mu
    return rec.to(orig_dtype)


def _center_quant_4d_kv(x: torch.Tensor, qmode: str, mu_info: dict | None) -> torch.Tensor:
    """Quantize 4D KV tensor (B, H_kv, T, D_h) by flattening (H_kv, D_h) per token."""
    orig_dtype = x.dtype
    B, H, T, Dh = x.shape
    flat = x.transpose(1, 2).reshape(B, T, H * Dh).float()
    q_flat = _center_quant(flat, qmode, mu_info)
    return q_flat.reshape(B, T, H, Dh).transpose(1, 2).to(orig_dtype)


def calibrate_full_model(model, tokenizer, force: bool = False) -> dict:
    """Calibrate per-layer Top-10 static channel means across all 24 layers strictly on prompts.py."""
    if FULL_CAL_CACHE.exists() and not force:
        return torch.load(FULL_CAL_CACHE, map_location="cpu", weights_only=False)

    loop_cal = calibrate_folding(model, tokenizer, force=False)
    tm = model.model

    sums = {}
    cnts = {}
    handles = []

    def acc(key, tensor_2d):
        if key not in sums:
            sums[key] = torch.zeros(tensor_2d.shape[-1], dtype=torch.float64)
            cnts[key] = 0
        sums[key] += tensor_2d.double().sum(dim=0).cpu()
        cnts[key] += tensor_2d.shape[0]

    def mk_out_hook(key):
        def fn(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            x = t.detach().float()
            if x.ndim == 4:
                x = x.transpose(1, 2).reshape(-1, x.shape[1] * x.shape[3])
            else:
                x = x.reshape(-1, x.shape[-1])
            acc(key, x)
        return fn

    def mk_pre_hook(key):
        def fn(mod, inp):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            acc(key, x)
        return fn

    for li, layer in enumerate(tm.layers):
        if hasattr(layer, "q_input_layernorm"):
            handles.append(layer.q_input_layernorm.register_forward_hook(mk_out_hook(("q_ln", li))))
            handles.append(layer.k_input_layernorm.register_forward_hook(mk_out_hook(("k_ln", li))))
            handles.append(layer.v_input_layernorm.register_forward_hook(mk_out_hook(("v_ln", li))))
        else:
            handles.append(layer.input_layernorm.register_forward_hook(mk_out_hook(("in_ln", li))))
        handles.append(layer.post_attention_layernorm.register_forward_hook(mk_out_hook(("mlp_ln", li))))
        handles.append(layer.self_attn.k_proj.register_forward_hook(mk_out_hook(("kv_k", li))))
        handles.append(layer.self_attn.v_proj.register_forward_hook(mk_out_hook(("kv_v", li))))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(mk_pre_hook(("o_in", li))))

    # Also collect MessageGate x_hat means (layers 6..17)
    orig_g = []
    for li in range(6, 18):
        layer = tm.layers[li]
        for gn in GATE_NAMES:
            mod = getattr(layer, gn)
            orig_g.append((mod, mod.forward))
            k = ("x_gate", li, gn)

            def mk_g(key, m):
                def fwd(hs, msg):
                    dev = m.down_proj.weight.device
                    hs_f = hs.to(dev).float()
                    msg_f = msg.to(dev).float()
                    x_hat = m.norm(hs_f)
                    acc(key, x_hat.reshape(-1, x_hat.shape[-1]))
                    gate_in = torch.cat([x_hat, m.norm(msg_f)], dim=-1)
                    z = m.down_proj(gate_in.to(m.down_proj.weight.dtype)).float()
                    fg = torch.tanh(m.forget_gate_proj(z))
                    mg = torch.tanh(m.message_gate_proj(z))
                    return (1.0 - fg) * hs_f + mg * msg_f
                return fwd
            mod.forward = mk_g(k, mod)

    try:
        for p in EVAL_PASSAGES:
            ids = tokenizer(p["text"], return_tensors="pt").input_ids.to(model.device)
            with torch.no_grad():
                _ = model(ids)
    finally:
        for h in handles:
            h.remove()
        for m, o in orig_g:
            m.forward = o

    top10_stats = {}
    for k, s in sums.items():
        mu_all = (s / cnts[k]).float()
        kk = min(10, mu_all.shape[0])
        idx = mu_all.abs().topk(kk).indices
        top10_stats[k] = {"idx": idx, "mu": mu_all[idx]}

    import os
    full_cal = {"loop_cal": loop_cal, "top10_stats": top10_stats}
    FULL_CAL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = FULL_CAL_CACHE.with_suffix(f".{os.getpid()}.tmp")
    torch.save(full_cal, tmp_path)
    os.replace(tmp_path, FULL_CAL_CACHE)
    return full_cal


@contextmanager
def apply_kv_quant(model, full_cal: dict, qmode: str | None, center: bool):
    """Quantize ONLY the 48-layer KV cache (k_proj & v_proj outputs across all 24 layers x 3 loops)."""
    if qmode is None or qmode == "bf16":
        yield
        return
    tm = model.model
    stats = full_cal["top10_stats"]
    handles = []

    def mk_kv_hook(key):
        info = stats[key] if center else None
        def fn(mod, inp, out):
            return _center_quant_4d_kv(out, qmode, info)
        return fn

    for li, layer in enumerate(tm.layers):
        handles.append(layer.self_attn.k_proj.register_forward_hook(mk_kv_hook(("kv_k", li))))
        handles.append(layer.self_attn.v_proj.register_forward_hook(mk_kv_hook(("kv_v", li))))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def apply_full_act_quant(model, full_cal: dict, qmode: str | None, center: bool):
    """Quantize ALL major activations simultaneously across ALL 24 layers (48 layer-visits):
       - Attention Q/K/V inputs (q/k/v_input_layernorm or input_layernorm)
       - KV cache (k_proj & v_proj outputs)
       - Attention o_proj inputs (o_in)
       - MoE MLP inputs (post_attention_layernorm -> all 128 experts + router)
       - Cross-loop states (v2, v3) and MessageGate x-inputs (core layers 6..17)
    """
    if qmode is None or qmode == "bf16":
        yield
        return

    tm = model.model
    stats = full_cal["top10_stats"]
    loop_cal = full_cal["loop_cal"]
    v2_mu = loop_cal["v2_mean"]
    v3_mu = loop_cal["v3_mean"]

    handles = []
    mi = tm.message_input
    orig_mi = mi.forward
    orig_gates = []

    # 1. Cross-loop state (v2, v3)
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
            qc = quantize_general(c, qmode)
            rec = qc.clone()
            rec[..., 0, idx] += mu2
            rec[..., 1, idx] += mu3
        else:
            rec = quantize_general(normed, qmode)
        q = mi.query[loop_layer_idx].float().expand(*rec.shape[:-2], -1, -1)
        logits = torch.matmul(q, rec.transpose(-2, -1)) * (rec.shape[-1] ** -0.5)
        beta = F.softmax(logits, dim=-1)
        return torch.matmul(beta, rec)

    mi.forward = custom_mi

    # 2. MessageGate x-inputs (layers 6..17)
    for li in range(6, 18):
        layer = tm.layers[li]
        for gn in GATE_NAMES:
            mod = getattr(layer, gn)
            orig_gates.append((mod, mod.forward))
            info = stats[("x_gate", li, gn)] if center else None

            def mk_g(m, inf):
                def fwd_g(hs, msg):
                    dev = m.down_proj.weight.device
                    hs_f = hs.to(dev).float()
                    msg_f = msg.to(dev).float()
                    x_hat_q = _center_quant(m.norm(hs_f), qmode, inf)
                    m_hat = m.norm(msg_f)
                    gate_in = torch.cat([x_hat_q, m_hat], dim=-1)
                    z = m.down_proj(gate_in.to(m.down_proj.weight.dtype)).float()
                    fg = torch.tanh(m.forget_gate_proj(z))
                    mg = torch.tanh(m.message_gate_proj(z))
                    return (1.0 - fg) * hs_f + mg * msg_f
                return fwd_g
            mod.forward = mk_g(mod, info)

    # 3. All 24 layers: Attn LN, MLP LN, KV Cache, o_proj input
    def mk_out_hook(key):
        info = stats[key] if center else None
        def fn(mod, inp, out):
            return _center_quant(out, qmode, info)
        return fn

    def mk_kv_hook(key):
        info = stats[key] if center else None
        def fn(mod, inp, out):
            return _center_quant_4d_kv(out, qmode, info)
        return fn

    def mk_o_pre_hook(key):
        info = stats[key] if center else None
        def fn(mod, inp):
            x_q = _center_quant(inp[0], qmode, info)
            return (x_q,) + inp[1:]
        return fn

    for li, layer in enumerate(tm.layers):
        if hasattr(layer, "q_input_layernorm"):
            handles.append(layer.q_input_layernorm.register_forward_hook(mk_out_hook(("q_ln", li))))
            handles.append(layer.k_input_layernorm.register_forward_hook(mk_out_hook(("k_ln", li))))
            handles.append(layer.v_input_layernorm.register_forward_hook(mk_out_hook(("v_ln", li))))
        else:
            handles.append(layer.input_layernorm.register_forward_hook(mk_out_hook(("in_ln", li))))
        handles.append(layer.post_attention_layernorm.register_forward_hook(mk_out_hook(("mlp_ln", li))))
        handles.append(layer.self_attn.k_proj.register_forward_hook(mk_kv_hook(("kv_k", li))))
        handles.append(layer.self_attn.v_proj.register_forward_hook(mk_kv_hook(("kv_v", li))))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(mk_o_pre_hook(("o_in", li))))

    try:
        yield
    finally:
        mi.forward = orig_mi
        for m, o in orig_gates:
            m.forward = o
        for h in handles:
            h.remove()


def get_quantizable_weight_params(model) -> list[tuple[str, torch.nn.Parameter]]:
    """Return all 24 layers' attention linear weights + all 3,072 MoE expert weights (~96% of 26B params)."""
    params = []
    for li, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        for name, p in [
            (f"L{li}.q", attn.q_proj.linear.weight),
            (f"L{li}.k", attn.k_proj.linear.weight),
            (f"L{li}.v", attn.v_proj.linear.weight),
            (f"L{li}.o", attn.o_proj.linear.weight),
            (f"L{li}.og", attn.o_proj.gate_proj.weight),
            (f"L{li}.e_gu", layer.mlp.experts.gate_up_proj),
            (f"L{li}.e_d", layer.mlp.experts.down_proj),
        ]:
            params.append((name, p))
    return params


def backup_weights_cpu(model) -> dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in get_quantizable_weight_params(model)}


def apply_weight_quant_inplace(model, backup: dict[str, torch.Tensor], wmode: str | None):
    """Quantize all attention + MoE expert weights in-place from clean CPU backup."""
    with torch.no_grad():
        for name, p in get_quantizable_weight_params(model):
            cpu_w = backup[name]
            if wmode is None or wmode == "bf16":
                p.copy_(cpu_w.to(device=p.device, dtype=p.dtype))
            elif cpu_w.ndim == 3:
                for s in range(0, cpu_w.shape[0], 4):
                    chunk = cpu_w[s : s + 4].to(device=p.device, dtype=torch.float32)
                    p[s : s + 4].copy_(quantize_general(chunk, wmode).to(p.dtype))
            else:
                chunk = cpu_w.to(device=p.device, dtype=torch.float32)
                p.copy_(quantize_general(chunk, wmode).to(p.dtype))
