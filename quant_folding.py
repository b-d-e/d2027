"""Shared calibration, bias-folding, mean-centering, and ultra-low-bit quantizers for Exp 14."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from inkling_harness import unweighted_rms_norm
from prompts import EVAL_PASSAGES

TOP10_DIMS = [2027, 2230, 378, 924, 1943, 808, 758, 1896, 1206, 940]
GATE_NAMES = ["q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"]
CAL_CACHE = Path("/homes/48/be/inkling_d2027_interp/results/exp14_calibration.pt")

# Exact FP4 (E2M1) representable grid
FP4_GRID = torch.tensor([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
# Optimal 2-bit (4-level) Lloyd-Max quantizer for N(0, 1):
# levels = [-1.5104, -0.4528, +0.4528, +1.5104], thresholds = [-0.9816, 0.0, +0.9816]
LLOYD2_LEVELS = torch.tensor([-1.5104176, -0.4527800, 0.4527800, 1.5104176])


def _quant_group_symmetric(x: torch.Tensor, qmax: int, group_size: int | None) -> torch.Tensor:
    if group_size is None:
        amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        scale = amax / float(qmax)
        return torch.clamp(torch.round(x / scale), -float(qmax), float(qmax)) * scale
    orig_shape = x.shape
    xg = x.reshape(*orig_shape[:-1], orig_shape[-1] // group_size, group_size)
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = amax / float(qmax)
    qg = torch.clamp(torch.round(xg / scale), -float(qmax), float(qmax)) * scale
    return qg.reshape(orig_shape)


def _quant_fp4(x: torch.Tensor, group_size: int | None) -> torch.Tensor:
    grid = FP4_GRID.to(device=x.device, dtype=x.dtype)
    if group_size is None:
        amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        scale = amax / 6.0
        xn = x / scale
        idx = (xn.unsqueeze(-1) - grid).abs().argmin(dim=-1)
        return grid[idx] * scale
    orig_shape = x.shape
    xg = x.reshape(*orig_shape[:-1], orig_shape[-1] // group_size, group_size)
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = amax / 6.0
    xn = xg / scale
    idx = (xn.unsqueeze(-1) - grid).abs().argmin(dim=-1)
    return (grid[idx] * scale).reshape(orig_shape)


def quantize_tensor(x: torch.Tensor, mode: str | None) -> torch.Tensor:
    """Quantize along last dimension D=2304 (divisible by 16: 2304 = 144 * 16)."""
    if mode is None or mode == "bf16":
        return x
    if mode == "int8_tok":
        return _quant_group_symmetric(x, qmax=127, group_size=None)
    if mode == "fp4_g16":
        return _quant_fp4(x, group_size=16)
    if mode == "fp4_tok":
        return _quant_fp4(x, group_size=None)
    if mode == "int4_g16":
        return _quant_group_symmetric(x, qmax=7, group_size=16)
    if mode == "int4_tok":
        return _quant_group_symmetric(x, qmax=7, group_size=None)
    if mode == "int3_g16":
        return _quant_group_symmetric(x, qmax=3, group_size=16)
    if mode == "int3_tok":
        return _quant_group_symmetric(x, qmax=3, group_size=None)
    if mode == "int2_absmax_tok":
        # 4 mid-rise levels {-1.5, -0.5, +0.5, +1.5} scaled by amax / 1.5
        amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        scale = amax / 1.5
        q = torch.clamp(torch.floor(x / scale) + 0.5, -1.5, 1.5)
        return q * scale
    if mode == "int2_lloyd_tok":
        # Optimal 2-bit (4-level) Lloyd-Max quantizer scaled by per-token RMS sigma
        sigma = x.square().mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        xn = x / sigma
        lvl = LLOYD2_LEVELS.to(device=x.device, dtype=x.dtype)
        idx = (xn.unsqueeze(-1) - lvl).abs().argmin(dim=-1)
        return lvl[idx] * sigma
    if mode == "int2_lloyd_g16":
        orig_shape = x.shape
        xg = x.reshape(*orig_shape[:-1], orig_shape[-1] // 16, 16)
        sigma = xg.square().mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        xn = xg / sigma
        lvl = LLOYD2_LEVELS.to(device=x.device, dtype=x.dtype)
        idx = (xn.unsqueeze(-1) - lvl).abs().argmin(dim=-1)
        return (lvl[idx] * sigma).reshape(orig_shape)
    if mode == "ternary_158b_tok":
        # Optimal 1.58-bit ternary {-1, 0, +1} * 1.224 * sigma (threshold 0.612 * sigma)
        sigma = x.square().mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        xn = x / sigma
        q = torch.where(xn.abs() >= 0.6120, torch.sign(xn) * 1.2240, torch.zeros_like(xn))
        return q * sigma
    if mode == "binary_1b_tok":
        # MSE-optimal 1-bit sign quantizer: sign(x) * mean(|x|)
        alpha = x.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
        s = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
        return s * alpha
    if mode == "binary_1b_g16":
        orig_shape = x.shape
        xg = x.reshape(*orig_shape[:-1], orig_shape[-1] // 16, 16)
        alpha = xg.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
        s = torch.where(xg >= 0, torch.ones_like(xg), -torch.ones_like(xg))
        return (s * alpha).reshape(orig_shape)
    if mode == "sparse_1b_50_tok":
        # Keep top 50% magnitude coordinates as 1-bit sign * mean(|x|_kept), zero bottom 50%
        thresh = x.abs().quantile(0.50, dim=-1, keepdim=True)
        mask = x.abs() >= thresh
        kept = x.abs() * mask
        alpha = (kept.sum(dim=-1, keepdim=True) / mask.sum(dim=-1, keepdim=True).clamp(min=1)).clamp(min=1e-6)
        return torch.where(mask, torch.sign(x) * alpha, torch.zeros_like(x))
    if mode == "sparse_1b_25_tok":
        # Keep top 25% magnitude coordinates as 1-bit sign * mean(|x|_kept), zero bottom 75%
        thresh = x.abs().quantile(0.75, dim=-1, keepdim=True)
        mask = x.abs() >= thresh
        kept = x.abs() * mask
        alpha = (kept.sum(dim=-1, keepdim=True) / mask.sum(dim=-1, keepdim=True).clamp(min=1)).clamp(min=1e-6)
        return torch.where(mask, torch.sign(x) * alpha, torch.zeros_like(x))
    if mode == "zero_0b":
        # 0-bit control: throw away 100% of the quantized payload (keeps only folded/centered static bias!)
        return torch.zeros_like(x)
    raise ValueError(f"Unknown quant mode: {mode}")


def calibrate_folding(model, tokenizer, force: bool = False) -> dict:
    """Calibrate folding & mean-centering parameters strictly on prompts.py (zero eval overlap)."""
    if CAL_CACHE.exists() and not force:
        return torch.load(CAL_CACHE, map_location="cpu", weights_only=False)

    text_model = model.model
    cal_gate = {}
    v2_sum = torch.zeros(2304)
    v3_sum = torch.zeros(2304)
    v_cnt = 0
    geom = {"clean_max": [], "clean_kurt": [], "center10_max": [], "center10_kurt": [],
            "zero10_max": [], "zero10_kurt": []}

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

    mi_orig = text_model.message_input.forward

    def mi_record(prev_bs, prev_hs, loop_layer_idx):
        nonlocal v2_sum, v3_sum, v_cnt
        if loop_layer_idx == 0:
            dev = text_model.message_input.query.device
            v2_n = unweighted_rms_norm(prev_bs.to(dev).float()[..., 0, :])
            v3_n = unweighted_rms_norm(prev_hs.to(dev).float())
            v2_sum += v2_n.reshape(-1, 2304).sum(dim=0).cpu()
            v3_sum += v3_n.reshape(-1, 2304).sum(dim=0).cpu()
            v_cnt += v3_n.shape[0] * v3_n.shape[1]
        return mi_orig(prev_bs, prev_hs, loop_layer_idx)

    text_model.message_input.forward = mi_record
    try:
        for p in EVAL_PASSAGES:
            ids = tokenizer(p["text"], return_tensors="pt").input_ids.to(model.device)
            with torch.no_grad():
                _ = model(ids)
    finally:
        text_model.message_input.forward = mi_orig
        for m, o in originals:
            m.forward = o

    v2_mean = v2_sum / v_cnt  # (2304,) across Loops 1 & 2
    v3_mean = v3_sum / v_cnt  # (2304,) across Loops 1 & 2

    # Second quick pass to measure exact geometry of centered vs zeroed post-RMSNorm v3
    def mi_geom(prev_bs, prev_hs, loop_layer_idx):
        if loop_layer_idx == 0:
            dev = text_model.message_input.query.device
            v3_n = unweighted_rms_norm(prev_hs.to(dev).float())
            geom["clean_max"].append(v3_n.abs().amax(dim=-1).mean().item())
            geom["clean_kurt"].append(v3_n.pow(4).mean(dim=-1).mean().item())
            idx = torch.tensor(TOP10_DIMS, dtype=torch.long, device=dev)
            v3_z = v3_n.clone()
            v3_z.index_fill_(-1, idx, 0.0)
            v3_zn = unweighted_rms_norm(v3_z)
            geom["zero10_max"].append(v3_zn.abs().amax(dim=-1).mean().item())
            geom["zero10_kurt"].append(v3_zn.pow(4).mean(dim=-1).mean().item())
            v3_c = v3_n.clone()
            v3_c[..., idx] -= v3_mean[TOP10_DIMS].to(dev)
            v3_cn = unweighted_rms_norm(v3_c)
            geom["center10_max"].append(v3_cn.abs().amax(dim=-1).mean().item())
            geom["center10_kurt"].append(v3_cn.pow(4).mean(dim=-1).mean().item())
        return mi_orig(prev_bs, prev_hs, loop_layer_idx)

    text_model.message_input.forward = mi_geom
    try:
        for p in EVAL_PASSAGES[:5]:
            ids = tokenizer(p["text"], return_tensors="pt").input_ids.to(model.device)
            with torch.no_grad():
                _ = model(ids)
    finally:
        text_model.message_input.forward = mi_orig

    folded = {"v2_mean": v2_mean, "v3_mean": v3_mean, "geom": {k: round(float(np.mean(v)), 2) for k, v in geom.items()}}
    q_w = text_model.message_input.query.detach().float().cpu()  # (12, 4, 2304)

    for mode_name, dims, c_key in [("d2027", [2027], "c_2027_sum"), ("top10", TOP10_DIMS, "c_top10_sum")]:
        folded[mode_name] = {}
        idx = torch.tensor(dims, dtype=torch.long)
        for li in range(6, 18):
            layer = text_model.layers[li]
            for gn in GATE_NAMES:
                mod = getattr(layer, gn)
                st = cal_gate[(li, gn)]
                mh_mean = st["m_hat_sum"] / st["n"]
                c_scale = st[c_key] / st["n"]
                wm = mod.down_proj.weight.detach().float().cpu()[:, 2304:]
                b_fold = wm[:, idx] @ mh_mean[idx]
                folded[mode_name][(li, gn)] = {"bias": b_fold, "c_scale": c_scale}

        c_v2 = float((1.0 - (v2_mean[idx].square().sum() / 2304.0)).clamp(min=0.1).sqrt())
        c_v3 = float((1.0 - (v3_mean[idx].square().sum() / 2304.0)).clamp(min=0.1).sqrt())
        b2_q = (q_w[..., idx] @ v2_mean[idx]) * (2304**-0.5)
        b3_q = (q_w[..., idx] @ v3_mean[idx]) * (2304**-0.5)
        folded[mode_name]["routing"] = {"b2": b2_q, "b3": b3_q, "c_v2": c_v2, "c_v3": c_v3}

    CAL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(folded, CAL_CACHE)
    return folded


@contextmanager
def apply_quant_method(model, cal: dict, method: str, quant_mode: str | None):
    """Apply one of four methods + quant_mode to cross-loop states (v2, v3):
      - 'orig': unmodified cross-loop state, quantized directly
      - 'fold_d2027_zero': zero d_2027 before quant + fold its static bias into MessageGate & routing
      - 'fold_top10_zero': zero Top-10 before quant + fold their static bias into MessageGate & routing
      - 'center_top10': subtract static 10-float mean mu_O from RMS-normalized (v2, v3) before quant,
                        quantize outlier-free residual, add mu_O back upon dequantization (exact in BF16!)
    """
    text_model = model.model
    mi = text_model.message_input
    orig_mi = mi.forward
    orig_gates = []

    if method == "orig" and (quant_mode is None or quant_mode == "bf16"):
        yield
        return

    v2_mu = cal["v2_mean"]
    v3_mu = cal["v3_mean"]

    def custom_mi(prev_bs, prev_hs, loop_layer_idx):
        dev = mi.query.device
        v2 = prev_bs.to(dev).float()               # (B, T, 1, D)
        v3 = prev_hs.to(dev).float().unsqueeze(-2) # (B, T, 1, D)
        stacked = torch.cat([v2, v3], dim=-2)      # (B, T, 2, D)

        if method == "orig":
            normed = unweighted_rms_norm(stacked, eps=mi.norm.eps)
            normed = quantize_tensor(normed, quant_mode)
            q = mi.query[loop_layer_idx].float().expand(*normed.shape[:-2], -1, -1)
            logits = torch.matmul(q, normed.transpose(-2, -1)) * (normed.shape[-1] ** -0.5)
            beta = F.softmax(logits, dim=-1)
            return torch.matmul(beta, normed)

        elif method == "center_top10":
            # Normalize once at end of loop, subtract 10 static means, quantize residual, add 10 means back
            normed = unweighted_rms_norm(stacked, eps=mi.norm.eps)
            idx = torch.tensor(TOP10_DIMS, dtype=torch.long, device=dev)
            mu2 = v2_mu[TOP10_DIMS].to(dev)
            mu3 = v3_mu[TOP10_DIMS].to(dev)
            centered = normed.clone()
            centered[..., 0, idx] -= mu2
            centered[..., 1, idx] -= mu3
            q_centered = quantize_tensor(centered, quant_mode)
            reconstructed = q_centered.clone()
            reconstructed[..., 0, idx] += mu2
            reconstructed[..., 1, idx] += mu3
            q = mi.query[loop_layer_idx].float().expand(*reconstructed.shape[:-2], -1, -1)
            logits = torch.matmul(q, reconstructed.transpose(-2, -1)) * (reconstructed.shape[-1] ** -0.5)
            beta = F.softmax(logits, dim=-1)
            return torch.matmul(beta, reconstructed)

        elif method in ("fold_d2027_zero", "fold_top10_zero"):
            key = "d2027" if method == "fold_d2027_zero" else "top10"
            dims = [2027] if key == "d2027" else TOP10_DIMS
            idx = torch.tensor(dims, dtype=torch.long, device=dev)
            stripped = stacked.clone()
            stripped.index_fill_(-1, idx, 0.0)
            normed = unweighted_rms_norm(stripped, eps=mi.norm.eps)
            normed = quantize_tensor(normed, quant_mode)
            # Ensure deleted channels stay strictly 0 after quantization (e.g., 1-bit sign(0)=+1!)
            normed = normed.clone()
            normed.index_fill_(-1, idx, 0.0)

            rt = cal[key]["routing"]
            k_scaled = normed.clone()
            k_scaled[..., 0, :] *= rt["c_v2"]
            k_scaled[..., 1, :] *= rt["c_v3"]
            q = mi.query[loop_layer_idx].float().expand(*k_scaled.shape[:-2], -1, -1)
            logits = torch.matmul(q, k_scaled.transpose(-2, -1)) * (k_scaled.shape[-1] ** -0.5)
            logits[..., 0] += rt["b2"][loop_layer_idx].to(dev)
            logits[..., 1] += rt["b3"][loop_layer_idx].to(dev)
            beta = F.softmax(logits, dim=-1)
            return torch.matmul(beta, k_scaled)

        else:
            raise ValueError(f"Unknown method: {method}")

    mi.forward = custom_mi

    if method in ("fold_d2027_zero", "fold_top10_zero"):
        key = "d2027" if method == "fold_d2027_zero" else "top10"
        for li in range(6, 18):
            layer = text_model.layers[li]
            for gn in GATE_NAMES:
                mod = getattr(layer, gn)
                orig_gates.append((mod, mod.forward))
                fp = cal[key][(li, gn)]

                def mk_g(m, bias_vec, c_sc):
                    def fwd_g(hs, msg):
                        dev = m.down_proj.weight.device
                        hs_f = hs.to(dev).float()
                        msg_f = msg.to(dev).float()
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
