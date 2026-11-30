"""Instrumentation, recording, and surgical counterfactual intervention harness for Inkling 2 Mini.

Supports:
- Exact forward-pass parity check against unmodified Inkling2LoopForCausalLM
- Recording per-layer/per-loop attention & MoE outputs, block sums (v0..v4), RMS-normalized
  activations, cross-loop routing logits/weights (s2, s3, beta2, beta3), coordinate-wise
  gap contributions, and Block 4 (coda) depth-wise attention weights.
- Counterfactual interventions on arbitrary coordinate sets (e.g. [2027], top-5 outliers,
  random controls) across specific loops and mechanistic pathways:
    * block3_raw: modify v3^[t] pre-RMSNorm (changes both coordinate & RMSNorm denominator)
    * block3_post_rms: modify v_hat_3^[t] post-RMSNorm (preserves scale of other 2303 dims)
    * crossloop_keys_only: modify ONLY keys in message_input (isolates routing beta2/beta3)
    * crossloop_values_only: modify ONLY values in message_input (freezes beta2/beta3 clean)
    * crossloop_gate_only: modify ONLY the message entering gate down_proj (freezes beta & linear value)
    * crossloop_stream_only: modify ONLY the linear gain*m term (freezes beta & gate weights)
    * crossloop_beta_override: directly set beta3 (e.g. 0.0, 0.5, 1.0, or swap beta2<->beta3)
    * block2_inject: inject Block 3's coordinate value into Block 2 (full / keys_only / values_only)
    * coda_v3_raw / coda_v3_post_rms / coda_keys_only / coda_values_only: intervene on Loop 3's
      v3^[3] entering Block 4 (coda) and final_input (tests Loop 3 "cleanup" hypothesis!)
    * layer17_out: directly intervene on Layer 17 (Goodfire Layer 18) attn/mlp output on target loops
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopBlockAttentionResidual,
    Inkling2LoopMessageGate,
    get_relative_distance,
)


def unweighted_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x_f = x.float()
    return x_f * torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + eps)


def apply_coord_op(
    x: torch.Tensor,
    dims: list[int],
    op: str,
    value: float | torch.Tensor = 0.0,
    ref: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply an out-of-place coordinate intervention along the last dimension of x."""
    out = x.clone()
    idx = torch.tensor(dims, dtype=torch.long, device=x.device)
    if op == "zero":
        out.index_fill_(-1, idx, 0.0)
    elif op == "scale":
        out[..., idx] = out[..., idx] * float(value)
    elif op == "set_const":
        if isinstance(value, torch.Tensor):
            out[..., idx] = value.to(device=x.device, dtype=x.dtype)
        else:
            out[..., idx] = float(value)
    elif op == "add":
        if isinstance(value, torch.Tensor):
            out[..., idx] = out[..., idx] + value.to(device=x.device, dtype=x.dtype)
        else:
            out[..., idx] = out[..., idx] + float(value)
    elif op == "copy_from_ref":
        assert ref is not None
        out[..., idx] = ref.to(device=x.device, dtype=x.dtype)[..., idx]
    elif op == "mean_ablate":
        # Replace each dim with its mean across (batch, seq_len)
        mean_vals = out[..., idx].mean(dim=(0, 1), keepdim=True)
        out[..., idx] = mean_vals.expand_as(out[..., idx])
    else:
        raise ValueError(f"Unknown op: {op}")
    return out


@dataclass
class InterventionSpec:
    """Specifies a surgical counterfactual intervention."""

    mode: str = "none"
    # Target coordinates (e.g. [2027])
    dims: list[int] = field(default_factory=lambda: [2027])
    # Which source loop outputs to intervene on:
    # 0 = end of Loop 1 (read by Loop 2)
    # 1 = end of Loop 2 (read by Loop 3)
    # 2 = end of Loop 3 (read by Block 4 / Coda)
    source_loops: set[int] = field(default_factory=lambda: {0, 1})
    # Operation: "zero", "scale", "set_const", "add", "mean_ablate", "copy_from_loop0",
    # "copy_from_b3_to_b2", "beta_set", "beta_swap", "beta_shift"
    op: str = "zero"
    value: float = 0.0
    # Whether to intervene before or after RMSNorm (for keys_only / values_only / block3)
    post_rms: bool = True
    # Optional filter: only apply to specific loop_layer_idx (0..11) or heads (0=Q,1=K,2=V,3=MLP)
    target_loop_layers: set[int] | None = None
    target_heads: set[int] | None = None
    # For layer17_out mode: "attn", "mlp", or "both"
    sublayer: str = "both"
    # For coda modes: whether to affect block 4 layers, final_input, or both
    coda_include_final: bool = True


@dataclass
class ForwardTrace:
    """Stores recorded activations and attention weights from a forward pass."""

    # Per (loop_idx, layer_idx) dicts of tensors (detached, cpu, float32)
    # loop_idx is -1 for prelude (layers 0..5) and coda (layers 18..23), 0/1/2 for core loops
    attn_out_d: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    mlp_out_d: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    # Full RMS-normalized block sums: keys "v0", "v1", "v2_L0", "v3_L0", "v2_L1", "v3_L1", "v2_L2", "v3_L2", "v4"
    block_sums_raw: dict[str, torch.Tensor] = field(default_factory=dict)
    block_sums_rms: dict[str, torch.Tensor] = field(default_factory=dict)
    # Cross-loop attention weights beta3: shape (B, T, 12, 4) for target loop_idx in {1, 2}
    beta3: dict[int, torch.Tensor] = field(default_factory=dict)
    # Cross-loop logit gap s3 - s2: shape (B, T, 12, 4) for target loop_idx in {1, 2}
    logit_gap: dict[int, torch.Tensor] = field(default_factory=dict)
    # Coda (Block 4) depth-wise attention weights over [v0, v1, v2_L2, v3_L2, partial_v4]
    coda_attn_alpha: dict[int, torch.Tensor] = field(default_factory=dict)
    coda_mlp_alpha: dict[int, torch.Tensor] = field(default_factory=dict)
    final_alpha: torch.Tensor | None = None
    # Optional per-layer full RMS-normalized layer output norms for outlier discovery
    layer_rms_d2027: dict[tuple[int, int], dict[str, float]] = field(default_factory=dict)


def _compute_message_with_intervention(
    message_input_module,
    previous_block_states: torch.Tensor,
    previous_hidden_states: torch.Tensor,
    loop_layer_idx: int,
    source_loop_idx: int,
    spec: InterventionSpec | None,
    saved_loop0_v3: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Computes cross-loop messages with optional surgical intervention.

    Returns:
        messages: (B, T, 4, D)
        beta3: (B, T, 4) attention weight on Block 3
        gap: (B, T, 4) logit gap s3 - s2
        aux_stream_messages: optional (B, T, 4, D) when splitting gate_only vs stream_only
    """
    dev = message_input_module.query.device
    v2 = previous_block_states.to(dev).float()  # (B, T, 1, D)
    v3 = previous_hidden_states.to(dev).float().unsqueeze(-2)  # (B, T, 1, D)
    raw_stacked = torch.cat([v2, v3], dim=-2)  # (B, T, 2, D), index 0 = B2, index 1 = B3
    clean_normed = unweighted_rms_norm(raw_stacked, eps=message_input_module.norm.eps)

    hidden_size = clean_normed.shape[-1]
    scale = hidden_size**-0.5
    query_states = message_input_module.query[loop_layer_idx].float()  # (4, D)
    # (B, T, 4, D)
    q_exp = query_states.expand(*clean_normed.shape[:-2], -1, -1)

    active = (
        spec is not None
        and spec.mode != "none"
        and source_loop_idx in spec.source_loops
        and (spec.target_loop_layers is None or loop_layer_idx in spec.target_loop_layers)
    )

    k_states = clean_normed
    v_states = clean_normed
    aux_stream_messages = None

    def _modify_b3(tensor_2: torch.Tensor, post_rms: bool) -> torch.Tensor:
        # tensor_2 is (B, T, 2, D) either raw or post-rms
        ref_t = None
        op = spec.op
        if op == "copy_from_loop0":
            assert saved_loop0_v3 is not None
            ref_src = saved_loop0_v3.to(dev).float()
            if post_rms:
                ref_t = unweighted_rms_norm(ref_src, eps=message_input_module.norm.eps)
            else:
                ref_t = ref_src
            op = "copy_from_ref"
        b3_mod = apply_coord_op(tensor_2[..., 1, :], spec.dims, op, spec.value, ref=ref_t)
        out = torch.stack([tensor_2[..., 0, :], b3_mod], dim=-2)
        if not post_rms:
            out = unweighted_rms_norm(out, eps=message_input_module.norm.eps)
        return out

    def _modify_b2_from_b3(tensor_2: torch.Tensor, post_rms: bool) -> torch.Tensor:
        b2_mod = apply_coord_op(
            tensor_2[..., 0, :], spec.dims, "copy_from_ref", 0.0, ref=tensor_2[..., 1, :]
        )
        out = torch.stack([b2_mod, tensor_2[..., 1, :]], dim=-2)
        if not post_rms:
            out = unweighted_rms_norm(out, eps=message_input_module.norm.eps)
        return out

    if active:
        mode = spec.mode
        if mode == "block3_raw":
            mod = _modify_b3(raw_stacked, post_rms=False)
            k_states = mod
            v_states = mod
        elif mode == "block3_post_rms":
            mod = _modify_b3(clean_normed, post_rms=True)
            k_states = mod
            v_states = mod
        elif mode == "crossloop_keys_only":
            k_states = _modify_b3(clean_normed if spec.post_rms else raw_stacked, post_rms=spec.post_rms)
        elif mode == "crossloop_values_only":
            v_states = _modify_b3(clean_normed if spec.post_rms else raw_stacked, post_rms=spec.post_rms)
        elif mode == "block2_inject":
            mod = _modify_b2_from_b3(clean_normed if spec.post_rms else raw_stacked, post_rms=spec.post_rms)
            k_states = mod
            v_states = mod
        elif mode == "block2_inject_keys_only":
            k_states = _modify_b2_from_b3(clean_normed if spec.post_rms else raw_stacked, post_rms=spec.post_rms)
        elif mode == "block2_inject_values_only":
            v_states = _modify_b2_from_b3(clean_normed if spec.post_rms else raw_stacked, post_rms=spec.post_rms)
        elif mode in ("crossloop_gate_only", "crossloop_stream_only"):
            # Keep k_states clean (beta unchanged); compute both clean & modified messages
            v_mod = _modify_b3(clean_normed if spec.post_rms else raw_stacked, post_rms=spec.post_rms)
            logits_c = torch.matmul(q_exp, clean_normed.transpose(-2, -1)) * scale
            beta_c = F.softmax(logits_c, dim=-1)
            msg_clean = torch.matmul(beta_c, clean_normed)
            msg_mod = torch.matmul(beta_c, v_mod)
            gap_c = logits_c[..., 1] - logits_c[..., 0]
            if mode == "crossloop_gate_only":
                # gate receives msg_mod, stream receives msg_clean
                return msg_mod, beta_c[..., 1], gap_c, msg_clean
            else:
                # gate receives msg_clean, stream receives msg_mod
                return msg_clean, beta_c[..., 1], gap_c, msg_mod

    logits = torch.matmul(q_exp, k_states.transpose(-2, -1)) * scale  # (B, T, 4, 2)
    beta = F.softmax(logits, dim=-1)

    if active and spec.mode == "crossloop_beta_override":
        beta = beta.clone()
        head_slice = (
            list(spec.target_heads) if spec.target_heads is not None else [0, 1, 2, 3]
        )
        for h in head_slice:
            if spec.op == "beta_set":
                b3_val = float(spec.value)
                beta[..., h, 1] = b3_val
                beta[..., h, 0] = 1.0 - b3_val
            elif spec.op == "beta_swap":
                b2_old = beta[..., h, 0].clone()
                b3_old = beta[..., h, 1].clone()
                beta[..., h, 0] = b3_old
                beta[..., h, 1] = b2_old
            elif spec.op == "beta_shift":
                # Add constant to s3 - s2 logit gap
                logits_mod = logits[..., h, :].clone()
                logits_mod[..., 1] = logits_mod[..., 1] + float(spec.value)
                beta[..., h, :] = F.softmax(logits_mod, dim=-1)
            else:
                raise ValueError(f"Unknown beta_override op: {spec.op}")

    # If target_heads is set for non-beta modes, revert non-target heads to clean
    if active and spec.target_heads is not None and spec.mode != "crossloop_beta_override":
        clean_logits = torch.matmul(q_exp, clean_normed.transpose(-2, -1)) * scale
        clean_beta = F.softmax(clean_logits, dim=-1)
        clean_msg = torch.matmul(clean_beta, clean_normed)
        mod_msg = torch.matmul(beta, v_states)
        messages = clean_msg.clone()
        out_beta = clean_beta.clone()
        out_logits = clean_logits.clone()
        for h in spec.target_heads:
            messages[..., h, :] = mod_msg[..., h, :]
            out_beta[..., h, :] = beta[..., h, :]
            out_logits[..., h, :] = logits[..., h, :]
        gap = out_logits[..., 1] - out_logits[..., 0]
        return messages, out_beta[..., 1], gap, aux_stream_messages

    messages = torch.matmul(beta, v_states)
    gap = logits[..., 1] - logits[..., 0]
    return messages, beta[..., 1], gap, aux_stream_messages


@contextmanager
def _patch_message_gates_for_split(layer, aux_stream_messages: torch.Tensor | None):
    """Temporarily allows MessageGate to use `message` for the gate and `aux_msg` for the linear stream."""
    if aux_stream_messages is None:
        yield
        return

    gate_names = ["q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"]
    aux_list = aux_stream_messages.unbind(-2)
    originals = {}

    for name, aux_m in zip(gate_names, aux_list):
        gate_mod: Inkling2LoopMessageGate = getattr(layer, name)
        originals[name] = gate_mod.forward

        def make_fwd(mod, stream_msg):
            def custom_fwd(hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
                dev = mod.down_proj.weight.device
                hs_f = hidden_states.to(dev).float()
                msg_f = message.to(dev).float()
                s_msg_f = stream_msg.to(device=dev, dtype=torch.float32)
                gate_in = torch.cat([mod.norm(hs_f), mod.norm(msg_f)], dim=-1)
                z = mod.down_proj(gate_in.to(mod.down_proj.weight.dtype)).float()
                forget_gate = torch.tanh(mod.forget_gate_proj(z))
                message_gate = torch.tanh(mod.message_gate_proj(z))
                return (1 - forget_gate) * hs_f + message_gate * s_msg_f

            return custom_fwd

        gate_mod.forward = make_fwd(gate_mod, aux_m)

    try:
        yield
    finally:
        for name, orig in originals.items():
            getattr(layer, name).forward = orig


@contextmanager
def _patch_coda_block_attn_res(
    text_model,
    spec: InterventionSpec | None,
    trace: ForwardTrace | None,
    saved_loop0_v3: torch.Tensor | None,
):
    """Temporarily wraps Block 4 (layers 18..23) and final_input BlockAttentionResidual modules
    to record coda depth-wise attention weights and/or perform keys-only / values-only / post-rms
    interventions on v3^[3] (which sits at block index 3!)."""
    need_coda_interv = (
        spec is not None
        and spec.mode in ("coda_v3_post_rms", "coda_keys_only", "coda_values_only")
        and 2 in spec.source_loops
    )
    need_record = trace is not None
    if not need_coda_interv and not need_record:
        yield
        return

    originals = []

    def wrap_bar(mod: Inkling2LoopBlockAttentionResidual, tag: str, layer_idx: int, v3_slot: int):
        orig_fwd = mod.forward
        originals.append((mod, orig_fwd))

        def custom_fwd(block_states: torch.Tensor, partial_block_states: torch.Tensor):
            dev = mod.query.device
            block_states = block_states.to(dev)
            partial_block_states = partial_block_states.to(dev)
            stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
            clean_normed = unweighted_rms_norm(stacked, eps=mod.norm.eps)
            k_states = clean_normed
            v_states = clean_normed

            if need_coda_interv and (tag != "final" or spec.coda_include_final):
                # v3^[3] is at index 3 (either partial_block_states for layer 18 attn_input,
                # or block_states[..., 3, :] for layer 18 mlp_input and layers 19..23 & final_input!)
                ref_t = None
                op = spec.op
                if op == "copy_from_loop0":
                    assert saved_loop0_v3 is not None
                    ref_src = saved_loop0_v3.to(stacked.device).float()
                    ref_t = unweighted_rms_norm(ref_src, eps=mod.norm.eps) if spec.post_rms else ref_src
                    op = "copy_from_ref"

                if spec.post_rms:
                    mod_normed = clean_normed.clone()
                    mod_normed[..., v3_slot, :] = apply_coord_op(
                        clean_normed[..., v3_slot, :], spec.dims, op, spec.value, ref=ref_t
                    )
                else:
                    mod_raw = stacked.clone()
                    mod_raw[..., v3_slot, :] = apply_coord_op(
                        stacked[..., v3_slot, :], spec.dims, op, spec.value, ref=ref_t
                    )
                    mod_normed = unweighted_rms_norm(mod_raw, eps=mod.norm.eps)

                if spec.mode == "coda_v3_post_rms":
                    k_states = mod_normed
                    v_states = mod_normed
                elif spec.mode == "coda_keys_only":
                    k_states = mod_normed
                elif spec.mode == "coda_values_only":
                    v_states = mod_normed

            hidden_size = clean_normed.shape[-1]
            query_states = mod.query.float().view(-1, hidden_size).expand(*clean_normed.shape[:-2], -1, -1)
            logits = torch.matmul(query_states, k_states.transpose(-2, -1)) * (hidden_size**-0.5)
            alpha = F.softmax(logits, dim=-1)
            if need_record:
                a_cpu = alpha.detach().cpu()
                if tag == "attn":
                    trace.coda_attn_alpha[layer_idx] = a_cpu
                elif tag == "mlp":
                    trace.coda_mlp_alpha[layer_idx] = a_cpu
                elif tag == "final":
                    trace.final_alpha = a_cpu
            out = torch.matmul(alpha, v_states)
            return out.unbind(-2)

        mod.forward = custom_fwd

    for l_idx in range(18, 24):
        layer = text_model.layers[l_idx]
        if layer.attention_input is not None:
            wrap_bar(layer.attention_input, "attn", l_idx, v3_slot=3)
        wrap_bar(layer.mlp_input, "mlp", l_idx, v3_slot=3)
    wrap_bar(text_model.final_input, "final", 24, v3_slot=3)

    try:
        yield
    finally:
        for mod, orig_fwd in originals:
            mod.forward = orig_fwd


@contextmanager
def patch_text_model(
    causal_lm,
    spec: InterventionSpec | None = None,
    trace: ForwardTrace | None = None,
    record_sublayer_dim: int | None = 2027,
    record_full_blocks: bool = False,
):
    """Context manager that patches Inkling2LoopTextModel.forward for exact instrumentation & intervention.

    Works seamlessly with both single forward passes and `model.generate(...)`!
    """
    text_model = causal_lm.model
    orig_forward = text_model.forward

    # Optional lightweight hooks to record sublayer outputs on coordinate `record_sublayer_dim`
    # and/or intervene directly on Layer 17's attn/mlp output.
    current_loop_state = {"loop_idx": -1}
    hook_handles = []

    if trace is not None and record_sublayer_dim is not None:
        for l_idx, layer in enumerate(text_model.layers):
            def make_rec_hook(li, is_attn):
                def _hook(mod, inp, out):
                    val = out[..., record_sublayer_dim].detach().float().cpu()
                    key = (current_loop_state["loop_idx"], li)
                    if is_attn:
                        trace.attn_out_d[key] = val
                    else:
                        trace.mlp_out_d[key] = val
                return _hook

            hook_handles.append(layer.post_attention_convolution.register_forward_hook(make_rec_hook(l_idx, True)))
            hook_handles.append(layer.post_mlp_convolution.register_forward_hook(make_rec_hook(l_idx, False)))

    if spec is not None and spec.mode == "layer17_out":
        layer17 = text_model.layers[17]

        def make_l17_hook(sub_name):
            def _hook(mod, inp, out):
                if current_loop_state["loop_idx"] in spec.source_loops:
                    if spec.sublayer in ("both", sub_name):
                        return apply_coord_op(out, spec.dims, spec.op, spec.value)
                return out

            return _hook

        hook_handles.append(layer17.post_attention_convolution.register_forward_hook(make_l17_hook("attn")))
        hook_handles.append(layer17.post_mlp_convolution.register_forward_hook(make_l17_hook("mlp")))

    def custom_forward(
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ) -> MoeModelOutputWithPast:
        # Handle deprecated past_key_values kwarg if passed by generate()
        if "past_key_values" in kwargs and cache is None:
            cache = kwargs.pop("past_key_values")

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = text_model.embed_tokens(input_ids)

        if use_cache and cache is None:
            cache = DynamicCache(config=text_model.config)

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": text_model.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }
        relative_distance_mapping = {
            "full_attention": get_relative_distance(inputs_embeds, cache, is_sliding=False),
            "sliding_attention": get_relative_distance(inputs_embeds, cache, is_sliding=True),
        }

        loop_start = text_model.config.loop_layer_index_start
        loop_end = text_model.config.loop_layer_index_end
        num_loop_layers = loop_end - loop_start

        if cache is not None and len(cache.layers) == text_model.config.num_hidden_layers:
            loop_cache_layers = cache.layers[loop_start:loop_end]
            cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (text_model.config.loop_num_passes - 1)]

        hidden_states = inputs_embeds
        block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])

        def _record_block(name: str, tensor: torch.Tensor):
            if trace is not None and record_full_blocks:
                t_f = tensor.detach().float()
                trace.block_sums_raw[name] = t_f.cpu()
                trace.block_sums_rms[name] = unweighted_rms_norm(t_f).cpu()

        _record_block("v0", hidden_states)

        # --- Prelude (Block 1: layers 0..5) ---
        current_loop_state["loop_idx"] = -1
        for decoder_layer in text_model.layers[:loop_start]:
            new_hidden_states = decoder_layer(
                hidden_states,
                block_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=cache,
                position_ids=position_ids,
                **kwargs,
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states

        _record_block("v1", hidden_states)
        pre_loop_hidden_states, pre_loop_block_states = hidden_states, block_states
        num_pre_loop_blocks = pre_loop_block_states.shape[-2]

        # --- Loop 1 (loop_idx = 0) ---
        current_loop_state["loop_idx"] = 0
        for decoder_layer in text_model.layers[loop_start:loop_end]:
            new_hidden_states = decoder_layer(
                hidden_states,
                block_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=cache,
                position_ids=position_ids,
                **kwargs,
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states

        saved_loop0_v3 = hidden_states.detach().clone()
        _record_block("v2_L0", block_states[..., -1, :])
        _record_block("v3_L0", hidden_states)

        # --- Loop 2 (loop_idx = 1) and Loop 3 (loop_idx = 2) ---
        for loop_idx in range(1, text_model.config.loop_num_passes):
            current_loop_state["loop_idx"] = loop_idx
            source_loop_idx = loop_idx - 1  # 0 for Loop 2, 1 for Loop 3

            previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]
            previous_hidden_states = hidden_states
            hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states

            cache_offset = text_model.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
            beta3_list = []
            gap_list = []

            for loop_layer_idx, decoder_layer in enumerate(text_model.layers[loop_start:loop_end]):
                messages, beta3_l, gap_l, aux_stream_msg = _compute_message_with_intervention(
                    text_model.message_input,
                    previous_block_states,
                    previous_hidden_states,
                    loop_layer_idx,
                    source_loop_idx=source_loop_idx,
                    spec=spec,
                    saved_loop0_v3=saved_loop0_v3,
                )
                if trace is not None:
                    beta3_list.append(beta3_l.detach().cpu())
                    gap_list.append(gap_l.detach().cpu())

                with _patch_message_gates_for_split(decoder_layer, aux_stream_msg):
                    new_hidden_states = decoder_layer(
                        hidden_states,
                        block_states,
                        messages.to(hidden_states.device),
                        attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                        relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                        conv_mask=causal_mask_mapping["linear_attention"],
                        cache=cache,
                        cache_offset=cache_offset,
                        position_ids=position_ids,
                        **kwargs,
                    )
                if decoder_layer.is_block_boundary:
                    block_states = torch.cat(
                        [block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2
                    )
                hidden_states = new_hidden_states

            if trace is not None:
                trace.beta3[loop_idx] = torch.stack(beta3_list, dim=-2)  # (B, T, 12, 4)
                trace.logit_gap[loop_idx] = torch.stack(gap_list, dim=-2)  # (B, T, 12, 4)

            _record_block(f"v2_L{loop_idx}", block_states[..., -1, :])
            _record_block(f"v3_L{loop_idx}", hidden_states)

        # Optional raw pre-RMSNorm intervention on v3^[3] entering Block 4 (Coda)
        if spec is not None and spec.mode == "coda_v3_raw" and 2 in spec.source_loops:
            ref_t = saved_loop0_v3 if spec.op == "copy_from_loop0" else None
            op = "copy_from_ref" if spec.op == "copy_from_loop0" else spec.op
            hidden_states = apply_coord_op(hidden_states, spec.dims, op, spec.value, ref=ref_t)

        # --- Coda (Block 4: layers 18..23) + final_input ---
        current_loop_state["loop_idx"] = -1
        with _patch_coda_block_attn_res(text_model, spec, trace, saved_loop0_v3):
            for decoder_layer in text_model.layers[loop_end:]:
                new_hidden_states = decoder_layer(
                    hidden_states,
                    block_states,
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                    relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=cache,
                    position_ids=position_ids,
                    **kwargs,
                )
                if decoder_layer.is_block_boundary:
                    block_states = torch.cat(
                        [block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2
                    )
                hidden_states = new_hidden_states

            _record_block("v4", hidden_states)
            hidden_states = text_model.final_input(block_states, hidden_states)[0]

        hidden_states = text_model.norm(hidden_states).to(inputs_embeds.dtype)
        return MoeModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache,
        )

    text_model.forward = custom_forward
    try:
        yield
    finally:
        text_model.forward = orig_forward
        for h in hook_handles:
            h.remove()


LOCAL_MODEL_DIR = "/homes/48/be/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195"


def load_inkling_model(device_map: str = "auto"):
    """Load Inkling-2-Mini text-only CausalLM in bf16 from local HF snapshot."""
    import os

    os.environ["HF_HOME"] = "/homes/48/be/hf"
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer, Inkling2LoopForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_DIR, local_files_only=True)
    model = Inkling2LoopForCausalLM.from_pretrained(
        LOCAL_MODEL_DIR,
        dtype=torch.bfloat16,
        device_map=device_map,
        local_files_only=True,
    )
    model.eval()
    return model, tokenizer


@torch.no_grad()
def evaluate_logits_metrics(
    clean_logits: torch.Tensor,
    mod_logits: torch.Tensor,
    input_ids: torch.Tensor,
) -> dict[str, float]:
    """Compute next-token NLL, delta-NLL, KL(clean || mod), and top-1 agreement."""
    # Shift for next-token prediction
    c_log = clean_logits[:, :-1, :].float()
    m_log = mod_logits[:, :-1, :].float()
    targets = input_ids[:, 1:].to(c_log.device)

    c_logp = F.log_softmax(c_log, dim=-1)
    m_logp = F.log_softmax(m_log, dim=-1)
    c_p = c_logp.exp()

    nll_clean = F.nll_loss(c_logp.reshape(-1, c_logp.size(-1)), targets.reshape(-1), reduction="mean").item()
    nll_mod = F.nll_loss(m_logp.reshape(-1, m_logp.size(-1)), targets.reshape(-1), reduction="mean").item()
    kl = (c_p * (c_logp - m_logp)).sum(dim=-1).mean().item()
    top1_agree = (c_log.argmax(dim=-1) == m_log.argmax(dim=-1)).float().mean().item()
    n_tok = targets.numel()
    return {
        "nll_clean": nll_clean,
        "nll_mod": nll_mod,
        "delta_nll": nll_mod - nll_clean,
        "kl": kl,
        "top1_agree": top1_agree,
        "n_tokens": n_tok,
    }
