"""Experiment 3 (sharded): Concise direct-answer counterfactual generations across 6 tasks."""

import argparse
import json
import time
from pathlib import Path

import torch

from inkling_harness import InterventionSpec, load_inkling_model, patch_text_model
from prompts import GEN_PROMPTS

OUT_DIR = Path("/homes/48/be/inkling_d2027_interp/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, choices=[0, 1], required=True)
    args = ap.parse_args()

    prompts_slice = GEN_PROMPTS[:3] if args.shard == 0 else GEN_PROMPTS[3:]

    t0 = time.time()
    model, tokenizer = load_inkling_model(device_map="auto")
    print(f"[shard {args.shard}] Loaded in {time.time() - t0:.1f}s", flush=True)

    stop_ids = [200006, 200010]  # <|content_model_end_sampling|>, <|end_message|>

    gen_conditions = [
        ("baseline_clean", None),
        ("d2027_postrms_zero", InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={0, 1}, op="zero")),
        ("d2027_postrms_flip", InterventionSpec(mode="block3_post_rms", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0)),
        ("d2027_keys_only_flip", InterventionSpec(mode="crossloop_keys_only", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("d2027_values_only_flip", InterventionSpec(mode="crossloop_values_only", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("d2027_gate_only_flip", InterventionSpec(mode="crossloop_gate_only", dims=[2027], source_loops={0, 1}, op="scale", value=-1.0, post_rms=True)),
        ("beta_force_0.0_all", InterventionSpec(mode="crossloop_beta_override", source_loops={0, 1}, op="beta_set", value=0.0)),
        ("L3_coda_copyL1_postrms", InterventionSpec(mode="coda_v3_post_rms", dims=[2027], source_loops={2}, op="copy_from_loop0", post_rms=True)),
    ]

    gen_results = {}
    for p in prompts_slice:
        pid = p["id"]
        gen_results[pid] = {"prompt": p["prompt"], "expected": p["expected"], "outputs": {}}
        formatted = (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            f"<|message_user|><|content_text|>{p['prompt']}<|end_message|>"
            "<|message_model|><|content_text|>"
        )
        input_ids = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
        in_len = input_ids.shape[1]
        print(f"\n=== [shard {args.shard}] Prompt: {pid} (expected='{p['expected']}') ===", flush=True)

        for cname, spec in gen_conditions:
            t_g = time.time()
            with patch_text_model(model, spec=spec, trace=None, record_sublayer_dim=None, record_full_blocks=False):
                out_ids = model.generate(
                    input_ids=input_ids,
                    max_new_tokens=96,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=stop_ids,
                )
            gen_text = tokenizer.decode(out_ids[0][in_len:], skip_special_tokens=True).strip()
            hit = p["expected"].lower() in gen_text.lower()
            gen_results[pid]["outputs"][cname] = {"text": gen_text, "expected_hit": hit, "n_new_tokens": int(out_ids.shape[1] - in_len)}
            short = gen_text.replace("\n", " ")[:120]
            print(f"  [{cname:24s}] hit={str(hit):5s} tok={out_ids.shape[1]-in_len:2d} ({time.time()-t_g:4.1f}s) | {short}", flush=True)

    out_path = OUT_DIR / f"exp3_gen_shard{args.shard}.json"
    with open(out_path, "w") as f:
        json.dump(gen_results, f, indent=2)
    print(f"[shard {args.shard}] Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
