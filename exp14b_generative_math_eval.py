"""Exp 14B: Held-out Generative Math Capability Benchmark (MATH-500 + GSM8K) on GPUs 2,3.

Evaluates 64 real free-form generative math problems per condition (sorted by prompt length
for efficient batched generation, exact same batches across every condition):
  - MATH-500: 40 competition math problems (8 per difficulty level 1..5), graded via
    \\boxed{} extraction + SymPy symbolic equivalence / normalized string matching.
  - GSM8K: 24 test word problems, graded via exact final numeric extraction.

Compares original, fold_top10_zero, and center_top10 across BF16, FP4 (g16 & per-token),
INT4, 2-bit Lloyd-Max, 1-bit sign-only, and 0-bit control (+ T=1 baseline).
"""

import json
import re
import time
from pathlib import Path

import sympy as sp
import torch

from inkling_harness import load_inkling_model
from quant_folding import apply_quant_method, calibrate_folding

DATA_DIR = Path("/homes/48/be/inkling_d2027_interp/eval_data")
OUT_PATH = Path("/homes/48/be/inkling_d2027_interp/results/exp14b_generative_math.json")


def extract_boxed(text: str) -> str | None:
    """Extract content of the LAST \\boxed{...} with balanced brace matching."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip()


def normalize_math_str(s: str) -> str:
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\$", "").replace("$", "").replace(",", "")
    s = s.replace("\\!", "").replace("\\ ", "").replace(" ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\dfrac", r"\\frac", s)
    s = re.sub(r"\\tfrac", r"\\frac", s)
    s = s.rstrip(".")
    return s


def latex_to_sympy(s: str):
    s = normalize_math_str(s)
    # Convert \frac{a}{b} -> ((a)/(b)) iteratively for simple nested fractions
    for _ in range(4):
        s_new = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        if s_new == s:
            break
        s = s_new
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = s.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("^", "**")
    # Insert implicit multiplication like 3sqrt -> 3*sqrt, 2pi -> 2*pi
    s = re.sub(r"(\d)(sqrt|pi|[a-zA-Z])", r"\1*\2", s)
    try:
        return sp.sympify(s)
    except Exception:
        return None


def grade_math500(gen_text: str, gold: str) -> tuple[bool, str]:
    pred = extract_boxed(gen_text)
    if pred is None:
        # Fallback: last number or expression after 'answer is' / 'Answer:'
        m = re.findall(r"(?:final answer|answer is|answer:)\s*[:=]?\s*\$?([^\n\.$]+)", gen_text, flags=re.I)
        pred = m[-1].strip() if m else ""
    if not pred:
        return False, ""
    np_s = normalize_math_str(pred)
    ng_s = normalize_math_str(gold)
    if np_s.lower() == ng_s.lower():
        return True, pred
    ep = latex_to_sympy(pred)
    eg = latex_to_sympy(gold)
    if ep is not None and eg is not None:
        try:
            diff = sp.simplify(ep - eg)
            if diff == 0:
                return True, pred
            if abs(complex(diff.evalf())) < 1e-6:
                return True, pred
        except Exception:
            pass
    return False, pred


def extract_gsm8k_num(text: str) -> str | None:
    boxed = extract_boxed(text)
    if boxed is not None:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", boxed)
        if nums:
            return nums[-1].replace(",", "")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "")
    return None


def grade_gsm8k(gen_text: str, gold_answer_field: str) -> tuple[bool, str]:
    m = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", gold_answer_field)
    gold_num = m.group(1).replace(",", "") if m else ""
    pred = extract_gsm8k_num(gen_text)
    if not pred or not gold_num:
        return False, pred or ""
    try:
        return abs(float(pred) - float(gold_num)) < 1e-6, pred
    except Exception:
        return pred == gold_num, pred


def build_problems():
    # 1. MATH-500: balanced 6 per level (Levels 1..5) = 30 problems
    raw_m = json.loads((DATA_DIR / "math500_200.json").read_text())
    by_lvl = {lvl: [] for lvl in (1, 2, 3, 4, 5)}
    for r in raw_m:
        lvl = int(r["level"])
        if lvl in by_lvl and len(by_lvl[lvl]) < 6:
            by_lvl[lvl].append(r)
    math_probs = []
    for lvl in (1, 2, 3, 4, 5):
        for r in by_lvl[lvl]:
            prompt = (
                "<|message_system|><|content_text|>Thinking effort level: 0.0<|end_message|>"
                f"<|message_user|><|content_text|>Solve this problem concisely and put only your final answer inside \\boxed{{}}.\n\n{r['problem']}<|end_message|>"
                "<|message_model|><|content_text|>"
            )
            math_probs.append({"id": r["unique_id"], "level": lvl, "gold": r["answer"], "prompt": prompt})

    # 2. GSM8K: first 20 test problems
    raw_g = json.loads((DATA_DIR / "gsm8k_test.json").read_text())[:20]
    gsm_probs = []
    for i, r in enumerate(raw_g):
        prompt = (
            "<|message_system|><|content_text|>Thinking effort level: 0.0<|end_message|>"
            f"<|message_user|><|content_text|>Solve this word problem concisely and put your final numerical answer inside \\boxed{{}}.\n\n{r['question']}<|end_message|>"
            "<|message_model|><|content_text|>"
        )
        gsm_probs.append({"id": f"gsm8k_{i}", "gold": r["answer"], "prompt": prompt})

    return math_probs, gsm_probs


def run_batched_gen(model, tok, probs, max_new_tokens: int, batch_size: int):
    # Sort by token length to minimize padding, then restore original order
    indexed = sorted(
        [(i, len(tok.encode(p["prompt"], add_special_tokens=False)), p) for i, p in enumerate(probs)],
        key=lambda x: x[1],
    )
    outputs = [""] * len(probs)
    for start in range(0, len(indexed), batch_size):
        chunk = indexed[start : start + batch_size]
        texts = [c[2]["prompt"] for c in chunk]
        binp = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        plen = binp["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **binp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=[200006, 200010],
                pad_token_id=tok.pad_token_id,
            )
        for j, (orig_idx, _, _) in enumerate(chunk):
            raw = tok.decode(gen[j, plen:], skip_special_tokens=False)
            # If model emitted thinking then <|content_text|>, prefer text after <|content_text|>
            if "<|content_text|>" in raw:
                raw = raw.split("<|content_text|>")[-1]
            clean = re.sub(r"<\|[^|]+\|>", "", raw).strip()
            outputs[orig_idx] = clean
    return outputs


def main():
    t0 = time.time()
    print("Loading Inkling-2-Mini on GPUs 2,3...", flush=True)
    model, tok = load_inkling_model(device_map="auto")
    tok.padding_side = "left"
    cal = calibrate_folding(model, tok, force=False)
    math_probs, gsm_probs = build_problems()
    print(f"Loaded {len(math_probs)} MATH-500 + {len(gsm_probs)} GSM8K problems.", flush=True)

    conditions = [
        ("T1_clean_bf16", "orig", "bf16", 1),
        ("orig__bf16", "orig", "bf16", 3),
        ("fold_top10_zero__bf16", "fold_top10_zero", "bf16", 3),
        ("center_top10__bf16", "center_top10", "bf16", 3),
        ("orig__fp4_g16", "orig", "fp4_g16", 3),
        ("orig__fp4_tok", "orig", "fp4_tok", 3),
        ("fold_top10_zero__fp4_tok", "fold_top10_zero", "fp4_tok", 3),
        ("center_top10__fp4_tok", "center_top10", "fp4_tok", 3),
        ("orig__int2_lloyd_tok", "orig", "int2_lloyd_tok", 3),
        ("fold_top10_zero__int2_lloyd_tok", "fold_top10_zero", "int2_lloyd_tok", 3),
        ("center_top10__int2_lloyd_tok", "center_top10", "int2_lloyd_tok", 3),
        ("orig__binary_1b_tok", "orig", "binary_1b_tok", 3),
        ("fold_top10_zero__binary_1b_tok", "fold_top10_zero", "binary_1b_tok", 3),
        ("center_top10__binary_1b_tok", "center_top10", "binary_1b_tok", 3),
        ("orig__zero_0b", "orig", "zero_0b", 3),
        ("center_top10__zero_0b", "center_top10", "zero_0b", 3),
    ]

    results = {"n_math500": len(math_probs), "n_gsm8k": len(gsm_probs), "conditions": {}}

    for idx_c, (label, method, qmode, passes) in enumerate(conditions):
        tc = time.time()
        model.model.config.loop_num_passes = passes
        with apply_quant_method(model, cal, method, qmode):
            m_outs = run_batched_gen(model, tok, math_probs, max_new_tokens=192, batch_size=10)
            g_outs = run_batched_gen(model, tok, gsm_probs, max_new_tokens=160, batch_size=10)
        model.model.config.loop_num_passes = 3

        m_ok, m_by_lvl = 0, {str(l): [0, 0] for l in (1, 2, 3, 4, 5)}
        m_samples = []
        for p, txt in zip(math_probs, m_outs):
            ok, pred = grade_math500(txt, p["gold"])
            m_ok += int(ok)
            m_by_lvl[str(p["level"])][0] += int(ok)
            m_by_lvl[str(p["level"])][1] += 1
            m_samples.append({"id": p["id"], "level": p["level"], "gold": p["gold"], "pred": pred, "ok": ok})

        g_ok = 0
        g_samples = []
        for p, txt in zip(gsm_probs, g_outs):
            ok, pred = grade_gsm8k(txt, p["gold"])
            g_ok += int(ok)
            g_samples.append({"id": p["id"], "pred": pred, "ok": ok})

        row = {
            "method": method,
            "quant_mode": qmode,
            "loop_passes": passes,
            "math500_acc": round(100.0 * m_ok / len(math_probs), 2),
            "math500_by_level": {k: round(100.0 * v[0] / v[1], 1) for k, v in m_by_lvl.items()},
            "gsm8k_acc": round(100.0 * g_ok / len(gsm_probs), 2),
            "combined_acc": round(100.0 * (m_ok + g_ok) / (len(math_probs) + len(gsm_probs)), 2),
            "elapsed_s": round(time.time() - tc, 1),
            "math500_samples": m_samples[:10],
            "gsm8k_samples": g_samples[:10],
        }
        results["conditions"][label] = row
        OUT_PATH.write_text(json.dumps(results, indent=2))
        print(
            f"[{idx_c+1:2d}/{len(conditions)}] {label:32s} | MATH-500={row['math500_acc']:5.1f}% "
            f"(L1-5:{[row['math500_by_level'][str(l)] for l in range(1,6)]}) | "
            f"GSM8K={row['gsm8k_acc']:5.1f}% | Comb={row['combined_acc']:5.1f}% ({row['elapsed_s']:.0f}s)",
            flush=True,
        )

    print(f"Done in {time.time() - t0:.1f}s. Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
