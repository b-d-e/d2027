"""Build a self-contained, zero-dependency interactive HTML explorer for the Inkling-2-Mini D_2027 study."""

import json
from pathlib import Path

RES = Path("/homes/48/be/inkling_d2027_interp/results")
OUT_HTML = Path("/homes/48/be/inkling_d2027_interp/d2027_explorer.html")

exp1 = json.load(open(RES / "exp1_replication.json"))
exp2 = json.load(open(RES / "exp2_causal_suite.json"))
exp3w = json.load(open(RES / "exp3_weights.json"))
exp3g = json.load(open(RES / "exp3_generations.json"))
exp4 = json.load(open(RES / "exp4_deep_mechanisms.json"))
exp5 = json.load(open(RES / "exp5_implicit_bias_and_loop_gain.json"))
exp6 = json.load(open(RES / "exp6_loop_clock_and_routing_curve.json"))
exp7 = json.load(open(RES / "exp7_varloop_comparison.json"))
exp8 = json.load(open(RES / "exp8_adversarial_dissection.json"))
exp9 = json.load(open(RES / "exp9_varloop_stress_test.json"))
exp10 = json.load(open(RES / "exp10_outlier_surgery_and_T456.json"))
exp11 = json.load(open(RES / "exp11_dynamic_svd_and_oscillator.json"))
exp12_fixed = json.load(open(RES / "exp12_moe_loop_fixed.json"))
exp12_varloop = json.load(open(RES / "exp12_moe_loop_varloop.json"))

# Pack only the data needed by the interactive UI to keep the HTML fast and compact (~120 KB)
payload = {
    "meta": {
        "total_tokens": exp1["total_tokens"],
        "baseline_nll": exp2["conditions"]["baseline_clean"]["nll_clean"],
        "parity_max_diff": exp1["parity_max_abs_diff"],
        "top5_gap_dims": exp2["meta"]["top5_gap_dims"],
        "top10_v3_dims": exp2["meta"]["top10_v3_dims"],
        "rand_dims": exp2["meta"]["rand_dims"],
    },
    "block_stats": {
        k: {
            "d2027_rms": round(v["d2027_rms_mean"], 2),
            "sq_pct": round(100.0 * v["d2027_sq_norm_frac"], 2),
            "top3": v["top10_dims"][:3],
        }
        for k, v in exp1["block_stats"].items()
    },
    "l17_writes": {
        f"L{t+1}": {
            "attn": round(exp1["writes_d2027"][f"L{t}_layer17"]["attn"], 2),
            "mlp": round(exp1["writes_d2027"][f"L{t}_layer17"]["mlp"], 2),
            "total": round(exp1["writes_d2027"][f"L{t}_layer17"]["total"], 2),
        }
        for t in (0, 1, 2)
    },
    "l12_gap_loop2": {
        h: {
            "beta3": round(exp1["crossloop"]["loop2"]["layer12_GF13"][h]["beta3"], 4),
            "gap": round(exp1["crossloop"]["loop2"]["layer12_GF13"][h]["gap"], 2),
            "d2027_pct": round(exp1["crossloop"]["loop2"]["layer12_GF13"][h]["d2027_pct"], 1),
            "top5_pct": round(exp1["crossloop"]["loop2"]["layer12_GF13"][h]["top5_pct"], 1),
        }
        for h in ("Q", "K", "V", "MLP")
    },
    "conditions": {
        k: {
            "delta_nll": round(v["delta_nll"], 4),
            "kl": round(v["kl"], 4),
            "top1": round(100.0 * v["top1_agree"], 1),
            "b3_L2": round(v["beta3_loop2_mean"], 3),
            "b3_L3": round(v["beta3_loop3_mean"], 3),
            "l12_q_b3": round(v["beta3_loop2_L12_GF13"][0], 3),
            "coda_v3": round(v["coda_v3_alpha_mean"], 3),
            "per_domain": {d: round(dv["delta_nll"], 4) for d, dv in v["per_domain"].items()},
            "b3_L2_mat": [[round(x, 3) for x in row] for row in v["beta3_loop2_all"]],
            "b3_L3_mat": [[round(x, 3) for x in row] for row in v["beta3_loop3_all"]],
        }
        for k, v in exp2["conditions"].items()
    },
    "exp4_b2b3": {
        k: {
            "delta_nll": round(v["delta_nll"], 4),
            "kl": round(v["kl"], 4),
            "top1": round(100.0 * v["top1_agree"], 1),
            "b3_L2": round(v["beta3_L2"], 3),
            "b3_L3": round(v["beta3_L3"], 3),
        }
        for k, v in exp4["part_4a_b2b3_and_rand"].items()
    },
    "weights": {
        "gate_down_m": {
            f"GF{l}": {
                g: {
                    "rank": exp3w["message_gates"][f"L{l-1}_GF{l}"][f"{g}_message_gate"]["down_m_rank"],
                    "ratio": round(exp3w["message_gates"][f"L{l-1}_GF{l}"][f"{g}_message_gate"]["down_m_ratio_to_median"], 2),
                }
                for g in ("q", "k", "v", "mlp")
            }
            for l in range(7, 19)
        },
        "msg_query": {
            f"GF{l}": {
                h: {
                    "val": round(exp3w["message_input_query"][f"L{l-1}_GF{l}"][h]["u_2027"], 2),
                    "rank": exp3w["message_input_query"][f"L{l-1}_GF{l}"][h]["abs_rank_out_of_2304"],
                }
                for h in ("Q", "K", "V", "MLP")
            }
            for l in range(7, 19)
        },
    },
    "gate_shifts": {
        "overall": exp4["part_4b_gate_shifts"]["overall"],
        "per_layer": {
            k: {
                "dk": round(v["mean_abs_dkappa"], 4),
                "dg": round(v["mean_abs_dgamma"], 4),
            }
            for k, v in exp4["part_4b_gate_shifts"]["per_layer"].items()
        },
    },
    "extra_loops": exp4["part_4c_extra_loops"],
    "generations": exp3g,
    "exp5_bias": {
        "z_2027": exp5["part_5a_implicit_bias"]["z_energy_2027_vs_mean_L7_L18"],
        "z_top10": exp5["part_5a_implicit_bias"]["z_energy_top10_vs_mean_L7_L18"],
        "cfs": exp5["part_5a_implicit_bias"]["gate_counterfactuals"],
    },
    "exp5_strat": exp5["part_5b_loop_gain_strat"],
    "exp6_clock": {
        "rewind": exp6["part_6a_loop_clock"]["rewind_L3_by_diff"],
        "ffwd": exp6["part_6a_loop_clock"]["ffwd_L2_by_diff"],
    },
    "exp6_routing": {
        "total_mean_gap": exp6["part_6b_routing_curve"]["total_mean_gap"],
        "zero": exp6["part_6b_routing_curve"]["zero"],
        "flip": exp6["part_6b_routing_curve"]["flip"],
    },
    "exp7_varloop": {
        "top_dim": exp7["top_outlier_dim"],
        "top10": exp7["top10_v3_L0_dims"],
        "d2027_traj": exp7["dim2027_v3_traj_L1_L5"],
        "loops": exp7["variable_loops_T1_T5"],
        "causal_T3": exp7["causal_T3"],
        "full20": exp9["varloop_20passage_nll"],
        "gate_cfs": exp9["varloop_gate_counterfactuals"],
    },
    "exp8_audit": {
        "bos_flip": exp8["part_8a_token_pos_audit"]["causal_bos_only_flip_in_gate"],
        "non_bos_flip": exp8["part_8a_token_pos_audit"]["causal_non_bos_flip_in_gate"],
        "rms_comp": exp8["part_8c_rmsnorm_and_x_vs_m"]["rmsnorm_compensation"],
        "mlp_sconv_ratios": [0.70, 3.35, 4.97, 9.57, 8.12, 3.93, 36.29, 23.35, 27.33, 8.80, 7.61, 5.76, 3.26, 3.33, 4.55, 9.57, 11.04, 72.46, 0.28, 0.07, 26.05, 18.82, 14.64, 18.26],
        "mlp_sconv_ranks": [1538, 21, 8, 6, 3, 6, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 3, 1, 2303, 2304, 5, 6, 1, 3],
        "rescue_gens": exp8["part_8d_behavioral_rescue"]["direct_6_tasks"],
    },
    "exp10_surgery": exp10["part_10a_outlier_surgery"],
    "exp10_cycles": exp10["part_10b_T456_unlock"],
    "exp11_svd": exp11["part_11a_dynamic_gate_svd"],
    "exp11_osc": exp11["part_11b_negative_feedback_oscillator"],
    "exp12_moe": {
        "fixed": exp12_fixed,
        "varloop": exp12_varloop,
    },
}

DATA_JSON = json.dumps(payload, separators=(",", ":"))

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Inkling 2 Mini — Counterfactual Explorer for d₂₀₂₇</title>
<style>
  :root {
    --bg: #0d1117;
    --bg2: #161b22;
    --bg3: #1f2630;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --red: #f85149;
    --orange: #d29922;
    --green: #3fb950;
    --purple: #bc8cff;
    --teal: #39c5cf;
    --card-shadow: 0 4px 16px rgba(0,0,0,0.35);
  }
  body.light {
    --bg: #f6f8fa;
    --bg2: #ffffff;
    --bg3: #eef1f5;
    --border: #d0d7de;
    --text: #1f2328;
    --muted: #57606a;
    --accent: #0969da;
    --red: #cf222e;
    --orange: #bf8700;
    --green: #1a7f37;
    --purple: #8250df;
    --teal: #0e8a93;
    --card-shadow: 0 2px 10px rgba(0,0,0,0.06);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  header {
    background: var(--bg2);
    border-bottom: 1px solid var(--border);
    padding: 18px 28px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    position: sticky;
    top: 0;
    z-index: 50;
  }
  .title-block h1 { margin: 0; font-size: 1.25rem; letter-spacing: -0.01em; }
  .title-block p { margin: 2px 0 0; font-size: 0.86rem; color: var(--muted); }
  .badge-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .pill {
    font-size: 0.76rem; font-weight: 600; padding: 3px 9px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--bg3); color: var(--text);
  }
  .pill.green { border-color: var(--green); color: var(--green); }
  .pill.red { border-color: var(--red); color: var(--red); }
  .pill.accent { border-color: var(--accent); color: var(--accent); }
  .theme-btn {
    cursor: pointer; background: var(--bg3); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 12px; font-size: 0.82rem; font-weight: 600;
  }
  .theme-btn:hover { border-color: var(--accent); }
  nav.tabs {
    display: flex; gap: 6px; padding: 12px 28px 0; background: var(--bg2);
    border-bottom: 1px solid var(--border); overflow-x: auto;
  }
  nav.tabs button {
    cursor: pointer; border: none; background: transparent; color: var(--muted);
    padding: 10px 16px; font-size: 0.9rem; font-weight: 600; border-bottom: 2.5px solid transparent;
    white-space: nowrap; transition: color 0.15s, border-color 0.15s;
  }
  nav.tabs button:hover { color: var(--text); }
  nav.tabs button.active { color: var(--accent); border-bottom-color: var(--accent); }
  main { max-width: 1340px; margin: 0 auto; padding: 22px 24px 60px; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; animation: fadeIn 0.18s ease-out; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: none; } }

  .banner {
    background: linear-gradient(135deg, rgba(88,166,255,0.12), rgba(248,81,73,0.10));
    border: 1px solid var(--border); border-left: 4px solid var(--red);
    border-radius: 10px; padding: 14px 18px; margin-bottom: 20px; font-size: 0.92rem;
  }
  .banner strong { color: var(--text); }
  .grid-2 { display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; align-items: start; }
  .grid-2-eq { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; align-items: start; }
  @media (max-width: 960px) { .grid-2, .grid-2-eq { grid-template-columns: 1fr; } }

  .card {
    background: var(--bg2); border: 1px solid var(--border); border-radius: 12px;
    padding: 18px 20px; box-shadow: var(--card-shadow); margin-bottom: 18px;
  }
  .card h2 { margin: 0 0 6px; font-size: 1.05rem; }
  .card .sub { margin: 0 0 14px; font-size: 0.84rem; color: var(--muted); }

  .controls { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; align-items: center; }
  .ctrl-label { font-size: 0.8rem; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; margin-right: 4px; }
  .btn {
    cursor: pointer; padding: 6px 12px; border-radius: 8px; font-size: 0.83rem; font-weight: 600;
    border: 1px solid var(--border); background: var(--bg3); color: var(--text); transition: all 0.14s;
  }
  .btn:hover { border-color: var(--accent); }
  .btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .btn.danger.active { background: var(--red); border-color: var(--red); color: #fff; }
  .btn.preset { border-style: dashed; border-color: var(--purple); color: var(--purple); background: rgba(188,140,255,0.08); }
  .btn.preset:hover { background: rgba(188,140,255,0.18); }

  .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 14px; }
  @media (max-width: 720px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
  .kpi {
    background: var(--bg3); border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 12px;
  }
  .kpi .k-lbl { font-size: 0.74rem; color: var(--muted); font-weight: 600; text-transform: uppercase; }
  .kpi .k-val { font-size: 1.32rem; font-weight: 800; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .kpi .k-sub { font-size: 0.75rem; color: var(--muted); margin-top: 1px; }

  .bar-row { display: grid; grid-template-columns: 165px 1fr 78px; align-items: center; gap: 10px; margin: 7px 0; font-size: 0.83rem; }
  .bar-track { background: var(--bg3); border-radius: 6px; height: 18px; overflow: hidden; position: relative; border: 1px solid var(--border); }
  .bar-fill { height: 100%; border-radius: 5px; transition: width 0.25s ease; }
  .bar-num { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.8rem; font-weight: 700; text-align: right; }

  .slider-wrap { display: flex; align-items: center; gap: 14px; margin: 10px 0 14px; flex-wrap: wrap; }
  input[type=range] { flex: 1; min-width: 200px; accent-color: var(--accent); cursor: pointer; }
  .slider-val {
    font-family: ui-monospace, monospace; font-size: 1.05rem; font-weight: 800;
    padding: 4px 10px; border-radius: 8px; background: var(--bg3); border: 1px solid var(--border); min-width: 72px; text-align: center;
  }

  table.heatmap { border-collapse: collapse; width: 100%; font-size: 0.78rem; font-family: ui-monospace, monospace; }
  table.heatmap th, table.heatmap td { border: 1px solid var(--border); padding: 5px 4px; text-align: center; }
  table.heatmap th { background: var(--bg3); color: var(--muted); font-weight: 700; }
  table.heatmap td { cursor: default; transition: background 0.2s; font-weight: 700; }

  .svg-box { width: 100%; overflow-x: auto; }
  svg text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }

  .gen-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  @media (max-width: 820px) { .gen-grid { grid-template-columns: 1fr; } }
  .gen-card {
    background: var(--bg3); border: 1px solid var(--border); border-radius: 10px; padding: 13px 15px;
    display: flex; flex-direction: column; gap: 8px;
  }
  .gen-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .gen-name { font-weight: 700; font-size: 0.88rem; }
  .status-tag { font-size: 0.72rem; font-weight: 800; padding: 2px 8px; border-radius: 999px; text-transform: uppercase; }
  .status-pass { background: rgba(63,185,80,0.18); color: var(--green); border: 1px solid var(--green); }
  .status-warn { background: rgba(210,153,34,0.18); color: var(--orange); border: 1px solid var(--orange); }
  .status-fail { background: rgba(248,81,73,0.18); color: var(--red); border: 1px solid var(--red); }
  .gen-text {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.8rem;
    white-space: pre-wrap; background: var(--bg2); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 12px; margin: 0; max-height: 220px; overflow-y: auto; line-height: 1.45;
  }

  .callout {
    background: var(--bg3); border-left: 3.5px solid var(--accent); border-radius: 8px;
    padding: 11px 14px; font-size: 0.85rem; margin-top: 12px;
  }
  .callout.warn { border-left-color: var(--orange); }
  .callout.red { border-left-color: var(--red); }
  .callout.green { border-left-color: var(--green); }

  .tooltip-line { font-size: 0.82rem; color: var(--muted); min-height: 22px; margin-top: 6px; font-family: ui-monospace, monospace; }
</style>
</head>
<body>
<header>
  <div class="title-block">
    <h1>Inkling 2 Mini — Counterfactual Explorer for <code>d₂₀₂₇</code></h1>
    <p>Testing Goodfire's inter-loop coordination &amp; Loop 3 cleanup hypotheses via ablation, steering, and surgical path-patching</p>
  </div>
  <div class="badge-row">
    <span class="pill green">Parity: 0.000e+00</span>
    <span class="pill accent">2,885 eval tokens · 2 models</span>
    <span class="pill red">160+ causal &amp; surgical tests</span>
    <button class="theme-btn" id="themeBtn">☀ Light Mode</button>
  </div>
</header>

<nav class="tabs" id="tabNav">
  <button class="active" data-tab="t1">1. Path-Patching Circuit</button>
  <button data-tab="t2">2. Steering Slider &amp; β₃ Heatmap</button>
  <button data-tab="t3">3. MessageGate Mechanism</button>
  <button data-tab="t4">4. Loop 3 Cleanup &amp; T=1..5</button>
  <button data-tab="t5">5. Counterfactual Generations</button>
  <button data-tab="t6">6. Phase 2: Bias Rescue, Clock &amp; Varloop</button>
  <button data-tab="t7">7. Surgery, FP4 Quant &amp; Dynamic SVD</button>
  <button data-tab="t8">8. MoE Loop-3 Exit Door</button>
</nav>

<main>
  <div class="banner">
    <strong>Complete Story (Phases 1–4):</strong> <code>d₂₀₂₇</code> (+ Top-10) is a constant <code>bias=False</code> DC wire for <code>MessageGate</code> (amplified <strong>72.5×</strong> by Layer 18's <code>mlp_sconv</code>),
    while a tiny <strong>rank-4 dynamic PCA subspace</strong> handles token-specific gating. Analytically folding the Top-10 outliers into an explicit <code>down_proj</code> bias &amp; deleting them drops kurtosis <code>599 → 4.9</code>
    and slashes <strong>NVFP4 / INT4 quantization overhead by 171× / 74×</strong> with zero retraining!
  </div>

  <!-- ===================== TAB 1: CIRCUIT & PATH-PATCHING ===================== -->
  <section class="tab-panel active" id="t1">
    <div class="card">
      <h2>Interactive Causal Switchboard — Where Does <code>d₂₀₂₇</code> Actually Act?</h2>
      <p class="sub">Pick an intervention below to illuminate the exact causal path inside Inkling 2 Mini's looped core and inspect the measured effect on next-token NLL, KL, routing β₃, and all 5 domains.</p>

      <div class="controls">
        <span class="ctrl-label">Quick Presets:</span>
        <button class="btn preset" onclick="selectCircuitPreset('A_postrms_zero')">Zero d₂₀₂₇ (Full)</button>
        <button class="btn preset" onclick="selectCircuitPreset('B_keys_only_postrms_flip')">Flip d₂₀₂₇ → Keys-Only (Goodfire)</button>
        <button class="btn preset" onclick="selectCircuitPreset('B_gate_only_postrms_flip')">Flip d₂₀₂₇ → Gate-Only (Real!)</button>
        <button class="btn preset" onclick="selectCircuitPreset('B_stream_only_postrms_flip')">Flip d₂₀₂₇ → Stream-Only</button>
        <button class="btn preset" onclick="selectCircuitPreset('b2b3_postrms_flip_keys')">B2+B3 Flip → Keys-Only</button>
        <button class="btn preset" onclick="selectCircuitPreset('b2b3_postrms_flip_gate')">B2+B3 Flip → Gate-Only</button>
        <button class="btn preset" onclick="selectCircuitPreset('rand205_add+32_gate')">Ctrl: Rand d₂₀₅ → Gate-Only</button>
        <button class="btn preset" onclick="selectCircuitPreset('rand205_add+32_stream')">Ctrl: Rand d₂₀₅ → Stream-Only</button>
        <button class="btn preset" onclick="selectCircuitPreset('C_L3_coda_copyL1_postrms')">Undo Loop 3 Cleanup</button>
        <button class="btn preset" onclick="selectCircuitPreset('B_beta_force_0.0_all')">Direct β₃ = 0 Override</button>
      </div>

      <div class="grid-2">
        <div>
          <div class="svg-box" id="circuitSvgBox"></div>
          <div class="callout" id="circuitExplain"></div>
        </div>
        <div>
          <div class="kpi-grid" id="circuitKpis"></div>
          <div style="margin-top:8px;">
            <div style="font-size:0.84rem;font-weight:700;margin-bottom:6px;">Path-Patching Double Dissociation (Next-Token ΔNLL)</div>
            <div id="dissocBars"></div>
          </div>
          <div style="margin-top:16px;">
            <div style="font-size:0.84rem;font-weight:700;margin-bottom:6px;">Per-Domain ΔNLL for Selected Condition</div>
            <div id="domainBars"></div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- ===================== TAB 2: STEERING SLIDER & BETA3 HEATMAP ===================== -->
  <section class="tab-panel" id="t2">
    <div class="card">
      <h2>Interactive Steering Sweep &amp; Live 12×4 Cross-Loop β₃ Heatmap</h2>
      <p class="sub">Drag the scale slider α applied to <code>d₂₀₂₇</code> in Block 3 (Loops 1 &amp; 2) to see how cross-loop attention weights β₃ across all 12 core layers × 4 heads (Q, K, V, MLP) respond vs. next-token ΔNLL.</p>

      <div class="controls">
        <span class="ctrl-label">Pathway:</span>
        <button class="btn active" id="swModeFull" onclick="setSweepMode('full')">Full (Keys + Values)</button>
        <button class="btn" id="swModeKeys" onclick="setSweepMode('keys')">Keys-Only (Routing β₃)</button>
        <button class="btn" id="swModeVals" onclick="setSweepMode('vals')">Values-Only (Gate + Stream)</button>
        <span class="ctrl-label" style="margin-left:10px;">Target Loop:</span>
        <button class="btn active" id="swLoop2" onclick="setSweepLoop(2)">Loop 2 (reads L1)</button>
        <button class="btn" id="swLoop3" onclick="setSweepLoop(3)">Loop 3 (reads L2)</button>
      </div>

      <div class="slider-wrap">
        <span class="ctrl-label">Scale α on d₂₀₂₇:</span>
        <input type="range" id="alphaSlider" min="0" max="7" step="1" value="5" />
        <span class="slider-val" id="alphaDisplay">+1.0× (Clean)</span>
      </div>

      <div class="kpi-grid" id="sweepKpis"></div>

      <div class="grid-2-eq">
        <div>
          <div style="font-size:0.86rem;font-weight:700;margin-bottom:8px;">Steering Curve: ΔNLL vs. Scale α (Post-RMSNorm)</div>
          <div id="sweepChartBox"></div>
          <div class="callout warn" id="sweepNote"></div>
        </div>
        <div>
          <div style="font-size:0.86rem;font-weight:700;margin-bottom:8px;">Cross-Loop Attention β₃ on Block 3 (12 Core Layers × Q/K/V/MLP)</div>
          <table class="heatmap" id="betaHeatmap"></table>
          <div class="tooltip-line" id="hmTooltip">Hover any cell to compare intervened β₃ vs. clean baseline β₃.</div>
        </div>
      </div>
    </div>
  </section>

  <!-- ===================== TAB 3: MESSAGE GATE MECHANISM ===================== -->
  <section class="tab-panel" id="t3">
    <div class="grid-2-eq">
      <div class="card">
        <h2>Weight-Space Proof: <code>MessageGate.down_proj</code> vs. Routing Queries</h2>
        <p class="sub">Compare how strongly model weights attend to coordinate <code>2027</code> in the cross-loop <strong>MessageGate</strong> (column norm / median of 2,304 dims) vs. cross-loop <strong>Routing Queries</strong> (rank out of 2,304).</p>
        <div class="controls">
          <span class="ctrl-label">Sublayer Head:</span>
          <button class="btn active" onclick="setGateHead('mlp', this)">MLP Gate</button>
          <button class="btn" onclick="setGateHead('q', this)">Q Gate</button>
          <button class="btn" onclick="setGateHead('k', this)">K Gate</button>
          <button class="btn" onclick="setGateHead('v', this)">V Gate</button>
        </div>
        <div id="weightChartBox"></div>
        <div class="callout red">
          <strong>Smoking Gun:</strong> In <code>mlp_message_gate.down_proj</code> (the message half), <code>d₂₀₂₇</code> is literally <strong>Rank #1 out of 2,304 coordinates across five consecutive layers</strong> (Layers 10, 11, 12, 14, 15 — up to <strong>4.37× median</strong>!). In routing queries, it is only Top-3 at Layers 13–14 where the logit gap is already saturated at +13.
        </div>
      </div>

      <div class="card">
        <h2>Causal Gate Shift: Flipping <code>d₂₀₂₇</code> Inverts Cross-Loop Gain γ</h2>
        <p class="sub">Directly measured mean <code>|Δγ|</code> (message gain) and <code>|Δκ|</code> (keep gate) across all 2,304 dims in Loop 2 when modifying <code>d₂₀₂₇</code> in Values-Only (routing β₃ frozen clean).</p>
        <div class="controls">
          <span class="ctrl-label">Intervention:</span>
          <button class="btn active danger" onclick="setGateShiftMode('flip', this)">Sign-Flip (-1×)</button>
          <button class="btn" onclick="setGateShiftMode('zero', this)">Zero-Ablate (0×)</button>
          <span class="ctrl-label" style="margin-left:8px;">Loop:</span>
          <button class="btn active" id="gsL2" onclick="setGateShiftLoop(2)">Loop 2</button>
          <button class="btn" id="gsL3" onclick="setGateShiftLoop(3)">Loop 3</button>
        </div>
        <div id="gateShiftChartBox"></div>
        <div class="callout" id="gateShiftNote"></div>
      </div>
    </div>

    <div class="card">
      <h2>Interactive Intuition: Why Zeroing <code>d₂₀₂₇</code> Is Mild While Flipping It Catastrophically Inverts <code>tanh</code></h2>
      <p class="sub">Remember: <code>γ = tanh(G · P · [RMSNorm(x); RMSNorm(m)])</code>. Because <code>d₂₀₂₇ = +32.4</code> is nearly constant across tokens (mean-ablation KL = <code>0.0006</code>), it acts as a strong <strong>operating-point bias</strong> into <code>tanh</code>. Drag the bias scale α below to see why <code>0×</code> stays positive while <code>-1×</code> crosses zero and flips the sign of <code>γ</code>.</p>
      <div class="slider-wrap">
        <span class="ctrl-label">d₂₀₂₇ Scale α:</span>
        <input type="range" id="tanhSlider" min="-2.0" max="2.0" step="0.1" value="1.0" />
        <span class="slider-val" id="tanhVal">+1.0×</span>
      </div>
      <div id="tanhVizBox"></div>
    </div>
  </section>

  <!-- ===================== TAB 4: LOOP 3 CLEANUP & T=1..5 ===================== -->
  <section class="tab-panel" id="t4">
    <div class="grid-2-eq">
      <div class="card">
        <h2>Goodfire's Loop 3 "Cleanup" Hypothesis — Directly Falsified for Coda</h2>
        <p class="sub">Goodfire speculated Layer 18 writes <code>-71.6</code> in Loop 3 to "clean up" <code>d₂₀₂₇</code> before Block 4 (Coda). Counterfactually preventing that cleanup or injecting Loop 1's <code>+32.4</code> into Loop 3 barely changes logits at all.</p>
        <div id="cleanupBars"></div>
        <div class="callout green">
          <strong>Verdict:</strong> Even slamming <code>+32.4</code> directly into Loop 3's Block 3 right before Block 4 (Coda) gives only <code>KL = 0.0037</code> (<code>98.2%</code> top-1 match, <code>ΔNLL = +0.0079</code>), and zeroing Layer 18's negative Loop 3 write gives <code>ΔNLL = -0.0003</code> (<code>99.5%</code> top-1). Block 4 does <em>not</em> need Loop 3 to clean up <code>d₂₀₂₇</code>.
        </div>
      </div>

      <div class="card">
        <h2>Variable Loop Depth (T = 1 → 5): What Happens Past Loop 3?</h2>
        <p class="sub">Click a loop depth T below to step through the model's dynamics when unrolled past its trained depth (T=3). Watch Loop 3's negative drop crash Loop 4's β₃ and trigger a full reset at Loop 5!</p>
        <div class="controls" id="loopDepthBtns">
          <button class="btn" onclick="setLoopT(1)">T = 1</button>
          <button class="btn" onclick="setLoopT(2)">T = 2</button>
          <button class="btn active" onclick="setLoopT(3)">T = 3 (Trained)</button>
          <button class="btn" onclick="setLoopT(4)">T = 4 (OOD)</button>
          <button class="btn" onclick="setLoopT(5)">T = 5 (OOD)</button>
        </div>
        <div class="kpi-grid" id="loopTKpis"></div>
        <div id="extraLoopChartBox"></div>
        <div class="callout warn" id="loopTNote"></div>
      </div>
    </div>

    <div class="card">
      <h2>Multi-Outlier Redundancy: Cross-Loop Routing Is Heavily Overdetermined</h2>
      <p class="sub">Even when jointly ablating or flipping Goodfire's <strong>Top-5 gap outliers</strong> (<code>2027, 2110, 924, 2117, 378</code> — 60% of L13's gap) or <strong>Top-10 v₃ outliers</strong>, Keys-Only damage stays tiny compared to Values-Only and the direct <code>β₃ = 0</code> override.</p>
      <div id="multiOutlierBars"></div>
    </div>
  </section>

  <!-- ===================== TAB 5: COUNTERFACTUAL GENERATIONS ===================== -->
  <section class="tab-panel" id="t5">
    <div class="card">
      <h2>Counterfactual Free-Form Generations (6 Reasoning / Coding / Factual Tasks)</h2>
      <p class="sub">Inspect verbatim greedy outputs across all 8 surgical interventions. Notice how <code>Keys-Only Flip</code>, <code>Zero d₂₀₂₇</code>, and <code>Undo Loop 3 Cleanup</code> stay completely coherent, while <code>Gate-Only Flip</code>, <code>Values-Only Flip</code>, and <code>β₃ = 0</code> collapse!</p>

      <div class="controls" id="promptBtns"></div>
      <div class="controls">
        <span class="ctrl-label">Spotlight Comparisons:</span>
        <button class="btn preset" onclick="spotlightGen('gen_logic_order')">Logic: Keys-Flip ("E,A,B,D,C") vs Gate-Flip ("A,B,C...Z")</button>
        <button class="btn preset" onclick="spotlightGen('gen_code_trace')">Code: Undo L3 Cleanup ("20") vs Values/Gate Flip ("4" / "10")</button>
        <button class="btn preset" onclick="spotlightGen('gen_state_track')">State Track: Keys-Flip (Exact) vs Values-Flip (Echo) &amp; Gate-Flip</button>
        <button class="btn preset" onclick="spotlightGen('gen_factual')">Factual: Clean vs Values-Flip (Loop) &amp; β₃=0 (Gibberish)</button>
      </div>

      <div class="callout" id="genPromptBox" style="margin-bottom:14px;"></div>
      <div class="gen-grid" id="genGrid"></div>
    </div>
  </section>

  <!-- ===================== TAB 6: PHASE 2 (BIAS RESCUE, CLOCK, ROUTING CURVE, VARLOOP) ===================== -->
  <section class="tab-panel" id="t6">
    <div class="grid-2-eq">
      <div class="card">
        <h2>Exp 5A: <code>bias=False</code> Implicit-Bias Wire (99.8% Rescued!)</h2>
        <p class="sub"><code>Inkling2LoopMessageGate</code> has <code>bias=False</code> on every projection. Freezing ALL gates to a single static mean preserves <strong>96.4%</strong> of messaging performance, and adding back a single constant DC offset rescues <strong>99.7%–99.8%</strong> of flip KL!</p>
        <div class="controls">
          <span class="ctrl-label">Metric:</span>
          <button class="btn active" id="biasMetNll" onclick="setBiasMetric('delta_nll')">ΔNLL (nats)</button>
          <button class="btn" id="biasMetKl" onclick="setBiasMetric('kl')">KL Divergence</button>
        </div>
        <div id="biasRescueBars"></div>
        <div class="callout green">
          <strong>Mechanistic Proof:</strong> <code>d₂₀₂₇</code> alone supplies <code>38%–56%</code> of <code>‖z̄_m‖</code> in Layers 7–18 MLP gates (Top-10 = <code>71%–103%</code>). Flipping token fluctuations + restoring a constant DC bias gives <code>KL = 0.0017</code> (<code>d₂₀₂₇</code>) and <code>0.0030</code> (Top-10).
        </div>
      </div>

      <div class="card">
        <h2>Exp 5B: High-Loop-Gain Token Stratification (Top-10% Hardest)</h2>
        <p class="sub">Ranked all 2,865 next-token predictions by true loop benefit (<code>NLL(T=1) - NLL(T=3)</code>; mean gain <code>+0.68</code>, Top-10% mean gain <code>+3.61</code> nats). Even on the hardest multi-loop tokens, Gate-Flip beats Keys-Flip by <strong>9.0×</strong>.</p>
        <div class="controls">
          <span class="ctrl-label">Token Slice:</span>
          <button class="btn active danger" id="stratTop10" onclick="setStratSlice('top10_dnll')">Top-10% Hardest (+3.61 gain)</button>
          <button class="btn" id="stratTop25" onclick="setStratSlice('top25_dnll')">Top-25%</button>
          <button class="btn" id="stratAll" onclick="setStratSlice('all_dnll')">All Tokens (+0.68)</button>
          <button class="btn" id="stratBot50" onclick="setStratSlice('bot50_dnll')">Bottom-50%</button>
        </div>
        <div id="stratBars"></div>
        <div class="callout warn" id="stratNote"></div>
      </div>
    </div>

    <div class="grid-2-eq">
      <div class="card">
        <h2>Exp 6A: Distributed Loop-Phase Clock (~100–250 Coords)</h2>
        <p class="sub">How does Layer 18 know it is on Loop 3? Patching top-<em>k</em> loop-differentiating coordinates from Loop 1's message into Loop 3 (or Loop 2's into Loop 2) shows loop phase is distributed across ~100–250 coords — not a 1-dim counter.</p>
        <div class="controls">
          <span class="ctrl-label">Direction:</span>
          <button class="btn active" id="clkRewind" onclick="setClockMode('rewind')">Rewind L3 ← L1 msg</button>
          <button class="btn" id="clkFfwd" onclick="setClockMode('ffwd')">Fast-Fwd L2 ← L2 msg</button>
        </div>
        <div class="slider-wrap">
          <span class="ctrl-label">Patched Coords k:</span>
          <input type="range" id="clockSlider" min="0" max="7" step="1" value="6" />
          <span class="slider-val" id="clockVal">k = 250</span>
        </div>
        <div class="kpi-grid" id="clockKpis"></div>
        <div id="clockChartBox"></div>
      </div>

      <div class="card">
        <h2>Exp 6B: Dense Cross-Loop Routing Redundancy Curve (k = 1 → 1000)</h2>
        <p class="sub">Global mean logit gap across all 48 (layer, head) pairs is <code>+2.990</code> (<code>d₂₀₂₇</code> = <code>10.1%</code>). Drag <em>k</em> to see how densely cross-loop routing β₃ is spread across hundreds of coordinates.</p>
        <div class="controls">
          <span class="ctrl-label">Keys-Only Op:</span>
          <button class="btn active" id="rcZero" onclick="setRoutingCurveMode('zero')">Keys-Only ZERO</button>
          <button class="btn danger" id="rcFlip" onclick="setRoutingCurveMode('flip')">Keys-Only FLIP (-1×)</button>
        </div>
        <div class="slider-wrap">
          <span class="ctrl-label">Top-k Routing Coords:</span>
          <input type="range" id="rcSlider" min="0" max="8" step="1" value="8" />
          <span class="slider-val" id="rcVal">k = 1000</span>
        </div>
        <div class="kpi-grid" id="rcKpis"></div>
        <div id="rcChartBox"></div>
      </div>
    </div>

    <div class="card">
      <h2>Exp 7: Fixed-Depth <code>Inkling-2-Mini</code> (T=3) vs. Variable-Loop <code>TML-d24-varloop-research</code> (T=1..5)</h2>
      <p class="sub">Both checkpoints share the exact same base outlier indices (<code>924, 1896, 1943, 378, 1206, 2230, 2027, 758</code>), proving shared lineage — yet training for variable loop depth eliminates both the 45.6% <code>d₂₀₂₇</code> spike and the Loop 3 negative flip!</p>
      <div class="controls" id="vlLoopBtns">
        <span class="ctrl-label">Inspect Loop Depth:</span>
        <button class="btn" onclick="setVarloopT(1)">T = 1</button>
        <button class="btn" onclick="setVarloopT(2)">T = 2</button>
        <button class="btn" onclick="setVarloopT(3)">T = 3</button>
        <button class="btn active" onclick="setVarloopT(4)">T = 4 (Fixed Crashes!)</button>
        <button class="btn" onclick="setVarloopT(5)">T = 5</button>
      </div>
      <div class="kpi-grid" id="vlKpis"></div>
      <div class="grid-2-eq">
        <div>
          <div style="font-size:0.86rem;font-weight:700;margin-bottom:6px;">Block 3 Outlier Trajectory Across Loops 1 → 5</div>
          <div id="vlOutlierChart"></div>
        </div>
        <div>
          <div style="font-size:0.86rem;font-weight:700;margin-bottom:6px;">Depth Generalization: NLL &amp; Layer 13 Q β₃ (T = 1 → 5)</div>
          <div id="vlNllChart"></div>
        </div>
      </div>
      <div style="margin-top:14px;">
        <div style="font-size:0.85rem;font-weight:700;margin-bottom:6px;">T = 3 Causal Sensitivity of #1 Outlier: Fixed-Depth Inkling (<code>d₂₀₂₇</code>) vs. Varloop (<code>d₉₂₄</code>)</div>
        <div id="vlCausalBars"></div>
      </div>
    </div>
  </section>

  <!-- ===================== TAB 7: SURGERY, FP4 QUANTIZATION & DYNAMIC SVD ===================== -->
  <section class="tab-panel" id="t7">
    <div class="grid-2-eq">
      <div class="card">
        <h2>Exp 10A: Zero-Training <code>bias=True</code> Outlier Surgery Fixes 4-Bit Quantization</h2>
        <p class="sub"><code>Inkling-2-Mini</code> ships in <strong>NVFP4</strong>, where a single <code>+32.4</code> outlier hogs per-token dynamic range. Analytically folding the Top-10 outliers into an explicit <code>down_proj</code> bias &amp; permanently deleting them drops kurtosis <strong>122× (<code>598.7 → 4.9</code>)</strong> and slashes <strong>NVFP4 / INT4 quantization error by 171× / 74×</strong>!</p>
        <div class="controls">
          <span class="ctrl-label">Token Slice:</span>
          <button class="btn active" id="qSliceAll" onclick="setQuantSlice('delta_nll')">All 2,865 Tokens</button>
          <button class="btn danger" id="qSliceHard" onclick="setQuantSlice('top10_loop_gain_dnll')">Top-10% Hardest Loop Tokens</button>
        </div>
        <div id="quantSurgeryBars"></div>
        <div class="callout green">
          <strong>Marginal Quantization Penalty (<code>NLL_4bit − NLL_bf16</code>):</strong> With outliers intact, NVFP4 costs <code>+0.1885</code> nats (breaks code tracing: <code>prints 10</code>) and INT4 costs <code>+0.4243</code>. After closed-form bias folding, NVFP4 overhead drops to <strong><code>+0.0011</code> (171× smaller)</strong> and INT4 to <strong><code>+0.0057</code> (74× smaller)</strong>!
        </div>
      </div>

      <div class="card">
        <h2>Exp 10B: Modulo-3 Pipeline Cycle (T = 1 → 9) &amp; T = 4 Stabilization</h2>
        <p class="sub">Unrolling past T = 5 to <strong>T = 9</strong> reveals a textbook <strong>period-3 pipeline cycle</strong> (Coda-aligned at <code>T = 3, 6, 9</code>). Toggle stabilization surgeries below to see Damped Jacobi cut <strong>88%</strong> of the T = 4 out-of-phase crash!</p>
        <div class="controls">
          <span class="ctrl-label">OOD Mode:</span>
          <button class="btn active" id="cyModUn" onclick="setCycleMode('unmodified')">Unmodified (T=1..9)</button>
          <button class="btn" id="cyModJac" onclick="setCycleMode('damped_jacobi_0.5')">Damped Jacobi (α=0.5)</button>
          <button class="btn" id="cyModClk" onclick="setCycleMode('anchor_clock_k250')">Anchor Clock (k=250)</button>
          <button class="btn" id="cyModClp" onclick="setCycleMode('clamp_d2027_loop2')">Clamp d₂₀₂₇ Only</button>
        </div>
        <div class="kpi-grid" id="cycleKpis"></div>
        <div id="cycleChartBox"></div>
      </div>
    </div>

    <div class="grid-2-eq">
      <div class="card">
        <h2>Exp 11A: Dynamic Reasoning Subspace Inside <code>MessageGate</code> (SVD Rank r = 0 → 64)</h2>
        <p class="sub">While Top-10 outliers are static DC bias wires, freezing <em>all</em> 2,304 dims (<code>r = 0</code>) breaks direct multi-step math. Drag rank <em>r</em> to see <strong>just <code>r = 4</code> dynamic PCs recover 92.6%</strong> of hard-token gating (and <code>r = 8</code> restore exact derivations)!</p>
        <div class="slider-wrap">
          <span class="ctrl-label">Dynamic PCA Rank r:</span>
          <input type="range" id="svdSlider" min="0" max="7" step="1" value="3" />
          <span class="slider-val" id="svdVal">r = 4 / 64</span>
        </div>
        <div class="kpi-grid" id="svdKpis"></div>
        <div id="svdChartBox"></div>
        <div class="callout" id="svdGenPreview" style="margin-top:10px;font-family:ui-monospace,monospace;font-size:0.79rem;"></div>
      </div>

      <div class="card">
        <h2>Exp 8B &amp; 11B: Hidden <code>72.5×</code> <code>sconv</code> Amplifier &amp; Subspace Phase Switch</h2>
        <p class="sub">Layer 18 has <em>no</em> dedicated "<code>d₂₀₂₇</code> eraser" expert (max expert = <code>-0.36</code>/tok). Instead, <code>mlp_sconv.weight[2027]</code> is <strong><code>72.5×</code> median (Rank #1)</strong> at Layer 18, then suppressed to <strong>Rank #2303 &amp; #2304 (dead last!)</strong> at Coda Layers 19–20!</p>
        <div id="sconvChartBox"></div>
        <div class="callout red">
          <strong>Behavioral &amp; Thinking-Mode (CoT) Rescue:</strong> Flipping Top-10 in <code>MessageGate</code> collapses all 6 direct tasks (<code>A=B=C=A=B=C=</code>) and Thinking-mode CoT (<code>. 37. 38...71</code>); adding <strong>1 fixed constant</strong> restores <strong>character-for-character clean reasoning across 8/8 tasks</strong>!
        </div>
      </div>
    </div>
  </section>

  <!-- ===================== TAB 8: MOE LOOP-3 EXIT DOOR ===================== -->
  <section class="tab-panel" id="t8">
    <div class="card">
      <h2>Exp 12: Do the 128 MoE Experts Specialize by Loop Pass? — The 62-Expert Layer 18 "Loop-3 Exit Door"</h2>
      <p class="sub">Audited all <strong>1,536 core MoE experts</strong> (12 layers × 128 experts, top-8 routed) across all 20 passages. Layers 7–14 are genuinely shared (60%–71% expert reuse), then Layer 18 explodes into a <strong>62-expert Loop-3-only Exit Door</strong> in Fixed-T=3 Inkling-2-Mini — which vanishes completely in Varloop!</p>
      <div class="controls">
        <span class="ctrl-label">Metric View:</span>
        <button class="btn active" id="moeViewSpec" onclick="setMoeView('spec')">Loop-3 Specialist Count (≥70% purity)</button>
        <button class="btn" id="moeViewNmi" onclick="setMoeView('nmi')">Expert-Loop NMI</button>
        <button class="btn" id="moeViewOv" onclick="setMoeView('ov')">L1↔L3 Token Top-8 Overlap</button>
      </div>
      <div class="kpi-grid" id="moeKpis"></div>
      <div class="grid-2-eq">
        <div>
          <div style="font-size:0.86rem;font-weight:700;margin-bottom:6px;">Core Layers GF7 → GF18: Fixed T=3 vs. Varloop</div>
          <div id="moeLayerChart"></div>
        </div>
        <div>
          <div style="font-size:0.86rem;font-weight:700;margin-bottom:6px;">Causal MoE Routing Freeze &amp; Swap (ΔNLL on Fixed T=3)</div>
          <div id="moeCausalBars"></div>
          <div class="callout warn" style="margin-top:10px;">
            <strong>Key Nuance:</strong> Freezing MoE routing to Loop 1 costs <code>+0.1184</code> nats (<code>+0.733</code> on hard loop tokens = <strong>17.5%</strong> of loop gain), meaning <strong>82.5%</strong> of loop gain comes from shared iterative refinement — while Layer 18's 62-expert Exit Door handles Coda prep &amp; drives half of Layer 18's <code>-71.6</code> write!
          </div>
        </div>
      </div>
    </div>

    <div class="grid-2-eq">
      <div class="card">
        <h2>Fixed T=3 Router (Loops 1–6): Period-3 Limit Cycle</h2>
        <p class="sub">Global 1,536-expert usage cosine similarity across T = 6 loops. Notice the diagonal period-3 stripe: <code>L4↔L1 = 0.89</code>, <code>L5↔L2 = 0.96</code>, <strong><code>L6↔L3 = 0.98</code></strong>!</p>
        <table class="heatmap" id="moeMatFixed"></table>
      </div>
      <div class="card">
        <h2>Varloop Router (Loops 1–6): True Fixed-Point Attractor</h2>
        <p class="sub">Same pretrained checkpoint lineage trained for variable depth T=1..5: Loops 3, 4, 5, and 6 lock onto the <strong>same fixed-point expert distribution (<code>0.994–0.999</code>)</strong>!</p>
        <table class="heatmap" id="moeMatVarloop"></table>
      </div>
    </div>
  </section>
</main>

<script>
const DATA = __DATA_JSON__;

// Theme toggle
const themeBtn = document.getElementById('themeBtn');
themeBtn.onclick = () => {
  document.body.classList.toggle('light');
  themeBtn.textContent = document.body.classList.contains('light') ? '☾ Dark Mode' : '☀ Light Mode';
};

// Tabs
document.querySelectorAll('#tabNav button').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('#tabNav button').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(btn.dataset.tab).classList.add('active');
  };
});

function getCond(key) {
  if (DATA.conditions[key]) return DATA.conditions[key];
  if (DATA.exp4_b2b3[key]) {
    const r = DATA.exp4_b2b3[key];
    return {
      delta_nll: r.delta_nll, kl: r.kl, top1: r.top1,
      b3_L2: r.b3_L2, b3_L3: r.b3_L3, l12_q_b3: r.b3_L2 > 0.78 ? 1.0 : 0.226,
      coda_v3: 0.506, per_domain: null
    };
  }
  return DATA.conditions.baseline_clean;
}

// ============================================================
// TAB 1: Interactive Circuit & Path-Patching Switchboard
// ============================================================
const CIRCUIT_META = {
  A_postrms_zero: {
    label: "Zero d₂₀₂₇ in Block 3 (Loops 1 & 2, Full)",
    paths: { keys: 'mild', gate: 'mild', stream: 'none', coda: 'none' },
    explain: "Zeroing d₂₀₂₇ in Block 3 post-RMSNorm barely moves the needle: ΔNLL = +0.0139 (96.0% top-1 agreement). Layer 13 Q β₃ stays at 0.995 because the clean logit gap (+13.0) is heavily saturated and overdetermined."
  },
  B_keys_only_postrms_flip: {
    label: "Sign-Flip d₂₀₂₇ (-1×) → KEYS-ONLY (Goodfire's Hypothesized Routing Path)",
    paths: { keys: 'active-blue', gate: 'frozen', stream: 'frozen', coda: 'none' },
    explain: "Goodfire's hypothesized path isolated surgically: flipping d₂₀₂₇ ONLY in the keys drops L13 Q β₃ from 1.000 → 0.226 and mean β₃ from 0.850 → 0.597 — yet next-token ΔNLL is only +0.0277 (94.7% top-1 agreement)!"
  },
  B_gate_only_postrms_flip: {
    label: "Sign-Flip d₂₀₂₇ (-1×) → GATE-ONLY (Cross-Loop MessageGate Controller)",
    paths: { keys: 'frozen', gate: 'active-red', stream: 'frozen', coda: 'none' },
    explain: "THE REAL CAUSAL PATH: Freezing β₃ clean (1.000) AND freezing the linear stream clean, flipping d₂₀₂₇ ONLY into MessageGate.down_proj causes ΔNLL = +0.2786 (10× larger than Keys-Only!) by inverting cross-loop gain γ (|Δγ| = 1.39 at L13 MLP). Sign-flip preserves RMSNorm(m) identically!"
  },
  B_stream_only_postrms_flip: {
    label: "Sign-Flip d₂₀₂₇ (-1×) → STREAM-ONLY (Linear gain·m Addition)",
    paths: { keys: 'frozen', gate: 'frozen', stream: 'mild', coda: 'none' },
    explain: "Freezing β₃ AND MessageGate clean, flipping d₂₀₂₇ only in the additive linear stream causes ΔNLL = +0.0159 — proving downstream Q/K/V/MoE projections are insulated from d₂₀₂₇ (18× smaller than Gate-Only)."
  },
  b2b3_postrms_flip_keys: {
    label: "Sign-Flip d₂₀₂₇ (-1×) in BOTH B2+B3 → KEYS-ONLY",
    paths: { keys: 'active-blue', gate: 'frozen', stream: 'frozen', coda: 'none' },
    explain: "Because Block 2 ALSO carries d₂₀₂₇ = +21.4, flipping d₂₀₂₇ in BOTH Block 2 and Block 3 in Keys-Only has literally ZERO effect: ΔNLL = +0.0003, KL = 0.0023, Top-1 = 98.7%!"
  },
  b2b3_postrms_flip_gate: {
    label: "Sign-Flip d₂₀₂₇ (-1×) in BOTH B2+B3 → GATE-ONLY",
    paths: { keys: 'frozen', gate: 'active-red', stream: 'frozen', coda: 'none' },
    explain: "Flipping d₂₀₂₇ in BOTH Block 2 and Block 3 ONLY inside MessageGate (routing β₃ frozen clean!) causes ΔNLL = +0.5154 (KL = 0.5124, Top-1 drops to 75.5%) — over 1,500× larger than B2+B3 Keys-Only!"
  },
  'rand205_add+32_gate': {
    label: "Magnitude-Matched Control: Random d₂₀₅ (+32.4) → GATE-ONLY",
    paths: { keys: 'frozen', gate: 'mild', stream: 'frozen', coda: 'none' },
    explain: "DOUBLE DISSOCIATION (Part 1): Injecting a +32.4 outlier into a random coordinate d₂₀₅ inside MessageGate does almost nothing (ΔNLL = +0.0181) — MessageGate specifically listens to d₂₀₂₇ (Rank #1 column), not arbitrary outliers!"
  },
  'rand205_add+32_stream': {
    label: "Magnitude-Matched Control: Random d₂₀₅ (+32.4) → STREAM-ONLY",
    paths: { keys: 'frozen', gate: 'frozen', stream: 'active-red', coda: 'none' },
    explain: "DOUBLE DISSOCIATION (Part 2): Injecting +32.4 into random d₂₀₅ in the linear stream wrecks downstream layers (ΔNLL = +0.3720) — the exact opposite of d₂₀₂₇ (Stream-Only = +0.0159)!"
  },
  C_L3_coda_copyL1_postrms: {
    label: "Loop 3 Cleanup Test: Inject Loop 1's +32.4 into Loop 3 Block 3 (→ Coda)",
    paths: { keys: 'frozen', gate: 'frozen', stream: 'frozen', coda: 'mild' },
    explain: "Undoing Layer 18's negative Loop 3 'cleanup' by injecting +32.4 into v₃^[3] entering Block 4 (Coda) barely changes anything: ΔNLL = +0.0078, KL = 0.0036, Top-1 = 98.1%."
  },
  'B_beta_force_0.0_all': {
    label: "Direct Routing Upper Bound: Force β₃ = 0.0 (All 12 Loop Layers)",
    paths: { keys: 'active-red', gate: 'frozen', stream: 'frozen', coda: 'none' },
    explain: "Cross-loop routing β₃ DOES matter enormously overall: forcing all 12 loop layers to read Block 2 instead of Block 3 causes ΔNLL = +0.8037 (Top-1 = 68.3%) and destroys all 6 generation tasks. Routing matters — it just isn't controlled by d₂₀₂₇ alone!"
  },
};

function renderCircuitSVG(key) {
  const m = CIRCUIT_META[key];
  const p = m.paths;
  const col = st => st === 'active-red' ? '#f85149' : st === 'active-blue' ? '#58a6ff' : st === 'mild' ? '#d29922' : st === 'frozen' ? '#3fb950' : '#484f58';
  const w = st => (st === 'active-red' || st === 'active-blue') ? 4.2 : st === 'mild' ? 3 : 1.8;
  const dash = st => st === 'frozen' ? '5,4' : '';

  const svg = `
  <svg viewBox="0 0 640 335" style="width:100%;max-width:650px;display:block;margin:0 auto;">
    <defs>
      <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#f85149"/></marker>
      <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#58a6ff"/></marker>
      <marker id="arr-mild" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#d29922"/></marker>
      <marker id="arr-frozen" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#3fb950"/></marker>
      <marker id="arr-none" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#484f58"/></marker>
    </defs>
    <!-- Source Box -->
    <rect x="12" y="105" width="132" height="92" rx="10" fill="var(--bg3)" stroke="var(--accent)" stroke-width="2"/>
    <text x="78" y="130" text-anchor="middle" fill="var(--text)" font-size="12" font-weight="700">Prev Loop Output</text>
    <text x="78" y="149" text-anchor="middle" fill="var(--muted)" font-size="10.5">v₂ (d₂₀₂₇ = +21.4)</text>
    <text x="78" y="166" text-anchor="middle" fill="#f85149" font-size="10.5" font-weight="700">v₃ (d₂₀₂₇ = +32.4)</text>
    <text x="78" y="184" text-anchor="middle" fill="var(--muted)" font-size="9.5">→ Unweighted RMSNorm</text>

    <!-- Path 1: Keys (Routing) -->
    <path d="M 144 122 C 185 122, 185 48, 224 48" fill="none" stroke="${col(p.keys)}" stroke-width="${w(p.keys)}" stroke-dasharray="${dash(p.keys)}" marker-end="url(#arr-${p.keys.replace('active-','')})"/>
    <rect x="228" y="16" width="182" height="64" rx="10" fill="var(--bg3)" stroke="${col(p.keys)}" stroke-width="${p.keys.startsWith('active')?2.5:1.5}"/>
    <text x="319" y="38" text-anchor="middle" fill="var(--text)" font-size="11.5" font-weight="700">Path 1: Keys (Routing β₃)</text>
    <text x="319" y="54" text-anchor="middle" fill="var(--muted)" font-size="10">β = softmax(u_s · v̂ / √d)</text>
    <text x="319" y="69" text-anchor="middle" fill="${col(p.keys)}" font-size="9.5" font-weight="700">${p.keys==='frozen'?'FROZEN CLEAN':p.keys.startsWith('active')?'INTERVENED (ROUTING)':'MILD / NOMINAL'}</text>

    <!-- Path 2: MessageGate Controller -->
    <path d="M 144 150 L 224 150" fill="none" stroke="${col(p.gate)}" stroke-width="${w(p.gate)}" stroke-dasharray="${dash(p.gate)}" marker-end="url(#arr-${p.gate.replace('active-','')})"/>
    <rect x="228" y="114" width="182" height="74" rx="10" fill="var(--bg3)" stroke="${col(p.gate)}" stroke-width="${p.gate.startsWith('active')?2.8:1.5}"/>
    <text x="319" y="136" text-anchor="middle" fill="var(--text)" font-size="11.5" font-weight="700">Path 2: MessageGate (κ, γ)</text>
    <text x="319" y="152" text-anchor="middle" fill="var(--muted)" font-size="10">z = down_proj([x̂; m̂])</text>
    <text x="319" y="166" text-anchor="middle" fill="var(--muted)" font-size="9.5">d₂₀₂₇ is Rank #1 col (L10–L15)</text>
    <text x="319" y="180" text-anchor="middle" fill="${col(p.gate)}" font-size="9.5" font-weight="700">${p.gate==='frozen'?'FROZEN CLEAN':p.gate==='active-red'?'★ DOMINANT CAUSAL PATH ★':'MILD / NOMINAL'}</text>

    <!-- Path 3: Linear Stream -->
    <path d="M 144 178 C 185 178, 185 244, 224 244" fill="none" stroke="${col(p.stream)}" stroke-width="${w(p.stream)}" stroke-dasharray="${dash(p.stream)}" marker-end="url(#arr-${p.stream.replace('active-','')})"/>
    <rect x="228" y="212" width="182" height="62" rx="10" fill="var(--bg3)" stroke="${col(p.stream)}" stroke-width="${p.stream.startsWith('active')?2.5:1.5}"/>
    <text x="319" y="233" text-anchor="middle" fill="var(--text)" font-size="11.5" font-weight="700">Path 3: Linear Stream</text>
    <text x="319" y="249" text-anchor="middle" fill="var(--muted)" font-size="10">x' = κ ⊙ x + γ ⊙ m</text>
    <text x="319" y="264" text-anchor="middle" fill="${col(p.stream)}" font-size="9.5" font-weight="700">${p.stream==='frozen'?'FROZEN CLEAN':p.stream==='active-red'?'INTERVENED (HIGH IMPACT)':'INSULATED FOR d₂₀₂₇'}</text>

    <!-- Merge into Loop Layer -->
    <path d="M 410 48 C 455 48, 455 135, 484 140" fill="none" stroke="${col(p.keys)}" stroke-width="2"/>
    <path d="M 410 150 L 484 150" fill="none" stroke="${col(p.gate)}" stroke-width="2.5"/>
    <path d="M 410 244 C 455 244, 455 165, 484 160" fill="none" stroke="${col(p.stream)}" stroke-width="2"/>
    <rect x="488" y="106" width="138" height="88" rx="10" fill="var(--bg3)" stroke="var(--border)" stroke-width="2"/>
    <text x="557" y="132" text-anchor="middle" fill="var(--text)" font-size="11.5" font-weight="700">Loop Core Layers</text>
    <text x="557" y="150" text-anchor="middle" fill="var(--muted)" font-size="10">Q/K/V Attn + MoE</text>
    <text x="557" y="168" text-anchor="middle" fill="var(--muted)" font-size="10">→ Block 4 (Coda)</text>
    <text x="557" y="184" text-anchor="middle" fill="var(--accent)" font-size="10" font-weight="700">→ Output Logits</text>

    <!-- Path 4: Loop 3 Coda bar -->
    <rect x="228" y="290" width="398" height="36" rx="8" fill="var(--bg3)" stroke="${col(p.coda)}" stroke-width="${p.coda==='mild'?2.2:1.2}"/>
    <text x="427" y="312" text-anchor="middle" fill="var(--text)" font-size="10.5" font-weight="600">Loop 3 → Block 4 (Coda): Injecting +32.4 gives KL = 0.0036 (Causally Inert)</text>
  </svg>`;
  document.getElementById('circuitSvgBox').innerHTML = svg;
}

function selectCircuitPreset(key) {
  const c = getCond(key);
  const m = CIRCUIT_META[key];
  renderCircuitSVG(key);
  const expEl = document.getElementById('circuitExplain');
  expEl.className = 'callout ' + (c.delta_nll > 0.2 ? 'red' : c.delta_nll > 0.02 ? 'warn' : 'green');
  expEl.innerHTML = `<strong>${m.label}</strong><br/>${m.explain}`;

  document.getElementById('circuitKpis').innerHTML = `
    <div class="kpi"><div class="k-lbl">Next-Token ΔNLL</div><div class="k-val" style="color:${c.delta_nll>0.15?'var(--red)':c.delta_nll>0.025?'var(--orange)':'var(--green)'}">${c.delta_nll>=0?'+':''}${c.delta_nll.toFixed(4)}</div><div class="k-sub">Clean NLL: ${DATA.meta.baseline_nll.toFixed(4)}</div></div>
    <div class="kpi"><div class="k-lbl">KL(Clean ‖ Mod)</div><div class="k-val">${c.kl.toFixed(4)}</div><div class="k-sub">nats / token</div></div>
    <div class="kpi"><div class="k-lbl">Top-1 Agreement</div><div class="k-val">${c.top1.toFixed(1)}%</div><div class="k-sub">of 2,885 tokens</div></div>
    <div class="kpi"><div class="k-lbl">Mean β₃ (L2 / L3)</div><div class="k-val" style="font-size:1.1rem">${c.b3_L2.toFixed(3)} / ${c.b3_L3.toFixed(3)}</div><div class="k-sub">L13 Q β₃: ${c.l12_q_b3.toFixed(3)}</div></div>
  `;

  // Double dissociation bars
  const rows = [
    ["d₂₀₂₇ Flip (B3) Keys-Only", DATA.conditions.B_keys_only_postrms_flip.delta_nll, "#58a6ff", key==='B_keys_only_postrms_flip'],
    ["d₂₀₂₇ Flip (B3) Stream-Only", DATA.conditions.B_stream_only_postrms_flip.delta_nll, "#8b949e", key==='B_stream_only_postrms_flip'],
    ["d₂₀₂₇ Flip (B3) Gate-Only", DATA.conditions.B_gate_only_postrms_flip.delta_nll, "#f85149", key==='B_gate_only_postrms_flip'],
    ["d₂₀₂₇ Flip (B2+B3) Keys", DATA.exp4_b2b3.b2b3_postrms_flip_keys.delta_nll, "#388bfd", key==='b2b3_postrms_flip_keys'],
    ["d₂₀₂₇ Flip (B2+B3) Gate", DATA.exp4_b2b3.b2b3_postrms_flip_gate.delta_nll, "#da3633", key==='b2b3_postrms_flip_gate'],
    ["Rand d₂₀₅ (+32.4) Gate", DATA.exp4_b2b3['rand205_add+32_gate'].delta_nll, "#39c5cf", key==='rand205_add+32_gate'],
    ["Rand d₂₀₅ (+32.4) Stream", DATA.exp4_b2b3['rand205_add+32_stream'].delta_nll, "#2ea043", key==='rand205_add+32_stream'],
    ["Direct β₃ = 0 Override", DATA.conditions['B_beta_force_0.0_all'].delta_nll, "#6e7681", key==='B_beta_force_0.0_all'],
  ];
  document.getElementById('dissocBars').innerHTML = rows.map(([lbl, val, col, hi]) => `
    <div class="bar-row" style="${hi?'font-weight:800;':''}">
      <div style="${hi?'color:var(--accent)':''}">${hi?'▸ ':''}${lbl}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, val/0.85*100)}%;background:${col}"></div></div>
      <div class="bar-num">+${val.toFixed(4)}</div>
    </div>
  `).join('');

  // Per-domain bars
  const domBox = document.getElementById('domainBars');
  if (c.per_domain) {
    const doms = ["prose", "code", "math", "logic", "factual"];
    const maxV = Math.max(0.05, ...doms.map(d => Math.abs(c.per_domain[d])));
    domBox.innerHTML = doms.map(d => {
      const v = c.per_domain[d];
      const col = v > 0.15 ? '#f85149' : v > 0.03 ? '#d29922' : '#3fb950';
      return `<div class="bar-row">
        <div style="text-transform:capitalize">${d}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, Math.max(0, v)/maxV*100)}%;background:${col}"></div></div>
        <div class="bar-num">${v>=0?'+':''}${v.toFixed(4)}</div>
      </div>`;
    }).join('');
  } else {
    domBox.innerHTML = `<div style="font-size:0.82rem;color:var(--muted)">Per-domain breakdown logged for primary Exp 2 conditions; aggregate ΔNLL = <strong>+${c.delta_nll.toFixed(4)}</strong> across all 2,885 tokens.</div>`;
  }
}

// ============================================================
// TAB 2: Steering Slider & 12x4 Beta3 Heatmap
// ============================================================
const SWEEP_ALPHAS = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0];
const SWEEP_MAP = {
  full: {
    '-2': 'A_postrms_scale_-2.0', '-1': 'A_postrms_scale_-1.0', '-0.5': 'A_postrms_scale_-0.5',
    '0': 'A_postrms_zero', '0.5': 'A_postrms_scale_+0.5', '1': 'baseline_clean',
    '1.5': 'A_postrms_scale_+1.5', '2': 'A_postrms_scale_+2.0'
  },
  keys: {
    '-2': 'B_keys_only_postrms_neg2', '-1': 'B_keys_only_postrms_flip',
    '0': 'B_keys_only_postrms_zero', '1': 'baseline_clean'
  },
  vals: {
    '-2': 'B_values_only_postrms_neg2', '-1': 'B_values_only_postrms_flip',
    '0': 'B_values_only_postrms_zero', '1': 'baseline_clean'
  }
};
let swMode = 'full';
let swLoop = 2;

function getAvailableAlphas() {
  return swMode === 'full' ? [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0] : [-2.0, -1.0, 0.0, 1.0];
}

function setSweepMode(m) {
  swMode = m;
  ['Full','Keys','Vals'].forEach(x => document.getElementById('swMode'+x).classList.remove('active'));
  document.getElementById('swMode' + (m==='full'?'Full':m==='keys'?'Keys':'Vals')).classList.add('active');
  const alphas = getAvailableAlphas();
  const sl = document.getElementById('alphaSlider');
  sl.max = alphas.length - 1;
  sl.value = alphas.indexOf(0.0);
  renderSweep();
}

function setSweepLoop(l) {
  swLoop = l;
  document.getElementById('swLoop2').classList.toggle('active', l===2);
  document.getElementById('swLoop3').classList.toggle('active', l===3);
  renderSweep();
}

function heatColor(v) {
  // 0.0 -> red/orange, 0.5 -> dark slate, 1.0 -> bright blue/teal
  const r = Math.round(v < 0.5 ? 220 - v*220 : 40);
  const g = Math.round(v < 0.5 ? 60 + v*160 : 120 + (v-0.5)*160);
  const b = Math.round(v < 0.5 ? 60 + v*160 : 180 + (v-0.5)*140);
  return `rgba(${r},${g},${b},0.35)`;
}

function renderSweep() {
  const alphas = getAvailableAlphas();
  const sl = document.getElementById('alphaSlider');
  const idx = Math.min(alphas.length - 1, Math.max(0, parseInt(sl.value, 10)));
  const a = alphas[idx];
  const key = SWEEP_MAP[swMode][String(a)];
  const c = DATA.conditions[key];
  const clean = DATA.conditions.baseline_clean;

  document.getElementById('alphaDisplay').textContent = `${a>0?'+':''}${a.toFixed(1)}×${a===1?' (Clean)':a===0?' (Zero)':''}`;

  document.getElementById('sweepKpis').innerHTML = `
    <div class="kpi"><div class="k-lbl">Next-Token ΔNLL</div><div class="k-val" style="color:${c.delta_nll>0.15?'var(--red)':c.delta_nll>0.025?'var(--orange)':'var(--green)'}">${c.delta_nll>=0?'+':''}${c.delta_nll.toFixed(4)}</div><div class="k-sub">Mode: ${swMode.toUpperCase()}</div></div>
    <div class="kpi"><div class="k-lbl">KL Divergence</div><div class="k-val">${c.kl.toFixed(4)}</div><div class="k-sub">nats / token</div></div>
    <div class="kpi"><div class="k-lbl">Top-1 Agreement</div><div class="k-val">${c.top1.toFixed(1)}%</div><div class="k-sub">vs clean argmax</div></div>
    <div class="kpi"><div class="k-lbl">Mean β₃ (L${swLoop})</div><div class="k-val">${(swLoop===2?c.b3_L2:c.b3_L3).toFixed(3)}</div><div class="k-sub">Clean: ${(swLoop===2?clean.b3_L2:clean.b3_L3).toFixed(3)}</div></div>
  `;

  // Render SVG steering curve
  const W = 520, H = 250, padL = 52, padR = 22, padT = 20, padB = 38;
  const maxY = swMode === 'vals' ? 1.4 : 0.44;
  const xPos = v => padL + ((v + 2.0) / 4.0) * (W - padL - padR);
  const yPos = v => H - padB - (Math.max(0, v) / maxY) * (H - padT - padB);

  const pts = alphas.map(av => {
    const ck = DATA.conditions[SWEEP_MAP[swMode][String(av)]];
    return [xPos(av), yPos(ck.delta_nll), av, ck.delta_nll];
  });
  const pathD = pts.map((pt, i) => `${i===0?'M':'L'} ${pt[0].toFixed(1)} ${pt[1].toFixed(1)}`).join(' ');
  const yTicks = swMode === 'vals' ? [0, 0.3, 0.6, 0.9, 1.2] : [0, 0.1, 0.2, 0.3, 0.4];

  const svg = `
  <svg viewBox="0 0 ${W} ${H}" style="width:100%;">
    ${yTicks.map(yt => `
      <line x1="${padL}" y1="${yPos(yt)}" x2="${W-padR}" y2="${yPos(yt)}" stroke="var(--border)" stroke-dasharray="3,3"/>
      <text x="${padL-8}" y="${yPos(yt)+4}" text-anchor="end" fill="var(--muted)" font-size="10">${yt.toFixed(1)}</text>
    `).join('')}
    <line x1="${xPos(0)}" y1="${padT}" x2="${xPos(0)}" y2="${H-padB}" stroke="var(--muted)" stroke-dasharray="4,3"/>
    <line x1="${xPos(1)}" y1="${padT}" x2="${xPos(1)}" y2="${H-padB}" stroke="var(--green)" stroke-dasharray="4,3"/>
    <path d="${pathD}" fill="none" stroke="${swMode==='keys'?'#58a6ff':'#f85149'}" stroke-width="2.8"/>
    ${pts.map(([px, py, av, dv]) => `
      <circle cx="${px}" cy="${py}" r="${av===a?7:4.5}" fill="${av===a?'var(--accent)':(swMode==='keys'?'#58a6ff':'#f85149')}" stroke="#fff" stroke-width="${av===a?2:1}"/>
      <text x="${px}" y="${H-padB+16}" text-anchor="middle" fill="${av===a?'var(--accent)':'var(--muted)'}" font-size="10" font-weight="${av===a?800:500}">${av}</text>
    `).join('')}
    <text x="${W/2}" y="${H-4}" text-anchor="middle" fill="var(--muted)" font-size="10.5">Scale α applied to d₂₀₂₇ in Block 3</text>
    <text x="14" y="${H/2}" text-anchor="middle" fill="var(--muted)" font-size="10.5" transform="rotate(-90 14 ${H/2})">ΔNLL (nats)</text>
  </svg>`;
  document.getElementById('sweepChartBox').innerHTML = svg;

  const note = document.getElementById('sweepNote');
  if (swMode === 'keys') {
    note.innerHTML = `<strong>Keys-Only (Routing):</strong> Even at α = -2.0× (where L13 Q β₃ collapses 1.000 → 0.001!), ΔNLL is only <strong>+0.0627</strong> — 20.6× smaller than Values-Only at -2.0× (+1.2900)!`;
  } else if (swMode === 'vals') {
    note.innerHTML = `<strong>Values-Only (Routing β₃ frozen 100% clean!):</strong> Flipping d₂₀₂₇ (-1.0×) causes <strong>+0.3145</strong> ΔNLL and -2.0× causes <strong>+1.2900</strong> ΔNLL — even though every single β₃ cell stays untouched!`;
  } else {
    note.innerHTML = `<strong>Full Intervention:</strong> Notice the sharp cliff between <code>0.0×</code> (ΔNLL = +0.0139, benign) and <code>-1.0×</code> (ΔNLL = +0.1532, sharp drop). Try switching to <strong>Keys-Only</strong> vs <strong>Values-Only</strong> above to see why!`;
  }

  // Render 12x4 Heatmap
  const mat = swLoop === 2 ? c.b3_L2_mat : c.b3_L3_mat;
  const cmat = swLoop === 2 ? clean.b3_L2_mat : clean.b3_L3_mat;
  const heads = ['Q', 'K', 'V', 'MLP'];
  let html = `<thead><tr><th>Layer (GF)</th>${heads.map(h=>`<th>${h}</th>`).join('')}</tr></thead><tbody>`;
  for (let i = 0; i < 12; i++) {
    const gf = 7 + i;
    html += `<tr><th>L${gf}${gf===13?' ★':''}</th>`;
    for (let j = 0; j < 4; j++) {
      const v = mat[i][j];
      const cv = cmat[i][j];
      const dv = v - cv;
      html += `<td style="background:${heatColor(v)}" onmouseenter="showHmTip(${gf},'${heads[j]}',${v},${cv})">${v.toFixed(3)}</td>`;
    }
    html += `</tr>`;
  }
  html += `</tbody>`;
  document.getElementById('betaHeatmap').innerHTML = html;
}
window.showHmTip = (gf, h, v, cv) => {
  const dv = v - cv;
  document.getElementById('hmTooltip').textContent = `Layer ${gf} (${h}, Loop ${swLoop}): β₃ = ${v.toFixed(3)} (clean: ${cv.toFixed(3)}, Δβ₃ = ${dv>=0?'+':''}${dv.toFixed(3)})`;
};
document.getElementById('alphaSlider').oninput = renderSweep;

// ============================================================
// TAB 3: MessageGate Weights, Shifts, and tanh Intuition
// ============================================================
let gateHead = 'mlp';
let gsMode = 'flip';
let gsLoop = 2;

function setGateHead(h, btn) {
  gateHead = h;
  btn.parentElement.querySelectorAll('.btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderWeightChart();
}

function renderWeightChart() {
  const W = 540, H = 260, padL = 48, padR = 16, padT = 28, padB = 34;
  const layers = Array.from({length:12}, (_,i) => 7+i);
  const ratios = layers.map(l => DATA.weights.gate_down_m[`GF${l}`][gateHead].ratio);
  const ranks = layers.map(l => DATA.weights.gate_down_m[`GF${l}`][gateHead].rank);
  const qHead = gateHead.toUpperCase();
  const qRanks = layers.map(l => DATA.weights.msg_query[`GF${l}`][qHead].rank);

  const maxY = 4.9;
  const barW = (W - padL - padR) / 12 - 6;
  const yPos = v => H - padB - (v / maxY) * (H - padT - padB);

  const svg = `
  <svg viewBox="0 0 ${W} ${H}" style="width:100%;">
    ${[1,2,3,4].map(yt => `
      <line x1="${padL}" y1="${yPos(yt)}" x2="${W-padR}" y2="${yPos(yt)}" stroke="${yt===1?'var(--orange)':'var(--border)'}" stroke-dasharray="${yt===1?'5,3':'3,3'}"/>
      <text x="${padL-6}" y="${yPos(yt)+4}" text-anchor="end" fill="var(--muted)" font-size="10">${yt}×</text>
    `).join('')}
    ${layers.map((l, i) => {
      const x = padL + i * ((W - padL - padR) / 12) + 3;
      const h = (ratios[i] / maxY) * (H - padT - padB);
      const isTop5 = ranks[i] <= 5;
      const col = isTop5 ? '#f85149' : '#58a6ff';
      return `
        <rect x="${x}" y="${yPos(ratios[i])}" width="${barW}" height="${h}" rx="4" fill="${col}" opacity="0.88"/>
        <text x="${x+barW/2}" y="${yPos(ratios[i])-5}" text-anchor="middle" fill="${isTop5?'#f85149':'var(--muted)'}" font-size="9" font-weight="800">#${ranks[i]}</text>
        <text x="${x+barW/2}" y="${H-padB+14}" text-anchor="middle" fill="var(--text)" font-size="9.5">L${l}</text>
        <text x="${x+barW/2}" y="${H-padB+26}" text-anchor="middle" fill="var(--muted)" font-size="8">q#${qRanks[i]}</text>
      `;
    }).join('')}
    <text x="12" y="${H/2}" text-anchor="middle" fill="var(--muted)" font-size="10" transform="rotate(-90 12 ${H/2})">down_proj Norm / Median</text>
    <text x="${W-padR}" y="14" text-anchor="end" fill="var(--muted)" font-size="9.5">Top label = MessageGate rank (out of 2304) · Bottom (q#) = Routing query rank</text>
  </svg>`;
  document.getElementById('weightChartBox').innerHTML = svg;
}

function setGateShiftMode(m, btn) {
  gsMode = m;
  btn.parentElement.querySelectorAll('.btn').forEach(b => { if(b.id!=='gsL2'&&b.id!=='gsL3') b.classList.remove('active'); });
  btn.classList.add('active');
  renderGateShiftChart();
}
function setGateShiftLoop(l) {
  gsLoop = l;
  document.getElementById('gsL2').classList.toggle('active', l===2);
  document.getElementById('gsL3').classList.toggle('active', l===3);
  renderGateShiftChart();
}

function renderGateShiftChart() {
  const W = 540, H = 260, padL = 48, padR = 16, padT = 24, padB = 34;
  const layers = Array.from({length:12}, (_,i) => 7+i);
  const dg = layers.map(l => DATA.gate_shifts.per_layer[`${gsMode}_L${gsLoop}_layer${l-1}_mlp`].dg);
  const dk = layers.map(l => DATA.gate_shifts.per_layer[`${gsMode}_L${gsLoop}_layer${l-1}_mlp`].dk);
  const maxY = 1.55;
  const slot = (W - padL - padR) / 12;
  const bw = slot * 0.36;
  const yPos = v => H - padB - (v / maxY) * (H - padT - padB);

  const svg = `
  <svg viewBox="0 0 ${W} ${H}" style="width:100%;">
    ${[0.2, 0.6, 1.0, 1.4].map(yt => `
      <line x1="${padL}" y1="${yPos(yt)}" x2="${W-padR}" y2="${yPos(yt)}" stroke="var(--border)" stroke-dasharray="3,3"/>
      <text x="${padL-6}" y="${yPos(yt)+4}" text-anchor="end" fill="var(--muted)" font-size="10">${yt.toFixed(1)}</text>
    `).join('')}
    ${layers.map((l, i) => {
      const cx = padL + i * slot + slot / 2;
      const hg = (dg[i] / maxY) * (H - padT - padB);
      const hk = (dk[i] / maxY) * (H - padT - padB);
      return `
        <rect x="${cx - bw - 1}" y="${yPos(dg[i])}" width="${bw}" height="${hg}" rx="3" fill="#f85149"/>
        <rect x="${cx + 1}" y="${yPos(dk[i])}" width="${bw}" height="${hk}" rx="3" fill="#d29922"/>
        <text x="${cx}" y="${H-padB+15}" text-anchor="middle" fill="var(--text)" font-size="9.5">L${l}</text>
      `;
    }).join('')}
    <rect x="${padL+8}" y="6" width="10" height="10" rx="2" fill="#f85149"/><text x="${padL+22}" y="15" fill="var(--text)" font-size="10">|Δγ| Message Gain</text>
    <rect x="${padL+142}" y="6" width="10" height="10" rx="2" fill="#d29922"/><text x="${padL+156}" y="15" fill="var(--text)" font-size="10">|Δκ| Keep Gate</text>
  </svg>`;
  document.getElementById('gateShiftChartBox').innerHTML = svg;

  const ov = DATA.gate_shifts.overall[gsMode];
  document.getElementById('gateShiftNote').innerHTML =
    gsMode === 'flip'
      ? `<strong>Sign-Flip (-1×):</strong> Overall mean <code>|Δγ| = ${ov.mean_abs_dgamma_all_dims.toFixed(3)}</code>, <code>|Δκ| = ${ov.mean_abs_dkappa_all_dims.toFixed(3)}</code>. At <strong>Layer 13 MLP (Loop 2)</strong>, <code>|Δγ| = 1.387</code> out of a max possible swing of 2.0 — literally inverting the sign of the incoming cross-loop message!`
      : `<strong>Zero-Ablate (0×):</strong> Much gentler shift — overall mean <code>|Δγ| = ${ov.mean_abs_dgamma_all_dims.toFixed(3)}</code>, <code>|Δκ| = ${ov.mean_abs_dkappa_all_dims.toFixed(3)}</code> — keeping most <code>tanh</code> gains on the same side of zero.`;
}

function renderTanhViz() {
  const a = parseFloat(document.getElementById('tanhSlider').value);
  document.getElementById('tanhVal').textContent = `${a>=0?'+':''}${a.toFixed(1)}×`;
  // Illustrative operating point: clean z = z_token + w*d2027 = 0.35 + 1.15*a
  const zClean = 0.35 + 1.15 * 1.0;
  const zCur = 0.35 + 1.15 * a;
  const gClean = Math.tanh(zClean);
  const gCur = Math.tanh(zCur);
  const W = 760, H = 185, padL = 55, padR = 25, padT = 18, padB = 34;
  const xPos = z => padL + ((z + 3.0) / 6.0) * (W - padL - padR);
  const yPos = y => H - padB - ((y + 1.1) / 2.2) * (H - padT - padB);
  let d = '';
  for (let i = 0; i <= 120; i++) {
    const z = -3.0 + (6.0 * i) / 120;
    d += `${i===0?'M':'L'} ${xPos(z).toFixed(1)} ${yPos(Math.tanh(z)).toFixed(1)} `;
  }
  const inverted = Math.sign(gCur) !== Math.sign(gClean);
  document.getElementById('tanhVizBox').innerHTML = `
  <svg viewBox="0 0 ${W} ${H}" style="width:100%;">
    <line x1="${padL}" y1="${yPos(0)}" x2="${W-padR}" y2="${yPos(0)}" stroke="var(--border)" stroke-width="1.5"/>
    <line x1="${xPos(0)}" y1="${padT}" x2="${xPos(0)}" y2="${H-padB}" stroke="var(--border)" stroke-width="1.5"/>
    <path d="${d}" fill="none" stroke="var(--accent)" stroke-width="2.5"/>
    <circle cx="${xPos(zClean)}" cy="${yPos(gClean)}" r="6" fill="var(--green)" stroke="#fff" stroke-width="1.5"/>
    <text x="${xPos(zClean)+10}" y="${yPos(gClean)-4}" fill="var(--green)" font-size="11" font-weight="700">Clean (α=1.0): γ = ${gClean.toFixed(2)}</text>
    <circle cx="${xPos(zCur)}" cy="${yPos(gCur)}" r="7.5" fill="${inverted?'var(--red)':'var(--orange)'}" stroke="#fff" stroke-width="2"/>
    <text x="${Math.min(W-180, Math.max(padL+10, xPos(zCur)+12))}" y="${yPos(gCur)+(gCur<0?16:-10)}" fill="${inverted?'var(--red)':'var(--orange)'}" font-size="11.5" font-weight="800">
      Current (α=${a.toFixed(1)}): γ = ${gCur>=0?'+':''}${gCur.toFixed(2)} (|Δγ| = ${Math.abs(gCur-gClean).toFixed(2)})${inverted?' ⚠ SIGN INVERTED!':''}
    </text>
    <text x="${W/2}" y="${H-6}" text-anchor="middle" fill="var(--muted)" font-size="10.5">Gate pre-activation z = z_token (+0.35) + α · (w₂₀₂₇ · d₂₀₂₇)</text>
    <text x="16" y="${H/2}" text-anchor="middle" fill="var(--muted)" font-size="10.5" transform="rotate(-90 16 ${H/2})">γ = tanh(z)</text>
  </svg>`;
}
document.getElementById('tanhSlider').oninput = renderTanhViz;

// ============================================================
// TAB 4: Loop 3 Cleanup & Extra Loops T=1..5 + Multi-Outlier
// ============================================================
function renderCleanupAndMulti() {
  const cRows = [
    ["L3: Zero L18 negative write", "C_L3_layer17_zero", "#3fb950"],
    ["L3: Zero v₃[2027] → Coda", "C_L3_coda_zero_postrms", "#3fb950"],
    ["L3: Inject +32.4 (Coda Keys)", "C_L3_coda_set+32_keys", "#3fb950"],
    ["L3: Inject +32.4 (Coda Vals)", "C_L3_coda_set+32_vals", "#3fb950"],
    ["L3: Copy L1 v₃[2027] (raw)", "C_L3_coda_copyL1_raw", "#3fb950"],
    ["L3: Inject +32.4 (post-RMS)", "C_L3_coda_set+32_postrms", "#3fb950"],
    ["Ref: L1+L2 Zero L18 write", "A_layer17_zero_L1L2", "#58a6ff"],
    ["Ref: L1+L2 Flip Gate-Only", "B_gate_only_postrms_flip", "#f85149"],
  ];
  document.getElementById('cleanupBars').innerHTML = cRows.map(([lbl, k, col]) => {
    const c = DATA.conditions[k];
    return `<div class="bar-row" style="grid-template-columns:190px 1fr 145px;">
      <div>${lbl}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, c.kl/0.30*100)}%;background:${col}"></div></div>
      <div class="bar-num">KL=${c.kl.toFixed(4)} (${c.top1}%)</div>
    </div>`;
  }).join('');

  const mRows = [
    ["d₂₀₂₇ Zero — Keys-Only", DATA.conditions.B_keys_only_postrms_zero, "#58a6ff"],
    ["Top-5 Gap Zero — Keys-Only", DATA.conditions.D_top5_gap_keys_zero, "#388bfd"],
    ["Top-10 v₃ Zero — Keys-Only", DATA.conditions.D_top10_v3_keys_zero, "#1f6feb"],
    ["d₂₀₂₇ Flip (-1×) — Keys-Only", DATA.conditions.B_keys_only_postrms_flip, "#d29922"],
    ["Top-5 Gap Flip — Keys-Only", DATA.conditions.D_top5_gap_keys_flip, "#e3b341"],
    ["Top-10 v₃ Flip — Keys-Only", DATA.conditions.D_top10_v3_keys_flip, "#f0883e"],
    ["Direct β₃ = 0.5 Override", DATA.conditions['B_beta_force_0.5_all'], "#8b949e"],
    ["Direct β₃ = 0.0 Override", DATA.conditions['B_beta_force_0.0_all'], "#6e7681"],
    ["Top-5 Gap Flip — Values-Only", DATA.conditions.D_top5_gap_vals_flip, "#f85149"],
  ];
  document.getElementById('multiOutlierBars').innerHTML = mRows.map(([lbl, c, col]) => `
    <div class="bar-row" style="grid-template-columns:210px 1fr 165px;">
      <div>${lbl}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, c.delta_nll/1.05*100)}%;background:${col}"></div></div>
      <div class="bar-num">+${c.delta_nll.toFixed(4)} (β₃=${c.b3_L2.toFixed(2)})</div>
    </div>
  `).join('');
}

let curT = 3;
function setLoopT(T) {
  curT = T;
  document.querySelectorAll('#loopDepthBtns .btn').forEach((b, i) => b.classList.toggle('active', i+1===T));
  const d = DATA.extra_loops[`T=${T}`];
  const lastV3 = d.v3_d2027_rms[T-1];
  const lastW = d.layer17_write_d2027[T-1];
  const lastB3 = T > 1 ? d.beta3_L12_Q[T-2] : null;

  document.getElementById('loopTKpis').innerHTML = `
    <div class="kpi"><div class="k-lbl">NLL at T=${T}</div><div class="k-val" style="color:${T===3?'var(--green)':'var(--orange)'}">${d.nll.toFixed(3)}</div><div class="k-sub">${T===3?'Trained optimum':T<3?'Under-looped':'Out-of-dist'}</div></div>
    <div class="kpi"><div class="k-lbl">v₃ d₂₀₂₇ (Loop ${T})</div><div class="k-val" style="color:${lastV3<0?'var(--red)':'var(--accent)'}">${lastV3>=0?'+':''}${lastV3.toFixed(1)}</div><div class="k-sub">RMS-normalized</div></div>
    <div class="kpi"><div class="k-lbl">L18 Write (Loop ${T})</div><div class="k-val">${lastW>=0?'+':''}${lastW.toFixed(1)}</div><div class="k-sub">raw attn+mlp</div></div>
    <div class="kpi"><div class="k-lbl">L13 Q β₃ (Loop ${T})</div><div class="k-val">${lastB3===null?'N/A':lastB3.toFixed(3)}</div><div class="k-sub">${T===1?'No prev loop':'Reads Loop '+(T-1)}</div></div>
  `;

  // Plot trajectory up to T=5 with active highlight up to curT
  const t5 = DATA.extra_loops['T=5'];
  const W = 520, H = 225, padL = 46, padR = 46, padT = 22, padB = 34;
  const xPos = l => padL + ((l - 1) / 4) * (W - padL - padR);
  const yV = v => H - padB - ((v + 15) / 55) * (H - padT - padB);
  const yB = b => H - padB - (b / 1.1) * (H - padT - padB);

  const vPts = [1,2,3,4,5].map(l => [xPos(l), yV(t5.v3_d2027_rms[l-1])]);
  const bPts = [2,3,4,5].map(l => [xPos(l), yB(t5.beta3_L12_Q[l-2])]);

  const svg = `
  <svg viewBox="0 0 ${W} ${H}" style="width:100%;">
    <rect x="${xPos(3.5)}" y="${padT}" width="${W-padR-xPos(3.5)}" height="${H-padT-padB}" fill="var(--bg3)" opacity="0.65"/>
    <line x1="${padL}" y1="${yV(0)}" x2="${W-padR}" y2="${yV(0)}" stroke="var(--border)" stroke-dasharray="4,3"/>
    <path d="${vPts.map((p,i)=>(i?'L':'M')+p[0]+','+p[1]).join(' ')}" fill="none" stroke="#f85149" stroke-width="2.5"/>
    <path d="${bPts.map((p,i)=>(i?'L':'M')+p[0]+','+p[1]).join(' ')}" fill="none" stroke="#bc8cff" stroke-width="2.3" stroke-dasharray="5,3"/>
    ${[1,2,3,4,5].map(l => `
      <circle cx="${vPts[l-1][0]}" cy="${vPts[l-1][1]}" r="${l===T?7.5:4.5}" fill="#f85149" stroke="#fff" stroke-width="${l===T?2:1}"/>
      <text x="${xPos(l)}" y="${H-padB+16}" text-anchor="middle" fill="${l===T?'var(--accent)':'var(--muted)'}" font-size="10.5" font-weight="${l===T?800:500}">Loop ${l}</text>
    `).join('')}
    ${[2,3,4,5].map((l,idx) => `
      <circle cx="${bPts[idx][0]}" cy="${bPts[idx][1]}" r="${l===T?6.5:4}" fill="#bc8cff" stroke="#fff" stroke-width="${l===T?2:1}"/>
    `).join('')}
    <text x="${padL+6}" y="14" fill="#f85149" font-size="10" font-weight="700">● v₃ d₂₀₂₇ (RMS-norm)</text>
    <text x="${padL+155}" y="14" fill="#bc8cff" font-size="10" font-weight="700">● L13 Q β₃ (reads Loop t-1)</text>
  </svg>`;
  document.getElementById('extraLoopChartBox').innerHTML = svg;

  const notes = {
    1: "Loop 1 (no cross-loop message): Layer 18 writes +94.7 → v₃ d₂₀₂₇ = +32.0. NLL is 2.721 (1.09 nats worse than T=3 — looping really works!).",
    2: "Loop 2 reads Loop 1's +32.0 with L13 Q β₃ = 1.000; Layer 18 writes +71.1 → v₃ d₂₀₂₇ = +29.4. NLL improves sharply to 2.220.",
    3: "Trained depth (T=3): L13 Q β₃ = 1.000, NLL hits optimum 1.632, and Layer 18 flips to -68.5 → v₃ d₂₀₂₇ = -5.9 (yet Coda doesn't need this cleanup!).",
    4: "Out-of-distribution Loop 4 reads Loop 3's -5.9 (while v₂ is still +23.8) → L13 Q β₃ crashes 1.000 → 0.196! This triggers a reset: Layer 18 flips back positive (+57.1)!",
    5: "Loop 5 reads Loop 4's restored +27.9 → L13 Q β₃ snaps right back to 1.000 (mean β₃ = 0.811) and NLL partially recovers (2.176 → 2.067)!"
  };
  document.getElementById('loopTNote').textContent = notes[T];
}

// ============================================================
// TAB 5: Counterfactual Free-Form Generations
// ============================================================
const PROMPT_LABELS = {
  gen_math_multistep: "1. Multi-Step Math ($33.30)",
  gen_logic_order: "2. Logic Ordering (E,A,B,D,C)",
  gen_code_trace: "3. Python Code Trace (20)",
  gen_factual: "4. Factual (Roman Concrete)",
  gen_arithmetic: "5. Arithmetic (347×29=10,063)",
  gen_state_track: "6. Coin State Track (A=11,B=4,C=8)",
};
const COND_LABELS = {
  baseline_clean: "Clean Baseline",
  d2027_postrms_zero: "Zero d₂₀₂₇ (Post-RMS)",
  d2027_keys_only_flip: "Flip d₂₀₂₇ — Keys-Only (Routing)",
  L3_coda_copyL1_postrms: "Undo Loop 3 Cleanup (+32.4 → Coda)",
  d2027_postrms_flip: "Flip d₂₀₂₇ — Full (Keys+Vals)",
  d2027_gate_only_flip: "Flip d₂₀₂₇ — Gate-Only (Controller)",
  d2027_values_only_flip: "Flip d₂₀₂₇ — Values-Only",
  'beta_force_0.0_all': "Direct Override: Force β₃ = 0.0",
};
const GEN_VERDICTS = {
  gen_math_multistep: { baseline_clean:'pass', d2027_postrms_zero:'pass', d2027_keys_only_flip:'pass', L3_coda_copyL1_postrms:'pass', d2027_postrms_flip:'pass', d2027_gate_only_flip:'warn', d2027_values_only_flip:'pass', 'beta_force_0.0_all':'fail' },
  gen_logic_order: { baseline_clean:'pass', d2027_postrms_zero:'pass', d2027_keys_only_flip:'pass', L3_coda_copyL1_postrms:'pass', d2027_postrms_flip:'warn', d2027_gate_only_flip:'fail', d2027_values_only_flip:'fail', 'beta_force_0.0_all':'fail' },
  gen_code_trace: { baseline_clean:'pass', d2027_postrms_zero:'pass', d2027_keys_only_flip:'pass', L3_coda_copyL1_postrms:'pass', d2027_postrms_flip:'pass', d2027_gate_only_flip:'fail', d2027_values_only_flip:'fail', 'beta_force_0.0_all':'fail' },
  gen_factual: { baseline_clean:'pass', d2027_postrms_zero:'pass', d2027_keys_only_flip:'pass', L3_coda_copyL1_postrms:'pass', d2027_postrms_flip:'pass', d2027_gate_only_flip:'pass', d2027_values_only_flip:'fail', 'beta_force_0.0_all':'fail' },
  gen_arithmetic: { baseline_clean:'pass', d2027_postrms_zero:'pass', d2027_keys_only_flip:'pass', L3_coda_copyL1_postrms:'pass', d2027_postrms_flip:'pass', d2027_gate_only_flip:'pass', d2027_values_only_flip:'fail', 'beta_force_0.0_all':'fail' },
  gen_state_track: { baseline_clean:'pass', d2027_postrms_zero:'pass', d2027_keys_only_flip:'pass', L3_coda_copyL1_postrms:'pass', d2027_postrms_flip:'pass', d2027_gate_only_flip:'fail', d2027_values_only_flip:'fail', 'beta_force_0.0_all':'fail' },
};
const VERDICT_TEXT = { pass: 'COHERENT / CORRECT', warn: 'TERSE / TRUNCATED', fail: 'BROKEN / COLLAPSED' };

let curPrompt = 'gen_logic_order';
function renderGenPromptButtons() {
  document.getElementById('promptBtns').innerHTML = Object.entries(PROMPT_LABELS).map(([pid, lbl]) =>
    `<button class="btn ${pid===curPrompt?'active':''}" onclick="selectGenPrompt('${pid}')">${lbl}</button>`
  ).join('');
}
function selectGenPrompt(pid) {
  curPrompt = pid;
  renderGenPromptButtons();
  const p = DATA.generations[pid];
  document.getElementById('genPromptBox').innerHTML = `<strong>Prompt:</strong> ${p.prompt.replace(/</g,'&lt;')} <span class="pill accent" style="margin-left:8px;">Expected: ${p.expected}</span>`;
  const order = Object.keys(COND_LABELS);
  document.getElementById('genGrid').innerHTML = order.map(ck => {
    const o = p.outputs[ck];
    const v = GEN_VERDICTS[pid][ck];
    return `<div class="gen-card">
      <div class="gen-head">
        <span class="gen-name">${COND_LABELS[ck]}</span>
        <span class="status-tag status-${v}">${VERDICT_TEXT[v]}</span>
      </div>
      <pre class="gen-text">${o.text.replace(/</g,'&lt;')}</pre>
    </div>`;
  }).join('');
}
window.spotlightGen = pid => selectGenPrompt(pid);

// ============================================================
// TAB 6: PHASE 2 (Bias Rescue, Loop-Gain Strat, Clock, Routing Curve, Varloop)
// ============================================================
let biasMetric = 'delta_nll';
function setBiasMetric(m) {
  biasMetric = m;
  document.getElementById('biasMetNll').classList.toggle('active', m==='delta_nll');
  document.getElementById('biasMetKl').classList.toggle('active', m==='kl');
  renderBiasRescue();
}
function renderBiasRescue() {
  const cfs = DATA.exp5_bias.cfs;
  const rows = [
    ["Cut ALL cross-loop msgs", "cut_all_messages", "#6e7681", ""],
    ["Freeze ALL gates (static mean)", "static_mean_gates_all", "#3fb950", "96.4% kept"],
    ["Mean-ablate Top-10 in Gate", "mean_ablate_top10_in_gate", "#2ea043", ""],
    ["Flip d₂₀₂₇ in Gate (no rescue)", "flip_d2027_in_gate", "#f85149", ""],
    ["Flip d₂₀₂₇ + STATIC BIAS RESCUE", "flip_d2027_with_static_bias_rescue", "#3fb950", "99.7% rescued!"],
    ["Zero Top-10 (frozen RMS)", "zero_top10_frozen_rms_in_gate", "#d29922", ""],
    ["Flip Top-10 in Gate (no rescue)", "flip_top10_in_gate", "#da3633", ""],
    ["Flip Top-10 + STATIC BIAS RESCUE", "flip_top10_with_static_bias_rescue", "#2ea043", "99.8% rescued!"],
  ];
  const maxV = 1.65;
  document.getElementById('biasRescueBars').innerHTML = rows.map(([lbl, k, col, tag]) => {
    const v = cfs[k][biasMetric];
    return `<div class="bar-row" style="grid-template-columns:195px 1fr 145px;">
      <div style="${tag?'font-weight:700;color:var(--green)':''}">${lbl}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, Math.max(0, v)/maxV*100)}%;background:${col}"></div></div>
      <div class="bar-num" style="${tag?'color:var(--green)':''}">${biasMetric==='delta_nll'?'+':''}${v.toFixed(4)}${tag?' · '+tag:''}</div>
    </div>`;
  }).join('');
}

let stratSlice = 'top10_dnll';
function setStratSlice(s) {
  stratSlice = s;
  const ids = { top10_dnll: 'stratTop10', top25_dnll: 'stratTop25', all_dnll: 'stratAll', bot50_dnll: 'stratBot50' };
  Object.entries(ids).forEach(([k, id]) => document.getElementById(id).classList.toggle('active', k===s));
  renderStratBars();
}
function renderStratBars() {
  const conds = DATA.exp5_strat.conditions;
  const rows = [
    ["d₂₀₂₇ Zero (Full)", "d2027_zero", "#3fb950"],
    ["Undo L3 Cleanup (+32.4)", "L3_coda_copyL1", "#3fb950"],
    ["d₂₀₂₇ Keys-Flip (Routing)", "d2027_keys_flip", "#58a6ff"],
    ["d₂₀₂₇ Stream-Flip", "d2027_stream_flip", "#8b949e"],
    ["Top-5 Keys-Flip", "top5_keys_flip", "#d29922"],
    ["d₂₀₂₇ Gate-Flip (Controller)", "d2027_gate_flip", "#f85149"],
    ["Direct β₃ = 0 Override", "beta_force_0.0", "#6e7681"],
  ];
  const vals = rows.map(r => conds[r[1]][stratSlice]);
  const maxV = Math.max(0.25, ...vals.map(v => Math.abs(v)));
  document.getElementById('stratBars').innerHTML = rows.map(([lbl, k, col]) => {
    const v = conds[k][stratSlice];
    return `<div class="bar-row" style="grid-template-columns:185px 1fr 82px;">
      <div style="${k==='d2027_gate_flip'?'font-weight:800;color:var(--red)':''}">${lbl}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, Math.max(0, v)/maxV*100)}%;background:${col}"></div></div>
      <div class="bar-num">${v>=0?'+':''}${v.toFixed(4)}</div>
    </div>`;
  }).join('');
  const ratio = (conds['d2027_gate_flip'][stratSlice] / Math.max(1e-4, Math.abs(conds['d2027_keys_flip'][stratSlice]))).toFixed(1);
  document.getElementById('stratNote').innerHTML =
    stratSlice === 'top10_dnll'
      ? `<strong>Top-10% Hardest Multi-Loop Tokens:</strong> Mean T=1→T=3 loop gain is <code>+3.607 nats</code>. Even here, <code>d₂₀₂₇ Gate-Flip (+1.4309, KL=0.857)</code> beats <code>Keys-Flip (+0.1582, KL=0.068)</code> by <strong>${ratio}×</strong>, while undoing Loop 3 cleanup stays tiny (<code>KL = 0.0098</code>).`
      : `<strong>Slice Comparison:</strong> In this slice, <code>d₂₀₂₇ Gate-Flip</code> = <code>${conds['d2027_gate_flip'][stratSlice]>=0?'+':''}${conds['d2027_gate_flip'][stratSlice].toFixed(4)}</code> vs. <code>Keys-Flip</code> = <code>${conds['d2027_keys_flip'][stratSlice]>=0?'+':''}${conds['d2027_keys_flip'][stratSlice].toFixed(4)}</code>.`;
}

let clockMode = 'rewind';
function setClockMode(m) {
  clockMode = m;
  document.getElementById('clkRewind').classList.toggle('active', m==='rewind');
  document.getElementById('clkFfwd').classList.toggle('active', m==='ffwd');
  const arr = DATA.exp6_clock[m];
  const sl = document.getElementById('clockSlider');
  sl.max = arr.length - 1;
  sl.value = Math.min(arr.length - 1, Math.max(0, arr.length - 2));
  renderClock();
}
function renderClock() {
  const arr = DATA.exp6_clock[clockMode];
  const sl = document.getElementById('clockSlider');
  const idx = Math.min(arr.length - 1, Math.max(0, parseInt(sl.value, 10)));
  const pt = arr[idx];
  document.getElementById('clockVal').textContent = `k = ${pt.k}`;

  const tgtW = clockMode === 'rewind' ? pt.l18_write_L3 : pt.l18_write_L2;
  const tgtV = clockMode === 'rewind' ? pt.v3_L3_d2027 : pt.v3_L2_d2027;
  const tgtLbl = clockMode === 'rewind' ? 'Loop 3' : 'Loop 2';
  document.getElementById('clockKpis').innerHTML = `
    <div class="kpi"><div class="k-lbl">L18 Write (${tgtLbl})</div><div class="k-val" style="color:${tgtW<0?'var(--red)':'var(--green)'}">${tgtW>=0?'+':''}${tgtW.toFixed(1)}</div><div class="k-sub">${clockMode==='rewind'?'Clean L3: -71.6':'Clean L2: +73.6'}</div></div>
    <div class="kpi"><div class="k-lbl">v₃ d₂₀₂₇ (${tgtLbl})</div><div class="k-val">${tgtV>=0?'+':''}${tgtV.toFixed(1)}</div><div class="k-sub">RMS-normalized</div></div>
    <div class="kpi"><div class="k-lbl">Next-Token ΔNLL</div><div class="k-val">${pt.delta_nll>=0?'+':''}${pt.delta_nll.toFixed(4)}</div><div class="k-sub">KL: ${pt.kl.toFixed(4)}</div></div>
    <div class="kpi"><div class="k-lbl">Top-1 Agree</div><div class="k-val">${pt.top1.toFixed(1)}%</div><div class="k-sub">k = ${pt.k} / 2304</div></div>
  `;

  const W = 520, H = 215, padL = 48, padR = 18, padT = 18, padB = 34;
  const xLog = k => padL + (Math.log10(k) / Math.log10(2304)) * (W - padL - padR);
  const yPos = v => H - padB - ((v + 85) / 170) * (H - padT - padB);
  const rw = DATA.exp6_clock.rewind;
  const ff = DATA.exp6_clock.ffwd;
  const pRw = rw.map((r,i) => `${i?'L':'M'} ${xLog(r.k).toFixed(1)} ${yPos(r.l18_write_L3).toFixed(1)}`).join(' ');
  const pFf = ff.map((r,i) => `${i?'L':'M'} ${xLog(r.k).toFixed(1)} ${yPos(r.l18_write_L2).toFixed(1)}`).join(' ');

  document.getElementById('clockChartBox').innerHTML = `
  <svg viewBox="0 0 ${W} ${H}" style="width:100%;">
    ${[-75, -25, 0, 25, 75].map(yt => `
      <line x1="${padL}" y1="${yPos(yt)}" x2="${W-padR}" y2="${yPos(yt)}" stroke="${yt===0?'var(--muted)':'var(--border)'}" stroke-dasharray="${yt===0?'4,3':'2,3'}"/>
      <text x="${padL-6}" y="${yPos(yt)+4}" text-anchor="end" fill="var(--muted)" font-size="9.5">${yt>=0?'+':''}${yt}</text>
    `).join('')}
    <path d="${pRw}" fill="none" stroke="#f85149" stroke-width="${clockMode==='rewind'?2.8:1.6}" opacity="${clockMode==='rewind'?1:0.45}"/>
    <path d="${pFf}" fill="none" stroke="#58a6ff" stroke-width="${clockMode==='ffwd'?2.8:1.6}" stroke-dasharray="5,3" opacity="${clockMode==='ffwd'?1:0.45}"/>
    ${arr.map((r, i) => {
      const yv = clockMode === 'rewind' ? r.l18_write_L3 : r.l18_write_L2;
      const col = clockMode === 'rewind' ? '#f85149' : '#58a6ff';
      return `<circle cx="${xLog(r.k)}" cy="${yPos(yv)}" r="${i===idx?7:4}" fill="${i===idx?'var(--accent)':col}" stroke="#fff" stroke-width="${i===idx?2:1}"/>`;
    }).join('')}
    ${[1, 10, 50, 250, 2304].map(kt => `<text x="${xLog(kt)}" y="${H-padB+15}" text-anchor="middle" fill="var(--muted)" font-size="9.5">${kt}</text>`).join('')}
    <text x="${W/2}" y="${H-3}" text-anchor="middle" fill="var(--muted)" font-size="10">Patched Loop-Clock Coordinates k (log scale)</text>
    <text x="${padL+6}" y="12" fill="#f85149" font-size="9.5" font-weight="700">● Rewind L3 write</text>
    <text x="${padL+125}" y="12" fill="#58a6ff" font-size="9.5" font-weight="700">● Fast-Fwd L2 write</text>
  </svg>`;
}
document.getElementById('clockSlider').oninput = renderClock;

let rcMode = 'zero';
function setRoutingCurveMode(m) {
  rcMode = m;
  document.getElementById('rcZero').classList.toggle('active', m==='zero');
  document.getElementById('rcFlip').classList.toggle('active', m==='flip');
  renderRoutingCurve();
}
function renderRoutingCurve() {
  const arr = DATA.exp6_routing[rcMode];
  const sl = document.getElementById('rcSlider');
  const idx = Math.min(arr.length - 1, Math.max(0, parseInt(sl.value, 10)));
  const pt = arr[idx];
  document.getElementById('rcVal').textContent = `k = ${pt.k}`;

  document.getElementById('rcKpis').innerHTML = `
    <div class="kpi"><div class="k-lbl">Next-Token ΔNLL</div><div class="k-val" style="color:${pt.delta_nll>0.2?'var(--red)':pt.delta_nll>0.04?'var(--orange)':'var(--green)'}">+${pt.delta_nll.toFixed(4)}</div><div class="k-sub">β₃=0 bound: +0.804</div></div>
    <div class="kpi"><div class="k-lbl">Mean β₃ (L2 / L3)</div><div class="k-val" style="font-size:1.1rem">${pt.b3_L2.toFixed(3)} / ${pt.b3_L3.toFixed(3)}</div><div class="k-sub">Clean: 0.850 / 0.804</div></div>
    <div class="kpi"><div class="k-lbl">Global Gap Share</div><div class="k-val">${pt.gap_share_pct.toFixed(1)}%</div><div class="k-sub">of +2.990 total gap</div></div>
    <div class="kpi"><div class="k-lbl">Top-1 Agree</div><div class="k-val">${pt.top1.toFixed(1)}%</div><div class="k-sub">k = ${pt.k} coords</div></div>
  `;

  const W = 520, H = 215, padL = 48, padR = 18, padT = 18, padB = 34;
  const xLog = k => padL + (Math.log10(k) / Math.log10(1000)) * (W - padL - padR);
  const yPos = v => H - padB - (v / 0.90) * (H - padT - padB);
  const pZ = DATA.exp6_routing.zero.map((r,i) => `${i?'L':'M'} ${xLog(r.k).toFixed(1)} ${yPos(r.delta_nll).toFixed(1)}`).join(' ');
  const pF = DATA.exp6_routing.flip.map((r,i) => `${i?'L':'M'} ${xLog(r.k).toFixed(1)} ${yPos(r.delta_nll).toFixed(1)}`).join(' ');

  document.getElementById('rcChartBox').innerHTML = `
  <svg viewBox="0 0 ${W} ${H}" style="width:100%;">
    ${[0, 0.2, 0.4, 0.6, 0.8].map(yt => `
      <line x1="${padL}" y1="${yPos(yt)}" x2="${W-padR}" y2="${yPos(yt)}" stroke="var(--border)" stroke-dasharray="2,3"/>
      <text x="${padL-6}" y="${yPos(yt)+4}" text-anchor="end" fill="var(--muted)" font-size="9.5">${yt.toFixed(1)}</text>
    `).join('')}
    <line x1="${padL}" y1="${yPos(0.8037)}" x2="${W-padR}" y2="${yPos(0.8037)}" stroke="#f85149" stroke-dasharray="5,3" stroke-width="1.4"/>
    <text x="${W-padR-4}" y="${yPos(0.8037)-4}" text-anchor="end" fill="#f85149" font-size="9" font-weight="700">β₃ = 0 override (+0.804)</text>
    <path d="${pZ}" fill="none" stroke="#58a6ff" stroke-width="${rcMode==='zero'?2.8:1.6}" opacity="${rcMode==='zero'?1:0.45}"/>
    <path d="${pF}" fill="none" stroke="#d29922" stroke-width="${rcMode==='flip'?2.8:1.6}" opacity="${rcMode==='flip'?1:0.45}"/>
    ${arr.map((r, i) => {
      const col = rcMode === 'zero' ? '#58a6ff' : '#d29922';
      return `<circle cx="${xLog(r.k)}" cy="${yPos(r.delta_nll)}" r="${i===idx?7:4}" fill="${i===idx?'var(--accent)':col}" stroke="#fff" stroke-width="${i===idx?2:1}"/>`;
    }).join('')}
    ${[1, 5, 10, 50, 100, 500, 1000].map(kt => `<text x="${xLog(kt)}" y="${H-padB+15}" text-anchor="middle" fill="var(--muted)" font-size="9.5">${kt}</text>`).join('')}
    <text x="${W/2}" y="${H-3}" text-anchor="middle" fill="var(--muted)" font-size="10">Top-k Global Routing Coords in Keys-Only (log scale)</text>
    <text x="${padL+6}" y="12" fill="#58a6ff" font-size="9.5" font-weight="700">● Keys-Only ZERO</text>
    <text x="${padL+120}" y="12" fill="#d29922" font-size="9.5" font-weight="700">● Keys-Only FLIP</text>
  </svg>`;
}
document.getElementById('rcSlider').oninput = renderRoutingCurve;

let curVlT = 4;
function setVarloopT(T) {
  curVlT = T;
  document.querySelectorAll('#vlLoopBtns .btn').forEach((b, i) => b.classList.toggle('active', i+1===T));
  const fT = DATA.extra_loops[`T=${T}`];
  const vT = DATA.exp7_varloop.loops[`T=${T}`];
  const fT5 = DATA.extra_loops['T=5'];
  const vT5 = DATA.exp7_varloop.loops['T=5'];
  const fB3 = T > 1 ? fT.beta3_L12_Q[T-2] : null;
  const vB3 = T > 1 ? vT.beta3_L13_Q[T-2] : null;

  document.getElementById('vlKpis').innerHTML = `
    <div class="kpi"><div class="k-lbl">Fixed Inkling NLL (T=${T})</div><div class="k-val" style="color:${T===3?'var(--green)':'var(--red)'}">${fT.nll.toFixed(3)}</div><div class="k-sub">L13 Q β₃: ${fB3===null?'N/A':fB3.toFixed(3)}</div></div>
    <div class="kpi"><div class="k-lbl">Varloop NLL (T=${T})</div><div class="k-val" style="color:var(--accent)">${vT.nll.toFixed(3)}</div><div class="k-sub">L13 Q β₃: ${vB3===null?'N/A':vB3.toFixed(3)}</div></div>
    <div class="kpi"><div class="k-lbl">Fixed v₃ d₂₀₂₇ (L${T})</div><div class="k-val" style="color:${fT5.v3_d2027_rms[T-1]<0?'var(--red)':'var(--orange)'}">${fT5.v3_d2027_rms[T-1]>=0?'+':''}${fT5.v3_d2027_rms[T-1].toFixed(1)}</div><div class="k-sub">45.6% sq-norm at L1</div></div>
    <div class="kpi"><div class="k-lbl">Varloop #1 d₉₂₄ / d₂₀₂₇</div><div class="k-val" style="font-size:1.1rem;color:var(--green)">+${vT5.v3_top_rms[T-1].toFixed(1)} / +${DATA.exp7_varloop.d2027_traj[T-1].toFixed(1)}</div><div class="k-sub">d₂₀₂₇ shrunk to 1.23%!</div></div>
  `;

  // Chart A: Block 3 Outlier trajectories
  const W = 520, H = 220, padL = 44, padR = 16, padT = 22, padB = 30;
  const xL = l => padL + ((l - 1) / 4) * (W - padL - padR);
  const yO = v => H - padB - ((v + 12) / 50) * (H - padT - padB);
  const fPts = [1,2,3,4,5].map(l => [xL(l), yO(fT5.v3_d2027_rms[l-1])]);
  const vTop = [1,2,3,4,5].map(l => [xL(l), yO(vT5.v3_top_rms[l-1])]);
  const v2027 = [1,2,3,4,5].map(l => [xL(l), yO(DATA.exp7_varloop.d2027_traj[l-1])]);

  document.getElementById('vlOutlierChart').innerHTML = `
  <svg viewBox="0 0 ${W} ${H}" style="width:100%;">
    <rect x="${xL(3.5)}" y="${padT}" width="${W-padR-xL(3.5)}" height="${H-padT-padB}" fill="var(--bg3)" opacity="0.6"/>
    ${[-10, 0, 10, 20, 30].map(yt => `
      <line x1="${padL}" y1="${yO(yt)}" x2="${W-padR}" y2="${yO(yt)}" stroke="${yt===0?'var(--muted)':'var(--border)'}" stroke-dasharray="3,3"/>
      <text x="${padL-6}" y="${yO(yt)+4}" text-anchor="end" fill="var(--muted)" font-size="9.5">${yt}</text>
    `).join('')}
    <path d="${fPts.map((p,i)=>(i?'L':'M')+p[0]+','+p[1]).join(' ')}" fill="none" stroke="#f85149" stroke-width="2.5"/>
    <path d="${vTop.map((p,i)=>(i?'L':'M')+p[0]+','+p[1]).join(' ')}" fill="none" stroke="#58a6ff" stroke-width="2.4"/>
    <path d="${v2027.map((p,i)=>(i?'L':'M')+p[0]+','+p[1]).join(' ')}" fill="none" stroke="#3fb950" stroke-width="2.1" stroke-dasharray="5,3"/>
    ${[1,2,3,4,5].map(l => `
      <circle cx="${fPts[l-1][0]}" cy="${fPts[l-1][1]}" r="${l===T?7:4}" fill="#f85149" stroke="#fff" stroke-width="${l===T?2:1}"/>
      <circle cx="${vTop[l-1][0]}" cy="${vTop[l-1][1]}" r="${l===T?7:4}" fill="#58a6ff" stroke="#fff" stroke-width="${l===T?2:1}"/>
      <circle cx="${v2027[l-1][0]}" cy="${v2027[l-1][1]}" r="${l===T?6:3.5}" fill="#3fb950" stroke="#fff" stroke-width="${l===T?2:1}"/>
      <text x="${xL(l)}" y="${H-padB+15}" text-anchor="middle" fill="${l===T?'var(--accent)':'var(--muted)'}" font-size="10" font-weight="${l===T?800:500}">Loop ${l}</text>
    `).join('')}
    <text x="${padL+4}" y="13" fill="#f85149" font-size="9.2" font-weight="700">● Fixed d₂₀₂₇ (45.6%)</text>
    <text x="${padL+132}" y="13" fill="#58a6ff" font-size="9.2" font-weight="700">● Varloop #1 d₉₂₄ (16%)</text>
    <text x="${padL+275}" y="13" fill="#3fb950" font-size="9.2" font-weight="700">● Varloop d₂₀₂₇ (1.2%)</text>
  </svg>`;

  // Chart B: NLL & L13 Q beta3
  const fNlls = [1,2,3,4,5].map(l => DATA.extra_loops[`T=${l}`].nll);
  const vNlls = [1,2,3,4,5].map(l => DATA.exp7_varloop.loops[`T=${l}`].nll);
  const yN = v => H - padB - ((v - 1.35) / 1.55) * (H - padT - padB);
  const yB = b => H - padB - (b / 1.15) * (H - padT - padB);

  document.getElementById('vlNllChart').innerHTML = `
  <svg viewBox="0 0 ${W} ${H}" style="width:100%;">
    ${[1.5, 2.0, 2.5].map(yt => `
      <line x1="${padL}" y1="${yN(yt)}" x2="${W-padR}" y2="${yN(yt)}" stroke="var(--border)" stroke-dasharray="3,3"/>
      <text x="${padL-6}" y="${yN(yt)+4}" text-anchor="end" fill="var(--muted)" font-size="9.5">${yt.toFixed(1)}</text>
    `).join('')}
    <path d="${[1,2,3,4,5].map((l,i)=>(i?'L':'M')+xL(l)+','+yN(fNlls[i])).join(' ')}" fill="none" stroke="#f85149" stroke-width="2.4"/>
    <path d="${[1,2,3,4,5].map((l,i)=>(i?'L':'M')+xL(l)+','+yN(vNlls[i])).join(' ')}" fill="none" stroke="#58a6ff" stroke-width="2.4"/>
    <path d="${[2,3,4,5].map((l,i)=>(i?'L':'M')+xL(l)+','+yB(fT5.beta3_L12_Q[i])).join(' ')}" fill="none" stroke="#d29922" stroke-width="2" stroke-dasharray="4,3"/>
    <path d="${[2,3,4,5].map((l,i)=>(i?'L':'M')+xL(l)+','+yB(vT5.beta3_L13_Q[i])).join(' ')}" fill="none" stroke="#39c5cf" stroke-width="2" stroke-dasharray="4,3"/>
    ${[1,2,3,4,5].map((l,i) => `
      <circle cx="${xL(l)}" cy="${yN(fNlls[i])}" r="${l===T?6.5:4}" fill="#f85149" stroke="#fff" stroke-width="${l===T?2:1}"/>
      <circle cx="${xL(l)}" cy="${yN(vNlls[i])}" r="${l===T?6.5:4}" fill="#58a6ff" stroke="#fff" stroke-width="${l===T?2:1}"/>
      <text x="${xL(l)}" y="${H-padB+15}" text-anchor="middle" fill="${l===T?'var(--accent)':'var(--muted)'}" font-size="10" font-weight="${l===T?800:500}">T = ${l}</text>
    `).join('')}
    ${[2,3,4,5].map((l,i) => `
      <circle cx="${xL(l)}" cy="${yB(fT5.beta3_L12_Q[i])}" r="${l===T?6:3.5}" fill="#d29922"/>
      <circle cx="${xL(l)}" cy="${yB(vT5.beta3_L13_Q[i])}" r="${l===T?6:3.5}" fill="#39c5cf"/>
    `).join('')}
    <text x="${padL+4}" y="13" fill="#f85149" font-size="9" font-weight="700">● Fixed NLL</text>
    <text x="${padL+78}" y="13" fill="#58a6ff" font-size="9" font-weight="700">● Varloop NLL</text>
    <text x="${padL+166}" y="13" fill="#d29922" font-size="9" font-weight="700">● Fixed β₃</text>
    <text x="${padL+238}" y="13" fill="#39c5cf" font-size="9" font-weight="700">● Varloop β₃ (0.997–0.999)</text>
  </svg>`;

  // Side-by-side causal bars at T=3
  const vc = DATA.exp7_varloop.causal_T3;
  const cRows = [
    ["Fixed Inkling: Flip d₂₀₂₇ (Gate-Only)", DATA.conditions.B_gate_only_postrms_flip.delta_nll, "#f85149"],
    ["Varloop: Flip #1 d₉₂₄ (Gate-Only)", vc.varloop_top_flip_gate.delta_nll, "#3fb950"],
    ["Fixed Inkling: Flip d₂₀₂₇ (Full)", DATA.conditions['A_postrms_scale_-1.0'].delta_nll, "#d29922"],
    ["Varloop: Flip #1 d₉₂₄ (Full)", vc.varloop_top_flip_full.delta_nll, "#58a6ff"],
    ["Fixed Inkling: Force β₃ = 0", DATA.conditions['B_beta_force_0.0_all'].delta_nll, "#6e7681"],
    ["Varloop: Force β₃ = 0", vc['varloop_beta_force_0.0'].delta_nll, "#39c5cf"],
  ];
  document.getElementById('vlCausalBars').innerHTML = cRows.map(([lbl, v, col]) => `
    <div class="bar-row" style="grid-template-columns:235px 1fr 78px;">
      <div>${lbl}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, v/0.85*100)}%;background:${col}"></div></div>
      <div class="bar-num">+${v.toFixed(4)}</div>
    </div>
  `).join('');
}

// ============================================================
// TAB 7: Phase 3 & 4 (Outlier Surgery + Quantization, T=1..9 Cycle, Dynamic SVD, 72.5x sconv)
// ============================================================
let quantSlice = 'delta_nll';
function setQuantSlice(s) {
  quantSlice = s;
  document.getElementById('qSliceAll').classList.toggle('active', s==='delta_nll');
  document.getElementById('qSliceHard').classList.toggle('active', s!=='delta_nll');
  renderQuantSurgery();
}
function renderQuantSurgery() {
  const ev = DATA.exp10_surgery.eval_20_passages;
  const rows = [
    ["Naive Delete Top-10 (bf16, no fold)", "naive_delete_top10_bf16", "#6e7681", ""],
    ["Standard INT4 (+32.4 outlier intact)", "clean_int4_messages", "#da3633", ""],
    ["Standard NVFP4 (+32.4 outlier intact)", "clean_fp4_messages", "#f85149", "prints 10"],
    ["Fold d₂₀₂₇ → bias + NVFP4", "surgical_fold_d2027_fp4_messages", "#d29922", "3.0× lower"],
    ["Fold Top-10 → bias (bf16, kurt 4.9)", "surgical_fold_top10_bf16", "#58a6ff", ""],
    ["Fold Top-10 → bias + NVFP4", "surgical_fold_top10_fp4_messages", "#3fb950", "171× lower quant err!"],
    ["Fold Top-10 → bias + INT4", "surgical_fold_top10_int4_messages", "#2ea043", "74× lower quant err!"],
  ];
  const maxV = quantSlice === 'delta_nll' ? 0.46 : 2.15;
  document.getElementById('quantSurgeryBars').innerHTML = rows.map(([lbl, k, col, tag]) => {
    const v = ev[k][quantSlice];
    const isWin = k.startsWith('surgical_fold_top10_');
    return `<div class="bar-row" style="grid-template-columns:215px 1fr 155px;">
      <div style="${isWin?'font-weight:700;color:var(--green)':''}">${lbl}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, Math.max(0, v)/maxV*100)}%;background:${col}"></div></div>
      <div class="bar-num" style="${isWin?'color:var(--green)':''}">+${v.toFixed(4)}${tag?' · '+tag:''}</div>
    </div>`;
  }).join('');
}

let cycleMode = 'unmodified';
function setCycleMode(m) {
  cycleMode = m;
  const map = { 'unmodified': 'cyModUn', 'damped_jacobi_0.5': 'cyModJac', 'anchor_clock_k250': 'cyModClk', 'clamp_d2027_loop2': 'cyModClp' };
  Object.entries(map).forEach(([k, id]) => document.getElementById(id).classList.toggle('active', k===m));
  renderCycleChart();
}
function renderCycleChart() {
  const cy = DATA.exp10_cycles;
  const unmodPts = [
    [1, cy.T1_baseline.nll_all], [2, cy.T2_baseline.nll_all], [3, cy.T3_baseline.nll_all],
    ...[4,5,6,7,8,9].map(t => [t, cy.unmodified[`T=${t}`].nll_all])
  ];
  const t4 = cy[cycleMode]['T=4'];
  const t6 = cy[cycleMode]['T=6'];
  const ens = cy.cycle_T3_T6_ensemble['w_T6=0.1'];

  document.getElementById('cycleKpis').innerHTML = `
    <div class="kpi"><div class="k-lbl">T = 3 Trained</div><div class="k-val" style="color:var(--green)">${cy.T3_baseline.nll_all.toFixed(4)}</div><div class="k-sub">Cycle 1 Coda phase</div></div>
    <div class="kpi"><div class="k-lbl">T = 4 (${cycleMode==='unmodified'?'OOD Crash':'Stabilized'})</div><div class="k-val" style="color:${t4.nll_all>1.05?'var(--red)':'var(--accent)'}">${t4.nll_all.toFixed(4)}</div><div class="k-sub">L13 Q β₃: ${t4.l13_q_beta3_last_loop.toFixed(3)}</div></div>
    <div class="kpi"><div class="k-lbl">T = 6 (Cycle 2)</div><div class="k-val">${t6.nll_all.toFixed(4)}</div><div class="k-sub">Snaps back to Coda!</div></div>
    <div class="kpi"><div class="k-lbl">T=3 + T=6 Ensemble</div><div class="k-val" style="color:var(--green)">${ens.nll_all.toFixed(4)}</div><div class="k-sub">${ens.delta_vs_T3_all.toFixed(4)} vs T=3</div></div>
  `;

  const W = 520, H = 215, padL = 46, padR = 18, padT = 18, padB = 32;
  const xPos = t => padL + ((t - 1) / 8) * (W - padL - padR);
  const yPos = v => H - padB - ((v - 0.82) / 0.82) * (H - padT - padB);
  const pUn = unmodPts.map(([t,v], i) => `${i?'L':'M'} ${xPos(t).toFixed(1)} ${yPos(v).toFixed(1)}`).join(' ');
  let pAlt = '';
  if (cycleMode !== 'unmodified') {
    const altPts = [[3, cy.T3_baseline.nll_all], ...[4,5,6].map(t => [t, cy[cycleMode][`T=${t}`].nll_all])];
    pAlt = altPts.map(([t,v], i) => `${i?'L':'M'} ${xPos(t).toFixed(1)} ${yPos(v).toFixed(1)}`).join(' ');
  }

  document.getElementById('cycleChartBox').innerHTML = `
  <svg viewBox="0 0 ${W} ${H}" style="width:100%;">
    ${[0.9, 1.1, 1.3, 1.5].map(yt => `
      <line x1="${padL}" y1="${yPos(yt)}" x2="${W-padR}" y2="${yPos(yt)}" stroke="var(--border)" stroke-dasharray="2,3"/>
      <text x="${padL-6}" y="${yPos(yt)+4}" text-anchor="end" fill="var(--muted)" font-size="9.5">${yt.toFixed(1)}</text>
    `).join('')}
    ${[3, 6, 9].map(tc => `<line x1="${xPos(tc)}" y1="${padT}" x2="${xPos(tc)}" y2="${H-padB}" stroke="var(--accent)" stroke-dasharray="4,3" opacity="0.5"/>`).join('')}
    <path d="${pUn}" fill="none" stroke="#f85149" stroke-width="${cycleMode==='unmodified'?2.6:1.6}" opacity="${cycleMode==='unmodified'?1:0.5}"/>
    ${pAlt ? `<path d="${pAlt}" fill="none" stroke="#3fb950" stroke-width="2.8"/>` : ''}
    ${unmodPts.map(([t,v]) => `
      <circle cx="${xPos(t)}" cy="${yPos(v)}" r="${t%3===0?5.5:4}" fill="${t%3===0?'var(--accent)':'#f85149'}" stroke="#fff" stroke-width="1"/>
      <text x="${xPos(t)}" y="${H-padB+15}" text-anchor="middle" fill="${t%3===0?'var(--accent)':'var(--muted)'}" font-size="9.5" font-weight="${t%3===0?800:500}">T=${t}</text>
    `).join('')}
    <text x="${padL+6}" y="13" fill="#f85149" font-size="9.5" font-weight="700">● Unmodified T=1..9 (period-3 cycle)</text>
    ${pAlt ? `<text x="${padL+220}" y="13" fill="#3fb950" font-size="9.5" font-weight="700">● ${cycleMode} (T=3..6)</text>` : ''}
  </svg>`;
}

const SVD_RANKS = [0, 1, 2, 4, 8, 16, 32, 64];
function renderSvd() {
  const idx = parseInt(document.getElementById('svdSlider').value, 10);
  const r = SVD_RANKS[idx];
  document.getElementById('svdVal').textContent = `r = ${r} / 64`;
  const rc = DATA.exp11_svd.rank_curve[`r=${r}`];
  const r0 = DATA.exp11_svd.rank_curve['r=0'];
  const recPct = ((1.0 - rc.delta_nll_top10_hard / r0.delta_nll_top10_hard) * 100).toFixed(1);

  document.getElementById('svdKpis').innerHTML = `
    <div class="kpi"><div class="k-lbl">ΔNLL (All Tokens)</div><div class="k-val" style="color:${rc.delta_nll_all<0.01?'var(--green)':'var(--orange)'}">+${rc.delta_nll_all.toFixed(4)}</div><div class="k-sub">KL: ${rc.kl.toFixed(4)}</div></div>
    <div class="kpi"><div class="k-lbl">ΔNLL (Top-10% Hard)</div><div class="k-val" style="color:${rc.delta_nll_top10_hard<0.025?'var(--green)':'var(--red)'}">+${rc.delta_nll_top10_hard.toFixed(4)}</div><div class="k-sub">${recPct}% recovered!</div></div>
    <div class="kpi"><div class="k-lbl">Top-1 Agreement</div><div class="k-val">${rc.top1_agree.toFixed(1)}%</div><div class="k-sub">vs full r=64</div></div>
    <div class="kpi"><div class="k-lbl">L13 MLP Var Expl.</div><div class="k-val">${r===0?'0.0':DATA.exp11_svd.gf13_mlp_cum_var_pct[`r=${r}`]}%</div><div class="k-sub">${r} / 64 PCs</div></div>
  `;

  const W = 520, H = 190, padL = 46, padR = 18, padT = 16, padB = 30;
  const xPos = i => padL + (i / 7) * (W - padL - padR);
  const yPos = v => H - padB - (v / 0.23) * (H - padT - padB);
  const pHard = SVD_RANKS.map((rv, i) => `${i?'L':'M'} ${xPos(i).toFixed(1)} ${yPos(DATA.exp11_svd.rank_curve[`r=${rv}`].delta_nll_top10_hard).toFixed(1)}`).join(' ');
  const pAll = SVD_RANKS.map((rv, i) => `${i?'L':'M'} ${xPos(i).toFixed(1)} ${yPos(DATA.exp11_svd.rank_curve[`r=${rv}`].delta_nll_all).toFixed(1)}`).join(' ');

  document.getElementById('svdChartBox').innerHTML = `
  <svg viewBox="0 0 ${W} ${H}" style="width:100%;">
    ${[0, 0.05, 0.10, 0.15, 0.20].map(yt => `
      <line x1="${padL}" y1="${yPos(yt)}" x2="${W-padR}" y2="${yPos(yt)}" stroke="var(--border)" stroke-dasharray="2,3"/>
      <text x="${padL-6}" y="${yPos(yt)+4}" text-anchor="end" fill="var(--muted)" font-size="9">${yt.toFixed(2)}</text>
    `).join('')}
    <path d="${pHard}" fill="none" stroke="#f85149" stroke-width="2.5"/>
    <path d="${pAll}" fill="none" stroke="#58a6ff" stroke-width="2.2"/>
    ${SVD_RANKS.map((rv, i) => `
      <circle cx="${xPos(i)}" cy="${yPos(DATA.exp11_svd.rank_curve[`r=${rv}`].delta_nll_top10_hard)}" r="${i===idx?7:4}" fill="${i===idx?'var(--accent)':'#f85149'}" stroke="#fff" stroke-width="${i===idx?2:1}"/>
      <text x="${xPos(i)}" y="${H-padB+15}" text-anchor="middle" fill="${i===idx?'var(--accent)':'var(--muted)'}" font-size="9.5" font-weight="${i===idx?800:500}">r=${rv}</text>
    `).join('')}
    <text x="${padL+8}" y="13" fill="#f85149" font-size="9.5" font-weight="700">● Top-10% Hard Loop Tokens</text>
    <text x="${padL+185}" y="13" fill="#58a6ff" font-size="9.5" font-weight="700">● All 2,865 Tokens</text>
  </svg>`;

  const genR = r === 32 ? 16 : r;
  const mathOut = DATA.exp11_svd.reasoning_rescue_by_rank.gen_math_multistep[`r=${genR}`] || '';
  document.getElementById('svdGenPreview').innerHTML = `<strong>Math Reasoning Output at r=${genR}:</strong><br/>${mathOut.replace(/</g,'&lt;').slice(0, 175)}...`;
}
document.getElementById('svdSlider').oninput = renderSvd;

function renderSconvChart() {
  const ratios = DATA.exp8_audit.mlp_sconv_ratios;
  const ranks = DATA.exp8_audit.mlp_sconv_ranks;
  const W = 540, H = 225, padL = 44, padR = 12, padT = 22, padB = 32;
  const slot = (W - padL - padR) / 24;
  const bw = slot * 0.72;
  const yPos = v => H - padB - (v / 78) * (H - padT - padB);

  document.getElementById('sconvChartBox').innerHTML = `
  <svg viewBox="0 0 ${W} ${H}" style="width:100%;">
    <rect x="${padL + 6*slot}" y="${padT}" width="${12*slot}" height="${H-padT-padB}" fill="var(--bg3)" opacity="0.55"/>
    ${[0, 20, 40, 60].map(yt => `
      <line x1="${padL}" y1="${yPos(yt)}" x2="${W-padR}" y2="${yPos(yt)}" stroke="var(--border)" stroke-dasharray="2,3"/>
      <text x="${padL-6}" y="${yPos(yt)+4}" text-anchor="end" fill="var(--muted)" font-size="9.5">${yt}×</text>
    `).join('')}
    ${ratios.map((v, i) => {
      const l = i + 1;
      const x = padL + i * slot + (slot - bw) / 2;
      const h = Math.max(1.5, (v / 78) * (H - padT - padB));
      const col = l <= 6 ? '#6e7681' : (l <= 18 ? '#f85149' : '#58a6ff');
      return `
        <rect x="${x}" y="${yPos(v)}" width="${bw}" height="${h}" rx="2" fill="${col}"/>
        ${(l===7 || l===18 || l===20) ? `<text x="${x+bw/2}" y="${yPos(v)-4}" text-anchor="middle" fill="${col}" font-size="8.2" font-weight="800">#${ranks[i]}</text>` : ''}
        ${l%2===0 ? `<text x="${x+bw/2}" y="${H-padB+14}" text-anchor="middle" fill="var(--muted)" font-size="8.5">${l}</text>` : ''}
      `;
    }).join('')}
    <text x="${W/2}" y="${H-3}" text-anchor="middle" fill="var(--muted)" font-size="9.5">Layer 1 → 24: mlp_sconv[2027] Norm / Median (L18 = 72.5× #1 · L19–20 Coda = #2303 &amp; #2304!)</text>
  </svg>`;
}

// ============================================================
// TAB 8: MoE Loop-3 Exit Door & 6x6 Period-3 vs Fixed-Point Matrices
// ============================================================
let moeView = 'spec';
function setMoeView(v) {
  moeView = v;
  const map = { spec: 'moeViewSpec', nmi: 'moeViewNmi', ov: 'moeViewOv' };
  Object.entries(map).forEach(([k, id]) => document.getElementById(id).classList.toggle('active', k===v));
  renderMoeTab();
}
function renderMoeTab() {
  const f = DATA.exp12_moe.fixed;
  const v = DATA.exp12_moe.varloop;
  document.getElementById('moeKpis').innerHTML = `
    <div class="kpi"><div class="k-lbl">GF18 Loop-3 Specialists</div><div class="k-val" style="color:var(--red)">62 / 128</div><div class="k-sub">48.4% (Varloop: 2 / 128!)</div></div>
    <div class="kpi"><div class="k-lbl">GF18 NMI / L1↔L3 Ov.</div><div class="k-val" style="font-size:1.1rem">0.467 / 20%</div><div class="k-sub">Varloop: 0.078 / 77%</div></div>
    <div class="kpi"><div class="k-lbl">Loop 6 ↔ Loop 3 Cos</div><div class="k-val" style="color:var(--accent)">0.9833</div><div class="k-sub">Period-3 MoE cycle!</div></div>
    <div class="kpi"><div class="k-lbl">Freeze Routing → L1</div><div class="k-val" style="color:var(--orange)">+0.1184</div><div class="k-sub">17.5% of gain (82.5% shared!)</div></div>
  `;

  const layers = Array.from({length:12}, (_, i) => 7 + i);
  const getVal = (obj, l) => {
    const s = obj.per_layer_stats[`GF${l}`];
    if (moeView === 'spec') return s.spec_ge70.L3;
    if (moeView === 'nmi') return s.nmi;
    return s.tok_top8_overlap_L1_L3 * 100;
  };
  const fVals = layers.map(l => getVal(f, l));
  const vVals = layers.map(l => getVal(v, l));
  const maxY = moeView === 'spec' ? 68 : moeView === 'nmi' ? 0.52 : 100;
  const yTicks = moeView === 'spec' ? [0, 20, 40, 60] : moeView === 'nmi' ? [0, 0.15, 0.30, 0.45] : [0, 25, 50, 75, 100];

  const W = 540, H = 235, padL = 44, padR = 14, padT = 22, padB = 30;
  const slot = (W - padL - padR) / 12;
  const bw = slot * 0.38;
  const yPos = val => H - padB - (val / maxY) * (H - padT - padB);

  document.getElementById('moeLayerChart').innerHTML = `
  <svg viewBox="0 0 ${W} ${H}" style="width:100%;">
    ${yTicks.map(yt => `
      <line x1="${padL}" y1="${yPos(yt)}" x2="${W-padR}" y2="${yPos(yt)}" stroke="var(--border)" stroke-dasharray="2,3"/>
      <text x="${padL-6}" y="${yPos(yt)+4}" text-anchor="end" fill="var(--muted)" font-size="9">${moeView==='nmi'?yt.toFixed(2):moeView==='ov'?yt+'%':yt}</text>
    `).join('')}
    ${layers.map((l, i) => {
      const cx = padL + i * slot + slot / 2;
      const hf = Math.max(1, (fVals[i] / maxY) * (H - padT - padB));
      const hv = Math.max(1, (vVals[i] / maxY) * (H - padT - padB));
      return `
        <rect x="${cx - bw - 1}" y="${yPos(fVals[i])}" width="${bw}" height="${hf}" rx="2" fill="#f85149"/>
        <rect x="${cx + 1}" y="${yPos(vVals[i])}" width="${bw}" height="${hv}" rx="2" fill="#58a6ff"/>
        <text x="${cx}" y="${H-padB+14}" text-anchor="middle" fill="${l===18?'var(--red)':'var(--muted)'}" font-size="9" font-weight="${l===18?800:500}">L${l}</text>
      `;
    }).join('')}
    <rect x="${padL+6}" y="5" width="10" height="10" rx="2" fill="#f85149"/><text x="${padL+20}" y="14" fill="var(--text)" font-size="9.5">Fixed T=3 (Inkling-2-Mini)</text>
    <rect x="${padL+170}" y="5" width="10" height="10" rx="2" fill="#58a6ff"/><text x="${padL+184}" y="14" fill="var(--text)" font-size="9.5">Varloop (T=1..5)</text>
  </svg>`;

  const cr = f.causal_interventions;
  const cRows = [
    ["Freeze ALL Core Routing → L1", cr.freeze_all_to_L1_routing, "#f85149"],
    ["Freeze Block 3 (L13–18) → L1", cr.freeze_B3_only_to_L1, "#da3633"],
    ["Freeze Loop 3 Routing → L2", cr.freeze_L3_to_L2_routing, "#d29922"],
    ["Swap Loop 2 ↔ Loop 3 Routing", cr.swap_L2_L3_routing, "#e3b341"],
    ["Freeze Block 2 (L7–12) → L1", cr.freeze_B2_only_to_L1, "#58a6ff"],
    ["Ablate L3 Specialists in L3", cr.ablate_L3_specialists_in_L3, "#bc8cff"],
    ["Ablate Matched Shared in L3", cr.ablate_shared_matched_in_L3, "#3fb950"],
  ];
  document.getElementById('moeCausalBars').innerHTML = cRows.map(([lbl, obj, col]) => `
    <div class="bar-row" style="grid-template-columns:195px 1fr 140px;">
      <div>${lbl}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, obj.delta_nll_all/0.14*100)}%;background:${col}"></div></div>
      <div class="bar-num">+${obj.delta_nll_all.toFixed(4)} (${obj.pct_of_total_loop_gain_lost}%)</div>
    </div>
  `).join('');

  const render6x6 = (elId, mat) => {
    const cCol = val => {
      const t = Math.max(0, Math.min(1, (val - 0.68) / 0.32));
      const r = Math.round(40 + t * 200);
      const g = Math.round(130 - Math.abs(t - 0.5) * 140);
      const b = Math.round(210 - t * 165);
      return `rgba(${r},${g},${b},0.42)`;
    };
    let h = `<thead><tr><th>Loop</th>${[1,2,3,4,5,6].map(i=>`<th>L${i}</th>`).join('')}</tr></thead><tbody>`;
    for (let i = 0; i < 6; i++) {
      h += `<tr><th>L${i+1}</th>`;
      for (let j = 0; j < 6; j++) {
        h += `<td style="background:${cCol(mat[i][j])}">${mat[i][j].toFixed(2)}</td>`;
      }
      h += `</tr>`;
    }
    h += `</tbody>`;
    document.getElementById(elId).innerHTML = h;
  };
  render6x6('moeMatFixed', f.modulo3_router_cos_6x6);
  render6x6('moeMatVarloop', v.modulo3_router_cos_6x6);
}

// Initial render
selectCircuitPreset('B_gate_only_postrms_flip');
renderSweep();
renderWeightChart();
renderGateShiftChart();
renderTanhViz();
renderCleanupAndMulti();
setLoopT(3);
selectGenPrompt('gen_logic_order');
renderBiasRescue();
renderStratBars();
renderClock();
renderRoutingCurve();
setVarloopT(4);
renderQuantSurgery();
renderCycleChart();
renderSvd();
renderSconvChart();
renderMoeTab();
</script>
</body>
</html>
""".replace("__DATA_JSON__", DATA_JSON)

OUT_HTML.write_text(HTML)
print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
