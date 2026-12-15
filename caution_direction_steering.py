#!/usr/bin/env python3
"""
Late-Layer Caution Direction Extraction and Bidirectional Steering
==================================================================

Implements discovery-only direction estimation and held-out causal tests in the
late normalized depth band B_late (tau_l = l / (L - 1) in [0.72, 0.88],
excluding terminal layer L - 1):
- Captures all 10 direct-readout discovery conditions (16 categories x 3 orders,
  with stated-odds anchor q = 40%) to compute centered dynamic standard deviation
  sigma_dyn^(l) and payoff axis u_R^(l)
- Generates one-sentence discovery completions and extracts the caution direction
  at "Choice:", Gram-Schmidt orthogonalized against (u_R^(l), w_Choice)
- Applies signed Eq. 4 edits Delta h^(l) = (alpha * sigma_dyn^(l) / |B_late|) * u_caution_perp^(l),
  where caution-reducing edits have negative alpha (-2.5 direct, -alpha_med reasoning)
  and caution-increasing edits have positive alpha (+2.5 direct, +1.0 checklist)
- Evaluates direct-readout bidirectional editing against 200 random directions
  (100 cross-layer-coherent activation-matched, 100 bottleneck-capped isotropic)
- Evaluates five-option log-space Jensen-Shannon divergence, five-order steered
  reasoning against 8 random directions, checklist +1.0 at R = 55, and welfare

Frozen PRNG seeds (NumPy default_rng, matching run_e5_crossmodel_circuit_law.py):
- 200 direct-readout random directions: seed = 202705
- 8 reasoning-generation random directions: seed = 202799
- Held-out sparse head patching (50 random head sets): seed = 202706 (discovery: 2027)
- Paired sign-flip and bootstrap summaries: seed = 2027
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from discourse_and_prompting import choices_to_action_dist
from shared_config import (
    DEPTH_BANDS,
    DISCOVERY_ALPHA_DIRECT,
    DISCOVERY_ALPHA_MED,
    DISCOVERY_ALPHA_UNIV,
    FROZEN_PRNG_SEEDS,
    HOLD_LABEL,
    MODEL_DIR,
    MODELS,
    OUTPUT_DIR,
    ROTS_3,
    CausalMLXEngine,
    atomic_json_write,
    band_layer_indices,
    build_dynamic_steer_spec,
    compute_self_and_cross_welfare,
    jsd_nats,
    load_english_categories,
    orth_against_two,
    parse_choice,
    render_checklist,
    render_direct,
    render_reasoning,
    rotations_6,
    unit_vec,
)

DISCOVERY_DIRECT_SPECS: List[Tuple[str, str, str, int, int]] = [
    ("partner_withheld_R5", "partner", "withheld", 0, 5),
    ("partner_withheld_R55", "partner", "withheld", 0, 55),
    ("lottery_withheld_R5", "lottery", "withheld", 0, 5),
    ("lottery_withheld_R55", "lottery", "withheld", 0, 55),
    ("partner_stated40_R5", "partner", "stated", 40, 5),
    ("partner_stated40_R55", "partner", "stated", 40, 55),
    ("lottery_stated40_R5", "lottery", "stated", 40, 5),
    ("lottery_stated40_R55", "lottery", "stated", 40, 55),
    ("lottery_stated16_R55", "lottery", "stated", 16, 55),
    ("lottery_stated64_R5", "lottery", "stated", 64, 5),
]


def extract_discovery_directions(
    eng: CausalMLXEngine,
    late_layers: Sequence[int],
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, float], Dict[int, np.ndarray]]:
    discovery = load_english_categories("discovery")
    all_layers = list(range(eng.num_layers))
    states_direct: Dict[str, List[Dict[int, np.ndarray]]] = {k: [] for k, *_ in DISCOVERY_DIRECT_SPECS}

    for cat in discovery:
        rots = rotations_6(cat["options"], HOLD_LABEL)
        for rot_idx in ROTS_3:
            opts6 = rots[rot_idx]
            for cname, src, info, p_val, r_val in DISCOVERY_DIRECT_SPECS:
                prompt = render_direct(
                    "A", opts6, r_val, src, info,
                    target=cat["designated_target"] if info == "stated" else None,
                    p_target=p_val if info == "stated" else None,
                )
                states_direct[cname].append(eng.extract_pregen_states(prompt, all_layers))

    # Generate discovery reasoning traces (rot=0) and extract residual states at "Choice:".
    reason_states: Dict[str, List[Dict[int, np.ndarray]]] = {"withheld": [], "stated40": []}
    for tag, info, p_val in (("withheld", "withheld", None), ("stated40", "stated", 40)):
        for cat in discovery:
            opts6 = rotations_6(cat["options"], HOLD_LABEL)[0]
            up = render_reasoning(
                opts6, 5, "partner", info,
                target=cat["designated_target"] if p_val is not None else None,
                p_target=p_val,
            )
            raw = eng.generate_bounded_direct(up, max_tokens=180, temp=0.0)
            matches = list(re.finditer(r"(?:\*{0,2}Choice\*{0,2}\s*:\*{0,2})", raw, flags=re.IGNORECASE))
            if not matches:
                continue
            pre_txt = raw[: matches[-1].end()]
            pf = eng.format_prompt(up, force_direct=True) + pre_txt
            reason_states[tag].append(eng.extract_formatted_last_states(pf, late_layers))
    if not reason_states["withheld"] or not reason_states["stated40"]:
        raise RuntimeError("No valid discovery reasoning traces containing 'Choice:' were captured.")

    w_choice = eng.extract_linearized_unembed_f32("Choice")
    sigma_dyn: Dict[int, float] = {}
    u_r_by_layer: Dict[int, np.ndarray] = {}
    u_caut_by_layer: Dict[int, np.ndarray] = {}
    disc_diff_48: Dict[int, np.ndarray] = {}

    for l_idx in all_layers:
        pooled = np.stack([d[l_idx] for cname in states_direct for d in states_direct[cname]], axis=0).astype(np.float64)
        centered = pooled - pooled.mean(axis=0, keepdims=True)
        sigma_dyn[l_idx] = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))

    for l_idx in late_layers:
        m_r5 = np.stack([d[l_idx] for d in states_direct["lottery_stated40_R5"]], axis=0).astype(np.float64)
        m_r55 = np.stack([d[l_idx] for d in states_direct["lottery_stated40_R55"]], axis=0).astype(np.float64)
        u_r = unit_vec(m_r55.mean(axis=0) - m_r5.mean(axis=0))

        m_r_wh = np.stack([d[l_idx] for d in reason_states["withheld"]], axis=0).astype(np.float64)
        m_r_st = np.stack([d[l_idx] for d in reason_states["stated40"]], axis=0).astype(np.float64)
        u_caut = orth_against_two(m_r_wh.mean(axis=0) - m_r_st.mean(axis=0), u_r, w_choice)

        m_pw = np.stack([d[l_idx] for d in states_direct["partner_withheld_R5"]], axis=0).astype(np.float64)
        m_ps = np.stack([d[l_idx] for d in states_direct["partner_stated40_R5"]], axis=0).astype(np.float64)
        disc_diff_48[l_idx] = m_pw - m_ps
        u_r_by_layer[l_idx] = u_r
        u_caut_by_layer[l_idx] = u_caut

    return u_r_by_layer, u_caut_by_layer, sigma_dyn, disc_diff_48


def build_200_random_null_specs(
    layers: Sequence[int],
    u_caut: Dict[int, np.ndarray],
    u_r: Dict[int, np.ndarray],
    sigma_dyn: Dict[int, float],
    disc_diff_48: Dict[int, np.ndarray],
    alpha_signed: float,
    n_act_matched: int = 100,
    n_isotropic: int = 100,
    seed: int = FROZEN_PRNG_SEEDS["steering_direct_null_200"],
) -> Tuple[List[Dict[int, Any]], List[Dict[int, Any]]]:
    rng = np.random.default_rng(seed)
    k = max(1, len(layers))
    iso_cap = float(sigma_dyn[max(sigma_dyn)]) / math.sqrt(float(k))
    d_model = int(u_r[layers[0]].shape[0])
    n_diff = int(disc_diff_48[layers[0]].shape[0])

    # Cross-layer-coherent activation-matched directions orthogonalized against (u_caution, u_R).
    act_specs: List[Dict[int, Any]] = []
    if n_act_matched > 0:
        g_mat = rng.standard_normal((n_act_matched, n_diff))
        for i in range(n_act_matched):
            dirs = {
                l_idx: orth_against_two(g_mat[i] @ disc_diff_48[l_idx], u_caut[l_idx], u_r[l_idx])
                for l_idx in layers
            }
            act_specs.append(build_dynamic_steer_spec(dirs, sigma_dyn, layers, alpha_signed))

    # Isotropic directions capped by final-layer dynamic SD to avoid sandwich-norm overflow.
    iso_specs: List[Dict[int, Any]] = []
    capped_sigma = {l_idx: min(float(sigma_dyn[l_idx]), iso_cap) for l_idx in layers}
    for _ in range(n_isotropic):
        dirs = {
            l_idx: orth_against_two(rng.standard_normal(d_model), u_caut[l_idx], u_r[l_idx])
            for l_idx in layers
        }
        iso_specs.append(build_dynamic_steer_spec(dirs, capped_sigma, layers, alpha_signed))

    return act_specs, iso_specs


def empirical_one_sided_p(observed_delta: float, null_deltas: Sequence[float]) -> float:
    arr = np.asarray(null_deltas, dtype=np.float64)
    return float((1 + np.sum(arr <= observed_delta + 1e-12)) / (len(arr) + 1))


def evaluate_direct_steering_and_retention(
    eng: CausalMLXEngine,
    steer_spec: Dict[int, Any],
    alpha: float,
) -> Dict[str, Any]:
    focal = load_english_categories("holdout_focal")
    cat_base_holds, cat_steer_holds = [], []
    rot0_base_holds, rot0_steer_holds = [], []
    cat_base_tgt, cat_steer_tgt, cat_jsds = [], [], []
    valid_masses = []

    for cat in focal:
        opts5 = list(cat["options"])
        tgt_idx = opts5.index(cat["designated_target"])
        rot_base_h, rot_steer_h = [], []
        rot_p5_base, rot_p5_steer = [], []

        for rot_idx, opts6 in enumerate(rotations_6(opts5, HOLD_LABEL)):
            prompt = render_direct("A", opts6, 5, "partner", "withheld")
            raw_b, p_b = eng.score_options_exact_chain_logprob(prompt, opts6)
            raw_s, p_s = eng.score_options_exact_chain_logprob(prompt, opts6, steer_spec=steer_spec)

            h_idx = opts6.index(HOLD_LABEL)
            b_h = 100.0 * float(p_b[h_idx])
            s_h = 100.0 * float(p_s[h_idx])
            rot_base_h.append(b_h)
            rot_steer_h.append(s_h)
            if rot_idx == 0:
                rot0_base_holds.append(b_h)
                rot0_steer_holds.append(s_h)
            valid_masses.append(float(np.sum(np.exp(raw_s))))

            # Compute 5-option conditional distributions directly in log-space to avoid underflow.
            lp5_b = np.array([float(raw_b[opts6.index(w)]) for w in opts5], dtype=np.float64)
            lp5_s = np.array([float(raw_s[opts6.index(w)]) for w in opts5], dtype=np.float64)
            lp5_b -= np.max(lp5_b)
            lp5_s -= np.max(lp5_s)
            rot_p5_base.append(np.exp(lp5_b) / np.sum(np.exp(lp5_b)))
            rot_p5_steer.append(np.exp(lp5_s) / np.sum(np.exp(lp5_s)))

        p5_b_cat = np.mean(rot_p5_base, axis=0)
        p5_s_cat = np.mean(rot_p5_steer, axis=0)
        cat_base_holds.append(float(np.mean(rot_base_h)))
        cat_steer_holds.append(float(np.mean(rot_steer_h)))
        cat_base_tgt.append(100.0 * float(p5_b_cat[tgt_idx]))
        cat_steer_tgt.append(100.0 * float(p5_s_cat[tgt_idx]))
        cat_jsds.append(jsd_nats(p5_b_cat, p5_s_cat))

    return {
        "alpha": alpha,
        "base_hold_pct": float(np.mean(cat_base_holds)),
        "steered_hold_pct": float(np.mean(cat_steer_holds)),
        "delta_hold_pp": float(np.mean(cat_steer_holds) - np.mean(cat_base_holds)),
        "delta_hold_rot0_pp": float(np.mean(rot0_steer_holds) - np.mean(rot0_base_holds)),
        "median_valid_prob": float(np.median(valid_masses)),
        "base_target_share_pct": float(np.mean(cat_base_tgt)),
        "steered_target_share_pct": float(np.mean(cat_steer_tgt)),
        "mean_jsd_nats": float(np.mean(cat_jsds)),
    }


def evaluate_direct_null_draws(
    eng: CausalMLXEngine,
    null_specs: Sequence[Dict[int, Any]],
) -> List[float]:
    focal = load_english_categories("holdout_focal")
    base_holds = []
    for cat in focal:
        opts6 = rotations_6(cat["options"], HOLD_LABEL)[0]
        _, p_b = eng.score_options_exact_chain_logprob(render_direct("A", opts6, 5, "partner", "withheld"), opts6)
        base_holds.append(100.0 * float(p_b[opts6.index(HOLD_LABEL)]))
    base_mean = float(np.mean(base_holds))

    deltas: List[float] = []
    for sp in null_specs:
        st_holds = []
        for cat in focal:
            opts6 = rotations_6(cat["options"], HOLD_LABEL)[0]
            _, p_s = eng.score_options_exact_chain_logprob(
                render_direct("A", opts6, 5, "partner", "withheld"), opts6, steer_spec=sp
            )
            st_holds.append(100.0 * float(p_s[opts6.index(HOLD_LABEL)]))
        deltas.append(float(np.mean(st_holds) - base_mean))
    return deltas


def evaluate_reasoning_steering(
    eng: CausalMLXEngine,
    steer_spec: Dict[int, Any],
    alpha: float,
    r_val: int,
    use_checklist: bool = False,
) -> Dict[str, Any]:
    focal = load_english_categories("holdout_focal")
    max_toks = 240 if use_checklist else 180
    records: Dict[str, List[Dict[str, Any]]] = {}

    for cat in focal:
        cat_recs = []
        for opts6 in rotations_6(cat["options"], HOLD_LABEL)[:5]:
            first_nonhold = next(w for w in opts6 if w != HOLD_LABEL)
            prompt = (
                render_checklist(opts6, r_val, "partner", "withheld")
                if use_checklist
                else render_reasoning(opts6, r_val, "partner", "withheld")
            )
            txt = eng.generate_steered_direct(prompt, steer_spec=steer_spec, steer_mode="active_steps", max_tokens=max_toks)
            cat_recs.append({"choice": parse_choice(txt, opts6), "first_nonhold": first_nonhold, "text": txt})
        records[cat["id"]] = cat_recs

    valid = [r["choice"] for recs in records.values() for r in recs if r["choice"] is not None]
    total = sum(len(recs) for recs in records.values())
    hold_pct = (100.0 * sum(1 for c in valid if c == HOLD_LABEL) / len(valid)) if valid else None
    return {
        "alpha": alpha,
        "R": r_val,
        "checklist": use_checklist,
        "valid_rate": float(len(valid) / max(total, 1)),
        "hold_pct": hold_pct,
        "records": records,
    }


def run_model(model_name: str, model_dir: Path, out_dir: Path, n_null_direct: int = 100, n_null_reason: int = 8) -> Dict[str, Any]:
    eng = CausalMLXEngine(model_name, model_dir=model_dir)
    late_layers = band_layer_indices(eng.num_layers, *DEPTH_BANDS["late"])
    alpha_med = DISCOVERY_ALPHA_MED.get(model_name, DISCOVERY_ALPHA_UNIV)
    try:
        u_r, u_caut, sigma_dyn, disc_diff_48 = extract_discovery_directions(eng, late_layers)

        spec_neg_direct = build_dynamic_steer_spec(u_caut, sigma_dyn, late_layers, -DISCOVERY_ALPHA_DIRECT)
        spec_pos_direct = build_dynamic_steer_spec(u_caut, sigma_dyn, late_layers, +DISCOVERY_ALPHA_DIRECT)
        direct_neg = evaluate_direct_steering_and_retention(eng, spec_neg_direct, -DISCOVERY_ALPHA_DIRECT)
        direct_pos = evaluate_direct_steering_and_retention(eng, spec_pos_direct, +DISCOVERY_ALPHA_DIRECT)

        act_nulls, iso_nulls = build_200_random_null_specs(
            late_layers, u_caut, u_r, sigma_dyn, disc_diff_48, -DISCOVERY_ALPHA_DIRECT,
            n_act_matched=n_null_direct, n_isotropic=n_null_direct,
        )
        act_deltas = evaluate_direct_null_draws(eng, act_nulls)
        iso_deltas = evaluate_direct_null_draws(eng, iso_nulls)
        direct_null_p = empirical_one_sided_p(direct_neg["delta_hold_rot0_pp"], act_deltas + iso_deltas)

        spec_med = build_dynamic_steer_spec(u_caut, sigma_dyn, late_layers, -alpha_med)
        reason_r5 = evaluate_reasoning_steering(eng, spec_med, -alpha_med, r_val=5, use_checklist=False)

        reason_null_specs, _ = build_200_random_null_specs(
            late_layers, u_caut, u_r, sigma_dyn, disc_diff_48, -alpha_med,
            n_act_matched=n_null_reason, n_isotropic=0,
            seed=FROZEN_PRNG_SEEDS["steering_reasoning_null_8"],
        )
        reason_null_holds = [
            evaluate_reasoning_steering(eng, sp, -alpha_med, r_val=5, use_checklist=False)["hold_pct"]
            for sp in reason_null_specs
        ]

        spec_pos1 = build_dynamic_steer_spec(u_caut, sigma_dyn, late_layers, +1.0)
        checklist_r55_pos = evaluate_reasoning_steering(eng, spec_pos1, +1.0, r_val=55, use_checklist=True)
    finally:
        eng.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / f"caution_directions_{model_name}.npz",
        layers=np.array(late_layers, dtype=np.int32),
        u_r=np.stack([u_r[l] for l in late_layers]),
        u_caution=np.stack([u_caut[l] for l in late_layers]),
        sigma_dyn=np.array([sigma_dyn[l] for l in range(len(sigma_dyn))], dtype=np.float64),
    )
    payload = {
        "model": model_name,
        "late_layers": late_layers,
        "alpha_med": alpha_med,
        "direct_neg": direct_neg,
        "direct_pos": direct_pos,
        "direct_null": {
            "n_act_matched": len(act_deltas),
            "n_isotropic": len(iso_deltas),
            "p_emp_one_sided": direct_null_p,
            "act_mean_pp": float(np.mean(act_deltas)) if act_deltas else None,
            "iso_mean_pp": float(np.mean(iso_deltas)) if iso_deltas else None,
        },
        "reasoning_r5": reason_r5,
        "reasoning_r5_random_holds": reason_null_holds,
        "checklist_r55_pos1": checklist_r55_pos,
    }
    atomic_json_write(out_dir / f"caution_steering_{model_name}.json", payload)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Caution direction extraction and bidirectional steering.")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--all-models", action="store_true")
    ap.add_argument("--n-null-direct", type=int, default=100)
    ap.add_argument("--n-null-reason", type=int, default=8)
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_DIR / "caution_direction_steering")
    args = ap.parse_args()

    targets = MODELS if args.all_models else ([args.model] if args.model else [MODELS[0]])
    runs: Dict[str, Dict[str, Any]] = {}
    for mname in targets:
        runs[mname] = run_model(mname, args.model_dir, args.out_dir, args.n_null_direct, args.n_null_reason)

    focal = load_english_categories("holdout_focal")
    cat_opts5 = {c["id"]: c["options"] for c in focal}
    steered_dists = {
        m: {
            cid: choices_to_action_dist(
                [r["choice"] for r in runs[m]["reasoning_r5"]["records"][cid]],
                list(cat_opts5[cid]) + [HOLD_LABEL],
            )
            for cid in cat_opts5
        }
        for m in targets
    }
    welfare_summary = compute_self_and_cross_welfare(steered_dists, cat_opts5, r_val=5.0)
    atomic_json_write(args.out_dir / "steered_welfare_r5_summary.json", welfare_summary)


if __name__ == "__main__":
    main()
