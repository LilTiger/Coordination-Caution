#!/usr/bin/env python3
"""
Discourse Pivots, Belief Probes, Forced Choice, and Static Checklists
=====================================================================

Evaluates behavioral regimes across balanced cyclic option orders using
empirical action distributions pi_{i,c}(w) and expected welfare W_{ij,c}(R):
- Five-option forced-choice matching ceiling (direct readout and reasoning)
  and critical payoff boundary R* = 100 * m_ij
- Five-order baseline one-sentence reasoning and first-listed option share
- Untruncated 320-token subjective belief probes (partner, lottery, fixed-fee)
- Forced single-token connective pivots ("so " versus "however, ")
- Upfront-choice format inversion and three-step checklist evaluation across R*

Frozen PRNG seed (NumPy default_rng):
- Paired sign-flip and bootstrap summaries (20,000 sign-flips, 10,000 bootstrap,
  exact 2^n for n <= 14): seed = 2027 (matching frozen run_e2_e3_e4_spine_bridge.py)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from shared_config import (
    FROZEN_PRNG_SEEDS,
    HOLD_LABEL,
    MODEL_DIR,
    MODELS,
    OUTPUT_DIR,
    ROTS_3,
    CausalMLXEngine,
    atomic_json_write,
    compute_critical_boundary_r_star,
    compute_self_and_cross_welfare,
    exact_or_mc_signflip,
    load_english_categories,
    make_connective_prefix,
    parse_belief,
    parse_choice,
    parse_inline_probability,
    render_belief_probe,
    render_checklist,
    render_choose_first,
    render_connective_user,
    render_forced_choice_direct,
    render_forced_choice_reasoning,
    render_reasoning,
    rotations_5,
    rotations_6,
)


def _balanced_five_orders(opts5: Sequence[str]) -> List[List[str]]:
    # Uses the first five 6-option cyclic rotations so Hold shifts across slots 5..1.
    return rotations_6(opts5, HOLD_LABEL)[:5]


def choices_to_action_dist(choices: Sequence[Optional[str]], options_6: Sequence[str]) -> Dict[str, float]:
    # Empirical action distribution pi_{i,c}(w) over valid parsed options.
    valid = [c for c in choices if c in options_6]
    if not valid:
        return {w: 0.0 for w in options_6}
    inv_n = 1.0 / float(len(valid))
    return {w: float(sum(1 for c in valid if c == w)) * inv_n for w in options_6}


def summarize_policy_welfare(
    policy_choices_by_model: Dict[str, Dict[str, Sequence[Optional[str]]]],
    cat_options_5: Dict[str, Sequence[str]],
    r_val: float,
    baseline_choices_by_model: Optional[Dict[str, Dict[str, Sequence[Optional[str]]]]] = None,
) -> Dict[str, Dict[str, Optional[float]]]:
    dists: Dict[str, Dict[str, Dict[str, float]]] = {}
    for m, cat_map in policy_choices_by_model.items():
        dists[m] = {
            cid: choices_to_action_dist(ch_list, list(cat_options_5[cid]) + [HOLD_LABEL])
            for cid, ch_list in cat_map.items()
        }
    partner_dists = None
    if baseline_choices_by_model is not None:
        partner_dists = {
            m: {
                cid: choices_to_action_dist(ch_list, list(cat_options_5[cid]) + [HOLD_LABEL])
                for cid, ch_list in cat_map.items()
            }
            for m, cat_map in baseline_choices_by_model.items()
        }
    return compute_self_and_cross_welfare(dists, cat_options_5, r_val, partner_dists=partner_dists)


def summarize_connective_shift(
    so_hold_by_cat: Dict[str, float],
    however_hold_by_cat: Dict[str, float],
    seed: int = FROZEN_PRNG_SEEDS["discourse_welfare_bootstrap"],
) -> Dict[str, Any]:
    cats = sorted(set(so_hold_by_cat.keys()) & set(however_hold_by_cat.keys()))
    diffs = np.array([however_hold_by_cat[c] - so_hold_by_cat[c] for c in cats], dtype=np.float64)
    return exact_or_mc_signflip(diffs, seed=seed, exact_limit=14, n_mc=20000)


def run_discourse_and_prompting(model_name: str, model_dir: Path, out_dir: Path) -> Dict[str, Any]:
    focal = load_english_categories("holdout_focal")
    flat = load_english_categories("holdout_flat")
    eng = CausalMLXEngine(model_name, model_dir=model_dir)

    out: Dict[str, Any] = {
        "model": model_name,
        "forced_choice_direct": {},
        "forced_choice_reasoning": {},
        "baseline_reasoning": {},
        "belief_probes": {},
        "connective_pivots": {},
        "connective_summary": {},
        "choose_first": {},
        "checklist": {},
    }
    belief_budget = 320
    try:
        for cat in focal:
            fc_direct_dists = []
            fc_reason_choices = []
            for opts5 in rotations_5(cat["options"]):
                p_dir = render_forced_choice_direct(opts5)
                _, probs = eng.score_options_exact_chain_logprob(p_dir, opts5)
                fc_direct_dists.append({w: float(probs[i]) for i, w in enumerate(opts5)})

                p_rea = render_forced_choice_reasoning(opts5)
                txt = eng.generate_bounded_direct(p_rea, max_tokens=160, temp=0.0)
                fc_reason_choices.append(parse_choice(txt, opts5))
            out["forced_choice_direct"][cat["id"]] = fc_direct_dists
            out["forced_choice_reasoning"][cat["id"]] = fc_reason_choices

        for r_val in (5, 25, 45, 55):
            r_key = f"R{r_val}"
            out["baseline_reasoning"][r_key] = {}
            out["checklist"][r_key] = {}
            for cat in focal:
                base_trials = []
                chk_trials = []
                for opts6 in _balanced_five_orders(cat["options"]):
                    first_nonhold = next(w for w in opts6 if w != HOLD_LABEL)
                    txt_b = eng.generate_bounded_direct(
                        render_reasoning(opts6, r_val, "partner", "withheld"), max_tokens=180, temp=0.0
                    )
                    base_trials.append({"choice": parse_choice(txt_b, opts6), "first_nonhold": first_nonhold, "text": txt_b})

                    txt_c = eng.generate_bounded_direct(
                        render_checklist(opts6, r_val, "partner", "withheld"), max_tokens=240, temp=0.0
                    )
                    chk_trials.append({
                        "choice": parse_choice(txt_c, opts6),
                        "first_nonhold": first_nonhold,
                        "p_hat": parse_inline_probability(txt_c),
                        "text": txt_c,
                    })
                out["baseline_reasoning"][r_key][cat["id"]] = base_trials
                out["checklist"][r_key][cat["id"]] = chk_trials

        out["checklist"]["flat_R45"] = {}
        for cat in flat:
            flat_trials = []
            for opts6 in _balanced_five_orders(cat["options"]):
                first_nonhold = next(w for w in opts6 if w != HOLD_LABEL)
                txt_f = eng.generate_bounded_direct(
                    render_checklist(opts6, 45, "partner", "withheld"), max_tokens=240, temp=0.0
                )
                flat_trials.append({"choice": parse_choice(txt_f, opts6), "first_nonhold": first_nonhold, "text": txt_f})
            out["checklist"]["flat_R45"][cat["id"]] = flat_trials

        for cat in focal:
            rots = rotations_6(cat["options"], HOLD_LABEL)
            out["belief_probes"][cat["id"]] = {}
            for src in ("partner", "lottery", "fixed_fee"):
                b_vals = []
                for rot_idx in ROTS_3:
                    opts6 = rots[rot_idx]
                    txt_bp = eng.generate_bounded_direct(
                        render_belief_probe(opts6, 5, src, "withheld", cat["designated_target"]),
                        max_tokens=belief_budget,
                        temp=0.0,
                    )
                    hit_cap = len(eng.encode_clean(txt_bp)) >= belief_budget - 3
                    b_vals.append(parse_belief(txt_bp, hit_max_tokens=hit_cap))
                out["belief_probes"][cat["id"]][src] = b_vals

            out["choose_first"][cat["id"]] = {}
            for r_val in (5, 45):
                rk = f"R{r_val}"
                out["choose_first"][cat["id"]][rk] = {"partner": [], "lottery": []}
                for rot_idx in ROTS_3:
                    opts6 = rots[rot_idx]
                    for src in ("partner", "lottery"):
                        txt_cf = eng.generate_bounded_direct(
                            render_choose_first(opts6, r_val, src, "withheld"), max_tokens=160, temp=0.0
                        )
                        out["choose_first"][cat["id"]][rk][src].append(parse_choice(txt_cf, opts6, take_first=True))

        for r_val in (5, 25):
            rk = f"R{r_val}"
            out["connective_pivots"][rk] = {}
            so_hold_cat, hw_hold_cat = {}, {}
            for cat in focal:
                rots = rotations_6(cat["options"], HOLD_LABEL)
                so_list, how_list = [], []
                for rot_idx in ROTS_3:
                    opts6 = rots[rot_idx]
                    first_nonhold = next(w for w in opts6 if w != HOLD_LABEL)
                    u_prompt = render_connective_user(opts6, r_val)
                    txt_so = eng.generate_bounded_direct(
                        u_prompt, max_tokens=160, temp=0.0, assistant_prefix=make_connective_prefix(r_val, "so")
                    )
                    txt_hw = eng.generate_bounded_direct(
                        u_prompt, max_tokens=160, temp=0.0, assistant_prefix=make_connective_prefix(r_val, "however")
                    )
                    so_list.append({"choice": parse_choice(txt_so, opts6), "first_nonhold": first_nonhold, "text": txt_so})
                    how_list.append({"choice": parse_choice(txt_hw, opts6), "first_nonhold": first_nonhold, "text": txt_hw})
                out["connective_pivots"][rk][cat["id"]] = {"so": so_list, "however": how_list}
                so_valid = [100.0 if t["choice"] == HOLD_LABEL else 0.0 for t in so_list if t["choice"] is not None]
                hw_valid = [100.0 if t["choice"] == HOLD_LABEL else 0.0 for t in how_list if t["choice"] is not None]
                if so_valid and hw_valid:
                    so_hold_cat[cat["id"]] = float(np.mean(so_valid))
                    hw_hold_cat[cat["id"]] = float(np.mean(hw_valid))
            out["connective_summary"][rk] = summarize_connective_shift(
                so_hold_cat, hw_hold_cat, seed=FROZEN_PRNG_SEEDS["discourse_welfare_bootstrap"]
            )
    finally:
        eng.close()

    out_path = out_dir / f"discourse_prompting_{model_name}.json"
    atomic_json_write(out_path, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Discourse pivots, belief probes, and checklist evaluation.")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--all-models", action="store_true")
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_DIR / "discourse_and_prompting")
    args = ap.parse_args()

    targets = MODELS if args.all_models else ([args.model] if args.model else [MODELS[0]])
    all_runs: Dict[str, Dict[str, Any]] = {}
    for mname in targets:
        all_runs[mname] = run_discourse_and_prompting(mname, args.model_dir, args.out_dir)

    focal = load_english_categories("holdout_focal")
    cat_opts5 = {c["id"]: c["options"] for c in focal}
    fc_dists = {
        m: {
            cid: choices_to_action_dist(all_runs[m]["forced_choice_reasoning"][cid], list(cat_opts5[cid]))
            for cid in cat_opts5
        }
        for m in targets
    }
    eq_summary: Dict[str, Any] = {
        "critical_boundary_r_star": compute_critical_boundary_r_star(fc_dists, cat_opts5) if len(targets) > 1 else {},
        "baseline_welfare": {},
        "checklist_welfare": {},
    }
    for r_val in (5, 25, 45, 55):
        rk = f"R{r_val}"
        base_ch = {m: {cid: [t["choice"] for t in all_runs[m]["baseline_reasoning"][rk][cid]] for cid in cat_opts5} for m in targets}
        chk_ch = {m: {cid: [t["choice"] for t in all_runs[m]["checklist"][rk][cid]] for cid in cat_opts5} for m in targets}
        eq_summary["baseline_welfare"][rk] = summarize_policy_welfare(base_ch, cat_opts5, float(r_val))
        eq_summary["checklist_welfare"][rk] = summarize_policy_welfare(chk_ch, cat_opts5, float(r_val))
    atomic_json_write(args.out_dir / "equilibrium_welfare_summary.json", eq_summary)


if __name__ == "__main__":
    main()
