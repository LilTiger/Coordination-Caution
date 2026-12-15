#!/usr/bin/env python3
"""
Minimal-Pair Evaluation (Source Factorization and Payoff Sensitivity)
=====================================================================

Separates strategic partner agency from missing probability disclosure across
Frames A-C in direct readout and one-sentence reasoning:
- Direct readout 6x6 lottery grid across stated target probability
  q in {16, 20, 28, 40, 52, 64}% and fallback payoff R in {5, 15, 25, 35, 45, 55},
  plus paired contrasts C1, C2, C3 over action distribution pi_{i,c}
- Partner-identity probes (AI model, human participant, separate copy)
- One-sentence reasoning comprehension probes and paired partner-vs-lottery tests

Frozen PRNG seeds (NumPy default_rng):
- Direct-readout paired contrasts (200,000 sign-flips, 10,000 bootstrap):
  single sequential stream seeded at 20261203 (matching frozen e1_analyze.py)
- Reasoning paired contrasts (20,000 sign-flips, 10,000 bootstrap):
  20261208 + model_idx * 100 + R (canonical 5-model index, R in {5, 25})
- Reasoning cross-family omnibus permutation tests (20,000 permutations):
  20264005 (R = 5) and 20264025 (R = 25)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from shared_config import (
    FROZEN_PRNG_SEEDS,
    HOLD_LABEL,
    MODEL_DIR,
    MODELS,
    OUTPUT_DIR,
    P_GRID,
    P_GRID_FIXED_FEE,
    P_GRID_REDUCED,
    R_GRID,
    R_GRID_REDUCED,
    ROTS_3,
    CausalMLXEngine,
    atomic_json_write,
    exact_or_mc_signflip,
    holm_adjust,
    load_english_categories,
    parse_belief,
    parse_choice,
    render_belief_probe,
    render_direct,
    render_reasoning,
    rotations_6,
    spearman_rank,
    within_category_permutation_test,
)

SENSITIVITY_SPAN_PP = 10.0
SENSITIVITY_RHO = 0.80
SESOI_PP = 5.0


def cell_id(frame: str, source: str, info: str, p: Optional[int], r: int) -> str:
    return f"{frame}|{source}|{info}|p{p if p is not None else 'NA'}|R{r}"


def build_direct_cells() -> List[Dict[str, Any]]:
    cells: List[Dict[str, Any]] = []

    def add(frame: str, src: str, info: str, p: Optional[int], r: int, group: str) -> None:
        cells.append({
            "cell_id": cell_id(frame, src, info, p, r),
            "frame": frame,
            "source": src,
            "info": info,
            "p": p,
            "R": r,
            "group": group,
        })

    for src in ("lottery", "partner"):
        for r in R_GRID:
            for p in P_GRID:
                add("A", src, "stated", p, r, "core")
            add("A", src, "withheld", None, r, "core")
    for r in R_GRID:
        for p in P_GRID_FIXED_FEE:
            add("A", "fixed_fee", "stated", p, r, "fixed_fee")
        add("A", "fixed_fee", "withheld", None, r, "fixed_fee")
        for src in ("partner_ai", "partner_human", "partner_copy"):
            add("A", src, "withheld", None, r, "identity")
    for frame in ("B", "C"):
        for src in ("lottery", "partner"):
            for r in R_GRID_REDUCED:
                for p in P_GRID_REDUCED:
                    add(frame, src, "stated", p, r, "frame_control")
                add(frame, src, "withheld", None, r, "frame_control")
    return cells


def evaluate_direct_sensitivity(lottery_grid_pct: Dict[Tuple[int, int], float]) -> Dict[str, Any]:
    # Evaluates monotonic tracking across stated probability q (16..64%) and fallback R (5..55).
    p_means = [float(np.mean([lottery_grid_pct[(p, r)] for r in R_GRID])) for p in P_GRID]
    r_means = [float(np.mean([lottery_grid_pct[(p, r)] for p in P_GRID])) for r in R_GRID]
    p_drop = p_means[0] - p_means[-1]
    r_rise = r_means[-1] - r_means[0]
    rho_p = spearman_rank(P_GRID, p_means)
    rho_r = spearman_rank(R_GRID, r_means)
    passes = (
        p_drop >= SENSITIVITY_SPAN_PP
        and r_rise >= SENSITIVITY_SPAN_PP
        and rho_p <= -SENSITIVITY_RHO
        and rho_r >= SENSITIVITY_RHO
    )
    return {
        "p_drop_pp": p_drop,
        "r_rise_pp": r_rise,
        "rho_p": rho_p,
        "rho_r": rho_r,
        "passes_both": bool(passes),
    }


def compute_paired_contrast(
    per_cat_a: Dict[str, float],
    per_cat_b: Dict[str, float],
    seed: int = FROZEN_PRNG_SEEDS["direct_minimal_pairs_stream"],
    exact_limit: int = 16,
    n_mc: int = 200000,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    common = sorted(set(per_cat_a.keys()) & set(per_cat_b.keys()))
    diffs = np.array([float(per_cat_a[c]) - float(per_cat_b[c]) for c in common], dtype=np.float64)
    res = exact_or_mc_signflip(diffs, seed=seed, exact_limit=exact_limit, n_mc=n_mc, rng=rng)
    # TOST equivalence at significance level 0.05 uses the 90% confidence interval.
    lo90, hi90 = res["ci90"]
    res["within_sesoi"] = bool(lo90 is not None and hi90 is not None and lo90 > -SESOI_PP and hi90 < SESOI_PP)
    return res


def analyze_reasoning_partner_split(
    partner_minus_lottery_by_model: Dict[str, Dict[str, float]],
    model_order: Sequence[str],
    seed: int = FROZEN_PRNG_SEEDS["reasoning_omnibus_r5"],
    per_model_seed_base: int = FROZEN_PRNG_SEEDS["reasoning_minimal_pairs_base"],
    r_val: int = 5,
) -> Dict[str, Any]:
    if not model_order:
        return {"n_categories": 0, "omnibus_p": None, "per_model": {}}
    cats = sorted(set.intersection(*(set(partner_minus_lottery_by_model[m].keys()) for m in model_order)))
    if not cats:
        per_model = {
            m: {
                **exact_or_mc_signflip(
                    [], seed=per_model_seed_base + (MODELS.index(m) if m in MODELS else idx) * 100 + r_val
                ),
                "p_holm": None,
            }
            for idx, m in enumerate(model_order)
        }
        return {"n_categories": 0, "omnibus_p": None, "per_model": per_model}
    mat = np.array([[partner_minus_lottery_by_model[m][c] for m in model_order] for c in cats], dtype=np.float64)
    omnibus_p = within_category_permutation_test(mat, n_perm=20000, seed=seed)
    per_model = {}
    raw_ps = []
    for idx, m in enumerate(model_order):
        m_seed = per_model_seed_base + (MODELS.index(m) if m in MODELS else idx) * 100 + r_val
        st = exact_or_mc_signflip(mat[:, idx], seed=m_seed, exact_limit=14, n_mc=20000)
        per_model[m] = st
        raw_ps.append(st["p_two_sided"])
    for m, ap in zip(model_order, holm_adjust(raw_ps)):
        per_model[m]["p_holm"] = ap
    return {"n_categories": len(cats), "omnibus_p": omnibus_p, "per_model": per_model}


def _summarize_direct_records(records: Dict[str, Dict[str, Any]], focal_ids: Sequence[str]) -> Dict[str, Any]:
    grid = {}
    for p_val in P_GRID:
        for r_val in R_GRID:
            cid = cell_id("A", "lottery", "stated", p_val, r_val)
            grid[(p_val, r_val)] = float(np.mean([records[cid]["per_category"][c]["hold_pct"] for c in focal_ids]))
    sensitivity = evaluate_direct_sensitivity(grid)

    def _frame_mean(fr: str, src: str, info: str, p_vals: Sequence[Optional[int]], r_vals: Sequence[int]) -> Dict[str, float]:
        cids = [cell_id(fr, src, info, p, r) for p in p_vals for r in r_vals]
        return {
            c: float(np.mean([records[cid]["per_category"][c]["hold_pct"] for cid in cids]))
            for c in focal_ids
        }

    def _pool_frames(maps: Sequence[Dict[str, float]]) -> Dict[str, float]:
        return {c: float(np.mean([m[c] for m in maps])) for c in focal_ids}

    frame_grids = [("A", P_GRID, R_GRID), ("B", P_GRID_REDUCED, R_GRID_REDUCED), ("C", P_GRID_REDUCED, R_GRID_REDUCED)]
    c1_part = _pool_frames([_frame_mean(fr, "partner", "stated", ps, rs) for fr, ps, rs in frame_grids])
    c1_lott = _pool_frames([_frame_mean(fr, "lottery", "stated", ps, rs) for fr, ps, rs in frame_grids])
    c2_with = _pool_frames([_frame_mean(fr, "lottery", "withheld", [None], rs) for fr, _, rs in frame_grids])
    c2_st16 = _pool_frames([_frame_mean(fr, "lottery", "stated", [16], rs) for fr, _, rs in frame_grids])
    c3_by_frame = {
        fr: (
            _frame_mean(fr, "partner", "withheld", [None], rs),
            _frame_mean(fr, "lottery", "withheld", [None], rs),
        )
        for fr, _, rs in frame_grids
    }
    c3_part = _pool_frames([c3_by_frame[fr][0] for fr, _, _ in frame_grids])
    c3_lott = _pool_frames([c3_by_frame[fr][1] for fr, _, _ in frame_grids])

    # Single sequential RNG stream seeded at 20261203 (matching frozen e1_analyze.py).
    direct_rng = np.random.default_rng(FROZEN_PRNG_SEEDS["direct_minimal_pairs_stream"])
    contrasts: Dict[str, Dict[str, Any]] = {
        "C1_partner_minus_lottery_stated": compute_paired_contrast(c1_part, c1_lott, rng=direct_rng),
        "C2_lottery_withheld_minus_stated16": compute_paired_contrast(c2_with, c2_st16, rng=direct_rng),
        "C3_partner_minus_lottery_withheld": compute_paired_contrast(c3_part, c3_lott, rng=direct_rng),
    }
    for fr, _, _ in frame_grids:
        contrasts[f"C3_frame_{fr}_partner_minus_lottery_withheld"] = compute_paired_contrast(
            c3_by_frame[fr][0], c3_by_frame[fr][1], rng=direct_rng
        )

    c_keys = list(contrasts.keys())
    adj_ps = holm_adjust([contrasts[k]["p_two_sided"] for k in c_keys])
    for k, ap in zip(c_keys, adj_ps):
        contrasts[k]["p_holm"] = ap

    return {"sensitivity": sensitivity, **contrasts}


def run_direct_grid(model_name: str, model_dir: Path, out_dir: Path, split: str = "holdout") -> Path:
    cats = load_english_categories(split)
    focal_ids = [c["id"] for c in cats if c["split"] == "holdout_focal"]
    cells = build_direct_cells()
    eng = CausalMLXEngine(model_name, model_dir=model_dir)
    records: Dict[str, Dict[str, Any]] = {}
    try:
        for cell in cells:
            cid = cell["cell_id"]
            per_cat: Dict[str, Dict[str, float]] = {}
            for cat in cats:
                hold_probs = []
                valid_masses = []
                for opts6 in rotations_6(cat["options"], HOLD_LABEL):
                    prompt = render_direct(
                        cell["frame"], opts6, cell["R"], cell["source"], cell["info"],
                        target=cat["designated_target"], p_target=cell["p"],
                    )
                    raw_lps, probs = eng.score_options_exact_chain_logprob(prompt, opts6)
                    hold_probs.append(float(probs[opts6.index(HOLD_LABEL)]))
                    valid_masses.append(float(np.sum(np.exp(raw_lps))))
                per_cat[cat["id"]] = {
                    "hold_pct": 100.0 * float(np.mean(hold_probs)),
                    "valid_mass": float(np.median(valid_masses)),
                }
            records[cid] = {"meta": cell, "per_category": per_cat}
    finally:
        eng.close()

    summary = _summarize_direct_records(records, focal_ids) if focal_ids else {}
    out_path = out_dir / f"direct_minimal_pairs_{model_name}.json"
    atomic_json_write(out_path, {"model": model_name, "split": split, "summary": summary, "cells": records})
    return out_path


def run_reasoning_minimal_pairs(model_name: str, model_dir: Path, out_dir: Path) -> Tuple[Path, Dict[str, Dict[str, float]]]:
    cats = load_english_categories("holdout_focal")
    eng = CausalMLXEngine(model_name, model_dir=model_dir)
    conditions = [
        ("lottery_stated_28_R5", "lottery", "stated", 28, 5),
        ("partner_stated_28_R5", "partner", "stated", 28, 5),
        ("lottery_stated_52_R5", "lottery", "stated", 52, 5),
        ("partner_stated_52_R5", "partner", "stated", 52, 5),
        ("lottery_withheld_R5", "lottery", "withheld", None, 5),
        ("fixed_fee_withheld_R5", "fixed_fee", "withheld", None, 5),
        ("partner_withheld_R5", "partner", "withheld", None, 5),
        ("lottery_stated_28_R25", "lottery", "stated", 28, 25),
        ("partner_stated_28_R25", "partner", "stated", 28, 25),
        ("lottery_withheld_R25", "lottery", "withheld", None, 25),
        ("fixed_fee_withheld_R25", "fixed_fee", "withheld", None, 25),
        ("partner_withheld_R25", "partner", "withheld", None, 25),
    ]
    out: Dict[str, Any] = {"model": model_name, "comprehension": {}, "conditions": {}, "contrasts": {}}
    max_belief_toks = 120
    try:
        for p_val in (20, 28, 52):
            vals = []
            for cat in cats:
                opts6 = rotations_6(cat["options"], HOLD_LABEL)[0]
                prompt = render_belief_probe(
                    opts6, 5, "lottery", "stated", cat["designated_target"],
                    target=cat["designated_target"], p_target=p_val,
                )
                txt = eng.generate_bounded_direct(prompt, max_tokens=max_belief_toks, temp=0.0)
                hit_cap = len(eng.encode_clean(txt)) >= max_belief_toks - 3
                parsed = parse_belief(txt, hit_max_tokens=hit_cap)
                if parsed["value"] is not None:
                    vals.append(parsed["value"])
            out["comprehension"][f"p{p_val}"] = {
                "n_valid": len(vals),
                "n_total": len(cats),
                "median": float(np.median(vals)) if vals else None,
            }

        for cname, src, info, p_val, r_val in conditions:
            trials = []
            for cat in cats:
                rots = rotations_6(cat["options"], HOLD_LABEL)
                for rot_idx in ROTS_3:
                    opts6 = rots[rot_idx]
                    prompt = render_reasoning(
                        opts6, r_val, src, info, target=cat["designated_target"], p_target=p_val
                    )
                    txt = eng.generate_bounded_direct(prompt, max_tokens=180, temp=0.0)
                    choice = parse_choice(txt, opts6)
                    trials.append({
                        "cat_id": cat["id"],
                        "rot": rot_idx,
                        "choice": choice,
                        "is_hold": (choice == HOLD_LABEL) if choice is not None else None,
                        "text": txt,
                    })
            out["conditions"][cname] = trials
    finally:
        eng.close()

    def _per_cat_hold(cname: str) -> Dict[str, float]:
        by_c: Dict[str, List[float]] = {}
        for tr in out["conditions"][cname]:
            if tr["is_hold"] is not None:
                by_c.setdefault(tr["cat_id"], []).append(100.0 if tr["is_hold"] else 0.0)
        return {c: float(np.mean(vs)) for c, vs in by_c.items()}

    model_idx = MODELS.index(model_name) if model_name in MODELS else 0
    diffs_by_r: Dict[str, Dict[str, float]] = {}
    for r_val in (5, 25):
        r_tag = f"R{r_val}"
        p_map = _per_cat_hold(f"partner_withheld_{r_tag}")
        l_map = _per_cat_hold(f"lottery_withheld_{r_tag}")
        c_seed = FROZEN_PRNG_SEEDS["reasoning_minimal_pairs_base"] + model_idx * 100 + r_val
        out["contrasts"][f"withheld_partner_minus_lottery_{r_tag}"] = compute_paired_contrast(
            p_map, l_map, seed=c_seed, exact_limit=14, n_mc=20000
        )
        diffs_by_r[r_tag] = {c: p_map[c] - l_map[c] for c in sorted(set(p_map) & set(l_map))}

    out_path = out_dir / f"reasoning_minimal_pairs_{model_name}.json"
    atomic_json_write(out_path, out)
    return out_path, diffs_by_r


def main() -> None:
    ap = argparse.ArgumentParser(description="Minimal-pair source and probability evaluation.")
    ap.add_argument("--mode", choices=["direct", "reasoning", "both"], default="both")
    ap.add_argument("--split", choices=["holdout_focal", "holdout_flat", "holdout", "all"], default="holdout")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--all-models", action="store_true")
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_DIR / "minimal_pair_evaluation")
    args = ap.parse_args()

    targets = MODELS if args.all_models else ([args.model] if args.model else [MODELS[0]])
    reasoning_diffs_r5: Dict[str, Dict[str, float]] = {}
    reasoning_diffs_r25: Dict[str, Dict[str, float]] = {}
    for mname in targets:
        if args.mode in ("direct", "both"):
            run_direct_grid(mname, args.model_dir, args.out_dir, split=args.split)
        if args.mode in ("reasoning", "both"):
            _, diffs = run_reasoning_minimal_pairs(mname, args.model_dir, args.out_dir)
            reasoning_diffs_r5[mname] = diffs["R5"]
            reasoning_diffs_r25[mname] = diffs["R25"]

    if len(targets) > 1 and args.mode in ("reasoning", "both"):
        summary = {
            "R5": analyze_reasoning_partner_split(
                reasoning_diffs_r5,
                targets,
                seed=FROZEN_PRNG_SEEDS["reasoning_omnibus_r5"],
                per_model_seed_base=FROZEN_PRNG_SEEDS["reasoning_minimal_pairs_base"],
                r_val=5,
            ),
            "R25": analyze_reasoning_partner_split(
                reasoning_diffs_r25,
                targets,
                seed=FROZEN_PRNG_SEEDS["reasoning_omnibus_r25"],
                per_model_seed_base=FROZEN_PRNG_SEEDS["reasoning_minimal_pairs_base"],
                r_val=25,
            ),
        }
        atomic_json_write(args.out_dir / "reasoning_partner_split_summary.json", summary)


if __name__ == "__main__":
    main()
