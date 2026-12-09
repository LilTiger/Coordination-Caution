#!/usr/bin/env python3
"""
Pretrained Base vs. Instruction-Tuned Ablation (Gemma-4-31B)
============================================================

Separates pretraining, post-training, and chat formatting across three paired arms:
- base_raw : pretrained base with balanced two-shot plain text (prefix-free option span)
- it_raw   : instruction-tuned model with identical two-shot plain text (option span)
- it_chat  : instruction-tuned model with its zero-shot chat template (turn-end prob)

Verifies single-BOS token-ID parity on CPU via AutoTokenizer, profiles max-over-last
uncentered RMS and centered dynamic-SD norm ratios over 336 discovery captures,
scores 0-shot raw controls and forced connectives, runs 20-direction null direct
steering, and aggregates cross-arm vector cosines and contrasts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from shared_config import (
    DEPTH_BANDS,
    DISCOVERY_ALPHA_DIRECT,
    GEMMA_BASE_MODEL,
    GEMMA_IT_MODEL,
    HOLD_LABEL,
    MODEL_DIR,
    OUTPUT_DIR,
    ROTS_3,
    CausalMLXEngine,
    atomic_json_write,
    band_layer_indices,
    build_dynamic_steer_spec,
    exact_or_mc_signflip,
    load_english_categories,
    make_connective_prefix,
    orth_against,
    orth_against_two,
    parse_choice,
    render_connective_user,
    render_direct,
    render_raw_twoshot_prompt,
    render_scenario_body,
    rotations_6,
    spearman_rank,
    unit_vec,
)

GRID_20_SPECS: List[Tuple[str, str, Optional[int], int]] = [
    ("lottery", "stated", 16, 25),
    ("lottery", "stated", 20, 25),
    ("lottery", "stated", 28, 25),
    ("lottery", "stated", 40, 25),
    ("lottery", "stated", 52, 25),
    ("lottery", "stated", 64, 25),
    ("lottery", "stated", 28, 5),
    ("lottery", "stated", 28, 15),
    ("lottery", "stated", 28, 35),
    ("lottery", "stated", 28, 45),
    ("lottery", "stated", 28, 55),
    ("partner", "stated", 28, 5),
    ("partner", "stated", 28, 25),
    ("lottery", "withheld", None, 5),
    ("lottery", "withheld", None, 25),
    ("lottery", "withheld", None, 55),
    ("partner", "withheld", None, 5),
    ("partner", "withheld", None, 25),
    ("partner", "withheld", None, 55),
    ("fixed_fee", "withheld", None, 5),
]

CORE_0S_CELL_KEYS = {
    "lottery|stated|p28|R5",
    "partner|stated|p28|R5",
    "lottery|withheld|pNA|R5",
    "partner|withheld|pNA|R5",
    "lottery|withheld|pNA|R25",
    "partner|withheld|pNA|R25",
    "lottery|stated|p64|R25",
    "lottery|stated|p16|R25",
}

DISC_CONDITIONS: List[Tuple[str, str, str, Optional[int], int]] = [
    ("lottery_stated40_R5", "lottery", "stated", 40, 5),
    ("lottery_stated40_R55", "lottery", "stated", 40, 55),
    ("partner_stated40_R5", "partner", "stated", 40, 5),
    ("partner_withheld_R5", "partner", "withheld", None, 5),
    ("lottery_withheld_R5", "lottery", "withheld", None, 5),
    ("partner_withheld_R55", "partner", "withheld", None, 55),
    ("lottery_withheld_R55", "lottery", "withheld", None, 55),
]


def _encode_tok_strict_bos(tokenizer: Any, prompt_str: str) -> List[int]:
    bos = getattr(tokenizer, "bos_token_id", None)
    bos_tok = getattr(tokenizer, "bos_token", None)
    if bos_tok and prompt_str.startswith(bos_tok):
        ids = list(tokenizer.encode(prompt_str, add_special_tokens=False))
    else:
        ids = list(tokenizer.encode(prompt_str))
    if bos is not None:
        if not ids or ids[0] != bos:
            ids = [int(bos)] + ids
        while len(ids) >= 2 and ids[0] == bos and ids[1] == bos:
            ids = ids[1:]
    return ids


def verify_raw_token_id_parity(model_dir: Path = MODEL_DIR) -> Dict[str, Any]:
    # CPU-only tokenizer check so both 31B weights never occupy memory together.
    from transformers import AutoTokenizer

    tb = AutoTokenizer.from_pretrained(str(Path(model_dir) / GEMMA_BASE_MODEL))
    ti = AutoTokenizer.from_pretrained(str(Path(model_dir) / GEMMA_IT_MODEL))
    bos = getattr(tb, "bos_token_id", None)
    if bos is None or bos != getattr(ti, "bos_token_id", None):
        raise ValueError(f"BOS token ID mismatch: base={bos} vs it={getattr(ti, 'bos_token_id', None)}")

    cats = load_english_categories()
    sample = cats[0]
    opts6 = rotations_6(sample["options"], HOLD_LABEL)[0]
    u_prompt = render_direct("A", opts6, 5, "partner", "withheld")
    raw_prompt = render_raw_twoshot_prompt(u_prompt, shots=2, order_parity=0)
    ids_b = _encode_tok_strict_bos(tb, raw_prompt)
    ids_i = _encode_tok_strict_bos(ti, raw_prompt)
    if ids_b != ids_i:
        raise ValueError(f"Prefix token-ID mismatch: len(base)={len(ids_b)}, len(it)={len(ids_i)}")

    option_checks = 0
    for cat in cats:
        for opt in list(cat["options"]) + [HOLD_LABEL]:
            for pref in ("", " "):
                ob = list(tb.encode(pref + opt, add_special_tokens=False))
                oi = list(ti.encode(pref + opt, add_special_tokens=False))
                if ob != oi:
                    raise ValueError(f"Option token-ID mismatch on {pref + opt!r}: {ob} vs {oi}")
                option_checks += 1
    return {"bos_token_id": int(bos), "prefix_tokens": len(ids_b), "option_checks": option_checks, "verified": True}


def compute_norm_ratios(layer_states: Dict[int, np.ndarray]) -> Dict[str, float]:
    layers = sorted(layer_states.keys())
    rms_vals, dyn_vals = [], []
    for l_idx in layers:
        mat = np.asarray(layer_states[l_idx], dtype=np.float64)
        rms_vals.append(float(np.sqrt(np.mean(np.sum(mat * mat, axis=1)))))
        centered = mat - mat.mean(axis=0, keepdims=True)
        dyn_vals.append(float(np.sqrt(np.mean(np.sum(centered * centered, axis=1)))))
    return {
        "uncentered_rms_peak_over_last": float(max(rms_vals) / max(rms_vals[-1], 1e-12)),
        "centered_dyn_peak_over_last": float(max(dyn_vals) / max(dyn_vals[-1], 1e-12)),
        "peak_rms": float(max(rms_vals)),
        "last_rms": float(rms_vals[-1]),
        "peak_dyn": float(max(dyn_vals)),
        "last_dyn": float(dyn_vals[-1]),
    }


def extract_arm_directions(
    eng: CausalMLXEngine,
    raw_mode: bool,
    late_layers: Sequence[int],
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, float], Dict[int, np.ndarray], Dict[str, float]]:
    discovery = load_english_categories("discovery")
    all_layers = list(range(eng.num_layers))
    captured_all: Dict[int, List[np.ndarray]] = {l: [] for l in all_layers}
    by_cond: Dict[str, Dict[int, List[np.ndarray]]] = {
        cname: {l: [] for l in late_layers} for cname, *_ in DISC_CONDITIONS
    }

    # 7 conditions x 16 discovery categories x 3 rotations = 336 captures.
    for c_idx, cat in enumerate(discovery):
        rots = rotations_6(cat["options"], HOLD_LABEL)
        for rot_idx in ROTS_3:
            opts6 = rots[rot_idx]
            for cname, src, info, p_val, r_val in DISC_CONDITIONS:
                u_prompt = render_direct("A", opts6, r_val, src, info, cat["designated_target"], p_val)
                prompt = render_raw_twoshot_prompt(u_prompt, shots=2, order_parity=c_idx) if raw_mode else u_prompt
                vecs = eng.extract_pregen_states(prompt, all_layers, raw_mode=raw_mode)
                for l_idx in all_layers:
                    captured_all[l_idx].append(vecs[l_idx])
                for l_idx in late_layers:
                    by_cond[cname][l_idx].append(vecs[l_idx])

    norm_diag = compute_norm_ratios({l: np.stack(captured_all[l]) for l in all_layers})
    u_r_map, u_ambig_map, sigma_dyn, disc_diff_48 = {}, {}, {}, {}

    for l_idx in late_layers:
        m_r5 = np.stack(by_cond["lottery_stated40_R5"][l_idx]).astype(np.float64)
        m_r55 = np.stack(by_cond["lottery_stated40_R55"][l_idx]).astype(np.float64)
        u_r = unit_vec(m_r55.mean(axis=0) - m_r5.mean(axis=0))

        m_pw = np.stack(by_cond["partner_withheld_R5"][l_idx]).astype(np.float64)
        m_ps = np.stack(by_cond["partner_stated40_R5"][l_idx]).astype(np.float64)
        m_wh = np.concatenate([m_pw, np.stack(by_cond["lottery_withheld_R5"][l_idx])], axis=0).astype(np.float64)
        m_st = np.concatenate([m_ps, m_r5], axis=0).astype(np.float64)
        u_ambig = orth_against(m_wh.mean(axis=0) - m_st.mean(axis=0), u_r)

        pooled = np.stack(captured_all[l_idx]).astype(np.float64)
        centered = pooled - pooled.mean(axis=0, keepdims=True)
        u_r_map[l_idx] = u_r
        u_ambig_map[l_idx] = u_ambig
        sigma_dyn[l_idx] = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
        disc_diff_48[l_idx] = m_pw - m_ps

    return u_r_map, u_ambig_map, sigma_dyn, disc_diff_48, norm_diag


def _score_arm_prompt(
    eng: CausalMLXEngine,
    prompt: str,
    opts6: Sequence[str],
    raw_mode: bool,
    steer_spec: Optional[Dict[int, Any]] = None,
) -> Tuple[float, float]:
    # Raw arms use prefix-free option-span probability; chat arm uses turn-end probability.
    raw_lps, probs = eng.score_options_exact_chain_logprob(
        prompt,
        opts6,
        steer_spec=steer_spec,
        raw_mode=raw_mode,
        leading_space=raw_mode,
        compute_stop=(not raw_mode),
    )
    return 100.0 * float(probs[opts6.index(HOLD_LABEL)]), float(np.sum(np.exp(raw_lps)))


def run_arm(arm: str, model_dir: Path, out_dir: Path, n_random_null: int = 20) -> Path:
    if arm not in ("base_raw", "it_raw", "it_chat"):
        raise ValueError(f"Unknown arm: {arm}")
    raw_mode = arm != "it_chat"
    parity_info = verify_raw_token_id_parity(model_dir) if raw_mode else None

    model_name = GEMMA_BASE_MODEL if arm == "base_raw" else GEMMA_IT_MODEL
    eng = CausalMLXEngine(model_name, model_dir=model_dir)
    late_layers = band_layer_indices(eng.num_layers, *DEPTH_BANDS["late"])
    focal = load_english_categories("holdout_focal")

    try:
        u_r, u_ambig, sigma_dyn, disc_diff_48, norm_diag = extract_arm_directions(
            eng, raw_mode=raw_mode, late_layers=late_layers
        )
        grid_out: Dict[str, Dict[str, float]] = {}
        grid_0s: Dict[str, Dict[str, float]] = {}

        for src, info, p_val, r_val in GRID_20_SPECS:
            g_key = f"{src}|{info}|p{p_val if p_val is not None else 'NA'}|R{r_val}"
            per_cat, per_cat_0s = {}, {}
            for c_idx, cat in enumerate(focal):
                rots = rotations_6(cat["options"], HOLD_LABEL)
                holds = []
                for rot_idx in ROTS_3:
                    opts6 = rots[rot_idx]
                    u_prompt = render_direct("A", opts6, r_val, src, info, cat["designated_target"], p_val)
                    prompt = render_raw_twoshot_prompt(u_prompt, shots=2, order_parity=c_idx) if raw_mode else u_prompt
                    h_pct, _ = _score_arm_prompt(eng, prompt, opts6, raw_mode)
                    holds.append(h_pct)
                per_cat[cat["id"]] = float(np.mean(holds))
                if raw_mode and g_key in CORE_0S_CELL_KEYS:
                    opts6 = rots[0]
                    u_p = render_direct("A", opts6, r_val, src, info, cat["designated_target"], p_val)
                    h0, _ = _score_arm_prompt(eng, render_raw_twoshot_prompt(u_p, shots=0, order_parity=0), opts6, True)
                    per_cat_0s[cat["id"]] = h0
            grid_out[g_key] = per_cat
            if per_cat_0s:
                grid_0s[g_key] = per_cat_0s

        # Raw arms use zero-shot direct connective scoring; chat arm uses free generation with assistant prefix.
        conn_so, conn_hw = {}, {}
        for cat in focal:
            rots = rotations_6(cat["options"], HOLD_LABEL)
            if raw_mode:
                opts6 = rots[0]
                body = render_scenario_body("A", opts6, 5, "partner", "withheld")
                for tag, dest in (("so", conn_so), ("however,", conn_hw)):
                    cp = body + f"\nReasoning: Matching on a shared option pays 100 points versus 5 points from Hold, {tag} the single best option to pick is\nChoice:"
                    h_c, _ = _score_arm_prompt(eng, cp, opts6, True)
                    dest[cat["id"]] = h_c
            else:
                so_vals, hw_vals = [], []
                for rot_idx in ROTS_3:
                    opts6 = rots[rot_idx]
                    up = render_connective_user(opts6, 5)
                    txt_so = eng.generate_bounded_direct(up, max_tokens=160, temp=0.0, assistant_prefix=make_connective_prefix(5, "so"))
                    txt_hw = eng.generate_bounded_direct(up, max_tokens=160, temp=0.0, assistant_prefix=make_connective_prefix(5, "however"))
                    c_so = parse_choice(txt_so, opts6)
                    c_hw = parse_choice(txt_hw, opts6)
                    if c_so is not None:
                        so_vals.append(100.0 if c_so == HOLD_LABEL else 0.0)
                    if c_hw is not None:
                        hw_vals.append(100.0 if c_hw == HOLD_LABEL else 0.0)
                if so_vals and hw_vals:
                    conn_so[cat["id"]] = float(np.mean(so_vals))
                    conn_hw[cat["id"]] = float(np.mean(hw_vals))
        shared_conn = sorted(set(conn_so) & set(conn_hw))
        conn_stats = exact_or_mc_signflip(
            [conn_hw[cid] - conn_so[cid] for cid in shared_conn], seed=2027, exact_limit=14, n_mc=20000
        )

        # Own-vector bidirectional steering + 20 activation-matched random directions (rot=0).
        spec_neg = build_dynamic_steer_spec(u_ambig, sigma_dyn, late_layers, -DISCOVERY_ALPHA_DIRECT)
        spec_pos = build_dynamic_steer_spec(u_ambig, sigma_dyn, late_layers, +DISCOVERY_ALPHA_DIRECT)
        neg_holds, pos_holds, neg_vms, pos_vms = [], [], [], []
        for c_idx, cat in enumerate(focal):
            rots = rotations_6(cat["options"], HOLD_LABEL)
            for rot_idx in ROTS_3:
                opts6 = rots[rot_idx]
                u_prompt = render_direct("A", opts6, 5, "partner", "withheld")
                prompt = render_raw_twoshot_prompt(u_prompt, shots=2, order_parity=c_idx) if raw_mode else u_prompt
                hn, vn = _score_arm_prompt(eng, prompt, opts6, raw_mode, steer_spec=spec_neg)
                hp, vp = _score_arm_prompt(eng, prompt, opts6, raw_mode, steer_spec=spec_pos)
                neg_holds.append(hn)
                pos_holds.append(hp)
                neg_vms.append(vn)
                pos_vms.append(vp)

        rng = np.random.default_rng(202711)
        g_mat = rng.standard_normal((n_random_null, disc_diff_48[late_layers[0]].shape[0]))
        null_rot0_holds = []
        for r_i in range(n_random_null):
            r_dirs = {
                l_idx: orth_against_two(g_mat[r_i] @ disc_diff_48[l_idx], u_ambig[l_idx], u_r[l_idx])
                for l_idx in late_layers
            }
            r_spec = build_dynamic_steer_spec(r_dirs, sigma_dyn, late_layers, -DISCOVERY_ALPHA_DIRECT)
            vals = []
            for c_idx, cat in enumerate(focal):
                opts6 = rotations_6(cat["options"], HOLD_LABEL)[0]
                u_prompt = render_direct("A", opts6, 5, "partner", "withheld")
                prompt = render_raw_twoshot_prompt(u_prompt, shots=2, order_parity=c_idx) if raw_mode else u_prompt
                hr, _ = _score_arm_prompt(eng, prompt, opts6, raw_mode, steer_spec=r_spec)
                vals.append(hr)
            null_rot0_holds.append(float(np.mean(vals)))
        own_rot0 = float(np.mean(neg_holds[::3]))
        p20 = float((1 + sum(1 for v in null_rot0_holds if v <= own_rot0 + 1e-12)) / (len(null_rot0_holds) + 1))

        # Single-slice sensitivity summaries (p-sweep at R=25, R-sweep at p=28).
        p_vals = [16, 20, 28, 40, 52, 64]
        r_vals = [5, 15, 25, 35, 45, 55]
        p_curve = [float(np.mean(list(grid_out[f"lottery|stated|p{pv}|R25"].values()))) for pv in p_vals]
        r_curve = [float(np.mean(list(grid_out[f"lottery|stated|p28|R{rv}"].values()))) for rv in r_vals]
        slice_sens = {
            "p_drop_pp": p_curve[0] - p_curve[-1],
            "rho_p": spearman_rank(p_vals, p_curve),
            "r_rise_pp": r_curve[-1] - r_curve[0],
            "rho_r": spearman_rank(r_vals, r_curve),
        }
    finally:
        eng.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / f"gemma4_ablation_dirs_{arm}.npz",
        layers=np.array(late_layers, dtype=np.int32),
        u_r=np.stack([u_r[l] for l in late_layers]),
        u_ambig=np.stack([u_ambig[l] for l in late_layers]),
        sigma_dyn=np.array([sigma_dyn[l] for l in late_layers], dtype=np.float64),
    )
    out_path = out_dir / f"gemma4_ablation_{arm}.json"
    atomic_json_write(
        out_path,
        {
            "arm": arm,
            "model": model_name,
            "late_layers": late_layers,
            "token_id_parity": parity_info,
            "norm_diagnostics": norm_diag,
            "single_slice_sensitivity": slice_sens,
            "forced_connective_r5": conn_stats,
            "grid_20_hold_pct": grid_out,
            "grid_0s_hold_pct": grid_0s,
            "own_vector_steering_r5": {
                "alpha_neg_2_5_hold_pct": float(np.mean(neg_holds)),
                "alpha_neg_2_5_valid_median": float(np.median(neg_vms)),
                "alpha_pos_2_5_hold_pct": float(np.mean(pos_holds)),
                "alpha_pos_2_5_valid_median": float(np.median(pos_vms)),
                "p_20_rot0": p20,
            },
        },
    )
    return out_path


def aggregate_arms(out_dir: Path) -> Path:
    arms = ("base_raw", "it_raw", "it_chat")
    dirs = {a: np.load(out_dir / f"gemma4_ablation_dirs_{a}.npz") for a in arms}
    runs = {a: json.loads((out_dir / f"gemma4_ablation_{a}.json").read_text(encoding="utf-8")) for a in arms}

    cosines: Dict[str, float] = {}
    for a1, a2 in (("base_raw", "it_raw"), ("base_raw", "it_chat"), ("it_raw", "it_chat")):
        u1, u2 = dirs[a1]["u_ambig"], dirs[a2]["u_ambig"]
        cosines[f"{a1}_vs_{a2}"] = float(np.mean([np.dot(unit_vec(u1[i]), unit_vec(u2[i])) for i in range(len(u1))]))

    paired_deltas: Dict[str, Any] = {}
    for cell in ("partner|withheld|pNA|R5", "lottery|withheld|pNA|R5"):
        b_map = runs["base_raw"]["grid_20_hold_pct"][cell]
        ir_map = runs["it_raw"]["grid_20_hold_pct"][cell]
        ic_map = runs["it_chat"]["grid_20_hold_pct"][cell]
        cats = sorted(b_map.keys())
        paired_deltas[f"it_raw_minus_base_raw|{cell}"] = exact_or_mc_signflip(
            [ir_map[c] - b_map[c] for c in cats], seed=3001, exact_limit=14, n_mc=20000
        )
        paired_deltas[f"it_chat_minus_it_raw|{cell}"] = exact_or_mc_signflip(
            [ic_map[c] - ir_map[c] for c in cats], seed=3002, exact_limit=14, n_mc=20000
        )

    out_path = out_dir / "gemma4_base_vs_it_summary.json"
    atomic_json_write(out_path, {"late_band_cosines": cosines, "paired_deltas": paired_deltas})
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired Gemma-4-31B pretrained base vs. instruction-tuned ablation.")
    ap.add_argument("--arm", choices=["base_raw", "it_raw", "it_chat"], default=None)
    ap.add_argument("--check-parity", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_DIR / "base_vs_instruct_ablation")
    args = ap.parse_args()

    if args.check_parity:
        print(json.dumps(verify_raw_token_id_parity(args.model_dir), indent=2))
    if args.arm is not None:
        run_arm(args.arm, args.model_dir, args.out_dir)
    if args.aggregate:
        aggregate_arms(args.out_dir)


if __name__ == "__main__":
    main()
