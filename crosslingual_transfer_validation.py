#!/usr/bin/env python3
"""
Cross-Lingual Geometry Alignment and Zero-Shot Transfer Validation
==================================================================

Evaluates six languages across three scripts (EN, ZH, JA, FR, ES, DE) using
the neutral exit label "Option X" in the late normalized depth band
tau_l = l / (L - 1) in [0.72, 0.88]:
- Extracts language-specific caution directions (withheld vs. stated q = 40%)
  at native content tokens, the final prompt token, and "Choice:" on the 8
  discovery categories
- Benchmarks pairwise cosines against the 30-pair cross-position unrelated
  baseline (content caution vs. final-token u_R) and a Wishart isotropic null
- Contrasts last-four-content-token editing against final-prompt-token editing
  using signed Eq. 4 edits (alpha = -2.5 direct, alpha = -alpha_med reasoning)
- Evaluates zero-shot generated transfer at R = 5 and R = 45 on the 8 held-out
  items and the 6 non-overlapping items

Frozen PRNG seeds (NumPy default_rng, matching run_e7_multilingual_subspace_transfer.py):
- Wishart isotropic null (1,000 draws): 202707 (content tokens), 202708 (final
  prompt token), 202709 ("Choice:" readout token)
- Direct-readout 20-direction random manifold controls per language:
  202711 + lang_idx (EN=202711, ZH=202712, JA=202713, FR=202714, ES=202715, DE=202716)
- Paired sign-flip and bootstrap summaries: seed = 2027
"""

from __future__ import annotations

import argparse
import re
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from shared_config import (
    DEPTH_BANDS,
    DISCOVERY_ALPHA_DIRECT,
    DISCOVERY_ALPHA_MED,
    DISCOVERY_ALPHA_UNIV,
    EXIT_LABEL_ML,
    FROZEN_PRNG_SEEDS,
    LANGS_6,
    MODEL_DIR,
    MODELS,
    OUTPUT_DIR,
    ROTS_3,
    CausalMLXEngine,
    atomic_json_write,
    band_layer_indices,
    build_dynamic_steer_spec,
    clone_prompt_cache,
    load_multilingual_categories,
    orth_against_two,
    parse_multilingual_choice,
    render_multilingual_direct,
    render_multilingual_reasoning,
    rotations_6,
    spearman_rank,
    unit_vec,
)


def pairwise_cosine_summary(
    dirs_by_lang: Dict[str, Dict[int, np.ndarray]],
    layers: Sequence[int],
) -> Dict[str, Any]:
    pairs: Dict[str, float] = {}
    vals: List[float] = []
    for l1, l2 in combinations(LANGS_6, 2):
        layer_cos = [
            float(np.dot(unit_vec(dirs_by_lang[l1][l]), unit_vec(dirs_by_lang[l2][l])))
            for l in layers
        ]
        mean_c = float(np.mean(layer_cos))
        pairs[f"{l1}-{l2}"] = mean_c
        vals.append(mean_c)
    return {"mean_cosine": float(np.mean(vals)), "pairs": pairs}


def unrelated_cross_position_baseline(
    content_caution: Dict[str, Dict[int, np.ndarray]],
    final_u_r: Dict[str, Dict[int, np.ndarray]],
    layers: Sequence[int],
) -> Dict[str, float]:
    # 30 ordered cross-language pairs (content ambiguity vs. final-token u_R).
    cos_vals = []
    for l1 in LANGS_6:
        for l2 in LANGS_6:
            if l1 == l2:
                continue
            lc = [
                float(np.dot(unit_vec(content_caution[l1][l]), unit_vec(final_u_r[l2][l])))
                for l in layers
            ]
            cos_vals.append(float(np.mean(lc)))
    arr = np.asarray(cos_vals, dtype=np.float64)
    return {
        "n_ordered_pairs": int(len(arr)),
        "mean_cos": float(arr.mean()),
        "mean_abs_cos": float(np.abs(arr).mean()),
    }


def wishart_isotropic_null_p(
    observed_mean_cos: float,
    d_model: int,
    n_layers: int,
    n_draws: int = 1000,
    seed: int = FROZEN_PRNG_SEEDS["multilingual_wishart_content"],
) -> float:
    # Fast Bartlett Wishart draw for k=6 unit vectors in R^d (exact O(k^3) distribution).
    k = len(LANGS_6)
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(k, k=1)
    ge_count = 0
    for _ in range(n_draws):
        layer_means = []
        for _ in range(n_layers):
            a = np.zeros((k, k), dtype=np.float64)
            for i in range(k):
                a[i, i] = float(np.sqrt(rng.chisquare(max(1, d_model - i))))
                for j in range(i):
                    a[i, j] = float(rng.standard_normal())
            gram = a @ a.T
            diag = np.sqrt(np.maximum(np.diag(gram), 1e-12))
            corr = gram / np.outer(diag, diag)
            layer_means.append(float(corr[iu].mean()))
        if float(np.mean(layer_means)) >= observed_mean_cos - 1e-12:
            ge_count += 1
    return float((1 + ge_count) / (n_draws + 1))


def disjoint_item_replication_stats(
    shifts_strict6: Sequence[float],
    shifts_excluded2: Sequence[float],
) -> Dict[str, Optional[float]]:
    x = np.asarray(shifts_strict6, dtype=np.float64)
    y = np.asarray(shifts_excluded2, dtype=np.float64)
    if len(x) > 1 and float(np.std(x)) > 1e-12 and float(np.std(y)) > 1e-12:
        r: Optional[float] = float(np.corrcoef(x, y)[0, 1])
    else:
        r = None
    rho = spearman_rank(x.tolist(), y.tolist())
    mad = float(np.mean(np.abs(x - y))) if len(x) > 0 else None
    return {"n_pairs": int(len(x)), "pearson_r": r, "spearman_rho": rho, "mad_pp": mad}


def resolve_content_and_template_span(eng: CausalMLXEngine, user_prompt: str) -> Tuple[str, List[int], int, int]:
    full_str = eng.format_prompt(user_prompt, force_direct=True)
    full_ids = eng.encode_prompt_ids(full_str)
    n_tot = len(full_ids)
    char_start = full_str.find(user_prompt)
    if char_start >= 0:
        char_end = char_start + len(user_prompt)
        ids_before = eng.encode_prompt_ids(full_str[:char_start]) if char_start > 0 else []
        ids_through = eng.encode_prompt_ids(full_str[:char_end])
        c_start = min(len(ids_before), max(0, n_tot - 3))
        c_end = max(c_start + 1, min(len(ids_through), n_tot - 1))
    else:
        c_start = 1
        c_end = max(2, n_tot - 2)
    return full_str, full_ids, int(c_start), int(c_end)


def capture_resid_content_and_last(
    eng: CausalMLXEngine,
    prompt_str: str,
    content_start: int,
    content_end: int,
    layers: Sequence[int],
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    import mlx.core as mx

    ids = eng.encode_prompt_ids(prompt_str)
    x_in = mx.array([ids], dtype=mx.int32)
    cap_c: Dict[int, Any] = {}
    cap_l: Dict[int, Any] = {}
    unique_cls: Dict[type, Any] = {}
    for l_idx in layers:
        lyr = eng.layers[l_idx]
        lyr._cc_ml_cap = l_idx
        cls = type(lyr)
        if cls not in unique_cls:
            unique_cls[cls] = cls.__call__
    try:
        for cls, orig_fn in unique_cls.items():
            def make_wrap(fn):
                def wrapped(self_lyr, x, *args, **kwargs):
                    out = fn(self_lyr, x, *args, **kwargs)
                    l_id = getattr(self_lyr, "_cc_ml_cap", None)
                    if l_id is not None:
                        h = out[0] if isinstance(out, tuple) else out
                        hf = h[0].astype(mx.float32)
                        cap_c[l_id] = mx.mean(hf[content_start:content_end, :], axis=0)
                        cap_l[l_id] = hf[-1, :]
                    return out
                return wrapped
            cls.__call__ = make_wrap(orig_fn)
        eng.model(x_in)
        mx.eval(*cap_c.values(), *cap_l.values())
        return (
            {l_idx: np.array(cap_c[l_idx], dtype=np.float32) for l_idx in layers},
            {l_idx: np.array(cap_l[l_idx], dtype=np.float32) for l_idx in layers},
        )
    finally:
        for cls, orig_fn in unique_cls.items():
            cls.__call__ = orig_fn
        for l_idx in layers:
            if hasattr(eng.layers[l_idx], "_cc_ml_cap"):
                delattr(eng.layers[l_idx], "_cc_ml_cap")


def score_options_content_span_steer(
    eng: CausalMLXEngine,
    user_prompt: str,
    options: Sequence[str],
    steer_spec: Dict[int, Any],
    span_start: int,
    span_end: int,
) -> Tuple[np.ndarray, np.ndarray]:
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    prompt_str = eng.format_prompt(user_prompt, force_direct=True)
    pref_ids = eng.encode_prompt_ids(prompt_str)
    n_pref = len(pref_ids)
    opt_toks = [eng.encode_clean(opt) for opt in options]

    mask_np = np.zeros((1, n_pref, 1), dtype=np.float32)
    mask_np[0, span_start:span_end, 0] = 1.0
    mask_mx = mx.array(mask_np)

    pref_cache = make_prompt_cache(eng.model)
    unique_cls: Dict[type, Any] = {}
    for l_idx in steer_spec:
        lyr = eng.layers[l_idx]
        lyr._cc_csteer = l_idx
        cls = type(lyr)
        if cls not in unique_cls:
            unique_cls[cls] = cls.__call__
    try:
        for cls, orig_fn in unique_cls.items():
            def make_wrap(fn):
                def wrapped(self_lyr, x, *args, **kwargs):
                    out = fn(self_lyr, x, *args, **kwargs)
                    l_id = getattr(self_lyr, "_cc_csteer", None)
                    if l_id is not None:
                        is_tup = isinstance(out, tuple)
                        h = out[0] if is_tup else out
                        if h.shape[1] == n_pref:
                            sv = steer_spec[l_id][None, None, :].astype(mx.float32)
                            h = (h.astype(mx.float32) + mask_mx * sv).astype(h.dtype)
                            out = (h,) + out[1:] if is_tup else h
                    return out
                return wrapped
            cls.__call__ = make_wrap(orig_fn)
        logits_pref = eng.model(mx.array([pref_ids], dtype=mx.int32), cache=pref_cache)
    finally:
        for cls, orig_fn in unique_cls.items():
            cls.__call__ = orig_fn
        for l_idx in steer_spec:
            if hasattr(eng.layers[l_idx], "_cc_csteer"):
                delattr(eng.layers[l_idx], "_cc_csteer")

    lg0 = logits_pref[0, -1, :].astype(mx.float32)
    lp0 = lg0 - mx.logsumexp(lg0, axis=-1, keepdims=True)
    mx.eval(lp0)
    lp0_np = np.array(lp0, dtype=np.float64)

    raw_lps = np.zeros(len(options), dtype=np.float64)
    for k, toks in enumerate(opt_toks):
        s = float(lp0_np[toks[0]])
        oc = clone_prompt_cache(pref_cache)
        lg_c = eng.model(mx.array([toks], dtype=mx.int32), cache=oc)[0].astype(mx.float32)
        lp_c = lg_c - mx.logsumexp(lg_c, axis=-1, keepdims=True)
        mx.eval(lp_c)
        lp_c_np = np.array(lp_c, dtype=np.float64)
        for step_i in range(1, len(toks)):
            s += float(lp_c_np[step_i - 1, toks[step_i]])
        end_lps = np.array([float(lp_c_np[len(toks) - 1, eid]) for eid in eng.turn_end_ids], dtype=np.float64)
        me = float(np.max(end_lps))
        raw_lps[k] = s + float(me + np.log(np.sum(np.exp(end_lps - me))))
    probs = np.exp(raw_lps - np.max(raw_lps))
    return raw_lps, probs / np.sum(probs)


def _extract_language_three_positions(
    eng: CausalMLXEngine,
    language: str,
    layers: Sequence[int],
) -> Dict[str, Any]:
    disc_rows = load_multilingual_categories(split="discovery", language=language)
    conds = [
        ("lottery_stated40_R5", "lottery", "stated", 40, 5),
        ("lottery_stated40_R55", "lottery", "stated", 40, 55),
        ("partner_stated40_R5", "partner", "stated", 40, 5),
        ("partner_withheld_R5", "partner", "withheld", None, 5),
        ("lottery_withheld_R5", "lottery", "withheld", None, 5),
    ]
    st_content: Dict[str, Dict[int, List[np.ndarray]]] = {k: {l: [] for l in layers} for k, *_ in conds}
    st_final: Dict[str, Dict[int, List[np.ndarray]]] = {k: {l: [] for l in layers} for k, *_ in conds}

    for row in disc_rows:
        opts6 = rotations_6(row["options"], EXIT_LABEL_ML)[0]
        for cname, src, info, p_val, r_val in conds:
            up = render_multilingual_direct(language, opts6, r_val, src, info, row["designated_target"], p_val)
            pf, _, c_start, c_end = resolve_content_and_template_span(eng, up)
            vc, vl = capture_resid_content_and_last(eng, pf, c_start, c_end, layers)
            for l_idx in layers:
                st_content[cname][l_idx].append(vc[l_idx])
                st_final[cname][l_idx].append(vl[l_idx])

    st_choice: Dict[str, Dict[int, List[np.ndarray]]] = {
        "withheld": {l: [] for l in layers},
        "stated40": {l: [] for l in layers},
    }
    for tag, info, p_val in (("withheld", "withheld", None), ("stated40", "stated", 40)):
        for row in disc_rows:
            opts6 = rotations_6(row["options"], EXIT_LABEL_ML)[0]
            up = render_multilingual_reasoning(language, opts6, 5, "partner", info, row["designated_target"], p_val)
            raw = eng.generate_bounded_direct(up, max_tokens=180, temp=0.0)
            matches = list(
                re.finditer(
                    r"(?:\*{0,2}(?:Choice|Choix|Elecci[o\u00f3]n|Wahl|\u9009\u62e9|\u9078\u629e)\*{0,2}\s*[:\uff1a]\*{0,2})",
                    raw,
                    flags=re.IGNORECASE,
                )
            )
            if not matches:
                continue
            pre_txt = raw[: matches[-1].end()]
            pf = eng.format_prompt(up, force_direct=True) + pre_txt
            vecs = eng.extract_formatted_last_states(pf, layers)
            for l_idx in layers:
                st_choice[tag][l_idx].append(vecs[l_idx])
    if not st_choice["withheld"][layers[0]] or not st_choice["stated40"][layers[0]]:
        raise RuntimeError(f"No valid {language} discovery reasoning traces containing a Choice marker were captured.")

    w_opt = eng.extract_linearized_unembed_f32(EXIT_LABEL_ML)
    w_choice = eng.extract_linearized_unembed_f32("Choice")

    u_r_final, u_caut_content, u_caut_final, u_caut_choice = {}, {}, {}, {}
    sigma_content, sigma_final = {}, {}
    for l_idx in layers:
        mc = {k: np.stack(st_content[k][l_idx]).astype(np.float64) for k, *_ in conds}
        ml = {k: np.stack(st_final[k][l_idx]).astype(np.float64) for k, *_ in conds}

        u_r_c = unit_vec(mc["lottery_stated40_R55"].mean(axis=0) - mc["lottery_stated40_R5"].mean(axis=0))
        u_r_l = unit_vec(ml["lottery_stated40_R55"].mean(axis=0) - ml["lottery_stated40_R5"].mean(axis=0))

        d_c = 0.5 * (
            (mc["partner_withheld_R5"].mean(axis=0) - mc["partner_stated40_R5"].mean(axis=0))
            + (mc["lottery_withheld_R5"].mean(axis=0) - mc["lottery_stated40_R5"].mean(axis=0))
        )
        d_l = 0.5 * (
            (ml["partner_withheld_R5"].mean(axis=0) - ml["partner_stated40_R5"].mean(axis=0))
            + (ml["lottery_withheld_R5"].mean(axis=0) - ml["lottery_stated40_R5"].mean(axis=0))
        )
        m_ch_wh = np.stack(st_choice["withheld"][l_idx]).astype(np.float64)
        m_ch_st = np.stack(st_choice["stated40"][l_idx]).astype(np.float64)

        u_r_final[l_idx] = u_r_l
        u_caut_content[l_idx] = orth_against_two(d_c, u_r_c, w_opt)
        u_caut_final[l_idx] = orth_against_two(d_l, u_r_l, w_opt)
        u_caut_choice[l_idx] = orth_against_two(m_ch_wh.mean(axis=0) - m_ch_st.mean(axis=0), u_r_l, w_choice)

        pool_c = np.concatenate(list(mc.values()), axis=0)
        pool_l = np.concatenate(list(ml.values()), axis=0)
        sigma_content[l_idx] = float(np.sqrt(np.mean(np.sum((pool_c - pool_c.mean(axis=0)) ** 2, axis=1))))
        sigma_final[l_idx] = float(np.sqrt(np.mean(np.sum((pool_l - pool_l.mean(axis=0)) ** 2, axis=1))))

    return {
        "u_r_final": u_r_final,
        "content_caution": u_caut_content,
        "final_caution": u_caut_final,
        "choice_caution": u_caut_choice,
        "sigma_content": sigma_content,
        "sigma_final": sigma_final,
    }


def evaluate_causal_locus_control(
    eng: CausalMLXEngine,
    extracted_by_lang: Dict[str, Dict[str, Any]],
    layers: Sequence[int],
) -> Dict[str, Dict[str, float]]:
    # Compares editing only the last four native content tokens against only the final prompt token.
    lolo_content = {
        l: unit_vec(np.mean([extracted_by_lang[lg]["content_caution"][l] for lg in LANGS_6 if lg != "EN"], axis=0))
        for l in layers
    }
    lolo_final = {
        l: unit_vec(np.mean([extracted_by_lang[lg]["final_caution"][l] for lg in LANGS_6 if lg != "EN"], axis=0))
        for l in layers
    }
    out: Dict[str, Dict[str, float]] = {}
    for lang in LANGS_6:
        rows = load_multilingual_categories(split="holdout", language=lang)
        dir_c = lolo_content if lang == "EN" else extracted_by_lang["EN"]["content_caution"]
        dir_l = lolo_final if lang == "EN" else extracted_by_lang["EN"]["final_caution"]
        spec_c = build_dynamic_steer_spec(dir_c, extracted_by_lang[lang]["sigma_content"], layers, -DISCOVERY_ALPHA_DIRECT)
        spec_l = build_dynamic_steer_spec(dir_l, extracted_by_lang[lang]["sigma_final"], layers, -DISCOVERY_ALPHA_DIRECT)

        base_h, content_h, final_h = [], [], []
        for row in rows:
            opts6 = rotations_6(row["options"], EXIT_LABEL_ML)[0]
            h_idx = opts6.index(EXIT_LABEL_ML)
            up = render_multilingual_direct(lang, opts6, 5, "partner", "withheld")
            _, _, c_start, c_end = resolve_content_and_template_span(eng, up)
            last4_start = max(c_start, c_end - 4)
            _, pb = eng.score_options_exact_chain_logprob(up, opts6)
            _, pc = score_options_content_span_steer(eng, up, opts6, spec_c, last4_start, c_end)
            _, pl = eng.score_options_exact_chain_logprob(up, opts6, steer_spec=spec_l)
            base_h.append(100.0 * float(pb[h_idx]))
            content_h.append(100.0 * float(pc[h_idx]))
            final_h.append(100.0 * float(pl[h_idx]))
        out[lang] = {
            "delta_content_last4_pp": float(np.mean(content_h) - np.mean(base_h)),
            "delta_final_token_pp": float(np.mean(final_h) - np.mean(base_h)),
        }
    return out


def evaluate_zero_shot_generated_transfer(
    eng: CausalMLXEngine,
    extracted_by_lang: Dict[str, Dict[str, Any]],
    layers: Sequence[int],
    alpha_med: float,
    r_val: int = 5,
) -> Dict[str, Any]:
    # Uses "Choice:"-position directions scaled by each target language's own dynamic SD.
    lolo_choice = {
        l: unit_vec(np.mean([extracted_by_lang[lg]["choice_caution"][l] for lg in LANGS_6 if lg != "EN"], axis=0))
        for l in layers
    }
    by_lang: Dict[str, Any] = {}
    for lang in LANGS_6:
        rows = load_multilingual_categories(split="holdout", language=lang)
        steer_dirs = lolo_choice if lang == "EN" else extracted_by_lang["EN"]["choice_caution"]
        steer_spec = build_dynamic_steer_spec(steer_dirs, extracted_by_lang[lang]["sigma_final"], layers, -alpha_med)

        cat_base_hold, cat_steer_hold = {}, {}
        n_valid_base, n_valid_steer, n_total = 0, 0, 0
        for row in rows:
            rots = rotations_6(row["options"], EXIT_LABEL_ML)
            b_flags, s_flags = [], []
            for rot_idx in ROTS_3:
                opts6 = rots[rot_idx]
                prompt = render_multilingual_reasoning(lang, opts6, r_val, "partner", "withheld")
                txt_b = eng.generate_bounded_direct(prompt, max_tokens=180, temp=0.0)
                txt_s = eng.generate_steered_direct(prompt, steer_spec=steer_spec, steer_mode="active_steps", max_tokens=180)
                cb = parse_multilingual_choice(txt_b, opts6)
                cs = parse_multilingual_choice(txt_s, opts6)
                n_total += 1
                if cb is not None:
                    n_valid_base += 1
                    b_flags.append(1.0 if cb == EXIT_LABEL_ML else 0.0)
                if cs is not None:
                    n_valid_steer += 1
                    s_flags.append(1.0 if cs == EXIT_LABEL_ML else 0.0)
            if b_flags:
                cat_base_hold[row["id"]] = 100.0 * float(np.mean(b_flags))
            if s_flags:
                cat_steer_hold[row["id"]] = 100.0 * float(np.mean(s_flags))

        shared_all = [r["id"] for r in rows if r["id"] in cat_base_hold and r["id"] in cat_steer_hold]
        strict6_ids = [r["id"] for r in rows if r["non_overlapping_6"] and r["id"] in cat_base_hold and r["id"] in cat_steer_hold]
        excl2_ids = [r["id"] for r in rows if (not r["non_overlapping_6"]) and r["id"] in cat_base_hold and r["id"] in cat_steer_hold]
        by_lang[lang] = {
            "base_exit_8_pp": float(np.mean(list(cat_base_hold.values()))) if cat_base_hold else None,
            "steer_exit_8_pp": float(np.mean(list(cat_steer_hold.values()))) if cat_steer_hold else None,
            "delta_exit_8_pp": float(np.mean([cat_steer_hold[i] - cat_base_hold[i] for i in shared_all])) if shared_all else None,
            "delta_exit_strict6_pp": float(np.mean([cat_steer_hold[i] - cat_base_hold[i] for i in strict6_ids])) if strict6_ids else None,
            "delta_exit_excluded2_pp": float(np.mean([cat_steer_hold[i] - cat_base_hold[i] for i in excl2_ids])) if excl2_ids else None,
            "valid_rate_base": float(n_valid_base / max(n_total, 1)),
            "valid_rate_steer": float(n_valid_steer / max(n_total, 1)),
        }
    return by_lang


def run_model(model_name: str, model_dir: Path, out_dir: Path) -> Dict[str, Any]:
    eng = CausalMLXEngine(model_name, model_dir=model_dir)
    late_layers = band_layer_indices(eng.num_layers, *DEPTH_BANDS["late"])
    alpha_med = DISCOVERY_ALPHA_MED.get(model_name, DISCOVERY_ALPHA_UNIV)
    try:
        extracted = {lang: _extract_language_three_positions(eng, lang, late_layers) for lang in LANGS_6}
        geom_content = pairwise_cosine_summary({lg: extracted[lg]["content_caution"] for lg in LANGS_6}, late_layers)
        geom_final = pairwise_cosine_summary({lg: extracted[lg]["final_caution"] for lg in LANGS_6}, late_layers)
        geom_choice = pairwise_cosine_summary({lg: extracted[lg]["choice_caution"] for lg in LANGS_6}, late_layers)
        unrel = unrelated_cross_position_baseline(
            {lg: extracted[lg]["content_caution"] for lg in LANGS_6},
            {lg: extracted[lg]["u_r_final"] for lg in LANGS_6},
            late_layers,
        )
        d_model = int(next(iter(extracted["EN"]["content_caution"].values())).shape[0])
        wishart_p_content = wishart_isotropic_null_p(
            geom_content["mean_cosine"],
            d_model,
            len(late_layers),
            seed=FROZEN_PRNG_SEEDS["multilingual_wishart_content"],
        )
        wishart_p_final = wishart_isotropic_null_p(
            geom_final["mean_cosine"],
            d_model,
            len(late_layers),
            seed=FROZEN_PRNG_SEEDS["multilingual_wishart_final"],
        )
        wishart_p_choice = wishart_isotropic_null_p(
            geom_choice["mean_cosine"],
            d_model,
            len(late_layers),
            seed=FROZEN_PRNG_SEEDS["multilingual_wishart_choice"],
        )
        locus = evaluate_causal_locus_control(eng, extracted, late_layers)
        transfer_r5 = evaluate_zero_shot_generated_transfer(eng, extracted, late_layers, alpha_med=alpha_med, r_val=5)
        transfer_r45 = evaluate_zero_shot_generated_transfer(eng, extracted, late_layers, alpha_med=alpha_med, r_val=45)
    finally:
        eng.close()

    payload = {
        "model": model_name,
        "late_layers": late_layers,
        "alpha_med": alpha_med,
        "geometry_content_tokens": geom_content,
        "geometry_final_token": geom_final,
        "geometry_choice_token": geom_choice,
        "unrelated_cross_position_baseline": unrel,
        "wishart_p_content": wishart_p_content,
        "wishart_p_final": wishart_p_final,
        "wishart_p_choice": wishart_p_choice,
        "causal_locus_control_r5": locus,
        "generated_transfer_r5": transfer_r5,
        "generated_transfer_r45": transfer_r45,
    }
    atomic_json_write(out_dir / f"crosslingual_transfer_{model_name}.json", payload)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-lingual geometry, locus control, and zero-shot transfer.")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--all-models", action="store_true")
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUTPUT_DIR / "crosslingual_transfer")
    args = ap.parse_args()

    targets = MODELS if args.all_models else ([args.model] if args.model else [MODELS[0]])
    s6_all, e2_all = [], []
    for mname in targets:
        res = run_model(mname, args.model_dir, args.out_dir)
        for lang in LANGS_6:
            d6 = res["generated_transfer_r5"][lang]["delta_exit_strict6_pp"]
            d2 = res["generated_transfer_r5"][lang]["delta_exit_excluded2_pp"]
            if d6 is not None and d2 is not None:
                s6_all.append(d6)
                e2_all.append(d2)
    if len(s6_all) > 1:
        atomic_json_write(
            args.out_dir / "disjoint_item_replication_summary.json",
            disjoint_item_replication_stats(s6_all, e2_all),
        )


if __name__ == "__main__":
    main()
