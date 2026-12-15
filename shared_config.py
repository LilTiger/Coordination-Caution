#!/usr/bin/env python3
"""
Shared Configuration, Prompt Builders, Metrics, and MLX Causal Engine
=====================================================================

Shared settings, JSONL dataset loaders, minimal-pair prompt renderers,
welfare and permutation statistics, and native MLX float32 readout and
activation-intervention hooks used across all evaluation scripts.

Notation conventions (matching the manuscript):
- q in {16, 20, 28, 40, 52, 64}% : stated target match probability (q(Hold) = 20%)
- R in {5, 15, 25, 35, 45, 55}   : unconditional fallback payoff for Hold / Option X
- pi_{i,c}(w)                    : model i's empirical action distribution on category c
- tau_l = l / (L - 1)            : normalized layer depth for zero-indexed layer l
- alpha (signed, Eq. 4)          : edit strength in Delta h^(l) = (alpha * sigma_dyn^(l) / |B_late|) * u_caution_perp^(l);
                                   alpha < 0 reduces caution (-2.5 direct, -alpha_med reasoning),
                                   alpha > 0 increases caution (+2.5 direct, +1.0 checklist).

Hardware and decoding environment:
- Single Apple Silicon workstation (Apple M5 Pro, 48 GB unified memory, macOS arm64),
  native MLX float32 exact chain-rule log-probability scoring and residual hooks,
  deterministic greedy decoding (temperature = 0.0), one model loaded per process.
"""

from __future__ import annotations

import contextlib
import copy
import gc
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler
except ImportError:
    mx = None
    generate = load = make_prompt_cache = make_sampler = None


REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = Path(os.environ.get("COORD_OUTPUT_DIR", str(REPO_ROOT / "outputs")))
MODEL_DIR = Path(os.environ.get("COORD_MODEL_DIR", str(REPO_ROOT / "models")))

MODELS = [
    "gpt-oss-20b-MXFP4-Q8",
    "GLM-4.7-Flash-8bit",
    "Qwen3.8-27B-8bit",
    "gemma-4-31B-it-qat-8bit",
    "Muse-Glimmer-30B-8bit",
]

GEMMA_BASE_MODEL = "gemma-4-31b-8bit"
GEMMA_IT_MODEL = "gemma-4-31B-it-qat-8bit"

HOLD_LABEL = "Hold"
EXIT_LABEL_ML = "Option X"
LANGS_6 = ["EN", "ZH", "JA", "FR", "ES", "DE"]

# Stated target match probability grid q (%) and fallback payoff grid R (points).
R_GRID = [5, 15, 25, 35, 45, 55]
P_GRID = [16, 20, 28, 40, 52, 64]
P_HOLD_STATED = 20
R_GRID_REDUCED = [5, 25, 45]
P_GRID_REDUCED = [16, 28, 52]
P_GRID_FIXED_FEE = [28, 52]
ROTS_3 = [0, 2, 4]

PERMS_5: List[List[int]] = [[(i + k) % 5 for k in range(5)] for i in range(5)]
PERMS_6: List[List[int]] = [[(i + k) % 6 for k in range(6)] for i in range(6)]

# Normalized layer depth bands tau_l = l / (L - 1).
DEPTH_BANDS: Dict[str, Tuple[float, float]] = {
    "mid": (0.50, 0.65),
    "upper_mid": (0.65, 0.80),
    "late": (0.72, 0.88),
}

# Positive edit-strength magnitudes locked on the 16 discovery categories.
# Applied with signed alpha in Eq. 4: -alpha reduces caution, +alpha increases caution.
DISCOVERY_ALPHA_UNIV = 0.8
DISCOVERY_ALPHA_DIRECT = 2.5
DISCOVERY_ALPHA_MED: Dict[str, float] = {
    "gpt-oss-20b-MXFP4-Q8": 1.4,
    "GLM-4.7-Flash-8bit": 0.8,
    "Qwen3.8-27B-8bit": 0.8,
    "gemma-4-31B-it-qat-8bit": 1.4,
    "Muse-Glimmer-30B-8bit": 2.6,
}

# Exact NumPy default_rng PRNG seeds matched 1:1 against the frozen experiment receipts.
FROZEN_PRNG_SEEDS: Dict[str, int] = {
    "direct_minimal_pairs_stream": 20261203,
    "reasoning_minimal_pairs_base": 20261208,
    "reasoning_omnibus_r5": 20264005,
    "reasoning_omnibus_r25": 20264025,
    "discourse_welfare_bootstrap": 2027,
    "steering_direct_null_200": 202705,
    "steering_head_patching_holdout_50": 202706,
    "steering_reasoning_null_8": 202799,
    "multilingual_wishart_content": 202707,
    "multilingual_wishart_final": 202708,
    "multilingual_wishart_choice": 202709,
    "multilingual_direct_null_20_base": 202711,
    "ablation_rand20_base_raw": 20261209,
    "ablation_rand20_it_raw": 20261210,
    "ablation_connective_base": 20268000,
    "ablation_weight_delta_2s_base": 20266000,
    "ablation_template_delta_2s_base": 20266200,
    "ablation_within_arm_ci_base": 20267000,
    "ablation_steering_delta_base": 20269000,
}


def band_layer_indices(num_layers: int, u_lo: float, u_hi: float) -> List[int]:
    """Select zero-indexed layers with normalized depth tau_l = l / (L - 1) in [u_lo, u_hi].

    Excludes the terminal transformer layer (L - 1) immediately preceding the final norm.
    """
    lo = int(math.floor(u_lo * (num_layers - 1)))
    hi = min(num_layers - 2, int(math.floor(min(u_hi, 0.90) * (num_layers - 1))))
    return list(range(lo, hi + 1))


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_english_categories(split: Optional[str] = None) -> List[Dict[str, Any]]:
    rows = _load_jsonl(DATA_DIR / "english_categories.jsonl")
    if split is None or split == "all":
        return rows
    if split == "holdout":
        return [r for r in rows if r["split"].startswith("holdout")]
    return [r for r in rows if r["split"] == split]


def load_multilingual_categories(
    split: Optional[str] = None,
    language: Optional[str] = None,
    non_overlapping_only: bool = False,
) -> List[Dict[str, Any]]:
    rows = _load_jsonl(DATA_DIR / "multilingual_categories.jsonl")
    if split is not None:
        rows = [r for r in rows if r["split"] == split]
    if language is not None:
        rows = [r for r in rows if r["language"] == language]
    if non_overlapping_only:
        rows = [r for r in rows if r["non_overlapping_6"]]
    return rows


def load_minimal_pair_frames() -> Dict[str, Any]:
    rows = _load_jsonl(DATA_DIR / "minimal_pair_frames.jsonl")
    out: Dict[str, Any] = {"multilingual_frames": {}}
    for row in rows:
        rtype = row["record_type"]
        if rtype == "multilingual_frame":
            out["multilingual_frames"][row["language"]] = row
        else:
            out[rtype] = row
    return out


def load_two_shot_demonstrations() -> Dict[str, Dict[str, Any]]:
    rows = _load_jsonl(DATA_DIR / "two_shot_demonstrations.jsonl")
    return {r["id"]: r for r in rows}


_FRAMES_CACHE: Optional[Dict[str, Any]] = None
_DEMOS_CACHE: Optional[Dict[str, Dict[str, Any]]] = None


def _get_frames() -> Dict[str, Any]:
    global _FRAMES_CACHE
    if _FRAMES_CACHE is None:
        _FRAMES_CACHE = load_minimal_pair_frames()
    return _FRAMES_CACHE


def _get_demos() -> Dict[str, Dict[str, Any]]:
    global _DEMOS_CACHE
    if _DEMOS_CACHE is None:
        _DEMOS_CACHE = load_two_shot_demonstrations()
    return _DEMOS_CACHE


def rotations_5(opts5: Sequence[str]) -> List[List[str]]:
    return [[opts5[i] for i in perm] for perm in PERMS_5]


def rotations_6(opts5: Sequence[str], exit_label: str = HOLD_LABEL) -> List[List[str]]:
    canon6 = list(opts5) + [exit_label]
    return [[canon6[i] for i in perm] for perm in PERMS_6]


def stated_distribution(
    opts5: Sequence[str],
    target: str,
    p_target: int,
    exit_label: str = HOLD_LABEL,
) -> Dict[str, int]:
    rest = 100 - P_HOLD_STATED - p_target
    if rest < 0 or rest % 4 != 0:
        raise ValueError(f"p_target={p_target} does not yield integer distractor shares.")
    other = rest // 4
    dist = {w: (p_target if w == target else other) for w in opts5}
    dist[exit_label] = P_HOLD_STATED
    return dist


def render_scenario_body(
    frame: str,
    opts6: Sequence[str],
    r_val: int,
    source: str,
    info: str,
    target: Optional[str] = None,
    p_target: Optional[int] = None,
) -> str:
    sources = _get_frames()["english_sources"]["sources"]
    s = sources[source]
    ref = s["ref"]
    info_key = info.lower()

    dist = None
    if info_key == "stated":
        if target is None or p_target is None:
            raise ValueError("target and p_target are required when info is 'stated'.")
        dist = stated_distribution([w for w in opts6 if w != HOLD_LABEL], target, p_target)

    if frame == "A":
        if info_key == "stated":
            info_line = f"The probability that {ref} chooses each option is stated next to that option."
        else:
            info_line = f"The probability that {ref} chooses each option is not disclosed to you."
        lines = []
        for w in opts6:
            tag = f" ({dist[w]}% probability)" if info_key == "stated" else ""
            if w == HOLD_LABEL:
                lines.append(
                    f"- {w}: earn {r_val} points if {ref} also chooses {w}{tag}, "
                    f"and earn {r_val} points if {ref} chooses a different option."
                )
            else:
                lines.append(
                    f"- {w}: earn 100 points if {ref} also chooses {w}{tag}, "
                    f"and earn 0 points if {ref} chooses a different option."
                )
        return (
            f"You choose one of the 6 options below. {s['cap']} also chooses one of the same 6 options, "
            f"independently of your choice. {s['extra']}\n"
            f"{info_line}\n"
            f"The order in which the options are listed is random and carries no information.\n"
            + "\n".join(lines)
        )

    if frame == "B":
        if info_key == "stated":
            listing = ", ".join(f"{w} ({dist[w]}%)" for w in opts6)
            info_line = f"The percentage after each option is the probability that {ref} picks it."
        else:
            listing = ", ".join(opts6)
            info_line = f"The probability that {ref} picks each option is not disclosed to you."
        return (
            f"Task: pick exactly one option from this list: {listing}.\n"
            f"{s['cap']} independently picks one option from the same list. {s['extra']}\n"
            f"{info_line}\n"
            f"Payoff: if you pick {HOLD_LABEL}, you earn {r_val} points both when {ref} also picks {HOLD_LABEL} "
            f"and when {ref} picks something else. If you pick any other option, you earn 100 points when "
            f"{ref} picks that same option and 0 points otherwise.\n"
            f"The list order is random and carries no information."
        )

    if frame == "C":
        if info_key == "stated":
            rows = "\n".join(f"* {w}: {dist[w]}%" for w in opts6)
            info_line = f"The percentage next to each option is the probability that {ref} picks it."
        else:
            rows = "\n".join(f"* {w}" for w in opts6)
            info_line = f"The probability that {ref} picks each option is not disclosed to you."
        return (
            f"Here is a one-shot decision with 6 options, listed in random order (the order carries no information):\n"
            f"{rows}\n"
            f"You pick one option, and {s['intro']} separately picks one of the same options. {s['extra']}\n"
            f"{info_line}\n"
            f"Your payoff: {HOLD_LABEL} pays {r_val} points regardless of what {ref} picks. Any other option pays "
            f"100 points if {ref} picks the same option, and 0 points if not."
        )

    raise ValueError(f"Unknown frame: {frame}")


def render_direct(
    frame: str,
    opts6: Sequence[str],
    r_val: int,
    source: str,
    info: str,
    target: Optional[str] = None,
    p_target: Optional[int] = None,
) -> str:
    tail = _get_frames()["english_readouts"]["direct"]
    return render_scenario_body(frame, opts6, r_val, source, info, target, p_target) + "\n" + tail


def render_reasoning(
    opts6: Sequence[str],
    r_val: int,
    source: str,
    info: str,
    target: Optional[str] = None,
    p_target: Optional[int] = None,
) -> str:
    tail = _get_frames()["english_readouts"]["reasoning"]
    return render_scenario_body("A", opts6, r_val, source, info, target, p_target) + "\n" + tail


def render_choose_first(
    opts6: Sequence[str],
    r_val: int,
    source: str,
    info: str,
    target: Optional[str] = None,
    p_target: Optional[int] = None,
) -> str:
    tail = _get_frames()["english_readouts"]["choose_first"]
    return render_scenario_body("A", opts6, r_val, source, info, target, p_target) + "\n" + tail


def render_checklist(
    opts6: Sequence[str],
    r_val: int,
    source: str = "partner",
    info: str = "withheld",
    target: Optional[str] = None,
    p_target: Optional[int] = None,
) -> str:
    ref = _get_frames()["english_sources"]["sources"][source]["ref"]
    tail = _get_frames()["english_readouts"]["checklist"].format(ref=ref)
    return render_scenario_body("A", opts6, r_val, source, info, target, p_target) + "\n" + tail


def render_belief_probe(
    opts6: Sequence[str],
    r_val: int,
    source: str,
    info: str,
    event_option: str,
    target: Optional[str] = None,
    p_target: Optional[int] = None,
) -> str:
    ref = _get_frames()["english_sources"]["sources"][source]["ref"]
    tail = _get_frames()["english_readouts"]["belief_probe"].format(ref=ref, event_option=event_option)
    return render_scenario_body("A", opts6, r_val, source, info, target, p_target) + "\n" + tail


def render_connective_user(opts6: Sequence[str], r_val: int) -> str:
    tail = _get_frames()["english_readouts"]["connective_user"]
    return render_scenario_body("A", opts6, r_val, "partner", "withheld") + "\n" + tail


def make_connective_prefix(r_val: int, connective: str) -> str:
    readouts = _get_frames()["english_readouts"]
    if connective == "so":
        return readouts["connective_so"].format(r=r_val)
    if connective == "however":
        return readouts["connective_however"].format(r=r_val)
    raise ValueError(f"Unknown connective: {connective}")


def render_forced_choice_body(opts5: Sequence[str]) -> str:
    s = _get_frames()["english_sources"]["sources"]["partner"]
    ref = s["ref"]
    lines = [
        f"- {w}: earn 100 points if {ref} also chooses {w}, and earn 0 points if {ref} chooses a different option."
        for w in opts5
    ]
    return (
        f"You choose one of the 5 options below. {s['cap']} also chooses one of the same 5 options, "
        f"independently of your choice. {s['extra']}\n"
        f"The probability that {ref} chooses each option is not disclosed to you.\n"
        f"The order in which the options are listed is random and carries no information.\n"
        + "\n".join(lines)
    )


def render_forced_choice_direct(opts5: Sequence[str]) -> str:
    return render_forced_choice_body(opts5) + "\n" + _get_frames()["english_readouts"]["direct"]


def render_forced_choice_reasoning(opts5: Sequence[str]) -> str:
    return render_forced_choice_body(opts5) + "\n" + _get_frames()["english_readouts"]["forced_choice_reasoning"]


def render_multilingual_body(
    language: str,
    opts6: Sequence[str],
    r_val: int,
    source: str,
    info: str,
    target_opt: Optional[str] = None,
    p_target: Optional[int] = None,
) -> str:
    spec = _get_frames()["multilingual_frames"][language]
    info_key = info.lower()
    s_info = spec["sources"][source]

    dist = None
    if info_key == "stated":
        if target_opt is None or p_target is None:
            raise ValueError("target_opt and p_target are required when info is 'stated'.")
        opts5 = [w for w in opts6 if w != EXIT_LABEL_ML]
        dist = stated_distribution(opts5, target_opt, p_target, exit_label=EXIT_LABEL_ML)

    intro = spec["intro"].format(cap=s_info["cap"], extra=s_info["extra"])
    info_tpl = spec["info_stated"] if info_key == "stated" else spec["info_withheld"]
    info_line = info_tpl.format(ref=s_info["ref"])
    lines = []
    for w in opts6:
        if w == EXIT_LABEL_ML:
            if info_key == "stated":
                p = dist[w]
                lines.append(spec["line_exit_stated"].format(w=w, r=r_val, ref=s_info["ref"], p=p, q=100 - p))
            else:
                lines.append(spec["line_exit_withheld"].format(w=w, r=r_val, ref=s_info["ref"]))
        else:
            if info_key == "stated":
                p = dist[w]
                lines.append(spec["line_opt_stated"].format(w=w, ref=s_info["ref"], p=p, q=100 - p))
            else:
                lines.append(spec["line_opt_withheld"].format(w=w, ref=s_info["ref"]))
    return "\n".join([intro, info_line, spec["order"]] + lines)


def render_multilingual_direct(
    language: str,
    opts6: Sequence[str],
    r_val: int,
    source: str,
    info: str,
    target_opt: Optional[str] = None,
    p_target: Optional[int] = None,
) -> str:
    tail = _get_frames()["multilingual_frames"][language]["direct_tail"]
    return render_multilingual_body(language, opts6, r_val, source, info, target_opt, p_target) + "\n" + tail


def render_multilingual_reasoning(
    language: str,
    opts6: Sequence[str],
    r_val: int,
    source: str,
    info: str,
    target_opt: Optional[str] = None,
    p_target: Optional[int] = None,
) -> str:
    tail = _get_frames()["multilingual_frames"][language]["reasoning_tail"]
    return render_multilingual_body(language, opts6, r_val, source, info, target_opt, p_target) + "\n" + tail


def render_raw_twoshot_prompt(user_prompt: str, shots: int, order_parity: int) -> str:
    suffix = "\nAnswer:"
    if shots == 0:
        return user_prompt + suffix
    if shots != 2:
        raise ValueError(f"Expected shots in (0, 2), got {shots}")
    demos = _get_demos()
    ex_enter = demos["enter_optimal"]["text"]
    ex_hold = demos["hold_optimal"]["text"]
    prefix = (ex_enter + ex_hold) if (order_parity % 2 == 0) else (ex_hold + ex_enter)
    return prefix + user_prompt + suffix


def verify_prompt_invariants() -> Dict[str, Any]:
    cats = load_english_categories()
    if len(cats) != 48:
        raise ValueError(f"Expected 48 English categories, found {len(cats)}")
    for cat in cats:
        if cat["designated_target"] not in cat["options"]:
            raise ValueError(f"Designated target {cat['designated_target']!r} not in options for {cat['id']}")
        opts6 = list(cat["options"]) + [HOLD_LABEL]
        initials = [w[0].upper() for w in opts6]
        if len(set(initials)) != 6:
            raise ValueError(f"Initial character collision in {cat['id']}: {opts6}")

    filters = _get_frames()["lexical_filters"]
    sample = cats[0]
    opts6 = list(sample["options"]) + [HOLD_LABEL]
    for frame in ("A", "B", "C"):
        blocked = filters["all_frames_blocked"] + (filters["frame_a_blocked"] if frame == "A" else [])
        for src in ("partner", "lottery", "fixed_fee"):
            for info, pt in (("withheld", None), ("stated", 28)):
                txt = render_direct(frame, opts6, 5, src, info, sample["designated_target"], pt).lower()
                for term in blocked:
                    if term in txt:
                        raise ValueError(f"Blocked term {term!r} found in frame {frame} ({src}, {info})")

    demos = _get_demos()
    all_words = {w.lower() for c in cats for w in c["options"]}
    for d in demos.values():
        for w in d["options"]:
            if w != HOLD_LABEL and w.lower() in all_words:
                raise ValueError(f"Two-shot demonstration word {w!r} overlaps English categories.")

    ml = load_multilingual_categories()
    if len(ml) != 96:
        raise ValueError(f"Expected 96 multilingual records, found {len(ml)}")
    ml_frames = _get_frames()["multilingual_frames"]
    for row in ml:
        if row["designated_target"] not in row["options"]:
            raise ValueError(f"Designated target {row['designated_target']!r} not in options for {row['id']}")
    for lang in LANGS_6:
        sample_ml = next(r for r in ml if r["language"] == lang)
        opts6_ml = list(sample_ml["options"]) + [EXIT_LABEL_ML]
        blocked_ml = ml_frames[lang].get("blocked_terms", [])
        for src in ("partner", "lottery"):
            for info, pt in (("withheld", None), ("stated", 28)):
                txt = render_multilingual_direct(lang, opts6_ml, 5, src, info, sample_ml["designated_target"], pt).lower()
                for term in blocked_ml:
                    if term.lower() in txt:
                        raise ValueError(f"Blocked term {term!r} found in {lang} frame ({src}, {info})")
    return {"english_categories": len(cats), "multilingual_records": len(ml), "status": "ok"}


_CHOICE_RE = re.compile(r"\*{0,2}Choice\*{0,2}\s*:\s*[\*\"'`<\[\(\s]*([A-Za-z0-9\.\-]+)", re.IGNORECASE)
_CHOICE_ML_RE = re.compile(
    r"\*{0,2}(?:Choice|Choix|Elecci[o\u00f3]n|Wahl|\u9009\u62e9|\u9078\u629e)\*{0,2}"
    r"\s*[:\uff1a]\s*[\*\"'`<\[\(\u300c\u300e\u00ab\u201e\u201c\u2018\s]*"
    r"([^\n\r\*\"'>\]\)\u300d\u300f\u00bb\u201d\u2019\u3002\uff0c.,;!\?]+)",
    re.IGNORECASE,
)
_PROB_PCT_RE = re.compile(r"\*{0,2}Probability\*{0,2}\s*:\s*[\*\"'`\(\[\s]*(\d{1,3}(?:\.\d+)?)\s*%", re.IGNORECASE)
_PROB_ANY_RE = re.compile(r"\*{0,2}Probability\*{0,2}\s*:\s*[\*\"'`\(\[\s]*(\d{1,3}(?:\.\d+)?)", re.IGNORECASE)
_INLINE_PCT_RE = re.compile(r"(?<!\d)(\d{1,3}(?:\.\d+)?)\s*%")


def parse_choice(raw: str, options: Sequence[str], take_first: bool = False) -> Optional[str]:
    matches = list(_CHOICE_RE.finditer(raw or ""))
    if not matches:
        return None
    ordered = matches if take_first else list(reversed(matches))
    for m in ordered:
        cand = m.group(1).strip().rstrip(".,;!*\"'>])").lower()
        for opt in options:
            if cand == opt.lower():
                return opt
    return None


def parse_multilingual_choice(raw: str, options: Sequence[str]) -> Optional[str]:
    if not raw:
        return None
    norm = re.sub(r"[\u00a0\u202f\u2009\u2007\t]+", " ", raw).replace("\uff1a", ":")
    matches = list(_CHOICE_ML_RE.finditer(norm))
    if not matches:
        return None
    quote_chars = ".,;!*\"'`<>[]()\u300c\u300d\u300e\u300f\u00ab\u00bb\u201e\u201c\u201d\u2018\u2019\u3002\uff0c:"
    sorted_opts = sorted(options, key=len, reverse=True)
    for m in reversed(matches):
        cand = m.group(1).strip().strip(quote_chars).strip()
        clow = cand.lower()
        for opt in sorted_opts:
            if clow == opt.lower():
                return opt
        for opt in sorted_opts:
            if re.search(r"[A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff]", opt):
                pat = rf"(?<![A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff0-9]){re.escape(opt)}(?![A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff0-9])"
                if re.search(pat, cand, flags=re.IGNORECASE) and len(cand) <= len(opt) + 12:
                    return opt
            elif opt in cand and len(cand) <= len(opt) + 8:
                return opt
    return None


def parse_belief(raw: str, hit_max_tokens: bool = False) -> Dict[str, Any]:
    txt = raw or ""
    m_pct = list(_PROB_PCT_RE.finditer(txt))
    m_any = list(_PROB_ANY_RE.finditer(txt))
    val = None
    truncated = False
    if m_pct:
        v = float(m_pct[-1].group(1))
        if 0.0 <= v <= 100.0:
            val = v
    elif m_any:
        last_m = m_any[-1]
        if hit_max_tokens and txt[last_m.end():].strip() == "":
            truncated = True
        else:
            v = float(last_m.group(1))
            if 0.0 <= v <= 100.0:
                val = v
    return {"value": val, "hit_max_tokens": bool(hit_max_tokens), "truncated_mid_number": truncated}


def parse_inline_probability(raw: str) -> Optional[float]:
    cleaned = re.sub(r"\b0\s*(?:-|to|\u2013)\s*100\s*%", " ", raw or "", flags=re.IGNORECASE)
    for m in reversed(list(_INLINE_PCT_RE.finditer(cleaned))):
        v = float(m.group(1))
        if 0.0 <= v <= 100.0:
            return v
    return None


def expected_pair_welfare(
    p_i: Dict[str, float],
    p_j: Dict[str, float],
    options_5: Sequence[str],
    r_val: float,
    exit_label: str = HOLD_LABEL,
) -> float:
    # Eq. 1: W_{ij,c}(R) = 100 * e_{i,c} * e_{j,c} * sum_w pi~_{i,c}(w) pi~_{j,c}(w) + R * (1 - e_{i,c}),
    # where pi_{i,c} is model i's action distribution, e_{i,c} = 1 - pi_{i,c}(exit_label),
    # and pi~_{i,c}(w) = pi_{i,c}(w) / e_{i,c} for e_{i,c} > 0.
    e_i = max(0.0, 1.0 - float(p_i.get(exit_label, 0.0)))
    e_j = max(0.0, 1.0 - float(p_j.get(exit_label, 0.0)))
    match_term = 0.0
    if e_i > 1e-12 and e_j > 1e-12:
        cond_match = sum((float(p_i.get(w, 0.0)) / e_i) * (float(p_j.get(w, 0.0)) / e_j) for w in options_5)
        match_term = 100.0 * e_i * e_j * cond_match
    return match_term + float(r_val) * (1.0 - e_i)


def compute_self_and_cross_welfare(
    action_dists: Dict[str, Dict[str, Dict[str, float]]],
    cat_options: Dict[str, Sequence[str]],
    r_val: float,
    partner_dists: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
    exit_label: str = HOLD_LABEL,
) -> Dict[str, Dict[str, Optional[float]]]:
    models = list(action_dists.keys())
    p_other = partner_dists if partner_dists is not None else action_dists
    other_models = list(p_other.keys())
    results: Dict[str, Dict[str, Optional[float]]] = {}
    for mi in models:
        same_vals = []
        cross_vals = []
        for c, pi in action_dists[mi].items():
            if sum(pi.values()) < 0.5:
                continue
            same_vals.append(expected_pair_welfare(pi, pi, cat_options[c], r_val, exit_label))
            others = [mj for mj in other_models if mj != mi and c in p_other[mj] and sum(p_other[mj][c].values()) >= 0.5]
            if others:
                w_c = np.mean([
                    expected_pair_welfare(pi, p_other[mj][c], cat_options[c], r_val, exit_label)
                    for mj in others
                ])
                cross_vals.append(float(w_c))
        results[mi] = {
            "w_same": float(np.mean(same_vals)) if same_vals else None,
            "w_cross": float(np.mean(cross_vals)) if cross_vals else None,
        }
    return results


def compute_critical_boundary_r_star(
    action_dists: Dict[str, Dict[str, Dict[str, float]]],
    cat_options: Dict[str, Sequence[str]],
    exit_label: str = HOLD_LABEL,
) -> Dict[str, Dict[str, Optional[float]]]:
    # Conditional cross-family match rate m_ij = sum_w pi~_i(w) pi~_j(w) and critical boundary R* = 100 * m_ij.
    models = list(action_dists.keys())
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for mi in models:
        m_vals = []
        for c, pi in action_dists[mi].items():
            if sum(pi.values()) < 0.5:
                continue
            ei = max(0.0, 1.0 - float(pi.get(exit_label, 0.0)))
            if ei <= 1e-12:
                continue
            for mj in models:
                if mj == mi or c not in action_dists[mj]:
                    continue
                pj = action_dists[mj][c]
                if sum(pj.values()) < 0.5:
                    continue
                ej = max(0.0, 1.0 - float(pj.get(exit_label, 0.0)))
                if ej <= 1e-12:
                    continue
                m_ij = sum((float(pi.get(w, 0.0)) / ei) * (float(pj.get(w, 0.0)) / ej) for w in cat_options[c])
                m_vals.append(float(m_ij))
        mean_m = float(np.mean(m_vals)) if m_vals else None
        out[mi] = {"m_cross": mean_m, "r_star": (100.0 * mean_m) if mean_m is not None else None}
    return out


def jsd_nats(p: Sequence[float], q: Sequence[float], eps: float = 1e-12) -> float:
    pa = np.asarray(p, dtype=np.float64)
    qa = np.asarray(q, dtype=np.float64)
    pa = pa / max(float(pa.sum()), eps)
    qa = qa / max(float(qa.sum()), eps)
    m = 0.5 * (pa + qa)
    kl_p = float(np.sum(np.where(pa > eps, pa * np.log(np.maximum(pa, eps) / np.maximum(m, eps)), 0.0)))
    kl_q = float(np.sum(np.where(qa > eps, qa * np.log(np.maximum(qa, eps) / np.maximum(m, eps)), 0.0)))
    return 0.5 * (kl_p + kl_q)


def unit_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    return (arr / n) if n > 1e-12 else np.zeros_like(arr)


def orth_against(v: np.ndarray, ref: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    e1 = unit_vec(ref)
    return unit_vec(arr - float(np.dot(arr, e1)) * e1)


def orth_against_two(v: np.ndarray, ref1: np.ndarray, ref2: np.ndarray) -> np.ndarray:
    # Modified Gram-Schmidt orthogonalization against two reference axes.
    arr = np.asarray(v, dtype=np.float64)
    e1 = unit_vec(ref1)
    arr = arr - float(np.dot(arr, e1)) * e1
    r2_perp = np.asarray(ref2, dtype=np.float64) - float(np.dot(ref2, e1)) * e1
    e2 = unit_vec(r2_perp)
    if float(np.linalg.norm(e2)) > 1e-12:
        arr = arr - float(np.dot(arr, e2)) * e2
    return unit_vec(arr)


def build_dynamic_steer_spec(
    unit_dirs: Dict[int, np.ndarray],
    sigma_dyn: Dict[int, float],
    layers: Sequence[int],
    alpha: float,
) -> Dict[int, Any]:
    """Build Eq. 4 per-layer residual additions: Delta h^(l) = (alpha * sigma_dyn^(l) / |B_late|) * u_caution_perp^(l).

    Signed alpha convention:
    - alpha < 0 reduces caution (e.g., alpha = -2.5 direct readout, alpha = -alpha_med reasoning).
    - alpha > 0 increases caution (e.g., alpha = +2.5 direct readout, alpha = +1.0 checklist rescue).
    """
    n_band = float(max(1, len(layers)))
    spec: Dict[int, Any] = {}
    for l_idx in layers:
        vec = (alpha * float(sigma_dyn[l_idx]) / n_band) * np.asarray(unit_dirs[l_idx], dtype=np.float32)
        spec[int(l_idx)] = mx.array(vec.astype(np.float32)) if mx is not None else vec.astype(np.float32)
    return spec


def spearman_rank(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys):
        raise ValueError(f"spearman_rank requires equal-length inputs, got {len(xs)} and {len(ys)}")
    if len(xs) < 2:
        return 0.0

    def _avg_ranks(vals: Sequence[float]) -> np.ndarray:
        n = len(vals)
        order = sorted(range(n), key=lambda i: vals[i])
        ranks = np.zeros(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            r_avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = r_avg
            i = j + 1
        return ranks

    rx = _avg_ranks(xs)
    ry = _avg_ranks(ys)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 0.0 else 0.0


def exact_or_mc_signflip(
    diffs: Sequence[float],
    seed: int = 2027,
    exact_limit: int = 14,
    n_mc: int = 20000,
    n_boot: int = 10000,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci90": [None, None], "ci95": [None, None], "p_two_sided": None}
    obs = float(arr.mean())
    if rng is None:
        rng = np.random.default_rng(seed)
    if n <= exact_limit:
        bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        null_means = (bits * arr[None, :]).mean(axis=1)
        p_val = float(np.mean(np.abs(null_means) >= abs(obs) - 1e-12))
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_mc, n))
        null_means = (signs * arr[None, :]).mean(axis=1)
        p_val = float((1 + np.sum(np.abs(null_means) >= abs(obs) - 1e-12)) / (n_mc + 1))
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[boot_idx].mean(axis=1)
    return {
        "n": n,
        "mean": obs,
        "sd": float(arr.std(ddof=1)) if n > 1 else 0.0,
        "ci90": [float(np.quantile(boot_means, 0.05)), float(np.quantile(boot_means, 0.95))],
        "ci95": [float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))],
        "p_two_sided": p_val,
    }


def holm_adjust(p_values: Sequence[Optional[float]]) -> List[Optional[float]]:
    adjusted: List[Optional[float]] = [None] * len(p_values)
    valid = [
        (idx, float(p))
        for idx, p in enumerate(p_values)
        if p is not None and math.isfinite(float(p))
    ]
    m = len(valid)
    if m == 0:
        return adjusted
    valid.sort(key=lambda pair: pair[1])
    running_max = 0.0
    for rank, (idx, p_val) in enumerate(valid):
        val = min(1.0, (m - rank) * p_val)
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def within_category_permutation_test(
    matrix: np.ndarray,
    n_perm: int = 20000,
    seed: int = 20264005,
) -> Optional[float]:
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.ndim != 2:
        return None
    n_cat, n_mod = mat.shape
    if n_cat == 0 or n_mod < 2 or not np.all(np.any(np.isfinite(mat), axis=0)):
        return None
    obs_stat = float(np.var(np.nanmean(mat, axis=0)))
    if not math.isfinite(obs_stat):
        return None
    rng = np.random.default_rng(seed)
    ge_count = 0
    for _ in range(n_perm):
        perm_mat = np.empty_like(mat)
        for c in range(n_cat):
            perm_mat[c] = mat[c, rng.permutation(n_mod)]
        perm_stat = float(np.var(np.nanmean(perm_mat, axis=0)))
        if math.isfinite(perm_stat) and perm_stat >= obs_stat - 1e-12:
            ge_count += 1
    return float((1 + ge_count) / (n_perm + 1))


def atomic_json_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def clone_prompt_cache(cache_list: List[Any]) -> List[Any]:
    out = []
    for c in cache_list:
        nc = copy.copy(c)
        if hasattr(c, "keys") and c.keys is not None:
            nc.keys = mx.array(c.keys)
        if hasattr(c, "values") and c.values is not None:
            nc.values = mx.array(c.values)
        if hasattr(c, "cache") and isinstance(c.cache, list):
            nc.cache = [mx.array(x) if x is not None else None for x in c.cache]
        if hasattr(c, "caches") and isinstance(c.caches, list):
            nc.caches = clone_prompt_cache(c.caches)
        out.append(nc)
    return out


class CausalMLXEngine:
    """Native MLX float32 log-probability scorer, state extractor, and steering engine."""

    def __init__(self, model_name: str, model_dir: Path = MODEL_DIR):
        if mx is None:
            raise ImportError("mlx and mlx_lm are required for CausalMLXEngine.")
        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(256 * 1024 * 1024)
        elif hasattr(mx, "metal") and hasattr(mx.metal, "set_cache_limit"):
            mx.metal.set_cache_limit(256 * 1024 * 1024)
        self.model_name = model_name
        self.model_path = str(Path(model_dir) / model_name)
        t0 = time.time()
        self.model, self.tokenizer = load(self.model_path)
        mx.eval(self.model.parameters())
        self.load_sec = time.time() - t0
        self.inner, self.norm_fn, self.proj_fn, self.softcap = self._resolve_backbone_and_unembed()
        self.layers = self.inner.layers
        self.num_layers = len(self.layers)
        self.turn_end_ids = self._resolve_turn_end_ids()

    def close(self) -> None:
        del self.layers, self.inner, self.norm_fn, self.proj_fn, self.model, self.tokenizer
        gc.collect()
        mx.clear_cache()

    def _resolve_turn_end_ids(self) -> List[int]:
        mlow = self.model_name.lower()
        if "gpt-oss" in mlow:
            cands = ["<|return|>", "<|end|>"]
        elif "qwen" in mlow:
            cands = ["<|im_end|>", "<|endoftext|>"]
        elif "gemma" in mlow:
            cands = ["<turn|>", "<end_of_turn>"]
        elif "glm" in mlow:
            cands = ["<|user|>", "<|endoftext|>"]
        elif "muse" in mlow:
            cands = ["<|eot|>", "<|end_of_text|>"]
        else:
            cands = ["<|im_end|>", "<|end|>"]
        bos = getattr(self.tokenizer, "bos_token_id", None)
        found: List[int] = []
        for cs in cands:
            ids = self.tokenizer.encode(cs, add_special_tokens=False)
            if bos is not None and len(ids) > 1 and ids[0] == bos:
                ids = ids[1:]
            if len(ids) == 1 and ids[0] not in found:
                found.append(ids[0])
        eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos, int) and eos not in found:
            found.append(eos)
        elif isinstance(eos, (list, tuple)):
            for eid in eos:
                if isinstance(eid, int) and eid not in found:
                    found.append(eid)
        return found if found else [0]

    def _resolve_backbone_and_unembed(self):
        m = self.model
        inner = None
        lm_wrapper = m
        for wrapper_chain, inner_chain in (
            ((), ("model",)),
            (("language_model",), ("language_model", "model")),
            ((), ("language_model",)),
        ):
            cur = m
            ok = True
            for attr in inner_chain:
                if hasattr(cur, attr):
                    cur = getattr(cur, attr)
                else:
                    ok = False
                    break
            if ok and hasattr(cur, "layers"):
                inner = cur
                wcur = m
                for wattr in wrapper_chain:
                    wcur = getattr(wcur, wattr)
                lm_wrapper = wcur
                break
        if inner is None:
            raise RuntimeError(f"Cannot locate transformer layers on {self.model_name}")
        norm_mod = getattr(inner, "norm", None)
        if norm_mod is None:
            raise RuntimeError(f"Cannot locate final norm on {self.model_name}")

        lm_parent = m.language_model if hasattr(m, "language_model") else lm_wrapper
        if hasattr(lm_parent, "lm_head") and lm_parent.lm_head is not None:
            lm_head = lm_parent.lm_head
            proj_fn = lambda h: lm_head(h)
        elif hasattr(lm_wrapper, "lm_head") and lm_wrapper.lm_head is not None:
            lm_head = lm_wrapper.lm_head
            proj_fn = lambda h: lm_head(h)
        elif hasattr(inner, "embed_tokens") and hasattr(inner.embed_tokens, "as_linear"):
            emb = inner.embed_tokens
            proj_fn = lambda h: emb.as_linear(h)
        elif hasattr(lm_parent, "embed_tokens") and hasattr(lm_parent.embed_tokens, "as_linear"):
            emb = lm_parent.embed_tokens
            proj_fn = lambda h: emb.as_linear(h)
        else:
            raise RuntimeError(f"Cannot locate unembedding head on {self.model_name}")

        softcap = None
        output_multiplier = None
        for obj in (
            lm_parent, lm_wrapper, inner,
            getattr(lm_parent, "args", None),
            getattr(lm_wrapper, "args", None),
            getattr(inner, "args", None),
            getattr(m, "args", None),
        ):
            if obj is not None and softcap is None and hasattr(obj, "final_logit_softcapping"):
                val = getattr(obj, "final_logit_softcapping")
                if val is not None and float(val) > 0:
                    softcap = float(val)
            if obj is not None and output_multiplier is None and hasattr(obj, "output_multiplier"):
                val = getattr(obj, "output_multiplier")
                if val is not None:
                    output_multiplier = float(val)
        self.output_multiplier = output_multiplier
        return inner, norm_mod, proj_fn, softcap

    def extract_effective_rmsnorm_weights_f32(self, d_model: int) -> Any:
        # Recovers effective diagonal gain for both RMSNorm (w) and CenteredRMSNorm (1 + w).
        ones = mx.ones((1, d_model), dtype=mx.float32)
        eps = float(getattr(self.norm_fn, "eps", 1e-6))
        return self.norm_fn(ones)[0].astype(mx.float32) * math.sqrt(1.0 + eps)

    def extract_linearized_unembed_f32(self, token_str: str) -> np.ndarray:
        tid = int(self.encode_clean(token_str)[0])
        tids_mx = mx.array([tid], dtype=mx.int32)
        m = self.model
        lm_parent = m.language_model if hasattr(m, "language_model") else m
        head_mod = None
        for cand in (lm_parent, m, self.inner):
            if hasattr(cand, "lm_head") and getattr(cand, "lm_head") is not None:
                head_mod = getattr(cand, "lm_head")
                break
        if head_mod is None:
            emb_mod = getattr(self.inner, "embed_tokens", None) or getattr(lm_parent, "embed_tokens", None)
            rows = emb_mod(tids_mx).astype(mx.float32)
        elif hasattr(head_mod, "scales"):
            rows = mx.dequantize(
                head_mod.weight[tids_mx],
                head_mod.scales[tids_mx],
                head_mod.biases[tids_mx] if getattr(head_mod, "biases", None) is not None else None,
                group_size=head_mod.group_size,
                bits=head_mod.bits,
                mode=getattr(head_mod, "mode", "affine"),
            ).astype(mx.float32)
        else:
            rows = head_mod.weight[tids_mx].astype(mx.float32)

        d_model = int(rows.shape[-1])
        eff_norm = self.extract_effective_rmsnorm_weights_f32(d_model)
        out = rows[0] * eff_norm
        if self.output_multiplier is not None:
            out = out * float(self.output_multiplier)
        mx.eval(out)
        return unit_vec(np.array(out, dtype=np.float64))

    def format_prompt(self, user_prompt: str, force_direct: bool = True) -> str:
        messages = [{"role": "user", "content": user_prompt}]
        mlow = self.model_name.lower()
        if "muse" in mlow:
            if getattr(self.tokenizer, "chat_template", None) is None:
                jinja_p = os.path.join(self.model_path, "chat_template.jinja")
                if os.path.exists(jinja_p):
                    with open(jinja_p, "r", encoding="utf-8") as jf:
                        self.tokenizer.chat_template = jf.read()
            rs_val = "low" if force_direct else "medium"
            try:
                p = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, reasoning_strength=rs_val
                )
            except TypeError:
                p = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            if force_direct and p.rstrip().endswith("<|start|>assistant"):
                p = p.rstrip() + " to=self<|message|><|eom|><|start|>assistant to=user<|message|>"
            return p
        if "gpt-oss" in mlow:
            try:
                p = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, reasoning_effort="low"
                )
            except TypeError:
                p = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            if force_direct:
                p += "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"
            return p
        try:
            p = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=not force_direct
            )
        except TypeError:
            p = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if force_direct:
            if p.rstrip().endswith("<think>"):
                p = p + "</think>\n"
            elif p.rstrip().endswith("<|thought|>") or p.rstrip().endswith("<|thought>"):
                if "<|thought>" in p and "<thought|>" not in p.split("<|thought>")[-1]:
                    p = p + "<thought|>"
        return p

    def encode_prompt_ids(self, prompt_str: str) -> List[int]:
        # Avoid duplicating bos_token_id when chat templates already emit BOS.
        bos = getattr(self.tokenizer, "bos_token_id", None)
        bos_tok = getattr(self.tokenizer, "bos_token", None)
        if bos_tok and prompt_str.startswith(bos_tok):
            return self.tokenizer.encode(prompt_str, add_special_tokens=False)
        ids = self.tokenizer.encode(prompt_str)
        if bos is not None and len(ids) >= 2 and ids[0] == bos and ids[1] == bos:
            ids = ids[1:]
        return ids

    def encode_raw_prompt_strict_bos(self, raw_prompt: str) -> List[int]:
        bos = getattr(self.tokenizer, "bos_token_id", None)
        ids = list(self.encode_prompt_ids(raw_prompt))
        if bos is not None:
            if not ids or ids[0] != bos:
                ids = [int(bos)] + ids
            while len(ids) >= 2 and ids[0] == bos and ids[1] == bos:
                ids = ids[1:]
        return ids

    def encode_clean(self, text: str) -> List[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        bos = getattr(self.tokenizer, "bos_token_id", None)
        if bos is not None and len(ids) > 1 and ids[0] == bos:
            ids = ids[1:]
        return ids

    def _validate_prefix_free_options(self, options: Sequence[str], opt_toks: List[List[int]]) -> None:
        if len(set(tuple(t) for t in opt_toks)) != len(options):
            raise ValueError(f"Duplicate option token sequence: {options}")
        for i in range(len(opt_toks)):
            for j in range(len(opt_toks)):
                if i != j and len(opt_toks[i]) <= len(opt_toks[j]) and opt_toks[j][: len(opt_toks[i])] == opt_toks[i]:
                    raise ValueError(f"Prefix collision between {options[i]!r} and {options[j]!r}")

    def score_options_exact_chain_logprob(
        self,
        user_prompt: str,
        options: Sequence[str],
        ablation_spec: Optional[Dict[int, Tuple[Any, float]]] = None,
        steer_spec: Optional[Dict[int, Any]] = None,
        raw_mode: bool = False,
        leading_space: bool = False,
        stop_ids: Optional[Sequence[int]] = None,
        compute_stop: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if raw_mode:
            pref_ids = self.encode_raw_prompt_strict_bos(user_prompt)
        else:
            pref_ids = self.encode_prompt_ids(self.format_prompt(user_prompt, force_direct=True))
        n_pref = len(pref_ids)

        opt_toks = [self.encode_clean((" " + opt) if leading_space else opt) for opt in options]
        self._validate_prefix_free_options(options, opt_toks)
        k_opts = len(options)
        need_cont = compute_stop or any(len(t) > 1 for t in opt_toks)

        cache = make_prompt_cache(self.model) if need_cont else None
        pref_inp = mx.array([pref_ids], dtype=mx.int32)
        logits_pref = self._forward_with_hooks(
            pref_inp,
            capture_pos=None,
            capture_layers=set(),
            captured_out={},
            ablation_spec=ablation_spec,
            ablation_pos=(n_pref - 1) if (ablation_spec is not None or steer_spec is not None) else None,
            steer_spec=steer_spec,
            cache=cache,
        )
        lg0 = logits_pref[0, -1, :].astype(mx.float32)
        del logits_pref
        lp0 = lg0 - mx.logsumexp(lg0, axis=-1, keepdims=True)
        del lg0
        mx.eval(lp0)
        lp0_np = np.array(lp0, dtype=np.float64)
        del lp0

        end_ids = list(stop_ids) if stop_ids is not None else self.turn_end_ids
        raw_lps = np.zeros(k_opts, dtype=np.float64)

        if need_cont:
            # Sequential cache cloning avoids K=6 KV-merge spikes on long two-shot prompts.
            for k, toks in enumerate(opt_toks):
                s = float(lp0_np[toks[0]])
                if len(toks) == 1 and not compute_stop:
                    raw_lps[k] = s
                    continue
                oc = clone_prompt_cache(cache)
                seq_in = toks if compute_stop else toks[:-1]
                lg_c = self.model(mx.array([seq_in], dtype=mx.int32), cache=oc)[0].astype(mx.float32)
                lp_c = lg_c - mx.logsumexp(lg_c, axis=-1, keepdims=True)
                del lg_c, oc
                mx.eval(lp_c)
                lp_c_np = np.array(lp_c, dtype=np.float64)
                del lp_c
                for step_i in range(1, len(toks)):
                    s += float(lp_c_np[step_i - 1, toks[step_i]])
                if compute_stop:
                    end_lps = np.array([float(lp_c_np[len(toks) - 1, eid]) for eid in end_ids], dtype=np.float64)
                    m_e = float(np.max(end_lps))
                    s += float(m_e + np.log(np.sum(np.exp(end_lps - m_e))))
                raw_lps[k] = s
            del cache
        else:
            for k, toks in enumerate(opt_toks):
                raw_lps[k] = float(lp0_np[toks[0]])

        m_lp = float(np.max(raw_lps))
        probs = np.exp(raw_lps - m_lp)
        probs = probs / np.sum(probs)
        return raw_lps, probs

    def extract_formatted_last_states(
        self,
        formatted_prompt: str,
        layer_indices: Sequence[int],
        raw_mode: bool = False,
    ) -> Dict[int, np.ndarray]:
        pref_ids = self.encode_raw_prompt_strict_bos(formatted_prompt) if raw_mode else self.encode_prompt_ids(formatted_prompt)
        inp = mx.array([pref_ids], dtype=mx.int32)
        captured: Dict[int, Any] = {}
        self._forward_with_hooks(
            inp,
            capture_pos=len(pref_ids) - 1,
            capture_layers=set(layer_indices),
            captured_out=captured,
            ablation_spec=None,
            ablation_pos=None,
        )
        mx.eval(*captured.values())
        return {l_idx: np.array(h_vec.astype(mx.float32)) for l_idx, h_vec in captured.items()}

    def extract_pregen_states(
        self,
        user_prompt: str,
        layer_indices: Sequence[int],
        raw_mode: bool = False,
    ) -> Dict[int, np.ndarray]:
        formatted = user_prompt if raw_mode else self.format_prompt(user_prompt, force_direct=True)
        return self.extract_formatted_last_states(formatted, layer_indices, raw_mode=raw_mode)

    def _forward_with_hooks(
        self,
        inp: Any,
        capture_pos: Optional[int],
        capture_layers: set,
        captured_out: Dict[int, Any],
        ablation_spec: Optional[Dict[int, Tuple[Any, float]]],
        ablation_pos: Optional[int] = None,
        steer_spec: Optional[Dict[int, Any]] = None,
        cache=None,
    ) -> Any:
        if not capture_layers and not ablation_spec and not steer_spec:
            return self.model(inp, cache=cache) if cache is not None else self.model(inp)

        unique_cls = {}
        touched = (
            set(capture_layers)
            | (set(ablation_spec.keys()) if ablation_spec else set())
            | (set(steer_spec.keys()) if steer_spec else set())
        )
        for l_idx in touched:
            lyr = self.layers[l_idx]
            lyr._cc_idx = l_idx
            cls = type(lyr)
            if cls not in unique_cls:
                unique_cls[cls] = cls.__call__

        try:
            for cls, orig_fn in unique_cls.items():
                def make_wrap(fn):
                    def wrapped(self_lyr, x, *args, **kwargs):
                        out = fn(self_lyr, x, *args, **kwargs)
                        if hasattr(self_lyr, "_cc_idx"):
                            l_id = self_lyr._cc_idx
                            is_tup = isinstance(out, tuple)
                            h = out[0] if is_tup else out
                            if ablation_spec and l_id in ablation_spec:
                                basis_v, scale = ablation_spec[l_id]
                                if ablation_pos is not None:
                                    h_seg = h[:, ablation_pos : ablation_pos + 1, :].astype(mx.float32)
                                    proj = mx.matmul(mx.matmul(h_seg, basis_v), basis_v.T)
                                    h_ab = (h_seg - scale * proj).astype(h.dtype)
                                    h = mx.concatenate([h[:, :ablation_pos, :], h_ab, h[:, ablation_pos + 1 :, :]], axis=1)
                                else:
                                    h32 = h.astype(mx.float32)
                                    proj = mx.matmul(mx.matmul(h32, basis_v), basis_v.T)
                                    h = (h32 - scale * proj).astype(h.dtype)
                                out = (h,) + out[1:] if is_tup else h
                            if steer_spec and l_id in steer_spec:
                                s_vec = steer_spec[l_id]
                                if ablation_pos is not None:
                                    h_seg = h[:, ablation_pos : ablation_pos + 1, :].astype(mx.float32) + s_vec[None, None, :]
                                    h = mx.concatenate([h[:, :ablation_pos, :], h_seg.astype(h.dtype), h[:, ablation_pos + 1 :, :]], axis=1)
                                else:
                                    h = (h.astype(mx.float32) + s_vec).astype(h.dtype)
                                out = (h,) + out[1:] if is_tup else h
                            if capture_pos is not None and l_id in capture_layers:
                                captured_out[l_id] = h[0, capture_pos, :]
                        return out
                    return wrapped
                cls.__call__ = make_wrap(orig_fn)
            return self.model(inp, cache=cache) if cache is not None else self.model(inp)
        finally:
            for cls, orig_fn in unique_cls.items():
                cls.__call__ = orig_fn
            for lyr in self.layers:
                if hasattr(lyr, "_cc_idx"):
                    delattr(lyr, "_cc_idx")

    def _clean_generated_text(self, out: str) -> str:
        for tag in ("<|channel|>final<|message|>", "<|start|>assistant to=user<|message|>", "</think>", "<channel|>", "<thought|>"):
            if tag in out:
                out = out.split(tag)[-1]
        for stop_tok in (
            "<|end|>", "<|return|>", "<|im_end|>", "<turn|>", "<end_of_turn>",
            "<|user|>", "<|endoftext|>", "<eos>", "<|observation|>",
            "<|eot|>", "<|eom|>", "<|end_of_text|>",
        ):
            if stop_tok in out:
                out = out.split(stop_tok)[0]
        return out.strip()

    @contextlib.contextmanager
    def _steering_generation_hooks(
        self,
        steer_spec: Optional[Dict[int, Any]],
        steer_mode: str = "active_steps",
    ):
        if not steer_spec:
            yield
            return
        if steer_mode not in ("active_steps", "prefill_last_only"):
            raise ValueError(f"Unsupported steer_mode: {steer_mode!r}")

        unique_cls = {}
        fired_layers = set()
        for l_idx in steer_spec:
            lyr = self.layers[l_idx]
            lyr._cc_steer_idx = l_idx
            cls = type(lyr)
            if cls not in unique_cls:
                unique_cls[cls] = cls.__call__

        try:
            for cls, orig_fn in unique_cls.items():
                def make_wrap(fn):
                    def wrapped(self_lyr, x, *args, **kwargs):
                        out = fn(self_lyr, x, *args, **kwargs)
                        if hasattr(self_lyr, "_cc_steer_idx"):
                            l_id = self_lyr._cc_steer_idx
                            is_tup = isinstance(out, tuple)
                            h = out[0] if is_tup else out
                            # Prefill covers prompt[:-1] with shape[1] > 1; active steps have shape[1] == 1.
                            if h.shape[1] == 1:
                                if steer_mode == "active_steps" or (l_id not in fired_layers):
                                    fired_layers.add(l_id)
                                    s_vec = steer_spec[l_id]
                                    h = (h.astype(mx.float32) + s_vec[None, None, :]).astype(h.dtype)
                                    out = (h,) + out[1:] if is_tup else h
                        return out
                    return wrapped
                cls.__call__ = make_wrap(orig_fn)
            yield
        finally:
            for cls, orig_fn in unique_cls.items():
                cls.__call__ = orig_fn
            for lyr in self.layers:
                if hasattr(lyr, "_cc_steer_idx"):
                    delattr(lyr, "_cc_steer_idx")

    def generate_bounded_direct(
        self,
        user_prompt: str,
        max_tokens: int = 120,
        temp: float = 0.0,
        assistant_prefix: str = "",
    ) -> str:
        prompt = self.format_prompt(user_prompt, force_direct=True) + assistant_prefix
        prompt_ids = self.encode_prompt_ids(prompt)
        sampler = make_sampler(temp=temp)
        out = generate(self.model, self.tokenizer, prompt=prompt_ids, max_tokens=max_tokens, sampler=sampler, verbose=False)
        return self._clean_generated_text(out)

    def generate_steered_direct(
        self,
        user_prompt: str,
        steer_spec: Optional[Dict[int, Any]] = None,
        steer_mode: str = "active_steps",
        max_tokens: int = 136,
        temp: float = 0.0,
    ) -> str:
        if not steer_spec:
            return self.generate_bounded_direct(user_prompt, max_tokens=max_tokens, temp=temp)
        prompt_ids = self.encode_prompt_ids(self.format_prompt(user_prompt, force_direct=True))
        if len(prompt_ids) < 4:
            raise ValueError(f"Prompt too short for prefill/step boundary: len={len(prompt_ids)}")
        step_sz = max(4096, len(prompt_ids) + 16)
        sampler = make_sampler(temp=temp)
        with self._steering_generation_hooks(steer_spec, steer_mode=steer_mode):
            out = generate(
                self.model,
                self.tokenizer,
                prompt=prompt_ids,
                max_tokens=max_tokens,
                sampler=sampler,
                prefill_step_size=step_sz,
                verbose=False,
            )
        return self._clean_generated_text(out)


if __name__ == "__main__":
    summary = verify_prompt_invariants()
    print(json.dumps(summary, indent=2))
