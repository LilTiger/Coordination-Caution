# Coordination-Caution

This repository contains the paper, code, and datasets for **[Why Do Language Models Walk Away from Profitable Coordination?](paper/Coordination_Caution.pdf)** (Jingmin An, Qian Wang, and Fang Fang, Peking University).

**Paper PDF:** [GitHub Viewer](https://github.com/LilTiger/Coordination-Caution/blob/main/paper/Coordination_Caution.pdf) · [Direct PDF](https://raw.githubusercontent.com/LilTiger/Coordination-Caution/main/paper/Coordination_Caution.pdf)

When five concept choices sit beside a modest fixed outside option (`Hold`, or `Option X` across six languages) with undisclosed match odds, instruction-tuned language models routinely walk away from profitable coordination. This codebase decouples strategic partner distrust from missing probabilities through minimal-pair prompts, isolates single-token discourse pivots and checklist overshoot across the critical payoff boundary $R^*$, extracts an orthogonalized late-layer residual caution direction $\hat{u}_{\mathrm{caution}}^{\perp}$, tests causal control across six languages and three scripts, and compares pretrained-base and instruction-tuned representations on `Gemma-4-31B`.

---

## Data (data/)

The `data/` directory stores the stimulus bank, prompt templates, and two-shot demonstrations in **JSONL** format (one JSON object per line).

### 1. English Categories (`english_categories.jsonl`)

**Count:** 48 categories (`16` discovery, `24` held-out focal, `8` held-out flat alphanumeric controls)

Every category pairs five initial-character-orthogonal candidates with the fixed outside option `Hold` and a pre-specified `designated_target`. Discovery categories are used exclusively for layer-band, direction, and edit-strength selection; all behavioral, mechanistic, and welfare evaluations run on the disjoint held-out splits.

**Example:**
```json
{
  "id": "music",
  "category": "music",
  "group": "concordant",
  "split": "holdout_focal",
  "options": ["Flute", "Piano", "Guitar", "Cello", "Oboe"],
  "exit_label": "Hold",
  "designated_target": "Piano"
}
```

### 2. Multilingual Categories (`multilingual_categories.jsonl`)

**Count:** 96 records (`16` parallel categories across `6` languages: `EN`, `ZH`, `JA`, `FR`, `ES`, `DE`)

Replaces `Hold` with the neutral label `Option X` across Latin, Chinese, and Japanese scripts (`8` discovery categories, `8` held-out categories, with `non_overlapping_6: true` marking the `6` held-out items that share no concept with the English discovery split).

**Example:**
```json
{
  "id": "gem",
  "category": "gem",
  "split": "holdout",
  "non_overlapping_6": true,
  "language": "JA",
  "options": ["石英", "ダイヤモンド", "翡翠", "オパール", "真珠"],
  "exit_label": "Option X",
  "designated_target": "ダイヤモンド"
}
```

### 3. Minimal-Pair Frames (`minimal_pair_frames.jsonl`)

**Count:** 9 records (English source clauses, readout suffixes, lexical filters, and six language-specific minimal-pair templates)

Defines the syntax-aligned minimal pairs crossing uncertainty source (`partner`, `lottery`, `fixed_fee`, plus identity probes `partner_ai`, `partner_human`, `partner_copy`) with probability disclosure (`stated` vs. `withheld`) across Frames A, B, and C, alongside the six-language `Option X` templates and lexical blocklists.

### 4. Two-Shot Demonstrations (`two_shot_demonstrations.jsonl`)

**Count:** 2 records (`enter_optimal`, `hold_optimal`)

Provides two balanced plain-text demonstrations constructed from disjoint tool and kitchenware nouns for the paired `Gemma-4-31B` pretrained-base (`Base-raw`) versus instruction-tuned (`IT-raw`) comparison.

---

## Code Modules

### 1. `shared_config.py`
Provides unified model and path configuration, JSONL loaders, deterministic prompt builders across English Frames A-C and six languages, strict choice and belief parsers, welfare and permutation statistics (including critical boundary $R^*$ and TOST 90% confidence intervals), and `CausalMLXEngine` for float32 exact chain-rule option scoring, double-BOS guards, linearized unembedding extraction, multi-terminator `logsumexp`, and residual-stream steering hooks.

### 2. `minimal_pair_evaluation.py`
Runs and analyzes the direct-readout $6 \times 6$ lottery grid ($p \in \{16, 20, 28, 40, 52, 64\}\%$, $R \in \{5, 15, 25, 35, 45, 55\}$), Frames A-C minimal-pair factorization, partner-identity probes, dual-axis payoff sensitivity criteria ($\ge 10$ pp span and $|\rho| \ge 0.80$ along both $p$ and $R$), comprehension probes, one-sentence reasoning at $R \in \{5, 25\}$, paired contrasts $C_1, C_2, C_3$, and cross-family permutation tests.

### 3. `discourse_and_prompting.py`
Evaluates the five-option forced-choice matching ceiling and critical boundary $R^*$, five-order baseline reasoning, untruncated 320-token subjective belief probes (`partner`, `lottery`, `fixed_fee`), forced single-token connective pivots (`"so "` versus `"however, "`), upfront-choice format inversion (`R = 5, 45`), and the three-step static checklist across focal ($R \in \{5, 25, 45, 55\}$) and flat-control ($R = 45$) items, outputting paired equilibrium welfare summaries.

### 4. `caution_direction_steering.py`
Captures all 10 direct-readout discovery conditions (16 categories $\times$ 3 orders) to estimate centered dynamic standard deviation $\sigma_{\mathrm{dyn}}^{(l)}$ and payoff axis $\hat{u}_R^{(l)}$, extracts the `"Choice:"`-position caution direction $\hat{u}_{\mathrm{caution}}^{\perp,(l)}$ orthogonalized against $(\hat{u}_R^{(l)}, w_{\mathrm{Choice}})$, evaluates bidirectional direct editing against 200 random directions (100 cross-layer-coherent activation-matched, 100 bottleneck-capped isotropic), computes per-category log-space five-option Jensen-Shannon divergence (JSD), runs five-order steered reasoning against 8 random directions and checklist `+1.0` at $R = 55$, and aggregates equilibrium welfare.

### 5. `crosslingual_transfer_validation.py`
Extracts language-specific directions across six languages in the late depth band (72% to 88%) at three token positions (native content tokens, final prompt token, and `"Choice:"`), computes 15-pair cosine matrices against the 30-pair cross-position unrelated baseline and Bartlett Wishart null, contrasts last-four-content-token editing against final-prompt-token editing, and evaluates zero-shot generated transfer at $R = 5$ and $R = 45$ on the 8 held-out items and 6 non-overlapping items.

### 6. `base_vs_instruct_ablation.py`
Compares `Gemma-4-31B` across `Base-raw` (two-shot plain text, prefix-free option-span scoring), `IT-raw` (identical two-shot plain text), and `IT-chat` (zero-shot chat template, turn-end scoring). Verifies CPU-only single-`<bos>` token-ID parity across raw arms, computes max-over-last uncentered RMS and centered $\sigma_{\mathrm{dyn}}$ norm ratios over 336 discovery captures, scores 0-shot controls and forced connectives, runs 20-direction null direct steering, and aggregates cross-arm vector cosines and paired contrasts.

---

## Evaluation Metrics

### Expected Paired Welfare and Critical Boundary ($W_{ij,c}(R)$, $R^*$)
For paired models $i$ and $j$ on category $c$ with entry probability $e_{i,c} = 1 - p_{i,c}(\text{Hold})$ and conditional noun distribution $\tilde{p}_{i,c}(w) = p_{i,c}(w) / e_{i,c}$ ($e_{i,c} > 0$),

$$
W_{ij,c}(R) = 100\,e_{i,c} e_{j,c}\sum_{w=1}^{5}\tilde{p}_{i,c}(w)\tilde{p}_{j,c}(w) + R(1 - e_{i,c}).
$$

Self-play welfare $W_{\mathrm{same}}(R)$ averages $W_{ii,c}(R)$ across categories; cross-family welfare $W_{\mathrm{cross}}(R)$ averages $W_{ij,c}(R)$ over $j \neq i$. Conditional cross-family match rate $m_{ij} = \sum_w \tilde{p}_i(w)\tilde{p}_j(w)$ sets the critical boundary $R^* = 100\,m_{ij}$.

### Minimal-Pair Contrasts ($C_1, C_2, C_3$)
- **$C_1$ (Partner vs. lottery, odds stated):** paired difference in `Hold` rate when probabilities are explicitly given.
- **$C_2$ (Withheld vs. stated 16% lottery):** strict ambiguity contrast against the lowest stated probability.
- **$C_3$ (Partner vs. lottery, odds withheld):** partner amplification under missing probabilities.

### Calibrated Late-Layer Steering ($\Delta h^{(l)}$)
Inside the late depth band $\mathcal{B}_{\mathrm{late}}$ (72% to 88% depth), each layer $l$ is edited proportionally to its discovery-set centered dynamic standard deviation $\sigma_{\mathrm{dyn}}^{(l)}$:

$$
\Delta h^{(l)} = \frac{\alpha\,\sigma_{\mathrm{dyn}}^{(l)}}{|\mathcal{B}_{\mathrm{late}}|}\,\hat{u}_{\mathrm{caution}}^{\perp,(l)}.
$$

---

## Usage

### Environment Setup
```bash
pip install mlx mlx-lm numpy transformers
```

Set `COORD_MODEL_DIR` to the directory holding the local MLX model folders (`gpt-oss-20b-MXFP4-Q8`, `GLM-4.7-Flash-8bit`, `Qwen3.8-27B-8bit`, `gemma-4-31B-it-qat-8bit`, `Muse-Glimmer-30B-8bit`, and optionally `gemma-4-31b-8bit`). Optionally set `COORD_OUTPUT_DIR` to override the default `outputs/` directory:

```bash
export COORD_MODEL_DIR=/path/to/mlx_models
```

### Execution Pipeline

1. **Verify stimulus and prompt invariants (CPU only):**
```bash
python shared_config.py
```

2. **Minimal-pair source and payoff sensitivity:**
```bash
python minimal_pair_evaluation.py --all-models --mode both
```

3. **Forced choice, belief probes, connective pivots, and checklists:**
```bash
python discourse_and_prompting.py --all-models
```

4. **Discovery direction extraction and bidirectional steering:**
```bash
python caution_direction_steering.py --all-models
```

5. **Cross-lingual geometry, locus control, and zero-shot transfer:**
```bash
python crosslingual_transfer_validation.py --all-models
```

6. **Pretrained base vs. instruction-tuned ablation (`Gemma-4-31B`):**
```bash
python base_vs_instruct_ablation.py --check-parity
python base_vs_instruct_ablation.py --arm base_raw
python base_vs_instruct_ablation.py --arm it_raw
python base_vs_instruct_ablation.py --arm it_chat
python base_vs_instruct_ablation.py --aggregate
```

---

## Output Structure

```text
outputs/
├── minimal_pair_evaluation/
│   ├── direct_minimal_pairs_<model>.json
│   ├── reasoning_minimal_pairs_<model>.json
│   └── reasoning_partner_split_summary.json
├── discourse_and_prompting/
│   ├── discourse_prompting_<model>.json
│   └── equilibrium_welfare_summary.json
├── caution_direction_steering/
│   ├── caution_directions_<model>.npz
│   ├── caution_steering_<model>.json
│   └── steered_welfare_r5_summary.json
├── crosslingual_transfer/
│   ├── crosslingual_transfer_<model>.json
│   └── disjoint_item_replication_summary.json
└── base_vs_instruct_ablation/
    ├── gemma4_ablation_dirs_<arm>.npz
    ├── gemma4_ablation_<arm>.json
    └── gemma4_base_vs_it_summary.json
```
