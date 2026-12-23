# VariantScout

[![CI](https://github.com/stackSentinel-32/variantScout/actions/workflows/ci.yml/badge.svg)](https://github.com/stackSentinel-32/variantScout/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://docs.astral.sh/ruff/)

**VariantScout** prioritizes protein point mutations and combinatorial pairs for wet-lab screening by integrating evolutionary conservation (MSA), 3D structural burial (AlphaFold2 RSA), chemical substitution priors (BLOSUM62), and ESM-2 protein language model log-likelihoods into a calibrated, interpretable linear rank model.

> **Headline Retrospective Result (20 Held-Out ProteinGym Proteins, Leave-One-Protein-Out CV):**
> - **VariantScout Ridge Full (650M):** **0.496** mean Spearman ρ (95% CI `[0.429, 0.561]`), **89.5%** functional Precision@10 vs. **63.7%** random (`+25.8%`), and **22.0%** top-decile Precision@10 vs. **13.5%** random (`+8.5%`, CI `[+2.5%, +15.1%]`) — outperforming standalone `ESM2_3B` (`0.455`), `GEMME` (`0.476`), and `EVE` (`0.479`) on the matched 20-protein cohort using just **5 linear weights**.
> - **VariantScout Ridge Full (35M, fast CPU default):** **0.462** mean Spearman ρ (`[0.397, 0.524]`), **89.0%** functional Precision@10 — beating standalone `ESM2_35M` (`0.294`), `MSA Transformer` (`0.414`), `Tranception L` (`0.438`), and `ESM2_650M` (`0.452`).
> - **MSA-Free Fallback (650M, Structure + ESM-2 + BLOSUM62):** **0.490** mean Spearman ρ (`[0.421, 0.557]`), gaining `+0.038` over standalone `ESM2_650M` purely from AlphaFold2 burial.

![VariantScout vs ProteinGym Baselines](results/figures/model_benchmark_comparison.png)

---

## The Problem & Research Question

An enzyme of ~300 residues has ~5,700 possible single substitutions (`300 × 19`). A wet-lab round typically tests 20–100 variants, and most random substitutions break folding or function. **Which 20–100 mutations should be screened first?**

Beyond building a ranking tool, VariantScout investigates a concrete modeling question on [ProteinGym](https://proteingym.org):

> **When does a protein language model (ESM-2) beat plain MSA conservation, when does it fail, and how much does adding 3D AlphaFold2 structure help?**

### Key Finding: Two Distinct PLM Failure Modes

Evaluating `ESM-2 35M` (computed locally, verified to `0.000` Spearman discrepancy against ProteinGym across all 20 assays) alongside `ESM-2 650M` separates PLM failures into **two sharply different regimes**:

1. **Capacity-limited failures (rescued by scale):** On `P53_HUMAN` (`0.108 → 0.678`), `CCDB_ECOLI` (`-0.001 → 0.512`), `UBC9_HUMAN` (`0.004 → 0.473`), and `KKA2_KLEPN` (`0.261 → 0.601`), ESM-2 35M collapses near zero while ESM-2 650M surges by **+0.34 to +0.57 Spearman** — flipping from losing badly to MSA conservation to outperforming it.
2. **MSA-starved / out-of-distribution failures (persist even at 650M):** On `GFP_AEQVI` (`Neff/L = 0.06`, `0.076 → 0.052`) and `R1AB_SARS2` (`Neff/L = 1.14`, `-0.026 → 0.105`), scaling up 18× in parameter count still fails to recover signal. Here, **MSA conservation (`0.457`, `0.565`) and AlphaFold2 RSA (`0.400`, `0.534`) rescue the ensemble**.

![ESM-2 35M vs 650M Failure Modes](results/figures/esm_scaling_vs_depth.png)

![Signal Accuracy vs MSA Depth](results/figures/signal_vs_msa_depth.png)

See [`docs/error_analysis.md`](docs/error_analysis.md) for a full breakdown by assay type, protein family, and hard failure cases (`MK01_HUMAN`, `CALM1_HUMAN`).

---

## Benchmark Results (20 Held-Out Proteins)

All evaluation models use **Leave-One-Protein-Out cross-validation grouped by `UniProt_ID`** (preventing same-protein assay leakage) and **within-assay rank normalization** so features and targets share a `[0, 1]` scale. Confidence intervals are 95% percentile bootstraps over the 20 held-out proteins (`n = 1,000` draws).

### Combined Models (Leave-One-Protein-Out CV)

| Model | Mean Spearman ρ (95% CI) | NDCG@10 | Functional P@10 | Random Functional | Top-Decile P@10 | Random Top-Decile |
|---|---:|---:|---:|---:|---:|---:|
| **Ridge Full (650M)** | **0.496** `[0.429, 0.561]` | 0.704 | **89.5%** | 63.7% | 22.0% | 13.5% |
| **Ridge Fallback (650M, no MSA)** | **0.490** `[0.421, 0.557]` | 0.696 | 88.0% | 63.7% | 20.0% | 13.5% |
| **LightGBM Full (35M)** | 0.463 `[0.402, 0.521]` | **0.732** | 89.0% | 63.7% | **24.0%** | 13.5% |
| **Ridge Full (35M)** | 0.462 `[0.397, 0.524]` | 0.700 | 89.0% | 63.7% | 16.0%* | 13.5% |
| **Ridge Fallback (35M, no MSA)** | 0.433 `[0.368, 0.497]` | 0.672 | 87.5% | 63.7% | 19.0% | 13.5% |

*\*Note: Ridge Full (35M) top-decile gain over random is `+2.5%` (95% CI `[-2.0%, +7.1%]`), whereas Ridge Full (650M) (`+8.5%`, CI `[+2.5%, +15.1%]`) and LightGBM Full (35M) (`+10.5%`, CI `[+5.0%, +16.1%]`) achieve statistically positive top-decile enrichment. Functional hits measure tolerance (not damaging the protein), not gain-of-function.*

Full per-assay tables and intervals are published in [`results/tables/loo_cv_results.csv`](results/tables/loo_cv_results.csv), [`results/tables/summary_intervals.csv`](results/tables/summary_intervals.csv), and [`results/tables/esm_scaling_comparison.csv`](results/tables/esm_scaling_comparison.csv).

### Leave-One-Feature-Out Ablation (Ridge)

| Dropped Feature | Ridge Full (35M) Mean ρ | Δ (35M) | Ridge Full (650M) Mean ρ | Δ (650M) |
|---|---:|---:|---:|---:|
| None (full model) | 0.4615 | — | 0.4960 | — |
| **RSA (AlphaFold2 burial)** | 0.3912 | **−0.0703** | 0.4617 | **−0.0343** |
| **ESM-2 masked marginal** | 0.4595 | −0.0020 | 0.4595 | **−0.0366** |
| **Evolutionary log-odds (MSA)** | 0.4460 | −0.0155 | 0.4918 | −0.0042 |
| **BLOSUM62** | 0.4468 | −0.0146 | 0.4909 | −0.0052 |
| **Site entropy** | 0.4605 | −0.0009 | 0.4961 | +0.0001 |

Scaling ESM-2 from 35M to 650M transforms ESM-2 from the smallest ablation contributor (`−0.002`) into the single strongest signal (`−0.037`), working in tandem with structural burial (`RSA`, `−0.034`).

### Held-Out GFP Shortlist Policy Check

Because the interactive app applies additional shortlist filters (`pLDDT ≥ 70`, max 2 mutations per position, top 20 picks), we evaluate that exact policy on held-out measured `GFP_AEQVI_Sarkisyan_2016` (1,084 measured singles; 1,051 passing `pLDDT ≥ 70`; Ridge trained on `CALM1` + `TPMT` only):

- **Functional hits:** **20 / 20 (100.0%)** vs. **91.6% ± 0.14%** across 2,000 identically filtered & capped random permutations.
- **Top-decile hits:** **5 / 20 (25.0%)** vs. **9.7% ± 0.15%** random.
- Provenance-verified digest stored in [`results/tables/gfp_shortlist_check.json`](results/tables/gfp_shortlist_check.json).

---

## Method & Formulas

Every formula maps 1-to-1 to [`src/variantscout/`](src/variantscout/):

| Signal | Module | Definition |
|---|---|---|
| **Evolutionary log-odds** | `msa.py` | $f(i,a) = \frac{\text{count}(i,a) + 0.5}{\sum_{b \in \text{AA}}\text{count}(i,b) + 10}$ (gaps excluded); $\text{evo}(i, w\to m) = \ln\frac{f(i,m)}{f(i,w)}$ |
| **Site entropy** | `msa.py` | $H(i) = -\sum_{a \in \text{AA}} f(i,a)\ln f(i,a)$ (nats; higher = more variable/tolerant) |
| **RSA (burial)** | `structure.py` | Shrake–Rupley ASA divided by theoretical Gly-X-Gly $\text{ASA}_{\max}$ from **Tien et al. (2013)**; pLDDT from AlphaFold B-factor |
| **BLOSUM62** | `scoring.py` | Empirical substitution prior $\text{BLOSUM62}[w, m]$ via Biopython |
| **ESM-2 masked marginal** | `esm.py` | $\ln P(m \mid x_{\setminus i}) - \ln P(w \mid x_{\setminus i})$ with `<cls>` offset and SHA-256 content-addressed `.npz` cache |
| **Rank-normalized Ridge** | `scoring.py` | Features rank-normalized to $[0,1]$ within each protein; portable JSON weights in [`models/ridge_weights.json`](models/ridge_weights.json) (zero `pickle`) |

---

## Interactive Web Application (`app/app.py`)

Launch locally with `streamlit run app/app.py` (works out of the box with zero raw benchmark downloads via [`models/ridge_weights.json`](models/ridge_weights.json)):

- **Dual Structure Input:** Fetch AlphaFold2 structures automatically by UniProt Entry Name or Accession (`P62593`, `BLAT_ECOLX`), or upload any custom single-chain `.pdb` file for engineered/*de novo* proteins.
- **Interactive 3D Viewer (`py3Dmol`):** Toggle Cartoon, Cartoon + Sidechains, and Semi-transparent Surface representations across Candidate/Catalytic Highlights, AlphaFold pLDDT, RSA Burial, and Mean Tolerance color modes.
- **Centered Signal Attribution:** Divergent bar chart of $w_j \cdot (\text{percentile}_j - 0.50)$ showing which features push each candidate above or below the protein median.
- **Full-Landscape Altair Heatmap & CSV Exports:** Hover any substitution across the full $L \times 19$ landscape and export top-20 shortlists or complete tables.
- **Combinatorial Double-Mutant Explorer:** Additive heuristic pairing with active Tier 1/2 filtering, 3D $C_\alpha$–$C_\alpha$ distance computation, and dynamic contact-risk thresholds.
- **Safety & Scientific Guardrails:** Gap-aware $N_{\text{eff}}/L$ depth estimation, `pLDDT ≥ 70` disorder filter, per-position diversity cap, strict 1..L PDB-to-sequence validation, and offline in-sample detection for all 20 training proteins.

![TEM-1 Measured DMS Fitness Landscape](results/figures/tem1_fitness_landscape.png)

---

## Repository Layout

```text
variantScout/
├── .github/workflows/ci.yml      # GitHub Actions: Ruff lint + fast offline pytest (Python 3.11 & 3.12)
├── src/variantscout/             # Installable core library (zero UI dependencies, lazy torch imports)
│   ├── data.py                   # Cohort definitions, offline UniProt registry, numbering checks
│   ├── msa.py                    # Strict ASCII FASTA/A2M streaming parser, evo scores, gap-aware Neff
│   ├── structure.py              # Structure validation, Tien (2013) RSA, pLDDT, C-alpha geometry
│   ├── esm.py                    # Multi-scale ESM-2 (8M–3B), GPU/CPU auto-select, SHA-256 .npz cache
│   ├── scoring.py                # Portable JSON linear models, ranking, centered attribution, combinatorics
│   ├── cache_io.py               # Atomic publishing, SHA-256 digests, isolated benchmark run manifests
│   ├── figures.py                # Publication-grade Matplotlib visualizations
│   └── pipeline.py               # Unified end-to-end benchmark, scaling study, GFP check & weight export
├── app/
│   ├── app.py                    # Slim Streamlit entrypoint (AlphaFold fetch + custom PDB upload)
│   └── components/
│       ├── charts.py             # Altair mutational heatmap, centered attribution, combinatorial scatter
│       └── viewer_3d.py          # py3Dmol 3D structure renderer & inspection tab
├── models/
│   └── ridge_weights.json        # Portable, human-auditable Ridge weights (35M & 650M, Full & Fallback)
├── results/
│   ├── tables/                   # 5 clean CSV tables + SHA-256 verified GFP shortlist JSON
│   └── figures/                  # 4 curated publication-grade PNG figures
├── docs/
│   └── error_analysis.md         # Failure-mode & assay-type breakdown
├── tests/                        # 30 fast offline unit/UI tests (~14s) + integration suite
├── Dockerfile                    # Lean CPU-PyTorch zero-setup container
├── Makefile                      # Cross-platform install, test, lint, pipeline, and app commands
└── pyproject.toml                # Package metadata, pytest config, and Ruff rules
```

---

## Quickstart

### 1. Install & Run Fast Offline Tests (No Data or GPU Needed)

Requires Python 3.11 or 3.12. Offline tests use synthetic fixtures and lazy-import `torch`, finishing in ~15 seconds:

```bash
python -m venv .venv
# PowerShell: .\.venv\Scripts\Activate.ps1
# Bash/macOS: source .venv/bin/activate

python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e .
pytest -v
```

### 2. Launch the Interactive Web App

```bash
streamlit run app/app.py
```

Or run in Docker with zero local dataset setup (lean CPU-PyTorch build with bundled `models/ridge_weights.json`):

```bash
docker build -t variantscout .
docker run --rm -p 8501:8501 variantscout
```

### 3. Reproduce the Full 20-Protein Benchmark from Scratch

Download the ProteinGym substitution benchmark from [proteingym.org](https://proteingym.org) into `data/raw/`:

```text
data/raw/
├── DMS_substitutions.csv
├── dms/DMS_ProteinGym_substitutions/
├── msa/DMS_msa_files/
├── structures/ProteinGym_AF2_structures/
└── zero_shot/
```

Run the isolated benchmark (writes to `results/runs/pipeline-<id>/`) or pass `--publish --recompute` to recompute every feature & ESM-2 35M score from scratch and atomically refresh `results/` and `models/ridge_weights.json`:

```bash
python -m variantscout.pipeline --publish --recompute
pytest -m integration -v
```

---

## Limitations

- **Tolerance vs. gain-of-function:** Most DMS top-decile variants are wild-type-like. Benchmark hits reflect mutational tolerance (retaining function), not guaranteed catalytic enhancement.
- **No explicit epistasis:** Double-mutant scores use an unvalidated additive approximation filtered by 3D $C_\alpha$ distance.
- **Single-chain structures:** AlphaFold2 RSA ignores multimeric interfaces, binding partners, and bound ligands.
- **No wet-lab validation:** All metrics are retrospective on published ProteinGym assays.

---

## References

- Notin et al., *ProteinGym: Large-Scale Benchmarks for Protein Fitness Prediction and Design*, NeurIPS 2023.
- Lin et al., *Evolutionary-scale prediction of atomic-level protein structure with a language model (ESM-2)*, Science 2023.
- Tien et al., *Maximum Allowed Solvent Accessibilities of Residues in Proteins*, PLOS ONE 2013 (MaxASA normalization constants).
- Stiffler, Hekstra, and Ranganathan, *Evolvability as a function of purifying selection in TEM-1 beta-lactamase*, Cell 2015.
