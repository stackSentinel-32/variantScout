# Error & Failure-Mode Analysis

This note dissects **where VariantScout succeeds and where it fails** across the 20 held-out ProteinGym proteins, using the freshly published outputs in [`results/tables/per_protein_signals.csv`](../results/tables/per_protein_signals.csv) and [`results/tables/loo_cv_results.csv`](../results/tables/loo_cv_results.csv).

---

## 1. Separating Two Distinct PLM Failure Modes

A common misconception is that protein language models fail *purely* when MSA depth is shallow. Comparing `ESM-2 35M` against `ESM-2 650M` across our 20-protein cohort reveals two distinct mechanisms:

| Regime | Representative Proteins | MSA Neff/L | MSA Evo ρ | AlphaFold RSA ρ | ESM-2 35M ρ | ESM-2 650M ρ | Diagnosis |
|---|---|---:|---:|---:|---:|---:|---|
| **Capacity-limited collapse** | `P53_HUMAN` | 0.37 | 0.579 | 0.434 | 0.108 | **0.678** | 35M underfits fold constraints; 650M gains **+0.570** and beats MSA |
| **Capacity-limited collapse** | `CCDB_ECOLI` | 168.82 | 0.452 | 0.287 | −0.001 | **0.512** | Deep MSA, yet 35M fails completely; 650M gains **+0.513** |
| **Capacity-limited collapse** | `UBC9_HUMAN` | 55.33 | 0.375 | 0.307 | 0.004 | **0.473** | Mid-depth MSA; 35M fails completely; 650M gains **+0.469** |
| **Capacity-limited collapse** | `KKA2_KLEPN` | 298.65 | 0.275 | 0.532 | 0.261 | **0.601** | Deep MSA; 650M gains **+0.341** and beats both MSA and RSA |
| **MSA-starved / OOD failure** | `GFP_AEQVI` | 0.06 | **0.457** | 0.400 | 0.076 | 0.052 | Almost no homologs in UniRef50; scaling 18× does **not** help |
| **MSA-starved / OOD failure** | `R1AB_SARS2` | 1.14 | **0.565** | 0.534 | −0.026 | 0.105 | Viral polyprotein sparse in pretraining corpus; MSA + RSA carry the model |

**Practical consequence for ensemble design:** Even with ESM-2 650M, combining `ESM-2 + AlphaFold2 RSA + MSA Evo` raises mean Spearman from `0.452` (standalone 650M) to **`0.496`** because structural burial (`RSA`) and explicit alignments (`Evo`) remain informative precisely on out-of-distribution proteins like `GFP` and `R1AB`.

---

## 2. Where Every Single Signal Struggles (Hardest Proteins)

Three proteins consistently produce the lowest Spearman correlations across **all** models (including `EVE` and `GEMME`):

| Assay | Type | Ridge 35M ρ | Ridge 650M ρ | RSA ρ | Evo ρ | ESM-2 650M ρ | Why It Is Hard |
|---|---|---:|---:|---:|---:|---:|---|
| `MK01_HUMAN_Brenan_2016` | OrganismalFitness | 0.181 | 0.185 | 0.175 | 0.188 | 0.178 | **Gain-of-function / drug-resistance screen** (ERK2 kinase in BRAF-mutant melanoma cells); BLOSUM62 is slightly *negative* (`−0.060`) because activating/resistance mutations violate conservation |
| `CALM1_HUMAN_Weile_2017` | OrganismalFitness | 0.175 | 0.192 | 0.075 | 0.169 | 0.212 | **Multi-partner binding hub** (calmodulin interacts with >100 target peptides & Ca²⁺); single-chain monomeric RSA (`0.075`) misses protein–protein interaction interfaces completely |
| `TPK1_HUMAN_Weile_2017` | OrganismalFitness | 0.254 | 0.314 | 0.126 | 0.221 | 0.339 | **Homodimeric enzyme** (thiamine pyrophosphokinase); monomer RSA misses the dimer interface and active-site cleft formed across chains |

These three failures directly explain our stated limitations: monomeric AlphaFold RSA cannot see oligomeric or ligand interfaces (`CALM1`, `TPK1`), and evolutionary tolerance models struggle on positive-selection / gain-of-function screens (`MK01`).

---

## 3. Performance by Assay Type

Averaging per-protein metrics by ProteinGym's `coarse_selection_type` across the 20-protein cohort:

| Assay Type | Proteins | Mean RSA ρ | Mean Evo ρ | Mean ESM-2 35M ρ | Mean ESM-2 650M ρ | Ridge Full (35M) ρ | Ridge Full (650M) ρ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Expression** (`TPMT`) | 1 | 0.443 | 0.406 | 0.433 | 0.539 | 0.551 | **0.588** |
| **Activity** (`AMIE`, `PTEN`, `RNC`, `OXDA`, `GFP`, `ADRB2`, `RASH`) | 7 | 0.381 | 0.371 | 0.375 | 0.441 | 0.493 | **0.512** |
| **OrganismalFitness** (`BLAT`, `DYR`, `KKA2`, `R1AB`, `TPK1`, `P53`, `MK01`, `UBC9`, `SUMO1`, `CCDB`, `CALM1`, `IF1`) | 12 | 0.330 | 0.363 | 0.235 | 0.451 | 0.435 | **0.479** |

- **Stability / abundance (`Expression`)** correlates tightly with monomer burial (`RSA`), making linear combinations with ESM-2 especially strong.
- **OrganismalFitness** exhibits the largest jump when scaling ESM-2 from 35M (`0.235`) to 650M (`0.451`), driven by `P53`, `CCDB`, `UBC9`, `KKA2`, and `BLAT`.

---

## 4. Ridge vs. LightGBM: Linear Generalization vs. Top-Decile Sharpness

- **Mean Spearman:** `Ridge Full (35M)` (`0.4615`) and `LightGBM Full (35M)` (`0.4632`) are virtually indistinguishable across 20 held-out proteins, confirming that with 5 rank-normalized signals, linear weights resist overfitting cleanly.
- **Top-Decile P@10:** `LightGBM Full (35M)` reaches **24.0%** (`+10.5%` over random) vs. `Ridge Full (35M)` at **16.0%** (`+2.5%`), because trees capture nonlinear interactions (e.g., strongly penalizing buried low-RSA mutations even when BLOSUM62 is favorable). Upgrading Ridge to `ESM-2 650M` closes most of that gap (**22.0%**, `+8.5%` over random) while retaining exact per-signal linear interpretability.
