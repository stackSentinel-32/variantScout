"""Dataset paths, benchmark cohort definitions, and ProteinGym loaders."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = ROOT / "models"
RESULTS_DIR: Path = ROOT / "results"

DMS_DIR: Path = RAW_DIR / "dms" / "DMS_ProteinGym_substitutions"
MSA_DIR: Path = RAW_DIR / "msa" / "DMS_msa_files"
STRUCT_DIR: Path = RAW_DIR / "structures" / "ProteinGym_AF2_structures"
ZERO_SHOT_DIR: Path = RAW_DIR / "zero_shot"

ESM_CACHE_DIR: Path = PROCESSED_DIR / "esm_cache"
ASSAY_CACHE_DIR: Path = PROCESSED_DIR / "assay_features"
APP_CACHE_DIR: Path = PROCESSED_DIR / "app_features"
WEIGHTS_PATH: Path = MODELS_DIR / "ridge_weights.json"

BENCHMARK_COHORT: tuple[str, ...] = (
    # Deep to shallow evolutionary coverage across Activity, Expression, and OrganismalFitness
    "BLAT_ECOLX_Stiffler_2015",
    "DYR_ECOLI_Thompson_2019",
    "KKA2_KLEPN_Melnikov_2014",
    "AMIE_PSEAE_Wrenbeck_2017",
    "PTEN_HUMAN_Mighell_2018",
    "TPMT_HUMAN_Matreyek_2018",
    "R1AB_SARS2_Flynn_2022",
    "TPK1_HUMAN_Weile_2017",
    "RNC_ECOLI_Weeks_2023",
    "OXDA_RHOTO_Vanella_2023_activity",
    "GFP_AEQVI_Sarkisyan_2016",
    "P53_HUMAN_Kotler_2018",
    "MK01_HUMAN_Brenan_2016",
    "UBC9_HUMAN_Weile_2017",
    "ADRB2_HUMAN_Jones_2020",
    "RASH_HUMAN_Bandaru_2017",
    "SUMO1_HUMAN_Weile_2017",
    "CCDB_ECOLI_Tripathi_2016",
    "CALM1_HUMAN_Weile_2017",
    "IF1_ECOLI_Kelsic_2016",
)

# UniProt entry name -> primary UniProt accession for all 20 cohort proteins
COHORT_UNIPROT_ACCESSIONS: dict[str, str] = {
    "BLAT_ECOLX": "P62593",
    "DYR_ECOLI": "P0ABQ4",
    "KKA2_KLEPN": "P00552",
    "AMIE_PSEAE": "P11436",
    "PTEN_HUMAN": "P60484",
    "TPMT_HUMAN": "P51580",
    "R1AB_SARS2": "P0DTD1",
    "TPK1_HUMAN": "Q9H3S4",
    "RNC_ECOLI": "P0A7Y0",
    "OXDA_RHOTO": "P80324",
    "GFP_AEQVI": "P42212",
    "P53_HUMAN": "P04637",
    "MK01_HUMAN": "P28482",
    "UBC9_HUMAN": "P63279",
    "ADRB2_HUMAN": "P07550",
    "RASH_HUMAN": "P01112",
    "SUMO1_HUMAN": "P63165",
    "CCDB_ECOLI": "P62554",
    "CALM1_HUMAN": "P0DP23",
    "IF1_ECOLI": "P69222",
}

TEM1_ALIASES: frozenset[str] = frozenset({"BLAT_ECOLX", "P62593", "TEM-1", "TEM1", "TEM_1"})

TEM1_DEMO_SEQUENCE: str = (
    "MSIQHFRVALIPFFAAFCLPVFAHPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAVLSRVDAGQEQLGRRIHY"
    "SQNDLVEYSPVTEKHLTDGMTVRELCSAAITMSDNTAANLLLTTIGGPKELTAFLHNMGDHVTRLDRWEPELNEAIPNDERDTTMPAAMATTLRK"
    "LLTGELLTLASRQQLIDWMEADKVAGPLLRSALPAGWFIADKSGAGERGSRGIIAALGPDGKPSRIVVIYTTGSQATMDERNRQIAEIGASLIKHW"
)

TEM1_DEMO_MSA: Path = MSA_DIR / "BLAT_ECOLX_full_11-26-2021_b02.a2m"


def get_training_cohort_identifiers() -> frozenset[str]:
    """Return uppercase UniProt entry names, primary accessions, and assay IDs in the training cohort.

    Works offline without requiring raw ProteinGym CSV files (safe for Docker and cloud deploys).
    """
    ids: set[str] = set(TEM1_ALIASES)
    for entry, acc in COHORT_UNIPROT_ACCESSIONS.items():
        ids.add(entry.upper())
        ids.add(acc.upper())
    for dms_id in BENCHMARK_COHORT:
        ids.add(dms_id.upper())
    return frozenset(ids)


def load_reference(raw_dir: Path | None = None) -> pd.DataFrame:
    """Load ProteinGym DMS_substitutions.csv metadata indexed by DMS_id."""
    base = Path(raw_dir) if raw_dir is not None else RAW_DIR
    ref_path = base / "DMS_substitutions.csv"
    if not ref_path.is_file():
        raise FileNotFoundError(f"ProteinGym reference metadata not found: {ref_path}")
    return pd.read_csv(ref_path).set_index("DMS_id", drop=False)


def load_assay(dms_id: str, ref: pd.DataFrame, dms_dir: Path | None = None) -> pd.DataFrame:
    """Load measured single-substitution rows for a ProteinGym assay."""
    row = ref.loc[dms_id]
    base = Path(dms_dir) if dms_dir is not None else DMS_DIR
    df = pd.read_csv(base / row.DMS_filename)
    df = df[~df["mutant"].str.contains(":", regex=False)].copy()
    df["wt"] = df["mutant"].str[0]
    df["pos"] = df["mutant"].str[1:-1].astype(int)
    df["mt"] = df["mutant"].str[-1]
    return df.reset_index(drop=True)


def check_numbering(row: pd.Series, df: pd.DataFrame, msa_query: str) -> None:
    """Validate that DMS wild-type residues and MSA query align unambiguously with target_seq."""
    seq = str(row.target_seq)
    if (df["pos"] < 1).any() or (df["pos"] > len(seq)).any():
        raise ValueError("Mutation position falls outside target sequence bounds.")
    mismatches = sum(seq[p - 1] != a for p, a in zip(df["pos"], df["wt"]))
    if mismatches != 0:
        raise ValueError(f"{mismatches} mutations do not match the target sequence.")
    start, end = int(row.MSA_start), int(row.MSA_end)
    if msa_query != seq[start - 1 : end]:
        raise ValueError("MSA query does not match target sequence over [MSA_start, MSA_end].")
    if not df["pos"].between(start, end).all():
        raise ValueError("One or more mutations fall outside [MSA_start, MSA_end].")
