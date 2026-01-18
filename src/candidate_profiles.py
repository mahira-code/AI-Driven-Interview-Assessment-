import pandas as pd
from typing import List
from .config import SO_DIR, PROCESSED_DIR


# ======================================================
# LOAD STACK OVERFLOW SURVEY
# ======================================================

def load_stackoverflow_survey() -> pd.DataFrame:
    """
    Loads Stack Overflow Developer Survey (public results).

    Returns
    -------
    pd.DataFrame
        Raw survey data
    """
    return pd.read_csv(SO_DIR / "survey_results_public.csv", low_memory=False)


# ======================================================
# RESUME TEXT CONSTRUCTION
# ======================================================

def build_resume_text(row: pd.Series) -> str:
    """
    Converts a Stack Overflow survey response into a
    resume-like textual representation.

    Handles column name variations across survey years.
    """
    parts: List[str] = []

    def add(label: str, col: str):
        if col in row and pd.notna(row[col]):
            parts.append(f"{label}: {row[col]}")

    # Core professional information
    add("Role", "DevType")
    add("Languages", "LanguageHaveWorkedWith")
    add("Databases", "DatabaseHaveWorkedWith")
    add("Platforms", "PlatformHaveWorkedWith")

    # Tool column name changed across years
    add("Tools", "ToolsTechHaveWorkedWith")
    add("Tools", "ToolsHaveWorkedWith")  # backward compatibility

    # Experience handling
    if "YearsCodingProfessionally" in row and pd.notna(row["YearsCodingProfessionally"]):
        parts.append(f"Professional experience: {row['YearsCodingProfessionally']} years")
    elif "YearsCode" in row and pd.notna(row["YearsCode"]):
        parts.append(f"Coding experience: {row['YearsCode']} years")

    return ". ".join(parts)


# ======================================================
# DATASET CONSTRUCTION
# ======================================================

def build_candidate_dataset(
    sample_n: int = 300,
    min_len: int = 80,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Builds candidate dataset with:
    - candidate_id
    - resume_text

    Used in Chapter 3 (data understanding)
    and Chapter 4 (model evaluation).
    """
    so = load_stackoverflow_survey()

    # Select only relevant columns if present
    wanted_cols = [
        "DevType",
        "LanguageHaveWorkedWith",
        "DatabaseHaveWorkedWith",
        "PlatformHaveWorkedWith",
        "ToolsTechHaveWorkedWith",
        "ToolsHaveWorkedWith",
        "YearsCode",
        "YearsCodingProfessionally",
    ]

    available_cols = [c for c in wanted_cols if c in so.columns]
    so_sel = so[available_cols].copy()

    # Build resume text
    so_sel["resume_text"] = so_sel.apply(build_resume_text, axis=1)

    # Remove empty / very short resumes
    so_clean = so_sel[
        so_sel["resume_text"].notna() &
        (so_sel["resume_text"].str.len() >= min_len)
    ].copy()

    # Safety check (important for reproducibility)
    if len(so_clean) < sample_n:
        sample_n = len(so_clean)

    # Sample candidates
    candidates = (
        so_clean
        .sample(n=sample_n, random_state=random_state)
        .reset_index(drop=True)
    )

    candidates["candidate_id"] = [f"C{i}" for i in range(len(candidates))]

    return candidates[["candidate_id", "resume_text"]]


# ======================================================
# SAVE DATASET
# ======================================================

def save_candidate_dataset(
    df: pd.DataFrame,
    filename: str = "candidate_resumes_stackoverflow.csv"
) -> None:
    """
    Saves processed candidate dataset to disk.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / filename
    df.to_csv(out_path, index=False)
