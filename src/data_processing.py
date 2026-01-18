import pandas as pd
from typing import Tuple, Dict
from .config import ESCO_DIR, ONET_DIR


def load_esco_raw() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads raw ESCO CSV files.
    Returns: (skills_df, occupations_df, occupation_skill_rel_df)
    """
    skills = pd.read_csv(ESCO_DIR / "skills_en.csv")
    occ = pd.read_csv(ESCO_DIR / "occupations_en.csv")
    rel = pd.read_csv(ESCO_DIR / "occupationSkillRelations_en.csv")
    return skills, occ, rel


def clean_esco_tables(
    skills: pd.DataFrame, occ: pd.DataFrame, rel: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Produces cleaned ESCO tables used throughout the dissertation.
    - skills_clean: skill_uri, skill_name, skill_desc
    - occ_clean: occ_uri, occ_name, occ_desc
    - rel_clean: occ_uri, skill_uri
    """
    # Skills
    skills_clean = skills[["conceptUri", "preferredLabel", "description"]].copy()
    skills_clean.rename(
        columns={
            "conceptUri": "skill_uri",
            "preferredLabel": "skill_name",
            "description": "skill_desc",
        },
        inplace=True,
    )

    # Occupations
    occ_clean = occ[["conceptUri", "preferredLabel", "description"]].copy()
    occ_clean.rename(
        columns={
            "conceptUri": "occ_uri",
            "preferredLabel": "occ_name",
            "description": "occ_desc",
        },
        inplace=True,
    )

    # Relations (ESCO naming can differ by file versions)
    col_map = {}
    if "occupationUri" in rel.columns:
        col_map["occupationUri"] = "occ_uri"
    if "skillUri" in rel.columns:
        col_map["skillUri"] = "skill_uri"

    rel_clean = rel.rename(columns=col_map).copy()
    # Keep only what we need
    needed = ["occ_uri", "skill_uri"]
    missing = [c for c in needed if c not in rel_clean.columns]
    if missing:
        raise KeyError(f"ESCO relation missing columns: {missing}. Found: {rel.columns.tolist()}")

    rel_clean = rel_clean[needed].copy()

    return skills_clean, occ_clean, rel_clean


def load_onet_raw() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads O*NET Excel files (as you downloaded).
    Returns: (occupation_data, skills, task_statements)
    """
    occ = pd.read_excel(ONET_DIR / "Occupation Data.xlsx")
    skills = pd.read_excel(ONET_DIR / "Skills.xlsx")
    tasks = pd.read_excel(ONET_DIR / "Task Statements.xlsx")
    return occ, skills, tasks


def onet_missing_summary(onet_occ: pd.DataFrame) -> pd.Series:
    """
    Returns % missing per column. Good for printing in notebook.
    """
    return onet_occ.isna().mean() * 100
