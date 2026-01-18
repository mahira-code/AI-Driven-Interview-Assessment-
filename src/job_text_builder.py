import pandas as pd
from typing import List
from .config import PROCESSED_DIR
from .data_processing import load_esco_raw, clean_esco_tables


def build_esco_jobs_text(top_n_skills: int = 12, limit_occ: int | None = None) -> pd.DataFrame:
    """
    Builds ML-ready ESCO job text dataset:
      occ_uri, occ_name, job_text, nskills_used
    """
    skills_raw, occ_raw, rel_raw = load_esco_raw()
    skills, occ, rel = clean_esco_tables(skills_raw, occ_raw, rel_raw)

    # Join relation -> skill_name for building job text
    rel_skill = rel.merge(skills[["skill_uri", "skill_name"]], on="skill_uri", how="left")

    occ_uris = occ["occ_uri"].unique().tolist()
    if limit_occ is not None:
        occ_uris = occ_uris[:limit_occ]

    rows: List[dict] = []

    for occ_uri in occ_uris:
        occ_row = occ[occ["occ_uri"] == occ_uri]
        if occ_row.empty:
            continue

        occ_name = occ_row["occ_name"].values[0]
        occ_desc = occ_row["occ_desc"].values[0] if "occ_desc" in occ_row else ""

        skill_names = (
            rel_skill[rel_skill["occ_uri"] == occ_uri]["skill_name"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        skill_names = skill_names[:top_n_skills]
        job_text = f"{occ_name}. {str(occ_desc)[:250]} Skills include: " + ", ".join(skill_names)

        rows.append(
            {
                "occ_uri": occ_uri,
                "occ_name": occ_name,
                "job_text": job_text,
                "nskills_used": len(skill_names),
            }
        )

    esco_jobs = pd.DataFrame(rows)
    return esco_jobs


def save_esco_jobs_text(esco_jobs: pd.DataFrame, filename: str = "esco_jobs_text.csv") -> None:
    """
    Saves processed ESCO jobs dataset.
    """
    out_path = PROCESSED_DIR / filename
    esco_jobs.to_csv(out_path, index=False)
