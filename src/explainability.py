import numpy as np
import pandas as pd
from typing import Dict, List
from .config import ESCO_DIR, ARTIFACTS_DIR
import joblib


def load_esco_skill_map() -> Dict[str, List[str]]:
    """
    Builds a mapping:
      occ_uri -> list of skill_name
    Saves it for reuse (artifact).
    """
    skills = pd.read_csv(ESCO_DIR / "skills_en.csv")[["conceptUri", "preferredLabel"]].copy()
    skills.columns = ["skill_uri", "skill_name"]

    rel = pd.read_csv(ESCO_DIR / "occupationSkillRelations_en.csv").copy()
    # Standardise names
    if "occupationUri" in rel.columns:
        rel = rel.rename(columns={"occupationUri": "occ_uri"})
    if "skillUri" in rel.columns:
        rel = rel.rename(columns={"skillUri": "skill_uri"})

    rel = rel[["occ_uri", "skill_uri"]].copy()

    job_skill_map = (
        rel.merge(skills, on="skill_uri", how="left")
        .groupby("occ_uri")["skill_name"]
        .apply(lambda x: list(set(x.dropna())))
        .to_dict()
    )

    joblib.dump(job_skill_map, ARTIFACTS_DIR / "job_skill_map.pkl")
    return job_skill_map


def extract_candidate_skills(resume_text: str, job_skills: List[str]) -> List[str]:
    """
    Simple, explainable extraction: skill is matched if literal phrase occurs in resume_text.
    """
    txt = resume_text.lower()
    return [s for s in job_skills if s and s.lower() in txt]


def explain_top_job_for_candidate(
    candidates: pd.DataFrame,
    esco_jobs: pd.DataFrame,
    sbert_similarity: np.ndarray,
    job_skill_map: Dict[str, List[str]],
    candidate_idx: int,
) -> Dict:
    """
    Returns explainable top-1 recommendation for candidate_idx.
    """
    job_idx = sbert_similarity[candidate_idx].argsort()[-1]
    job = esco_jobs.iloc[job_idx]
    occ_uri = job["occ_uri"]

    job_skills = job_skill_map.get(occ_uri, [])
    resume_text = candidates.iloc[candidate_idx]["resume_text"]

    matched = extract_candidate_skills(resume_text, job_skills)
    missing = list(set(job_skills) - set(matched))

    score = float(sbert_similarity[candidate_idx][job_idx])

    return {
        "candidate_id": candidates.iloc[candidate_idx]["candidate_id"],
        "job_title": job["occ_name"],
        "match_score": round(score, 3),
        "matched_skills": matched[:8],
        "missing_skills": missing[:8],
    }


def skill_coverage_ratio(resume_text: str, job_skills: List[str]) -> float:
    if not job_skills:
        return 0.0
    matched = extract_candidate_skills(resume_text, job_skills)
    return len(matched) / len(job_skills)
def extract_candidate_skills(resume_text, job_skills):
    resume_text = resume_text.lower()
    return [s for s in job_skills if s.lower() in resume_text]

def explain_match(candidate_idx, sim, candidates, jobs, job_skill_map):
    job_idx = sim[candidate_idx].argmax()
    job = jobs.iloc[job_idx]

    job_skills = job_skill_map.get(job["occ_uri"], [])
    cand_text = candidates.iloc[candidate_idx]["resume_text"]

    matched = extract_candidate_skills(cand_text, job_skills)
    missing = list(set(job_skills) - set(matched))

    return {
        "candidate_id": candidates.iloc[candidate_idx]["candidate_id"],
        "job_title": job["occ_name"],
        "match_score": round(float(sim[candidate_idx][job_idx]), 3),
        "matched_skills": matched[:8],
        "missing_skills": missing[:8]
    }
