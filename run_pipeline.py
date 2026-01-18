import matplotlib
matplotlib.use("Agg")  # IMPORTANT: non-GUI backend

import numpy as np
import pandas as pd

from src.config import (
    FIG_CH3,
    FIG_CH4,
    DATA_PROCESSED
)

from src.candidate_profiles import build_candidate_dataset, save_candidate_dataset
from src.job_text_builder import build_esco_jobs_text
from src.data_processing import load_esco_raw, clean_esco_tables, load_onet_raw
from src.tfidf_model import compute_tfidf_similarity
from src.sbert_model import compute_sbert_similarity
from src.evaluation import mean_similarity_per_candidate, top_k_overlap
from src import plots

from src.explainability import extract_candidate_skills
from src.data_processing import load_esco_raw, clean_esco_tables

# ======================================================
# STEP 1: DATA PREPARATION
# ======================================================

print("STEP 1: Preparing data...")

# Candidates
candidates = build_candidate_dataset()
save_candidate_dataset(candidates)

# ESCO jobs
esco_jobs = build_esco_jobs_text()

# Load ESCO raw for Chapter 3 plots
esco_skills_raw, esco_occ_raw, esco_rel_raw = load_esco_raw()
esco_skills, esco_occ, esco_rel = clean_esco_tables(
    esco_skills_raw, esco_occ_raw, esco_rel_raw
)

# Load O*NET
onet_occ, onet_skills, onet_tasks = load_onet_raw()


# ======================================================
# STEP 2: TF-IDF MODEL
# ======================================================

print("STEP 2: TF-IDF")

cand_texts = candidates["resume_text"].astype(str).tolist()
job_texts = esco_jobs["job_text"].astype(str).tolist()

tfidf_sim = compute_tfidf_similarity(cand_texts, job_texts)


# ======================================================
# STEP 3: SBERT MODEL
# ======================================================

print("STEP 3: SBERT")

sbert_sim = compute_sbert_similarity(cand_texts, job_texts)


# ======================================================
# STEP 4: CHAPTER 3 PLOTS (DATA UNDERSTANDING)
# ======================================================

print("STEP 4: Saving Chapter 3 figures...")

# Fig 3.1 – ESCO occupations missing values
plots.plot_missing_values(
    esco_occ_raw,
    "ESCO Occupations – Percentage of Missing Values by Column",
    FIG_CH3 / "fig_3_1_esco_occ_missing.png"
)

# Fig 3.2 – ESCO skills missing values
plots.plot_missing_values(
    esco_skills_raw,
    "ESCO Skills – Percentage of Missing Values by Column",
    FIG_CH3 / "fig_3_2_esco_skills_missing.png"
)

# Fig 3.3 – O*NET occupations missing values
plots.plot_missing_values(
    onet_occ,
    "O*NET Occupations – Percentage of Missing Values by Column",
    FIG_CH3 / "fig_3_3_onet_occ_missing.png"
)

# Fig 3.4 – Distribution of skills per occupation
skills_per_occ = (
    esco_rel
    .groupby("occ_uri")["skill_uri"]
    .nunique()
)
plots.plot_skill_distribution(
    skills_per_occ,
    FIG_CH3 / "fig_3_4_skill_dist_per_occ.png"
)

# Fig 3.5 – Top 15 skill-rich occupations
top15 = (
    skills_per_occ
    .rename(index=esco_occ.set_index("occ_uri")["occ_name"])
    .sort_values(ascending=False)
    .head(15)
)
plots.plot_top15_occupations(
    top15,
    FIG_CH3 / "fig_3_5_top15_skill_rich_occ.png"
)

# Fig 3.6 – ESCO ↔ O*NET exact title match rate
esco_occ["occ_name_l"] = esco_occ["occ_name"].str.lower().str.strip()
onet_occ["title_l"] = onet_occ["Title"].astype(str).str.lower().str.strip()
exact_matches = esco_occ.merge(
    onet_occ,
    left_on="occ_name_l",
    right_on="title_l",
    how="inner"
)
match_rate = (len(exact_matches) / len(esco_occ)) * 100
plots.plot_match_rate(
    match_rate,
    FIG_CH3 / "fig_3_6_esco_onet_match_rate.png"
)

# Fig 3.7 – Job text skill count
plots.plot_job_text_skill_count(
    esco_jobs,
    FIG_CH3 / "fig_3_7_job_text_skill_count.png"
)

# Fig 3.8 – Resume length distribution
plots.plot_resume_length(
    candidates,
    FIG_CH3 / "fig_3_8_resume_length_dist.png"
)


# ======================================================
# STEP 5: CHAPTER 4 PLOTS (MODELS & EVALUATION)
# ======================================================

print("STEP 5: Saving Chapter 4 figures...")

# Fig 4.1 – TF-IDF similarity distribution
plots.plot_similarity_distribution(
    tfidf_sim,
    "TF-IDF Similarity Score Distribution",
    FIG_CH4 / "fig_4_1_tfidf_similarity_dist.png"
)

# Fig 4.2 – Mean TF-IDF per candidate
mean_tfidf = mean_similarity_per_candidate(tfidf_sim)
plots.plot_mean_similarity(
    mean_tfidf,
    "Average TF-IDF Similarity per Candidate",
    FIG_CH4 / "fig_4_2_mean_tfidf_per_candidate.png"
)

# Fig 4.3 – SBERT similarity distribution
plots.plot_similarity_distribution(
    sbert_sim,
    "SBERT Semantic Similarity Score Distribution",
    FIG_CH4 / "fig_4_3_sbert_similarity_dist.png"
)

# Fig 4.4 – TF-IDF vs SBERT boxplot
mean_sbert = mean_similarity_per_candidate(sbert_sim)
plots.plot_tfidf_vs_sbert(
    mean_tfidf,
    mean_sbert,
    FIG_CH4 / "fig_4_4_tfidf_vs_sbert_boxplot.png"
)

# Fig 4.6 – Top-5 overlap
overlap = top_k_overlap(tfidf_sim, sbert_sim)
plots.plot_overlap(
    overlap,
    FIG_CH4 / "fig_4_6_top5_overlap.png"
)
# Fig 4.5 – Sample candidate comparison
plots.plot_sample_candidate_comparison(
    mean_tfidf,
    mean_sbert,
    FIG_CH4 / "fig_4_5_sample_candidate_comparison.png",
    n_samples=10
)
# ======================================================
# FIGURE 4.7 – SKILL COVERAGE RATIO
# ======================================================

# Build job → skill mapping
esco_skills_raw, esco_occ_raw, esco_rel_raw = load_esco_raw()
esco_skills, esco_occ, esco_rel = clean_esco_tables(
    esco_skills_raw, esco_occ_raw, esco_rel_raw
)

job_skill_map = (
    esco_rel
    .merge(esco_skills, on="skill_uri", how="left")
    .groupby("occ_uri")["skill_name"]
    .apply(lambda x: list(set(x.dropna())))
    .to_dict()
)

coverage = []

for i in range(len(candidates)):
    job_idx = sbert_sim[i].argmax()
    job = esco_jobs.iloc[job_idx]
    job_skills = job_skill_map.get(job["occ_uri"], [])

    if not job_skills:
        continue

    matched = extract_candidate_skills(
        candidates.iloc[i]["resume_text"],
        job_skills
    )

    coverage.append(len(matched) / len(job_skills))

plots.plot_skill_coverage_ratio(
    coverage,
    FIG_CH4 / "fig_4_7_skill_coverage_ratio.png"
)

print("PIPELINE COMPLETE")
