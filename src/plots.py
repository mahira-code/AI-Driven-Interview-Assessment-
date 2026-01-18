import matplotlib
matplotlib.use("Agg")  # non-GUI backend

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path


# ======================================================
# CHAPTER 3 PLOTS
# ======================================================

def plot_missing_values(df, title, out_path):
    missing = df.isna().mean() * 100
    plt.figure(figsize=(10, 5))
    plt.bar(missing.index.astype(str), missing.values)
    plt.xticks(rotation=75, ha="right")
    plt.ylabel("Percentage Missing (%)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_skill_distribution(skills_per_occ, out_path):
    plt.figure()
    plt.hist(skills_per_occ, bins=30)
    plt.xlabel("Number of skills per occupation")
    plt.ylabel("Number of occupations")
    plt.title("Distribution of Number of Skills per ESCO Occupation")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_top15_occupations(skill_counts, out_path):
    plt.figure(figsize=(8, 6))
    skill_counts.sort_values().plot(kind="barh")
    plt.xlabel("Number of associated skills")
    plt.title("Top 15 ESCO Occupations by Skill Count")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_match_rate(rate, out_path):
    plt.figure()
    plt.bar(["Exact Title Match"], [rate])
    plt.ylabel("Match Rate (%)")
    plt.ylim(0, 100)
    plt.title("ESCO ↔ O*NET Exact Title Match Rate")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_job_text_skill_count(df, out_path):
    plt.figure()
    plt.hist(df["nskills_used"], bins=15)
    plt.xlabel("Number of skills included")
    plt.ylabel("Number of job profiles")
    plt.title("Number of Skills Included in Constructed Job Texts")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_resume_length(candidates, out_path):
    plt.figure()
    plt.hist(candidates["resume_text"].str.len(), bins=30)
    plt.xlabel("Resume text length (characters)")
    plt.ylabel("Number of candidates")
    plt.title("Distribution of Generated Candidate Resume Lengths")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# ======================================================
# CHAPTER 4 PLOTS
# ======================================================

def plot_similarity_distribution(sim, title, out_path):
    plt.figure()
    plt.hist(sim.flatten(), bins=40)
    plt.xlabel("Cosine similarity score")
    plt.ylabel("Frequency")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_mean_similarity(mean_vals, title, out_path):
    plt.figure()
    plt.hist(mean_vals, bins=30)
    plt.xlabel("Mean similarity score")
    plt.ylabel("Number of candidates")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_tfidf_vs_sbert(mean_tfidf, mean_sbert, out_path):
    plt.figure()
    plt.boxplot(
        [mean_tfidf, mean_sbert],
        tick_labels=["TF-IDF", "SBERT"]
    )
    plt.ylabel("Mean similarity score")
    plt.title("Baseline vs Semantic Matching Comparison")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_overlap(overlap, out_path):
    plt.figure()
    plt.hist(overlap, bins=6)
    plt.xlabel("Top-5 overlap count")
    plt.ylabel("Number of candidates")
    plt.title("Top-5 Match Overlap – TF-IDF vs SBERT")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_skill_coverage(coverage, out_path):
    plt.figure()
    plt.hist(coverage, bins=20)
    plt.xlabel("Skill coverage ratio")
    plt.ylabel("Number of candidates")
    plt.title("Skill Coverage Ratio for SBERT-Recommended Jobs")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def plot_sample_candidate_comparison(
    mean_tfidf,
    mean_sbert,
    out_path,
    n_samples: int = 10
):
    """
    Figure 4.5: Bar chart comparing TF-IDF vs SBERT
    similarity scores for sample candidates.
    """
    idx = np.arange(min(n_samples, len(mean_tfidf)))

    plt.figure(figsize=(10, 5))
    plt.bar(idx - 0.2, mean_tfidf[idx], width=0.4, label="TF-IDF")
    plt.bar(idx + 0.2, mean_sbert[idx], width=0.4, label="SBERT")

    plt.xlabel("Sample Candidate Index")
    plt.ylabel("Mean Similarity Score")
    plt.title("Similarity Comparison for Sample Candidates")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_skill_coverage_ratio(coverage, out_path):
    """
    Figure 4.7: Histogram of skill coverage ratio
    for SBERT-recommended jobs.
    """
    plt.figure()
    plt.hist(coverage, bins=20)
    plt.xlabel("Skill Coverage Ratio")
    plt.ylabel("Number of Candidates")
    plt.title("Skill Coverage Ratio for SBERT-Recommended Jobs")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
