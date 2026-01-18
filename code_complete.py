# 01_data_understanding.ipynb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path("../data/raw")   # go up from notebooks/
ESCO_DIR = BASE / "ESCO_v1.2.1"
ONET_DIR = BASE / "onet"

print("ESCO DIR:", ESCO_DIR.resolve())
print("ONET DIR:", ONET_DIR.resolve())

plt.rcParams["figure.figsize"] = (10, 5)
# ESCO
esco_skills = pd.read_csv(ESCO_DIR / "skills_en.csv")
esco_occ = pd.read_csv(ESCO_DIR / "occupations_en.csv")
esco_occ_skill = pd.read_csv(ESCO_DIR / "occupationSkillRelations_en.csv")

# O*NET (excel)
onet_occ = pd.read_excel(ONET_DIR / "Occupation Data.xlsx")
onet_skills = pd.read_excel(ONET_DIR / "Skills.xlsx")
onet_tasks = pd.read_excel(ONET_DIR / "Task Statements.xlsx")

print(esco_skills.shape, esco_occ.shape, esco_occ_skill.shape)
print(onet_occ.shape, onet_skills.shape, onet_tasks.shape)
def missing_bar(df, title, top_n=15):
    missing = df.isna().mean().sort_values(ascending=False).head(top_n) * 100
    plt.figure()
    plt.bar(missing.index.astype(str), missing.values)
    plt.xticks(rotation=75, ha="right")
    plt.ylabel("% Missing")
    plt.title(title)
    plt.show()

missing_bar(esco_skills, "ESCO Skills: Top Missing Columns (%)")
missing_bar(esco_occ, "ESCO Occupations: Top Missing Columns (%)")
# missing_bar(onet_occ, "O*NET Occupations: Top Missing Columns (%)")
onet_occ.isna().mean()
print("ESCO skills duplicates:", esco_skills.duplicated().sum())
print("ESCO occupations duplicates:", esco_occ.duplicated().sum())
print("O*NET occupations duplicates:", onet_occ.duplicated().sum())
esco_skills_clean = esco_skills[["conceptUri", "preferredLabel", "description"]].copy()
esco_occ_clean = esco_occ[["conceptUri", "preferredLabel", "description"]].copy()

esco_skills_clean.rename(columns={"conceptUri":"skill_uri",
                                 "preferredLabel":"skill_name",
                                 "description":"skill_desc"}, inplace=True)

esco_occ_clean.rename(columns={"conceptUri":"occ_uri",
                               "preferredLabel":"occ_name",
                               "description":"occ_desc"}, inplace=True)

esco_skills_clean.head()
# Join relations with occupation names
occ_skill_counts = (
    esco_occ_skill.merge(esco_occ_clean, left_on="occupationUri", right_on="occ_uri", how="inner")
    .groupby("occ_name")["skillUri"]
    .nunique()
    .sort_values(ascending=False)
    .head(15)
)

plt.figure()
plt.bar(occ_skill_counts.index, occ_skill_counts.values)
plt.xticks(rotation=75, ha="right")
plt.ylabel("Unique skills linked")
plt.title("Top 15 ESCO Occupations by Number of Linked Skills")
plt.show()
# Reload ESCO relations CLEAN
esco_rel = pd.read_csv("../data/raw/ESCO_v1.2.1/occupationSkillRelations_en.csv")

print("Before rename:", esco_rel.columns.tolist())

# # Rename explicitly
# esco_rel = esco_rel.rename(columns={
#     "occupationUri": "occ_uri",
#     "skillUri": "skill_uri"
# })

# print("After rename:", esco_rel.columns.tolist())
# Count unique skills per occupation
skills_per_occ = (
    esco_rel.groupby("occupationUri")["skillUri"]
    .nunique()
    .sort_values(ascending=False)
)

# Map occupation URI → name
occ_name_map = esco_occ_clean.set_index("occ_uri")["occ_name"]

top_occ = skills_per_occ.head(15)
top_occ_named = top_occ.rename(index=occ_name_map)

plt.figure(figsize=(10,6))
plt.barh(top_occ_named.index, top_occ_named.values)
plt.xlabel("Number of skills")
plt.title("Top 15 ESCO Occupations by Skill Count")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
# Join relations -> skill names
esco_rel = esco_occ_skill.merge(
    esco_skills_clean, left_on="skillUri", right_on="skill_uri", how="left"
)

# Build an ESCO job text table: occ_uri, occ_name, job_text
def build_esco_job_text(occ_uri, top_n=12):
    occ_row = esco_occ_clean[esco_occ_clean["occ_uri"] == occ_uri]
    if occ_row.empty:
        return None

    occ_name = occ_row["occ_name"].values[0]
    occ_desc = occ_row["occ_desc"].values[0] if "occ_desc" in occ_row else ""

    skill_names = (
        esco_rel[esco_rel["occupationUri"] == occ_uri]["skill_name"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    skill_names = skill_names[:top_n]
    job_text = f"{occ_name}. {str(occ_desc)[:250]} Skills include: " + ", ".join(skill_names)
    return occ_name, job_text, len(skill_names)

# Create for a sample of occupations (or all if you want)
unique_occ = esco_occ_clean["occ_uri"].unique()
rows = []

for occ_uri in unique_occ[:500]:  # start with 500 for speed; can expand later
    out = build_esco_job_text(occ_uri)
    if out:
        occ_name, job_text, nskills = out
        rows.append({"occ_uri": occ_uri, "occ_name": occ_name, "job_text": job_text, "nskills_used": nskills})

esco_jobs_text = pd.DataFrame(rows)
esco_jobs_text.head()
plt.figure()
plt.hist(esco_jobs_text["nskills_used"], bins=15)
plt.xlabel("No. of skills included in job_text")
plt.ylabel("Number of occupations")
plt.title("Job Text Construction: Skills Included per Occupation")
plt.show()
# Checking columns first
onet_occ.columns
group_col = None
for c in onet_occ.columns:
    if "group" in c.lower():
        group_col = c
        break

if group_col:
    counts = onet_occ[group_col].value_counts().head(15)
    plt.figure()
    plt.bar(counts.index.astype(str), counts.values)
    plt.xticks(rotation=75, ha="right")
    plt.ylabel("Count")
    plt.title(f"O*NET: Top {len(counts)} Groups by Occupations")
    plt.show()
else:
    print("No group column found; we will use titles & codes instead.")
esco_occ_clean["occ_name_l"] = esco_occ_clean["occ_name"].str.lower().str.strip()
onet_occ["Title_l"] = onet_occ["Title"].astype(str).str.lower().str.strip()

# Exact title matches (simple baseline crosswalk)
exact_matches = esco_occ_clean.merge(onet_occ, left_on="occ_name_l", right_on="Title_l", how="inner")
print("Exact title matches:", exact_matches.shape[0])
total_esco = esco_occ_clean.shape[0]
match_rate = (exact_matches.shape[0] / total_esco) * 100

plt.figure()
plt.bar(["Exact title match"], [match_rate])
plt.ylabel("Match rate (%)")
plt.title("ESCO ↔ O*NET: Exact Title Match Rate (Baseline)")
plt.ylim(0, 100)
plt.show()
print("Exact title matches:", exact_matches.shape[0])
print("Exact title match rate (%):", match_rate)
OUT = Path("../data/processed")
OUT.mkdir(parents=True, exist_ok=True)

esco_skills_clean.to_csv(OUT / "esco_skills_clean.csv", index=False)
esco_occ_clean.to_csv(OUT / "esco_occupations_clean.csv", index=False)
esco_jobs_text.to_csv(OUT / "esco_jobs_text.csv", index=False)

# Save a smaller O*NET table for later matching
onet_occ[["O*NET-SOC Code", "Title"]].to_csv(OUT / "onet_occupations_clean.csv", index=False)

print("Saved processed datasets to:", OUT)
import matplotlib.pyplot as plt

cols = onet_occ.columns
zeros = [0] * len(cols)

plt.figure(figsize=(10, 5))
plt.bar(cols.astype(str), zeros)
plt.xticks(rotation=45, ha="right")
plt.ylabel("Percentage of Missing Values (%)")
plt.title("O*NET Occupations – Percentage of Missing Values by Column")
plt.tight_layout()
plt.show()

# Count number of unique skills linked to each occupation
skills_per_occupation = (
    esco_rel
    .groupby("occupationUri")["skillUri"]
    .nunique()
)

# Plot distribution
plt.figure()
plt.hist(skills_per_occupation, bins=30)
plt.xlabel("Number of skills linked to an occupation")
plt.ylabel("Number of occupations")
plt.title("Distribution of Number of Skills per ESCO Occupation")
plt.show()
# 02_matching_baseline_vs_sbert.ipynb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

plt.rcParams["figure.figsize"] = (10, 5)

BASE = Path("../data")
PROC = BASE / "processed"
esco_jobs = pd.read_csv(PROC / "esco_jobs_text.csv")

esco_jobs.head()
# Load processed candidate resumes
candidates = pd.read_csv(PROC / "candidate_resumes_stackoverflow.csv")

print("Candidates:", len(candidates))
candidates.head()
# Combine texts for TF-IDF
candidate_texts = candidates["resume_text"].tolist()
job_texts = esco_jobs["job_text"].tolist()

corpus = candidate_texts + job_texts

len(candidate_texts), len(job_texts)
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=15000
)

tfidf_matrix = tfidf.fit_transform(corpus)

tfidf_matrix.shape
from sklearn.metrics.pairwise import cosine_similarity

candidate_vecs = tfidf_matrix[:len(candidate_texts)]
job_vecs = tfidf_matrix[len(candidate_texts):]
tfidf_similarity = cosine_similarity(candidate_vecs, job_vecs)

tfidf_similarity.shape
import matplotlib.pyplot as plt

plt.hist(tfidf_similarity.flatten(), bins=30)
plt.xlabel("Cosine similarity")
plt.ylabel("Frequency")
plt.title("TF-IDF Similarity Score Distribution (Baseline)")
plt.show()
def get_top_k_jobs(sim_matrix, candidate_idx, k=5):
    top_idx = sim_matrix[candidate_idx].argsort()[-k:][::-1]
    return esco_jobs.iloc[top_idx][["occ_name", "job_text"]]

# Example: first candidate
get_top_k_jobs(tfidf_similarity, candidate_idx=0, k=5)

# Load ESCO skills & relations
esco_skills = pd.read_csv("../data/raw/ESCO_v1.2.1/skills_en.csv")
esco_rel = pd.read_csv("../data/raw/ESCO_v1.2.1/occupationSkillRelations_en.csv")

esco_skills = esco_skills[["conceptUri", "preferredLabel"]]
esco_skills.rename(columns={
    "conceptUri": "skill_uri",
    "preferredLabel": "skill_name"
}, inplace=True)

esco_rel = esco_rel.rename(columns={
    "occupationUri": "occ_uri",
    "skillUri": "skill_uri"
})

esco_skills.head()
job_skill_map = (
    esco_rel
    .merge(esco_skills, on="skill_uri", how="left")
    .groupby("occ_uri")["skill_name"]
    .apply(lambda x: list(set(x.dropna())))
    .to_dict()
)

len(job_skill_map)
def extract_candidate_skills(resume_text, skill_vocab):
    resume_text = resume_text.lower()
    return [
        skill for skill in skill_vocab
        if skill.lower() in resume_text
    ]

# Global ESCO skill vocabulary
esco_skill_vocab = esco_skills["skill_name"].dropna().unique().tolist()
import numpy as np
from pathlib import Path

PROC = Path("../data/processed")

sbert_similarity = np.load(PROC / "sbert_similarity.npy")

print("SBERT similarity shape:", sbert_similarity.shape)
def explain_match(candidate_idx, top_k=1):
    # Top SBERT job
    job_idx = sbert_similarity[candidate_idx].argsort()[-top_k:][::-1][0]
    
    job = esco_jobs.iloc[job_idx]
    occ_uri = job["occ_uri"]
    
    job_skills = job_skill_map.get(occ_uri, [])
    candidate_text = candidates.iloc[candidate_idx]["resume_text"]
    candidate_skills = extract_candidate_skills(candidate_text, job_skills)
    
    missing_skills = list(set(job_skills) - set(candidate_skills))
    
    return {
        "candidate_id": candidates.iloc[candidate_idx]["candidate_id"],
        "job_title": job["occ_name"],
        "matched_skills": candidate_skills[:10],
        "missing_skills": missing_skills[:10]
    }
explanation = explain_match(candidate_idx=0)

explanation
explanations = []

for i in range(10):
    exp = explain_match(i)
    explanations.append(exp)

pd.DataFrame(explanations)
coverage = []

for i in range(50):
    job_idx = sbert_similarity[i].argsort()[-1]
    job = esco_jobs.iloc[job_idx]
    occ_uri = job["occ_uri"]
    
    job_skills = job_skill_map.get(occ_uri, [])
    cand_skills = extract_candidate_skills(
        candidates.iloc[i]["resume_text"], job_skills
    )
    
    if len(job_skills) > 0:
        coverage.append(len(cand_skills) / len(job_skills))

import matplotlib.pyplot as plt

plt.hist(coverage, bins=20)
plt.xlabel("Skill coverage ratio")
plt.ylabel("Number of candidates")
plt.title("Skill Coverage in SBERT-Recommended Jobs")
plt.show()
plt.figure()
plt.hist(tfidf_similarity.flatten(), bins=50)
plt.xlabel("Cosine Similarity Score")
plt.ylabel("Frequency")
plt.title("TF-IDF Baseline: Similarity Score Distribution")
plt.show()
    
plt.figure()
plt.hist(esco_jobs["nskills_used"], bins=15)
plt.xlabel("Number of skills included in constructed job text")
plt.ylabel("Number of job profiles")
plt.title("Number of Skills Included in Constructed Job Texts")
plt.show()
plt.hist(sbert_similarity.flatten(), bins=30)
plt.xlabel("Cosine similarity")
plt.ylabel("Frequency")
plt.title("SBERT Semantic Similarity Distribution")
plt.show()

mean_tfidf = tfidf_similarity.mean(axis=1)
mean_sbert = sbert_similarity.mean(axis=1)
plt.boxplot([mean_tfidf, mean_sbert], labels=["TF-IDF", "SBERT"])
plt.ylabel("Mean similarity score")
plt.title("Baseline vs Semantic Matching Comparison")
plt.show()


# 02_1_candidate_profiles_stackoverflow.ipynb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["figure.figsize"] = (10, 5)
BASE = Path("../data")
RAW = BASE / "raw"
PROC = BASE / "processed"

print("RAW exists:", RAW.exists())
print("PROC exists:", PROC.exists())

esco_jobs = pd.read_csv(PROC / "esco_jobs_text.csv")
esco_jobs.head()
so = pd.read_csv(RAW /'stack-overflow-developer-survey-2025'/ "survey_results_public.csv")
print(so.shape)
so.head()
wanted_cols = [
    "DevType",
    "LanguageHaveWorkedWith",
    "DatabaseHaveWorkedWith",
    "PlatformHaveWorkedWith",
    "ToolsTechHaveWorkedWith",      
    "YearsCode",                   
    "YearsCodingProfessionally"     
]

available_cols = [c for c in wanted_cols if c in so.columns]

print("Using columns:", available_cols)

so_sel = so[available_cols].copy()
so_sel.head()
def build_resume_text(row):
    parts = []

    if "DevType" in row and pd.notna(row["DevType"]):
        parts.append(f"Role: {row['DevType']}")

    if "LanguageHaveWorkedWith" in row and pd.notna(row["LanguageHaveWorkedWith"]):
        parts.append(f"Languages: {row['LanguageHaveWorkedWith']}")

    if "DatabaseHaveWorkedWith" in row and pd.notna(row["DatabaseHaveWorkedWith"]):
        parts.append(f"Databases: {row['DatabaseHaveWorkedWith']}")

    if "PlatformHaveWorkedWith" in row and pd.notna(row["PlatformHaveWorkedWith"]):
        parts.append(f"Platforms: {row['PlatformHaveWorkedWith']}")

    if "ToolsTechHaveWorkedWith" in row and pd.notna(row["ToolsTechHaveWorkedWith"]):
        parts.append(f"Tools: {row['ToolsTechHaveWorkedWith']}")

    if "YearsCodingProfessionally" in row and pd.notna(row["YearsCodingProfessionally"]):
        parts.append(f"Professional experience: {row['YearsCodingProfessionally']} years")

    elif "YearsCode" in row and pd.notna(row["YearsCode"]):
        parts.append(f"Coding experience: {row['YearsCode']} years")

    return ". ".join(parts)
so_sel["resume_text"] = so_sel.apply(build_resume_text, axis=1)
so_sel[["resume_text"]].head()
so_sel["resume_text"].str.len().describe()
so_clean = so_sel[
    so_sel["resume_text"].notna() &
    (so_sel["resume_text"].str.len() > 80)
].copy()

print("After cleaning:", so_clean.shape)
# Sample a manageable set
candidates = so_clean.sample(n=300, random_state=42).reset_index(drop=True)

candidates["candidate_id"] = ["C" + str(i) for i in range(len(candidates))]

candidates[["candidate_id", "resume_text"]].head()
import matplotlib.pyplot as plt

plt.hist(candidates["resume_text"].str.len(), bins=30)
plt.xlabel("Resume text length (characters)")
plt.ylabel("Number of candidates")
plt.title("Generated Candidate Resume Text Length Distribution")
plt.show()
from pathlib import Path

PROC = Path("../data/processed")
PROC.mkdir(exist_ok=True)

out_file = PROC / "candidate_resumes_stackoverflow.csv"

candidates[["candidate_id", "resume_text"]].to_csv(out_file, index=False)

print("Saved:", out_file.resolve())

# 03_explainability_xai.ipynb

# Explainability (XAI) Module for Interview AI
# Purpose:
# - Explain why a job is recommended
# - Show matched skills and missing skills
# - Improve transparency of semantic matching
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["figure.figsize"] = (10, 5)

BASE = Path("../data")
RAW = BASE / "raw"
PROC = BASE / "processed"

print("RAW exists:", RAW.exists())
print("PROC exists:", PROC.exists())

# Load processed datasets
candidates = pd.read_csv(PROC / "candidate_resumes_stackoverflow.csv")
esco_jobs = pd.read_csv(PROC / "esco_jobs_text.csv")

# Load similarity matrix (SBERT)
sbert_similarity = np.load(PROC / "sbert_similarity.npy")

print(candidates.shape, esco_jobs.shape, sbert_similarity.shape)

# Load processed datasets
candidates = pd.read_csv(PROC / "candidate_resumes_stackoverflow.csv")
esco_jobs = pd.read_csv(PROC / "esco_jobs_text.csv")

# Load similarity matrix (SBERT)
sbert_similarity = np.load(PROC / "sbert_similarity.npy")

print(candidates.shape, esco_jobs.shape, sbert_similarity.shape)
esco_skills = pd.read_csv(RAW / "ESCO_v1.2.1/skills_en.csv")
esco_rel = pd.read_csv(RAW / "ESCO_v1.2.1/occupationSkillRelations_en.csv")

esco_skills = esco_skills[["conceptUri", "preferredLabel"]]
esco_skills.columns = ["skill_uri", "skill_name"]

esco_rel = esco_rel.rename(columns={
    "occupationUri": "occ_uri",
    "skillUri": "skill_uri"
})

esco_skills.head()
job_skill_map = (
    esco_rel
    .merge(esco_skills, on="skill_uri", how="left")
    .groupby("occ_uri")["skill_name"]
    .apply(lambda x: list(set(x.dropna())))
    .to_dict()
)

len(job_skill_map)
esco_skill_vocab = esco_skills["skill_name"].dropna().unique().tolist()

def extract_candidate_skills(resume_text, job_skills):
    resume_text = resume_text.lower()
    return [
        skill for skill in job_skills
        if skill.lower() in resume_text
    ]
def explain_match(candidate_idx, top_k=1):
    job_idx = sbert_similarity[candidate_idx].argsort()[-top_k:][::-1][0]
    
    job = esco_jobs.iloc[job_idx]
    occ_uri = job["occ_uri"]
    
    job_skills = job_skill_map.get(occ_uri, [])
    resume_text = candidates.iloc[candidate_idx]["resume_text"]
    
    matched_skills = extract_candidate_skills(resume_text, job_skills)
    missing_skills = list(set(job_skills) - set(matched_skills))
    
    score = float(sbert_similarity[candidate_idx][job_idx])
    
    return {
        "candidate_id": candidates.iloc[candidate_idx]["candidate_id"],
        "job_title": job["occ_name"],
        "match_score": round(score, 3),
        "matched_skills": matched_skills[:8],
        "missing_skills": missing_skills[:8]
    }
explain_match(0)
xai_results = []

for i in range(10):
    result = explain_match(i)
    xai_results.append(result)

xai_df = pd.DataFrame(xai_results)
xai_df
coverage = []

for i in range(50):
    job_idx = sbert_similarity[i].argsort()[-1]
    job = esco_jobs.iloc[job_idx]
    occ_uri = job["occ_uri"]
    
    job_skills = job_skill_map.get(occ_uri, [])
    resume_text = candidates.iloc[i]["resume_text"]
    
    matched = extract_candidate_skills(resume_text, job_skills)
    
    if len(job_skills) > 0:
        coverage.append(len(matched) / len(job_skills))

plt.hist(coverage, bins=20)
plt.xlabel("Skill coverage ratio")
plt.ylabel("Number of candidates")
plt.title("Skill Coverage for SBERT Recommended Jobs")
plt.show()
xai_df.to_csv(PROC / "xai_explanations.csv", index=False)
print("Saved XAI explanations")
