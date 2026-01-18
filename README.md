### An Explainable Semantic Job–Candidate Matching System Using Sentence-BERT and Skill Ontologies

## Overview
Interview AI is an intelligent and explainable recruitment support system designed to improve job–candidate matching beyond traditional keyword-based Applicant Tracking Systems (ATS). The system integrates semantic Natural Language Processing (NLP) using Sentence-BERT (SBERT) with structured skill ontologies from ESCO to provide accurate, transparent, and skill-aware job recommendations.

The project compares a traditional TF-IDF + cosine similarity baseline against a transformer-based semantic matching model and introduces an explainability layer that highlights matched and missing skills for each recommended role.

---

## Key Features
- Semantic job–candidate matching using Sentence-BERT (SBERT)
- Baseline ATS-style keyword matching using TF-IDF
- ESCO-based skill-level explainability
- Candidate resume simulation using Stack Overflow Developer Survey 2025
- Comparative evaluation with visual analytics
- Modular, reproducible pipeline design

---

## Datasets Used
- **ESCO (European Skills, Competences, Qualifications and Occupations)**
  - Occupations
  - Skills
  - Occupation–Skill relations
- **O*NET Occupational Data**
  - Used for baseline comparison
- **Stack Overflow Developer Survey 2025**
  - Used to generate anonymised, resume-like candidate profiles

> Note: All datasets are publicly available and no personal or sensitive data is used.

---

## Project Structure
intruview-ai/
├── src/
│ ├── config.py
│ ├── data_processing.py
│ ├── candidate_profiles.py
│ ├── job_text_builder.py
│ ├── tfidf_model.py
│ ├── sbert_model.py
│ ├── evaluation.py
│ ├── explainability.py
│ └── plots.py
├── notebooks/
│ ├── 01_data_understanding.ipynb
│ ├── 02_matching_baseline_vs_sbert.ipynb
│ └── 03_explainability_xai.ipynb
├── run_pipeline.py
├── requirements.txt
└── README.md


---

## Methodology Summary
1. **Candidate Profile Construction**
   - Resume-like texts generated from Stack Overflow survey responses.
2. **Job Profile Construction**
   - ESCO occupation descriptions enriched with associated ESCO skills.
3. **Baseline Matching**
   - TF-IDF vectorisation with cosine similarity.
4. **Semantic Matching**
   - Sentence-BERT embeddings with cosine similarity.
5. **Evaluation**
   - Similarity distributions, ranking behaviour, and top-K overlap analysis.
6. **Explainability**
   - Skill coverage analysis highlighting matched and missing skills.

---

## How to Run the Pipeline
### 1. Install Dependencies
```bash
pip install -r requirements.txt
2. Run Full Pipeline
python -m run_pipeline

```

## This will

- Prepare datasets
- Compute TF-IDF and SBERT similarity matrices
- Generate evaluation plots
- Produce explainability outputs
- Save all figures to the artifacts directory
- Output Artifacts
- Similarity matrices (TF-IDF & SBERT)
- Evaluation figures (Chapters 3 & 4)
- Explainability tables
- Skill coverage visualisations
- All outputs are automatically saved for inclusion in the dissertation and poster.
- Explainability Metrics
- Cosine Similarity for semantic relevance
- Skill Coverage Ratio to quantify alignment between candidate skills and job requirements
- Explicit lists of matched and missing ESCO skills
- Ethical Considerations
- No real resumes used
- Fully anonymised candidate data
- Explainable AI principles applied
- System designed as decision-support, not decision-making