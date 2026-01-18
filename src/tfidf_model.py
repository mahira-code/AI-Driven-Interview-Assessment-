import numpy as np
from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def compute_tfidf_similarity(
    candidate_texts: List[str],
    job_texts: List[str],
    max_features: int = 15000
) -> np.ndarray:
    """
    Computes TF-IDF cosine similarity between candidate resumes and job texts.
    """

    corpus = candidate_texts + job_texts

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=max_features
    )

    tfidf_matrix = vectorizer.fit_transform(corpus)

    candidate_vecs = tfidf_matrix[:len(candidate_texts)]
    job_vecs = tfidf_matrix[len(candidate_texts):]

    return cosine_similarity(candidate_vecs, job_vecs)


def top_k_from_similarity(sim: np.ndarray, k: int = 5) -> np.ndarray:
    """
    Returns indices of top-k items per row.
    """
    return np.argsort(sim, axis=1)[:, -k:][:, ::-1]
