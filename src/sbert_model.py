from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


def compute_sbert_similarity(
    candidate_texts: List[str],
    job_texts: List[str],
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 32
) -> np.ndarray:
    """
    Computes SBERT cosine similarity between candidate resumes and job texts.

    Parameters
    ----------
    candidate_texts : List[str]
        Resume texts
    job_texts : List[str]
        ESCO job descriptions

    Returns
    -------
    np.ndarray
        Similarity matrix (num_candidates × num_jobs)
    """

    model = SentenceTransformer(model_name)

    candidate_embeddings = model.encode(
        candidate_texts,
        batch_size=batch_size,
        show_progress_bar=True
    )

    job_embeddings = model.encode(
        job_texts,
        batch_size=batch_size,
        show_progress_bar=True
    )

    similarity = cosine_similarity(candidate_embeddings, job_embeddings)
    return similarity
