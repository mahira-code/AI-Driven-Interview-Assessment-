import numpy as np


def mean_similarity_per_candidate(sim: np.ndarray) -> np.ndarray:
    return sim.mean(axis=1)


def top_k_indices(sim: np.ndarray, k: int = 5) -> np.ndarray:
    return np.argsort(sim, axis=1)[:, -k:][:, ::-1]


def top_k_overlap(sim_a: np.ndarray, sim_b: np.ndarray, k: int = 5) -> np.ndarray:
    """
    Overlap count between top-k indices for two similarity matrices.
    Returns array length = num_candidates.
    """
    top_a = top_k_indices(sim_a, k=k)
    top_b = top_k_indices(sim_b, k=k)

    overlaps = []
    for i in range(top_a.shape[0]):
        overlaps.append(len(set(top_a[i]).intersection(set(top_b[i]))))
    return np.array(overlaps)

