"""Part C helpers: Dunn index and anomaly scoring."""
import numpy as np
from scipy.spatial.distance import cdist


def dunn_index(X, labels):
    """Smallest distance between points in different clusters / largest distance within one cluster."""
    D = cdist(X, X)
    same = labels[:, None] == labels[None, :]
    min_between = D[~same].min()
    max_within = D[same].max()
    return float(min_between / max_within), float(min_between), float(max_within)


def score_flags(flags, truth_mask):
    """Flagged count, true positives, precision, recall and F1 against planted anomalies."""
    flags = np.asarray(flags, dtype=bool)
    truth_mask = np.asarray(truth_mask, dtype=bool)
    tp = int((flags & truth_mask).sum())
    n = int(flags.sum())
    precision = tp / n if n else 0.0
    recall = tp / int(truth_mask.sum())
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"flagged": n, "true_positives": tp, "precision": precision, "recall": recall, "f1": f1}
