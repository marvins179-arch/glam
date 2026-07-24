import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from .graph_utils import prepare_adjacency


def build_neighbor_sets(adjacency):
    adjacency, _ = prepare_adjacency(adjacency)
    neighbors = []
    degrees = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    for node in range(adjacency.shape[0]):
        neighbors.append(
            set(
                adjacency.indices[
                    adjacency.indptr[node]:adjacency.indptr[node + 1]
                ].tolist()
            )
        )
    return neighbors, degrees


def common_neighbors_score(u, v, neighbors, degrees=None):
    return float(len(neighbors[int(u)].intersection(neighbors[int(v)])))


def adamic_adar_score(u, v, neighbors, degrees):
    value = 0.0
    for node in neighbors[int(u)].intersection(neighbors[int(v)]):
        if degrees[node] > 1:
            value += 1.0 / np.log(degrees[node])
    return float(value)


def resource_allocation_score(u, v, neighbors, degrees):
    value = 0.0
    for node in neighbors[int(u)].intersection(neighbors[int(v)]):
        if degrees[node] > 0:
            value += 1.0 / degrees[node]
    return float(value)


def score_edges(edges, score_function, neighbors, degrees):
    edges = np.asarray(edges)
    return np.asarray(
        [
            score_function(int(u), int(v), neighbors, degrees)
            for u, v in edges
        ],
        dtype=np.float64,
    )


def evaluate_link_scores(positive_scores, negative_scores):
    labels = np.concatenate(
        [
            np.ones(len(positive_scores), dtype=np.int64),
            np.zeros(len(negative_scores), dtype=np.int64),
        ]
    )
    scores = np.concatenate([positive_scores, negative_scores])
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
    }


def evaluate_heuristics(adjacency, positive_edges, negative_edges):
    neighbors, degrees = build_neighbor_sets(adjacency)
    methods = {
        "CN": common_neighbors_score,
        "AA": adamic_adar_score,
        "RA": resource_allocation_score,
    }
    result = {}
    for name, function in methods.items():
        positive_scores = score_edges(
            positive_edges,
            function,
            neighbors,
            degrees,
        )
        negative_scores = score_edges(
            negative_edges,
            function,
            neighbors,
            degrees,
        )
        result[name] = evaluate_link_scores(
            positive_scores,
            negative_scores,
        )
    return result


def compute_f1(labels, predictions, average="macro"):
    return float(f1_score(labels, predictions, average=average))
