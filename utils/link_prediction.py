import numpy as np
import scipy.sparse as sp
import torch

from .graph_utils import prepare_adjacency


def _edge(u, v):
    u = int(u)
    v = int(v)
    return (u, v) if u < v else (v, u)


def _edge_set(edges):
    if isinstance(edges, set):
        return {_edge(u, v) for u, v in edges if int(u) != int(v)}
    if torch.is_tensor(edges):
        edges = edges.detach().cpu().numpy()
    array = np.asarray(edges)
    if array.size == 0:
        return set()
    return {
        _edge(u, v)
        for u, v in array.reshape(-1, 2)
        if int(u) != int(v)
    }


def _positive_edges(adjacency):
    upper = sp.triu(adjacency, k=1).tocoo()
    if upper.nnz == 0:
        return np.empty((0, 2), dtype=np.int64)
    return np.column_stack([upper.row, upper.col]).astype(np.int64)


def _sample_random(num_nodes, forbidden, count, rng, used=None):
    used = set() if used is None else set(used)
    result = []
    trials = 0
    limit = max(10000, int(count) * 500)
    while len(result) < int(count) and trials < limit:
        trials += 1
        u = int(rng.randint(0, num_nodes))
        v = int(rng.randint(0, num_nodes - 1))
        if v >= u:
            v += 1
        pair = _edge(u, v)
        if pair in forbidden or pair in used:
            continue
        used.add(pair)
        result.append(pair)
    if len(result) < int(count):
        raise RuntimeError("not enough negative edges")
    return np.asarray(result, dtype=np.int64), used


def _sample_degree(adjacency, forbidden, count, rng, degree_power, used=None):
    used = set() if used is None else set(used)
    degrees = np.asarray(adjacency.sum(axis=1)).reshape(-1).astype(np.float64)
    weights = np.power(degrees + 1.0, float(degree_power))
    weights /= weights.sum()
    result = []
    trials = 0
    limit = max(20000, int(count) * 1000)
    while len(result) < int(count) and trials < limit:
        trials += 1
        u = int(rng.choice(adjacency.shape[0], p=weights))
        v = int(rng.choice(adjacency.shape[0], p=weights))
        if u == v:
            continue
        pair = _edge(u, v)
        if pair in forbidden or pair in used:
            continue
        used.add(pair)
        result.append(pair)
    if len(result) < int(count):
        extra, used = _sample_random(
            adjacency.shape[0],
            forbidden,
            int(count) - len(result),
            rng,
            used,
        )
        result.extend(map(tuple, extra.tolist()))
    return np.asarray(result, dtype=np.int64), used


def _sample_hard(adjacency, forbidden, count, rng, used=None):
    used = set() if used is None else set(used)
    adjacency = adjacency.tocsr()
    degrees = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    valid_nodes = np.where(degrees > 0)[0]
    result = []
    trials = 0
    limit = max(50000, int(count) * 2000)
    while len(result) < int(count) and trials < limit and valid_nodes.size > 0:
        trials += 1
        u = int(rng.choice(valid_nodes))
        neighbors_u = adjacency.indices[
            adjacency.indptr[u]:adjacency.indptr[u + 1]
        ]
        if neighbors_u.size == 0:
            continue
        middle = int(rng.choice(neighbors_u))
        neighbors_middle = adjacency.indices[
            adjacency.indptr[middle]:adjacency.indptr[middle + 1]
        ]
        if neighbors_middle.size == 0:
            continue
        v = int(rng.choice(neighbors_middle))
        if u == v:
            continue
        pair = _edge(u, v)
        if pair in forbidden or pair in used:
            continue
        used.add(pair)
        result.append(pair)
    if len(result) < int(count):
        extra, used = _sample_random(
            adjacency.shape[0],
            forbidden,
            int(count) - len(result),
            rng,
            used,
        )
        result.extend(map(tuple, extra.tolist()))
    return np.asarray(result, dtype=np.int64), used


def _sample_negative_edges_prepared(
    adjacency,
    forbidden_edges,
    count,
    mode,
    seed,
    degree_power,
    used_edges,
):
    forbidden = _edge_set(forbidden_edges)
    rng = np.random.RandomState(int(seed))
    mode = str(mode).lower()
    if mode == "random":
        return _sample_random(
            adjacency.shape[0],
            forbidden,
            count,
            rng,
            used_edges,
        )
    if mode in {"degree", "degree-aware", "degree_aware"}:
        return _sample_degree(
            adjacency,
            forbidden,
            count,
            rng,
            degree_power,
            used_edges,
        )
    if mode == "hard":
        return _sample_hard(
            adjacency,
            forbidden,
            count,
            rng,
            used_edges,
        )
    raise ValueError("mode must be random, hard, or degree")


def sample_negative_edges(
    adjacency,
    forbidden_edges,
    count,
    mode="random",
    seed=1234,
    degree_power=1.0,
    used_edges=None,
):
    adjacency, _ = prepare_adjacency(adjacency)
    return _sample_negative_edges_prepared(
        adjacency,
        forbidden_edges,
        count,
        mode,
        seed,
        degree_power,
        used_edges,
    )


def prepare_link_prediction_data(
    adjacency,
    val_prop=0.05,
    test_prop=0.10,
    seed=1234,
    train_negative_mode="random",
    eval_negative_mode="random",
    degree_power=1.0,
):
    if float(val_prop) < 0 or float(test_prop) < 0:
        raise ValueError("validation and test proportions must be nonnegative")
    if float(val_prop) + float(test_prop) >= 1:
        raise ValueError("validation and test proportions must sum to less than one")
    adjacency, node_order = prepare_adjacency(adjacency)
    rng = np.random.RandomState(int(seed))
    positive_edges = _positive_edges(adjacency)
    rng.shuffle(positive_edges)
    num_val = int(len(positive_edges) * float(val_prop))
    num_test = int(len(positive_edges) * float(test_prop))
    val_edges = positive_edges[:num_val]
    test_edges = positive_edges[num_val:num_val + num_test]
    train_edges = positive_edges[num_val + num_test:]
    adj_train = sp.csr_matrix(
        (
            np.ones(len(train_edges), dtype=np.float32),
            (train_edges[:, 0], train_edges[:, 1]),
        ),
        shape=adjacency.shape,
    )
    adj_train = (adj_train + adj_train.T).tocsr()
    adj_train.sum_duplicates()
    adj_train.eliminate_zeros()
    adj_train.sort_indices()
    full_positive = _edge_set(positive_edges)
    used_eval = set()
    val_edges_false, used_eval = _sample_negative_edges_prepared(
        adj_train,
        full_positive,
        len(val_edges),
        eval_negative_mode,
        int(seed) + 1,
        degree_power,
        used_eval,
    )
    test_edges_false, used_eval = _sample_negative_edges_prepared(
        adj_train,
        full_positive,
        len(test_edges),
        eval_negative_mode,
        int(seed) + 2,
        degree_power,
        used_eval,
    )
    return {
        "node_order": node_order,
        "adj_train": adj_train,
        "train_edges": torch.as_tensor(train_edges, dtype=torch.long),
        "val_edges": torch.as_tensor(val_edges, dtype=torch.long),
        "val_edges_false": torch.as_tensor(val_edges_false, dtype=torch.long),
        "test_edges": torch.as_tensor(test_edges, dtype=torch.long),
        "test_edges_false": torch.as_tensor(test_edges_false, dtype=torch.long),
        "full_positive_edges": torch.as_tensor(positive_edges, dtype=torch.long),
        "train_negative_mode": train_negative_mode,
        "degree_power": float(degree_power),
    }


def sample_training_negatives(
    adj_train,
    train_edges,
    count,
    mode="random",
    seed=1234,
    degree_power=1.0,
):
    if sp.issparse(adj_train):
        adjacency = adj_train.tocsr()
    else:
        adjacency, _ = prepare_adjacency(adj_train)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adj_train must be a square matrix")
    negative_edges, _ = _sample_negative_edges_prepared(
        adjacency,
        train_edges,
        count,
        mode,
        seed,
        degree_power,
        None,
    )
    return torch.as_tensor(negative_edges, dtype=torch.long)
