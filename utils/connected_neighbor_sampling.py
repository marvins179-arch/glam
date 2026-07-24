from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import connected_components, shortest_path
import torch

from .graph_utils import prepare_adjacency


def sample_random_connected_neighbors(
    embeddings: torch.Tensor,
    graph,
    manifold,
    c,
    k: int = 3,
    seed: int = 1234,
    max_trials: int = 10,
    missing_idx: int = -1,
    distance_chunk_size: int = 512,
    return_valid_mask: bool = False,
):
    del max_trials
    if embeddings.ndim != 2:
        raise ValueError("embeddings must have shape [num_nodes, dimension]")
    if int(k) <= 0:
        raise ValueError("k must be positive")
    if int(distance_chunk_size) <= 0:
        raise ValueError("distance_chunk_size must be positive")
    adjacency, _ = prepare_adjacency(graph)
    num_nodes = int(adjacency.shape[0])
    if embeddings.shape[0] != num_nodes:
        raise ValueError("embeddings.shape[0] must match the number of graph nodes")
    device = embeddings.device
    dtype = embeddings.dtype
    rng = np.random.RandomState(int(seed))
    _, labels = connected_components(adjacency, directed=False, return_labels=True)
    component_members = {
        int(label): np.where(labels == label)[0]
        for label in np.unique(labels)
    }
    sampled_indices = np.full(
        (num_nodes, int(k)),
        int(missing_idx),
        dtype=np.int64,
    )
    valid_mask_np = np.zeros((num_nodes, int(k)), dtype=bool)
    for node in range(num_nodes):
        members = component_members[int(labels[node])]
        candidates = members[members != node]
        if candidates.size == 0:
            continue
        sampled_indices[node, :] = rng.choice(
            candidates,
            size=int(k),
            replace=candidates.size < int(k),
        )
        valid_mask_np[node, :] = True
    safe_indices = sampled_indices.copy()
    safe_indices[~valid_mask_np] = 0
    idx = torch.as_tensor(sampled_indices, dtype=torch.long, device=device)
    safe_idx = torch.as_tensor(safe_indices, dtype=torch.long, device=device)
    valid_mask = torch.as_tensor(valid_mask_np, dtype=torch.bool, device=device)
    centers = embeddings.unsqueeze(1).expand(-1, int(k), -1)
    sampled_embeddings = embeddings[safe_idx]
    squared = manifold.sqdist(centers, sampled_embeddings, c)
    if not torch.is_tensor(squared):
        squared = torch.as_tensor(squared, dtype=dtype, device=device)
    squared = squared.to(device=device, dtype=dtype)
    if squared.numel() != num_nodes * int(k):
        raise ValueError("manifold.sqdist must return one value per sampled pair")
    squared = squared.reshape(num_nodes, int(k))
    p_embed = torch.sqrt(torch.clamp(squared, min=0))
    p_embed = torch.where(valid_mask, p_embed, torch.zeros_like(p_embed))
    p_path_np = np.full((num_nodes, int(k)), np.inf, dtype=np.float32)
    chunk_size = int(distance_chunk_size)
    for start in range(0, num_nodes, chunk_size):
        stop = min(start + chunk_size, num_nodes)
        sources = np.arange(start, stop, dtype=np.int64)
        distances = shortest_path(
            adjacency,
            directed=False,
            unweighted=True,
            indices=sources,
            return_predecessors=False,
        )
        distances = np.asarray(distances, dtype=np.float64)
        if distances.ndim == 1:
            distances = distances.reshape(1, -1)
        block_targets = safe_indices[start:stop]
        row_indices = np.arange(stop - start)[:, None]
        block_values = distances[row_indices, block_targets]
        block_valid = valid_mask_np[start:stop]
        p_path_np[start:stop][block_valid] = block_values[block_valid]
    p_path = torch.as_tensor(p_path_np, dtype=dtype, device=device)
    outputs = [idx, p_embed, p_path]
    if return_valid_mask:
        outputs.append(valid_mask)
    return tuple(outputs)
