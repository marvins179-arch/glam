from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import shortest_path
import torch

from .graph_utils import prepare_adjacency


def _validate_arguments(num_plane_samples, candidate_samples, min_degree):
    if int(num_plane_samples) <= 0:
        raise ValueError("num_plane_samples must be positive")
    if candidate_samples is not None and int(candidate_samples) <= 0:
        raise ValueError("candidate_samples must be None or a positive integer")
    if int(min_degree) < 2:
        raise ValueError("min_degree must be at least 2")


def _pack_outputs(
    curvature,
    node_order,
    valid_mask,
    info,
    as_tensor,
    device,
    return_valid_mask,
    return_info,
):
    if as_tensor:
        curvature = torch.as_tensor(curvature, dtype=torch.float32, device=device)
        valid_mask = torch.as_tensor(valid_mask, dtype=torch.bool, device=device)
    outputs = [curvature, node_order]
    if return_valid_mask:
        outputs.append(valid_mask)
    if return_info:
        outputs.append(info)
    return tuple(outputs)


def _estimate_from_distance_getter(
    adjacency,
    distance_getter,
    num_plane_samples,
    seed,
    candidate_samples,
    min_degree,
):
    num_nodes = int(adjacency.shape[0])
    rng = np.random.RandomState(int(seed))
    curvature = np.zeros(num_nodes, dtype=np.float32)
    valid_mask = np.zeros(num_nodes, dtype=bool)
    all_nodes = np.arange(num_nodes, dtype=np.int64)
    successful_planes = 0

    for center in range(num_nodes):
        start = adjacency.indptr[center]
        stop = adjacency.indptr[center + 1]
        neighbors = adjacency.indices[start:stop]
        if neighbors.size < int(min_degree):
            continue
        distance_center = distance_getter(center)
        valid_center = (
            np.isfinite(distance_center)
            & (all_nodes != center)
            & (distance_center > 0)
        )
        plane_values = []
        for _ in range(int(num_plane_samples)):
            b, c = rng.choice(neighbors, size=2, replace=False)
            b = int(b)
            c = int(c)
            distance_b = distance_getter(b)
            distance_c = distance_getter(c)
            distance_bc = float(distance_b[c])
            if not np.isfinite(distance_bc):
                continue
            valid = valid_center & np.isfinite(distance_b) & np.isfinite(distance_c)
            candidates = all_nodes[valid]
            if candidates.size == 0:
                continue
            if candidate_samples is not None and candidates.size > int(candidate_samples):
                candidates = rng.choice(
                    candidates,
                    size=int(candidate_samples),
                    replace=False,
                )
            distance_am = distance_center[candidates]
            distance_bm = distance_b[candidates]
            distance_cm = distance_c[candidates]
            values = (
                distance_am * distance_am
                + 0.25 * distance_bc * distance_bc
                - 0.5 * (distance_bm * distance_bm + distance_cm * distance_cm)
            ) / (2.0 * distance_am)
            plane_values.append(float(values.mean()))
            successful_planes += 1
        if plane_values:
            curvature[center] = np.float32(np.mean(plane_values))
            valid_mask[center] = True

    return curvature, valid_mask, successful_planes


def estimate_sectional_curvature(
    adjacency,
    num_plane_samples=20,
    seed=1234,
    candidate_samples=None,
    min_degree=2,
    as_tensor=False,
    device=None,
    return_valid_mask=False,
    return_info=False,
):
    _validate_arguments(num_plane_samples, candidate_samples, min_degree)
    started = time.perf_counter()
    adjacency, node_order = prepare_adjacency(adjacency)
    distance_cache = {}
    shortest_path_rows_computed = 0

    def distance_getter(source):
        nonlocal shortest_path_rows_computed
        source = int(source)
        if source not in distance_cache:
            distance_cache[source] = shortest_path(
                adjacency,
                directed=False,
                unweighted=True,
                indices=source,
                return_predecessors=False,
            ).astype(np.float64, copy=False)
            shortest_path_rows_computed += 1
        return distance_cache[source]

    curvature, valid_mask, successful_planes = _estimate_from_distance_getter(
        adjacency,
        distance_getter,
        int(num_plane_samples),
        int(seed),
        candidate_samples,
        int(min_degree),
    )
    info = {
        "backend": "standard",
        "num_nodes": int(adjacency.shape[0]),
        "num_undirected_edges": int(adjacency.nnz // 2),
        "num_plane_samples": int(num_plane_samples),
        "candidate_samples": None if candidate_samples is None else int(candidate_samples),
        "min_degree": int(min_degree),
        "seed": int(seed),
        "valid_nodes": int(valid_mask.sum()),
        "successful_planes": int(successful_planes),
        "shortest_path_rows_computed": int(shortest_path_rows_computed),
        "total_seconds": float(time.perf_counter() - started),
    }
    return _pack_outputs(
        curvature,
        node_order,
        valid_mask,
        info,
        bool(as_tensor),
        device,
        bool(return_valid_mask),
        bool(return_info),
    )


def load_sectional_curvature_result(
    output_dir,
    as_tensor=False,
    device=None,
    return_valid_mask=False,
    return_node_order=False,
):
    output_dir = Path(output_dir)
    curvature = np.load(output_dir / "curvature.npy").astype(np.float32, copy=False)
    outputs = [curvature]
    if return_valid_mask:
        valid_mask = np.load(output_dir / "valid_mask.npy").astype(bool, copy=False)
        outputs.append(valid_mask)
    if return_node_order:
        node_order = np.load(output_dir / "node_order.npy", allow_pickle=True).tolist()
        outputs.append(node_order)
    if as_tensor:
        outputs[0] = torch.as_tensor(outputs[0], dtype=torch.float32, device=device)
        if return_valid_mask:
            outputs[1] = torch.as_tensor(outputs[1], dtype=torch.bool, device=device)
    if len(outputs) == 1:
        return outputs[0]
    return tuple(outputs)
