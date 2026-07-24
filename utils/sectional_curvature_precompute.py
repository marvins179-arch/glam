from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import shortest_path

from .graph_utils import prepare_adjacency
from .sectional_curvature import (
    _estimate_from_distance_getter,
    _pack_outputs,
    _validate_arguments,
)


_CACHE_VERSION = "sectional-curvature-precompute-v1"
_UNREACHABLE = -1


def _distance_dtype(name):
    name = str(name).lower()
    if name == "int16":
        return np.dtype(np.int16)
    if name == "int32":
        return np.dtype(np.int32)
    raise ValueError("distance_dtype must be 'int16' or 'int32'")


def _graph_fingerprint_prepared(matrix):
    digest = hashlib.sha256()
    digest.update(np.asarray(matrix.shape, dtype=np.int64).tobytes())
    digest.update(np.asarray(matrix.indptr, dtype=np.int64).tobytes())
    digest.update(np.asarray(matrix.indices, dtype=np.int64).tobytes())
    return digest.hexdigest()


def graph_fingerprint(adjacency):
    matrix, _ = prepare_adjacency(adjacency)
    return _graph_fingerprint_prepared(matrix)


def _load_json(path):
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError, TypeError):
        return None


def _save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    os.replace(temporary, path)


def _save_numpy(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, value)
    os.replace(temporary, path)


def _candidate_tag(candidate_samples):
    return "all" if candidate_samples is None else str(int(candidate_samples))


def _persistent_paths(
    cache_dir,
    graph_hash,
    distance_dtype,
    num_plane_samples,
    candidate_samples,
    min_degree,
    seed,
):
    graph_dir = Path(cache_dir) / f"graph_{graph_hash[:20]}"
    distance_stem = f"distances_{distance_dtype}"
    curvature_stem = (
        f"curvature_planes{int(num_plane_samples)}_"
        f"candidates{_candidate_tag(candidate_samples)}_"
        f"mindegree{int(min_degree)}_seed{int(seed)}"
    )
    return {
        "graph_dir": graph_dir,
        "distance": graph_dir / f"{distance_stem}.dat",
        "distance_meta": graph_dir / f"{distance_stem}.json",
        "curvature": graph_dir / f"{curvature_stem}.npy",
        "valid_mask": graph_dir / f"{curvature_stem}_valid.npy",
        "curvature_meta": graph_dir / f"{curvature_stem}.json",
    }


def _distance_cache_valid(path, metadata_path, graph_hash, num_nodes, dtype_name):
    metadata = _load_json(metadata_path)
    if not Path(path).exists() or metadata is None:
        return False
    dtype = _distance_dtype(dtype_name)
    expected_bytes = int(num_nodes) * int(num_nodes) * dtype.itemsize
    return (
        metadata.get("complete") is True
        and metadata.get("cache_version") == _CACHE_VERSION
        and metadata.get("graph_hash") == graph_hash
        and int(metadata.get("num_nodes", -1)) == int(num_nodes)
        and metadata.get("distance_dtype") == str(dtype_name).lower()
        and Path(path).stat().st_size == expected_bytes
    )


def _curvature_cache_valid(
    paths,
    graph_hash,
    num_nodes,
    num_plane_samples,
    candidate_samples,
    min_degree,
    seed,
):
    metadata = _load_json(paths["curvature_meta"])
    return (
        paths["curvature"].exists()
        and paths["valid_mask"].exists()
        and metadata is not None
        and metadata.get("complete") is True
        and metadata.get("cache_version") == _CACHE_VERSION
        and metadata.get("graph_hash") == graph_hash
        and int(metadata.get("num_nodes", -1)) == int(num_nodes)
        and int(metadata.get("num_plane_samples", -1)) == int(num_plane_samples)
        and metadata.get("candidate_samples")
        == (None if candidate_samples is None else int(candidate_samples))
        and int(metadata.get("min_degree", -1)) == int(min_degree)
        and int(metadata.get("seed", -1)) == int(seed)
    )


def _build_distance_table(
    adjacency,
    distance_path,
    distance_chunk_size,
    distance_dtype,
    log_progress,
):
    num_nodes = int(adjacency.shape[0])
    dtype = _distance_dtype(distance_dtype)
    maximum = np.iinfo(dtype).max
    temporary_path = Path(str(distance_path) + ".tmp")
    if temporary_path.exists():
        temporary_path.unlink()
    if Path(distance_path).exists():
        Path(distance_path).unlink()

    table = np.memmap(
        temporary_path,
        dtype=dtype,
        mode="w+",
        shape=(num_nodes, num_nodes),
    )
    started = time.perf_counter()

    try:
        for start in range(0, num_nodes, int(distance_chunk_size)):
            stop = min(start + int(distance_chunk_size), num_nodes)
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
            finite = np.isfinite(distances)
            if finite.any() and float(distances[finite].max()) > float(maximum):
                raise OverflowError(
                    f"graph distance exceeds {distance_dtype} capacity; use int32"
                )
            block = np.full(distances.shape, _UNREACHABLE, dtype=dtype)
            block[finite] = distances[finite].astype(dtype, copy=False)
            table[start:stop, :] = block
            table.flush()
            if log_progress:
                print(f"[distance] rows {start}:{stop}/{num_nodes}", flush=True)
        del table
        os.replace(temporary_path, distance_path)
    except Exception:
        try:
            del table
        except Exception:
            pass
        if temporary_path.exists():
            temporary_path.unlink()
        raise

    elapsed = float(time.perf_counter() - started)
    table = np.memmap(
        distance_path,
        dtype=dtype,
        mode="r",
        shape=(num_nodes, num_nodes),
    )
    return table, elapsed


def _run_precompute(
    adjacency,
    node_order,
    work_dir,
    persistent,
    num_plane_samples,
    seed,
    candidate_samples,
    min_degree,
    distance_chunk_size,
    distance_dtype,
    force_recompute,
    as_tensor,
    device,
    return_valid_mask,
    return_info,
    log_progress,
):
    started = time.perf_counter()
    num_nodes = int(adjacency.shape[0])
    graph_hash = _graph_fingerprint_prepared(adjacency)
    paths = _persistent_paths(
        work_dir,
        graph_hash,
        str(distance_dtype).lower(),
        int(num_plane_samples),
        candidate_samples,
        int(min_degree),
        int(seed),
    )
    paths["graph_dir"].mkdir(parents=True, exist_ok=True)

    if persistent and not force_recompute and _curvature_cache_valid(
        paths,
        graph_hash,
        num_nodes,
        int(num_plane_samples),
        candidate_samples,
        int(min_degree),
        int(seed),
    ):
        curvature = np.load(paths["curvature"]).astype(np.float32, copy=False)
        valid_mask = np.load(paths["valid_mask"]).astype(bool, copy=False)
        metadata = _load_json(paths["curvature_meta"]) or {}
        info = dict(metadata)
        info.update(
            {
                "backend": "precompute_persistent",
                "distance_cache_hit": True,
                "curvature_cache_hit": True,
                "current_call_seconds": float(time.perf_counter() - started),
            }
        )
        if log_progress:
            print(f"[curvature] cache hit: {paths['curvature']}", flush=True)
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

    distance_cache_hit = False
    distance_seconds = 0.0
    if persistent and not force_recompute and _distance_cache_valid(
        paths["distance"],
        paths["distance_meta"],
        graph_hash,
        num_nodes,
        str(distance_dtype).lower(),
    ):
        distance_cache_hit = True
        distance_table = np.memmap(
            paths["distance"],
            dtype=_distance_dtype(distance_dtype),
            mode="r",
            shape=(num_nodes, num_nodes),
        )
        if log_progress:
            print(f"[distance] cache hit: {paths['distance']}", flush=True)
    else:
        distance_table, distance_seconds = _build_distance_table(
            adjacency,
            paths["distance"],
            int(distance_chunk_size),
            str(distance_dtype).lower(),
            bool(log_progress),
        )
        if persistent:
            _save_json(
                paths["distance_meta"],
                {
                    "cache_version": _CACHE_VERSION,
                    "complete": True,
                    "graph_hash": graph_hash,
                    "num_nodes": num_nodes,
                    "distance_dtype": str(distance_dtype).lower(),
                    "distance_chunk_size": int(distance_chunk_size),
                    "distance_build_seconds": float(distance_seconds),
                },
            )
        if log_progress:
            print(f"[distance] ready: {paths['distance']} ({distance_seconds:.3f}s)", flush=True)

    def distance_getter(source):
        row = np.asarray(distance_table[int(source)], dtype=np.float64)
        row[row < 0] = np.inf
        return row

    curvature_started = time.perf_counter()
    curvature, valid_mask, successful_planes = _estimate_from_distance_getter(
        adjacency,
        distance_getter,
        int(num_plane_samples),
        int(seed),
        candidate_samples,
        int(min_degree),
    )
    curvature_seconds = float(time.perf_counter() - curvature_started)
    del distance_table

    if persistent:
        _save_numpy(paths["curvature"], curvature)
        _save_numpy(paths["valid_mask"], valid_mask)
        _save_json(
            paths["curvature_meta"],
            {
                "cache_version": _CACHE_VERSION,
                "complete": True,
                "graph_hash": graph_hash,
                "num_nodes": num_nodes,
                "num_undirected_edges": int(adjacency.nnz // 2),
                "num_plane_samples": int(num_plane_samples),
                "candidate_samples": None if candidate_samples is None else int(candidate_samples),
                "min_degree": int(min_degree),
                "seed": int(seed),
                "distance_dtype": str(distance_dtype).lower(),
                "distance_chunk_size": int(distance_chunk_size),
                "distance_build_seconds": float(distance_seconds),
                "curvature_build_seconds": float(curvature_seconds),
                "valid_nodes": int(valid_mask.sum()),
                "successful_planes": int(successful_planes),
            },
        )
        if log_progress:
            print(f"[curvature] saved: {paths['curvature']} ({curvature_seconds:.3f}s)", flush=True)

    info = {
        "backend": "precompute_persistent" if persistent else "precompute_temporary",
        "graph_hash": graph_hash,
        "num_nodes": num_nodes,
        "num_undirected_edges": int(adjacency.nnz // 2),
        "num_plane_samples": int(num_plane_samples),
        "candidate_samples": None if candidate_samples is None else int(candidate_samples),
        "min_degree": int(min_degree),
        "seed": int(seed),
        "distance_dtype": str(distance_dtype).lower(),
        "distance_chunk_size": int(distance_chunk_size),
        "distance_cache_hit": bool(distance_cache_hit),
        "curvature_cache_hit": False,
        "distance_build_seconds": float(distance_seconds),
        "curvature_build_seconds": float(curvature_seconds),
        "valid_nodes": int(valid_mask.sum()),
        "successful_planes": int(successful_planes),
        "current_call_seconds": float(time.perf_counter() - started),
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


def estimate_sectional_curvature_precomputed(
    adjacency,
    num_plane_samples=20,
    seed=1234,
    candidate_samples=None,
    min_degree=2,
    distance_chunk_size=512,
    distance_dtype="int16",
    cache_dir=None,
    force_recompute=False,
    as_tensor=False,
    device=None,
    return_valid_mask=False,
    return_info=False,
    log_progress=True,
):
    _validate_arguments(num_plane_samples, candidate_samples, min_degree)
    if int(distance_chunk_size) <= 0:
        raise ValueError("distance_chunk_size must be positive")
    _distance_dtype(distance_dtype)
    adjacency, node_order = prepare_adjacency(adjacency)

    if cache_dir is not None:
        return _run_precompute(
            adjacency,
            node_order,
            Path(cache_dir),
            True,
            num_plane_samples,
            seed,
            candidate_samples,
            min_degree,
            distance_chunk_size,
            distance_dtype,
            force_recompute,
            as_tensor,
            device,
            return_valid_mask,
            return_info,
            log_progress,
        )

    with tempfile.TemporaryDirectory(prefix="glam_curvature_") as temporary_dir:
        return _run_precompute(
            adjacency,
            node_order,
            Path(temporary_dir),
            False,
            num_plane_samples,
            seed,
            candidate_samples,
            min_degree,
            distance_chunk_size,
            distance_dtype,
            True,
            as_tensor,
            device,
            return_valid_mask,
            return_info,
            log_progress,
        )
