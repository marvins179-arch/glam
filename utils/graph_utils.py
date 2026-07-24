from __future__ import annotations

import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch


def to_csr(adjacency):
    if isinstance(adjacency, (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)):
        nodes = list(adjacency.nodes())
        mapping = {node: index for index, node in enumerate(nodes)}
        graph = nx.relabel_nodes(nx.Graph(adjacency), mapping, copy=True)
        if hasattr(nx, "to_scipy_sparse_array"):
            matrix = nx.to_scipy_sparse_array(
                graph,
                nodelist=range(len(nodes)),
                format="csr",
                dtype=np.float32,
            )
        else:
            matrix = nx.to_scipy_sparse_matrix(
                graph,
                nodelist=range(len(nodes)),
                format="csr",
                dtype=np.float32,
            )
        return sp.csr_matrix(matrix), nodes

    if sp.issparse(adjacency):
        matrix = adjacency.tocsr().astype(np.float32)
        return matrix, list(range(matrix.shape[0]))

    if torch.is_tensor(adjacency):
        value = adjacency.detach().cpu()
        if value.layout == torch.sparse_coo:
            value = value.coalesce()
            indices = value.indices().numpy()
            data = value.values().numpy()
            matrix = sp.coo_matrix(
                (data, (indices[0], indices[1])),
                shape=tuple(value.shape),
            ).tocsr()
        elif value.layout in {
            getattr(torch, "sparse_csr", object()),
            getattr(torch, "sparse_csc", object()),
            getattr(torch, "sparse_bsr", object()),
            getattr(torch, "sparse_bsc", object()),
        }:
            matrix = sp.csr_matrix(value.to_dense().numpy())
        else:
            matrix = sp.csr_matrix(value.numpy())
        return matrix.astype(np.float32), list(range(matrix.shape[0]))

    matrix = sp.csr_matrix(np.asarray(adjacency))
    return matrix.astype(np.float32), list(range(matrix.shape[0]))


def prepare_adjacency(adjacency):
    matrix, node_order = to_csr(adjacency)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency must be a square matrix")
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.data[:] = 1.0
    matrix = matrix.maximum(matrix.T).tocsr()
    matrix = sp.triu(matrix, k=1, format="csr")
    matrix = (matrix + matrix.T).tocsr()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    matrix.data[:] = 1.0
    return matrix, node_order
