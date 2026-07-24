from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from urllib.request import urlretrieve

import networkx as nx
import numpy as np

from utils.link_prediction import prepare_link_prediction_data
from utils.sectional_curvature import estimate_sectional_curvature
from utils.sectional_curvature_precompute import estimate_sectional_curvature_precomputed


def parse_candidate_samples(value):
    text = str(value).strip().lower()
    if text in {"none", "all", "full"}:
        return None
    result = int(text)
    if result <= 0:
        raise argparse.ArgumentTypeError("candidate samples must be positive or none")
    return result


def ensure_graph_file(dataset, data_dir):
    path = Path(data_dir) / dataset / f"ind.{dataset}.graph"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://raw.githubusercontent.com/kimiyoung/planetoid/master/data/ind.{dataset}.graph"
    urlretrieve(url, path)
    return path


def load_graph(dataset, data_dir):
    path = ensure_graph_file(dataset, data_dir)
    with path.open("rb") as handle:
        graph_data = pickle.load(handle, encoding="latin1")
    return nx.from_dict_of_lists(graph_data)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cora", "citeseer", "pubmed"], default="cora")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--task", choices=["nc", "lp"], default="nc")
    parser.add_argument("--backend", choices=["standard", "precompute"], default="standard")
    parser.add_argument("--num-plane-samples", type=int, default=20)
    parser.add_argument("--candidate-samples", type=parse_candidate_samples, default=None)
    parser.add_argument("--min-degree", type=int, default=2)
    parser.add_argument("--curvature-seed", type=int, default=1234)
    parser.add_argument("--split-seed", type=int, default=1234)
    parser.add_argument("--val-prop", type=float, default=0.05)
    parser.add_argument("--test-prop", type=float, default=0.10)
    parser.add_argument("--distance-chunk-size", type=int, default=512)
    parser.add_argument("--distance-dtype", choices=["int16", "int32"], default="int16")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--force-recompute", action="store_true")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()
    graph = load_graph(args.dataset, args.data_dir)
    if args.task == "nc":
        task_adjacency = graph
        original_node_order = list(graph.nodes())
    else:
        split = prepare_link_prediction_data(
            graph,
            val_prop=args.val_prop,
            test_prop=args.test_prop,
            seed=args.split_seed,
        )
        task_adjacency = split["adj_train"]
        original_node_order = split["node_order"]
    common = {
        "num_plane_samples": args.num_plane_samples,
        "seed": args.curvature_seed,
        "candidate_samples": args.candidate_samples,
        "min_degree": args.min_degree,
        "return_valid_mask": True,
        "return_info": True,
    }
    if args.backend == "standard":
        curvature, _, valid_mask, info = estimate_sectional_curvature(
            task_adjacency,
            **common,
        )
    else:
        cache_dir = None
        if args.cache_dir is not None:
            run_name = f"{args.dataset}_{args.task}"
            if args.task == "lp":
                run_name += f"_split{args.split_seed}"
            cache_dir = Path(args.cache_dir) / run_name
        curvature, _, valid_mask, info = estimate_sectional_curvature_precomputed(
            task_adjacency,
            distance_chunk_size=args.distance_chunk_size,
            distance_dtype=args.distance_dtype,
            cache_dir=cache_dir,
            force_recompute=args.force_recompute,
            log_progress=not args.quiet,
            **common,
        )
    run_name = f"{args.dataset}_{args.task}"
    if args.task == "lp":
        run_name += f"_split{args.split_seed}"
    output_dir = Path(args.output_dir) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    curvature_path = output_dir / "curvature.npy"
    valid_mask_path = output_dir / "valid_mask.npy"
    node_order_path = output_dir / "node_order.npy"
    np.save(curvature_path, curvature)
    np.save(valid_mask_path, valid_mask)
    np.save(node_order_path, np.asarray(original_node_order, dtype=object))
    print(f"dataset={args.dataset}")
    print(f"task={args.task}")
    print(f"backend={info['backend']}")
    print(f"nodes={info['num_nodes']}")
    print(f"undirected_edges={info['num_undirected_edges']}")
    print(f"valid_nodes={info['valid_nodes']}")
    if "distance_cache_hit" in info:
        print(f"distance_cache_hit={info['distance_cache_hit']}")
        print(f"curvature_cache_hit={info['curvature_cache_hit']}")
        print(f"elapsed_seconds={info['current_call_seconds']:.6f}")
    else:
        print(f"elapsed_seconds={info['total_seconds']:.6f}")
    valid_values = curvature[valid_mask]
    print(f"curvature_shape={curvature.shape}")
    if valid_values.size > 0:
        print(f"curvature_valid_mean={float(valid_values.mean()):.6f}")
        print(f"curvature_valid_min={float(valid_values.min()):.6f}")
        print(f"curvature_valid_max={float(valid_values.max()):.6f}")
    print(f"curvature_file={curvature_path}")
    print(f"valid_mask_file={valid_mask_path}")
    print(f"node_order_file={node_order_path}")


if __name__ == "__main__":
    main()
