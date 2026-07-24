# GLAM

This repository contains the currently released preprocessing and utility components associated with GLAM, including link-prediction splitting and negative sampling, heuristic evaluation, connected-node sampling, and sectional-curvature computation.

## Environment

```bash
conda env create -f environment.yml
conda activate glam
```

## Sectional Curvature

To compute sectional curvature for node classification:

```bash
python run_sectional_curvature.py \
  --dataset cora \
  --task nc \
  --backend standard
```

To compute sectional curvature for link prediction:

```bash
python run_sectional_curvature.py \
  --dataset cora \
  --task lp \
  --split-seed 1234 \
  --backend precompute \
  --cache-dir cache/curvature
```

For link prediction, the training graph is constructed only from training positive edges, and sectional curvature is computed on this training graph.

Generated curvature results are saved under `outputs/`.

## Main Components

- `utils/link_prediction.py`: link-prediction splitting and negative sampling.
- `utils/eval_utils.py`: CN, AA, RA, AUC, AP, and F1 utilities.
- `utils/sectional_curvature.py`: standard sectional-curvature implementation.
- `utils/sectional_curvature_precompute.py`: blockwise implementation with optional caching.
- `utils/connected_neighbor_sampling.py`: connected-node sampling utilities.
