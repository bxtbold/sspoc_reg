# `sspoc-reg`: Regularized Sparse Sensor Placement Optimization for Classification

`sspoc-reg` evaluates **Sparse Sensor Placement Optimization for Classification (SSPOC)** on 10-class **MNIST** and **Fashion-MNIST**. The pipeline runs PCA via SVD, Fisher LDA, convex $\ell_{2,1}$ sparse sensor placement, and downstream LDA or MLP classification, alongside three regularization extensions:

- **SSPOC + L1** (`l1_penalty`): adds entrywise $\ell_1$ sparsity to the convex $\ell_{2,1}$ solve.
- **Spatial Min-Dist** (`spatial_min_dist`): enforces a minimum 2D Euclidean pixel spacing $d_{\min}$ during greedy selection.
- **Corr-Pairwise** (`corr_pairwise`): adds a nonconvex pairwise training-correlation penalty solved via L-BFGS-B.

## Installation

Requires Python 3.9+.

```bash
git clone https://github.com/bxtbold/sspoc_reg.git
cd sspoc_reg
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Reproducing Results

No manual dataset download is needed: on first run, `load_mnist()` and `load_fashion_mnist()` fetch `mnist_784` and `Fashion-MNIST` and cache them under `data_cache/`.

### Interactive Notebooks
For quick walkthroughs with plots using the validation-selected common defaults (`pca_rank=30`, `l1_penalty=0.001`, `d_min=1.2`, `lam=5e-3`, `beta=0.005`), run:
- `scripts/run_mnist10.ipynb`
- `scripts/run_fashion_mnist.ipynb`

### Full Benchmark & Ablation Pipeline

```bash
# 1. Cross-dataset validation sweep & held-out test metrics (MNIST + Fashion-MNIST, 3 seeds)
python scripts/run_common_ablations.py

# 2. 5-seed MNIST diagnostic ablations (formulation, refit vs. retrain, d_min sweep, base-score controls)
python scripts/run_ablations.py

# 3. 5-seed MNIST k=40 test-time corruption robustness benchmark
python scripts/run_mnist10.py --config configs/mnist10.yaml --skip-benchmark

# 4. Compute Full/Random baselines, generate summary figures, and print Tables I & II
python scripts/build_report_assets.py
```

All generated CSVs are written under `outputs/` and summary figures under `report/figures/`.
