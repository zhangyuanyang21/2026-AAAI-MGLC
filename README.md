# MGLC Reproduction

This repository is a PyTorch reproduction of **Mamba-Driven Multi-View Discriminative Clustering via Global-Local Cross-View Sequence Modeling**.

## Repository Status

The original implementation was lost because the previous server failed and the code could not be recovered. This repository is therefore a reimplementation reconstructed from the paper, appendix, and experimental descriptions.

Due to limited time, we have currently completed and tuned the reproduction only for the **BDGP** dataset.

Configurations for the other datasets are provided as initial templates, but they have not yet been fully tuned or verified. Reproducing results on Mfeat, HW, WebKB, NoisyMNIST, YouTubeFace, Aloideep, and 100leaves will require further dataset-specific debugging and hyperparameter adjustment.

## Paper Summary

MGLC is an end-to-end multi-view clustering framework. Given `V` views of the same `N` samples, each view is encoded by a dedicated autoencoder into a latent representation `Z^v`. The method then constructs three kinds of sequences:

- **View sequence** `Z_view in R^{N x V x d}` for cross-view correspondence modeling.
- **Sample sequence** `Z_sample in R^{V x N x d}` for global sample-structure modeling.
- **Neighborhood sequence** `Z_knn in R^{V x N x K x d}` for local KNN-structure modeling.

These sequences are processed by Mamba-style sequence blocks. Global and local structural representations are added, then fused with the cross-view representation by **Cross-Mamba Fusion**, which uses dynamic weights from the cross-view state to modulate cross-view and global-local state outputs.

The training objective follows the paper:

```text
L = L_REC + lambda_1 * L_FCC + lambda_2 * L_SCC
```

- `L_REC`: per-view autoencoder reconstruction loss.
- `L_FCC`: pseudo-label graph guided feature-level calibration contrastive loss.
- `L_SCC`: semantic-level calibration loss, combining category contrastive learning and high-confidence KL refinement.

Training follows the reported setup: 200 reconstruction warmup epochs, then 100 joint-training epochs, Adam with learning rate `3e-4`, batch size `256`, `K=8`, `xi=0.8`, `lambda_1=lambda_2=1`.

For stable reproduction without `mamba-ssm`, the default config enables KMeans initialization of the clustering head after AE warmup, DEC-style self-training, and a small anti-collapse regularization (`lambda_balance`, `lambda_entropy`). The experimental cross-view contrastive warmup and pseudo-label CE are available as `lambda_pre_contrast` and `lambda_pseudo`, but default to `0` because they hurt the current BDGP run.

## Implementation Notes

The paper specifies Mamba module data flow but does not provide source code or all layer hyperparameters. This reproduction therefore:

- Uses `mamba-ssm` automatically when installed.
- Falls back to an internal Mamba-style selective state-space block when `mamba-ssm` is unavailable.
- Uses configurable MLP autoencoders with default hidden layers `[500, 500]` and latent dimension `128`.
- Predicts final clusters directly with `argmax(Q)` as described in Eq. 26, without k-means post-processing.
- Supports ablations through config flags: `use_cvl`, `use_gsm`, `use_lsm`, and `use_cmf`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional official Mamba backend:

```bash
pip install mamba-ssm
```

If the server uses `torch 1.12.1+cu113`, `mamba-ssm` and `causal-conv1d` usually cannot be installed because they require CUDA 11.6+. Use the CUDA-free mixer fallback:

```bash
python train.py --config configs/bdgp.yaml configs/server_cu113.yaml
```

To search for a better BDGP result after the baseline reaches around 96%, run the seed sweep first:

```bash
bash scripts/sweep_bdgp_seeds.sh
```

Then inspect the summary:

```bash
python scripts/summarize_runs.py --runs-dir runs/sweep_bdgp --prefix BDGP_ --output runs/sweep_bdgp_summary.csv
```

For a wider but slower local hyperparameter sweep:

```bash
bash scripts/sweep_bdgp.sh
```

The tuned BDGP reproduction entry is:

```bash
bash scripts/run_bdgp.sh
```

Details are in `BDGP_REPRO.md`.

## Data Format

On your server, this code is expected at:

```text
/root/autodl-tmp/zyy/MGLC-main
```

and datasets are expected under:

```text
/root/autodl-tmp/zyy/data
```

This is the default `data.root` in `configs/default.yaml`. You can override it with `--data-root` or the `MGLC_DATA_ROOT` environment variable.

Dataset filenames may be placed directly under the data root, for example:

```text
/root/autodl-tmp/zyy/data/BDGP.mat
/root/autodl-tmp/zyy/data/Mfeat.mat
/root/autodl-tmp/zyy/data/HW.mat
/root/autodl-tmp/zyy/data/WebKB.mat
```

The loader supports `.mat`, `.npz`, `.pkl`, and common multi-view keys such as `X`, `data`, `features`, `views`, `X_list`, plus label keys such as `Y`, `labels`, `gt`, `truth`. If your file uses custom keys, set them in the config:

```yaml
data:
  root: /root/autodl-tmp/zyy/data
  path: custom.mat
  views_key: X
  labels_key: Y
```

## Train

```bash
cd /root/autodl-tmp/zyy/MGLC-main
python train.py --config configs/bdgp.yaml
```

The training log prints `used_clusters` and `pred_counts`. If `used_clusters=1/C`, the run has collapsed into a single cluster and should not be trusted.
After warmup, the log also prints `Updated pseudo labels ... counts=[...]`. For BDGP, a healthy run should use all 5 clusters and should not have one pseudo cluster consuming almost all samples.

If the data root is different:

```bash
python train.py --config configs/bdgp.yaml --data-root /path/to/data
python train.py --config configs/bdgp.yaml --data /path/to/data/BDGP.mat
```

Convenience scripts:

```bash
bash scripts/run_bdgp.sh
bash scripts/run_mfeat.sh
bash scripts/run_hw.sh
bash scripts/run_webkb.sh
```

Only the BDGP configuration has been tuned and verified in the current reproduced codebase. Scripts and configs for the other datasets are retained for future experiments and should be treated as starting points rather than final reproduction settings.

Outputs are saved under `runs/<dataset>_<timestamp>/`, including `config.json`, `history.json`, `best.pt`, `last.pt`, and `final_metrics.json`.

Ablation configs can be stacked after a dataset config:

```bash
python train.py --config configs/hw.yaml configs/ablation_wo_cvl.yaml
python train.py --config configs/webkb.yaml configs/ablation_wo_cmf.yaml
```

## Evaluate

```bash
python evaluate.py --checkpoint runs/BDGP_YYYYMMDD_HHMMSS/best.pt
```

Metrics are ACC, NMI, and PUR, matching the paper.
