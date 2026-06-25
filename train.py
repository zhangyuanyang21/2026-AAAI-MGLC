from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from mglc.data import load_multiview_dataset
from mglc.losses import cross_view_instance_contrastive_loss, reconstruction_loss, total_mglc_loss
from mglc.metrics import evaluate_clustering
from mglc.model import MGLC
from mglc.utils import (
    AverageMeter,
    get_device,
    load_config,
    resolve_data_path,
    resolve_output_dir,
    save_json,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MGLC for multi-view clustering.")
    parser.add_argument("--config", type=str, nargs="+", default=["configs/default.yaml"])
    parser.add_argument("--data", type=str, default=None, help="Override data.path.")
    parser.add_argument("--data-root", type=str, default=None, help="Root directory containing dataset files.")
    parser.add_argument("--clusters", type=int, default=None, help="Required when labels are unavailable.")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--pretrain-epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--xi", type=float, default=None)
    parser.add_argument("--knn-k", type=int, default=None)
    parser.add_argument("--lambda-fcc", type=float, default=None)
    parser.add_argument("--lambda-scc", type=float, default=None)
    parser.add_argument("--lambda-dec", type=float, default=None)
    parser.add_argument("--lambda-balance", type=float, default=None)
    parser.add_argument("--lambda-entropy", type=float, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--early-stop-patience", type=int, default=None)
    return parser.parse_args()


def move_views(xs: list[torch.Tensor], device: torch.device) -> list[torch.Tensor]:
    return [x.to(device, non_blocking=True) for x in xs]


@torch.no_grad()
def predict(model: MGLC, loader: DataLoader, device: torch.device, knn_k: int) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, labels = [], []
    for xs, y, _ in loader:
        xs = move_views(xs, device)
        out = model(xs, knn_k=knn_k)
        preds.append(torch.argmax(out["q"], dim=1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(preds), np.concatenate(labels)


def run_epoch(
    model: MGLC,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    cfg: dict,
    pretrain: bool,
    pseudo_labels: torch.Tensor | None = None,
) -> dict[str, float]:
    model.train()
    meters = {name: AverageMeter() for name in ("loss", "rec", "pre_ctr", "fcc", "scc", "bal", "ent", "dec", "pseudo")}
    for xs, _, indices in tqdm(loader, leave=False):
        xs = move_views(xs, device)
        optimizer.zero_grad(set_to_none=True)
        out = model(xs, knn_k=int(cfg["knn_k"]))
        if pretrain:
            rec = reconstruction_loss(xs, out["recs"])
            pre_ctr = cross_view_instance_contrastive_loss(out["zs"], tau=float(cfg.get("pre_contrast_tau", 0.5)))
            loss = rec + float(cfg.get("lambda_pre_contrast", 0.0)) * pre_ctr
            logs = {
                "loss": float(loss.detach().cpu()),
                "rec": float(rec.detach().cpu()),
                "pre_ctr": float(pre_ctr.detach().cpu()),
                "fcc": 0.0,
                "scc": 0.0,
                "bal": 0.0,
                "ent": 0.0,
                "dec": 0.0,
                "pseudo": 0.0,
            }
        else:
            batch_pseudo = None
            if pseudo_labels is not None:
                batch_pseudo = pseudo_labels[indices].to(device, non_blocking=True)
            loss, logs = total_mglc_loss(
                xs,
                out,
                lambda_fcc=float(cfg["lambda_fcc"]),
                lambda_scc=float(cfg["lambda_scc"]),
                xi=float(cfg["xi"]),
                tau=float(cfg["tau"]),
                lambda_balance=float(cfg.get("lambda_balance", 0.0)),
                lambda_entropy=float(cfg.get("lambda_entropy", 0.0)),
                lambda_dec=float(cfg.get("lambda_dec", 0.0)),
                lambda_pseudo=float(cfg.get("lambda_pseudo", 0.0)),
                pseudo_targets=batch_pseudo,
            )
            logs["pre_ctr"] = 0.0
        loss.backward()
        grad_clip = float(cfg.get("grad_clip", 0.0))
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        for name, meter in meters.items():
            meter.update(logs[name], n=xs[0].size(0))
    return {name: meter.avg for name, meter in meters.items()}


@torch.no_grad()
def collect_fused_features(model: MGLC, loader: DataLoader, device: torch.device, knn_k: int) -> np.ndarray:
    model.eval()
    feats = []
    for xs, _, _ in loader:
        xs = move_views(xs, device)
        out = model(xs, knn_k=knn_k)
        feats.append(out["fused"].cpu().numpy())
    return np.concatenate(feats, axis=0)


@torch.no_grad()
def collect_latent_features(model: MGLC, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    feats = []
    for xs, _, _ in loader:
        xs = move_views(xs, device)
        zs, _ = model.encode(xs)
        feats.append(torch.stack(zs, dim=0).mean(dim=0).cpu().numpy())
    return np.concatenate(feats, axis=0)


def collect_features(model: MGLC, loader: DataLoader, device: torch.device, knn_k: int, source: str) -> np.ndarray:
    if source == "input":
        feats = []
        for xs, _, _ in loader:
            feats.append(torch.cat(xs, dim=1).numpy())
        return np.concatenate(feats, axis=0)
    if source == "latent":
        return collect_latent_features(model, loader, device)
    if source == "fused":
        return collect_fused_features(model, loader, device, knn_k=knn_k)
    raise ValueError(f"Unknown feature source: {source}")


def _last_linear(module: nn.Module) -> nn.Linear | None:
    if hasattr(module, "weight") and isinstance(getattr(module, "weight"), torch.nn.Parameter):
        return module
    if isinstance(module, nn.Linear):
        return module
    if isinstance(module, nn.Sequential):
        for layer in reversed(module):
            if isinstance(layer, nn.Linear):
                return layer
    return None


def initialize_classifier_with_kmeans(
    model: MGLC,
    loader: DataLoader,
    device: torch.device,
    num_clusters: int,
    knn_k: int,
    source: str,
) -> None:
    from sklearn.cluster import KMeans

    feats = collect_features(model, loader, device, knn_k=knn_k, source=source)
    kmeans = KMeans(n_clusters=num_clusters, n_init=20, random_state=0)
    kmeans.fit(feats)
    centers = torch.as_tensor(kmeans.cluster_centers_, dtype=torch.float32, device=device)
    centers = torch.nn.functional.normalize(centers, dim=1)
    linear = _last_linear(model.classifier)
    if linear is None or linear.weight.shape != centers.shape:
        print("Skip KMeans classifier initialization: classifier head shape is incompatible.")
        return
    with torch.no_grad():
        linear.weight.copy_(centers)
        if getattr(linear, "bias", None) is not None:
            linear.bias.zero_()
    print(f"Initialized classifier with KMeans centers from pretrained {source} features.")


def compute_pseudo_labels(
    model: MGLC,
    loader: DataLoader,
    device: torch.device,
    num_clusters: int,
    knn_k: int,
    source: str,
) -> torch.Tensor:
    from sklearn.cluster import KMeans

    feats = collect_features(model, loader, device, knn_k=knn_k, source=source)
    labels = KMeans(n_clusters=num_clusters, n_init=20, random_state=0).fit_predict(feats)
    counts = np.bincount(labels.astype(np.int64), minlength=num_clusters)
    used = int((counts > 0).sum())
    print(
        f"Updated pseudo labels from {source} features: "
        f"used_clusters={used}/{num_clusters} counts={counts.tolist()}"
    )
    return torch.as_tensor(labels, dtype=torch.long)


def diagnose_kmeans_features(
    model: MGLC,
    loader: DataLoader,
    device: torch.device,
    y: np.ndarray,
    num_clusters: int,
    knn_k: int,
) -> None:
    from sklearn.cluster import KMeans

    for source in ("input", "latent", "fused"):
        feats = collect_features(model, loader, device, knn_k=knn_k, source=source)
        pred = KMeans(n_clusters=num_clusters, n_init=20, random_state=0).fit_predict(feats)
        metrics = evaluate_clustering(y, pred)
        print(
            f"kmeans[{source}] "
            + " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            + " "
            + prediction_summary(pred, num_clusters)
        )


def prediction_summary(pred: np.ndarray, num_clusters: int) -> str:
    counts = np.bincount(pred.astype(np.int64), minlength=num_clusters)
    used = int((counts > 0).sum())
    top = " ".join(f"{i}:{c}" for i, c in enumerate(counts.tolist()) if c > 0)
    return f"used_clusters={used}/{num_clusters} pred_counts=[{top}]"


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.data:
        cfg["data"]["path"] = args.data
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.seed is not None:
        cfg["seed"] = args.seed
    overrides = {
        "epochs": args.epochs,
        "pretrain_epochs": args.pretrain_epochs,
        "lr": args.lr,
        "xi": args.xi,
        "knn_k": args.knn_k,
        "lambda_fcc": args.lambda_fcc,
        "lambda_scc": args.lambda_scc,
        "lambda_dec": args.lambda_dec,
        "lambda_balance": args.lambda_balance,
        "lambda_entropy": args.lambda_entropy,
        "eval_every": args.eval_every,
        "early_stop_patience": args.early_stop_patience,
    }
    for key, value in overrides.items():
        if value is not None:
            cfg["train"][key] = value

    seed_everything(int(cfg["seed"]))
    device = get_device(cfg["device"])
    data_path = resolve_data_path(cfg["data"]["path"], cfg["data"].get("root"))
    cfg["data"]["resolved_path"] = data_path
    cfg["output_dir"] = resolve_output_dir(cfg["output_dir"])
    print(f"Using data file: {data_path}")
    print(f"Writing outputs to: {cfg['output_dir']}")
    dataset = load_multiview_dataset(
        data_path,
        views_key=cfg["data"].get("views_key"),
        labels_key=cfg["data"].get("labels_key"),
        normalize=cfg["data"].get("normalize", "standard"),
    )
    num_clusters = args.clusters or dataset.num_clusters
    if num_clusters is None:
        raise ValueError("Number of clusters is unknown. Pass --clusters or include labels in the dataset.")

    loader = DataLoader(
        dataset,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=True,
        drop_last=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    eval_loader = DataLoader(dataset, batch_size=int(cfg["train"]["batch_size"]), shuffle=False, num_workers=0)

    model = MGLC(dataset.input_dims, int(num_clusters), cfg["model"]).to(device)
    backend_name = getattr(model.cross_mamba, "backend_name", "unknown")
    print(f"Sequence backend: {backend_name}")
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"].get("weight_decay", 0.0)),
    )

    run_dir = Path(cfg["output_dir"]) / f"{cfg['data']['name']}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg, run_dir / "config.json")

    history = []
    best_acc = -1.0
    best_metrics = None
    best_epoch = None
    pseudo_labels: torch.Tensor | None = None
    total_epochs = int(cfg["train"]["pretrain_epochs"]) + int(cfg["train"]["epochs"])
    for epoch in range(1, total_epochs + 1):
        pretrain = epoch <= int(cfg["train"]["pretrain_epochs"])
        logs = run_epoch(model, loader, optimizer, device, cfg["train"], pretrain=pretrain, pseudo_labels=pseudo_labels)
        if epoch == int(cfg["train"]["pretrain_epochs"]) and cfg["train"].get("init_classifier", "none") == "kmeans":
            initialize_classifier_with_kmeans(
                model,
                eval_loader,
                device,
                int(num_clusters),
                int(cfg["train"]["knn_k"]),
                str(cfg["train"].get("init_features", "latent")),
            )
            pseudo_labels = compute_pseudo_labels(
                model,
                eval_loader,
                device,
                int(num_clusters),
                int(cfg["train"]["knn_k"]),
                str(cfg["train"].get("pseudo_label_source", "latent")),
            )
        elif not pretrain and int(cfg["train"].get("pseudo_update_interval", 0)) > 0:
            interval = int(cfg["train"]["pseudo_update_interval"])
            if (epoch - int(cfg["train"]["pretrain_epochs"])) % interval == 0:
                pseudo_labels = compute_pseudo_labels(
                    model,
                    eval_loader,
                    device,
                    int(num_clusters),
                    int(cfg["train"]["knn_k"]),
                    str(cfg["train"].get("pseudo_label_source", "latent")),
                )
        row = {"epoch": epoch, "stage": "pretrain" if pretrain else "joint", **logs}
        if dataset.labels is not None and (epoch % int(cfg["train"]["eval_every"]) == 0 or epoch == total_epochs):
            pred, y = predict(model, eval_loader, device, int(cfg["train"]["knn_k"]))
            metrics = evaluate_clustering(y, pred)
            if cfg["train"].get("diagnose_kmeans", False) and epoch in (
                int(cfg["train"]["pretrain_epochs"]),
                total_epochs,
            ):
                diagnose_kmeans_features(model, eval_loader, device, y, int(num_clusters), int(cfg["train"]["knn_k"]))
            row.update(metrics)
            metric_text = " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            print(
                f"epoch={epoch:03d} stage={row['stage']} loss={logs['loss']:.4f} "
                f"{metric_text} {prediction_summary(pred, int(num_clusters))}"
            )
            if cfg["train"].get("save_best", True) and metrics["acc"] > best_acc:
                best_acc = metrics["acc"]
                best_metrics = metrics
                best_epoch = epoch
                torch.save({"model": model.state_dict(), "cfg": cfg, "metrics": metrics}, run_dir / "best.pt")
                save_json({"epoch": best_epoch, **best_metrics}, run_dir / "best_metrics.json")
            patience = int(cfg["train"].get("early_stop_patience", 0))
            if patience > 0 and best_epoch is not None and epoch > int(cfg["train"]["pretrain_epochs"]):
                if epoch - best_epoch >= patience:
                    row["early_stop"] = True
                    history.append(row)
                    save_json({"history": history}, run_dir / "history.json")
                    print(f"early stopping at epoch={epoch}; best epoch={best_epoch}")
                    break
        else:
            print(f"epoch={epoch:03d} stage={row['stage']} loss={logs['loss']:.4f} rec={logs['rec']:.4f}")
        history.append(row)
        save_json({"history": history}, run_dir / "history.json")

    torch.save({"model": model.state_dict(), "cfg": cfg}, run_dir / "last.pt")
    if dataset.labels is not None:
        pred, y = predict(model, eval_loader, device, int(cfg["train"]["knn_k"]))
        metrics = evaluate_clustering(y, pred)
        save_json(metrics, run_dir / "final_metrics.json")
        print("final", " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        if best_metrics is not None:
            print(
                f"best epoch={best_epoch} "
                + " ".join(f"{k}={v:.4f}" for k, v in best_metrics.items())
            )
    print(f"outputs saved to {run_dir}")


if __name__ == "__main__":
    main()
