from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from mglc.data import load_multiview_dataset
from mglc.metrics import evaluate_clustering
from mglc.model import MGLC
from mglc.utils import resolve_data_path
from train import move_views, predict


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained MGLC checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["cfg"]
    if args.data:
        cfg["data"]["path"] = args.data
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    dataset = load_multiview_dataset(
        resolve_data_path(cfg["data"]["path"], cfg["data"].get("root")),
        views_key=cfg["data"].get("views_key"),
        labels_key=cfg["data"].get("labels_key"),
        normalize=cfg["data"].get("normalize", "standard"),
    )
    if dataset.num_clusters is None or dataset.labels is None:
        raise ValueError("Evaluation metrics require labels in the dataset.")
    model = MGLC(dataset.input_dims, dataset.num_clusters, cfg["model"]).to(device)
    model.load_state_dict(ckpt["model"])
    loader = DataLoader(dataset, batch_size=int(cfg["train"]["batch_size"]), shuffle=False)
    pred, y = predict(model, loader, device, int(cfg["train"]["knn_k"]))
    metrics = evaluate_clustering(y, pred)
    print(" ".join(f"{k}={v:.4f}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()
