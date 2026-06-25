from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize MGLC run metrics.")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--prefix", default="BDGP_")
    parser.add_argument("--output", default="runs/bdgp_summary.csv")
    args = parser.parse_args()

    rows = []
    for run_dir in sorted(Path(args.runs_dir).glob(f"{args.prefix}*")):
        best_path = run_dir / "best_metrics.json"
        final_path = run_dir / "final_metrics.json"
        cfg_path = run_dir / "config.json"
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        best = json.loads(best_path.read_text()) if best_path.exists() else {}
        final = json.loads(final_path.read_text()) if final_path.exists() else {}
        train = cfg.get("train", {})
        model = cfg.get("model", {})
        row = {
            "run": run_dir.name,
            "seed": cfg.get("seed"),
            "backend": model.get("mamba_backend"),
            "best_epoch": best.get("epoch"),
            "best_acc": best.get("acc"),
            "best_nmi": best.get("nmi"),
            "best_pur": best.get("pur"),
            "final_acc": final.get("acc"),
            "final_nmi": final.get("nmi"),
            "final_pur": final.get("pur"),
            "lambda_fcc": train.get("lambda_fcc"),
            "lambda_scc": train.get("lambda_scc"),
            "lambda_dec": train.get("lambda_dec"),
            "lambda_balance": train.get("lambda_balance"),
            "lambda_entropy": train.get("lambda_entropy"),
            "xi": train.get("xi"),
            "knn_k": train.get("knn_k"),
            "lr": train.get("lr"),
        }
        rows.append(row)

    rows.sort(key=lambda r: (r["best_acc"] is not None, r["best_acc"] or -1), reverse=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run",
        "seed",
        "backend",
        "best_epoch",
        "best_acc",
        "best_nmi",
        "best_pur",
        "final_acc",
        "final_nmi",
        "final_pur",
        "lambda_fcc",
        "lambda_scc",
        "lambda_dec",
        "lambda_balance",
        "lambda_entropy",
        "xi",
        "knn_k",
        "lr",
    ]
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {output}")
    for row in rows[:10]:
        print(
            f"{row['run']} seed={row['seed']} "
            f"acc={row['best_acc']} nmi={row['best_nmi']} pur={row['best_pur']} "
            f"dec={row['lambda_dec']} fcc={row['lambda_fcc']} scc={row['lambda_scc']} xi={row['xi']}"
        )


if __name__ == "__main__":
    main()
