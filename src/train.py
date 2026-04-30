"""
This script trains the autoencoder model and saves the model and results to a json file in /results

The model is defined in src/model.py
The dataset is defined in src/dataset.py
The metrics are defined in src/metrics.py
The utils are defined in src/utils.py

Inputs: Processed labeled clean csv file in data/labeled/clean
Outputs: Model and results in the results directory
run with: python src/train.py
"""

import argparse
import time
import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from config import DEFAULT_CONFIG_PATH, load_config, resolve_project_path
from dataset import build_dataset
from metrics import choose_threshold, reconstruction_errors
from model import LSTMAutoencoder
from utils import ensure_artifact_dirs, predict_np, save_json, set_seed, to_loader


def _reconstruction_loss(pred: torch.Tensor, xb: torch.Tensor, criterion: nn.Module, diff_loss_weight: float) -> torch.Tensor:
    loss = criterion(pred, xb)
    if diff_loss_weight > 0.0 and xb.size(1) >= 2:
        pred_diff = pred[:, 1:, :] - pred[:, :-1, :]
        xb_diff = xb[:, 1:, :] - xb[:, :-1, :]
        loss = loss + diff_loss_weight * criterion(pred_diff, xb_diff)
    return loss


def run_training(config_path: str | None = None, quiet: bool = False) -> dict:
    cfg = load_config(config_path or str(DEFAULT_CONFIG_PATH))
    set_seed(cfg.train.seed)
    artifact_dirs = ensure_artifact_dirs(resolve_project_path(cfg.data.output_dir))

    clean_csv = resolve_project_path(cfg.preprocess.processed_clean_csv)
    data = build_dataset(
        input_csv=str(clean_csv),
        feature_columns=cfg.data.feature_columns,
        label_column=None,
        sequence_length=cfg.data.sequence_length,
        stride=cfg.data.stride,
        train_ratio=cfg.data.train_ratio,
        val_ratio=cfg.data.val_ratio,
        normalize=cfg.data.normalize,
    )

    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")
    model = LSTMAutoencoder(
        input_size=len(cfg.data.feature_columns),
        hidden_size=cfg.train.hidden_size,
        latent_size=cfg.train.latent_size,
        num_layers=cfg.train.num_layers,
        dropout=cfg.train.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.train.lr)
    criterion = nn.MSELoss()
    train_loader = to_loader(data.train_x, cfg.train.batch_size, shuffle=True)

    history = {"train_loss": []}
    for _ in range(cfg.train.epochs):
        model.train()
        running = 0.0
        for (xb,) in train_loader:
            xb = xb.to(device)
            pred = model(xb)
            loss = _reconstruction_loss(pred, xb, criterion, cfg.train.diff_loss_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * len(xb)
        history["train_loss"].append(running / len(data.train_x))
        if not quiet:
            print(f"Epoch loss: {history['train_loss'][-1]:.6f}")

    t0 = time.perf_counter()
    train_pred = predict_np(model, data.train_x, device=device)
    inference_s = time.perf_counter() - t0
    train_errors = reconstruction_errors(data.train_x, train_pred, diff_error_weight=cfg.train.diff_error_weight)
    threshold = choose_threshold(train_errors, cfg.train.threshold_quantile)

    torch.save(model.state_dict(), artifact_dirs["model_dir"] / "model.pt")
    if data.scaler is not None:
        joblib.dump(data.scaler, artifact_dirs["model_dir"] / "scaler.joblib")
    results = {
        "threshold": threshold,
        "threshold_quantile": float(cfg.train.threshold_quantile),
        "inference_time_ms_per_sample_train": (inference_s / max(len(data.train_x), 1)) * 1000.0,
        "history": history,
    }
    save_json(artifact_dirs["results_metrics_dir"] / "results.json", results)
    plt.figure(figsize=(6, 4))
    plt.plot(history["train_loss"])
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.savefig(artifact_dirs["results_figures_dir"] / "train_loss_curve.png", dpi=150)
    plt.close()
    np.save(artifact_dirs["results_metrics_dir"] / "train_errors.npy", train_errors)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", nargs="?", default=str(DEFAULT_CONFIG_PATH)) ## config arg allows for training on custom saved config files
    parser.add_argument("--quiet", action="store_true") ##suppress print statements
    args = parser.parse_args()
    run_training(args.config, args.quiet)
