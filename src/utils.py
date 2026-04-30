"""
Defines utils to help set seed, convert to a loader, predict arrays, save json, and ensure artifact directories.
Seperate for reuse and organization.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_loader(x: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    tensor = torch.from_numpy(x).float()
    return DataLoader(TensorDataset(tensor), batch_size=batch_size, shuffle=shuffle)


def predict_np(model: torch.nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        batch = torch.from_numpy(x).float().to(device)
        return model(batch).cpu().numpy()


def save_json(path: str | Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def ensure_artifact_dirs(output_dir: str | Path) -> dict[str, Path]:
    out_dir = Path(output_dir)
    model_dir = out_dir / "models"
    results_metrics_dir = out_dir / "results" / "metrics"
    results_figures_dir = out_dir / "results" / "figures"
    model_dir.mkdir(parents=True, exist_ok=True)
    results_metrics_dir.mkdir(parents=True, exist_ok=True)
    results_figures_dir.mkdir(parents=True, exist_ok=True)
    return {
        "out_dir": out_dir,
        "model_dir": model_dir,
        "results_metrics_dir": results_metrics_dir,
        "results_figures_dir": results_figures_dir,
    }
