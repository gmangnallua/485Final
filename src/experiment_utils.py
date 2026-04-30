"""
Defines the experiment evaluator class and helper functions for running experiments in the notebooks/experiments.ipynb file.

These functions are held out from the notebook to keep evaluation clean and interpretable.

Documentation: https://scikit-learn.org/stable/modules/model_evaluation.html
"""

from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve

from config import load_config, resolve_project_path
from dataset import build_dataset, make_windows, window_binary_labels
from metrics import evaluate_binary, reconstruction_errors
from model import LSTMAutoencoder
from utils import ensure_artifact_dirs, predict_np, save_json


def holdout_clean_rows(clean_csv: Path, train_ratio: float, val_ratio: float) -> pd.DataFrame:
    clean = pd.read_csv(clean_csv).copy()
    split_start = int(round(len(clean) * (train_ratio + val_ratio)))
    holdout = clean.iloc[split_start:].copy()
    if len(holdout) == 0:
        raise ValueError("No clean holdout rows after train/val split.")
    holdout["is_anomaly"] = 0
    return holdout


def mix_with_clean_holdout(
    anom_df: pd.DataFrame, clean_holdout_df: pd.DataFrame, sequence_length: int, ratio: float = 0.30, seed: int = 42
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    anom = anom_df.copy()
    clean = clean_holdout_df.copy()
    anom["is_anomaly"] = 1
    clean["is_anomaly"] = 0

    n_anom = len(anom)
    n_clean = max(int(round(n_anom * (1.0 - ratio) / ratio)), 1)
    if len(clean) >= n_clean:
        clean_sample = clean.sample(n=n_clean, random_state=seed).sort_index()
    else:
        idx = rng.integers(0, len(clean), size=n_clean)
        clean_sample = clean.iloc[idx].copy().reset_index(drop=True)

    block = max(sequence_length, 1)
    anom_blocks = [anom.iloc[i : i + block] for i in range(0, len(anom), block)]
    clean_blocks = [clean_sample.iloc[i : i + block] for i in range(0, len(clean_sample), block)]

    mixed_blocks = []
    i = j = 0
    while i < len(anom_blocks) or j < len(clean_blocks):
        take_anom = (rng.random() < ratio and i < len(anom_blocks)) or j >= len(clean_blocks)
        if take_anom:
            mixed_blocks.append(anom_blocks[i])
            i += 1
        else:
            mixed_blocks.append(clean_blocks[j])
            j += 1
    return pd.concat(mixed_blocks, ignore_index=True)



class ExperimentEvaluator:
    def __init__(self, config_path: str):
        self.cfg = load_config(config_path)
        artifact_dirs = ensure_artifact_dirs(resolve_project_path(self.cfg.data.output_dir))
        self.out_root = artifact_dirs["results_metrics_dir"]
        self.fig_root = artifact_dirs["results_figures_dir"]

        model_path = artifact_dirs["model_dir"] / "model.pt"
        scaler_path = artifact_dirs["model_dir"] / "scaler.joblib"
        results_path = self.out_root / "results.json"
        if not model_path.exists():
            raise FileNotFoundError("Run training first: python src/train.py")

        self.base_threshold = float(json.loads(results_path.read_text(encoding="utf-8"))["threshold"])
        self.scaler = joblib.load(scaler_path) if (self.cfg.data.normalize and scaler_path.exists()) else None

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = LSTMAutoencoder(
            input_size=len(self.cfg.data.feature_columns),
            hidden_size=self.cfg.train.hidden_size,
            latent_size=self.cfg.train.latent_size,
            num_layers=self.cfg.train.num_layers,
            dropout=self.cfg.train.dropout,
        ).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))

    def _save_confusion(self, y_true: np.ndarray, y_pred: np.ndarray, scenario_name: str, cmap: str, title_suffix: str) -> Path:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(4.5, 4.0))
        ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1]).plot(ax=ax, colorbar=False, cmap=cmap)
        ax.set_title(f"{scenario_name} Confusion Matrix ({title_suffix})")
        fig.tight_layout()
        fig_path = self.fig_root / f"{scenario_name}_confusion_matrix.png"
        fig.savefig(fig_path, dpi=150)
        plt.show()
        plt.close(fig)
        return fig_path

    def _save_roc_comparison(
        self, y_true: np.ndarray, ae_scores: np.ndarray, tf_scores: np.ndarray, scenario_name: str
    ) -> Path:
        fpr_ae, tpr_ae, _ = roc_curve(y_true, ae_scores)
        fpr_tf, tpr_tf, _ = roc_curve(y_true, tf_scores)
        fig, ax = plt.subplots(figsize=(5.0, 4.0))
        ax.plot(fpr_ae, tpr_ae, label="Autoencoder", color="tab:orange")
        ax.plot(fpr_tf, tpr_tf, label="Threshold Filter", color="tab:blue")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
        ax.set_title(f"{scenario_name} ROC Curve")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig_path = self.fig_root / f"{scenario_name}_roc_comparison.png"
        fig.savefig(fig_path, dpi=150)
        plt.show()
        plt.close(fig)
        return fig_path

    def _build_eval_windows(self, input_csv: Path):
        try:
            ds_kwargs = dict(
                input_csv=str(input_csv),
                feature_columns=self.cfg.data.feature_columns,
                label_column=self.cfg.data.label_column,
                sequence_length=self.cfg.data.sequence_length,
                stride=self.cfg.data.stride,
                train_ratio=self.cfg.data.train_ratio,
                val_ratio=self.cfg.data.val_ratio,
                normalize=self.cfg.data.normalize,
            )
            if self.scaler is not None:
                ds_kwargs["external_scaler"] = self.scaler
            ds = build_dataset(**ds_kwargs)
            return ds.test_x, ds.test_y
        except ValueError:
            frame = pd.read_csv(input_csv)
            x = frame[self.cfg.data.feature_columns].to_numpy(dtype=np.float32)
            windows_x = make_windows(x, self.cfg.data.sequence_length, self.cfg.data.stride)
            if self.scaler is not None:
                shape = windows_x.shape
                windows_x = self.scaler.transform(windows_x.reshape(-1, shape[-1])).astype(np.float32).reshape(shape)
            labels = frame[self.cfg.data.label_column].to_numpy(dtype=np.int64)
            windows_y = window_binary_labels(labels, self.cfg.data.sequence_length, self.cfg.data.stride)
            return windows_x, windows_y

    def score_autoencoder_csv(self, input_csv: Path, scenario_name: str, cmap: str = "YlOrBr") -> dict:
        test_x, test_y = self._build_eval_windows(input_csv)
        pred = predict_np(self.model, test_x, device=self.device)
        errors = reconstruction_errors(test_x, pred, diff_error_weight=self.cfg.train.diff_error_weight)
        y_pred = (errors > self.base_threshold).astype(np.int64)
        metrics = evaluate_binary(test_y, y_pred, errors)
        save_json(self.out_root / f"{scenario_name} Autoencoder_metrics.json", metrics)
        np.save(self.out_root / f"{scenario_name} Autoencoder_errors.npy", errors)
        fig_path = self._save_confusion(test_y, y_pred, scenario_name + " Autoencoder", cmap, "Autoencoder")
        print(scenario_name, metrics)
        print("Saved confusion matrix to:", fig_path)
        return metrics

    def score_threshold_filter_csv(
        self, input_csv: Path, scenario_name: str, threshold_filter_thresholds: dict, cmap: str = "Blues"
    ) -> dict:
        frame = pd.read_csv(input_csv)
        x = frame[self.cfg.data.feature_columns].to_numpy(dtype=np.float32)
        windows_x = make_windows(x, self.cfg.data.sequence_length, self.cfg.data.stride)
        labels = frame[self.cfg.data.label_column].to_numpy(dtype=np.int64)
        windows_y = window_binary_labels(labels, self.cfg.data.sequence_length, self.cfg.data.stride)

        n = len(windows_x)
        val_end = int(round(n * (self.cfg.data.train_ratio + self.cfg.data.val_ratio)))
        windows_x = windows_x[val_end:]
        windows_y = windows_y[val_end:]

        lx = self.cfg.data.feature_columns.index("linear_x")
        az = self.cfg.data.feature_columns.index("angular_z")
        lxd = self.cfg.data.feature_columns.index("linear_x_delta")
        azd = self.cfg.data.feature_columns.index("angular_z_delta")
        rule_hits = (
            (np.abs(windows_x[:, :, lx]).max(axis=1) > threshold_filter_thresholds["linear_x_abs"])
            | (np.abs(windows_x[:, :, az]).max(axis=1) > threshold_filter_thresholds["angular_z_abs"])
            | (np.abs(windows_x[:, :, lxd]).max(axis=1) > threshold_filter_thresholds["linear_x_delta_abs"])
            | (np.abs(windows_x[:, :, azd]).max(axis=1) > threshold_filter_thresholds["angular_z_delta_abs"])
        )
        y_pred = rule_hits.astype(np.int64)
        scores = rule_hits.astype(np.float32)

        metrics = evaluate_binary(windows_y, y_pred, scores)
        save_json(self.out_root / f"{scenario_name} Threshold Filter_metrics.json", metrics)
        fig_path = self._save_confusion(windows_y, y_pred, scenario_name + " Threshold Filter", cmap, "Threshold Filter")
        print(scenario_name, metrics)
        print("Saved confusion matrix:", fig_path)
        return metrics

    def compare_roc_curves_csv(self, input_csv: Path, scenario_name: str, threshold_filter_thresholds: dict) -> Path:
        test_x, test_y = self._build_eval_windows(input_csv)
        pred = predict_np(self.model, test_x, device=self.device)
        ae_scores = reconstruction_errors(test_x, pred, diff_error_weight=self.cfg.train.diff_error_weight)

        frame = pd.read_csv(input_csv)
        x = frame[self.cfg.data.feature_columns].to_numpy(dtype=np.float32)
        windows_x = make_windows(x, self.cfg.data.sequence_length, self.cfg.data.stride)
        labels = frame[self.cfg.data.label_column].to_numpy(dtype=np.int64)
        windows_y = window_binary_labels(labels, self.cfg.data.sequence_length, self.cfg.data.stride)
        n = len(windows_x)
        val_end = int(round(n * (self.cfg.data.train_ratio + self.cfg.data.val_ratio)))
        windows_x = windows_x[val_end:]
        windows_y = windows_y[val_end:]

        lx = self.cfg.data.feature_columns.index("linear_x")
        az = self.cfg.data.feature_columns.index("angular_z")
        lxd = self.cfg.data.feature_columns.index("linear_x_delta")
        azd = self.cfg.data.feature_columns.index("angular_z_delta")
        tf_scores = (
            (np.abs(windows_x[:, :, lx]).max(axis=1) > threshold_filter_thresholds["linear_x_abs"])
            | (np.abs(windows_x[:, :, az]).max(axis=1) > threshold_filter_thresholds["angular_z_abs"])
            | (np.abs(windows_x[:, :, lxd]).max(axis=1) > threshold_filter_thresholds["linear_x_delta_abs"])
            | (np.abs(windows_x[:, :, azd]).max(axis=1) > threshold_filter_thresholds["angular_z_delta_abs"])
        ).astype(np.float32)

        if len(np.unique(test_y)) < 2 or len(np.unique(windows_y)) < 2:
            raise ValueError("ROC curve requires both normal and anomaly labels in evaluation data.")
        if len(test_y) != len(windows_y):
            raise ValueError("Autoencoder and threshold-filter windows are not aligned.")

        fig_path = self._save_roc_comparison(test_y, ae_scores, tf_scores, scenario_name)
        print("Saved ROC comparison curve to:", fig_path)
        return fig_path

