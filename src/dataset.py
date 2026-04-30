"""
Defines the dataset used for training the model and is called to build windowed datasets for training, validation, and testing.
build_dataset breaks down the data into windows based on config parameters, labels and scales the data, and splits the data into training, validation, and testing sets.

Documentation: https://pytorch.org/docs/stable/data.html
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# dataclass to store the computed dataset arrays, kept seperate to keep stored data dataclasses seperate from config dataclasses
@dataclass
class WindowedDataset:
    train_x: np.ndarray
    val_x: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray | None
    scaler: StandardScaler | None


def make_windows(data: np.ndarray, sequence_length: int, stride: int) -> np.ndarray:
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")
    if len(data) < sequence_length:
        raise ValueError("not enough rows for one sequence")
    windows = []
    for start in range(0, len(data) - sequence_length + 1, stride):
        windows.append(data[start : start + sequence_length])
    return np.stack(windows, axis=0)


def split_indices(n_items: int, train_ratio: float, val_ratio: float) -> tuple[int, int]:
    if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1.0:
        raise ValueError("Invalid split ratios")
    train_end = int(round(n_items * train_ratio))
    val_end = int(round(n_items * (train_ratio + val_ratio)))
    return train_end, val_end


def window_binary_labels(labels: np.ndarray, sequence_length: int, stride: int) -> np.ndarray:
    label_windows = make_windows(labels.reshape(-1, 1).astype(np.float32), sequence_length, stride)[:, :, 0]
    return (label_windows.max(axis=1) > 0).astype(np.int64)


def build_dataset(
    input_csv: str,
    feature_columns: list[str],
    label_column: str | None,
    sequence_length: int,
    stride: int,
    train_ratio: float,
    val_ratio: float,
    normalize: bool,
    external_scaler: StandardScaler | None = None,
) -> WindowedDataset:
    df = pd.read_csv(input_csv)
    features = df[feature_columns].to_numpy(dtype=np.float32)
    windows_x = make_windows(features, sequence_length, stride)

    windows_y = None
    if label_column and label_column in df.columns:
        labels = df[label_column].to_numpy(dtype=np.int64)
        windows_y = window_binary_labels(labels, sequence_length, stride)

    n = len(windows_x)
    train_end, val_end = split_indices(n, train_ratio, val_ratio)
    idx = np.arange(n, dtype=np.int64)

    if windows_y is not None:
        train_mask = (idx < train_end) & (windows_y == 0)
        val_mask = (idx >= train_end) & (idx < val_end) & (windows_y == 0)
        train_x = windows_x[train_mask]
        val_x = windows_x[val_mask]
        if len(train_x) == 0 or len(val_x) == 0:
            raise ValueError("No normal windows in train or val slice.")
        test_x = windows_x[val_end:]
        test_y = windows_y[val_end:]
    else:
        train_x = windows_x[:train_end]
        val_x = windows_x[train_end:val_end]
        test_x = windows_x[val_end:]
        test_y = None

    scaler = None
    if normalize:
        scaler = external_scaler if external_scaler is not None else StandardScaler()
        if external_scaler is None:
            scaler.fit(train_x.reshape(-1, train_x.shape[-1]))
        train_x = scaler.transform(train_x.reshape(-1, train_x.shape[-1])).astype(np.float32).reshape(train_x.shape)
        if len(val_x) > 0:
            val_x = scaler.transform(val_x.reshape(-1, val_x.shape[-1])).astype(np.float32).reshape(val_x.shape)
        if len(test_x) > 0:
            test_x = scaler.transform(test_x.reshape(-1, test_x.shape[-1])).astype(np.float32).reshape(test_x.shape)

    return WindowedDataset(train_x=train_x, val_x=val_x, test_x=test_x, test_y=test_y, scaler=scaler)
