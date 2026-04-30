"""
This script preprocesses the raw cmd_vel data and adds additional features using feature engineering.

The features are calculated between consecutive rows in the csv file.

Feature Definitions:
- dt_s: Time difference in seconds
- dt_ms: Time difference in milliseconds
- linear_x_delta: Change in linear x velocity
- angular_z_delta: Change in angular z velocity
- linear_x_rate: Rate of change of linear x velocity
- angular_z_rate: Rate of change of angular z velocity
- linear_x_accel: Acceleration of linear x velocity
- angular_z_accel: Acceleration of angular z velocity
- linear_x_jerk: Jerk of linear x velocity
- angular_z_jerk: Jerk of angular z velocity
- velocity_magnitude: Absolute magnitude of velocity
- lin_ang_coupling: Coupling between linear x and angular z velocity

Inputs: Raw csv file with the cmd_vel data in data/raw/clean or data/raw/anom
Outputs: Raw csv file with the preprocessed data in data/processed/clean or data/processed/anom

run with: python src/preprocess.py
"""

from pathlib import Path
import pandas as pd
from config import DEFAULT_CONFIG_PATH, load_config, resolve_project_path


def preprocess_dataframe(df: pd.DataFrame, timestamp_col: str = "timestamp_ns") -> pd.DataFrame:
    out = df.copy()
    out = out.sort_values(timestamp_col, kind="mergesort").reset_index(drop=True)

    out["linear_x"] = pd.to_numeric(out["linear_x"], errors="coerce").interpolate(limit_direction="both")
    out["angular_z"] = pd.to_numeric(out["angular_z"], errors="coerce").interpolate(limit_direction="both")
    out[timestamp_col] = pd.to_numeric(out[timestamp_col], errors="coerce").interpolate(limit_direction="both")
    out = out.dropna(subset=["linear_x", "angular_z", timestamp_col]).reset_index(drop=True)

    dt_s = out[timestamp_col].diff().fillna(0.0) / 1_000_000_000.0
    dt_s = dt_s.clip(lower=1e-6)
    out["dt_s"] = dt_s
    out["dt_ms"] = dt_s * 1000.0
    out["linear_x_delta"] = out["linear_x"].diff().fillna(0.0)
    out["angular_z_delta"] = out["angular_z"].diff().fillna(0.0)
    out["linear_x_rate"] = (out["linear_x_delta"] / dt_s).fillna(0.0)
    out["angular_z_rate"] = (out["angular_z_delta"] / dt_s).fillna(0.0)
    out["linear_x_accel"] = (out["linear_x_rate"].diff() / dt_s).fillna(0.0)
    out["angular_z_accel"] = (out["angular_z_rate"].diff() / dt_s).fillna(0.0)
    out["linear_x_jerk"] = (out["linear_x_accel"].diff() / dt_s).fillna(0.0)
    out["angular_z_jerk"] = (out["angular_z_accel"].diff() / dt_s).fillna(0.0)
    out["velocity_magnitude"] = out["linear_x"].abs()
    out["lin_ang_coupling"] = out["linear_x"].abs() * out["angular_z"].abs()
    return out


def preprocess_commands_csv(input_csv: str | Path, output_csv: str | Path) -> Path:
    df = pd.read_csv(input_csv)
    out = preprocess_dataframe(df)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out_path


def run_preprocess(cfg_path: str | None = None) -> None:
    cfg = load_config(cfg_path or str(DEFAULT_CONFIG_PATH))
    preprocess_commands_csv(
        resolve_project_path(cfg.preprocess.clean_raw_csv),
        resolve_project_path(cfg.preprocess.processed_clean_csv),
    )

    anom_paths = sorted(resolve_project_path(".").glob(cfg.preprocess.anomaly_raw_glob))
    if anom_paths:
        merged = pd.concat([pd.read_csv(p) for p in anom_paths], ignore_index=True)
        out = preprocess_dataframe(merged)
        out_path = resolve_project_path(cfg.preprocess.processed_anomaly_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_path, index=False)


if __name__ == "__main__":
    run_preprocess()
