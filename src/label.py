"""
This script adds a label field and appends it to the data then and saves it to a csv file.

Inputs: Processed csv file with the cmd_vel data in data/raw/clean or data/raw/anom
Outputs: Processed csv file with the labeled data in data/labeled/clean or data/labeled/anom 
    AND a combined csv file with the labeled data in data/labeled/commands_combined_labeled.csv

run with: python src/label.py
"""

from pathlib import Path

import pandas as pd

from config import DEFAULT_CONFIG_PATH, load_config, resolve_project_path


def add_label(df: pd.DataFrame, value: int) -> pd.DataFrame:
    out = df.copy()
    out["is_anomaly"] = int(value)
    return out


def run_label(cfg_path: str | None = None) -> dict[str, Path]:
    cfg = load_config(cfg_path or str(DEFAULT_CONFIG_PATH))
    clean_df = pd.read_csv(resolve_project_path(cfg.label.processed_clean_csv))
    anom_df = pd.read_csv(resolve_project_path(cfg.label.processed_anomaly_csv))

    labeled_clean = add_label(clean_df, 0)
    labeled_anom = add_label(anom_df, 1)
    combined = pd.concat([labeled_clean, labeled_anom], ignore_index=True)

    clean_out = resolve_project_path(cfg.label.labeled_clean_csv)
    anom_out = resolve_project_path(cfg.label.labeled_anomaly_csv)
    combined_out = resolve_project_path(cfg.label.labeled_combined_csv)
    for path, frame in [(clean_out, labeled_clean), (anom_out, labeled_anom), (combined_out, combined)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)

    return {"clean": clean_out, "anomaly": anom_out, "combined": combined_out}


if __name__ == "__main__":
    run_label()
