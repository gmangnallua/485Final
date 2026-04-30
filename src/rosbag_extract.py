"""
This script extracts the cmd_vel data from the rosbag and saves it to a csv file.

Inputs: rosbag in data/bags/clean or data/bags/anom
Outputs: csv file with the cmd_vel data in data/raw/clean or data/raw/anom

run with: python src/rosbag_extract.py
"""

import csv
from pathlib import Path
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
from config import DEFAULT_CONFIG_PATH, load_config, resolve_project_path


def _typestore(name: str):
    store = getattr(Stores, name, None)
    if store is None:
        raise ValueError(f"Unknown typestore {name}")
    return get_typestore(store)


def _extract_msg_fields(msg):
    twist = msg.twist if hasattr(msg, "twist") else msg
    if not hasattr(twist, "linear") or not hasattr(twist, "angular"):
        raise ValueError("Message does not contain twist.linear/twist.angular")
    if not hasattr(twist.linear, "x") or not hasattr(twist.angular, "z"):
        raise ValueError("Message missing linear.x or angular.z fields")
    return float(twist.linear.x), float(twist.angular.z)


def bag_cmd_vel_to_csv(bag_path: Path, output_csv: Path, typestore_name: str) -> Path:
    typestore = _typestore(typestore_name)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with AnyReader([bag_path], default_typestore=typestore) as reader:
        conns = [c for c in reader.connections if c.topic == "/cmd_vel"]
        if not conns:
            raise ValueError(f"/cmd_vel not found in {bag_path}")
        with open(output_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp_ns", "linear_x", "angular_z"])
            for conn, ts, rawdata in reader.messages(connections=conns):
                msg = reader.deserialize(rawdata, conn.msgtype)
                linear_x, angular_z = _extract_msg_fields(msg)
                writer.writerow([int(ts), linear_x, angular_z])
    return output_csv


def run_extract(cfg_path: str | None = None) -> None:
    cfg = load_config(cfg_path or str(DEFAULT_CONFIG_PATH))
    clean_bags_dir = resolve_project_path(cfg.extract.clean_bags_dir)
    if not clean_bags_dir.is_dir():
        raise ValueError(f"clean_bags_dir must be a directory: {clean_bags_dir}")
    clean_entries = [p for p in sorted(clean_bags_dir.iterdir()) if p.is_dir() or p.suffix.lower() == ".mcap"]
    if len(clean_entries) != 1:
        raise ValueError("clean_bags_dir must contain exactly one bag source for training.")
    bag_cmd_vel_to_csv(clean_entries[0], resolve_project_path(cfg.extract.clean_raw_csv), cfg.extract.typestore)

    anomaly_dir = resolve_project_path(cfg.extract.anomaly_bags_dir)
    if anomaly_dir.is_dir():
        out_dir = resolve_project_path(cfg.extract.anomaly_raw_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        anomaly_entries = [p for p in sorted(anomaly_dir.iterdir()) if p.is_dir() or p.suffix.lower() == ".mcap"]
        for entry in anomaly_entries:
            out_name = f"{entry.stem}_cmd_vel.csv"
            bag_cmd_vel_to_csv(entry, out_dir / out_name, cfg.extract.typestore)


if __name__ == "__main__":
    run_extract()
