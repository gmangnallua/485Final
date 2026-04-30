"""
Defines the config dataclasses for the project and is called to load the config file.

Values are set in the config.yaml file and loaded into the dataclasses for use in the project.

This allows for easy modification of the project parameters without having to change the code.

Documentation: https://pyyaml.org/wiki/PyYAMLDocumentation
"""

from dataclasses import dataclass
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def resolve_project_path(rel_or_abs: str) -> Path:
    path = Path(rel_or_abs)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


@dataclass
class ExtractConfig:
    clean_bags_dir: str
    anomaly_bags_dir: str
    clean_raw_csv: str
    anomaly_raw_dir: str
    typestore: str = "ROS2_JAZZY"


@dataclass
class PreprocessConfig:
    clean_raw_csv: str
    anomaly_raw_glob: str
    processed_clean_csv: str
    processed_anomaly_csv: str


@dataclass
class LabelConfig:
    processed_clean_csv: str
    processed_anomaly_csv: str
    labeled_clean_csv: str
    labeled_anomaly_csv: str
    labeled_combined_csv: str


@dataclass
class DataConfig:
    input_csv: str
    output_dir: str
    feature_columns: list[str]
    label_column: str | None
    timestamp_column: str | None
    sequence_length: int
    stride: int
    train_ratio: float
    val_ratio: float
    normalize: bool


@dataclass
class TrainConfig:
    epochs: int
    batch_size: int
    lr: float
    hidden_size: int
    latent_size: int
    num_layers: int
    dropout: float
    threshold_quantile: float
    diff_loss_weight: float
    diff_error_weight: float
    seed: int
    device: str


@dataclass
class Config:
    extract: ExtractConfig
    preprocess: PreprocessConfig
    label: LabelConfig
    data: DataConfig
    train: TrainConfig


def load_config(path: str | None = None) -> Config:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config(
        extract=ExtractConfig(**raw["extract"]),
        preprocess=PreprocessConfig(**raw["preprocess"]),
        label=LabelConfig(**raw["label"]),
        data=DataConfig(**raw["data"]),
        train=TrainConfig(**raw["train"]),
    )
