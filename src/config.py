from dataclasses import dataclass
from pathlib import Path


@dataclass
class Paths:
    project_root: Path = Path(__file__).resolve().parents[1]
    data_csv: Path = project_root / "lpr.csv"
    images_dir: Path = project_root / "cropped_lps" / "cropped_lps"
    artifacts_dir: Path = project_root / "artifacts"
    manifests_dir: Path = project_root / "artifacts" / "manifests"
    checkpoints_dir: Path = project_root / "artifacts" / "checkpoints"
    analytics_dir: Path = project_root / "artifacts" / "analytics"


@dataclass
class TrainingConfig:
    img_height: int = 96
    img_width: int = 256
    batch_size: int = 16
    epochs: int = 12
    lr: float = 3e-4
    weight_decay: float = 1e-4
    max_seq_len: int = 12
    num_workers: int = 2
    seed: int = 42


@dataclass
class ModelConfig:
    backbone: str = "resnet18"
    d_model: int = 256
    nhead: int = 8
    num_encoder_layers: int = 3
    num_decoder_layers: int = 2
    dim_feedforward: int = 512
    dropout: float = 0.1
    max_seq_len: int = 12
