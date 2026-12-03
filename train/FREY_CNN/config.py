"""Typed configuration for the simple VAE.

config.json is parsed once into the Pydantic models below. Every other module
receives the same typed object, so editors can autocomplete fields like
``cfg.training.learning_rate``.

Usage in other modules:

    from config import Config, get_config

    def train(cfg: Config) -> None:      # explicit injection (testable)
        ...

    if __name__ == "__main__":
        train(get_config())              # loads config.json next to this file
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CONFIG_PATH = Path(__file__).with_name("config.json")

# Frey Face frames are 28 rows x 20 columns, grayscale (a property of the dataset, not a hyperparameter).
IMAGE_HEIGHT, IMAGE_WIDTH = 28, 20


class _Section(BaseModel):
    # Unknown keys in config.json are an error, catching typos early.
    model_config = ConfigDict(extra="forbid")


class ModelConfig(_Section):
    base_channels: int  # channels of the first conv layer; the second layer uses 2x
    latent_dim: int


class TrainingConfig(_Section):
    num_epochs: int
    batch_size: int
    learning_rate: float
    beta: float  # weight of the KL term
    device: Literal["cpu", "cuda", "mps"]


class DataConfig(_Section):
    data_dir: Path  # Frey Face is downloaded into <data_dir>/frey on first use
    test_fraction: float = Field(gt=0, lt=1)  # random share of the frames held out for test
    num_workers: int


class OutputConfig(_Section):
    output_dir: Path  # each run gets its own folder inside this one
    log_every: int  # log train metrics to console/TensorBoard every N steps
    resume_from: Path | None = None  # path to a checkpoint, e.g. .../checkpoints/last.pt


class Config(_Section):
    seed: int
    model: ModelConfig
    training: TrainingConfig
    data: DataConfig
    output: OutputConfig
    variational: bool


def load_config(path: Path = CONFIG_PATH) -> Config:
    """Parse and validate a config file. Raises pydantic.ValidationError on bad input."""
    return Config.model_validate_json(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Shared, cached config for the default config.json."""
    return load_config()


class InferenceConfig(_Section):
    checkpoint_path: Path  # trained model to load, e.g. outputs/<run>/checkpoints/best.pt
    device: Literal["cpu", "cuda", "mps"] = "cpu"


TEST_CONFIG_PATH = Path(__file__).with_name("test_config.json")


def load_test_config(path: Path = TEST_CONFIG_PATH) -> InferenceConfig:
    """Parse and validate test_config.json."""
    return InferenceConfig.model_validate_json(path.read_text(encoding="utf-8"))
