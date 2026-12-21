"""Typed configuration, read from config.json (training) and test_config.json (testing).

All modules use the same typed objects, so the editor can autocomplete fields such as
``cfg.training.learning_rate``. A key that is not declared below is an error, which catches
typos in the json files.

    from config import Config, get_config
    cfg: Config = get_config()
"""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

CONFIG_PATH = Path(__file__).with_name("config.json")
TEST_CONFIG_PATH = Path(__file__).with_name("test_config.json")


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelConfig(_Section):
    # channels of the four convolutional layers of the encoder (the decoder mirrors them), see model.py
    conv_channels: Annotated[list[int], Field(min_length=4, max_length=4)] = [32, 64, 128, 256]
    latent_dim: int  # size of the latent code z


class TrainingConfig(_Section):
    num_epochs: int
    batch_size: int
    learning_rate: float
    device: Literal["cpu", "cuda", "mps"]  # falls back to cpu if not available


class DataConfig(_Section):
    data_dir: Path  # MNIST is downloaded into <data_dir>/MNIST on first use
    num_workers: int
    classes: list[int]  # train and test only on these digits, e.g. [0, 2, 4, 6, 8]

    @field_validator("classes")
    @classmethod
    def _check_classes(cls, value: list[int]) -> list[int]:
        if not value or len(set(value)) != len(value) or not all(0 <= digit <= 9 for digit in value):
            raise ValueError(f"classes must be distinct digits 0-9, got {value}")
        return sorted(value)


class OutputConfig(_Section):
    output_dir: Path  # every training run gets its own folder inside
    resume_from: Path | None = None  # a checkpoints/last.pt file to continue from


class Config(_Section):
    seed: int
    model: ModelConfig
    training: TrainingConfig
    data: DataConfig
    output: OutputConfig


class InferenceConfig(_Section):
    checkpoint_path: Path  # e.g. outputs/vae_<time>/checkpoints/best.pt
    device: Literal["cpu", "cuda", "mps"] = "cpu"


def load_config(path: Path = CONFIG_PATH) -> Config:
    """Parse and validate config.json. Raises pydantic.ValidationError on bad input."""
    return Config.model_validate_json(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_config() -> Config:
    """The shared config of this folder (read once)."""
    return load_config()


def load_test_config(path: Path = TEST_CONFIG_PATH) -> InferenceConfig:
    """Parse and validate test_config.json."""
    return InferenceConfig.model_validate_json(path.read_text(encoding="utf-8"))
