"""Typed configuration of the evaluation classifiers, read from config.json.

A key that is not declared below is an error, which catches typos in the json file.
"""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

CONFIG_PATH = Path(__file__).with_name("config.json")

DatasetName = Literal["mnist", "fashion_mnist"]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelConfig(_Section):
    channels: Annotated[list[int], Field(min_length=3, max_length=3)]  # one entry per convolutional block
    feature_dim: int = Field(gt=0)  # size of the penultimate layer (the space of the Frechet distance)
    dropout: float = Field(ge=0, lt=1)


class TrainingConfig(_Section):
    num_epochs: int = Field(gt=0)
    batch_size: int = Field(gt=1)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    val_size: int = Field(gt=0)  # training images held out for model selection and calibration
    augment: bool  # small random shifts, rotations and scalings (and flips for Fashion-MNIST)
    device: Literal["cpu", "cuda", "mps"]  # falls back to cpu if not available


class Config(_Section):
    seed: int
    datasets: Annotated[list[DatasetName], Field(min_length=1)]  # one classifier is trained for each
    model: ModelConfig
    training: TrainingConfig
    data_dir: Path
    output_dir: Path


def load_config(path: Path = CONFIG_PATH) -> Config:
    """Parse and validate config.json. Raises pydantic.ValidationError on bad input."""
    return Config.model_validate_json(path.read_text(encoding="utf-8"))
