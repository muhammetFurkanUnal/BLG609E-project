"""Typed configuration, read from config.json (training) and test_config.json (testing).

All modules use the same typed objects, so the editor can autocomplete fields such as
``cfg.training.learning_rate``. A key that is not declared below is an error, which catches
typos in the json files.

    from config import Config, get_config
    cfg: Config = get_config()
"""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from priors import PriorConfig, StandardNormalConfig

CONFIG_PATH = Path(__file__).with_name("config.json")
TEST_CONFIG_PATH = Path(__file__).with_name("test_config.json")


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelConfig(_Section):
    # channels of the four convolutional layers of the encoder (the decoder mirrors them), see model.py
    conv_channels: Annotated[list[int], Field(min_length=4, max_length=4)] = [32, 64, 128, 256]
    latent_dim: int  # size of the latent code z
    # the prior p(z), see priors.py: {"type": "standard_normal" | "student_t" | "mog" | "vamp", ...}
    prior: PriorConfig = StandardNormalConfig()
    # decoder likelihood p(x|z): "gaussian" = N(x; decoder mean, sigma^2 I) with one learned sigma
    # (the proposal); "bernoulli" = binary cross-entropy (the default of older checkpoints)
    likelihood: Literal["bernoulli", "gaussian"] = "bernoulli"


class TrainingConfig(_Section):
    num_epochs: int
    batch_size: int
    learning_rate: float
    device: Literal["cpu", "cuda", "mps"]  # falls back to cpu if not available
    kl_warmup_epochs: float = Field(0, ge=0)  # KL weight beta rises linearly from 0 to 1 over these epochs (0: always 1)
    kl_samples: int = Field(1, ge=1)  # samples z ~ q(z|x) per image for a Monte Carlo KL term
    grad_clip_norm: float | None = Field(None, gt=0)  # clip the gradient norm to this value (None: no clipping)


class DataConfig(_Section):
    data_dir: Path  # MNIST is downloaded into <data_dir>/MNIST on first use
    num_workers: int
    dataset: Literal["mnist", "fashion_mnist"] = "mnist"  # older checkpoints have no such key: MNIST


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


def with_overrides(cfg: Config, overrides: dict[str, Any]) -> Config:
    """A copy of cfg with some fields replaced, given as dotted keys, e.g.

        with_overrides(cfg, {"model.latent_dim": 16, "data.dataset": "fashion_mnist", "seed": 2})

    The result is validated like config.json, so a misspelled key or a wrong value is an error.
    """
    values = cfg.model_dump(mode="json")
    for key, value in overrides.items():
        *sections, field = key.split(".")
        target = values
        for section in sections:
            if section not in target or not isinstance(target[section], dict):
                raise KeyError(f"unknown config section in {key!r}")
            target = target[section]
        if field not in target:
            raise KeyError(f"unknown config field {key!r}")
        target[field] = value
    return Config.model_validate(values)


def flatten(values: dict, prefix: str = "") -> dict[str, Any]:
    """{"model": {"latent_dim": 2}} -> {"model.latent_dim": 2}"""
    out = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, name + "."))
        else:
            out[name] = value
    return out


def load_test_config(path: Path = TEST_CONFIG_PATH) -> InferenceConfig:
    """Parse and validate test_config.json."""
    return InferenceConfig.model_validate_json(path.read_text(encoding="utf-8"))
