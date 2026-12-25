"""The priors p(z) of the VAE (Table 1 of the proposal), chosen with cfg.model.prior in config.json:

    {"type": "standard_normal", "kl": "closed_form"}       N(0, I); "kl": "monte_carlo" estimates it instead
    {"type": "student_t", "nu": 3.0, "scale": 1.0}         independent Student-t per dimension, equation (4)
    {"type": "mog", "components": 10, "init_std": 1.0}     learned mixture of K diagonal Gaussians, equation (5)
    {"type": "vamp", "pseudo_inputs": 500, "init": "noise"}   VampPrior, equation (5)

Every prior is an nn.Module (its learned parameters are part of the model and of every checkpoint) with
one central method, distribution(): the prior as a torch.distributions object, so the same object
serves training (log_prob), sampling and the hole analysis (sample, log_prob, event_shape):

    p = model.prior.distribution()
    p.log_prob(z)       # (N,) for z of shape (N, d)
    p.sample((M,))      # (M, d)

prior.kl(mu, logvar, z) is the KL term of the ELBO for one batch, per image:
    closed form (standard normal only):  1/2 sum_j (mu_j^2 + sigma_j^2 - log sigma_j^2 - 1)    equation (2)
    Monte Carlo (every prior):           1/S sum_s [log q(z_s | x) - log p(z_s)],  z_s ~ q(z | x)
"""

import math
from typing import Annotated, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from torch.distributions import (Categorical, Distribution, Independent, MixtureSameFamily, Normal,
                                 StudentT)


# --------------------------------------------------------------------------- #
# configuration (one class per prior type; "type" selects the class)
# --------------------------------------------------------------------------- #

class _PriorConfig(BaseModel):
	model_config = ConfigDict(extra="forbid")


class StandardNormalConfig(_PriorConfig):
	type: Literal["standard_normal"] = "standard_normal"
	kl: Literal["closed_form", "monte_carlo"] = "closed_form"  # equation (2), or the estimate of the other priors


class StudentTConfig(_PriorConfig):
	type: Literal["student_t"] = "student_t"
	nu: float = Field(3.0, gt=0)  # degrees of freedom; nu -> infinity gives N(0, scale^2 I)
	scale: float = Field(1.0, gt=0)


class MoGConfig(_PriorConfig):
	type: Literal["mog"] = "mog"
	components: int = Field(10, ge=1)  # K
	init_std: float = Field(1.0, gt=0)  # initial means m_k ~ N(0, init_std^2 I); variances start at 1, weights equal
	learn_weights: bool = True  # False: pi_k fixed at 1/K


class VampConfig(_PriorConfig):
	type: Literal["vamp"] = "vamp"
	pseudo_inputs: int = Field(500, ge=1)  # K
	# "noise": pixels ~ N(noise_mean, noise_std^2), as in the reference implementation of Tomczak & Welling
	# (near-blank images). "train_images": K random training images (drawn with the run seed); with these
	# p(z) starts as the aggregate posterior itself, the KL is flat and the encoder variances diverge (NaN
	# within the first epoch in our tests), so it is not the default.
	init: Literal["noise", "train_images"] = "noise"
	noise_mean: float = Field(0.05, gt=0, lt=1)
	noise_std: float = Field(0.01, ge=0)


PriorConfig = Annotated[StandardNormalConfig | StudentTConfig | MoGConfig | VampConfig, Field(discriminator="type")]


# --------------------------------------------------------------------------- #
# priors
# --------------------------------------------------------------------------- #

def diagonal_gaussian(mu: torch.Tensor, logvar: torch.Tensor) -> Distribution:
	"""N(mu, diag(exp(logvar))) with the last dimension as the event."""
	return Independent(Normal(mu, torch.exp(0.5 * logvar)), 1)


class Prior(nn.Module):
	"""Base class. Subclasses implement distribution(); kl() uses the Monte Carlo estimate."""

	name = "prior"

	def __init__(self, latent_dim: int):
		super().__init__()
		self.latent_dim = latent_dim

	def distribution(self) -> Distribution:
		raise NotImplementedError

	def kl(self, mu: torch.Tensor, logvar: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
		"""KL(q(z|x) || p(z)) per image, shape (N,).

		z: samples from q(z|x), shape (S, N, d) (S samples per image, reparameterized so the gradient
		reaches the encoder). Monte Carlo: the mean over the S samples of log q(z|x) - log p(z).
		"""
		log_q = diagonal_gaussian(mu, logvar).log_prob(z)  # (S, N), broadcast over the S samples
		log_p = self.distribution().log_prob(z.reshape(-1, z.shape[-1])).view(z.shape[:-1])
		return (log_q - log_p).mean(0)

	def initialize(self, train_images: torch.Tensor | None = None) -> None:
		"""Data-dependent initialisation before training (only the VampPrior needs one)."""

	def describe(self) -> str:
		"""One line for the training log (e.g. how many mixture components are in use)."""
		return ""


class StandardNormalPrior(Prior):
	name = "standard_normal"

	def __init__(self, latent_dim: int, cfg: StandardNormalConfig):
		super().__init__(latent_dim)
		self.closed_form = cfg.kl == "closed_form"
		# buffers: they follow the model to its device, and are not learned
		self.register_buffer("loc", torch.zeros(latent_dim), persistent=False)
		self.register_buffer("scale", torch.ones(latent_dim), persistent=False)

	def distribution(self) -> Distribution:
		return Independent(Normal(self.loc, self.scale), 1)

	def kl(self, mu, logvar, z):
		if self.closed_form:
			return 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1).sum(-1)
		return super().kl(mu, logvar, z)


class StudentTPrior(Prior):
	name = "student_t"

	def __init__(self, latent_dim: int, cfg: StudentTConfig):
		super().__init__(latent_dim)
		self.register_buffer("df", torch.full((latent_dim,), float(cfg.nu)), persistent=False)
		self.register_buffer("loc", torch.zeros(latent_dim), persistent=False)
		self.register_buffer("scale", torch.full((latent_dim,), float(cfg.scale)), persistent=False)

	def distribution(self) -> Distribution:
		return Independent(StudentT(self.df, self.loc, self.scale), 1)


class MoGPrior(Prior):
	"""p(z) = sum_k pi_k N(z; m_k, diag(s_k^2)), all of pi, m, s learned."""

	name = "mog"

	def __init__(self, latent_dim: int, cfg: MoGConfig):
		super().__init__(latent_dim)
		k = cfg.components
		self.means = nn.Parameter(torch.randn(k, latent_dim) * cfg.init_std)  # uses the run seed
		self.logvars = nn.Parameter(torch.zeros(k, latent_dim))
		self.logits = nn.Parameter(torch.zeros(k), requires_grad=cfg.learn_weights)

	def distribution(self) -> Distribution:
		return MixtureSameFamily(Categorical(logits=self.logits), diagonal_gaussian(self.means, self.logvars))

	@torch.no_grad()
	def describe(self) -> str:
		weights = F.softmax(self.logits, 0)
		used = int((weights > 0.01).sum())
		perplexity = math.exp(-(weights * weights.clamp_min(1e-12).log()).sum().item())
		return (f"mog: {used}/{len(weights)} components with weight > 1% | effective number {perplexity:.1f} | "
		        f"weights min {weights.min().item():.3f} max {weights.max().item():.3f}")


class VampPrior(Prior):
	"""p(z) = 1/K sum_k q(z | u_k): the encoder applied to K learned pseudo-inputs u_k (image-shaped).

	The pseudo-inputs are stored as logits, u_k = sigmoid(pseudo_logits_k), so they stay in [0, 1] like
	the images. The encoder is shared with the model; it is held as a plain reference, so its weights
	are not stored twice in the checkpoint.
	"""

	name = "vamp"

	def __init__(self, latent_dim: int, cfg: VampConfig, encoder: nn.Module, image_shape=(1, 28, 28)):
		super().__init__(latent_dim)
		self.init = cfg.init
		noise = cfg.noise_mean + cfg.noise_std * torch.randn(cfg.pseudo_inputs, *image_shape)  # uses the run seed
		self.pseudo_logits = nn.Parameter(torch.logit(noise.clamp(0.001, 0.999)))
		object.__setattr__(self, "_encoder", encoder)  # not a submodule

	def pseudo_inputs(self) -> torch.Tensor:
		return torch.sigmoid(self.pseudo_logits)

	def distribution(self) -> Distribution:
		mu, logvar = self._encoder(self.pseudo_inputs())
		k = len(mu)
		uniform = Categorical(logits=torch.zeros(k, device=mu.device))
		return MixtureSameFamily(uniform, diagonal_gaussian(mu, logvar))

	@torch.no_grad()
	def initialize(self, train_images: torch.Tensor | None = None) -> None:
		if self.init != "train_images":
			return
		if train_images is None:
			raise ValueError("the VampPrior with init='train_images' needs training images")
		k = len(self.pseudo_logits)
		chosen = train_images[torch.randperm(len(train_images))[:k]]  # uses the run seed
		self.pseudo_logits.copy_(torch.logit(chosen.clamp(0.01, 0.99)).to(self.pseudo_logits))


class ChunkedLogProb:
	"""A distribution whose log_prob is evaluated in chunks of rows.

	The log_prob of a mixture builds a (rows, K, d) tensor; for the VampPrior (K = 500) and the 60,000
	codes of the hole analysis that is tens of GB at once. Everything else is passed through.
	"""

	def __init__(self, dist: Distribution, max_elements: int = 20_000_000):
		self.dist = dist
		k = dist.mixture_distribution.probs.shape[-1] if isinstance(dist, MixtureSameFamily) else 1
		self.rows = max(1, max_elements // (k * max(1, dist.event_shape[0])))

	def log_prob(self, z: torch.Tensor) -> torch.Tensor:
		flat = z.reshape(-1, z.shape[-1])
		out = torch.cat([self.dist.log_prob(flat[i:i + self.rows]) for i in range(0, len(flat), self.rows)])
		return out.view(z.shape[:-1])

	def __getattr__(self, name):  # sample, event_shape, mean, ... of the wrapped distribution
		return getattr(self.dist, name)


def build_prior(cfg, latent_dim: int, encoder: nn.Module) -> Prior:
	"""The prior described by cfg (one of the *Config classes above)."""
	if cfg.type == "standard_normal":
		return StandardNormalPrior(latent_dim, cfg)
	if cfg.type == "student_t":
		return StudentTPrior(latent_dim, cfg)
	if cfg.type == "mog":
		return MoGPrior(latent_dim, cfg)
	if cfg.type == "vamp":
		return VampPrior(latent_dim, cfg, encoder)
	raise ValueError(f"unknown prior type {cfg.type!r}")
