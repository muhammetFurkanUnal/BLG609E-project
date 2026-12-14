"""MNIST variational autoencoder (VAE).

The encoder does not output one code but a distribution over codes: a Gaussian with mean mu and
log-variance logvar. During training z is a random sample from it (the "reparameterization trick");
the loss adds a KL term that keeps these Gaussians close to the prior N(0, I).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config

IMAGE_SIZE = 28  # MNIST images are 28 x 28 pixels
INPUT_DIM = IMAGE_SIZE * IMAGE_SIZE


class Encoder(nn.Module):
	"""image (N, 1, 28, 28) -> (mu, logvar), both of shape (N, latent_dim)."""

	def __init__(self, cfg: Config):
		super().__init__()
		self.hidden = nn.Sequential(
			nn.Flatten(),
			nn.Linear(INPUT_DIM, cfg.model.enc_hidden),
			nn.ReLU(),
		)
		# The two heads are linear: mu and logvar can be any real number.
		self.mu_head = nn.Linear(cfg.model.enc_hidden, cfg.model.latent_dim)
		self.logvar_head = nn.Linear(cfg.model.enc_hidden, cfg.model.latent_dim)

	def forward(self, x):
		h = self.hidden(x)
		return self.mu_head(h), self.logvar_head(h)


class MNIST_VAE(nn.Module):
	def __init__(self, cfg: Config):
		super().__init__()
		self.encoder = Encoder(cfg)
		# latent code z -> logits of the reconstruction (N, 784); sigmoid(logits) are pixels in [0, 1]
		self.decoder = nn.Sequential(
			nn.Linear(cfg.model.latent_dim, cfg.model.dec_hidden),
			nn.ReLU(),
			nn.Linear(cfg.model.dec_hidden, INPUT_DIM),
		)

	def forward(self, x):
		mu, logvar = self.encoder(x)
		eps = torch.randn_like(mu)
		z = mu + eps * torch.exp(0.5 * logvar)  # a random sample from N(mu, sigma^2)
		return self.decoder(z), mu, logvar


def loss_function(logits, x, mu, logvar):
	"""Returns (total, reconstruction, kl), all per image (summed over pixels / latent dimensions,
	averaged over the batch).

	reconstruction: binary cross-entropy between the logits and the image
	kl:             KL divergence from N(mu, sigma^2) to the prior N(0, I)
	total:          reconstruction + kl
	"""
	batch = x.size(0)
	reconstruction = F.binary_cross_entropy_with_logits(logits, x.flatten(1), reduction="sum") / batch
	kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch
	return reconstruction + kl, reconstruction, kl
