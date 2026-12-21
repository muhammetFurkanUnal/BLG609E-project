"""MNIST / Fashion-MNIST variational autoencoder (VAE), convolutional.

The encoder does not output one code but a distribution over codes: a Gaussian with mean mu and
log-variance logvar. During training z is a random sample from it (the "reparameterization trick");
the loss adds a KL term that keeps these Gaussians close to the prior N(0, I).

Architecture (the proposal: "a four-layer convolutional encoder producing a Gaussian posterior and a
mirrored transposed-convolutional decoder"), with channels c1..c4 = cfg.model.conv_channels.
No batch normalisation anywhere: it would make the encoding of an image depend on the other images
of its batch, and the posterior q(z|x) must be a function of x alone.

    encoder  (N, 1, 28, 28)
             Conv2d(1,  c1, 4, stride 2, pad 1) + ReLU    -> (N, c1, 14, 14)
             Conv2d(c1, c2, 4, stride 2, pad 1) + ReLU    -> (N, c2,  7,  7)
             Conv2d(c2, c3, 3, stride 2, pad 1) + ReLU    -> (N, c3,  4,  4)
             Conv2d(c3, c4, 4, stride 1, pad 0) + ReLU    -> (N, c4,  1,  1) -> flatten (N, c4)
             mu = Linear(c4, d), logvar = Linear(c4, d)

    decoder  z (N, d)
             Linear(d, c4) + ReLU -> (N, c4, 1, 1)                           (mirror of the heads)
             ConvTranspose2d(c4, c3, 4, stride 1, pad 0) + ReLU -> (N, c3,  4,  4)
             ConvTranspose2d(c3, c2, 3, stride 2, pad 1) + ReLU -> (N, c2,  7,  7)
             ConvTranspose2d(c2, c1, 4, stride 2, pad 1) + ReLU -> (N, c1, 14, 14)
             ConvTranspose2d(c1, 1,  4, stride 2, pad 1)        -> (N,  1, 28, 28) -> flatten (N, 784)

The decoder returns the logits flattened to (N, 784); sigmoid(logits) are pixels in [0, 1], and
.view(-1, 1, 28, 28) gives the image.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config

IMAGE_SIZE = 28  # MNIST images are 28 x 28 pixels
INPUT_DIM = IMAGE_SIZE * IMAGE_SIZE


def conv_encoder(channels: list[int]) -> nn.Sequential:
	"""image (N, 1, 28, 28) -> features (N, channels[-1]): four convolutions, no normalisation."""
	c1, c2, c3, c4 = channels
	return nn.Sequential(
		nn.Conv2d(1, c1, kernel_size=4, stride=2, padding=1), nn.ReLU(),   # 28 -> 14
		nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1), nn.ReLU(),  # 14 -> 7
		nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1), nn.ReLU(),  # 7 -> 4
		nn.Conv2d(c3, c4, kernel_size=4, stride=1, padding=0), nn.ReLU(),  # 4 -> 1
		nn.Flatten(),
	)


def conv_decoder(latent_dim: int, channels: list[int]) -> nn.Sequential:
	"""latent code z (N, latent_dim) -> logits (N, 784): the mirror of conv_encoder."""
	c1, c2, c3, c4 = channels
	return nn.Sequential(
		nn.Linear(latent_dim, c4), nn.ReLU(),
		nn.Unflatten(1, (c4, 1, 1)),
		nn.ConvTranspose2d(c4, c3, kernel_size=4, stride=1, padding=0), nn.ReLU(),  # 1 -> 4
		nn.ConvTranspose2d(c3, c2, kernel_size=3, stride=2, padding=1), nn.ReLU(),  # 4 -> 7
		nn.ConvTranspose2d(c2, c1, kernel_size=4, stride=2, padding=1), nn.ReLU(),  # 7 -> 14
		nn.ConvTranspose2d(c1, 1, kernel_size=4, stride=2, padding=1),              # 14 -> 28
		nn.Flatten(),
	)


class Encoder(nn.Module):
	"""image (N, 1, 28, 28) -> (mu, logvar), both of shape (N, latent_dim)."""

	def __init__(self, cfg: Config):
		super().__init__()
		self.hidden = conv_encoder(cfg.model.conv_channels)
		features = cfg.model.conv_channels[-1]
		# The two heads are linear: mu and logvar can be any real number.
		self.mu_head = nn.Linear(features, cfg.model.latent_dim)
		self.logvar_head = nn.Linear(features, cfg.model.latent_dim)

	def forward(self, x):
		h = self.hidden(x.view(-1, 1, IMAGE_SIZE, IMAGE_SIZE))
		return self.mu_head(h), self.logvar_head(h)


class MNIST_VAE(nn.Module):
	def __init__(self, cfg: Config):
		super().__init__()
		self.encoder = Encoder(cfg)
		# latent code z -> logits of the reconstruction (N, 784); sigmoid(logits) are pixels in [0, 1]
		self.decoder = conv_decoder(cfg.model.latent_dim, cfg.model.conv_channels)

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
