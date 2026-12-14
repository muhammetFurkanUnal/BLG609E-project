"""MNIST autoencoder: image -> latent code z -> reconstruction."""

import torch.nn as nn
import torch.nn.functional as F

from config import Config

IMAGE_SIZE = 28  # MNIST images are 28 x 28 pixels
INPUT_DIM = IMAGE_SIZE * IMAGE_SIZE


class MNIST_AE(nn.Module):
	def __init__(self, cfg: Config):
		super().__init__()
		# image (N, 1, 28, 28) -> latent code z (N, latent_dim)
		self.encoder = nn.Sequential(
			nn.Flatten(),
			nn.Linear(INPUT_DIM, cfg.model.enc_hidden),
			nn.ReLU(),
			nn.Linear(cfg.model.enc_hidden, cfg.model.latent_dim),
		)
		# latent code z -> logits of the reconstruction (N, 784); sigmoid(logits) are pixels in [0, 1]
		self.decoder = nn.Sequential(
			nn.Linear(cfg.model.latent_dim, cfg.model.dec_hidden),
			nn.ReLU(),
			nn.Linear(cfg.model.dec_hidden, INPUT_DIM),
		)

	def forward(self, x):
		z = self.encoder(x)
		return self.decoder(z), z


def loss_function(logits, x):
	"""Reconstruction loss: binary cross-entropy, summed over the pixels, averaged over the batch."""
	return F.binary_cross_entropy_with_logits(logits, x.flatten(1), reduction="sum") / x.size(0)
