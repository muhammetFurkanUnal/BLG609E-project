"""MNIST autoencoder, convolutional: image -> latent code z -> reconstruction.

Same convolutional encoder and mirrored transposed-convolutional decoder as the VAE
(../MNIST_VAE/model.py), with channels c1..c4 = cfg.model.conv_channels and no batch
normalisation; the encoder ends in one linear head that outputs the code z itself.

    encoder  (N, 1, 28, 28)
             Conv2d(1,  c1, 4, stride 2, pad 1) + ReLU    -> (N, c1, 14, 14)
             Conv2d(c1, c2, 4, stride 2, pad 1) + ReLU    -> (N, c2,  7,  7)
             Conv2d(c2, c3, 3, stride 2, pad 1) + ReLU    -> (N, c3,  4,  4)
             Conv2d(c3, c4, 4, stride 1, pad 0) + ReLU    -> (N, c4,  1,  1) -> flatten (N, c4)
             z = Linear(c4, d)

    decoder  z (N, d)
             Linear(d, c4) + ReLU -> (N, c4, 1, 1)
             ConvTranspose2d(c4, c3, 4, stride 1, pad 0) + ReLU -> (N, c3,  4,  4)
             ConvTranspose2d(c3, c2, 3, stride 2, pad 1) + ReLU -> (N, c2,  7,  7)
             ConvTranspose2d(c2, c1, 4, stride 2, pad 1) + ReLU -> (N, c1, 14, 14)
             ConvTranspose2d(c1, 1,  4, stride 2, pad 1)        -> (N,  1, 28, 28) -> flatten (N, 784)
"""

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


class MNIST_AE(nn.Module):
	def __init__(self, cfg: Config):
		super().__init__()
		# image (N, 1, 28, 28) -> latent code z (N, latent_dim)
		self.encoder = nn.Sequential(
			conv_encoder(cfg.model.conv_channels),
			nn.Linear(cfg.model.conv_channels[-1], cfg.model.latent_dim),
		)
		# latent code z -> logits of the reconstruction (N, 784); sigmoid(logits) are pixels in [0, 1]
		self.decoder = conv_decoder(cfg.model.latent_dim, cfg.model.conv_channels)

	def forward(self, x):
		z = self.encoder(x)
		return self.decoder(z), z


def loss_function(logits, x):
	"""Reconstruction loss: binary cross-entropy, summed over the pixels, averaged over the batch."""
	return F.binary_cross_entropy_with_logits(logits, x.flatten(1), reduction="sum") / x.size(0)
