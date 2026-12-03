import torch
import torch.nn as nn
import torch.nn.functional as F

from config import IMAGE_HEIGHT, IMAGE_WIDTH, Config

# Two stride-2 convs halve the frame twice: 28x20 -> 14x10 -> 7x5. Both sides must be
# divisible by 4 so the transpose convs in the decoder restore the exact size.
assert IMAGE_HEIGHT % 4 == 0 and IMAGE_WIDTH % 4 == 0
FEAT_H, FEAT_W = IMAGE_HEIGHT // 4, IMAGE_WIDTH // 4


class Encoder(nn.Module):
	"""x (N, 1, 28, 20) -> (mu, logvar). logvar is None when cfg.variational is False (plain AE)."""

	def __init__(self, cfg: Config):
		super().__init__()
		self.variational = cfg.variational
		c = cfg.model.base_channels
		self.conv = nn.Sequential(
			nn.Conv2d(1, c, kernel_size=4, stride=2, padding=1),  # -> (c, 14, 10)
			nn.ReLU(),
			nn.Conv2d(c, 2 * c, kernel_size=4, stride=2, padding=1),  # -> (2c, 7, 5)
			nn.ReLU(),
			nn.Flatten(),
		)
		features = 2 * c * FEAT_H * FEAT_W
		# Heads are linear: mu/logvar are unconstrained, so no ReLU here.
		self.mu_head = nn.Linear(features, cfg.model.latent_dim)
		self.logvar_head = (
			nn.Linear(features, cfg.model.latent_dim) if self.variational else None
		)

	def forward(self, x):
		h = self.conv(x)
		mu = self.mu_head(h)
		logvar = self.logvar_head(h) if self.logvar_head is not None else None
		return mu, logvar


class Decoder(nn.Module):
	"""z -> flattened reconstruction logits (N, 28*20); apply sigmoid for pixels in [0, 1]."""

	def __init__(self, cfg: Config):
		super().__init__()
		c = cfg.model.base_channels
		self.channels = 2 * c
		self.fc = nn.Sequential(
			nn.Linear(cfg.model.latent_dim, self.channels * FEAT_H * FEAT_W),
			nn.ReLU(),
		)
		self.deconv = nn.Sequential(
			nn.ConvTranspose2d(2 * c, c, kernel_size=4, stride=2, padding=1),  # -> (c, 14, 10)
			nn.ReLU(),
			nn.ConvTranspose2d(c, 1, kernel_size=4, stride=2, padding=1),  # -> (1, 28, 20)
		)

	def forward(self, z):
		h = self.fc(z).view(-1, self.channels, FEAT_H, FEAT_W)
		# Flattened so train.py / test.py / loss_function work the same as for the FC model.
		return self.deconv(h).flatten(1)


class FREY_CNN(nn.Module):
	def __init__(self, cfg: Config):
		super().__init__()
		self.variational = cfg.variational
		self.image_shape = (IMAGE_HEIGHT, IMAGE_WIDTH)
		self.encoder = Encoder(cfg)
		self.decoder = Decoder(cfg)

	def reparameterize(self, mu, logvar):
		if logvar is None:  # plain AE: use the deterministic code
			return mu
		std = torch.exp(0.5 * logvar)
		return mu + torch.randn_like(std) * std

	def forward(self, x):
		mu, logvar = self.encoder(x)
		z = self.reparameterize(mu, logvar)
		logits = self.decoder(z)
		return logits, mu, logvar

	@torch.no_grad()
	def reconstruct(self, x):
		logits, _, _ = self.forward(x)
		return torch.sigmoid(logits)


def loss_function(logits, x, mu, logvar, beta: float):
	"""Returns (total, recon, kl). KL is 0 and ignored for the plain AE.

	Both terms are summed over pixels/latents and averaged over the batch.
	"""
	x = x.view(x.size(0), -1)
	batch = x.size(0)
	recon = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / batch

	if logvar is None:
		kl = torch.zeros((), device=recon.device)
		return recon, recon, kl

	kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch
	return recon + beta * kl, recon, kl
