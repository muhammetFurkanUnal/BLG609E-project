import torch
import torch.nn as nn
import torch.nn.functional as F

from config import IMAGE_HEIGHT, IMAGE_WIDTH, Config

INPUT_DIM = IMAGE_HEIGHT * IMAGE_WIDTH  # grayscale frame, flattened


class Encoder(nn.Module):
	"""x -> (mu, logvar). logvar is None when cfg.variational is False (plain AE)."""

	def __init__(self, cfg: Config):
		super().__init__()
		self.variational = cfg.variational
		self.trunk = nn.Sequential(
			nn.Linear(INPUT_DIM, cfg.model.enc_hidden),
			nn.ReLU(),
		)
		# Heads are linear: mu/logvar are unconstrained, so no ReLU here.
		self.mu_head = nn.Linear(cfg.model.enc_hidden, cfg.model.latent_dim)
		self.logvar_head = (
			nn.Linear(cfg.model.enc_hidden, cfg.model.latent_dim)
			if self.variational
			else None
		)

	def forward(self, x):
		h = self.trunk(x.view(x.size(0), -1))
		mu = self.mu_head(h)
		logvar = self.logvar_head(h) if self.logvar_head is not None else None
		return mu, logvar


class Decoder(nn.Module):
	"""z -> reconstruction logits (apply sigmoid for pixel values in [0, 1])."""

	def __init__(self, cfg: Config):
		super().__init__()
		self.net = nn.Sequential(
			nn.Linear(cfg.model.latent_dim, cfg.model.dec_hidden),
			nn.ReLU(),
			nn.Linear(cfg.model.dec_hidden, INPUT_DIM),
		)

	def forward(self, z):
		return self.net(z)


class FREY_FC(nn.Module):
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
