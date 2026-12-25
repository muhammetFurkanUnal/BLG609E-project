"""Checks of evaluate.py against independent computations and cases with a known answer.

    cd train/MNIST_VAE
    python analysis/check_metrics.py        # needs one trained d = 2 run of the sweep and the classifiers
"""

import math

import numpy as np
import torch
from scipy.linalg import sqrtm
from sklearn.metrics import roc_auc_score

import evaluate as ev  # sets the import paths; must come before the modules of the VAE folder
from classifier import load_classifier
from holes import load_checkpoint, log_q_hat, sample_prior

RUN = ev.HERE.parent / "outputs" / "sweep_priors" / "standard_normal_mnist_d2_s1"


def report(name: str, value: float, expected: float, tolerance: float) -> bool:
	ok = abs(value - expected) <= tolerance
	print(f"{'ok  ' if ok else 'FAIL'} {name}: {value:.4f}, expected {expected:.4f} +- {tolerance:g}")
	return ok


@torch.no_grad()
def bound_and_integral(model, x: torch.Tensor, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""log p(x) of a d = 2 model by numerical integration over z and with 1000 samples z ~ q(z|x), per image,
	and the effective number of samples (sum w)^2 / sum w^2 of the second estimate."""
	mu, logvar = ev.encode(model, x, device)
	prior, log_sigma = model.prior.distribution(), model.log_sigma_x()
	axis = torch.linspace(-12, 12, 100, device=device)  # posterior standard deviations around the mean

	def log_joint(image, z):
		error = (image - ev.decode(model, z, device)) ** 2
		return -(0.5 * error * torch.exp(-2 * log_sigma) + log_sigma + 0.5 * ev.LOG_2PI).sum(1) + prior.log_prob(z)

	integral, sampled, effective = [], [], []
	for i in range(len(x)):
		std = torch.exp(0.5 * logvar[i])
		z = torch.stack(torch.meshgrid(mu[i, 0] + std[0] * axis, mu[i, 1] + std[1] * axis, indexing="ij"), -1).view(-1, 2)
		cell = (std[0] * std[1] * (axis[1] - axis[0]) ** 2).log()
		integral.append((torch.logsumexp(log_joint(x[i], z), 0) + cell).item())
		eps = torch.randn(1000, 2, device=device)
		log_w = log_joint(x[i], mu[i] + eps * std) + 0.5 * (eps ** 2 + logvar[i] + ev.LOG_2PI).sum(1)
		sampled.append((torch.logsumexp(log_w, 0) - math.log(1000)).item())
		effective.append(torch.exp(2 * torch.logsumexp(log_w, 0) - torch.logsumexp(2 * log_w, 0)).item())
	return np.array(integral), np.array(sampled), np.array(effective)


@torch.no_grad()
def main() -> None:
	rng = np.random.default_rng(0)
	device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
	ok = []

	# Frechet distance: against the textbook formula, and with a constant (dead) feature
	a, b = rng.normal(size=(3000, 6)) @ rng.normal(size=(6, 6)), rng.normal(size=(3000, 6)) + 0.3
	cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
	expected = ((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(cov_a + cov_b - 2 * sqrtm(cov_a @ cov_b).real)
	ok.append(report("Frechet distance", ev.frechet_distance(a, b), expected, 1e-6))
	dead = np.zeros((3000, 1))
	ok.append(report("Frechet distance, constant feature", ev.frechet_distance(np.hstack([a, dead]), np.hstack([b, dead])), expected, 1e-6))

	# clustering accuracy: renamed labels are perfect, 10% wrong labels cost 10%
	labels = rng.integers(10, size=5000)
	clusters = rng.permutation(10)[labels]
	ok.append(report("clustering accuracy, renamed labels", ev.matched_accuracy(clusters, labels), 1, 0))
	clusters[:500] = (clusters[:500] + 1) % 10
	ok.append(report("clustering accuracy, 10% wrong", ev.matched_accuracy(clusters, labels), 0.9, 1e-9))

	# AUC of the agreement of the two hole metrics
	density = rng.normal(size=4000)
	confidence = 0.5 + 0.1 * density + rng.normal(size=4000) * 0.1
	ok.append(report("AUC", ev.agreement(density, -1, confidence, 0.45)["auc_low_density_predicts_low_confidence"],
	                 roc_auc_score(confidence < 0.45, -density), 1e-9))

	# train share: noisy copies of training images are found, noisy copies of test images are not
	images = ev.load_images("mnist", ev.resolve(ev.get_config().data.data_dir))
	chosen = torch.randperm(60_000, generator=torch.Generator().manual_seed(0))[:500]  # inside the candidate set
	noise = 0.05 * torch.randn(500, 784)
	ok.append(report("train share, copies of training images",
	                 ev.memorisation(images["train"][0][chosen].flatten(1) + noise, images, device)["train_share"], 1, 0.01))
	ok.append(report("train share, copies of test images",
	                 ev.memorisation(images["test"][0][:500].flatten(1) + noise, images, device)["train_share"], 0, 0.01))

	# the trained model: fast log q_N against holes.py, and log p(x) against a numerical integral over z
	model, _ = load_checkpoint(RUN / "checkpoints" / "best.pt")
	z = sample_prior(model.prior.distribution(), 500, 0)
	model.to(device)
	mu, logvar = ev.encode(model, images["train"][0], device)
	difference = np.abs(ev.AggregatePosterior(mu, logvar)(z) - log_q_hat(z.to(device), mu, logvar).cpu().numpy())
	ok.append(report("fast log q_N, median error", float(np.median(difference)), 0, 0.01))

	integral, sampled, effective = bound_and_integral(model, images["test"][0][:40].flatten(1).to(device), device)
	gap = integral - sampled
	good = effective > 50  # the proposal q(z|x) covers the true posterior: the estimate must agree
	print(f"     log p(x), integral - 1000 importance samples, 40 images: mean {gap.mean():.1f}, median {np.median(gap):.2f}, "
	      f"90% quantile {np.quantile(gap, 0.9):.1f} nats; {good.mean():.0%} of the images have more than 50 effective samples")
	ok.append(report("log p(x), images with more than 50 effective samples", sampled[good].mean(), integral[good].mean(), 0.5))
	ok.append(report("log p(x) never far above the integral (largest excess)", max(0, -gap.min()), 0, 3))

	clf, info = load_classifier("mnist", device)
	confidence, _ = ev.classify(clf, images["test"][0], device)
	ok.append(report("real test images below the 1% threshold", float((confidence < info["thresholds"]["real_p01"]).mean()), 0.01, 0.003))
	print(f"{sum(ok)} of {len(ok)} checks passed")
	raise SystemExit(0 if all(ok) else 1)


if __name__ == "__main__":
	main()
