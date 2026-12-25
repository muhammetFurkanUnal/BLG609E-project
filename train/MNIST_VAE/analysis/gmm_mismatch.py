"""Mismatch KL(q(z) || p(z)) of the population aggregate posterior, via a Gaussian mixture fitted to it.

Why: the exact estimator of holes.py uses q_N(z) = (1/N) sum_n q(z|x_n), a mixture over the N training
images. For it I(n; z) <= log N, so as soon as the average KL is well above log N (d = 16: average KL
25-50 nats, log N = 11) its mismatch is average KL - log N: correct for the finite mixture of N narrow
clouds, but it measures the rate, not the shape of the encoded data, and is the same for every prior.

This module estimates the mismatch of the smooth (population) aggregate posterior instead:

    f        = full-covariance Gaussian mixture, fitted by EM to one sample z ~ q(z|x_n) per training image
    estimate = E_{z ~ q, held out}[log f(z) - log p(z)]  =  KL(q || p) - KL(q || f)  <=  KL(q || p)

The held-out samples come from the posteriors of the test images, so the estimate is a lower bound
(any misfit of f only lowers it). The number of components K is chosen on one half of the held-out
samples (largest held-out log-likelihood = largest estimate) and the estimate is reported on the other
half. Checked in 16 dimensions against distributions with a known KL: 99.9 % recovered for 10 clusters,
86 % for 300 narrow clusters, 89 % for a heavy-tailed Student-t product.
"""

import math

import torch
from torch.distributions import Distribution

DTYPE = torch.float64
DEFAULT_COMPONENTS = (1, 5, 10, 25, 50, 100, 200)


def _component_log_densities(x: torch.Tensor, log_w: torch.Tensor, mean: torch.Tensor,
                             chol: torch.Tensor, chunk: int = 16) -> torch.Tensor:
	"""log w_k + log N(x; mean_k, chol_k chol_k^T) for every point and component: (N, K)."""
	n, d = x.shape
	out = []
	for start in range(0, len(mean), chunk):
		m, c = mean[start:start + chunk], chol[start:start + chunk]
		diff = (x.T.unsqueeze(0) - m.unsqueeze(2))  # (k, d, N)
		sol = torch.linalg.solve_triangular(c, diff, upper=False)
		log_det = 2 * torch.log(torch.diagonal(c, dim1=1, dim2=2)).sum(1)  # (k,)
		out.append(log_w[start:start + chunk, None] - 0.5 * (sol ** 2).sum(1)
		           - 0.5 * log_det[:, None] - 0.5 * d * math.log(2 * math.pi))
	return torch.cat(out).T


def _kmeans_init(x: torch.Tensor, k: int, generator: torch.Generator, steps: int = 10) -> torch.Tensor:
	"""k-means++ seeding and a few Lloyd steps: the hard assignment that starts EM."""
	first = torch.randint(len(x), (1,), generator=generator).item()
	centres = [x[first]]
	dist = ((x - x[first]) ** 2).sum(1)
	for _ in range(k - 1):
		i = torch.multinomial(dist / dist.sum(), 1, generator=generator).item()
		centres.append(x[i])
		dist = torch.minimum(dist, ((x - x[i]) ** 2).sum(1))
	centres = torch.stack(centres)
	for _ in range(steps):
		assign = torch.cdist(x, centres).argmin(1)
		sums = torch.zeros_like(centres).index_add_(0, assign, x)
		counts = torch.bincount(assign, minlength=k).to(x.dtype)
		filled = counts > 0
		centres[filled] = sums[filled] / counts[filled, None]
	return torch.cdist(x, centres).argmin(1)


def fit_gmm(x: torch.Tensor, k: int, seed: int = 0, max_iter: int = 300, tol: float = 1e-6,
            reg: float = 1e-6) -> dict:
	"""Full-covariance Gaussian mixture fitted by EM. reg is added to every covariance diagonal.

	Both steps are one matrix product with the moments [x x^T, x] of the points: the M-step needs their weighted
	sums, and the log-density of a Gaussian is linear in them. Much faster than a loop over the components.
	"""
	x = x.to(DTYPE)
	n, d = x.shape
	generator = torch.Generator().manual_seed(seed)
	resp = torch.nn.functional.one_hot(_kmeans_init(x, k, generator), k).to(DTYPE)
	eye = reg * torch.eye(d, dtype=DTYPE)
	centre = x.mean(0)  # centred points keep the expanded squares small
	x = x - centre
	moments = torch.cat([(x[:, :, None] * x[:, None, :]).flatten(1), x], dim=1)  # (N, d^2 + d)
	previous, iterations = -math.inf, 0
	for iterations in range(1, max_iter + 1):
		nk = resp.sum(0) + 1e-10
		log_w = torch.log(nk / n)
		weighted = (resp.T @ moments) / nk[:, None]
		mean = weighted[:, d * d:]
		cov = weighted[:, :d * d].view(k, d, d) - mean[:, :, None] * mean[:, None, :] + eye
		chol = torch.linalg.cholesky(cov)
		precision = torch.cholesky_inverse(chol)
		linear = (precision @ mean[:, :, None]).squeeze(2)
		log_det = 2 * torch.log(torch.diagonal(chol, dim1=1, dim2=2)).sum(1)
		constant = log_w - 0.5 * ((linear * mean).sum(1) + log_det + d * math.log(2 * math.pi))
		parts = moments @ torch.cat([-0.5 * precision.flatten(1), linear], dim=1).T + constant
		log_lik = torch.logsumexp(parts, 1)
		resp = torch.exp(parts - log_lik[:, None])
		current = log_lik.mean().item()
		if current - previous < tol:
			break
		previous = current
	return {"log_w": log_w, "mean": mean + centre, "chol": chol, "train_log_lik": current, "iterations": iterations}


def gmm_log_prob(x: torch.Tensor, gmm: dict) -> torch.Tensor:
	return torch.logsumexp(_component_log_densities(x.to(DTYPE), gmm["log_w"], gmm["mean"], gmm["chol"]), 1)


def _sample_posteriors(mu: torch.Tensor, logvar: torch.Tensor, repeats: int, generator: torch.Generator) -> torch.Tensor:
	mu, std = mu.to(DTYPE).repeat(repeats, 1), (0.5 * logvar.to(DTYPE)).exp().repeat(repeats, 1)
	return mu + std * torch.randn(mu.shape, generator=generator, dtype=DTYPE)


@torch.no_grad()
def gmm_mismatch(prior: Distribution, mu_fit, logvar_fit, mu_heldout, logvar_heldout,
                 components=DEFAULT_COMPONENTS, heldout_samples: int = 5, seed: int = 0, verbose: bool = True) -> dict:
	"""Lower bound on KL(q || p) of the population aggregate posterior (see the module docstring).

	mu_fit, logvar_fit: posteriors of the images f is fitted to (one sample each), the training set.
	mu_heldout, logvar_heldout: posteriors of disjoint images (heldout_samples samples each), the test set;
	half of these samples choose K, the other half give the reported estimate and its standard error.
	"""
	generator = torch.Generator().manual_seed(seed)
	z_fit = _sample_posteriors(mu_fit, logvar_fit, 1, generator)
	z_heldout = _sample_posteriors(mu_heldout, logvar_heldout, heldout_samples, generator)
	order = torch.randperm(len(z_heldout), generator=generator)
	z_select, z_report = z_heldout[order[: len(order) // 2]], z_heldout[order[len(order) // 2:]]
	log_p_select = prior.log_prob(z_select.float()).to(DTYPE)
	log_p_report = prior.log_prob(z_report.float()).to(DTYPE)

	curve, best = [], None
	for k in components:
		gmm = fit_gmm(z_fit, k, seed)
		select = (gmm_log_prob(z_select, gmm) - log_p_select).mean().item()
		ratio = gmm_log_prob(z_report, gmm) - log_p_report
		entry = {"components": k, "iterations": gmm["iterations"], "train_log_lik": gmm["train_log_lik"],
		         "estimate_select": select, "estimate": ratio.mean().item(),
		         "estimate_se": (ratio.std() / math.sqrt(len(ratio))).item()}
		curve.append(entry)
		if verbose:
			print(f"  GMM K = {k:4d}: {entry['estimate']:.3f} +- {entry['estimate_se']:.3f} "
			      f"(selection half {select:.3f}, {gmm['iterations']} EM iterations)", flush=True)
		if best is None or select > best["estimate_select"]:
			best = entry
	return {"mismatch_kl_gmm": best["estimate"], "mismatch_kl_gmm_se": best["estimate_se"],
	        "gmm_components": best["components"], "gmm_at_largest_k": best["components"] == max(components),
	        "gmm_fit_images": len(z_fit), "gmm_heldout_samples": len(z_report), "gmm_curve": curve}
