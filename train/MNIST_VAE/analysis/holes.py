"""Holes in the latent space of a trained VAE: hole rate, mismatch and mutual information.

    cd train/MNIST_VAE
    python analysis/holes.py                                  # checkpoint of test_config.json
    python analysis/holes.py --checkpoint outputs/<run>/checkpoints/best.pt
    python analysis/holes.py --checks quick                   # skip the slow stability check

From other code (run_sweep.py calls this after every training run):

    from holes import run_hole_analysis
    report = run_hole_analysis(Path("outputs/<run>/checkpoints/best.pt"), checks="quick")

Works for any latent dimension. Output in outputs/<run>/analysis/<best|last>/holes/: holes.json,
holes.log and a figure: holes.png for 2D, holes.png (slices) and holes_3d.html for 3D, none above 3D
(there is also no grid integral above 3D; the Monte Carlo hole rate is the result).

For every image x_n the encoder gives a Gaussian posterior q(z|x_n) = N(mu_n, diag(sigma_n^2)).
Averaged over the N TRAINING images this is the aggregate posterior of equation (3) of the proposal
(Hoffman & Johnson, 2016), an exact mixture of N Gaussians:

    q_N(z) = (1/N) sum_n q(z | x_n)

ELBO surgery splits the average KL term of the training set in two:

    mean_n KL(q(z|x_n) || p(z))  =  I(n; z)  +  KL(q_N(z) || p(z))
    average KL                      mutual         mismatch
                                    information

The identity is exact when all three terms use the same set of images and the mismatch is estimated
with samples from q_N evaluated under q_N itself (the sample's own component included). The only
uncertainty is then Monte Carlo noise. I(n; z) is computed as average KL - mismatch, bounded by log N.

    mismatch   = E_{z ~ q_N}[log q_N(z) - log p(z)]
    reverse KL = E_{z ~ p}  [log p(z) - log q_N(z)]   (more sensitive to holes)

A hole is a region the prior covers but the encoder never uses, H = {z : log q_N(z) < tau}:

    hole rate  HR = P_{z ~ p}[ log q_N(z) < tau ]

tau answers "how sparse is the spot where an unseen image lands?": for every TEST image one z is
sampled from q(z|x) and tau is the 1st percentile of log q_N(z). The test images are disjoint from
the training images that build q_N, so HR and mismatch share the same q_N (as H1 needs) and tau is
not inflated by an image scoring itself.

Secondary quantities (for interpretation, not the primary result):
    leave-one-out mismatch   the same samples, each evaluated without its own component: removes the
                             small-scale "each image sits in its own narrow cloud" part of the mismatch
    I / log N                close to 1 means that small-scale part dominates (expected for large d)
    held-out decomposition   average KL, mismatch and I with q built from the test set instead

GMM mismatch (gmm_mismatch.py): when I / log N is close to 1 (d = 16) the exact mismatch above is
average KL - log N and no longer depends on the shape of the encoded data. mismatch_kl_gmm estimates
the mismatch of the smooth (population) aggregate posterior instead: a full-covariance Gaussian
mixture is fitted to samples of q_N and evaluated on samples from the test posteriors. It is a lower
bound and is computed for every dimension, so it can be compared with the exact estimate in 2D.

The prior is a parameter: any object with .sample((M,)) and .log_prob(z) works (standard normal,
Student-t, mixture of Gaussians, VampPrior ...). run_hole_analysis uses the prior the model was trained
with (model.prior.distribution(), with the learned parameters of the checkpoint); the synthetic sanity
checks always use N(0, I), because they test the estimators, not the model.
"""

import argparse
import contextlib
import json
import math
import sys
from pathlib import Path

# The training code of this folder is a set of flat modules (config.py, model.py, test.py, ...),
# so the folder itself has to be importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")  # write PNG files only, no GUI window
import matplotlib.pyplot as plt
import torch
from matplotlib.lines import Line2D
from torch.distributions import Distribution, Independent, Normal

from config import Config, load_test_config
from dataset import build_dataset
from model import MNIST_VAE
from gmm_mismatch import DEFAULT_COMPONENTS, gmm_mismatch
from priors import ChunkedLogProb
from test import analysis_dir, encode_dataset, resolve

LOG_2PI = math.log(2 * math.pi)


# --------------------------------------------------------------------------- #
# Gaussians, mixture, samplers
# --------------------------------------------------------------------------- #

def standard_normal_prior(dim: int) -> Distribution:
	"""p(z) = N(0, I), as an object with .sample and .log_prob. Used by the synthetic sanity checks, which
	test the estimators on codes of known shape (independent of the prior the model was trained with)."""
	return Independent(Normal(torch.zeros(dim), torch.ones(dim)), 1)


@torch.no_grad()
def covering_half_width(prior: Distribution, minimum: float, mass: float = 0.999, seed: int = 0,
                        samples: int = 200_000) -> float:
	"""Half width w of a cube [-w, w]^d that holds at least `mass` of the prior (at least `minimum`).

	Estimated from prior samples: the `mass` quantile of max_j |z_j|, rounded up to a whole number.
	Heavy-tailed or shifted priors (Student-t, a mixture) get a wider grid than N(0, I).
	"""
	z = sample_prior(prior, samples, seed)
	return max(minimum, math.ceil(torch.quantile(z.abs().amax(1), mass).item()))


@torch.no_grad()
def log_gaussians(z: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
	"""log N(z_i; mu_n, diag(sigma_n^2)) for every pair (i, n), shape (len(z), len(mu)).

	= -1/2 * sum_d [ (z_id - mu_nd)^2 / sigma_nd^2 + log sigma_nd^2 + log 2 pi ]
	"""
	diff = z[:, None, :] - mu[None, :, :]
	return -0.5 * (diff ** 2 / logvar.exp()[None] + logvar[None] + LOG_2PI).sum(-1)


@torch.no_grad()
def log_q_hat(z: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor,
              exclude: torch.Tensor | None = None, max_elements: int = 20_000_000) -> torch.Tensor:
	"""log q_hat(z) = logsumexp_n log q(z | x_n) - log N', the exact mixture of N' Gaussians.

	Computed in log space and in chunks of z, so neither underflow nor a huge (M x N') matrix occurs.
	exclude: optional component index per z that is left out (leave-one-out, N' - 1 components);
	only used to diagnose the bias of evaluating a sample under the mixture it came from.
	"""
	n = len(mu)
	chunk = max(1, max_elements // (n * mu.shape[1]))
	parts = []
	for start in range(0, len(z), chunk):
		log_q = log_gaussians(z[start:start + chunk], mu, logvar)  # (chunk, N')
		if exclude is None:
			parts.append(torch.logsumexp(log_q, dim=1) - math.log(n))
		else:
			log_q[torch.arange(len(log_q)), exclude[start:start + chunk]] = -math.inf
			parts.append(torch.logsumexp(log_q, dim=1) - math.log(n - 1))
	return torch.cat(parts)


@torch.no_grad()
def sample_gaussians(mu: torch.Tensor, logvar: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
	"""One sample z_n ~ N(mu_n, sigma_n^2) for every row: z = mu + sigma * eps, eps ~ N(0, I)."""
	return mu + torch.randn(mu.shape, generator=generator) * (0.5 * logvar).exp()


@torch.no_grad()
def sample_q_hat(mu: torch.Tensor, logvar: torch.Tensor, m: int, generator: torch.Generator):
	"""z_1 ... z_M ~ q_hat: pick a random component, then sample from its Gaussian.

	Returns the samples and the index of the component each one came from.
	"""
	component = torch.randint(len(mu), (m,), generator=generator)
	return sample_gaussians(mu[component], logvar[component], generator), component


@torch.no_grad()
def sample_prior(prior: Distribution, m: int, seed: int) -> torch.Tensor:
	"""z_1 ... z_M ~ p with a fixed seed (without touching the global random state)."""
	with torch.random.fork_rng():
		torch.manual_seed(seed)
		return prior.sample((m,))


def make_generator(seed: int) -> torch.Generator:
	return torch.Generator().manual_seed(seed)


def split_ab(n: int, fraction_b: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
	"""Split the indices 0 ... n-1 at random into two disjoint sets: A (builds q_hat) and B (calibrates tau)."""
	order = torch.randperm(n, generator=make_generator(seed))
	n_b = round(n * fraction_b)
	return order[n_b:], order[:n_b]


# --------------------------------------------------------------------------- #
# the metrics
# --------------------------------------------------------------------------- #

@torch.no_grad()
def calibrate_tau(mu_a, logvar_a, mu_b, logvar_b, quantile: float, generator: torch.Generator):
	"""tau = the `quantile` of log q_hat(z), with q_hat built from A and z ~ q(z|x_b), one z per image of B.

	A and B are disjoint. If B's own components were part of q_hat, every sample would be evaluated
	at the centre of its own Gaussian, the log-density would be inflated and tau biased upwards.
	Returns (tau, the log q_hat values the percentile was taken from).
	"""
	values = log_q_hat(sample_gaussians(mu_b, logvar_b, generator), mu_a, logvar_a)
	return torch.quantile(values.double(), quantile).item(), values


@torch.no_grad()
def mean_kl_monte_carlo(prior: Distribution, mu, logvar, samples_per_image: int, generator: torch.Generator):
	"""mean_n KL(q(z|x_n) || p) by Monte Carlo: average of log q(z|x_n) - log p(z) with z ~ q(z|x_n).

	Works for any prior with .log_prob. Returns (estimate, standard error over the images).
	"""
	n = len(mu)
	mu_k, logvar_k = mu.repeat(samples_per_image, 1), logvar.repeat(samples_per_image, 1)
	z = sample_gaussians(mu_k, logvar_k, generator)
	log_q = (-0.5 * ((z - mu_k) ** 2 / logvar_k.exp() + logvar_k + LOG_2PI)).sum(-1)
	per_image = (log_q - prior.log_prob(z)).view(samples_per_image, n).mean(0)
	return per_image.mean().item(), (per_image.std() / math.sqrt(n)).item()


@torch.no_grad()
def mean_kl_closed_form(mu: torch.Tensor, logvar: torch.Tensor) -> float:
	"""mean_n KL(N(mu_n, sigma_n^2) || N(0, I)) = mean_n 1/2 sum_d (mu^2 + sigma^2 - 1 - log sigma^2)."""
	return (0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).sum(-1)).mean().item()


@torch.no_grad()
def mismatch_kl(prior: Distribution, mu_a, logvar_a, m: int, generator: torch.Generator,
                leave_one_out: bool = False) -> dict:
	"""KL(q_hat || p) = E_{z ~ q_hat}[log q_hat(z) - log p(z)], Monte Carlo with M samples from q_hat.

	Each sample is evaluated under the full mixture, its own component included: this is the exact
	definition of the mismatch of equation (3). Returns {"kl", "se"}; with leave_one_out also
	{"loo", "loo_se"}: the same samples evaluated without their own component.
	"""
	z, component = sample_q_hat(mu_a, logvar_a, m, generator)
	log_p = prior.log_prob(z)
	values = log_q_hat(z, mu_a, logvar_a) - log_p
	out = {"kl": values.mean().item(), "se": (values.std() / math.sqrt(m)).item()}
	if leave_one_out:
		loo = log_q_hat(z, mu_a, logvar_a, exclude=component) - log_p
		out.update({"loo": loo.mean().item(), "loo_se": (loo.std() / math.sqrt(m)).item()})
	return out


@torch.no_grad()
def mutual_information_direct(mu, logvar, samples_per_image: int, generator: torch.Generator,
                              max_images: int = 5000) -> float:
	"""I(n; z) = mean_n E_{z ~ q(z|x_n)}[log q(z|x_n) - log q_hat(z)], estimated directly.

	Not needed for the result (which is average KL - mismatch); it checks the ELBO decomposition.
	The outer mean uses at most `max_images` random images (q_hat always uses all of them), which keeps
	the cost low for the training set.
	"""
	images = mu
	if len(mu) > max_images:
		keep = torch.randperm(len(mu), generator=generator)[:max_images]
		images, image_logvar = mu[keep], logvar[keep]
	else:
		image_logvar = logvar
	mu_k, logvar_k = images.repeat(samples_per_image, 1), image_logvar.repeat(samples_per_image, 1)
	z = sample_gaussians(mu_k, logvar_k, generator)
	log_q = (-0.5 * ((z - mu_k) ** 2 / logvar_k.exp() + logvar_k + LOG_2PI)).sum(-1)
	return (log_q - log_q_hat(z, mu, logvar)).mean().item()


@torch.no_grad()
def kl_decomposition(prior: Distribution, mu, logvar, m: int, kl_samples: int, generator: torch.Generator,
                     closed_form_kl: bool = False) -> dict:
	"""Equation (3) on one set of images: average KL, mismatch (same set) and I = average KL - mismatch."""
	average_kl, average_kl_se = mean_kl_monte_carlo(prior, mu, logvar, kl_samples, generator)
	mismatch = mismatch_kl(prior, mu, logvar, m, generator)
	out = {
		"n_images": len(mu), "average_kl_mc": average_kl, "average_kl_mc_se": average_kl_se,
		"mismatch_kl": mismatch["kl"], "mismatch_kl_se": mismatch["se"],
		"mutual_information": average_kl - mismatch["kl"],
		"mutual_information_se": math.hypot(average_kl_se, mismatch["se"]),
		"log_n_components": math.log(len(mu)),
	}
	out["mi_over_log_n"] = out["mutual_information"] / out["log_n_components"]
	if closed_form_kl:
		out["average_kl_closed_form"] = mean_kl_closed_form(mu, logvar)
	return out


@torch.no_grad()
def hole_rate_and_reverse_kl(prior: Distribution, mu_a, logvar_a, tau: float, m: int, seed: int) -> dict:
	"""From M samples z ~ p:  HR = mean 1[log q_hat(z) < tau]  and  reverse KL = mean [log p(z) - log q_hat(z)].

	The standard error of HR is sqrt(HR (1 - HR) / M).
	"""
	z = sample_prior(prior, m, seed)
	log_q = log_q_hat(z, mu_a, logvar_a)
	hole = log_q < tau
	hr = hole.float().mean().item()
	reverse = prior.log_prob(z) - log_q
	return {"hr": hr, "hr_se": math.sqrt(hr * (1 - hr) / m), "reverse_kl": reverse.mean().item(),
	        "reverse_kl_se": (reverse.std() / math.sqrt(m)).item(), "z": z, "hole": hole}


@torch.no_grad()
def grid_hole_rate(prior: Distribution, mu_a, logvar_a, tau: float, half_width: float, points: int) -> dict:
	"""HR_grid = sum over grid cells of p(z) * 1[log q_hat(z) < tau] * cell volume  (2 or 3 latent dimensions).

	Independent of the Monte Carlo estimate. Also returns the prior mass covered by the grid,
	sum p(z) * cell volume, which should be close to 1. The grid has points**D cells; log_q and log_p
	are returned with shape (points,) * D, indexed [dim D-1, ..., dim 1, dim 0]: in 2D [y, x], in 3D
	[z, y, x], so log_q[k] of a 3D grid is the 2D slice at latent dim 2 = axis[k].
	"""
	dims = mu_a.shape[1]
	axis = -half_width + (torch.arange(points) + 0.5) * (2 * half_width / points)  # cell centres
	grids = torch.meshgrid(*[axis] * dims, indexing="ij")
	cells = torch.stack([g.flatten() for g in reversed(grids)], dim=1)  # column j = latent dim j
	volume = (2 * half_width / points) ** dims
	log_q = log_q_hat(cells, mu_a, logvar_a)
	log_p = prior.log_prob(cells)
	prior_density = log_p.exp()
	return {
		"hr_grid": (prior_density * (log_q < tau)).sum().item() * volume,
		"prior_mass": prior_density.sum().item() * volume,
		"axis": axis, "log_q": log_q.view(*[points] * dims),
		"log_p": log_p.view(*[points] * dims), "area": volume,  # "area": the cell size (a volume in 3D)
	}


@torch.no_grad()
def analyze_holes(prior: Distribution, mu_a, logvar_a, mu_b, logvar_b, m: int = 20000, seed: int = 0,
                  quantile: float = 0.01, kl_samples: int = 16, grid_points: int = 400,
                  grid_half_width: float = 6.0, closed_form_kl: bool = False, prior_name: str = "",
                  set_names: tuple[str, str] = ("A", "B"), heldout_decomposition: bool = False) -> tuple[dict, dict]:
	"""All metrics for one prior. A builds q_hat and the KL terms of equation (3), B calibrates tau.

	For the VAE analysis A is the training set and B the test set (set_names records this in the
	results). heldout_decomposition: also compute equation (3) with q built from B (the held-out version).
	Returns (results, artifacts): results is JSON-serialisable, artifacts holds the arrays for plotting.
	closed_form_kl: also compare the Monte Carlo average KL with the closed form (standard normal prior only).
	"""
	generator = make_generator(seed)
	n_a = len(mu_a)
	tau, tau_values = calibrate_tau(mu_a, logvar_a, mu_b, logvar_b, quantile, generator)

	holes = hole_rate_and_reverse_kl(prior, mu_a, logvar_a, tau, m, seed)
	average_kl, average_kl_se = mean_kl_monte_carlo(prior, mu_a, logvar_a, kl_samples, generator)
	mismatch = mismatch_kl(prior, mu_a, logvar_a, m, generator, leave_one_out=True)
	mi = average_kl - mismatch["kl"]

	results = {
		"prior": prior_name or type(prior).__name__, "seed": seed, "num_prior_samples": m,
		"q_hat_set": set_names[0], "tau_set": set_names[1],
		"n_components_A": n_a, "n_calibration_B": len(mu_b), "tau_quantile": quantile, "tau": tau,
		"hole_rate_mc": holes["hr"], "hole_rate_mc_se": holes["hr_se"],
		"average_kl_mc": average_kl, "average_kl_mc_se": average_kl_se,
		"mismatch_kl": mismatch["kl"], "mismatch_kl_se": mismatch["se"],
		"mismatch_kl_leave_one_out": mismatch["loo"], "mismatch_kl_leave_one_out_se": mismatch["loo_se"],
		"mutual_information": mi, "mutual_information_se": math.hypot(average_kl_se, mismatch["se"]),
		"mutual_information_direct": mutual_information_direct(mu_a, logvar_a, 4, generator),
		"log_n_components": math.log(n_a), "mi_over_log_n": mi / math.log(n_a),
		"reverse_kl": holes["reverse_kl"], "reverse_kl_se": holes["reverse_kl_se"],
	}
	if closed_form_kl:
		results["average_kl_closed_form"] = mean_kl_closed_form(mu_a, logvar_a)
	if heldout_decomposition:
		results["heldout"] = {"set": set_names[1], **kl_decomposition(
			prior, mu_b, logvar_b, m, kl_samples, generator, closed_form_kl)}

	artifacts = {"tau_values": tau_values, "prior_samples": holes["z"], "hole": holes["hole"]}
	if mu_a.shape[1] in (2, 3) and grid_points > 0:
		grid = grid_hole_rate(prior, mu_a, logvar_a, tau, grid_half_width, grid_points)
		results.update({"hole_rate_grid": grid["hr_grid"], "grid_prior_mass": grid["prior_mass"],
		                "grid_half_width": grid_half_width, "grid_points": grid_points})
		artifacts["grid"] = grid
	return results, artifacts


# --------------------------------------------------------------------------- #
# sanity checks
# --------------------------------------------------------------------------- #

@torch.no_grad()
def synthetic_codes(kind: str, n: int, seed: int, dim: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
	"""Fake encoder outputs (mu, logvar) with a known shape, to test the pipeline.

	"ring":     mu on a circle (2D) or a sphere (3D) of radius 2.5 around the origin, sigma = 0.1. The
	            aggregate posterior is a thin shell, so the centre, where the standard normal prior has most
	            of its mass, is a known hole.
	"gaussian": mu ~ N(0, I), sigma = 0.1. The aggregate posterior is close to the prior: no big hole.
	"""
	generator = make_generator(seed)
	if kind == "ring" and dim == 2:
		angle = torch.rand(n, generator=generator) * 2 * math.pi
		mu = 2.5 * torch.stack([angle.cos(), angle.sin()], dim=1)
	elif kind == "ring":  # uniform on the sphere: normalised Gaussian vectors
		direction = torch.randn(n, dim, generator=generator)
		mu = 2.5 * direction / direction.norm(dim=1, keepdim=True)
	elif kind == "gaussian":
		mu = torch.randn(n, dim, generator=generator)
	else:
		raise ValueError(kind)
	return mu, torch.full((n, dim), math.log(0.1 ** 2))


@torch.no_grad()
def check_baseline(mu_a, logvar_a, tau: float, m: int, seed: int) -> dict:
	"""Test 1: sample from q_hat itself instead of the prior. HR should be about the 1% of tau.

	Two variants: "literal" evaluates each sample under the full mixture it came from, "leave-one-out"
	evaluates it under the mixture without its own component (what an unseen image would see).
	"""
	z, component = sample_q_hat(mu_a, logvar_a, m, make_generator(seed))
	literal = (log_q_hat(z, mu_a, logvar_a) < tau).float().mean().item()
	loo = (log_q_hat(z, mu_a, logvar_a, exclude=component) < tau).float().mean().item()
	return {"hr_literal": literal, "hr_leave_one_out": loo}


@torch.no_grad()
def check_synthetic(prior: Distribution, n: int, seed: int, m: int, grid_points: int) -> dict:
	"""Test 2: a ring (2D) or spherical shell (3D) of codes has a known hole in the centre, a Gaussian cloud does not."""
	dim = prior.event_shape[0]
	out = {}
	for kind in ("ring", "gaussian"):
		mu, logvar = synthetic_codes(kind, n, seed, dim)
		idx_a, idx_b = split_ab(n, 0.5, seed)
		results, _ = analyze_holes(prior, mu[idx_a], logvar[idx_a], mu[idx_b], logvar[idx_b], m=m, seed=seed,
		                           grid_points=grid_points, closed_form_kl=True, prior_name="standard_normal")
		out[kind] = results
	return out


@torch.no_grad()
def check_stability(prior: Distribution, mu_a, logvar_a, mu_b, logvar_b, quantile: float,
                    seeds=(0, 1, 2), m_values=(2000, 5000, 20000, 50000), n_values=(1000, 2500, 10000)) -> dict:
	"""Test 3: HR and mismatch for different M (number of prior samples) and N' (components of q_hat).

	The N' rows use random subsets of A (the training set) and show how much the mismatch of
	equation (3) depends on the number of images; the leave-one-out mismatch is listed next to it.
	Each setting is repeated with several seeds (mean +- std). tau is recalibrated (on B) for every N'.
	"""
	rows = {"M": [], "N": []}
	generator = make_generator(123)
	tau, _ = calibrate_tau(mu_a, logvar_a, mu_b, logvar_b, quantile, generator)
	for m in m_values:
		hr, mm = [], []
		for seed in seeds:
			hr.append(hole_rate_and_reverse_kl(prior, mu_a, logvar_a, tau, m, seed)["hr"])
			mm.append(mismatch_kl(prior, mu_a, logvar_a, m, make_generator(seed))["kl"])
		rows["M"].append({"M": m, "N_prime": len(mu_a), "hr_mean": float(torch.tensor(hr).mean()),
		                  "hr_std": float(torch.tensor(hr).std()), "mismatch_mean": float(torch.tensor(mm).mean()),
		                  "mismatch_std": float(torch.tensor(mm).std())})
	for n_sub in (*[n for n in n_values if n < len(mu_a)], len(mu_a)):
		hr, mm, loo = [], [], []
		for seed in seeds:
			subset = torch.randperm(len(mu_a), generator=make_generator(seed))[:n_sub]
			sub_tau, _ = calibrate_tau(mu_a[subset], logvar_a[subset], mu_b, logvar_b, quantile, make_generator(seed))
			hr.append(hole_rate_and_reverse_kl(prior, mu_a[subset], logvar_a[subset], sub_tau, 20000, seed)["hr"])
			mismatch = mismatch_kl(prior, mu_a[subset], logvar_a[subset], 20000, make_generator(seed), leave_one_out=True)
			mm.append(mismatch["kl"])
			loo.append(mismatch["loo"])
		rows["N"].append({"M": 20000, "N_prime": n_sub, "hr_mean": float(torch.tensor(hr).mean()),
		                  "hr_std": float(torch.tensor(hr).std()), "mismatch_mean": float(torch.tensor(mm).mean()),
		                  "mismatch_std": float(torch.tensor(mm).std()),
		                  "mismatch_loo_mean": float(torch.tensor(loo).mean()),
		                  "mismatch_loo_std": float(torch.tensor(loo).std())})
	return rows


def print_stability(stability: dict, checks: dict) -> None:
	checks["stability"] = stability
	print("3. stability (3 seeds each, mean +- std):")
	for key, label in (("M", "different M (N' fixed)"),
	                   ("N", "different N' = random subsets of the q_hat set (M = 20000, tau recalibrated)")):
		print(f"     {label}:")
		for row in stability[key]:
			loo = (f", leave-one-out = {row['mismatch_loo_mean']:.3f} +- {row['mismatch_loo_std']:.3f}"
			       if "mismatch_loo_mean" in row else "")
			print(f"       M={row['M']:>6} N'={row['N_prime']:>6}: HR = {row['hr_mean']:.2%} +- {row['hr_std']:.2%}, "
			      f"mismatch = {row['mismatch_mean']:.3f} +- {row['mismatch_std']:.3f}{loo}")


def sanity_checks(prior: Distribution, mu_a, logvar_a, mu_b, logvar_b, results: dict, quantile: float, seed: int,
                  stability: bool = True) -> dict:
	"""Run and print the sanity checks. Nothing is corrected: deviations are reported as they are.

	stability=False skips check 3 (stability over M and N'), by far the slowest one; the proposal needs
	it for the baseline (E1), not for every model.
	"""
	checks = {}
	print("\n=== sanity checks ===")

	# 1) baseline: samples from q_hat itself
	baseline = check_baseline(mu_a, logvar_a, results["tau"], results["num_prior_samples"], seed)
	checks["baseline"] = baseline
	print(f"1. baseline (samples from q_hat instead of the prior, expected about {quantile:.0%}; with q_hat from the\n"
	      f"   training set and tau from the test set, a gap to {quantile:.0%} also reflects train/test differences):\n"
	      f"     literal (evaluated under the mixture they came from): HR = {baseline['hr_literal']:.2%}\n"
	      f"     leave-one-out (own component removed):                HR = {baseline['hr_leave_one_out']:.2%}")

	# 2) synthetic ring with a known hole
	dim = mu_a.shape[1]
	synthetic = check_synthetic(standard_normal_prior(dim), 10000, seed, 20000, {2: 200, 3: 60}.get(dim, 0))
	checks["synthetic"] = synthetic
	ring, cloud = synthetic["ring"], synthetic["gaussian"]
	grid = lambda r: f", {r['hole_rate_grid']:.1%} (grid)" if "hole_rate_grid" in r else ""
	shape = {2: "ring  ", 3: "sphere"}.get(dim, "shell ")
	print(f"2. synthetic codes (N=10000, standard normal prior, {dim} dimensions):\n"
	      f"     {shape} of radius 2.5 (hole in the centre):  HR = {ring['hole_rate_mc']:.1%} (MC){grid(ring)}"
	      f"   -> {'PASS' if ring['hole_rate_mc'] > 0.5 else 'FAIL'} (expected clearly high)\n"
	      f"     Gaussian cloud (no hole):                 HR = {cloud['hole_rate_mc']:.1%} (MC){grid(cloud)}"
	      f"   -> {'PASS' if cloud['hole_rate_mc'] < 0.05 else 'FAIL'} (expected low)")

	# 3) stability over M and N'
	if not stability:
		print("3. stability: skipped (checks='quick')")
	else:
		print_stability(check_stability(prior, mu_a, logvar_a, mu_b, logvar_b, quantile), checks)

	# 4) mutual information bound
	mi, se, bound = results["mutual_information"], results["mutual_information_se"], results["log_n_components"]
	passed = -3 * se <= mi <= bound + 3 * se
	checks["mi_bound"] = {"mi": mi, "log_n_components": bound, "passed": passed}
	print(f"4. mutual information: I = {mi:.3f} +- {se:.3f} nats, bound log N' = {bound:.3f} "
	      f"-> {'PASS' if passed else 'FAIL'}; direct estimate {results['mutual_information_direct']:.3f}")
	return checks


# --------------------------------------------------------------------------- #
# figure and report
# --------------------------------------------------------------------------- #

@torch.no_grad()
def prior_mass_levels(grid: dict, masses=(0.393, 0.865, 0.989)) -> list[float]:
	"""log p(z) levels of the highest-density regions holding the given prior mass (works for any prior).

	For N(0, I) these masses are the 1, 2 and 3 sigma regions.
	"""
	density = grid["log_p"].exp().flatten()
	ordered, _ = density.sort(descending=True)
	cumulative = ordered.cumsum(0) * grid["area"]
	return sorted(math.log(ordered[min(int((cumulative < mass).sum()), len(ordered) - 1)].item()) for mass in masses)


@torch.no_grad()
def plot_holes(results: dict, artifacts: dict, data_codes: torch.Tensor, out_path: Path, plot_half_width: float = 5.0) -> Path:
	"""Left: log q_hat heat map, prior contours and the hole boundary. Right: data codes and prior samples."""
	grid, tau = artifacts["grid"], results["tau"]
	axis, log_q = grid["axis"].numpy(), grid["log_q"].numpy()
	half = float(grid["axis"].abs().max() + (axis[1] - axis[0]) / 2)

	fig, (left, right) = plt.subplots(1, 2, figsize=(15, 7))
	image = left.imshow(log_q, origin="lower", extent=(-half, half, -half, half), cmap="viridis",
	                    vmin=max(float(log_q.min()), tau - 12), vmax=float(log_q.max()))
	fig.colorbar(image, ax=left, shrink=0.8, label="log q_hat(z)")
	left.contour(axis, axis, log_q, levels=[tau], colors="red", linestyles="-", linewidths=2)
	left.contour(axis, axis, grid["log_p"].numpy(), levels=prior_mass_levels(grid), colors="white",
	             linestyles=["-", "--", ":"], linewidths=1.2)
	left.legend(handles=[Line2D([], [], color="red", linewidth=2, label=f"hole boundary: log q_hat = tau = {tau:.2f}"),
	                     Line2D([], [], color="white", linewidth=1.2, label="prior: regions with 39% / 86% / 99% mass")],
	            loc="lower center", bbox_to_anchor=(0.5, -0.16), fontsize=8, facecolor="0.4", labelcolor="white")
	left.set_title(f"log density of the aggregate posterior q_hat ({results.get('q_hat_set', 'A')} set)")

	z, hole = artifacts["prior_samples"].numpy(), artifacts["hole"].numpy()
	right.scatter(data_codes[:, 0], data_codes[:, 1], s=2, color="0.6", alpha=0.5, linewidths=0,
	              label=f"{results.get('tau_set', 'held-out')} data codes (mu)")
	right.scatter(z[~hole, 0], z[~hole, 1], s=2, color="tab:blue", alpha=0.35, linewidths=0, label="prior samples: covered")
	right.scatter(z[hole, 0], z[hole, 1], s=2, color="red", alpha=0.6, linewidths=0, label="prior samples: in a hole")
	right.legend(loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8, markerscale=5)
	right.set_title(f"hole rate HR = {results['hole_rate_mc']:.2%} (Monte Carlo), {results['hole_rate_grid']:.2%} (grid)")

	for ax in (left, right):
		ax.set_xlim(-plot_half_width, plot_half_width)
		ax.set_ylim(-plot_half_width, plot_half_width)
		ax.set_aspect("equal")
		ax.set_xlabel("latent dim 0")
		ax.set_ylabel("latent dim 1")
	fig.tight_layout()
	out_path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(out_path, dpi=150, bbox_inches="tight")
	plt.close(fig)
	return out_path


@torch.no_grad()
def plot_holes_slices(results: dict, artifacts: dict, data_codes: torch.Tensor, out_path: Path,
                      slice_values=(-1.0, 0.0, 1.0), thickness: float = 0.25, plot_half_width: float = 4.0) -> Path:
	"""3D version of plot_holes, as 2D slices at latent dim 2 = -1, 0, +1.

	Top row: log q_hat on the slice, the hole boundary (red) and the slice through the prior regions with
	39% / 86% / 99% of the mass (white). Bottom row: the data codes and prior samples whose dim 2 lies within
	+-thickness of the slice, blue = covered, red = in a hole.
	"""
	grid, tau = artifacts["grid"], results["tau"]
	axis = grid["axis"].numpy()
	half = float(grid["axis"].abs().max() + (axis[1] - axis[0]) / 2)
	levels = prior_mass_levels(grid)
	log_q_all = grid["log_q"]
	vmin, vmax = max(float(log_q_all.min()), tau - 12), float(log_q_all.max())
	z, hole = artifacts["prior_samples"].numpy(), artifacts["hole"].numpy()
	codes = data_codes.numpy()

	fig, axes = plt.subplots(2, len(slice_values), figsize=(6 * len(slice_values), 12), squeeze=False)
	for column, value in enumerate(slice_values):
		k = int(abs(grid["axis"] - value).argmin())  # the grid slice closest to the requested value
		top, bottom = axes[0][column], axes[1][column]
		image = top.imshow(log_q_all[k].numpy(), origin="lower", extent=(-half, half, -half, half), cmap="viridis",
		                   vmin=vmin, vmax=vmax)
		top.contour(axis, axis, log_q_all[k].numpy(), levels=[tau], colors="red", linewidths=2)
		top.contour(axis, axis, grid["log_p"][k].numpy(), levels=levels, colors="white",
		            linestyles=["-", "--", ":"], linewidths=1.2)
		top.set_title(f"log q_hat on the slice latent dim 2 = {axis[k]:.2f}")
		fig.colorbar(image, ax=top, shrink=0.8, label="log q_hat(z)")

		near_data = abs(codes[:, 2] - value) < thickness
		near = abs(z[:, 2] - value) < thickness
		bottom.scatter(codes[near_data, 0], codes[near_data, 1], s=3, color="0.6", alpha=0.5, linewidths=0,
		               label="held-out data codes (mu)")
		bottom.scatter(z[near & ~hole, 0], z[near & ~hole, 1], s=4, color="tab:blue", alpha=0.5, linewidths=0,
		               label="prior samples: covered")
		bottom.scatter(z[near & hole, 0], z[near & hole, 1], s=4, color="red", alpha=0.8, linewidths=0,
		               label="prior samples: in a hole")
		share = hole[near].mean() if near.any() else float("nan")
		bottom.set_title(f"|dim 2 - {value:g}| < {thickness:g}: {near.sum()} prior samples, {share:.1%} in a hole")
		for ax in (top, bottom):
			ax.set_xlim(-plot_half_width, plot_half_width)
			ax.set_ylim(-plot_half_width, plot_half_width)
			ax.set_aspect("equal")
			ax.set_xlabel("latent dim 0")
			ax.set_ylabel("latent dim 1")
	axes[0][0].legend(handles=[Line2D([], [], color="red", linewidth=2, label=f"hole boundary: log q_hat = tau = {tau:.2f}"),
	                           Line2D([], [], color="white", linewidth=1.2, label="prior: regions with 39% / 86% / 99% mass")],
	                  loc="lower left", fontsize=8, facecolor="0.4", labelcolor="white")
	axes[1][0].legend(loc="lower left", fontsize=8, markerscale=4)
	fig.suptitle(f"3D latent space, slices at latent dim 2 | hole rate HR = {results['hole_rate_mc']:.2%} (Monte Carlo), "
	             f"{results['hole_rate_grid']:.2%} (grid)", fontsize=13)
	fig.tight_layout()
	out_path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(out_path, dpi=130, bbox_inches="tight")
	plt.close(fig)
	return out_path


@torch.no_grad()
def save_holes_3d(results: dict, artifacts: dict, data_codes: torch.Tensor, out_path: Path, grid_stride: int = 2) -> Path:
	"""Interactive 3D figure (plotly, self-contained HTML): the prior samples in a hole (red) and covered
	(blue, hidden at first), the data codes (gray) and the hole boundary log q_hat = tau as a surface.

	The surface is drawn from every `grid_stride`-th grid point per axis to keep the file small.
	Click the legend to show or hide each part.
	"""
	import plotly.graph_objects as go

	z, hole = artifacts["prior_samples"].numpy(), artifacts["hole"].numpy()
	codes = data_codes.numpy()
	fig = go.Figure()
	grid = artifacts.get("grid")
	if grid is not None:
		axis = grid["axis"][::grid_stride]
		log_q = grid["log_q"][::grid_stride, ::grid_stride, ::grid_stride]  # [dim 2, dim 1, dim 0]
		g2, g1, g0 = torch.meshgrid(axis, axis, axis, indexing="ij")
		fig.add_trace(go.Isosurface(
			x=g0.flatten().numpy(), y=g1.flatten().numpy(), z=g2.flatten().numpy(), value=log_q.flatten().numpy(),
			isomin=results["tau"], isomax=results["tau"], surface_count=1, opacity=0.15,
			colorscale=[[0, "red"], [1, "red"]], showscale=False, caps=dict(x_show=False, y_show=False, z_show=False),
			name=f"hole boundary (log q_hat = tau = {results['tau']:.2f})", showlegend=True, hoverinfo="skip",
		))
	point_traces = (
		(codes, "held-out data codes (mu)", "#999999", 1.5, True),
		(z[~hole], "prior samples: covered", "#1f77b4", 1.5, "legendonly"),
		(z[hole], "prior samples: in a hole", "#d62728", 2.5, True),
	)
	for points, name, color, size, visible in point_traces:
		fig.add_trace(go.Scatter3d(
			x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers", name=f"{name} ({len(points)})",
			marker=dict(size=size, color=color, opacity=0.7), visible=visible,
			hovertemplate="z = (%{x:.2f}, %{y:.2f}, %{z:.2f})<extra>" + name + "</extra>",
		))
	axis_style = dict(showbackground=True, backgroundcolor="#f4f4f4", gridcolor="#ddd", zerolinecolor="#999")
	fig.update_layout(
		title=dict(text=f"Holes of the 3D latent space: HR = {results['hole_rate_mc']:.2%} (Monte Carlo), "
		                f"{results.get('hole_rate_grid', float('nan')):.2%} (grid)<br><sub>red points: prior samples with "
		                "log q_hat(z) < tau | red surface: hole boundary | click the legend to show or hide</sub>"),
		scene=dict(xaxis=dict(title="latent dim 0", **axis_style), yaxis=dict(title="latent dim 1", **axis_style),
		           zaxis=dict(title="latent dim 2", **axis_style), aspectmode="data"),
		legend=dict(itemsizing="constant"), margin=dict(l=0, r=0, t=60, b=0), template="plotly_white",
	)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	fig.write_html(out_path, include_plotlyjs=True, full_html=True)
	return out_path


def print_summary(results: dict) -> None:
	r = results
	print("=== hole analysis ===")
	print(f"prior: {r['prior']} | q_hat built from the {r['q_hat_set']} set: N = {r['n_components_A']} | tau calibrated on "
	      f"the {r['tau_set']} set: {r['n_calibration_B']} images | M = {r['num_prior_samples']} | seed {r['seed']}")
	print(f"tau (1st percentile of log q_hat on {r['tau_set']} samples) = {r['tau']:.3f}")
	grid = (f" | grid {r['hole_rate_grid']:.2%} (grid covers {r['grid_prior_mass']:.4%} of the prior mass)"
	        if "hole_rate_grid" in r else " (no grid integral above 3 dimensions)")
	print(f"hole rate  HR: Monte Carlo {r['hole_rate_mc']:.2%} +- {r['hole_rate_mc_se']:.2%}{grid}")
	closed = f" | closed form {r['average_kl_closed_form']:.3f}" if "average_kl_closed_form" in r else ""
	print(f"average KL (Monte Carlo) = {r['average_kl_mc']:.3f} +- {r['average_kl_mc_se']:.3f}{closed}")
	print(f"mismatch KL(q_hat || p)  = {r['mismatch_kl']:.3f} +- {r['mismatch_kl_se']:.3f}   <- equation (3), primary")
	print(f"mutual information I(n; z) = average KL - mismatch = {r['mutual_information']:.3f} +- "
	      f"{r['mutual_information_se']:.3f} (bound log N = {r['log_n_components']:.3f}, I / log N = "
	      f"{r['mi_over_log_n']:.2f}; direct estimate {r['mutual_information_direct']:.3f})")
	print(f"reverse KL(p || q_hat)   = {r['reverse_kl']:.3f} +- {r['reverse_kl_se']:.3f}")
	print(f"secondary: leave-one-out mismatch = {r['mismatch_kl_leave_one_out']:.3f} +- "
	      f"{r['mismatch_kl_leave_one_out_se']:.3f} (own component removed; difference "
	      f"{r['mismatch_kl'] - r['mismatch_kl_leave_one_out']:+.3f} = small-scale part)")
	if "mismatch_kl_gmm" in r:
		edge = " (largest K tried: more components might raise it)" if r["gmm_at_largest_k"] else ""
		print(f"GMM mismatch KL(q || p) = {r['mismatch_kl_gmm']:.3f} +- {r['mismatch_kl_gmm_se']:.3f} "
		      f"(lower bound, K = {r['gmm_components']}{edge})   <- population aggregate posterior")
	if "heldout" in r:
		h = r["heldout"]
		print(f"secondary: equation (3) on the {h['set']} set (N = {h['n_images']}): average KL {h['average_kl_mc']:.3f}, "
		      f"mismatch {h['mismatch_kl']:.3f} +- {h['mismatch_kl_se']:.3f}, I {h['mutual_information']:.3f} "
		      f"(I / log N = {h['mi_over_log_n']:.2f})")


class _Tee:
	"""Write to several streams at once (console and holes.log)."""

	def __init__(self, *streams):
		self.streams = streams

	def write(self, text):
		for stream in self.streams:
			stream.write(text)

	def flush(self):
		for stream in self.streams:
			stream.flush()


def load_checkpoint(checkpoint: Path) -> tuple[MNIST_VAE, Config]:
	"""The model of a checkpoint (on the cpu, eval mode) and its training config."""
	state = torch.load(checkpoint, map_location="cpu", weights_only=True)
	cfg = Config.model_validate(state["config"])
	model = MNIST_VAE(cfg)
	model.load_state_dict(state["model"])
	return model.eval(), cfg


@torch.no_grad()
def run_hole_analysis(checkpoint: Path, m: int = 20000, seed: int = 0, quantile: float = 0.01,
                      grid_points: int | None = None, grid_half_width: float = 6.0, checks: str = "full",
                      gmm_components: tuple[int, ...] | None = DEFAULT_COMPONENTS) -> dict:
	"""The whole analysis of one checkpoint: writes holes.json, holes.log and the figures into
	outputs/<run>/analysis/<best|last>/holes/ and returns the report (the content of holes.json).

	checks: "full" (all sanity checks), "quick" (without the slow stability check) or "none".
	grid_points: grid cells per axis, None = 400 in 2D, 60 in 3D (no grid above 3D).
	gmm_components: the numbers of mixture components tried for the GMM mismatch; None or () skips it.
	"""
	if checks not in ("full", "quick", "none"):
		raise ValueError(f"checks must be full, quick or none, got {checks!r}")
	checkpoint = Path(checkpoint).resolve()
	if not checkpoint.is_file():
		raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
	out_dir = analysis_dir(checkpoint) / "holes"
	out_dir.mkdir(parents=True, exist_ok=True)
	with open(out_dir / "holes.log", "w", encoding="utf-8") as log, \
			contextlib.redirect_stdout(_Tee(sys.stdout, log)):
		model, cfg = load_checkpoint(checkpoint)
		dims = cfg.model.latent_dim
		if grid_points is None:
			grid_points = {2: 400, 3: 60}.get(dims, 0)
		print(f"VAE: {checkpoint}")
		print(f"dataset {cfg.data.dataset} | latent_dim {dims} | checks {checks}")

		# q_hat (and equation (3)) uses the training set, tau the test set (disjoint, never seen in training).
		data_dir = resolve(cfg.data.data_dir)
		device = torch.device("cpu")
		train = encode_dataset(model, build_dataset(data_dir, train=True, dataset=cfg.data.dataset), device, keep_images=False)
		test = encode_dataset(model, build_dataset(data_dir, train=False, dataset=cfg.data.dataset), device, keep_images=False)
		mu_train, logvar_train = train["codes"], train["logvar"]  # posterior means and log-variances, (N, latent_dim)
		mu, logvar = test["codes"], test["logvar"]
		print(f"encoded {len(mu_train)} training images (q_hat) and {len(mu)} test images (tau)")
		# the prior the model was trained with (learned parameters from the checkpoint), as a torch distribution
		prior = ChunkedLogProb(model.prior.distribution())  # log_prob in chunks: a 500-component mixture is large
		prior_cfg = cfg.model.prior
		closed_form_kl = prior_cfg.type == "standard_normal"  # equation (2) exists for N(0, I) only
		if grid_points:
			grid_half_width = covering_half_width(prior, grid_half_width, seed=seed)
		print(f"prior: {prior_cfg.model_dump()} | grid [-{grid_half_width:g}, {grid_half_width:g}]^{dims}")

		results, artifacts = analyze_holes(
			prior, mu_train, logvar_train, mu, logvar, m=m, seed=seed, quantile=quantile,
			grid_points=grid_points, grid_half_width=grid_half_width, closed_form_kl=closed_form_kl,
			prior_name=prior_cfg.type, set_names=("train", "test"), heldout_decomposition=True)
		results.update({"dataset": cfg.data.dataset, "latent_dim": dims, "model_seed": cfg.seed,
		                "prior_config": prior_cfg.model_dump(), "likelihood": cfg.model.likelihood})
		if gmm_components:
			print(f"GMM mismatch: fitting K in {list(gmm_components)} to the training codes")
			results.update(gmm_mismatch(prior, mu_train, logvar_train, mu, logvar,
			                            components=tuple(gmm_components), seed=seed))
		print_summary(results)

		report = {"checkpoint": str(checkpoint), "checks": checks, "results": results}
		if checks != "none":
			report["sanity_checks"] = sanity_checks(prior, mu_train, logvar_train, mu, logvar,
			                                        results, quantile, seed, stability=checks == "full")

		json_path = out_dir / "holes.json"
		json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
		figures = []
		if dims in (2, 3):
			# show the data codes and the bulk of the prior: at least the old fixed range, at most the grid
			half = max(5.0 if dims == 2 else 4.0, math.ceil(max(
				torch.quantile(mu.abs().amax(1), 0.995).item(),
				torch.quantile(artifacts["prior_samples"].abs().amax(1), 0.99).item())))
			half = min(half, grid_half_width)
		if dims == 2:
			figures = [plot_holes(results, artifacts, mu, out_dir / "holes.png", plot_half_width=half)]
		elif dims == 3:
			figures = [plot_holes_slices(results, artifacts, mu, out_dir / "holes.png", plot_half_width=half),
			           save_holes_3d(results, artifacts, mu, out_dir / "holes_3d.html")]
		print(f"\nsaved {json_path}")
		for path in figures:
			print(f"saved {path}")
	return report


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Hole rate, mismatch and mutual information of a trained VAE.")
	parser.add_argument("--checkpoint", type=Path, default=None,
	                    help="checkpoint to analyse (default: checkpoint_path of test_config.json)")
	parser.add_argument("--m", type=int, default=20000, help="number of prior samples M (default 20000)")
	parser.add_argument("--seed", type=int, default=0)
	parser.add_argument("--quantile", type=float, default=0.01, help="tau is this percentile of log q_hat on the test set")
	parser.add_argument("--grid-points", type=int, default=None,
	                    help="grid cells per axis for the grid integral (default 400 in 2D, 60 in 3D, none above)")
	parser.add_argument("--grid-half-width", type=float, default=6.0, help="the grid covers [-w, w] on every axis")
	parser.add_argument("--checks", choices=("full", "quick", "none"), default="full",
	                    help="sanity checks: full, quick (without the slow stability check) or none")
	parser.add_argument("--no-checks", action="store_true", help="same as --checks none")
	parser.add_argument("--gmm-components", default=",".join(map(str, DEFAULT_COMPONENTS)),
	                    help="comma-separated numbers of components for the GMM mismatch, or 'none' to skip it")
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	checkpoint = resolve(args.checkpoint) if args.checkpoint else resolve(load_test_config().checkpoint_path)
	run_hole_analysis(checkpoint, m=args.m, seed=args.seed, quantile=args.quantile, grid_points=args.grid_points,
	                  grid_half_width=args.grid_half_width, checks="none" if args.no_checks else args.checks,
	                  gmm_components=parse_components(args.gmm_components))


def parse_components(text: str) -> tuple[int, ...]:
	"""'1,5,10' -> (1, 5, 10); 'none' or '' -> ()."""
	if text.strip().lower() in ("", "none"):
		return ()
	return tuple(int(k) for k in text.split(","))


if __name__ == "__main__":
	main()
