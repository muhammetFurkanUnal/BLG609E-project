"""Holes in the latent space of a trained VAE: hole rate, mismatch and mutual information.

    cd train/MNIST_VAE
    python analysis/holes.py            # analysis + sanity checks, results next to the other analyses

For every image x_n the encoder gives a Gaussian posterior q(z|x_n) = N(mu_n, diag(sigma_n^2)).
Averaged over N' held-out images this is the aggregate posterior, an exact mixture of N' Gaussians:

    q_hat(z) = (1/N') sum_n q(z | x_n)

ELBO surgery (Hoffman & Johnson, 2016) splits the average KL term in two:

    mean_n KL(q(z|x_n) || p(z))  =  I(n; z)  +  KL(q_hat(z) || p(z))
    average KL                      mutual         mismatch
                                    information

    I(n; z) is computed as the difference (average KL - mismatch) and is bounded by log N'.
    mismatch   = E_{z ~ q_hat}[log q_hat(z) - log p(z)]
    reverse KL = E_{z ~ p}    [log p(z) - log q_hat(z)]   (more sensitive to holes)

A hole is a region the prior covers but the encoder never uses, H = {z : log q_hat(z) < tau}:

    hole rate  HR = P_{z ~ p}[ log q_hat(z) < tau ]

tau is calibrated on data that does not build q_hat: the held-out set is split into two disjoint
parts, A builds q_hat and B calibrates tau. For every image of B one z is sampled from q(z|x) and
tau is the 1st percentile of log q_hat(z). A perfect prior (p = the true aggregate posterior) would
then give HR = 1%.

The prior is a parameter: any object with .sample((M,)) and .log_prob(z) works (standard normal,
Student-t, mixture of Gaussians, VampPrior ...).
"""

import argparse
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

from config import load_test_config
from dataset import build_dataset
from test import analysis_dir, encode_dataset, load_for_inference, resolve

LOG_2PI = math.log(2 * math.pi)


# --------------------------------------------------------------------------- #
# Gaussians, mixture, samplers
# --------------------------------------------------------------------------- #

def standard_normal_prior(dim: int) -> Distribution:
	"""The prior of this VAE, p(z) = N(0, I), as an object with .sample and .log_prob.

	The training code has no such object: the prior only appears inside the closed-form KL.
	"""
	return Independent(Normal(torch.zeros(dim), torch.ones(dim)), 1)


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
def mismatch_kl(prior: Distribution, mu_a, logvar_a, m: int, generator: torch.Generator):
	"""KL(q_hat || p) = E_{z ~ q_hat}[log q_hat(z) - log p(z)], Monte Carlo with M samples from q_hat.

	Returns (estimate, standard error).
	"""
	z, _ = sample_q_hat(mu_a, logvar_a, m, generator)
	values = log_q_hat(z, mu_a, logvar_a) - prior.log_prob(z)
	return values.mean().item(), (values.std() / math.sqrt(m)).item()


@torch.no_grad()
def mutual_information_direct(mu, logvar, samples_per_image: int, generator: torch.Generator) -> float:
	"""I(n; z) = mean_n E_{z ~ q(z|x_n)}[log q(z|x_n) - log q_hat(z)], estimated directly.

	Not needed for the result (which is average KL - mismatch); it checks the ELBO decomposition.
	"""
	mu_k, logvar_k = mu.repeat(samples_per_image, 1), logvar.repeat(samples_per_image, 1)
	z = sample_gaussians(mu_k, logvar_k, generator)
	log_q = (-0.5 * ((z - mu_k) ** 2 / logvar_k.exp() + logvar_k + LOG_2PI)).sum(-1)
	return (log_q - log_q_hat(z, mu, logvar)).mean().item()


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
	"""HR_grid = sum over grid cells of p(z) * 1[log q_hat(z) < tau] * cell area  (2 latent dimensions only).

	Independent of the Monte Carlo estimate. Also returns the prior mass covered by the grid,
	sum p(z) * cell area, which should be close to 1.
	"""
	axis = -half_width + (torch.arange(points) + 0.5) * (2 * half_width / points)  # cell centres
	grid_x, grid_y = torch.meshgrid(axis, axis, indexing="xy")
	cells = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=1)
	area = (2 * half_width / points) ** 2
	log_q = log_q_hat(cells, mu_a, logvar_a)
	prior_density = prior.log_prob(cells).exp()
	return {
		"hr_grid": (prior_density * (log_q < tau)).sum().item() * area,
		"prior_mass": prior_density.sum().item() * area,
		"axis": axis, "log_q": log_q.view(points, points),
		"log_p": prior.log_prob(cells).view(points, points), "area": area,
	}


@torch.no_grad()
def analyze_holes(prior: Distribution, mu_a, logvar_a, mu_b, logvar_b, m: int = 20000, seed: int = 0,
                  quantile: float = 0.01, kl_samples: int = 16, grid_points: int = 400,
                  grid_half_width: float = 6.0, closed_form_kl: bool = False, prior_name: str = "") -> tuple[dict, dict]:
	"""All metrics for one prior. A builds q_hat (and the KL terms), B calibrates tau.

	Returns (results, artifacts): results is JSON-serialisable, artifacts holds the arrays for plotting.
	closed_form_kl: also compare the Monte Carlo average KL with the closed form (standard normal prior only).
	"""
	generator = make_generator(seed)
	n_a = len(mu_a)
	tau, tau_values = calibrate_tau(mu_a, logvar_a, mu_b, logvar_b, quantile, generator)

	holes = hole_rate_and_reverse_kl(prior, mu_a, logvar_a, tau, m, seed)
	average_kl, average_kl_se = mean_kl_monte_carlo(prior, mu_a, logvar_a, kl_samples, generator)
	mismatch, mismatch_se = mismatch_kl(prior, mu_a, logvar_a, m, generator)
	mi = average_kl - mismatch

	results = {
		"prior": prior_name or type(prior).__name__, "seed": seed, "num_prior_samples": m,
		"n_components_A": n_a, "n_calibration_B": len(mu_b), "tau_quantile": quantile, "tau": tau,
		"hole_rate_mc": holes["hr"], "hole_rate_mc_se": holes["hr_se"],
		"average_kl_mc": average_kl, "average_kl_mc_se": average_kl_se,
		"mismatch_kl": mismatch, "mismatch_kl_se": mismatch_se,
		"mutual_information": mi, "mutual_information_se": math.hypot(average_kl_se, mismatch_se),
		"mutual_information_direct": mutual_information_direct(mu_a, logvar_a, 4, generator),
		"log_n_components": math.log(n_a),
		"reverse_kl": holes["reverse_kl"], "reverse_kl_se": holes["reverse_kl_se"],
	}
	if closed_form_kl:
		results["average_kl_closed_form"] = mean_kl_closed_form(mu_a, logvar_a)

	artifacts = {"tau_values": tau_values, "prior_samples": holes["z"], "hole": holes["hole"]}
	if mu_a.shape[1] == 2 and grid_points > 0:
		grid = grid_hole_rate(prior, mu_a, logvar_a, tau, grid_half_width, grid_points)
		results.update({"hole_rate_grid": grid["hr_grid"], "grid_prior_mass": grid["prior_mass"],
		                "grid_half_width": grid_half_width, "grid_points": grid_points})
		artifacts["grid"] = grid
	return results, artifacts


# --------------------------------------------------------------------------- #
# sanity checks
# --------------------------------------------------------------------------- #

@torch.no_grad()
def synthetic_codes(kind: str, n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
	"""Fake encoder outputs (mu, logvar) with a known shape, to test the pipeline.

	"ring":     mu on a circle of radius 2.5 around the origin, sigma = 0.1. The aggregate posterior is a ring,
	            so the centre, where the standard normal prior has most of its mass, is a known hole.
	"gaussian": mu ~ N(0, I), sigma = 0.1. The aggregate posterior is close to the prior: no big hole.
	"""
	generator = make_generator(seed)
	if kind == "ring":
		angle = torch.rand(n, generator=generator) * 2 * math.pi
		mu = 2.5 * torch.stack([angle.cos(), angle.sin()], dim=1)
	elif kind == "gaussian":
		mu = torch.randn(n, 2, generator=generator)
	else:
		raise ValueError(kind)
	return mu, torch.full((n, 2), math.log(0.1 ** 2))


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
	"""Test 2: a ring of codes has a known hole in the centre, a Gaussian cloud does not."""
	out = {}
	for kind in ("ring", "gaussian"):
		mu, logvar = synthetic_codes(kind, n, seed)
		idx_a, idx_b = split_ab(n, 0.5, seed)
		results, _ = analyze_holes(prior, mu[idx_a], logvar[idx_a], mu[idx_b], logvar[idx_b], m=m, seed=seed,
		                           grid_points=grid_points, closed_form_kl=True, prior_name="standard_normal")
		out[kind] = results
	return out


@torch.no_grad()
def check_stability(prior: Distribution, mu_a, logvar_a, mu_b, logvar_b, quantile: float,
                    seeds=(0, 1, 2), m_values=(2000, 5000, 20000, 50000), n_values=(500, 1000, 2500)) -> dict:
	"""Test 3: HR and mismatch for different M (number of prior samples) and N' (components of q_hat).

	Each setting is repeated with several seeds (mean +- std). tau is recalibrated for every N'.
	"""
	rows = {"M": [], "N": []}
	generator = make_generator(123)
	tau, _ = calibrate_tau(mu_a, logvar_a, mu_b, logvar_b, quantile, generator)
	for m in m_values:
		hr, mm = [], []
		for seed in seeds:
			hr.append(hole_rate_and_reverse_kl(prior, mu_a, logvar_a, tau, m, seed)["hr"])
			mm.append(mismatch_kl(prior, mu_a, logvar_a, m, make_generator(seed))[0])
		rows["M"].append({"M": m, "N_prime": len(mu_a), "hr_mean": float(torch.tensor(hr).mean()),
		                  "hr_std": float(torch.tensor(hr).std()), "mismatch_mean": float(torch.tensor(mm).mean()),
		                  "mismatch_std": float(torch.tensor(mm).std())})
	for n_sub in (*n_values, len(mu_a)):
		hr, mm = [], []
		for seed in seeds:
			subset = torch.randperm(len(mu_a), generator=make_generator(seed))[:n_sub]
			sub_tau, _ = calibrate_tau(mu_a[subset], logvar_a[subset], mu_b, logvar_b, quantile, make_generator(seed))
			hr.append(hole_rate_and_reverse_kl(prior, mu_a[subset], logvar_a[subset], sub_tau, 20000, seed)["hr"])
			mm.append(mismatch_kl(prior, mu_a[subset], logvar_a[subset], 20000, make_generator(seed))[0])
		rows["N"].append({"M": 20000, "N_prime": n_sub, "hr_mean": float(torch.tensor(hr).mean()),
		                  "hr_std": float(torch.tensor(hr).std()), "mismatch_mean": float(torch.tensor(mm).mean()),
		                  "mismatch_std": float(torch.tensor(mm).std())})
	return rows


def sanity_checks(prior: Distribution, mu_a, logvar_a, mu_b, logvar_b, results: dict, quantile: float, seed: int) -> dict:
	"""Run and print the four sanity checks. Nothing is corrected: deviations are reported as they are."""
	checks = {}
	print("\n=== sanity checks ===")

	# 1) baseline: samples from q_hat itself
	baseline = check_baseline(mu_a, logvar_a, results["tau"], results["num_prior_samples"], seed)
	checks["baseline"] = baseline
	print(f"1. baseline (samples from q_hat instead of the prior, expected about {quantile:.0%}):\n"
	      f"     literal (evaluated under the mixture they came from): HR = {baseline['hr_literal']:.2%}\n"
	      f"     leave-one-out (own component removed):                HR = {baseline['hr_leave_one_out']:.2%}")

	# 2) synthetic ring with a known hole
	synthetic = check_synthetic(prior, 10000, seed, 20000, 200)
	checks["synthetic"] = synthetic
	ring, cloud = synthetic["ring"], synthetic["gaussian"]
	print(f"2. synthetic codes (N=10000, standard normal prior):\n"
	      f"     ring of radius 2.5 (hole in the centre):  HR = {ring['hole_rate_mc']:.1%} (MC), "
	      f"{ring['hole_rate_grid']:.1%} (grid)   -> {'PASS' if ring['hole_rate_mc'] > 0.5 else 'FAIL'} (expected clearly high)\n"
	      f"     Gaussian cloud (no hole):                 HR = {cloud['hole_rate_mc']:.1%} (MC), "
	      f"{cloud['hole_rate_grid']:.1%} (grid)   -> {'PASS' if cloud['hole_rate_mc'] < 0.05 else 'FAIL'} (expected low)")

	# 3) stability over M and N'
	stability = check_stability(prior, mu_a, logvar_a, mu_b, logvar_b, quantile)
	checks["stability"] = stability
	print("3. stability (3 seeds each, mean +- std):")
	for key, label in (("M", "different M (N' fixed)"), ("N", "different N' (M = 20000, tau recalibrated)")):
		print(f"     {label}:")
		for row in stability[key]:
			print(f"       M={row['M']:>6} N'={row['N_prime']:>5}: HR = {row['hr_mean']:.2%} +- {row['hr_std']:.2%}, "
			      f"mismatch = {row['mismatch_mean']:.3f} +- {row['mismatch_std']:.3f}")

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
	left.set_title("log density of the aggregate posterior q_hat")

	z, hole = artifacts["prior_samples"].numpy(), artifacts["hole"].numpy()
	right.scatter(data_codes[:, 0], data_codes[:, 1], s=2, color="0.6", alpha=0.5, linewidths=0, label="held-out data codes (mu)")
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


def print_summary(results: dict) -> None:
	r = results
	print("=== hole analysis ===")
	print(f"prior: {r['prior']} | A (builds q_hat): N' = {r['n_components_A']} | B (calibrates tau): {r['n_calibration_B']} "
	      f"| M = {r['num_prior_samples']} | seed {r['seed']}")
	print(f"tau (1st percentile of log q_hat on B samples) = {r['tau']:.3f}")
	print(f"hole rate  HR: Monte Carlo {r['hole_rate_mc']:.2%} +- {r['hole_rate_mc_se']:.2%} | "
	      f"grid {r['hole_rate_grid']:.2%} (grid covers {r['grid_prior_mass']:.4%} of the prior mass)")
	closed = f" | closed form {r['average_kl_closed_form']:.3f}" if "average_kl_closed_form" in r else ""
	print(f"average KL (Monte Carlo) = {r['average_kl_mc']:.3f} +- {r['average_kl_mc_se']:.3f}{closed}")
	print(f"mismatch KL(q_hat || p)  = {r['mismatch_kl']:.3f} +- {r['mismatch_kl_se']:.3f}")
	print(f"mutual information I(n; z) = average KL - mismatch = {r['mutual_information']:.3f} +- "
	      f"{r['mutual_information_se']:.3f} (bound log N' = {r['log_n_components']:.3f}; direct estimate "
	      f"{r['mutual_information_direct']:.3f})")
	print(f"reverse KL(p || q_hat)   = {r['reverse_kl']:.3f} +- {r['reverse_kl_se']:.3f}")


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Hole rate, mismatch and mutual information of the trained VAE.")
	parser.add_argument("--m", type=int, default=20000, help="number of prior samples M (default 20000)")
	parser.add_argument("--seed", type=int, default=0)
	parser.add_argument("--quantile", type=float, default=0.01, help="tau is this percentile of log q_hat on B")
	parser.add_argument("--calibration-fraction", type=float, default=0.5, help="share of the held-out set used as B")
	parser.add_argument("--grid-points", type=int, default=400, help="grid cells per axis for the grid integral")
	parser.add_argument("--grid-half-width", type=float, default=6.0, help="the grid covers [-w, w] on both axes")
	parser.add_argument("--no-checks", action="store_true", help="skip the sanity checks")
	return parser.parse_args()


@torch.no_grad()
def main() -> None:
	args = parse_args()
	model, cfg, device = load_for_inference()
	if cfg.model.latent_dim != 2:
		raise SystemExit(f"the grid integral needs latent_dim=2, the checkpoint has {cfg.model.latent_dim}")
	checkpoint = resolve(load_test_config().checkpoint_path)
	out_dir = analysis_dir(checkpoint) / "holes"
	print(f"VAE: {checkpoint}")

	# The held-out set is the MNIST test set (there is no separate validation set).
	data = encode_dataset(model, build_dataset(resolve(cfg.data.data_dir), train=False), device, keep_images=False)
	mu, logvar = data["codes"], data["logvar"]  # posterior means and log-variances, (10000, 2)
	idx_a, idx_b = split_ab(len(mu), args.calibration_fraction, args.seed)
	prior = standard_normal_prior(cfg.model.latent_dim)

	results, artifacts = analyze_holes(
		prior, mu[idx_a], logvar[idx_a], mu[idx_b], logvar[idx_b], m=args.m, seed=args.seed, quantile=args.quantile,
		grid_points=args.grid_points, grid_half_width=args.grid_half_width, closed_form_kl=True,
		prior_name="standard_normal")
	print_summary(results)

	report = {"checkpoint": str(checkpoint), "results": results}
	if not args.no_checks:
		report["sanity_checks"] = sanity_checks(prior, mu[idx_a], logvar[idx_a], mu[idx_b], logvar[idx_b],
		                                        results, args.quantile, args.seed)

	out_dir.mkdir(parents=True, exist_ok=True)
	json_path = out_dir / "holes.json"
	json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
	figure_path = plot_holes(results, artifacts, mu, out_dir / "holes.png")
	print(f"\nsaved {json_path}\nsaved {figure_path}")


if __name__ == "__main__":
	main()
