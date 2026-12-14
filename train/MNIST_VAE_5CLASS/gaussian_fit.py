"""Fit a Gaussian to the latent codes of the training set and compare it with the test codes.

This looks for "holes": regions where the Gaussian (the sampling distribution) gives a high
probability but no training image is encoded. fit_and_plot() does everything:

    1. fit N(mu, Sigma) to the training codes (full covariance matrix), draw samples
    2. check that the samples reproduce mu and Sigma, and save mu and Sigma
    3. figure 1: test codes by digit + the samples + the 1, 2 and 3 sigma ellipses
       figure 2: the first 64 samples, decoded
       (figure 1 only for 2 latent dimensions; the fit is saved as results/vae_<dims>d_gauss_fit.pt)

The statistics are computed on the CPU (some operations are not supported on MPS).

Note what is fitted for a VAE: the codes are the posterior means mu, so the posterior noise sigma is
ignored, and the fitted Gaussian is not the VAE's own prior N(0, I).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNG files only, no GUI window
import matplotlib.pyplot as plt
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from torchvision.utils import make_grid

from model import IMAGE_SIZE
from plots import CMAP, digit_legend, present_digits, save_figure

ELLIPSE_LINESTYLES = {1: "-", 2: "--", 3: ":"}  # 1, 2 and 3 sigma


def fit_gaussian(codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
	"""Mean and full covariance matrix of the codes."""
	mu = codes.mean(0)
	cov = torch.cov(codes.T)  # the full matrix, not only its diagonal
	cov = (cov + cov.T) / 2  # remove floating-point asymmetry
	if torch.linalg.eigvalsh(cov).min() <= 0:  # not positive definite: add a small ridge
		cov = cov + 1e-5 * torch.eye(len(mu))
		print("Sigma was not positive definite: added 1e-5 * I")
	return mu, cov


def draw_samples(mu: torch.Tensor, cov: torch.Tensor, num_samples: int, seed: int) -> torch.Tensor:
	dist = torch.distributions.MultivariateNormal(mu, covariance_matrix=cov)
	with torch.random.fork_rng():  # a fixed seed without touching the global random state
		torch.manual_seed(seed)
		return dist.sample((num_samples,))


def check_samples(samples: torch.Tensor, mu: torch.Tensor, cov: torch.Tensor, max_z: float = 4.0) -> bool:
	"""Print mu, Sigma and its eigenvalues, and check that the samples reproduce mu and Sigma.

	For M Gaussian samples the standard error of a sample-mean entry is sqrt(Sigma_ii / M) and of a
	sample-covariance entry sqrt((Sigma_ij^2 + Sigma_ii * Sigma_jj) / (M - 1)). The check passes when
	every deviation is below `max_z` standard errors, i.e. when it is sampling noise only.
	"""
	m = len(samples)
	empirical_mu, empirical_cov = samples.mean(0), torch.cov(samples.T)
	variance = torch.diag(cov)
	z_mu = ((empirical_mu - mu) / torch.sqrt(variance / m)).abs().max().item()
	z_cov = ((empirical_cov - cov).abs() / torch.sqrt((cov ** 2 + variance[:, None] * variance[None, :]) / (m - 1))).max().item()
	relative_error = ((empirical_cov - cov).norm() / cov.norm()).item()
	passed = z_mu < max_z and z_cov < max_z

	rounded = lambda t: torch.round(t.double(), decimals=4).tolist()  # for printing
	eigenvalues = torch.linalg.eigvalsh(cov)
	print(f"mu = {rounded(mu)}")
	print(f"Sigma = {rounded(cov)}")
	print(f"eigenvalues of Sigma = {rounded(eigenvalues)} (std along the principal axes = {rounded(eigenvalues.sqrt())})")
	print(f"samples (M={m}): empirical mean = {rounded(empirical_mu)}, empirical cov = {rounded(empirical_cov)}")
	print(f"  largest deviation: mean {z_mu:.2f} standard errors, covariance {z_cov:.2f} standard errors, "
	      f"relative covariance error {relative_error:.4f} -> {'PASS (sampling noise only)' if passed else 'FAIL'}")
	return passed


def draw_ellipse(ax, mu: torch.Tensor, cov: torch.Tensor, k: float, **style) -> None:
	"""The k-sigma ellipse of N(mu, cov): all points at Mahalanobis distance k from the mean."""
	eigenvalues, eigenvectors = torch.linalg.eigh(cov)  # ascending: the last one is the long axis
	width, height = 2 * k * eigenvalues[1].sqrt().item(), 2 * k * eigenvalues[0].sqrt().item()
	angle = torch.rad2deg(torch.atan2(eigenvectors[1, 1], eigenvectors[0, 1])).item()
	ax.add_patch(Ellipse(mu.tolist(), width, height, angle=angle, fill=False, **style))


def plot_latent_space(samples: torch.Tensor, test: dict, mu: torch.Tensor, cov: torch.Tensor, out_path: Path) -> Path:
	"""Figure 1: test codes by digit, the Gaussian samples underneath, the 1/2/3 sigma ellipses."""
	fig, ax = plt.subplots(figsize=(9, 8))
	# The samples are grey, small and transparent, and drawn first, so the codes stay visible.
	ax.scatter(samples[:, 0], samples[:, 1], s=2, color="black", alpha=0.06, linewidths=0, zorder=1, rasterized=True)
	ax.scatter(test["codes"][:, 0], test["codes"][:, 1], s=4, alpha=0.8, linewidths=0, zorder=2,
	           c=[CMAP(int(label)) for label in test["labels"]])
	for k, linestyle in ELLIPSE_LINESTYLES.items():
		draw_ellipse(ax, mu, cov, k, edgecolor="crimson", linestyle=linestyle, linewidth=1.6, zorder=3)

	handles = digit_legend(present_digits(test["labels"]))
	handles.append(Line2D([], [], marker="o", linestyle="", color="black", alpha=0.4, markersize=4,
	                      label=f"Gaussian samples (M={len(samples)})"))
	handles += [Line2D([], [], color="crimson", linestyle=ls, label=f"{k}σ contour") for k, ls in ELLIPSE_LINESTYLES.items()]
	ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)

	# The axis limits cover the test codes, the samples and the 3 sigma ellipse.
	points = torch.cat([test["codes"], samples])
	reach = 3 * torch.diag(cov).sqrt()
	low = torch.minimum(points.min(0).values, mu - reach)
	high = torch.maximum(points.max(0).values, mu + reach)
	pad = 0.05 * (high - low)
	ax.set_xlim((low[0] - pad[0]).item(), (high[0] + pad[0]).item())
	ax.set_ylim((low[1] - pad[1]).item(), (high[1] + pad[1]).item())
	ax.set_aspect("equal", adjustable="box")
	ax.grid(True, linestyle=":", alpha=0.4)
	ax.set_xlabel("latent dim 0")
	ax.set_ylabel("latent dim 1")
	ax.set_title("VAE latent space with fitted Gaussian")
	return save_figure(fig, out_path, dpi=150, bbox_inches="tight")


@torch.no_grad()
def plot_decoded_samples(model, samples: torch.Tensor, device: torch.device, out_path: Path, count: int = 64) -> Path:
	"""Figure 2: the first `count` samples, decoded, as an 8 x 8 grid."""
	images = torch.sigmoid(model.decoder(samples[:count].to(device))).view(-1, 1, IMAGE_SIZE, IMAGE_SIZE).cpu()
	grid = make_grid(images, nrow=8, padding=2, pad_value=1.0)
	fig, ax = plt.subplots(figsize=(7, 7.4))
	ax.imshow(grid.permute(1, 2, 0).numpy(), interpolation="nearest")
	ax.axis("off")
	ax.set_title("VAE samples from fitted Gaussian")
	return save_figure(fig, out_path, dpi=150, bbox_inches="tight")


def fit_and_plot(model, train: dict, test: dict, device: torch.device, out_dir: Path, results_dir: Path,
                 checkpoint: Path | None = None, num_samples: int = 10000, seed: int = 0) -> dict:
	"""Fit the Gaussian to the training codes, check it, save it and draw both figures."""
	print(f"Z (train codes): {tuple(train['codes'].shape)} | Z_test: {tuple(test['codes'].shape)} "
	      f"| y_test: {tuple(test['labels'].shape)}")
	mu, cov = fit_gaussian(train["codes"])
	samples = draw_samples(mu, cov, num_samples, seed)
	check_samples(samples, mu, cov)

	results_dir.mkdir(parents=True, exist_ok=True)
	dims = train["codes"].shape[1]
	fit_path = results_dir / f"vae_{dims}d_gauss_fit.pt"  # the 2D and the 3D model each keep their own fit
	torch.save({"mu": mu, "Sigma": cov, "num_train": len(train["codes"]),
	            "checkpoint": str(checkpoint) if checkpoint is not None else None}, fit_path)

	paths = [fit_path]
	if dims == 2:  # the ellipse figure is a 2D plot
		paths.append(plot_latent_space(samples, test, mu, cov, out_dir / "latent_gaussian_fit.png"))
	paths.append(plot_decoded_samples(model, samples, device, out_dir / "latent_gaussian_samples.png"))
	return {"mu": mu, "Sigma": cov, "samples": samples, "paths": paths}
