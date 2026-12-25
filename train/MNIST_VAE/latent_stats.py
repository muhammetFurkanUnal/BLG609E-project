"""Statistics of the latent codes: how are the training and the test codes distributed?

The codes are the means mu of the encoded distributions. For the VAE the report also describes
the posterior noise (sigma) and the KL term per dimension.

analyze() writes three files into the analysis folder of the run:
    latent_statistics.md        the tables below (also printed to the console)
    latent_statistics.csv       the per-dimension numbers of both splits
    latent_statistics_hist.png  histograms with the fitted normal and N(0, 1)
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNG files only, no GUI window
import matplotlib.pyplot as plt
import numpy as np
import torch

from plots import save_figure

NORMAL_WITHIN = {1: 0.682689, 2: 0.9545, 3: 0.9973}  # share of a normal variable within k std of its mean


# --------------------------------------------------------------------------- #
# numbers
# --------------------------------------------------------------------------- #

def normal_cdf(x: torch.Tensor) -> torch.Tensor:
	return 0.5 * (1 + torch.erf(x / 2 ** 0.5))


def ks_distance(ordered: torch.Tensor, cdf: torch.Tensor) -> float:
	"""Kolmogorov-Smirnov distance D = largest gap between the empirical CDF and `cdf`.

	`ordered` are the values in ascending order, `cdf` the CDF evaluated at them.
	"""
	n = len(ordered)
	rank = torch.arange(1, n + 1, dtype=ordered.dtype)
	return max((rank / n - cdf).max().item(), (cdf - (rank - 1) / n).max().item())


def dimension_statistics(codes: torch.Tensor, logvar: torch.Tensor) -> list[dict]:
	"""Statistics of every latent dimension of the codes mu (N, D): one dict per dimension.

	logvar (same shape) adds the posterior columns: sigma of q(z|x), the KL per dimension and the
	std of the aggregated posterior, sqrt(Var(mu) + E[sigma^2]) (the std of sampled instead of mean codes).
	"""
	x = codes.double()
	n, dims = x.shape
	probs = torch.tensor([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], dtype=torch.float64)
	rows = []
	for j in range(dims):
		v = x[:, j]
		mean, std = v.mean(), v.std()
		standardized = (v - mean) / v.std(unbiased=False)
		q = torch.quantile(v, probs)
		ordered = v.sort().values
		row = {
			"dim": j, "n": n, "min": v.min().item(), "max": v.max().item(),
			"mean": mean.item(), "std": std.item(), "median": q[3].item(),
			"p1": q[0].item(), "p5": q[1].item(), "p25": q[2].item(),
			"p75": q[4].item(), "p95": q[5].item(), "p99": q[6].item(),
			"skew": standardized.pow(3).mean().item(),
			"ex_kurtosis": standardized.pow(4).mean().item() - 3,
			"ks_fitted": ks_distance(ordered, normal_cdf((ordered - mean) / std)),
			"ks_standard": ks_distance(ordered, normal_cdf(ordered)),
		}
		for k in NORMAL_WITHIN:
			row[f"within_{k}sigma"] = ((v - mean).abs() <= k * std).double().mean().item()
		lv = logvar[:, j].double()
		sigma = torch.exp(0.5 * lv)
		row["post_sigma_mean"] = sigma.mean().item()
		row["post_sigma_min"] = sigma.min().item()
		row["post_sigma_max"] = sigma.max().item()
		row["kl_mean"] = (0.5 * (v.pow(2) + sigma.pow(2) - 1 - lv)).mean().item()
		row["aggregated_std"] = (v.var() + sigma.pow(2).mean()).sqrt().item()
		rows.append(row)
	return rows


def joint_statistics(train_codes: torch.Tensor, test_codes: torch.Tensor) -> dict:
	"""Statistics over all dimensions together, for the training and the test codes.

	The Mahalanobis distance always uses the Gaussian fitted to the TRAINING codes, so the test row
	shows how well that Gaussian describes unseen data. In D dimensions the k-sigma ellipsoid of a
	Gaussian holds the fraction P(chi-square_D <= k^2) of the points ("expected").
	"""
	train, test = train_codes.double(), test_codes.double()
	dims = train.shape[1]
	mean, cov = train.mean(0), torch.cov(train.T).reshape(dims, dims)
	inverse = torch.linalg.inv(cov)
	half_dims = torch.tensor(dims / 2, dtype=torch.float64)
	result = {"expected": {
		k: torch.special.gammainc(half_dims, torch.tensor(k * k / 2, dtype=torch.float64)).item()
		for k in NORMAL_WITHIN
	}}
	for name, codes in (("train", train), ("test", test)):
		diff = codes - mean
		distance_squared = torch.einsum("ni,ij,nj->n", diff, inverse, diff)
		corr = torch.corrcoef(codes.T).reshape(dims, dims)
		norms = codes.norm(dim=1)
		result[name] = {
			"corr_01": corr[0, 1].item(),
			"mean_abs_corr": corr[~torch.eye(dims, dtype=torch.bool)].abs().mean().item(),
			"norm_mean": norms.mean().item(), "norm_median": norms.median().item(), "norm_max": norms.max().item(),
			**{f"within_ellipse_{k}": (distance_squared <= k * k).double().mean().item() for k in NORMAL_WITHIN},
		}
	return result


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #

def num(value: float) -> str:
	return f"{value:.3f}"


def pct(value: float) -> str:
	return f"{100 * value:.1f}%"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
	lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
	lines += ["| " + " | ".join(row) + " |" for row in rows]
	return "\n".join(lines)


def build_report(per_dim: dict, joint: dict, n_train: int, n_test: int, checkpoint: Path | None) -> str:
	"""All tables as one markdown text."""
	dims = len(per_dim["train"])
	ks_critical = lambda n: f"{0.886 / n ** 0.5:.4f}"  # approximate 5% critical value when mean and std are estimated
	text = ["# Latent code statistics (VAE)", "",
	        f"Codes are the means mu of the encoded distributions. Latent dimensions: {dims}. "
	        f"Train: N={n_train}, test: N={n_test}."
	        + (f" Checkpoint: {checkpoint}" if checkpoint is not None else "")]

	text += ["", "## Location and spread (per dimension)", "", markdown_table(
		["split", "dim", "n", "min", "max", "mean", "std", "median", "p1", "p5", "p95", "p99"],
		[[split, str(r["dim"]), str(r["n"]), *(num(r[key]) for key in
		  ("min", "max", "mean", "std", "median", "p1", "p5", "p95", "p99"))]
		 for split in per_dim for r in per_dim[split]])]

	text += ["", "## Normality of each dimension", "",
	         "Reference for a normal variable: skewness 0, excess kurtosis 0, 68.3% / 95.4% / 99.7% of the values "
	         "within 1 / 2 / 3 std of the mean. `KS fitted` is the Kolmogorov-Smirnov distance D to a normal with "
	         "the same mean and std. It is a distance only (no p-value), because the parameters are estimated from "
	         f"the same data. Approximate 5% critical value (Lilliefors): {ks_critical(n_train)} for train, "
	         f"{ks_critical(n_test)} for test; a larger D rejects normality. `KS N(0,1)` is the distance to the "
	         "standard normal (the prior of the standard-normal VAE; a reference only for the other priors).", ""]
	normal_row = ["normal", "-", "0.000", "0.000", "-", "-", *(pct(v) for v in NORMAL_WITHIN.values())]
	text.append(markdown_table(
		["split", "dim", "skewness", "excess kurtosis", "KS fitted", "KS N(0,1)", "within 1σ", "within 2σ", "within 3σ"],
		[[split, str(r["dim"]), num(r["skew"]), num(r["ex_kurtosis"]), f"{r['ks_fitted']:.4f}",
		  f"{r['ks_standard']:.4f}", *(pct(r[f"within_{k}sigma"]) for k in NORMAL_WITHIN)]
		 for split in per_dim for r in per_dim[split]] + [normal_row]))

	text += ["", "## All dimensions together", "",
	         "The ellipse shares use the Gaussian fitted to the TRAINING codes (mean and full covariance); "
	         "`expected` is what a true Gaussian would give, P(chi-square <= k²).", ""]
	joint_rows = [[split, num(joint[split]["corr_01"]), num(joint[split]["mean_abs_corr"]),
	               num(joint[split]["norm_mean"]), num(joint[split]["norm_median"]), num(joint[split]["norm_max"]),
	               *(pct(joint[split][f"within_ellipse_{k}"]) for k in NORMAL_WITHIN)] for split in ("train", "test")]
	joint_rows.append(["expected (Gaussian)", "-", "-", "-", "-", "-", *(pct(v) for v in joint["expected"].values())])
	text.append(markdown_table(
		["split", "corr(dim 0, dim 1)", "mean abs corr", "‖z‖ mean", "‖z‖ median", "‖z‖ max",
		 "inside 1σ ellipse", "inside 2σ ellipse", "inside 3σ ellipse"], joint_rows))

	text += ["", "## Posterior noise", "",
	         "sigma is the std of the encoded distribution q(z|x); N(0, I) has sigma = 1. `KL to N(0,1)` is the "
	         "closed-form KL of each dimension to the standard normal: the KL term of the standard-normal VAE, a "
	         "reference only for the other priors (their KL term is in holes.json). `aggregated std` = "
	         "sqrt(Var(mu) + E[sigma²]) is the std of the codes if they were sampled instead of using the means.", "",
	         markdown_table(
		         ["split", "dim", "mean σ", "min σ", "max σ", "KL to N(0,1) (nats, mean)", "aggregated std"],
		         [[split, str(r["dim"]), num(r["post_sigma_mean"]), num(r["post_sigma_min"]), num(r["post_sigma_max"]),
		           num(r["kl_mean"]), num(r["aggregated_std"])] for split in per_dim for r in per_dim[split]])]
	return "\n".join(text) + "\n"


def save_csv(per_dim: dict, path: Path) -> Path:
	rows = [{"split": split, **r} for split in per_dim for r in per_dim[split]]
	with open(path, "w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=list(rows[0]))
		writer.writeheader()
		writer.writerows(rows)
	return path


def save_histograms(codes: dict, per_dim: dict, path: Path) -> Path:
	"""Histogram of every dimension (at most 6) for the training and the test codes."""
	columns = min(len(per_dim["train"]), 6)
	fig, axes = plt.subplots(2, columns, figsize=(4.2 * columns, 7), squeeze=False)
	for row, split in enumerate(("train", "test")):
		for j in range(columns):
			ax, r = axes[row][j], per_dim[split][j]
			values = codes[split][:, j].numpy()
			xs = np.linspace(values.min(), values.max(), 400)
			ax.hist(values, bins=60, density=True, color="steelblue", alpha=0.75, label="histogram")
			fitted_normal = np.exp(-0.5 * ((xs - r["mean"]) / r["std"]) ** 2) / (r["std"] * (2 * np.pi) ** 0.5)
			ax.plot(xs, fitted_normal, color="crimson", linewidth=1.5, label="fitted normal")
			ax.plot(xs, np.exp(-0.5 * xs ** 2) / (2 * np.pi) ** 0.5, color="gray", linestyle="--",
			        linewidth=1.2, label="N(0, 1)")
			ax.set_title(f"{split}, dim {j}: mean {r['mean']:.2f}, std {r['std']:.2f}\n"
			             f"skew {r['skew']:.2f}, excess kurtosis {r['ex_kurtosis']:.2f}", fontsize=9)
			ax.set_xlabel("code value")
			if j == 0:
				ax.set_ylabel("density")
	axes[0][0].legend(fontsize=8)
	fig.suptitle("VAE: distribution of the latent codes")
	fig.tight_layout()
	return save_figure(fig, path, dpi=130)


def analyze(train: dict, test: dict, out_dir: Path, checkpoint: Path | None = None) -> dict:
	"""Compute the statistics, print the report and write the report, the csv and the histograms."""
	codes = {"train": train["codes"], "test": test["codes"]}
	per_dim = {"train": dimension_statistics(train["codes"], train["logvar"]),
	           "test": dimension_statistics(test["codes"], test["logvar"])}
	joint = joint_statistics(codes["train"], codes["test"])

	report = build_report(per_dim, joint, len(codes["train"]), len(codes["test"]), checkpoint)
	print(report)

	out_dir.mkdir(parents=True, exist_ok=True)
	report_path = out_dir / "latent_statistics.md"
	report_path.write_text(report, encoding="utf-8")
	paths = [
		report_path,
		save_csv(per_dim, out_dir / "latent_statistics.csv"),
		save_histograms(codes, per_dim, out_dir / "latent_statistics_hist.png"),
	]
	return {"per_dim": per_dim, "joint": joint, "paths": paths}
