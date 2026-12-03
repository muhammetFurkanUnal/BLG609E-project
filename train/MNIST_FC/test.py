"""Inference and latent-space analysis for MNIST_FC.

Set the checkpoint path in test_config.json (relative paths are resolved next to this
file). The architecture is rebuilt from the config saved inside the checkpoint, so the
weights always match the model that was trained.

Run:  python test.py

Results are written next to the run they belong to, one folder per checkpoint:

    outputs/<ae|vae>_<time>/analysis/<best|last>/
        latent_scatter.png                  encoded data points in the latent plane
        latent_grid_<n>x<n>.png             decoded latent grid, red lines on image borders
        latent_grid_<n>x<n>_with_data.png   the same grid with the encoded data on top
        interpolation.png                   original A | decoded path A -> B | original B
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNG files only, no GUI window
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import make_grid, save_image

from config import Config, load_test_config
from dataset import build_dataset
from model import MNIST_FC

HERE = Path(__file__).resolve().parent

# --- analysis settings (edit here) ------------------------------------------------------
# Latent grid: n x n cells covering [GRID_LOW, GRID_HIGH] on both axes. Red lines are drawn
# on cell edges every GRID_STEP latent units, so GRID_STEP should be a multiple of
# (GRID_HIGH - GRID_LOW) / GRID_N to get round labels.
GRID_N, GRID_LOW, GRID_HIGH, GRID_STEP = 60, -3, 3, 1.0  # cells of 0.1 -> a red line every 10 images
INTERP_PAIRS = 6  # rows of the interpolation figure (random pairs of real samples)
INTERP_STEPS = 10  # decoded images along each path, endpoints included
SEED = 0  # fixes which pairs are drawn
# "class": labels are categories (coloured per class); "index": labels are an ordering
# (e.g. frame number, coloured with a colour map)
LABEL_KIND = "class"

# Gaussian fit for the latent-space "holes" analysis (fit_gaussian_and_plot)
GAUSS_SAMPLES = 10000  # M: number of samples drawn from the fitted Gaussian
GAUSS_SEED = 0  # fixed seed for those samples
GAUSS_DECODED = 64  # samples that are decoded and shown as an 8x8 grid
RESULTS_DIR = HERE / "results"  # mu and Sigma of the fit are saved here


def resolve(path: Path) -> Path:
	return path if path.is_absolute() else HERE / path


def pick_device(name: str) -> torch.device:
	if name == "mps" and not torch.backends.mps.is_available():
		name = "cpu"
	if name == "cuda" and not torch.cuda.is_available():
		name = "cpu"
	return torch.device(name)


def load_for_inference() -> tuple[MNIST_FC, Config, torch.device]:
	"""Returns (model in eval mode, training config saved in the checkpoint, device)."""
	test_cfg = load_test_config()
	device = pick_device(test_cfg.device)

	checkpoint_path = resolve(test_cfg.checkpoint_path)
	if not checkpoint_path.is_file():
		raise FileNotFoundError(
			f"checkpoint not found: {checkpoint_path}\n"
			f"set checkpoint_path in test_config.json to an existing .pt file"
		)

	state = torch.load(checkpoint_path, map_location=device, weights_only=True)
	cfg = Config.model_validate(state["config"])

	model = MNIST_FC(cfg)
	model.load_state_dict(state["model"])
	model.to(device).eval()
	return model, cfg, device


def analysis_dir(checkpoint_path: Path) -> Path:
	"""<run>/analysis/<checkpoint name>/ : results sit next to the run they belong to."""
	run_dir = checkpoint_path.parent
	if run_dir.name == "checkpoints":  # outputs/<run>/checkpoints/best.pt -> outputs/<run>
		run_dir = run_dir.parent
	return run_dir / "analysis" / checkpoint_path.stem


def load_datasets(cfg: Config) -> list[Dataset]:
	"""Datasets whose latent codes are analysed: the test split."""
	return [build_dataset(resolve(cfg.data.data_dir), train=False)]


# --------------------------------------------------------------------------- #
# encoding / decoding
# --------------------------------------------------------------------------- #

@torch.no_grad()
def encode_datasets(model: MNIST_FC, datasets: list[Dataset], device: torch.device,
                    keep_images: bool = True) -> dict:
	"""Latent codes of every sample: mu, logvar (None for the plain AE), labels, images.

	keep_images=False skips storing the input images (images is then None), which saves
	memory for big datasets such as the 60000 training images.
	"""
	mus, logvars, labels, images = [], [], [], []
	for dataset in datasets:
		for x, y in DataLoader(dataset, batch_size=1000):
			mu, logvar = model.encoder(x.to(device))
			mus.append(mu.cpu())
			if keep_images:
				images.append(x)
			labels.append(torch.as_tensor(y))
			if logvar is not None:
				logvars.append(logvar.cpu())
	return {
		"mu": torch.cat(mus),
		"logvar": torch.cat(logvars) if logvars else None,
		"labels": torch.cat(labels),
		"images": torch.cat(images) if images else None,
	}


@torch.no_grad()
def decode_to_file(model: MNIST_FC, z, out_path: Path, device: torch.device, nrow: int = 8) -> Path:
	"""Feed latent vector(s) to the decoder and save the decoded image(s) as a PNG.

	z: one latent vector as a list of floats, or a tensor of shape (latent_dim,)
	   or (N, latent_dim). Several vectors are saved as a grid, nrow images per row.
	out_path: relative paths are resolved next to this file; parent folders are created.
	"""
	z = torch.as_tensor(z, dtype=torch.float32, device=device)
	if z.dim() == 1:
		z = z.unsqueeze(0)

	latent_dim = model.encoder.mu_head.out_features
	if z.shape[1] != latent_dim:
		raise ValueError(f"expected latent vectors of size {latent_dim}, got {z.shape[1]}")

	h, w = model.image_shape
	images = torch.sigmoid(model.decoder(z)).view(-1, 1, h, w)
	out_path = resolve(Path(out_path))
	out_path.parent.mkdir(parents=True, exist_ok=True)
	save_image(images, out_path, nrow=nrow)
	return out_path


# --------------------------------------------------------------------------- #
# plots
# --------------------------------------------------------------------------- #

def point_size(n_points: int) -> float:
	return float(np.clip(20000 / n_points, 3, 30))


def _draw_points(ax, mu: torch.Tensor, labels: torch.Tensor, class_names, edge: bool = False):
	"""Scatter latent codes. Returns (legend handles, colour-bar mappable); one of them is None.

	Class labels get one colour each (-> legend handles). Ordered labels such as the frame
	index use a colour map (-> mappable for a colour bar).
	"""
	x, y = mu[:, 0].numpy(), mu[:, 1].numpy()
	style = dict(s=point_size(len(mu)), alpha=0.75, zorder=3)
	style.update(edgecolors="white", linewidths=0.3) if edge else style.update(linewidths=0)
	if class_names is not None:
		cmap = plt.get_cmap("tab10")
		ax.scatter(x, y, c=[cmap(int(label) % 10) for label in labels], **style)
		handles = [
			Line2D([], [], marker="o", linestyle="", color=cmap(i % 10), label=name)
			for i, name in enumerate(class_names)
		]
		return handles, None
	mappable = ax.scatter(x, y, c=labels.numpy(), cmap="viridis", **style)
	return None, mappable


def save_latent_scatter(data: dict, class_names, out_path: Path) -> Path:
	"""Encoded data in the latent plane. For a VAE also the prior and the posterior widths."""
	mu, logvar = data["mu"], data["logvar"]
	fig, ax = plt.subplots(figsize=(8, 8))
	handles, mappable = _draw_points(ax, mu, data["labels"], class_names)

	title = f"Encoded latent codes ({len(mu)} samples)"
	if logvar is not None:
		for radius in (1, 2):  # the N(0, I) prior: 1 and 2 standard deviations
			ax.add_patch(Circle((0, 0), radius, fill=False, linestyle="--", color="gray", linewidth=1))
		sigma = torch.exp(0.5 * logvar)
		picked = torch.randperm(len(mu), generator=torch.Generator().manual_seed(SEED))[:100]
		for i in picked.tolist():  # +-1 sigma of the posterior of 100 random samples
			ax.add_patch(Ellipse(
				mu[i].tolist(), 2 * sigma[i, 0].item(), 2 * sigma[i, 1].item(),
				fill=False, edgecolor="black", alpha=0.25, linewidth=0.6,
			))
		title += "\ndashed: N(0, I) at 1 and 2 sigma, ellipses: +-1 sigma of 100 samples"

	if handles is not None:
		ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
	else:
		fig.colorbar(mappable, ax=ax, shrink=0.8, label="frame index (about time)")
	ax.set_aspect("equal", adjustable="datalim")
	ax.grid(True, linestyle=":", alpha=0.5)
	ax.set_xlabel("latent dim 0")
	ax.set_ylabel("latent dim 1")
	ax.set_title(title, fontsize=10)

	out_path = resolve(Path(out_path))
	out_path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(out_path, dpi=150, bbox_inches="tight")
	plt.close(fig)
	return out_path


def latent_grid(n: int = 10, low: float = -0.5, high: float = 0.5) -> torch.Tensor:
	"""Latent points at the centres of an n x n grid of equal cells covering [low, high]^2.

	Returns shape (n*n, 2), row-major: the first n points are the first row of the
	grid (second latent dim in the lowest cell), so the image grid reads row by row.
	Cell edges lie at low + i * (high - low) / n; choose n so that edges fall on round
	numbers and the plot's red lines (drawn on the edges) get round labels.
	"""
	cell = (high - low) / n
	axis = low + (torch.arange(n, dtype=torch.float32) + 0.5) * cell
	grid_y, grid_x = torch.meshgrid(axis, axis, indexing="ij")
	return torch.stack([grid_x.flatten(), grid_y.flatten()], dim=1)


@torch.no_grad()
def save_latent_plot(model: MNIST_FC, n: int, low: float, high: float, out_path: Path,
                     device: torch.device, step: float = 1.0, points: dict | None = None) -> Path:
	"""Decode an n x n latent grid and plot it with red lines between the images.

	Horizontal axis = latent dim 0, vertical axis = latent dim 1 (increasing upward).
	The grid covers [low, high] on both axes in n equal cells; each image is the decoding
	of its cell's centre. Red lines run along cell edges, never through an image: one
	every `step` latent units, rounded to a whole number of cells. Axis labels give the
	latent value of each line. For round labels pick n, low, high so that `step` is a
	multiple of (high - low) / n, e.g. n=30 on [-3, 3] -> 0.2 per image, step=1.0 = 5 images.

	points: optional {"mu", "labels", "class_names"}; the encoded data is drawn on top, which
	shows which part of the grid the data actually occupies.
	"""
	h, w = model.image_shape
	z = latent_grid(n=n, low=low, high=high).to(device)
	images = torch.sigmoid(model.decoder(z)).view(n, n, h, w).cpu()  # [y_idx, x_idx]
	images = torch.flip(images, dims=[0])  # row 0 = highest dim-1 value (top of plot)
	pixels = images.permute(0, 2, 1, 3).reshape(n * h, n * w).numpy()

	# Each image is the decoding of its cell's centre, so the cells tile [low, high] exactly.
	extent = (low, high, low, high)

	# Size the figure so the image area has ~1 output pixel per array pixel. A fixed
	# figure size would downscale big grids (e.g. 5600 px -> ~1200 px) and blur them.
	dpi = 100
	scale = max(1.0, 1000 / max(n * h, n * w))  # tiny grids are upscaled to a readable size
	img_w, img_h = round(n * w * scale), round(n * h * scale)
	interpolation = "nearest" if scale == 1.0 else "bilinear"
	left, bottom = 90, 70  # margins in pixels, room for labels/title
	right = 30 if points is None else 220  # legend / colour bar next to the plot
	top = 50 if points is None else 75
	fig_w, fig_h = img_w + left + right, img_h + bottom + top
	fig = plt.figure(figsize=(fig_w / dpi, fig_h / dpi), dpi=dpi)
	ax = fig.add_axes([left / fig_w, bottom / fig_h, img_w / fig_w, img_h / fig_h])
	# aspect="auto": the axes box is exactly n*w x n*h px, so every image keeps 1:1 pixels
	ax.imshow(pixels, cmap="gray", vmin=0, vmax=1, extent=extent, origin="upper",
	          interpolation=interpolation, aspect="auto")

	cell_width = (high - low) / n  # latent width of one image
	every = max(1, round(step / cell_width))  # a red line after every `every` images
	ticks = [low + i * cell_width for i in range(0, n + 1, every)]  # cell edges, never centres
	for v in ticks:
		ax.axvline(v, color="red", linewidth=1.0)
		ax.axhline(v, color="red", linewidth=1.0)
	labels = [f"{round(v, 6):g}" for v in ticks]
	ax.set_xticks(ticks, labels)
	ax.set_yticks(ticks, labels)
	ax.tick_params(labelsize=9)
	ax.set_xlabel("latent dim 0")
	ax.set_ylabel("latent dim 1")
	title = (f"{n}x{n} decoded latent grid, red line every {every} images "
	         f"(latent step {round(every * cell_width, 6):g})")

	if points is not None:
		mu = points["mu"]
		handles, mappable = _draw_points(ax, mu, points["labels"], points["class_names"], edge=True)
		ax.set_xlim(low, high)
		ax.set_ylim(low, high)
		inside = ((mu[:, 0] >= low) & (mu[:, 0] <= high) & (mu[:, 1] >= low) & (mu[:, 1] <= high))
		title += f"\n{len(mu)} encoded samples, {inside.float().mean().item():.0%} inside the plotted range"
		if handles is not None:
			ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
		else:
			cax = fig.add_axes([(left + img_w + 25) / fig_w, bottom / fig_h, 14 / fig_w, img_h / fig_h])
			fig.colorbar(mappable, cax=cax, label="frame index (about time)")
	ax.set_title(title, fontsize=10)

	out_path = resolve(Path(out_path))
	out_path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(out_path, dpi=dpi)
	plt.close(fig)
	return out_path


def pick_pairs(labels: torch.Tensor, num_pairs: int, distinct_classes: bool, seed: int) -> list[tuple[int, int]]:
	"""Random pairs of sample indices; for class labels the two samples differ in class."""
	generator = torch.Generator().manual_seed(seed)
	pairs = []
	while len(pairs) < num_pairs:
		a, b = torch.randint(len(labels), (2,), generator=generator).tolist()
		if a == b or (distinct_classes and labels[a] == labels[b]):
			continue
		pairs.append((a, b))
	return pairs


@torch.no_grad()
def save_interpolation(model: MNIST_FC, data: dict, class_names, out_path: Path,
                       device: torch.device, num_pairs: int, steps: int, seed: int,
                       scale: int = 2) -> Path:
	"""Walk between the latent codes (mu) of two real samples and decode every step.

	One row per pair: original A | decoded images for t = 0 ... 1 | original B. The first and
	last decoded image are the reconstructions of A and B, so the row also shows how well the
	model reproduces them. The two white bars separate the originals from the decoded path.
	"""
	h, w = model.image_shape
	labels, images, mu = data["labels"], data["images"], data["mu"]
	pairs = pick_pairs(labels, num_pairs, distinct_classes=class_names is not None, seed=seed)
	t = torch.linspace(0, 1, steps)
	gap = 3  # separator width in image pixels

	rows, row_names = [], []
	for a, b in pairs:
		z = torch.lerp(mu[a], mu[b], t[:, None])  # (steps, latent_dim)
		decoded = torch.sigmoid(model.decoder(z.to(device))).view(steps, h, w).cpu()
		bar = torch.ones(h, gap)
		rows.append(torch.cat([images[a, 0], bar, *decoded, bar, images[b, 0]], dim=1))
		if class_names is not None:
			row_names.append(f"{class_names[int(labels[a])]} -> {class_names[int(labels[b])]}")
		else:
			row_names.append(f"frame {int(labels[a])} -> {int(labels[b])}")

	parts = []
	for i, row in enumerate(rows):
		if i:
			parts.append(torch.ones(gap, row.shape[1]))
		parts.append(row)
	canvas = torch.cat(parts, dim=0)

	col_centres = [w / 2] + [w + gap + j * w + w / 2 for j in range(steps)] \
		+ [w + gap + steps * w + gap + w / 2]
	col_names = ["A"] + [f"{value:.2f}" for value in t.tolist()] + ["B"]
	row_centres = [i * (h + gap) + h / 2 for i in range(len(rows))]

	dpi = 100
	fig = plt.figure(figsize=(canvas.shape[1] * scale / dpi, canvas.shape[0] * scale / dpi), dpi=dpi)
	ax = fig.add_axes([0, 0, 1, 1])  # 1 image pixel = `scale` output pixels, nothing resampled
	ax.imshow(canvas.numpy(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
	ax.set_xticks(col_centres, col_names, fontsize=8)
	ax.set_yticks(row_centres, row_names, fontsize=8)
	ax.xaxis.tick_top()
	ax.tick_params(length=0)
	for spine in ax.spines.values():
		spine.set_visible(False)
	ax.set_title("original A | decoded path t = 0 -> 1 (linear in mu) | original B", fontsize=9, pad=24)

	out_path = resolve(Path(out_path))
	out_path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.2)
	plt.close(fig)
	return out_path


# --------------------------------------------------------------------------- #
# Statistics of the latent codes (plain AE and VAE)
# --------------------------------------------------------------------------- #

NORMAL_WITHIN = {1: 0.682689, 2: 0.954500, 3: 0.997300}  # P(|x - mean| <= k sigma) of a normal variable


def encode_train_test(model: MNIST_FC, cfg: Config, device: torch.device) -> tuple[dict, dict, list[str] | None]:
	"""Encode the whole training and test sets; returns (train, test, class names).

	train and test are the dicts of encode_datasets (mu, logvar, labels); images are not kept.
	"""
	data_dir = resolve(cfg.data.data_dir)
	train_ds = build_dataset(data_dir, train=True)
	test_ds = build_dataset(data_dir, train=False)
	train = encode_datasets(model, [train_ds], device, keep_images=False)
	test = encode_datasets(model, [test_ds], device, keep_images=False)
	return train, test, getattr(test_ds, "classes", None)


def _normal_cdf(x: torch.Tensor) -> torch.Tensor:
	return 0.5 * (1 + torch.erf(x / 2 ** 0.5))


def _ks_distance(ordered: torch.Tensor, cdf: torch.Tensor) -> float:
	"""Kolmogorov-Smirnov distance D = sup |empirical CDF - cdf| for ascending values."""
	n = len(ordered)
	rank = torch.arange(1, n + 1, dtype=ordered.dtype)
	return max((rank / n - cdf).max().item(), (cdf - (rank - 1) / n).max().item())


def dimension_statistics(codes: torch.Tensor, logvar: torch.Tensor | None = None) -> list[dict]:
	"""One dict of statistics per latent dimension of the codes (N, D).

	logvar (VAE only, same shape) adds the posterior-noise columns: sigma of q(z|x), the KL per
	dimension and the std of the aggregated posterior, sqrt(Var(mu) + E[sigma^2]).
	"""
	x = codes.double()
	n, d = x.shape
	probs = torch.tensor([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], dtype=torch.float64)
	rows = []
	for j in range(d):
		v = x[:, j]
		mean, std = v.mean(), v.std()  # std with the n-1 correction
		z = (v - mean) / v.std(unbiased=False)
		q = torch.quantile(v, probs)
		ordered = v.sort().values
		row = {
			"dim": j, "n": n, "min": v.min().item(), "max": v.max().item(),
			"mean": mean.item(), "std": std.item(), "median": q[3].item(),
			"p1": q[0].item(), "p5": q[1].item(), "p25": q[2].item(),
			"p75": q[4].item(), "p95": q[5].item(), "p99": q[6].item(),
			"skew": z.pow(3).mean().item(), "ex_kurtosis": z.pow(4).mean().item() - 3,
			"ks_fitted": _ks_distance(ordered, _normal_cdf((ordered - mean) / std)),
			"ks_standard": _ks_distance(ordered, _normal_cdf(ordered)),
		}
		for k in NORMAL_WITHIN:
			row[f"within_{k}sigma"] = ((v - mean).abs() <= k * std).double().mean().item()
		if logvar is not None:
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
	"""Statistics over all dimensions together, for the train and the test codes.

	The Mahalanobis distance always uses the Gaussian fitted to the TRAINING codes, so the test
	row shows how well that Gaussian describes unseen data. For a Gaussian in D dimensions the
	k-sigma ellipsoid contains a fraction P(chi-square_D <= k^2) of the points ("expected").
	"""
	train, test = train_codes.double(), test_codes.double()
	d = train.shape[1]
	mu, cov = train.mean(0), torch.cov(train.T).reshape(d, d)
	inverse = torch.linalg.inv(cov)
	half_d = torch.tensor(d / 2, dtype=torch.float64)
	result = {"expected": {k: torch.special.gammainc(half_d, torch.tensor(k * k / 2, dtype=torch.float64)).item()
	                       for k in NORMAL_WITHIN}}
	for name, codes in (("train", train), ("test", test)):
		diff = codes - mu
		d2 = torch.einsum("ni,ij,nj->n", diff, inverse, diff)
		corr = torch.corrcoef(codes.T).reshape(d, d)
		off_diagonal = corr[~torch.eye(d, dtype=torch.bool)].abs()
		norms = codes.norm(dim=1)
		result[name] = {
			"corr_01": corr[0, 1].item() if d > 1 else float("nan"),
			"mean_abs_corr": off_diagonal.mean().item() if d > 1 else float("nan"),
			"norm_mean": norms.mean().item(), "norm_median": norms.median().item(), "norm_max": norms.max().item(),
			**{f"mahalanobis_within_{k}": (d2 <= k * k).double().mean().item() for k in NORMAL_WITHIN},
		}
	return result


def _num(value: float) -> str:
	return f"{value:.3f}"


def _pct(value: float) -> str:
	return f"{100 * value:.1f}%"


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
	lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
	lines += ["| " + " | ".join(row) + " |" for row in rows]
	return "\n".join(lines)


def analyze_latent_statistics(encoded: tuple, out_dir: Path, checkpoint: Path | None = None) -> dict:
	"""Tabulate and plot the distribution of the latent codes of the training and test sets.

	Works for the plain AE and the VAE: the codes are the encoder means (mu); for a VAE the tables also
	report the posterior noise sigma and the KL per dimension. Written next to the other analyses:
	  latent_statistics.md         all tables (also printed to the console),
	  latent_statistics.csv        the per-dimension statistics of both splits,
	  latent_statistics_hist.png   per-dimension histograms with the fitted normal and N(0, 1).
	"""
	train, test, _ = encoded
	splits = {"train": train, "test": test}
	mode = "VAE" if train["logvar"] is not None else "AE"
	n_dims = train["mu"].shape[1]
	per_dim = {name: dimension_statistics(data["mu"], data["logvar"]) for name, data in splits.items()}
	joint = joint_statistics(train["mu"], test["mu"])

	def critical(n: int) -> str:  # approximate 5% critical KS distance when the mean/std are estimated
		return f"{0.886 / n ** 0.5:.4f}"

	sections = [f"# Latent code statistics ({mode})", ""]
	sections.append(f"Codes are the encoder means (mu). Latent dimensions: {n_dims}. "
	                f"Train: N={len(train['mu'])}, test: N={len(test['mu'])}."
	                + (f" Checkpoint: {checkpoint}" if checkpoint is not None else ""))

	sections += ["", "## Location and spread (per dimension)", "", _markdown_table(
		["split", "dim", "n", "min", "max", "mean", "std", "median", "p1", "p5", "p95", "p99"],
		[[name, str(r["dim"]), str(r["n"]), *(_num(r[k]) for k in
		  ("min", "max", "mean", "std", "median", "p1", "p5", "p95", "p99"))]
		 for name in splits for r in per_dim[name]])]

	sections += ["", "## Normality of each dimension", "",
	             "Reference for a normal variable: skewness 0, excess kurtosis 0, 68.3% / 95.4% / 99.7% of the values "
	             "within 1 / 2 / 3 std of the mean. `KS fitted` is the Kolmogorov-Smirnov distance D to a normal with the "
	             "same mean and std; it is only a distance (no p-value), because the parameters are estimated from the same "
	             f"data. Approximate 5% critical value (Lilliefors): {critical(len(train['mu']))} for train, "
	             f"{critical(len(test['mu']))} for test; a D above it rejects normality. `KS N(0,1)` compares with the "
	             "standard normal, i.e. the VAE prior.", ""]
	normal_rows = [["normal", "-", "0.000", "0.000", "-", "-", *(_pct(v) for v in NORMAL_WITHIN.values())]]
	sections.append(_markdown_table(
		["split", "dim", "skewness", "excess kurtosis", "KS fitted", "KS N(0,1)", "within 1σ", "within 2σ", "within 3σ"],
		[[name, str(r["dim"]), _num(r["skew"]), _num(r["ex_kurtosis"]), f"{r['ks_fitted']:.4f}",
		  f"{r['ks_standard']:.4f}", *(_pct(r[f"within_{k}sigma"]) for k in NORMAL_WITHIN)]
		 for name in splits for r in per_dim[name]] + normal_rows))

	sections += ["", "## All dimensions together", "",
	             "The ellipsoid coverage uses the Gaussian fitted to the TRAINING codes (mean and full covariance); "
	             "`expected` is what a true Gaussian would give, P(chi-square <= k²).", ""]
	joint_rows = [[name, _num(joint[name]["corr_01"]), _num(joint[name]["mean_abs_corr"]), _num(joint[name]["norm_mean"]),
	               _num(joint[name]["norm_median"]), _num(joint[name]["norm_max"]),
	               *(_pct(joint[name][f"mahalanobis_within_{k}"]) for k in NORMAL_WITHIN)] for name in splits]
	joint_rows.append(["expected (Gaussian)", "-", "-", "-", "-", "-", *(_pct(v) for v in joint["expected"].values())])
	sections.append(_markdown_table(
		["split", "corr(dim 0, dim 1)", "mean abs corr", "‖z‖ mean", "‖z‖ median", "‖z‖ max",
		 "inside 1σ ellipse", "inside 2σ ellipse", "inside 3σ ellipse"], joint_rows))

	if mode == "VAE":
		sections += ["", "## Posterior noise (VAE)", "",
		             "sigma is the std of q(z|x); the prior has sigma = 1. `aggregated std` = sqrt(Var(mu) + E[sigma²]) "
		             "is the std of the codes if they were sampled instead of using the means.", "",
		             _markdown_table(
			             ["split", "dim", "mean σ", "min σ", "max σ", "KL (nats, mean)", "aggregated std"],
			             [[name, str(r["dim"]), _num(r["post_sigma_mean"]), _num(r["post_sigma_min"]),
			               _num(r["post_sigma_max"]), _num(r["kl_mean"]), _num(r["aggregated_std"])]
			              for name in splits for r in per_dim[name]])]
	text = "\n".join(sections) + "\n"
	print(text)

	out_dir = resolve(out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)
	md_path = out_dir / "latent_statistics.md"
	md_path.write_text(text, encoding="utf-8")

	csv_path = out_dir / "latent_statistics.csv"
	with open(csv_path, "w", newline="", encoding="utf-8") as f:
		rows = [{"split": name, **r} for name in splits for r in per_dim[name]]
		writer = csv.DictWriter(f, fieldnames=list(rows[0]))
		writer.writeheader()
		writer.writerows(rows)

	columns = min(n_dims, 6)
	fig, axes = plt.subplots(2, columns, figsize=(4.2 * columns, 7), squeeze=False)
	for row, (name, data) in enumerate(splits.items()):
		for j in range(columns):
			ax, r = axes[row][j], per_dim[name][j]
			values = data["mu"][:, j].numpy()
			xs = np.linspace(values.min(), values.max(), 400)
			ax.hist(values, bins=60, density=True, color="steelblue", alpha=0.75, label="histogram")
			ax.plot(xs, np.exp(-0.5 * ((xs - r["mean"]) / r["std"]) ** 2) / (r["std"] * (2 * np.pi) ** 0.5),
			        color="crimson", linewidth=1.5, label="fitted normal")
			ax.plot(xs, np.exp(-0.5 * xs ** 2) / (2 * np.pi) ** 0.5,
			        color="gray", linestyle="--", linewidth=1.2, label="N(0, 1)")
			ax.set_title(f"{name}, dim {j}: mean {r['mean']:.2f}, std {r['std']:.2f}\n"
			             f"skew {r['skew']:.2f}, excess kurtosis {r['ex_kurtosis']:.2f}", fontsize=9)
			ax.set_xlabel("code value")
			if j == 0:
				ax.set_ylabel("density")
	axes[0][0].legend(fontsize=8)
	fig.suptitle(f"{mode}: distribution of the latent codes")
	fig.tight_layout()
	hist_path = out_dir / "latent_statistics_hist.png"
	fig.savefig(hist_path, dpi=130)
	plt.close(fig)

	return {"per_dim": per_dim, "joint": joint, "paths": [md_path, csv_path, hist_path]}


# --------------------------------------------------------------------------- #
# Gaussian fit and latent-space holes
# --------------------------------------------------------------------------- #

def _gaussian_ellipse(ax, mu: torch.Tensor, sigma: torch.Tensor, k: float, **style) -> None:
	"""Draw the k-sigma iso-density ellipse (Mahalanobis distance k) of N(mu, sigma)."""
	eigvals, eigvecs = torch.linalg.eigh(sigma)  # ascending: the last column is the major axis
	width, height = 2 * k * eigvals[1].sqrt().item(), 2 * k * eigvals[0].sqrt().item()
	angle = torch.rad2deg(torch.atan2(eigvecs[1, 1], eigvecs[0, 1])).item()
	ax.add_patch(Ellipse(mu.tolist(), width, height, angle=angle, fill=False, **style))


def check_gaussian_samples(samples: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor,
                           max_z: float = 4.0) -> dict:
	"""Compare the empirical mean/covariance of the samples with (mu, sigma).

	For M Gaussian samples the standard error of a sample-mean entry is sqrt(Sigma_ii / M) and of
	a sample-covariance entry sqrt((Sigma_ij^2 + Sigma_ii * Sigma_jj) / (M - 1)). The check passes
	if every deviation stays below `max_z` standard errors, i.e. it is sampling noise only.
	"""
	m = samples.shape[0]
	emp_mu, emp_cov = samples.mean(0), torch.cov(samples.T)
	var = torch.diag(sigma)
	z_mu = ((emp_mu - mu) / torch.sqrt(var / m)).abs()
	z_cov = (emp_cov - sigma).abs() / torch.sqrt((sigma ** 2 + var[:, None] * var[None, :]) / (m - 1))
	return {
		"emp_mu": emp_mu,
		"emp_cov": emp_cov,
		"max_z_mu": z_mu.max().item(),
		"max_z_cov": z_cov.max().item(),
		"rel_cov_error": ((emp_cov - sigma).norm() / sigma.norm()).item(),
		"passed": bool(z_mu.max() < max_z and z_cov.max() < max_z),
	}


@torch.no_grad()
def fit_gaussian_and_plot(model: MNIST_FC, cfg: Config, device: torch.device, out_dir: Path,
                          results_dir: Path = RESULTS_DIR, num_samples: int = GAUSS_SAMPLES,
                          seed: int = GAUSS_SEED, num_decoded: int = GAUSS_DECODED,
                          checkpoint: Path | None = None, encoded: tuple | None = None) -> dict:
	"""Fit a full-covariance Gaussian to the TRAINING codes and plot it against the TEST codes.

	A "hole" is a region where the sampling distribution (the Gaussian) puts high probability
	but no training code lies. Steps:
	  1. encode the whole training set (Z) and the test set (Z_test, y_test),
	  2. fit N(mu, Sigma) to Z only, draw samples, verify them, save (mu, Sigma),
	  3. figure 1: test codes by class + samples + 1/2/3 sigma ellipses,
	     figure 2: the first `num_decoded` samples decoded by the decoder.
	The Gaussian statistics are computed on the CPU (some ops are not supported on MPS).

	Works for a VAE too, but note what is fitted: the codes are the posterior means mu, so the
	posterior noise sigma is ignored, and the fitted Gaussian is not the VAE's own prior N(0, I).
	encoded: result of encode_train_test, to avoid encoding the data twice.
	"""
	# 1) encode (or reuse the codes that encode_train_test already computed)
	train, test, class_names = encoded if encoded is not None else encode_train_test(model, cfg, device)
	Z, Z_test, y_test = train["mu"], test["mu"], test["labels"]  # (N, 2), (N_test, 2), (N_test,) on CPU
	print(f"Z (train codes): {tuple(Z.shape)} | Z_test: {tuple(Z_test.shape)} | y_test: {tuple(y_test.shape)}")

	# 2) fit the Gaussian on the training codes
	mu = Z.mean(0)
	Sigma = torch.cov(Z.T)  # full covariance matrix, not only the diagonal
	Sigma = (Sigma + Sigma.T) / 2  # remove floating-point asymmetry
	if torch.linalg.eigvalsh(Sigma).min() <= 0:  # not positive definite: small ridge
		Sigma = Sigma + 1e-5 * torch.eye(Sigma.shape[0])
		print("Sigma was not positive definite: added 1e-5 * I")
	eigvals = torch.linalg.eigvalsh(Sigma)
	dist = torch.distributions.MultivariateNormal(mu, covariance_matrix=Sigma)
	with torch.random.fork_rng():  # fixed seed without touching the global RNG state
		torch.manual_seed(seed)
		samples = dist.sample((num_samples,))

	check = check_gaussian_samples(samples, mu, Sigma)
	print(f"mu = {[round(v, 4) for v in mu.tolist()]}")
	print(f"Sigma = {[[round(v, 4) for v in row] for row in Sigma.tolist()]}")
	print(f"eigenvalues of Sigma = {[round(v, 4) for v in eigvals.tolist()]} "
	      f"(std along principal axes = {[round(v ** 0.5, 4) for v in eigvals.tolist()]})")
	print(f"sample check (M={num_samples}, seed={seed}): "
	      f"empirical mean = {[round(v, 4) for v in check['emp_mu'].tolist()]}, "
	      f"empirical cov = {[[round(v, 4) for v in row] for row in check['emp_cov'].tolist()]}")
	print(f"  max deviation: mean {check['max_z_mu']:.2f} standard errors, covariance "
	      f"{check['max_z_cov']:.2f} standard errors, relative covariance error {check['rel_cov_error']:.4f} "
	      f"-> {'PASS (sampling noise only)' if check['passed'] else 'FAIL'}")

	results_dir.mkdir(parents=True, exist_ok=True)
	# The mode is part of the file name, so a VAE run never overwrites the AE fit.
	fit_path = results_dir / f"{'vae' if model.variational else 'ae'}_gauss_fit.pt"
	torch.save({"mu": mu, "Sigma": Sigma, "num_train": len(Z),
	            "checkpoint": str(checkpoint) if checkpoint is not None else None}, fit_path)

	# 3a) figure 1: latent space
	mode = "VAE" if model.variational else "AE"
	class_names = class_names or [str(i) for i in range(10)]
	cmap = plt.get_cmap("tab10")
	fig, ax = plt.subplots(figsize=(9, 8))
	ax.scatter(samples[:, 0], samples[:, 1], s=2, color="black", alpha=0.06,
	           linewidths=0, zorder=1, rasterized=True)  # under the codes, so they stay visible
	ax.scatter(Z_test[:, 0], Z_test[:, 1], s=4, c=[cmap(int(label)) for label in y_test],
	           alpha=0.8, linewidths=0, zorder=2)
	ellipse_styles = {1: "-", 2: "--", 3: ":"}
	for k, linestyle in ellipse_styles.items():
		_gaussian_ellipse(ax, mu, Sigma, k, edgecolor="crimson", linestyle=linestyle, linewidth=1.6, zorder=3)

	handles = [Line2D([], [], marker="o", linestyle="", color=cmap(i), label=name)
	           for i, name in enumerate(class_names)]
	handles.append(Line2D([], [], marker="o", linestyle="", color="black", alpha=0.4,
	                      markersize=4, label=f"Gaussian samples (M={num_samples})"))
	handles += [Line2D([], [], color="crimson", linestyle=ls, label=f"{k}σ contour")
	            for k, ls in ellipse_styles.items()]
	ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)

	# Axis limits cover the test codes, the samples and the 3-sigma ellipse.
	points = torch.cat([Z_test, samples])
	reach = 3 * torch.diag(Sigma).sqrt()
	low = torch.minimum(points.min(0).values, mu - reach)
	high = torch.maximum(points.max(0).values, mu + reach)
	pad = 0.05 * (high - low)
	ax.set_xlim((low[0] - pad[0]).item(), (high[0] + pad[0]).item())
	ax.set_ylim((low[1] - pad[1]).item(), (high[1] + pad[1]).item())
	ax.set_aspect("equal", adjustable="box")
	ax.grid(True, linestyle=":", alpha=0.4)
	ax.set_xlabel("latent dim 0")
	ax.set_ylabel("latent dim 1")
	ax.set_title(f"{mode} latent space with fitted Gaussian")
	fig_latent = resolve(out_dir / "latent_gaussian_fit.png")
	fig_latent.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(fig_latent, dpi=150, bbox_inches="tight")
	plt.close(fig)

	# 3b) figure 2: decoded samples
	h, w = model.image_shape
	decoded = torch.sigmoid(model.decoder(samples[:num_decoded].to(device))).view(-1, 1, h, w).cpu()
	grid = make_grid(decoded, nrow=8, padding=2, pad_value=1.0)
	fig, ax = plt.subplots(figsize=(7, 7.4))
	ax.imshow(grid.permute(1, 2, 0).numpy(), interpolation="nearest")
	ax.axis("off")
	ax.set_title(f"{mode} samples from fitted Gaussian")
	fig_samples = resolve(out_dir / "latent_gaussian_samples.png")
	fig.savefig(fig_samples, dpi=150, bbox_inches="tight")
	plt.close(fig)

	return {"mu": mu, "Sigma": Sigma, "Z": Z, "Z_test": Z_test, "y_test": y_test, "samples": samples,
	        "check": check, "fit_path": fit_path, "figure_paths": [fig_latent, fig_samples]}


if __name__ == "__main__":
	model, cfg, device = load_for_inference()
	mode = "VAE" if cfg.variational else "AE"
	checkpoint = resolve(load_test_config().checkpoint_path)
	out_dir = analysis_dir(checkpoint)
	print(f"loaded {mode} from {checkpoint} on {device}")

	if cfg.model.latent_dim != 2:
		raise SystemExit(f"these plots need latent_dim=2, checkpoint has {cfg.model.latent_dim}")

	datasets = load_datasets(cfg)
	class_names = getattr(datasets[0], "classes", None) if LABEL_KIND == "class" else None
	data = encode_datasets(model, datasets, device)
	print(f"encoded {len(data['mu'])} samples")

	points = {"mu": data["mu"], "labels": data["labels"], "class_names": class_names}
	grid_args = (model, GRID_N, GRID_LOW, GRID_HIGH)
	saved = [
		save_latent_scatter(data, class_names, out_dir / "latent_scatter.png"),
		save_latent_plot(*grid_args, out_dir / f"latent_grid_{GRID_N}x{GRID_N}.png",
		                 device, step=GRID_STEP),
		save_latent_plot(*grid_args, out_dir / f"latent_grid_{GRID_N}x{GRID_N}_with_data.png",
		                 device, step=GRID_STEP, points=points),
		save_interpolation(model, data, class_names, out_dir / "interpolation.png", device,
		                   INTERP_PAIRS, INTERP_STEPS, SEED),
	]
	encoded = encode_train_test(model, cfg, device)  # shared by the two analyses below
	stats = analyze_latent_statistics(encoded, out_dir, checkpoint=checkpoint)
	gauss = fit_gaussian_and_plot(model, cfg, device, out_dir, checkpoint=checkpoint, encoded=encoded)
	saved += [*stats["paths"], gauss["fit_path"], *gauss["figure_paths"]]
	for path in saved:
		print(f"saved {path}")
