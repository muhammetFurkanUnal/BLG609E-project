"""Inference and latent-space analysis for FREY_CNN.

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

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNG files only, no GUI window
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import save_image

from config import Config, load_test_config
from dataset import build_dataset
from model import FREY_CNN

HERE = Path(__file__).resolve().parent

# --- analysis settings (edit here) ------------------------------------------------------
# Latent grid: n x n cells covering [GRID_LOW, GRID_HIGH] on both axes. Red lines are drawn
# on cell edges every GRID_STEP latent units, so GRID_STEP should be a multiple of
# (GRID_HIGH - GRID_LOW) / GRID_N to get round labels.
GRID_N, GRID_LOW, GRID_HIGH, GRID_STEP = 30, -3, 3, 1.0  # cells of 0.2 -> a red line every 5 images
INTERP_PAIRS = 6  # rows of the interpolation figure (random pairs of real samples)
INTERP_STEPS = 10  # decoded images along each path, endpoints included
SEED = 0  # fixes which pairs are drawn
# "class": labels are categories (coloured per class); "index": labels are an ordering
# (e.g. frame number, coloured with a colour map)
LABEL_KIND = "index"


def resolve(path: Path) -> Path:
	return path if path.is_absolute() else HERE / path


def pick_device(name: str) -> torch.device:
	if name == "mps" and not torch.backends.mps.is_available():
		name = "cpu"
	if name == "cuda" and not torch.cuda.is_available():
		name = "cpu"
	return torch.device(name)


def load_for_inference() -> tuple[FREY_CNN, Config, torch.device]:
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

	model = FREY_CNN(cfg)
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
	"""All 1965 frames (train + test): the test split alone is only ~200 points."""
	data_dir = resolve(cfg.data.data_dir)
	return [
		build_dataset(data_dir, cfg.data, train=True),
		build_dataset(data_dir, cfg.data, train=False),
	]


# --------------------------------------------------------------------------- #
# encoding / decoding
# --------------------------------------------------------------------------- #

@torch.no_grad()
def encode_datasets(model: FREY_CNN, datasets: list[Dataset], device: torch.device) -> dict:
	"""Latent codes of every sample: mu, logvar (None for the plain AE), labels, images."""
	mus, logvars, labels, images = [], [], [], []
	for dataset in datasets:
		for x, y in DataLoader(dataset, batch_size=1000):
			mu, logvar = model.encoder(x.to(device))
			mus.append(mu.cpu())
			images.append(x)
			labels.append(torch.as_tensor(y))
			if logvar is not None:
				logvars.append(logvar.cpu())
	return {
		"mu": torch.cat(mus),
		"logvar": torch.cat(logvars) if logvars else None,
		"labels": torch.cat(labels),
		"images": torch.cat(images),
	}


@torch.no_grad()
def decode_to_file(model: FREY_CNN, z, out_path: Path, device: torch.device, nrow: int = 8) -> Path:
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
def save_latent_plot(model: FREY_CNN, n: int, low: float, high: float, out_path: Path,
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
def save_interpolation(model: FREY_CNN, data: dict, class_names, out_path: Path,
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
	for path in saved:
		print(f"saved {path}")
