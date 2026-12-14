"""Figures of the latent space: the encoded data, a decoded grid and an interpolation.

The functions take the encoded data as a dict (made by encode_dataset in test.py):
    "codes"   latent codes, shape (N, 2)
    "labels"  digit classes, shape (N,)
    "images"  the input images, shape (N, 1, 28, 28), or None
"""

import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNG files only, no GUI window
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

from model import IMAGE_SIZE

CMAP = plt.get_cmap("tab10")  # one colour per digit


def save_figure(fig, path: Path, **kwargs) -> Path:
	"""Create the folder, save the figure and close it."""
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(path, **kwargs)
	plt.close(fig)
	return path


def digit_legend() -> list[Line2D]:
	return [Line2D([], [], marker="o", linestyle="", color=CMAP(digit), label=str(digit)) for digit in range(10)]


def draw_points(ax, codes: torch.Tensor, labels: torch.Tensor, edge: bool = False) -> None:
	"""Scatter the latent codes, one colour per digit."""
	size = float(np.clip(20000 / len(codes), 3, 30))  # fewer points -> bigger dots
	ax.scatter(
		codes[:, 0], codes[:, 1], c=[CMAP(int(label)) for label in labels], s=size, alpha=0.75, zorder=3,
		edgecolors="white" if edge else "none", linewidths=0.3 if edge else 0,
	)


# --------------------------------------------------------------------------- #
# encoded data
# --------------------------------------------------------------------------- #

def save_scatter(data: dict, out_path: Path) -> Path:
	"""The encoded images in the latent plane, coloured by digit."""
	fig, ax = plt.subplots(figsize=(8, 8))
	draw_points(ax, data["codes"], data["labels"])
	ax.legend(handles=digit_legend(), loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
	ax.set_aspect("equal", adjustable="datalim")
	ax.grid(True, linestyle=":", alpha=0.5)
	ax.set_xlabel("latent dim 0")
	ax.set_ylabel("latent dim 1")
	ax.set_title(f"Encoded latent codes ({len(data['codes'])} samples)", fontsize=10)
	return save_figure(fig, out_path, dpi=150, bbox_inches="tight")


# --------------------------------------------------------------------------- #
# decoded grid
# --------------------------------------------------------------------------- #

def latent_grid(n: int, low: float, high: float) -> torch.Tensor:
	"""Latent points at the centres of an n x n grid of equal cells covering [low, high] on both axes.

	Returns shape (n*n, 2), row by row: the first n points are the first row (the lowest values
	of latent dim 1).
	"""
	cell = (high - low) / n
	axis = low + (torch.arange(n, dtype=torch.float32) + 0.5) * cell
	grid_y, grid_x = torch.meshgrid(axis, axis, indexing="ij")
	return torch.stack([grid_x.flatten(), grid_y.flatten()], dim=1)


@torch.no_grad()
def save_grid(model, device: torch.device, out_path: Path, n: int, low: float, high: float,
              step: float, data: dict | None = None) -> Path:
	"""Decode an n x n latent grid and draw red lines between the images.

	The grid covers [low, high] on both axes (horizontal = latent dim 0, vertical = latent dim 1,
	increasing upward). Each image is the decoding of the centre of its cell, so the red lines run
	along cell edges and never through an image. A line is drawn every `step` latent units, rounded
	to a whole number of images, and labelled with its latent value. For round labels `step` should
	be a multiple of (high - low) / n.

	data: if given, the encoded images are drawn on top, to show where the data really is.
	"""
	z = latent_grid(n, low, high).to(device)
	images = torch.sigmoid(model.decoder(z)).view(n, n, IMAGE_SIZE, IMAGE_SIZE).cpu()  # [row, column]
	images = torch.flip(images, dims=[0])  # the first row of the plot is the highest value of dim 1
	pixels = images.permute(0, 2, 1, 3).reshape(n * IMAGE_SIZE, n * IMAGE_SIZE).numpy()

	# The figure is sized so that the image area has about one output pixel per image pixel;
	# a fixed figure size would shrink (and blur) big grids.
	dpi = 100
	scale = max(1.0, 1000 / (n * IMAGE_SIZE))  # a small grid is enlarged to a readable size
	side = round(n * IMAGE_SIZE * scale)
	left, bottom = 90, 70  # margins in pixels, room for the labels
	right, top = (30, 50) if data is None else (220, 75)  # room for the legend and a longer title
	fig_w, fig_h = side + left + right, side + bottom + top
	fig = plt.figure(figsize=(fig_w / dpi, fig_h / dpi), dpi=dpi)
	ax = fig.add_axes([left / fig_w, bottom / fig_h, side / fig_w, side / fig_h])
	ax.imshow(pixels, cmap="gray", vmin=0, vmax=1, extent=(low, high, low, high), origin="upper",
	          interpolation="nearest" if scale == 1.0 else "bilinear")

	cell_width = (high - low) / n  # latent width of one image
	every = max(1, round(step / cell_width))  # a red line after every `every` images
	edges = [low + i * cell_width for i in range(0, n + 1, every)]
	for value in edges:
		ax.axvline(value, color="red", linewidth=1.0)
		ax.axhline(value, color="red", linewidth=1.0)
	labels = [f"{round(value, 6):g}" for value in edges]
	ax.set_xticks(edges, labels)
	ax.set_yticks(edges, labels)
	ax.tick_params(labelsize=9)
	ax.set_xlabel("latent dim 0")
	ax.set_ylabel("latent dim 1")
	title = f"{n}x{n} decoded latent grid, red line every {every} images (latent step {round(every * cell_width, 6):g})"

	if data is not None:
		codes = data["codes"]
		draw_points(ax, codes, data["labels"], edge=True)
		ax.set_xlim(low, high)
		ax.set_ylim(low, high)
		inside = ((codes >= low) & (codes <= high)).all(dim=1).float().mean().item()
		title += f"\n{len(codes)} encoded samples, {inside:.0%} inside the plotted range"
		ax.legend(handles=digit_legend(), loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
	ax.set_title(title, fontsize=10)
	return save_figure(fig, out_path, dpi=dpi)


# --------------------------------------------------------------------------- #
# interpolation
# --------------------------------------------------------------------------- #

def pick_pairs(labels: torch.Tensor, num_pairs: int, seed: int) -> list[tuple[int, int]]:
	"""Random pairs of image indices for the interpolation, without duplicates.

	The two images of a pair show different digits, no digit pair is used twice (3 -> 8 and
	8 -> 3 count as the same pair, so there are at most 45 pairs) and no image is used twice.
	The pairs are sorted by their digits, which makes the figure easier to read.
	"""
	digit_pairs = list(itertools.combinations(range(10), 2))
	if num_pairs > len(digit_pairs):
		raise ValueError(f"at most {len(digit_pairs)} pairs of different digits exist, got num_pairs={num_pairs}")
	generator = torch.Generator().manual_seed(seed)

	# Every digit gets its images in random order; each pair takes the next unused ones.
	unused = {}
	for digit in range(10):
		indices = (labels == digit).nonzero().flatten()
		unused[digit] = indices[torch.randperm(len(indices), generator=generator)].tolist()

	pairs = []
	for i in torch.randperm(len(digit_pairs), generator=generator)[:num_pairs].tolist():
		first, second = digit_pairs[i]
		if torch.rand(1, generator=generator).item() < 0.5:  # random direction of the walk
			first, second = second, first
		pairs.append((unused[first].pop(), unused[second].pop()))
	return sorted(pairs, key=lambda pair: (int(labels[pair[0]]), int(labels[pair[1]])))


@torch.no_grad()
def save_interpolation(model, data: dict, device: torch.device, out_path: Path,
                       num_pairs: int, steps: int, seed: int, scale: int = 2) -> Path:
	"""Walk in a straight line between the codes of two real images and decode every step.

	One row per pair: original A | decoded images for t = 0 ... 1 | original B. The first and last
	decoded image are the reconstructions of A and B, so a row also shows how well the model
	reproduces them. White bars separate the originals from the decoded path.
	"""
	codes, labels, images = data["codes"], data["labels"], data["images"]
	t = torch.linspace(0, 1, steps)
	gap = 3  # width of the white bars, in image pixels

	rows, row_names = [], []
	for a, b in pick_pairs(labels, num_pairs, seed):
		z = torch.lerp(codes[a], codes[b], t[:, None])  # (steps, 2)
		decoded = torch.sigmoid(model.decoder(z.to(device))).view(steps, IMAGE_SIZE, IMAGE_SIZE).cpu()
		bar = torch.ones(IMAGE_SIZE, gap)
		rows.append(torch.cat([images[a, 0], bar, *decoded, bar, images[b, 0]], dim=1))
		row_names.append(f"{int(labels[a])} -> {int(labels[b])}")

	parts = []
	for i, row in enumerate(rows):
		if i:
			parts.append(torch.ones(gap, row.shape[1]))  # white bar between two rows
		parts.append(row)
	canvas = torch.cat(parts, dim=0)

	size = IMAGE_SIZE
	column_centres = [size / 2] + [size + gap + j * size + size / 2 for j in range(steps)] \
		+ [size + gap + steps * size + gap + size / 2]
	column_names = ["A"] + [f"{value:.2f}" for value in t.tolist()] + ["B"]
	row_centres = [i * (size + gap) + size / 2 for i in range(len(rows))]

	dpi = 100
	fig = plt.figure(figsize=(canvas.shape[1] * scale / dpi, canvas.shape[0] * scale / dpi), dpi=dpi)
	ax = fig.add_axes([0, 0, 1, 1])  # one image pixel = `scale` output pixels, nothing is resampled
	ax.imshow(canvas.numpy(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
	ax.set_xticks(column_centres, column_names, fontsize=8)
	ax.set_yticks(row_centres, row_names, fontsize=8)
	ax.xaxis.tick_top()
	ax.tick_params(length=0)
	for spine in ax.spines.values():
		spine.set_visible(False)
	ax.set_title("original A | decoded path t = 0 -> 1 (straight line between the codes) | original B",
	             fontsize=9, pad=24)
	return save_figure(fig, out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.2)
