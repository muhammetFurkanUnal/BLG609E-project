"""Figures of the latent space: the encoded data, a decoded grid, an interpolation and an
interactive 3D scatter (for latent_dim=3).

The functions take the encoded data as a dict (made by encode_dataset in test.py):
    "codes"   the means mu of the encoded distributions, shape (N, 2) (or (N, 3) for the 3D scatter)
    "logvar"  their log-variances, shape (N, 2)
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
from matplotlib.patches import Circle, Ellipse

from model import IMAGE_SIZE

CMAP = plt.get_cmap("tab10")  # one colour per digit


def save_figure(fig, path: Path, **kwargs) -> Path:
	"""Create the folder, save the figure and close it."""
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(path, **kwargs)
	plt.close(fig)
	return path


def present_digits(labels: torch.Tensor) -> list[int]:
	"""The digits that occur in the labels, ascending (the classes of this folder)."""
	return [int(digit) for digit in labels.unique().tolist()]


def digit_legend(digits=range(10)) -> list[Line2D]:
	return [Line2D([], [], marker="o", linestyle="", color=CMAP(digit), label=str(digit)) for digit in digits]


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

def draw_prior_and_posteriors(ax, data: dict, count: int = 100, seed: int = 0) -> None:
	"""Draw the prior N(0, I) as two dashed circles (1 and 2 standard deviations) and the
	+-1 standard deviation ellipses of the posteriors of `count` random images."""
	for radius in (1, 2):
		ax.add_patch(Circle((0, 0), radius, fill=False, linestyle="--", color="gray", linewidth=1))
	codes, sigma = data["codes"], torch.exp(0.5 * data["logvar"])
	for i in torch.randperm(len(codes), generator=torch.Generator().manual_seed(seed))[:count].tolist():
		ax.add_patch(Ellipse(codes[i].tolist(), 2 * sigma[i, 0].item(), 2 * sigma[i, 1].item(),
		                     fill=False, edgecolor="black", alpha=0.25, linewidth=0.6))


def save_scatter(data: dict, out_path: Path) -> Path:
	"""The encoded images (their means mu) in the latent plane, coloured by digit, with the prior
	and some posteriors."""
	fig, ax = plt.subplots(figsize=(8, 8))
	draw_points(ax, data["codes"], data["labels"])
	draw_prior_and_posteriors(ax, data)
	ax.legend(handles=digit_legend(present_digits(data["labels"])), loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
	ax.set_aspect("equal", adjustable="datalim")
	ax.grid(True, linestyle=":", alpha=0.5)
	ax.set_xlabel("latent dim 0")
	ax.set_ylabel("latent dim 1")
	ax.set_title(f"Encoded latent codes ({len(data['codes'])} samples)\n"
	             "dashed: N(0, I) at 1 and 2 sigma, ellipses: +-1 sigma of 100 samples", fontsize=10)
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
		ax.legend(handles=digit_legend(present_digits(data["labels"])), loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
	ax.set_title(title, fontsize=10)
	return save_figure(fig, out_path, dpi=dpi)


# --------------------------------------------------------------------------- #
# interpolation
# --------------------------------------------------------------------------- #

def pick_pairs(labels: torch.Tensor, num_pairs: int, seed: int) -> list[tuple[int, int]]:
	"""Random pairs of image indices for the interpolation, without duplicates.

	The two images of a pair show different digits, no digit pair is used twice (3 -> 8 and
	8 -> 3 count as the same pair, so with K digits there are at most K(K-1)/2 pairs: 10 for
	the 5 classes) and no image is used twice.
	The pairs are sorted by their digits, which makes the figure easier to read.
	"""
	digits = present_digits(labels)
	digit_pairs = list(itertools.combinations(digits, 2))
	if num_pairs > len(digit_pairs):
		raise ValueError(f"at most {len(digit_pairs)} pairs of different digits exist, got num_pairs={num_pairs}")
	generator = torch.Generator().manual_seed(seed)

	# Every digit gets its images in random order; each pair takes the next unused ones.
	unused = {}
	for digit in digits:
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
	"""Walk in a straight line between the means mu of two real images and decode every step.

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
	ax.set_title("original A | decoded path t = 0 -> 1 (straight line between the means mu) | original B",
	             fontsize=9, pad=24)
	return save_figure(fig, out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.2)


# --------------------------------------------------------------------------- #
# 3D latent space (interactive)
# --------------------------------------------------------------------------- #

def _float32_base64(tensor: torch.Tensor) -> str:
	"""A tensor as a base64 string of little-endian float32 values, read in JavaScript."""
	import base64

	array = tensor.detach().cpu().contiguous().numpy().astype("<f4")
	return base64.b64encode(array.tobytes()).decode("ascii")


# Runs in the browser after the plot is drawn. Shows the decoding of the hovered point in a panel:
# the decoder (Linear -> ReLU -> Linear -> sigmoid) is evaluated in JavaScript with the weights of
# the model. The __NAME__ markers are replaced in save_scatter_3d; {plot_id} is replaced by plotly.
_HOVER_DECODER_JS = """
(function () {
	const gd = document.getElementById('{plot_id}');
	function f32(b64) {
		const s = atob(b64), bytes = new Uint8Array(s.length);
		for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
		return new Float32Array(bytes.buffer);
	}
	const W1 = f32('__W1__'), B1 = f32('__B1__'), W2 = f32('__W2__'), B2 = f32('__B2__');
	const L = __LATENT__, H = __HIDDEN__, S = __SIZE__, P = S * S;

	const panel = document.createElement('div');
	panel.style.cssText = 'position:fixed;bottom:12px;right:12px;z-index:10;background:#fff;'
		+ 'border:1px solid #ccc;border-radius:6px;padding:8px;font:12px sans-serif;text-align:center;'
		+ 'box-shadow:0 2px 6px rgba(0,0,0,.15)';
	const canvas = document.createElement('canvas');
	canvas.width = S; canvas.height = S;
	canvas.style.cssText = 'width:168px;height:168px;image-rendering:pixelated;display:block;margin:4px auto';
	const caption = document.createElement('div');
	panel.append('decoded mu (hover a point)', canvas, caption);
	document.body.appendChild(panel);
	const ctx = canvas.getContext('2d'), image = ctx.createImageData(S, S);

	function show(z, text) {
		const h = new Float32Array(H);
		for (let j = 0; j < H; j++) {
			let s = B1[j];
			for (let k = 0; k < L; k++) s += W1[j * L + k] * z[k];
			h[j] = s > 0 ? s : 0;
		}
		for (let p = 0; p < P; p++) {
			let s = B2[p];
			for (let j = 0; j < H; j++) s += W2[p * H + j] * h[j];
			const v = Math.round(255 / (1 + Math.exp(-s)));
			image.data.set([v, v, v, 255], 4 * p);
		}
		ctx.putImageData(image, 0, 0);
		caption.textContent = text;
	}
	show([0, 0, 0], 'z = (0, 0, 0)');
	gd.on('plotly_hover', function (event) {
		const pt = event.points[0];
		if (pt.data.type !== 'scatter3d') return;
		show([pt.x, pt.y, pt.z], 'digit ' + pt.data.name + ' | z = ('
			+ [pt.x, pt.y, pt.z].map(v => v.toFixed(2)).join(', ') + ')');
	});
})();
"""


def save_scatter_3d(data: dict, out_path: Path, model=None) -> Path:
	"""Interactive 3D scatter of the encoded images (means mu), one colour per digit, as a
	self-contained HTML file (plotly). Open it in a browser: drag to rotate, scroll to zoom,
	click a digit in the legend to hide it, double-click to show only that digit.

	The prior N(0, I) is drawn as translucent spheres of radius 1 and 2 (toggle them in the
	legend). Hovering a point shows its digit, mu and sigma; with `model` given, a panel also shows
	the decoding of the hovered mu (the decoder runs in the browser, the weights are in the file).
	"""
	import plotly.graph_objects as go
	from matplotlib.colors import to_hex

	codes, labels = data["codes"], data["labels"]
	if codes.shape[1] != 3:
		raise ValueError(f"save_scatter_3d needs 3-dimensional codes, got {codes.shape[1]}")
	sigma = torch.exp(0.5 * data["logvar"])
	fig = go.Figure()

	# the prior: spheres at 1 and 2 standard deviations
	u, v = np.mgrid[0:2 * np.pi:48j, 0:np.pi:24j]
	for radius, visible in ((1, True), (2, "legendonly")):
		fig.add_trace(go.Surface(
			x=radius * np.cos(u) * np.sin(v), y=radius * np.sin(u) * np.sin(v), z=radius * np.cos(v),
			colorscale=[[0, "gray"], [1, "gray"]], opacity=0.2, showscale=False, hoverinfo="skip",
			name=f"N(0, I), {radius} sigma", showlegend=True, visible=visible,
		))

	for digit in present_digits(labels):
		index = (labels == digit).nonzero().flatten()
		points = codes[index].numpy()
		fig.add_trace(go.Scatter3d(
			x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers", name=str(digit),
			marker=dict(size=2, color=to_hex(CMAP(digit)), opacity=0.8),
			customdata=np.column_stack([index.numpy(), sigma[index].numpy()]),
			hovertemplate=(
				f"digit {digit} | sample %{{customdata[0]}}<br>"
				"mu = (%{x:.2f}, %{y:.2f}, %{z:.2f})<br>"
				"sigma = (%{customdata[1]:.3f}, %{customdata[2]:.3f}, %{customdata[3]:.3f})<extra></extra>"
			),
		))

	axis = dict(showbackground=True, backgroundcolor="#f4f4f4", gridcolor="#ddd", zerolinecolor="#999")
	fig.update_layout(
		title=dict(text=f"Encoded latent codes, 3D ({len(codes)} samples)<br><sub>gray spheres: "
		                "N(0, I) at 1 and 2 sigma | drag to rotate, click the legend to filter digits</sub>"),
		scene=dict(xaxis=dict(title="latent dim 0", **axis), yaxis=dict(title="latent dim 1", **axis),
		           zaxis=dict(title="latent dim 2", **axis), aspectmode="data"),
		legend=dict(title="digit", itemsizing="constant"),
		margin=dict(l=0, r=0, t=60, b=0), template="plotly_white",
	)

	post_script = None
	if model is not None:  # decoder: Linear(latent, hidden) -> ReLU -> Linear(hidden, 784)
		first, last = model.decoder[0], model.decoder[2]
		replacements = {
			"__W1__": _float32_base64(first.weight), "__B1__": _float32_base64(first.bias),
			"__W2__": _float32_base64(last.weight), "__B2__": _float32_base64(last.bias),
			"__LATENT__": str(first.in_features), "__HIDDEN__": str(first.out_features), "__SIZE__": str(IMAGE_SIZE),
		}
		post_script = _HOVER_DECODER_JS
		for marker, value in replacements.items():
			post_script = post_script.replace(marker, value)

	out_path = Path(out_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	# include_plotlyjs=True puts plotly.js into the file: it opens offline, without a server
	fig.write_html(out_path, include_plotlyjs=True, full_html=True, post_script=post_script)
	return out_path
