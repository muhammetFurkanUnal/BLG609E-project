"""Figures of the latent space: the encoded data, a decoded grid, an interpolation and an
interactive 3D scatter (for latent_dim=3).

The functions take the encoded data as a dict (made by encode_dataset in test.py):
    "codes"   the means mu of the encoded distributions, shape (N, 2) (or (N, 3) for the 3D scatter)
    "logvar"  their log-variances, shape (N, 2)
    "labels"  digit classes, shape (N,)
    "images"  the input images, shape (N, 1, 28, 28), or None
"""

import itertools
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNG files only, no GUI window
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

from model import IMAGE_SIZE
from priors import ChunkedLogProb

CMAP = plt.get_cmap("tab10")  # one colour per class

FASHION_MNIST_CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                         "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
CLASS_NAMES = [str(digit) for digit in range(10)]  # the labels shown in legends and row names


def set_class_names(dataset: str) -> None:
	"""Show the class names of the dataset in the figures: digits for MNIST, clothing names for Fashion-MNIST."""
	CLASS_NAMES[:] = FASHION_MNIST_CLASSES if dataset == "fashion_mnist" else [str(digit) for digit in range(10)]


def class_name(label) -> str:
	return CLASS_NAMES[int(label)]


def save_figure(fig, path: Path, **kwargs) -> Path:
	"""Create the folder, save the figure and close it."""
	path = Path(path)
	path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(path, **kwargs)
	plt.close(fig)
	return path


def digit_legend() -> list[Line2D]:
	return [Line2D([], [], marker="o", linestyle="", color=CMAP(digit), label=class_name(digit)) for digit in range(10)]


def draw_points(ax, codes: torch.Tensor, labels: torch.Tensor, edge: bool = False) -> None:
	"""Scatter the latent codes, one colour per digit."""
	size = float(np.clip(20000 / len(codes), 3, 30))  # fewer points -> bigger dots
	ax.scatter(
		codes[:, 0], codes[:, 1], c=[CMAP(int(label)) for label in labels], s=size, alpha=0.75, zorder=3,
		edgecolors="white" if edge else "none", linewidths=0.3 if edge else 0,
	)


# --------------------------------------------------------------------------- #
# the prior (any of priors.py)
# --------------------------------------------------------------------------- #

PRIOR_LABELS = {"standard_normal": "N(0, I)", "student_t": "Student-t", "mog": "mixture of Gaussians",
                "vamp": "VampPrior"}
PRIOR_MASSES = (0.39, 0.86, 0.99)  # for N(0, I) in 2D: the 1, 2 and 3 sigma regions


def prior_label(prior) -> str:
	return PRIOR_LABELS.get(getattr(prior, "name", ""), "prior")


@torch.no_grad()
def prior_samples(prior, count: int, seed: int = 0) -> torch.Tensor:
	"""count samples z ~ p(z) on the cpu, with a fixed seed (the global random state is left alone)."""
	with torch.random.fork_rng(devices=[]):
		torch.manual_seed(seed)
		return prior.distribution().sample((count,)).cpu()


@torch.no_grad()
def prior_component_means(prior) -> torch.Tensor | None:
	"""The component means of a mixture prior (MoG: m_k, VampPrior: the codes of the pseudo-inputs), else None."""
	dist = prior.distribution()
	if isinstance(dist, torch.distributions.MixtureSameFamily):
		return dist.component_distribution.mean.detach().cpu()  # for the MoG this is the parameter itself
	return None


@torch.no_grad()
def draw_prior_2d(ax, prior, half: float, seed: int = 0) -> list[Line2D]:
	"""The prior in a 2D latent plane: dashed contours of the highest-density regions holding 39 / 86 / 99%
	of its mass (for N(0, I) the 1, 2 and 3 sigma circles) and, for a mixture, the component means.

	The levels come from prior samples, so they are right for any prior, also when part of the mass lies
	outside the plotted square. Returns legend handles.
	"""
	dist = ChunkedLogProb(prior.distribution())
	log_p_samples = dist.log_prob(prior_samples(prior, 100_000, seed).to(_device(prior))).cpu()
	levels = sorted(torch.quantile(log_p_samples, torch.tensor([1 - m for m in PRIOR_MASSES])).tolist())
	axis = torch.linspace(-half, half, 300)
	gy, gx = torch.meshgrid(axis, axis, indexing="ij")
	log_p = dist.log_prob(torch.stack([gx.flatten(), gy.flatten()], 1).to(_device(prior))).cpu().view(300, 300)
	ax.contour(axis, axis, log_p, levels=levels, colors="0.35", linestyles=[":", "--", "-"], linewidths=1, zorder=4)
	handles = [Line2D([], [], color="0.35", linestyle="--", label=f"prior {prior_label(prior)}: 39 / 86 / 99% mass")]
	means = prior_component_means(prior)
	if means is not None:
		big = len(means) <= 50
		ax.scatter(means[:, 0], means[:, 1], marker="x", s=60 if big else 10, color="black",
		           linewidths=2 if big else 0.8, zorder=5)
		handles.append(Line2D([], [], marker="x", linestyle="", color="black",
		                      label="component means" if prior.name == "mog" else "pseudo-input codes"))
	return handles


def _device(prior) -> torch.device:
	for tensor in [*prior.parameters(), *prior.buffers()]:
		return tensor.device
	return torch.device("cpu")


def plot_half_width(codes: torch.Tensor, minimum: float = 3.0) -> float:
	"""A square [-w, w]^2 that shows (almost) all codes: the 99.5% quantile of max |z_j|, plus a margin."""
	return max(minimum, math.ceil(torch.quantile(codes.abs().amax(1).float(), 0.995).item() + 0.5))


# --------------------------------------------------------------------------- #
# encoded data
# --------------------------------------------------------------------------- #

def draw_posteriors(ax, data: dict, count: int = 100, seed: int = 0) -> None:
	"""The +-1 standard deviation ellipses of the posteriors of `count` random images."""
	codes, sigma = data["codes"], torch.exp(0.5 * data["logvar"])
	for i in torch.randperm(len(codes), generator=torch.Generator().manual_seed(seed))[:count].tolist():
		ax.add_patch(Ellipse(codes[i].tolist(), 2 * sigma[i, 0].item(), 2 * sigma[i, 1].item(),
		                     fill=False, edgecolor="black", alpha=0.25, linewidth=0.6))


def save_scatter(data: dict, out_path: Path, prior=None) -> Path:
	"""The encoded images (their means mu) in the latent plane, coloured by class, with the prior
	(contours of its 39 / 86 / 99% regions, see draw_prior_2d) and some posteriors."""
	fig, ax = plt.subplots(figsize=(8, 8))
	half = plot_half_width(data["codes"])
	draw_points(ax, data["codes"], data["labels"])
	draw_posteriors(ax, data)
	handles = draw_prior_2d(ax, prior, half) if prior is not None else []
	ax.legend(handles=digit_legend() + handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
	ax.set_xlim(-half, half)
	ax.set_ylim(-half, half)
	ax.set_aspect("equal")
	ax.grid(True, linestyle=":", alpha=0.5)
	ax.set_xlabel("latent dim 0")
	ax.set_ylabel("latent dim 1")
	ax.set_title(f"Encoded latent codes ({len(data['codes'])} samples), prior {prior_label(prior)}\n"
	             "dashed: prior regions with 39 / 86 / 99% of the mass, ellipses: +-1 sigma of 100 samples", fontsize=10)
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
		row_names.append(f"{class_name(labels[a])} -> {class_name(labels[b])}")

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


def _decoder_layers(decoder) -> list[dict]:
	"""The layers of the decoder (an nn.Sequential) for _HOVER_DECODER_JS, weights as base64 float32.

	Flatten / Unflatten only reshape and are left out: the browser keeps every activation as one flat
	array in PyTorch's memory order. Any other layer type is an error, so a changed decoder cannot
	silently give wrong pictures.
	"""
	import torch.nn as nn

	layers = []
	for layer in decoder:
		if isinstance(layer, nn.Linear):
			layers.append({"type": "linear", "in": layer.in_features, "out": layer.out_features,
			               "w": _float32_base64(layer.weight), "b": _float32_base64(layer.bias)})
		elif isinstance(layer, nn.ConvTranspose2d):
			(k, k2), (stride, stride2), (pad, pad2) = layer.kernel_size, layer.stride, layer.padding
			if k != k2 or stride != stride2 or pad != pad2 or layer.output_padding != (0, 0) \
					or layer.dilation != (1, 1) or layer.groups != 1:
				raise ValueError(f"the browser decoder supports only square, plain ConvTranspose2d: {layer}")
			layers.append({"type": "convT", "in": layer.in_channels, "out": layer.out_channels,
			               "k": k, "stride": stride, "pad": pad,
			               "w": _float32_base64(layer.weight), "b": _float32_base64(layer.bias)})
		elif isinstance(layer, nn.ReLU):
			layers.append({"type": "relu"})
		elif not isinstance(layer, (nn.Flatten, nn.Unflatten)):
			raise ValueError(f"the browser decoder does not support {type(layer).__name__}")
	return layers


# Runs in the browser after the plot is drawn. Shows the decoding of the hovered point in a panel:
# the decoder is evaluated in JavaScript, layer by layer, with the weights of the model (see
# _decoder_layers: Linear, ReLU and ConvTranspose2d layers; reshapes need no code, the activations
# are kept as one flat array in PyTorch's (channel, row, column) order). __LAYERS__ and __SIZE__ are
# replaced in save_scatter_3d; {plot_id} is replaced by plotly.
_HOVER_DECODER_JS = """
(function () {
	const gd = document.getElementById('{plot_id}');
	function f32(b64) {
		const s = atob(b64), bytes = new Uint8Array(s.length);
		for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
		return new Float32Array(bytes.buffer);
	}
	const layers = __LAYERS__;
	for (const l of layers) if (l.w) { l.w = f32(l.w); l.b = f32(l.b); }
	const S = __SIZE__, P = S * S;

	function linear(l, x) {  // weight (out, in)
		const y = new Float32Array(l.out);
		for (let j = 0; j < l.out; j++) {
			let s = l.b[j];
			for (let k = 0; k < l.in; k++) s += l.w[j * l.in + k] * x[k];
			y[j] = s;
		}
		return y;
	}
	function convT(l, x) {  // weight (in, out, k, k); output size (h - 1) * stride - 2 * pad + k
		const h = Math.round(Math.sqrt(x.length / l.in)), k = l.k, o = (h - 1) * l.stride - 2 * l.pad + k;
		const y = new Float32Array(l.out * o * o);
		for (let c = 0; c < l.out; c++) y.fill(l.b[c], c * o * o, (c + 1) * o * o);
		for (let ci = 0; ci < l.in; ci++)
			for (let iy = 0; iy < h; iy++)
				for (let ix = 0; ix < h; ix++) {
					const v = x[(ci * h + iy) * h + ix];
					if (v === 0) continue;
					for (let co = 0; co < l.out; co++) {
						const wb = (ci * l.out + co) * k * k, yb = co * o * o;
						for (let ky = 0; ky < k; ky++) {
							const oy = iy * l.stride - l.pad + ky;
							if (oy < 0 || oy >= o) continue;
							for (let kx = 0; kx < k; kx++) {
								const ox = ix * l.stride - l.pad + kx;
								if (ox < 0 || ox >= o) continue;
								y[yb + oy * o + ox] += v * l.w[wb + ky * k + kx];
							}
						}
					}
				}
		return y;
	}
	function decode(z) {
		let x = Float32Array.from(z);
		for (const l of layers) {
			if (l.type === 'linear') x = linear(l, x);
			else if (l.type === 'convT') x = convT(l, x);
			else if (l.type === 'relu') x = x.map(v => (v > 0 ? v : 0));
		}
		return x;  // logits, P values
	}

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
		const logits = decode(z);
		for (let p = 0; p < P; p++) {
			const v = Math.round(255 / (1 + Math.exp(-logits[p])));
			image.data.set([v, v, v, 255], 4 * p);
		}
		ctx.putImageData(image, 0, 0);
		caption.textContent = text;
	}
	show([0, 0, 0], 'z = (0, 0, 0)');
	gd.on('plotly_hover', function (event) {
		const pt = event.points[0];
		if (pt.data.type !== 'scatter3d') return;
		show([pt.x, pt.y, pt.z], pt.data.name + ' | z = ('
			+ [pt.x, pt.y, pt.z].map(v => v.toFixed(2)).join(', ') + ')');
	});
})();
"""


def save_scatter_3d(data: dict, out_path: Path, model=None) -> Path:
	"""Interactive 3D scatter of the encoded images (means mu), one colour per digit, as a
	self-contained HTML file (plotly). Open it in a browser: drag to rotate, scroll to zoom,
	click a digit in the legend to hide it, double-click to show only that digit.

	The prior (model.prior) is drawn too: N(0, I) as translucent spheres of radius 1 and 2, any other
	prior as a cloud of its samples (toggle them in the legend). Hovering a point shows its digit, mu and sigma; with `model` given, a panel also shows
	the decoding of the hovered mu (the decoder runs in the browser, the weights are in the file).
	"""
	import plotly.graph_objects as go
	from matplotlib.colors import to_hex

	codes, labels = data["codes"], data["labels"]
	if codes.shape[1] != 3:
		raise ValueError(f"save_scatter_3d needs 3-dimensional codes, got {codes.shape[1]}")
	sigma = torch.exp(0.5 * data["logvar"])
	fig = go.Figure()

	prior = getattr(model, "prior", None)
	if prior is None or prior.name == "standard_normal":
		# the prior N(0, I): spheres at 1 and 2 standard deviations
		u, v = np.mgrid[0:2 * np.pi:48j, 0:np.pi:24j]
		for radius, visible in ((1, True), (2, "legendonly")):
			fig.add_trace(go.Surface(
				x=radius * np.cos(u) * np.sin(v), y=radius * np.sin(u) * np.sin(v), z=radius * np.cos(v),
				colorscale=[[0, "gray"], [1, "gray"]], opacity=0.2, showscale=False, hoverinfo="skip",
				name=f"N(0, I), {radius} sigma", showlegend=True, visible=visible,
			))
		prior_text = "gray spheres: N(0, I) at 1 and 2 sigma"
	else:
		# any other prior: its samples (and the component means of a mixture)
		samples = prior_samples(prior, 3000).numpy()
		fig.add_trace(go.Scatter3d(
			x=samples[:, 0], y=samples[:, 1], z=samples[:, 2], mode="markers", name=f"prior samples ({prior_label(prior)})",
			marker=dict(size=1.5, color="gray", opacity=0.3), hoverinfo="skip"))
		means = prior_component_means(prior)
		if means is not None:
			fig.add_trace(go.Scatter3d(
				x=means[:, 0].numpy(), y=means[:, 1].numpy(), z=means[:, 2].numpy(), mode="markers",
				name="component means" if prior.name == "mog" else "pseudo-input codes",
				marker=dict(size=4, color="black", symbol="x"), hoverinfo="skip"))
		prior_text = f"gray: samples of the prior {prior_label(prior)}"

	for digit in range(10):
		index = (labels == digit).nonzero().flatten()
		points = codes[index].numpy()
		fig.add_trace(go.Scatter3d(
			x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers", name=class_name(digit),
			marker=dict(size=2, color=to_hex(CMAP(digit)), opacity=0.8),
			customdata=np.column_stack([index.numpy(), sigma[index].numpy()]),
			hovertemplate=(
				f"{class_name(digit)} | sample %{{customdata[0]}}<br>"
				"mu = (%{x:.2f}, %{y:.2f}, %{z:.2f})<br>"
				"sigma = (%{customdata[1]:.3f}, %{customdata[2]:.3f}, %{customdata[3]:.3f})<extra></extra>"
			),
		))

	axis = dict(showbackground=True, backgroundcolor="#f4f4f4", gridcolor="#ddd", zerolinecolor="#999")
	fig.update_layout(
		title=dict(text=f"Encoded latent codes, 3D ({len(codes)} samples)<br><sub>{prior_text} "
		                "| drag to rotate, click the legend to filter digits</sub>"),
		scene=dict(xaxis=dict(title="latent dim 0", **axis), yaxis=dict(title="latent dim 1", **axis),
		           zaxis=dict(title="latent dim 2", **axis), aspectmode="data"),
		legend=dict(title="class", itemsizing="constant"),
		margin=dict(l=0, r=0, t=60, b=0), template="plotly_white",
	)

	post_script = None
	if model is not None:  # the convolutional decoder, evaluated in the browser
		import json

		post_script = (_HOVER_DECODER_JS
		               .replace("__LAYERS__", json.dumps(_decoder_layers(model.decoder)))
		               .replace("__SIZE__", str(IMAGE_SIZE)))

	out_path = Path(out_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	# include_plotlyjs=True puts plotly.js into the file: it opens offline, without a server
	fig.write_html(out_path, include_plotlyjs=True, full_html=True, post_script=post_script)
	return out_path


# --------------------------------------------------------------------------- #
# any latent dimension: PCA view and samples from the prior
# --------------------------------------------------------------------------- #

def save_pca_scatter(data: dict, out_path: Path, prior=None) -> Path:
	"""The encoded images (means mu) projected on the first two principal components, coloured by class.

	For latent_dim > 2, where the codes cannot be drawn directly. With a prior, 5000 prior samples
	(gray) and, for a mixture, the component means (x) are projected the same way, so the figure shows
	where the prior puts its mass compared to the data. The title gives the share of the variance of
	the codes that the two components explain.
	"""
	codes = data["codes"].double()
	centre = codes.mean(0)
	_, singular, vh = torch.linalg.svd(codes - centre, full_matrices=False)
	project = lambda z: ((z.double() - centre) @ vh[:2].T).float()
	projected = project(codes)
	explained = (singular[:2] ** 2 / (singular ** 2).sum()).tolist()

	fig, ax = plt.subplots(figsize=(8, 8))
	handles = []
	if prior is not None:
		samples = project(prior_samples(prior, 5000))
		ax.scatter(samples[:, 0], samples[:, 1], s=2, color="0.55", alpha=0.35, linewidths=0, zorder=2)
		handles.append(Line2D([], [], marker="o", linestyle="", color="0.55",
		                      label=f"prior samples ({prior_label(prior)})"))
		means = prior_component_means(prior)
		if means is not None:
			means = project(means)
			ax.scatter(means[:, 0], means[:, 1], marker="x", s=60 if len(means) <= 50 else 10, color="black",
			           linewidths=2 if len(means) <= 50 else 0.8, zorder=5)
			handles.append(Line2D([], [], marker="x", linestyle="", color="black",
			                      label="component means" if prior.name == "mog" else "pseudo-input codes"))
	draw_points(ax, projected, data["labels"])
	half = plot_half_width(projected)
	ax.set_xlim(-half, half)
	ax.set_ylim(-half, half)
	ax.legend(handles=digit_legend() + handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
	ax.set_aspect("equal")
	ax.grid(True, linestyle=":", alpha=0.5)
	ax.set_xlabel(f"principal component 1 ({explained[0]:.0%} of the variance)")
	ax.set_ylabel(f"principal component 2 ({explained[1]:.0%} of the variance)")
	ax.set_title(f"Encoded latent codes (d = {codes.shape[1]}), first two principal components, "
	             f"{len(codes)} samples\ntogether {sum(explained):.0%} of the variance (centred on the mean of the codes)"
	             + (f"; gray: samples of the prior {prior_label(prior)}" if prior is not None else ""), fontsize=10)
	return save_figure(fig, out_path, dpi=150, bbox_inches="tight")


@torch.no_grad()
def save_prior_samples(model, latent_dim: int, device: torch.device, out_path: Path, count: int = 64,
                       seed: int = 0) -> Path:
	"""Decode `count` samples z ~ p(z) (the prior the model was trained with and generates from), 8 per row."""
	from torchvision.utils import make_grid

	z = prior_samples(model.prior, count, seed)
	images = torch.sigmoid(model.decoder(z.to(device))).view(-1, 1, IMAGE_SIZE, IMAGE_SIZE).cpu()
	grid = make_grid(images, nrow=8, padding=2, pad_value=1.0)
	fig, ax = plt.subplots(figsize=(7, 7.4))
	ax.imshow(grid.permute(1, 2, 0).numpy(), interpolation="nearest")
	ax.axis("off")
	ax.set_title(f"VAE samples from the prior {prior_label(model.prior)}, d = {latent_dim}")
	return save_figure(fig, out_path, dpi=150, bbox_inches="tight")


@torch.no_grad()
def save_pseudo_inputs(model, out_path: Path, count: int = 100) -> Path:
	"""VampPrior: the first `count` learned pseudo-inputs u_k (left) and their decoded codes (right).

	Pseudo-inputs that look like real training images are a sign of memorisation (SQ4 of the proposal).
	"""
	from torchvision.utils import make_grid

	u = model.prior.pseudo_inputs()[:count]
	mu, _ = model.encoder(u)
	decoded = torch.sigmoid(model.decoder(mu)).view(-1, 1, IMAGE_SIZE, IMAGE_SIZE)
	nrow = math.ceil(math.sqrt(len(u)))
	fig, axes = plt.subplots(1, 2, figsize=(14, 7.4))
	for ax, images, title in ((axes[0], u, "pseudo-inputs u_k"), (axes[1], decoded, "decoded means of q(z | u_k)")):
		grid = make_grid(images.cpu(), nrow=nrow, padding=2, pad_value=1.0)
		ax.imshow(grid.permute(1, 2, 0).numpy(), interpolation="nearest")
		ax.axis("off")
		ax.set_title(title)
	fig.suptitle(f"VampPrior: {len(u)} of {len(model.prior.pseudo_logits)} pseudo-inputs")
	return save_figure(fig, out_path, dpi=150, bbox_inches="tight")
