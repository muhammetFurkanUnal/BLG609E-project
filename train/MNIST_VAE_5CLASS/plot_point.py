"""Plot one latent point: where it lies among the data and what the decoder makes of it.

    python plot_point.py 0.5 2.5
    python plot_point.py -3 0 --out my_point.png --no-open

The numbers are the latent vector z, one value per latent dimension (2 with the default config).
The decoder gets z directly, without any sampling. The model is the checkpoint set in
test_config.json. The figure has two panels:
    left   the encoded test images (at their means mu) with the point marked by a red star
           (2 latent dimensions only); a VAE keeps its codes near N(0, I), so try values within +-3
    right  the image the decoder makes from z
It is saved next to the other analyses, in outputs/<run>/analysis/<best|last>/points/, and opened
on macOS (use --no-open to skip that).
"""

import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # the figure is saved to a file, no GUI window
import matplotlib.pyplot as plt
import torch

import plots
from config import load_test_config
from dataset import build_dataset
from model import IMAGE_SIZE
from test import analysis_dir, encode_dataset, load_for_inference, resolve


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Plot one latent point and its decoded image.")
	parser.add_argument("z", type=float, nargs="+", help="the latent vector z, one number per latent dimension")
	parser.add_argument("--out", type=Path, default=None,
	                    help="PNG file to write (default: <run>/analysis/<checkpoint>/points/point_<z>.png)")
	parser.add_argument("--no-open", action="store_true", help="do not open the figure after saving it")
	return parser.parse_args()


@torch.no_grad()
def save_point_figure(model, z: torch.Tensor, data: dict, device: torch.device, out_path: Path) -> Path:
	"""Left: the encoded test images and the point z. Right: the decoded image of z."""
	decoded = torch.sigmoid(model.decoder(z[None].to(device))).view(IMAGE_SIZE, IMAGE_SIZE).cpu()

	show_plane = len(z) == 2  # the latent plane can only be drawn for 2 latent dimensions
	fig, axes = plt.subplots(1, 2 if show_plane else 1, figsize=(13 if show_plane else 5, 6.4), squeeze=False)
	if show_plane:
		ax = axes[0][0]
		plots.draw_points(ax, data["codes"], data["labels"])
		x, y = float(z[0]), float(z[1])
		ax.scatter(x, y, marker="*", s=450, color="red", edgecolors="black", linewidths=1.2, zorder=5)
		ax.annotate(f"z = ({x:g}, {y:g})", (x, y), textcoords="offset points", xytext=(12, 12),
		            color="red", fontsize=10, fontweight="bold",
		            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="red", alpha=0.9), zorder=6)
		ax.legend(handles=plots.digit_legend(plots.present_digits(data["labels"])), loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=10, fontsize=8)
		ax.set_aspect("equal", adjustable="datalim")
		ax.grid(True, linestyle=":", alpha=0.5)
		ax.set_xlabel("latent dim 0")
		ax.set_ylabel("latent dim 1")
		ax.set_title("encoded test images and the chosen point", fontsize=10)

	image_ax = axes[0][-1]
	image_ax.imshow(decoded, cmap="gray", vmin=0, vmax=1)
	image_ax.axis("off")
	image_ax.set_title(f"decoder output for z = ({', '.join(f'{float(v):g}' for v in z)})", fontsize=10)
	return plots.save_figure(fig, out_path, dpi=150, bbox_inches="tight")


def main() -> None:
	args = parse_args()
	model, cfg, device = load_for_inference()
	if len(args.z) != cfg.model.latent_dim:
		raise SystemExit(f"this model has latent_dim={cfg.model.latent_dim}: give {cfg.model.latent_dim} "
		                 f"numbers for z, got {len(args.z)}")
	z = torch.tensor(args.z)

	# The encoded test images are only the background of the left panel.
	data = encode_dataset(model, build_dataset(resolve(cfg.data.data_dir), train=False, classes=cfg.data.classes), device)

	checkpoint = resolve(load_test_config().checkpoint_path)
	name = "_".join(f"{v:g}" for v in args.z)
	out_path = args.out or analysis_dir(checkpoint) / "points" / f"point_{name}.png"
	out_path = save_point_figure(model, z, data, device, out_path.resolve())
	print(f"saved {out_path}")

	if sys.platform == "darwin" and not args.no_open:
		subprocess.run(["open", str(out_path)], check=False)


if __name__ == "__main__":
	main()
