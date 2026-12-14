"""Test and analyse a trained MNIST autoencoder.

Set the checkpoint in test_config.json (a relative path is resolved next to this file), then:

    python test.py

The results are written next to the run they belong to, one folder per checkpoint:

    outputs/ae_<time>/analysis/<best|last>/
        latent_scatter.png                  the encoded test images, coloured by digit
        latent_grid_<n>x<n>.png             decoded latent grid, red lines on the image borders
        latent_grid_<n>x<n>_with_data.png   the same grid with the encoded test images on top
        interpolation.png                   original A | decoded path from A to B | original B
        latent_statistics.md / .csv / _hist.png    how the latent codes are distributed
        latent_gaussian_fit.png / _samples.png     a Gaussian fitted to the training codes
    results/ae_gauss_fit.pt                 mean and covariance of that Gaussian

This file only loads the model and the data. The analyses are in plots.py, latent_stats.py
and gaussian_fit.py.
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import save_image

import gaussian_fit
import latent_stats
import plots
from config import Config, load_test_config
from dataset import build_dataset
from model import IMAGE_SIZE, MNIST_AE

HERE = Path(__file__).resolve().parent

# --- analysis settings (edit here) -------------------------------------------------------
# Latent grid: n x n images covering [low, high] on both axes, a red line every `step` latent
# units. The scale of AE codes is not fixed by the loss, so look at latent_scatter.png first
# and adjust the range. `step` should be a multiple of (high - low) / n.
GRID = dict(n=80, low=-40, high=40, step=10)  # one image per latent unit, a red line every 10 images
INTERPOLATION = dict(num_pairs=20, steps=10, seed=0)  # rows of the figure (at most 45), images per path, which pairs
RESULTS_DIR = HERE / "results"  # mean and covariance of the Gaussian fit


def resolve(path: Path) -> Path:
	return path if path.is_absolute() else HERE / path


def pick_device(name: str) -> torch.device:
	available = {"mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available(), "cpu": True}
	return torch.device(name if available[name] else "cpu")


def load_for_inference() -> tuple[MNIST_AE, Config, torch.device]:
	"""Load the checkpoint of test_config.json. Returns (model in eval mode, its training config, device).

	The model is rebuilt from the config stored in the checkpoint, so it always matches the weights.
	"""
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

	model = MNIST_AE(cfg)
	model.load_state_dict(state["model"])
	return model.to(device).eval(), cfg, device


def analysis_dir(checkpoint_path: Path) -> Path:
	"""outputs/<run>/checkpoints/best.pt -> outputs/<run>/analysis/best/"""
	run_dir = checkpoint_path.parent
	if run_dir.name == "checkpoints":
		run_dir = run_dir.parent
	return run_dir / "analysis" / checkpoint_path.stem


@torch.no_grad()
def encode_dataset(model: MNIST_AE, dataset: Dataset, device: torch.device, keep_images: bool = True) -> dict:
	"""Encode every image of a dataset.

	Returns "codes" (N, latent_dim), "labels" (N,) and "images" (N, 1, 28, 28). The images are
	left out (None) with keep_images=False, which saves memory for the 60000 training images.
	"""
	codes, labels, images = [], [], []
	for x, y in DataLoader(dataset, batch_size=1000):
		codes.append(model.encoder(x.to(device)).cpu())
		labels.append(y)
		if keep_images:
			images.append(x)
	return {
		"codes": torch.cat(codes),
		"labels": torch.cat(labels),
		"images": torch.cat(images) if keep_images else None,
	}


@torch.no_grad()
def decode_to_file(model: MNIST_AE, z, out_path: Path, device: torch.device, nrow: int = 8) -> Path:
	"""Decode latent vector(s) and save the images as a PNG.

	z: one latent vector as a list of floats, or a tensor of shape (latent_dim,) or (N, latent_dim).
	Several vectors are saved as a grid with `nrow` images per row.
	"""
	z = torch.as_tensor(z, dtype=torch.float32, device=device)
	if z.dim() == 1:
		z = z.unsqueeze(0)
	images = torch.sigmoid(model.decoder(z)).view(-1, 1, IMAGE_SIZE, IMAGE_SIZE)
	out_path = resolve(Path(out_path))
	out_path.parent.mkdir(parents=True, exist_ok=True)
	save_image(images, out_path, nrow=nrow)
	return out_path


if __name__ == "__main__":
	model, cfg, device = load_for_inference()
	checkpoint = resolve(load_test_config().checkpoint_path)
	out_dir = analysis_dir(checkpoint)
	print(f"loaded AE from {checkpoint} on {device}")
	if cfg.model.latent_dim != 2:
		raise SystemExit(f"these plots need latent_dim=2, the checkpoint has {cfg.model.latent_dim}")

	data_dir = resolve(cfg.data.data_dir)
	train = encode_dataset(model, build_dataset(data_dir, train=True), device, keep_images=False)
	test = encode_dataset(model, build_dataset(data_dir, train=False), device)
	print(f"encoded {len(train['codes'])} training and {len(test['codes'])} test images")

	n = GRID["n"]
	saved = [
		plots.save_scatter(test, out_dir / "latent_scatter.png"),
		plots.save_grid(model, device, out_dir / f"latent_grid_{n}x{n}.png", **GRID),
		plots.save_grid(model, device, out_dir / f"latent_grid_{n}x{n}_with_data.png", **GRID, data=test),
		plots.save_interpolation(model, test, device, out_dir / "interpolation.png", **INTERPOLATION),
		*latent_stats.analyze(train, test, out_dir, checkpoint)["paths"],
		*gaussian_fit.fit_and_plot(model, train, test, device, out_dir, RESULTS_DIR, checkpoint)["paths"],
	]
	for path in saved:
		print(f"saved {path}")
