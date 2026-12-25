"""Test and analyse a trained MNIST / Fashion-MNIST variational autoencoder (VAE).

    python test.py                                           # checkpoint of test_config.json
    python test.py --checkpoint outputs/<run>/checkpoints/best.pt

From other code (run_sweep.py calls this after the hole analysis of every run):

    from test import run_visual_analysis
    paths = run_visual_analysis(Path("outputs/<run>/checkpoints/best.pt"))

The results are written next to the run they belong to, one folder per checkpoint:

    outputs/<run>/analysis/<best|last>/
        latent_scatter.png                  d = 2: the encoded test images (means mu), coloured by class, and the prior
        latent_grid_<n>x<n>.png             d = 2: decoded latent grid, red lines on the image borders
        latent_grid_<n>x<n>_with_data.png   d = 2: the same grid with the encoded test images on top
        latent_scatter_3d.html              d = 3: interactive 3D scatter (open in a browser)
        latent_pca.png                      d > 2: the codes on their first two principal components
        interpolation.png                   original A | decoded path from A to B | original B
        prior_samples.png                   64 decoded samples from the prior p(z) of the model
        pseudo_inputs.png                   VampPrior only: the learned pseudo-inputs and their decodings
        latent_statistics.md / .csv / _hist.png    how the latent codes are distributed (histograms: first 6 dims)
        latent_gaussian_fit.png             d = 2: a Gaussian fitted to the training codes, with its ellipses
        latent_gaussian_samples.png         64 decoded samples from that Gaussian
        vae_gauss_fit.pt                    its mean and covariance (python test.py: in results/ instead)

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
from model import IMAGE_SIZE, MNIST_VAE

HERE = Path(__file__).resolve().parent

# --- analysis settings (edit here) -------------------------------------------------------
# Latent grid: n x n images covering [-w, w] on both axes, a red line every `step` latent units.
# w is chosen per model (plots.plot_half_width): at least 3, and wide enough for 99.5% of the test
# codes, since priors other than N(0, I) (a mixture, heavy tails) can spread the codes further.
GRID = dict(n=60, step=1.0)  # with w = 3: images of 0.1 latent units, a red line every 10 images
INTERPOLATION = dict(num_pairs=20, steps=10, seed=0)  # rows of the figure (at most 45), images per path, which pairs
RESULTS_DIR = HERE / "results"  # mean and covariance of the Gaussian fit


def resolve(path: Path) -> Path:
	return path if path.is_absolute() else HERE / path


def pick_device(name: str) -> torch.device:
	available = {"mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available(), "cpu": True}
	return torch.device(name if available[name] else "cpu")


def load_for_inference(checkpoint_path: Path | None = None, device_name: str | None = None
                       ) -> tuple[MNIST_VAE, Config, torch.device]:
	"""Load a checkpoint (default: the one of test_config.json). Returns (model in eval mode, its
	training config, device).

	The model is rebuilt from the config stored in the checkpoint, so it always matches the weights.
	"""
	test_cfg = load_test_config()
	device = pick_device(device_name or test_cfg.device)

	checkpoint_path = resolve(Path(checkpoint_path) if checkpoint_path else test_cfg.checkpoint_path)
	if not checkpoint_path.is_file():
		raise FileNotFoundError(
			f"checkpoint not found: {checkpoint_path}\n"
			f"set checkpoint_path in test_config.json (or --checkpoint) to an existing .pt file"
		)
	state = torch.load(checkpoint_path, map_location=device, weights_only=True)
	cfg = Config.model_validate(state["config"])

	model = MNIST_VAE(cfg)
	model.load_state_dict(state["model"])
	return model.to(device).eval(), cfg, device


def analysis_dir(checkpoint_path: Path) -> Path:
	"""outputs/<run>/checkpoints/best.pt -> outputs/<run>/analysis/best/"""
	run_dir = checkpoint_path.parent
	if run_dir.name == "checkpoints":
		run_dir = run_dir.parent
	return run_dir / "analysis" / checkpoint_path.stem


@torch.no_grad()
def encode_dataset(model: MNIST_VAE, dataset: Dataset, device: torch.device, keep_images: bool = True) -> dict:
	"""Encode every image of a dataset.

	Returns "codes" (the means mu, shape (N, latent_dim)), "logvar" (N, latent_dim), "labels" (N,) and
	"images" (N, 1, 28, 28). The images are left out (None) with keep_images=False, which saves
	memory for the 60000 training images.
	"""
	codes, logvars, labels, images = [], [], [], []
	for x, y in DataLoader(dataset, batch_size=1000):
		mu, logvar = model.encoder(x.to(device))
		codes.append(mu.cpu())
		logvars.append(logvar.cpu())
		labels.append(y)
		if keep_images:
			images.append(x)
	return {
		"codes": torch.cat(codes),
		"logvar": torch.cat(logvars),
		"labels": torch.cat(labels),
		"images": torch.cat(images) if keep_images else None,
	}


@torch.no_grad()
def decode_to_file(model: MNIST_VAE, z, out_path: Path, device: torch.device, nrow: int = 8) -> Path:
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


def run_visual_analysis(checkpoint: Path, results_dir: Path | None = None, device_name: str = "cpu") -> list[Path]:
	"""All figures and statistics of one checkpoint, for any latent dimension (see the list at the top).

	results_dir: where vae_gauss_fit.pt goes (default: the analysis folder of the checkpoint).
	Returns the paths of the written files.
	"""
	model, cfg, device = load_for_inference(checkpoint, device_name)
	checkpoint = resolve(Path(checkpoint)).resolve()
	out_dir = analysis_dir(checkpoint)
	dims = cfg.model.latent_dim
	plots.set_class_names(cfg.data.dataset)
	print(f"loaded VAE from {checkpoint} on {device} | dataset {cfg.data.dataset} | latent_dim {dims}")

	data_dir = resolve(cfg.data.data_dir)
	train = encode_dataset(model, build_dataset(data_dir, train=True, dataset=cfg.data.dataset), device, keep_images=False)
	test = encode_dataset(model, build_dataset(data_dir, train=False, dataset=cfg.data.dataset), device)
	print(f"encoded {len(train['codes'])} training and {len(test['codes'])} test images")

	saved = []
	if dims == 2:
		n, half = GRID["n"], plots.plot_half_width(test["codes"])
		grid = dict(GRID, low=-half, high=half)
		saved += [
			plots.save_scatter(test, out_dir / "latent_scatter.png", prior=model.prior),
			plots.save_grid(model, device, out_dir / f"latent_grid_{n}x{n}.png", **grid),
			plots.save_grid(model, device, out_dir / f"latent_grid_{n}x{n}_with_data.png", **grid, data=test),
		]
	if dims == 3:
		saved.append(plots.save_scatter_3d(test, out_dir / "latent_scatter_3d.html", model=model))
	if dims > 2:
		saved.append(plots.save_pca_scatter(test, out_dir / "latent_pca.png", prior=model.prior))
	if model.prior.name == "vamp":
		saved.append(plots.save_pseudo_inputs(model, out_dir / "pseudo_inputs.png"))
	saved += [
		plots.save_interpolation(model, test, device, out_dir / "interpolation.png", **INTERPOLATION),
		plots.save_prior_samples(model, dims, device, out_dir / "prior_samples.png"),
		*latent_stats.analyze(train, test, out_dir, checkpoint)["paths"],
		*gaussian_fit.fit_and_plot(model, train, test, device, out_dir, results_dir or out_dir, checkpoint)["paths"],
	]
	for path in saved:
		print(f"saved {path}")
	return saved


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description="Figures and statistics of a trained VAE.")
	parser.add_argument("--checkpoint", type=Path, default=None,
	                    help="checkpoint to analyse (default: checkpoint_path of test_config.json)")
	args = parser.parse_args()
	run_visual_analysis(args.checkpoint or resolve(load_test_config().checkpoint_path), results_dir=RESULTS_DIR,
	                    device_name=load_test_config().device)
