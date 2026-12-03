"""Train and evaluate FREY_CNN (plain autoencoder or VAE, chosen by cfg.variational).

HOW TO START TRAINING
---------------------
There are no command-line flags. Everything is set in config.json (next to
this file). Edit it, then run:

    cd train/FREY_CNN
    python train.py

Examples (run from train/FREY_CNN):

    # plain autoencoder, default config
    python train.py

    # VAE: set "variational": true in config.json first, then
    python train.py

    # watch progress in TensorBoard (second terminal, while training runs
    # or after it finished; pick the run folder you want)
    tensorboard --logdir outputs/ae_<timestamp>/tensorboard
    # or compare all runs at once:
    tensorboard --logdir outputs

    # continue an interrupted run: set "output.resume_from" in config.json to
    #   "outputs/ae_<timestamp>/checkpoints/last.pt"
    # then run
    python train.py

    # use the project venv explicitly (from the repo root)
    /Users/furkan/projects/BLG609E_project/.venv/bin/python train/FREY_CNN/train.py
    # NOTE: relative paths in config.json are resolved next to train.py,
    # so the script works from any working directory.

DATA
----
Frey Face (1965 grayscale frames of one face, 28x20 px) is downloaded on the
first run into <data.data_dir>/frey/ and converted to frey_faces.npy. The train/
test split is random but fixed (seed 0) so it never changes between runs.

Accuracy is binarized pixel accuracy (pixel above/below 0.5 agrees with the
input). For grayscale faces it is a rough reconstruction metric only."""

import logging
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from config import Config, get_config
from dataset import build_dataset
from model import FREY_CNN, loss_function

HERE = Path(__file__).resolve().parent
PIXEL_THRESHOLD = 0.5
logger = logging.getLogger("train")


# --------------------------------------------------------------------------- #
# setup helpers
# --------------------------------------------------------------------------- #

def resolve(path: Path) -> Path:
	"""Relative paths in config.json are relative to this folder, not the cwd."""
	return path if path.is_absolute() else HERE / path


def make_run_dir(cfg: Config, resume_from: Path | None) -> Path:
	if resume_from is not None:
		# .../<run>/checkpoints/last.pt -> .../<run>
		return resume_from.resolve().parent.parent
	mode = "vae" if cfg.variational else "ae"
	stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
	return resolve(cfg.output.output_dir) / f"{mode}_{stamp}"


def setup_logging(log_file: Path, append: bool) -> None:
	logger.setLevel(logging.INFO)
	logger.handlers.clear()
	fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
	console = logging.StreamHandler(sys.stdout)
	console.setFormatter(fmt)
	file = logging.FileHandler(log_file, mode="a" if append else "w", encoding="utf-8")
	file.setFormatter(fmt)
	logger.addHandler(console)
	logger.addHandler(file)


def set_seed(seed: int) -> None:
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)


def pick_device(name: str) -> torch.device:
	if name == "mps" and not torch.backends.mps.is_available():
		logger.warning("mps requested but not available, falling back to cpu")
		name = "cpu"
	if name == "cuda" and not torch.cuda.is_available():
		logger.warning("cuda requested but not available, falling back to cpu")
		name = "cpu"
	return torch.device(name)


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #

@torch.no_grad()
def pixel_accuracy(logits: torch.Tensor, x: torch.Tensor) -> float:
	pred = torch.sigmoid(logits) > PIXEL_THRESHOLD
	target = x.view(x.size(0), -1) > PIXEL_THRESHOLD
	return (pred == target).float().mean().item()


def batch_metrics(model, x, beta: float) -> dict[str, float]:
	logits, mu, logvar = model(x)
	total, recon, kl = loss_function(logits, x, mu, logvar, beta)
	return {
		"loss": total.item(),
		"recon": recon.item(),
		"kl": kl.item(),
		"acc": pixel_accuracy(logits, x),
	}


def weighted_mean(sums: dict[str, float], n: int) -> dict[str, float]:
	return {k: v / n for k, v in sums.items()}


# --------------------------------------------------------------------------- #
# train / evaluate
# --------------------------------------------------------------------------- #

def train_one_epoch(model, loader, optimizer, device, cfg: Config, writer, global_step: int):
	"""Returns (epoch metrics, updated global step)."""
	model.train()
	sums: dict[str, float] = {}
	n = 0
	for x, _ in loader:
		x = x.to(device)
		optimizer.zero_grad()
		logits, mu, logvar = model(x)
		total, recon, kl = loss_function(logits, x, mu, logvar, cfg.training.beta)
		total.backward()
		optimizer.step()
		global_step += 1

		b = x.size(0)
		step_stats = {
			"loss": total.item(),
			"recon": recon.item(),
			"kl": kl.item(),
			"acc": pixel_accuracy(logits, x),
		}
		for k, v in step_stats.items():
			sums[k] = sums.get(k, 0.0) + v * b
		n += b

		if global_step % cfg.output.log_every == 0:
			writer.add_scalar("step/train_loss", step_stats["loss"], global_step)
			writer.add_scalar("step/train_acc", step_stats["acc"], global_step)
			logger.info(
				"step %d | train loss %.4f | train acc %.4f",
				global_step, step_stats["loss"], step_stats["acc"],
			)
	return weighted_mean(sums, n), global_step


@torch.no_grad()
def evaluate(model, loader, device, cfg: Config) -> dict[str, float]:
	model.eval()
	sums: dict[str, float] = {}
	n = 0
	for x, _ in loader:
		x = x.to(device)
		stats = batch_metrics(model, x, cfg.training.beta)
		b = x.size(0)
		for k, v in stats.items():
			sums[k] = sums.get(k, 0.0) + v * b
		n += b
	return weighted_mean(sums, n)


# --------------------------------------------------------------------------- #
# checkpoints
# --------------------------------------------------------------------------- #

def save_checkpoint(path: Path, model, optimizer, cfg: Config, epoch: int,
                    global_step: int, best_test_loss: float) -> None:
	state = {
		"epoch": epoch,
		"global_step": global_step,
		"best_test_loss": best_test_loss,
		"model": model.state_dict(),
		"optimizer": optimizer.state_dict(),
		"config": cfg.model_dump(mode="json"),
	}
	tmp = path.with_suffix(".tmp")  # write-then-rename: never leave a half-written file
	torch.save(state, tmp)
	tmp.replace(path)


def load_checkpoint(path: Path, model, optimizer, device: torch.device) -> dict:
	state = torch.load(path, map_location=device, weights_only=True)
	saved_variational = state["config"]["variational"]
	if saved_variational != model.variational:
		raise ValueError(
			f"{path} was trained with variational={saved_variational}, "
			f"but config.json says variational={model.variational}"
		)
	model.load_state_dict(state["model"])
	optimizer.load_state_dict(state["optimizer"])
	return state


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main() -> None:
	cfg = get_config()
	resume_from = resolve(cfg.output.resume_from) if cfg.output.resume_from else None

	run_dir = make_run_dir(cfg, resume_from)
	(run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
	(run_dir / "tensorboard").mkdir(parents=True, exist_ok=True)
	setup_logging(run_dir / "train.log", append=resume_from is not None)

	config_snapshot = run_dir / "config.json"
	if not config_snapshot.exists():
		config_snapshot.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

	set_seed(cfg.seed)
	device = pick_device(cfg.training.device)
	mode = "VAE" if cfg.variational else "AE"
	logger.info("run dir: %s | mode: %s | device: %s", run_dir, mode, device)

	model = FREY_CNN(cfg).to(device)
	optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.learning_rate)

	start_epoch, global_step, best_test_loss = 0, 0, float("inf")
	if resume_from is not None:
		state = load_checkpoint(resume_from, model, optimizer, device)
		start_epoch = state["epoch"] + 1
		global_step = state["global_step"]
		best_test_loss = state["best_test_loss"]
		logger.info("resumed from %s (epoch %d)", resume_from, start_epoch)

	data_dir = resolve(cfg.data.data_dir)
	train_loader = DataLoader(
		build_dataset(data_dir, cfg.data, train=True),
		batch_size=cfg.training.batch_size, shuffle=True,
		num_workers=cfg.data.num_workers,
	)
	test_loader = DataLoader(
		build_dataset(data_dir, cfg.data, train=False),
		batch_size=cfg.training.batch_size, shuffle=False,
		num_workers=cfg.data.num_workers,
	)

	writer = SummaryWriter(log_dir=str(run_dir / "tensorboard"))
	ckpt_dir = run_dir / "checkpoints"
	try:
		for epoch in range(start_epoch, cfg.training.num_epochs):
			train_m, global_step = train_one_epoch(
				model, train_loader, optimizer, device, cfg, writer, global_step)
			test_m = evaluate(model, test_loader, device, cfg)

			writer.add_scalar("loss/train", train_m["loss"], epoch)
			writer.add_scalar("loss/test", test_m["loss"], epoch)
			writer.add_scalar("acc/train", train_m["acc"], epoch)
			writer.add_scalar("acc/test", test_m["acc"], epoch)
			if cfg.variational:
				writer.add_scalar("kl/train", train_m["kl"], epoch)
				writer.add_scalar("kl/test", test_m["kl"], epoch)

			logger.info(
				"epoch %d/%d | train loss %.4f acc %.4f | test loss %.4f acc %.4f",
				epoch + 1, cfg.training.num_epochs,
				train_m["loss"], train_m["acc"], test_m["loss"], test_m["acc"],
			)

			save_checkpoint(ckpt_dir / "last.pt", model, optimizer, cfg,
			                epoch, global_step, best_test_loss)
			if test_m["loss"] < best_test_loss:
				best_test_loss = test_m["loss"]
				save_checkpoint(ckpt_dir / "best.pt", model, optimizer, cfg,
				                epoch, global_step, best_test_loss)
				logger.info("new best test loss %.4f -> best.pt", best_test_loss)
	finally:
		writer.close()
	logger.info("done. best test loss %.4f", best_test_loss)


if __name__ == "__main__":
	main()
