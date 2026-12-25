"""Train the MNIST / Fashion-MNIST variational autoencoder (VAE).

    cd train/MNIST_VAE
    python train.py                 # one run with the settings of config.json

From other code (e.g. run_sweep.py, which trains a whole grid of configurations):

    from config import get_config, with_overrides
    from train import train
    result = train(with_overrides(get_config(), {"model.latent_dim": 16, "seed": 2}), run_dir=...)

All settings are in config.json (next to this file). Relative paths in it are resolved next to
this file, so the script also works from another directory. Every run gets its own folder:

    outputs/vae_<prior>_<dataset>_<latent_dim>d_<time>/   (or the run_dir given to train())
        config.json     the settings of this run
        train.log       the console log
        checkpoints/    last.pt (after every epoch, used to resume) and best.pt (lowest test loss)
        tensorboard/    view with:  tensorboard --logdir outputs

To continue an interrupted run, set "output.resume_from" in config.json to its
checkpoints/last.pt and run again. train(cfg, run_dir) does this by itself: if run_dir already
holds checkpoints/last.pt, the run continues from there.

The logged loss is the negative ELBO per image (reconstruction + KL, see model.py), always with
the full KL term: during the KL warm-up the optimizer minimises reconstruction + beta * KL, but
the logged loss and the choice of best.pt use beta = 1, so they are comparable across epochs.

Accuracy is binarized pixel accuracy: a pixel is correct when the reconstruction and the input
are on the same side of 0.5. It measures the reconstruction, not digit recognition.
"""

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
from model import MNIST_VAE

HERE = Path(__file__).resolve().parent
logger = logging.getLogger("train")


def resolve(path: Path) -> Path:
	"""Relative paths in config.json are relative to this folder, not to the working directory."""
	return path if path.is_absolute() else HERE / path


def setup_logging(log_file: Path, append: bool) -> None:
	"""Log to the console and to a file."""
	logger.setLevel(logging.INFO)
	for handler in logger.handlers:  # the log file of a previous run in the same process
		handler.close()
	logger.handlers.clear()
	formatter = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
	for handler in (
		logging.StreamHandler(sys.stdout),
		logging.FileHandler(log_file, mode="a" if append else "w", encoding="utf-8"),
	):
		handler.setFormatter(formatter)
		logger.addHandler(handler)


def pick_device(name: str) -> torch.device:
	"""The requested device, or the cpu if it is not available."""
	available = {
		"mps": torch.backends.mps.is_available(),
		"cuda": torch.cuda.is_available(),
		"cpu": True,
	}
	if not available[name]:
		logger.warning("%s requested but not available, using cpu", name)
		name = "cpu"
	return torch.device(name)


def pixel_accuracy(logits: torch.Tensor, x: torch.Tensor) -> float:
	predicted = torch.sigmoid(logits) > 0.5
	target = x.flatten(1) > 0.5
	return (predicted == target).float().mean().item()


def kl_weight(cfg: Config, epoch: int, step: int, steps_per_epoch: int) -> float:
	"""beta of the linear KL warm-up: 0 -> 1 over the first cfg.training.kl_warmup_epochs epochs (step by step).

	It only depends on the position in the training, so a resumed run continues the same schedule.
	"""
	warmup = cfg.training.kl_warmup_epochs
	if warmup <= 0:
		return 1.0
	return min(1.0, (epoch * steps_per_epoch + step) / (warmup * steps_per_epoch))


def run_epoch(model, loader, device, cfg: Config, epoch: int, optimizer=None) -> dict[str, float]:
	"""One pass over the data. Trains if an optimizer is given, otherwise only evaluates.

	Returns per image: "loss" (the negative ELBO, beta = 1, also during the warm-up), "reconstruction",
	"kl", "acc" (pixel accuracy) and "beta" (the mean KL weight of the epoch, 1 when evaluating).
	"""
	training = optimizer is not None
	model.train(training)
	sums = {"loss": 0.0, "reconstruction": 0.0, "kl": 0.0, "acc": 0.0, "beta": 0.0}
	count = 0
	with torch.set_grad_enabled(training):
		for step, (x, _) in enumerate(loader):
			x = x.to(device)
			beta = kl_weight(cfg, epoch, step, len(loader)) if training else 1.0
			out = model.loss(x, beta=beta, kl_samples=cfg.training.kl_samples)
			if training:
				optimizer.zero_grad()
				out["objective"].backward()
				if cfg.training.grad_clip_norm is not None:
					torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm)
				optimizer.step()
			for key in ("loss", "reconstruction", "kl"):
				sums[key] += out[key].item() * len(x)
			sums["acc"] += pixel_accuracy(out["logits"], x) * len(x)
			sums["beta"] += beta * len(x)
			count += len(x)
	return {key: total / count for key, total in sums.items()}


def save_checkpoint(path: Path, model, optimizer, cfg: Config, epoch: int, best_test_loss: float) -> None:
	state = {
		"epoch": epoch,
		"best_test_loss": best_test_loss,
		"model": model.state_dict(),
		"optimizer": optimizer.state_dict(),
		"config": cfg.model_dump(mode="json"),  # test.py rebuilds the model from this
	}
	tmp = path.with_suffix(".tmp")  # write first, then rename: never leave a half-written file
	torch.save(state, tmp)
	tmp.replace(path)


def train(cfg: Config, run_dir: Path | None = None) -> dict:
	"""Train one model with the settings of cfg.

	run_dir: the folder of this run. None: a new folder inside cfg.output.output_dir, or the folder of
	cfg.output.resume_from. If run_dir already holds checkpoints/last.pt, the run continues from it,
	so calling train() again with the same run_dir finishes an interrupted run (and does nothing more
	for a finished one).

	Returns {"run_dir": Path, "best_test_loss": float, "epochs": int (epochs completed)}.
	"""
	resume_from = resolve(cfg.output.resume_from) if cfg.output.resume_from else None
	if run_dir is not None:
		run_dir = Path(run_dir)
		if resume_from is None and (run_dir / "checkpoints" / "last.pt").is_file():
			resume_from = run_dir / "checkpoints" / "last.pt"
	elif resume_from:
		run_dir = resume_from.resolve().parent.parent  # .../<run>/checkpoints/last.pt -> .../<run>
	else:
		run_dir = resolve(cfg.output.output_dir) / (
			f"vae_{cfg.model.prior.type}_{cfg.data.dataset}_{cfg.model.latent_dim}d_{datetime.now():%Y%m%d-%H%M%S}")
	checkpoint_dir = run_dir / "checkpoints"
	checkpoint_dir.mkdir(parents=True, exist_ok=True)
	setup_logging(run_dir / "train.log", append=resume_from is not None)
	if not (run_dir / "config.json").exists():
		(run_dir / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

	random.seed(cfg.seed)
	np.random.seed(cfg.seed)
	torch.manual_seed(cfg.seed)
	device = pick_device(cfg.training.device)
	logger.info("run dir: %s | device: %s | dataset: %s | latent_dim: %d | seed: %d",
	            run_dir, device, cfg.data.dataset, cfg.model.latent_dim, cfg.seed)

	data_dir = resolve(cfg.data.data_dir)
	train_set = build_dataset(data_dir, train=True, dataset=cfg.data.dataset)
	test_set = build_dataset(data_dir, train=False, dataset=cfg.data.dataset)

	model = MNIST_VAE(cfg)
	if cfg.model.prior.type == "vamp" and cfg.model.prior.init == "train_images":
		images = train_set.data.unsqueeze(1).float() / 255  # all training images, (N, 1, 28, 28) in [0, 1]
		model.prior.initialize(images)
	model.to(device)
	optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.learning_rate)
	logger.info("prior: %s | likelihood: %s | KL warm-up: %g epochs | KL samples: %d | grad clip: %s",
	            cfg.model.prior.model_dump(), cfg.model.likelihood, cfg.training.kl_warmup_epochs,
	            cfg.training.kl_samples, cfg.training.grad_clip_norm)

	start_epoch, best_test_loss = 0, float("inf")
	if resume_from:
		state = torch.load(resume_from, map_location=device, weights_only=True)
		model.load_state_dict(state["model"])
		optimizer.load_state_dict(state["optimizer"])
		start_epoch, best_test_loss = state["epoch"] + 1, state["best_test_loss"]
		logger.info("resumed from %s (next epoch: %d)", resume_from, start_epoch + 1)

	train_loader = DataLoader(train_set, batch_size=cfg.training.batch_size, shuffle=True,
	                          num_workers=cfg.data.num_workers)
	test_loader = DataLoader(test_set, batch_size=cfg.training.batch_size, shuffle=False,
	                         num_workers=cfg.data.num_workers)

	writer = SummaryWriter(log_dir=str(run_dir / "tensorboard"))
	try:
		for epoch in range(start_epoch, cfg.training.num_epochs):
			train_metrics = run_epoch(model, train_loader, device, cfg, epoch, optimizer)
			test_metrics = run_epoch(model, test_loader, device, cfg, epoch)

			for split, metrics in (("train", train_metrics), ("test", test_metrics)):
				for key in ("loss", "reconstruction", "kl", "acc"):
					writer.add_scalar(f"{key}/{split}", metrics[key], epoch)
			writer.add_scalar("beta", train_metrics["beta"], epoch)
			extra = ""
			if cfg.model.likelihood == "gaussian":
				sigma_x = model.log_sigma_x().exp().item()
				writer.add_scalar("sigma_x", sigma_x, epoch)
				extra += f" | sigma_x {sigma_x:.4f}"
			if model.prior.describe():
				extra += f" | {model.prior.describe()}"
			logger.info(
				"epoch %d/%d | beta %.2f | train loss %.4f kl %.4f acc %.4f | test loss %.4f kl %.4f acc %.4f%s",
				epoch + 1, cfg.training.num_epochs, train_metrics["beta"],
				train_metrics["loss"], train_metrics["kl"], train_metrics["acc"],
				test_metrics["loss"], test_metrics["kl"], test_metrics["acc"], extra,
			)

			is_best = test_metrics["loss"] < best_test_loss
			if is_best:
				best_test_loss = test_metrics["loss"]
			save_checkpoint(checkpoint_dir / "last.pt", model, optimizer, cfg, epoch, best_test_loss)
			if is_best:
				save_checkpoint(checkpoint_dir / "best.pt", model, optimizer, cfg, epoch, best_test_loss)
				logger.info("new best test loss %.4f -> best.pt", best_test_loss)
	finally:
		writer.close()
	logger.info("done. best test loss %.4f", best_test_loss)
	return {"run_dir": run_dir, "best_test_loss": best_test_loss,
	        "epochs": max(start_epoch, cfg.training.num_epochs)}


def main() -> None:
	train(get_config())


if __name__ == "__main__":
	main()
