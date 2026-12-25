"""Train the evaluation classifiers (one per dataset of config.json).

    cd train/CLASSIFIER
    python train.py

The 60,000 training images are split once, at random, into a training and a validation part:

    training part     fits the weights
    validation part   chooses the epoch (lowest loss), fits the temperature, sets the thresholds
    test images       used once, after everything above is fixed, for the numbers in metrics.json

Output, one folder per dataset (a new run overwrites it):

    outputs/<dataset>/
        best.pt         weights + temperature + thresholds, read by classifier.load_classifier
        metrics.json    accuracy, NLL, calibration error, confidence of the test images, settings
        train.log       the console log
        test.png        confusion matrix and reliability diagram of the test images

Thresholds for "cannot assign to any class with confidence":
    real_p01   1st percentile of the confidence of the validation images. The same rule as tau of the
               density-based hole rate: about 1% of real images fall below it, by construction.
    fixed_0.5 / fixed_0.9   the same value for both datasets, to check the sensitivity to this choice.
metrics.json lists how many real test images each threshold rejects: the floor of the hole rate.
"""

import json
import logging
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNG files only, no GUI window
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torchvision import datasets

from classifier import NUM_CLASSES, Classifier
from config import Config, load_config

HERE = Path(__file__).resolve().parent
DATASETS = {"mnist": datasets.MNIST, "fashion_mnist": datasets.FashionMNIST}
MAX_SHIFT = 2 / 14  # 2 pixels, in the [-1, 1] coordinates of affine_grid
MAX_ROTATION = 10 * torch.pi / 180
MAX_SCALE = 0.1
CALIBRATION_BINS = 15
logger = logging.getLogger("classifier")


def resolve(path: Path) -> Path:
	"""Relative paths in config.json are relative to this folder, not to the working directory."""
	return path if path.is_absolute() else HERE / path


def setup_logging(log_file: Path) -> None:
	logger.setLevel(logging.INFO)
	for handler in logger.handlers:
		handler.close()
	logger.handlers.clear()
	for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, mode="w", encoding="utf-8")):
		handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S"))
		logger.addHandler(handler)


def pick_device(name: str) -> torch.device:
	available = {"mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available(), "cpu": True}
	if not available[name]:
		logger.warning("%s requested but not available, using cpu", name)
	return torch.device(name if available[name] else "cpu")


def load_split(dataset: str, data_dir: Path, train: bool, device) -> tuple[torch.Tensor, torch.Tensor]:
	"""All images (N, 1, 28, 28) in [0, 1] and labels, on the device (they fit in memory)."""
	data = DATASETS[dataset](root=data_dir, train=train, download=True)
	return (data.data.unsqueeze(1).float() / 255).to(device), data.targets.to(device)


def augment(x: torch.Tensor, flip: bool) -> torch.Tensor:
	"""A small random rotation, scaling and shift per image; flip: also mirror half of the images."""
	n = len(x)
	uniform = lambda: 2 * torch.rand(n, device=x.device) - 1  # U(-1, 1)
	angle, scale = uniform() * MAX_ROTATION, 1 + uniform() * MAX_SCALE
	cos, sin = scale * torch.cos(angle), scale * torch.sin(angle)
	mirror = torch.where(uniform() < 0, -1.0, 1.0) if flip else torch.ones(n, device=x.device)
	theta = torch.stack([
		torch.stack([cos * mirror, -sin, uniform() * MAX_SHIFT], dim=1),
		torch.stack([sin * mirror, cos, uniform() * MAX_SHIFT], dim=1),
	], dim=1)
	return F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), align_corners=False)


@torch.no_grad()
def predict_logits(model: Classifier, x: torch.Tensor, batch_size: int = 1000) -> torch.Tensor:
	model.eval()
	return torch.cat([model(batch).cpu() for batch in x.split(batch_size)])


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
	"""The T > 0 that minimises the cross-entropy of softmax(logits / T)."""
	logits = logits.double()
	log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
	optimizer = torch.optim.LBFGS([log_t], max_iter=100, line_search_fn="strong_wolfe")

	def closure():
		optimizer.zero_grad()
		loss = F.cross_entropy(logits / log_t.exp(), y)
		loss.backward()
		return loss

	optimizer.step(closure)
	return log_t.exp().item()


def reliability(confidence: torch.Tensor, correct: torch.Tensor) -> list[dict]:
	"""Mean confidence and accuracy in equal-width confidence bins (empty bins are left out)."""
	index = (confidence * CALIBRATION_BINS).long().clamp(max=CALIBRATION_BINS - 1)
	rows = []
	for b in range(CALIBRATION_BINS):
		inside = index == b
		if inside.any():
			rows.append({"count": int(inside.sum()), "confidence": confidence[inside].mean().item(),
			             "accuracy": correct[inside].float().mean().item()})
	return rows


def evaluate(logits: torch.Tensor, y: torch.Tensor, temperature: float, thresholds: dict) -> dict:
	probabilities = torch.softmax(logits / temperature, dim=1)
	confidence, predicted = probabilities.max(dim=1)
	correct = predicted == y
	bins = reliability(confidence, correct)
	raw_confidence = torch.softmax(logits, dim=1).max(dim=1).values
	ece = lambda rows: sum(r["count"] * abs(r["confidence"] - r["accuracy"]) for r in rows) / len(y)
	confusion = torch.bincount(y * NUM_CLASSES + predicted, minlength=NUM_CLASSES ** 2).view(NUM_CLASSES, -1)
	return {
		"accuracy": correct.float().mean().item(),
		"nll": F.cross_entropy(logits / temperature, y).item(),
		"ece": ece(bins),
		"ece_before_temperature": ece(reliability(raw_confidence, correct)),
		"per_class_accuracy": (confusion.diag() / confusion.sum(1)).tolist(),
		"mean_confidence": confidence.mean().item(),
		"rejected_real_images": {name: (confidence < t).float().mean().item() for name, t in thresholds.items()},
		"reliability": bins,
		"confusion": confusion.tolist(),
	}


def plot_test(metrics: dict, classes: list[str], title: str, path: Path) -> None:
	fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
	confusion = torch.tensor(metrics["confusion"])
	left.imshow(confusion.float().sqrt(), cmap="Blues")  # square root: makes the rare errors visible
	for i in range(NUM_CLASSES):
		for j in range(NUM_CLASSES):
			if confusion[i, j]:
				left.text(j, i, int(confusion[i, j]), ha="center", va="center", fontsize=8,
				          color="white" if confusion[i, j] > 400 else "black")
	left.set_xticks(range(NUM_CLASSES), classes, rotation=45, ha="right")
	left.set_yticks(range(NUM_CLASSES), classes)
	left.set(xlabel="predicted class", ylabel="true class", title=f"{title}: test accuracy {metrics['accuracy']:.2%}")
	bins = metrics["reliability"]
	right.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1, label="perfect calibration")
	right.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], marker="o", label="test images")
	for b in bins:
		right.annotate(str(b["count"]), (b["confidence"], b["accuracy"]), xytext=(6, -10),
		               textcoords="offset points", fontsize=8)
	right.set(xlabel="mean confidence of the bin", ylabel="accuracy of the bin", xlim=(0, 1.05), ylim=(0, 1.05),
	          title=f"calibration error (ECE) {metrics['ece']:.4f}; numbers: images per bin")
	right.legend(loc="upper left")
	fig.savefig(path, dpi=150)
	plt.close(fig)


def train(cfg: Config, dataset: str) -> dict:
	"""Train, calibrate and test the classifier of one dataset. Returns the content of metrics.json."""
	run_dir = resolve(cfg.output_dir) / dataset
	run_dir.mkdir(parents=True, exist_ok=True)
	setup_logging(run_dir / "train.log")
	torch.manual_seed(cfg.seed)
	device = pick_device(cfg.training.device)

	images, labels = load_split(dataset, resolve(cfg.data_dir), True, device)
	order = torch.randperm(len(images), generator=torch.Generator().manual_seed(cfg.seed)).to(device)
	val, fit = order[:cfg.training.val_size], order[cfg.training.val_size:]
	x_val, y_val, x_fit, y_fit = images[val], labels[val].cpu(), images[fit], labels[fit]

	model = Classifier(**cfg.model.model_dump()).to(device)
	logger.info("%s | device %s | %d training, %d validation images | %d parameters", dataset, device,
	            len(x_fit), len(x_val), sum(p.numel() for p in model.parameters()))
	optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training.learning_rate,
	                              weight_decay=cfg.training.weight_decay)
	steps_per_epoch = len(x_fit) // cfg.training.batch_size  # the last, incomplete batch is dropped
	scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.training.num_epochs * steps_per_epoch)

	best = {"loss": float("inf")}
	for epoch in range(1, cfg.training.num_epochs + 1):
		start = time.time()
		model.train()
		total = torch.zeros((), device=device)
		batches = torch.randperm(len(x_fit), device=device)[:steps_per_epoch * cfg.training.batch_size]
		for index in batches.view(steps_per_epoch, -1):
			x = x_fit[index]
			if cfg.training.augment:
				x = augment(x, flip=dataset == "fashion_mnist")
			loss = F.cross_entropy(model(x), y_fit[index])
			optimizer.zero_grad()
			loss.backward()
			optimizer.step()
			scheduler.step()
			total += loss.detach()
		logits = predict_logits(model, x_val)
		val_loss = F.cross_entropy(logits, y_val).item()
		val_accuracy = (logits.argmax(1) == y_val).float().mean().item()
		logger.info("epoch %2d/%d | train loss %.4f | val loss %.4f acc %.4f | %.1fs", epoch,
		            cfg.training.num_epochs, total.item() / steps_per_epoch, val_loss, val_accuracy, time.time() - start)
		if val_loss < best["loss"]:
			best = {"loss": val_loss, "epoch": epoch, "logits": logits,
			        "model": {k: v.detach().clone() for k, v in model.state_dict().items()}}

	model.load_state_dict(best["model"])
	temperature = fit_temperature(best["logits"], y_val)
	model.temperature.fill_(temperature)
	val_confidence = torch.softmax(best["logits"] / temperature, dim=1).max(dim=1).values
	thresholds = {"real_p01": val_confidence.quantile(0.01).item(), "fixed_0.5": 0.5, "fixed_0.9": 0.9}

	state = {"dataset": dataset, "epoch": best["epoch"], "thresholds": thresholds,
	         "config": cfg.model_dump(mode="json"), "model": model.state_dict()}
	tmp = run_dir / "best.tmp"  # write first, then rename: never leave a half-written file
	torch.save(state, tmp)
	tmp.replace(run_dir / "best.pt")

	x_test, y_test = load_split(dataset, resolve(cfg.data_dir), False, device)
	test = evaluate(predict_logits(model, x_test), y_test.cpu(), temperature, thresholds)
	metrics = {"dataset": dataset, "epoch": best["epoch"], "temperature": temperature, "thresholds": thresholds,
	           "val_loss": best["loss"], "test": test, "config": cfg.model_dump(mode="json")}
	(run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
	plot_test(test, [name.split("/")[0] if dataset == "fashion_mnist" else name.split(" ")[0]
	                 for name in DATASETS[dataset].classes], dataset, run_dir / "test.png")
	logger.info("best epoch %d | temperature %.3f | test acc %.4f nll %.4f | ECE %.4f (before scaling %.4f)",
	            best["epoch"], temperature, test["accuracy"], test["nll"], test["ece"], test["ece_before_temperature"])
	logger.info("thresholds %s | real test images below them %s",
	            {k: round(v, 4) for k, v in thresholds.items()},
	            {k: round(v, 4) for k, v in test["rejected_real_images"].items()})
	return metrics


def main() -> None:
	cfg = load_config()
	for dataset in cfg.datasets:
		train(cfg, dataset)


if __name__ == "__main__":
	main()
