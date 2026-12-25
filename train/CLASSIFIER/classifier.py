"""The evaluation classifier: a small CNN trained on real images only, separately from every VAE.

The proposal uses it in three places, and each one needs a different output:

    classifier-based hole rate    confidence(x): the fraction of decoded prior samples below a threshold
    interpolation quality (H2)    confidence(x) along latent paths
    Frechet distance              features(x): the penultimate layer, (N, feature_dim)

From the analysis code of a VAE (this file imports nothing from this folder, so the modules
config.py / model.py / ... of the VAE folder are not shadowed; append, do not insert, the path):

    sys.path.append(str(Path(".../train/CLASSIFIER")))
    from classifier import load_classifier
    clf, info = load_classifier("mnist", device)
    confidence, label = clf.confidence(images)       # images (N, 1, 28, 28) or (N, 784) in [0, 1]
    holes = confidence < info["thresholds"]["real_p01"]

Confidence is the largest softmax probability after temperature scaling (Guo et al., 2017): the
temperature is fitted on held-out training images, so that a confidence of 0.9 means about 90%
accuracy ON REAL IMAGES. Nothing guarantees this away from the data: a softmax classifier always has
to choose one of its ten classes and can be confident on an image that shows none of them.

Architecture, with channels c1..c3:
    3 blocks: [Conv 3x3 + BatchNorm + ReLU] x 2 + MaxPool 2     28 -> 14 -> 7 -> 3
    Flatten, Dropout, Linear(c3 * 3 * 3, feature_dim) + ReLU    = features
    Dropout, Linear(feature_dim, 10)                            = logits
Batch normalisation is fine here (unlike in the VAE encoder): in eval mode it uses fixed statistics,
so the output of an image does not depend on its batch. load_classifier returns eval mode.
"""

from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
IMAGE_SIZE = 28
NUM_CLASSES = 10


class Classifier(nn.Module):
	def __init__(self, channels: list[int], feature_dim: int, dropout: float):
		super().__init__()
		layers, previous = [], 1
		for c in channels:
			for c_in in (previous, c):
				layers += [nn.Conv2d(c_in, c, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU()]
			layers.append(nn.MaxPool2d(2))
			previous = c
		self.body = nn.Sequential(
			*layers, nn.Flatten(), nn.Dropout(dropout), nn.Linear(previous * 3 * 3, feature_dim), nn.ReLU())
		self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feature_dim, NUM_CLASSES))
		# not trained: set after training from held-out images, saved with the weights
		self.register_buffer("temperature", torch.ones(()))

	def features(self, x: torch.Tensor) -> torch.Tensor:
		"""images in [0, 1] -> penultimate activations (N, feature_dim)."""
		return self.body(x.reshape(-1, 1, IMAGE_SIZE, IMAGE_SIZE))

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		"""images in [0, 1] -> uncalibrated logits (N, 10), used by the training loss."""
		return self.head(self.features(x))

	def probabilities(self, x: torch.Tensor) -> torch.Tensor:
		"""images in [0, 1] -> calibrated class probabilities (N, 10)."""
		return torch.softmax(self(x) / self.temperature, dim=1)

	def confidence(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
		"""images in [0, 1] -> (largest calibrated probability, predicted class), both (N,)."""
		return self.probabilities(x).max(dim=1)


def load_classifier(dataset: str, device: torch.device | str = "cpu",
                    checkpoint: Path | None = None) -> tuple[Classifier, dict]:
	"""The trained classifier of "mnist" or "fashion_mnist": (model in eval mode without gradients, info).

	Default checkpoint: outputs/<dataset>/best.pt. info holds "dataset", "thresholds" and "epoch".
	Gradients with respect to the input still work; call it under torch.no_grad() for large batches.
	"""
	path = Path(checkpoint) if checkpoint else HERE / "outputs" / dataset / "best.pt"
	if not path.is_file():
		raise FileNotFoundError(f"no classifier at {path}: run python train.py in {HERE}")
	state = torch.load(path, map_location=device, weights_only=True)
	if state["dataset"] != dataset:
		raise ValueError(f"{path} was trained on {state['dataset']}, not on {dataset}")
	model = Classifier(**state["config"]["model"]).to(device)
	model.load_state_dict(state["model"])
	model.eval().requires_grad_(False)
	return model, {key: state[key] for key in ("dataset", "thresholds", "epoch")}
