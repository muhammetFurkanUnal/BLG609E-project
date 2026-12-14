from pathlib import Path

import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms


def build_dataset(data_dir: Path, train: bool, classes: list[int] | None = None) -> datasets.MNIST | Subset:
	"""MNIST as float images in [0, 1], shape (1, 28, 28). Downloads into data_dir/MNIST on first use.

	classes: keep only the images of these digits (e.g. [0, 2, 4, 6, 8]); None keeps all ten.
	The labels stay the original digits, so the colours of the plots match the 10-class folders.
	"""
	dataset = datasets.MNIST(
		root=data_dir,
		train=train,
		transform=transforms.ToTensor(),
		download=True,
	)
	if classes is None:
		return dataset
	keep = torch.isin(dataset.targets, torch.tensor(classes)).nonzero().flatten()
	return Subset(dataset, keep.tolist())
