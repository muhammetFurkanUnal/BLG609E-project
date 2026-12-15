from pathlib import Path
from typing import Literal

from torchvision import datasets, transforms

DATASETS = {"mnist": datasets.MNIST, "fashion_mnist": datasets.FashionMNIST}


def build_dataset(data_dir: Path, train: bool, dataset: Literal["mnist", "fashion_mnist"] = "mnist"):
	"""MNIST or Fashion-MNIST as float images in [0, 1], shape (1, 28, 28).

	Downloads into data_dir/MNIST or data_dir/FashionMNIST on first use.
	"""
	return DATASETS[dataset](
		root=data_dir,
		train=train,
		transform=transforms.ToTensor(),
		download=True,
	)
