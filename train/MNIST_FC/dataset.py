from pathlib import Path

from torchvision import datasets, transforms


def build_dataset(data_dir: Path, train: bool) -> datasets.MNIST:
	"""MNIST in [0, 1] floats. Downloads into data_dir/MNIST on first use."""
	return datasets.MNIST(
		root=data_dir,
		train=train,
		transform=transforms.ToTensor(),
		download=True,
	)
