from pathlib import Path

from torchvision import datasets, transforms


def build_dataset(data_dir: Path, train: bool) -> datasets.MNIST:
	"""MNIST as float images in [0, 1], shape (1, 28, 28). Downloads into data_dir/MNIST on first use."""
	return datasets.MNIST(
		root=data_dir,
		train=train,
		transform=transforms.ToTensor(),
		download=True,
	)
