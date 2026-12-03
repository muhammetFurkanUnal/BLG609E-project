import pickle
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from config import IMAGE_HEIGHT, IMAGE_WIDTH, DataConfig

# Mirror of Sam Roweis' frey_rawface data (the original nyu.edu host blocks scripted downloads).
FREY_URL = "https://raw.githubusercontent.com/y0ast/Variational-Autoencoder/master/freyfaces.pkl"
SPLIT_SEED = 0  # fixed on purpose: the split must be identical for train.py, resume and test.py

# The download is a pickle (a Python 2 numpy array). Pickles can run arbitrary code when
# loaded, so only the three numpy objects an array needs are allowed; anything else is refused.
_ALLOWED_GLOBALS = {
	("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
	("numpy._core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
	("numpy", "ndarray"): np.ndarray,
	("numpy", "dtype"): np.dtype,
}


class _ArrayOnlyUnpickler(pickle.Unpickler):
	def find_class(self, module: str, name: str):
		try:
			return _ALLOWED_GLOBALS[(module, name)]
		except KeyError:
			raise pickle.UnpicklingError(f"refusing to load {module}.{name} from the Frey Face pickle")


class FreyDataset(Dataset):
	"""Grayscale frames in [0, 1], shape (1, 28, 20).

	The second item is the frame's index in the original recording (roughly time order).
	Training ignores it; test.py uses it to colour plots.
	"""

	def __init__(self, images: torch.Tensor, frame_indices: torch.Tensor):  # (N, 1, H, W), (N,)
		self.images = images
		self.frame_indices = frame_indices

	def __len__(self) -> int:
		return len(self.images)

	def __getitem__(self, index: int):
		return self.images[index], int(self.frame_indices[index])


def _download(url: str, target: Path) -> None:
	target.parent.mkdir(parents=True, exist_ok=True)
	tmp = target.with_suffix(".part")  # download-then-rename: no half-written file is kept
	urllib.request.urlretrieve(url, tmp)
	tmp.replace(target)


def _load_frames(data_dir: Path) -> np.ndarray:
	"""All frames as float32 (N, H*W) in [0, 1]. Downloads and converts once, then reads the .npy."""
	frey_dir = data_dir / "frey"
	npy = frey_dir / "frey_faces.npy"
	if npy.is_file():
		return np.load(npy, allow_pickle=False)

	pkl = frey_dir / "freyfaces.pkl"
	if not pkl.is_file():
		_download(FREY_URL, pkl)
	with open(pkl, "rb") as f:
		frames = _ArrayOnlyUnpickler(f, encoding="latin1").load()

	frames = np.asarray(frames, dtype=np.float32)
	if frames.ndim != 2 or frames.shape[1] != IMAGE_HEIGHT * IMAGE_WIDTH:
		raise ValueError(f"unexpected Frey Face shape {frames.shape}, expected (N, {IMAGE_HEIGHT * IMAGE_WIDTH})")
	if frames.min() < 0 or frames.max() > 1:
		raise ValueError(f"Frey Face values outside [0, 1]: [{frames.min()}, {frames.max()}]")
	np.save(npy, frames)
	return frames


def build_dataset(data_dir: Path, data_cfg: DataConfig, train: bool) -> FreyDataset:
	"""Random but fixed train/test split of the 1965 Frey Face frames."""
	frames = _load_frames(data_dir)
	images = torch.from_numpy(frames).view(-1, 1, IMAGE_HEIGHT, IMAGE_WIDTH)

	order = torch.randperm(len(images), generator=torch.Generator().manual_seed(SPLIT_SEED))
	n_test = max(1, round(len(images) * data_cfg.test_fraction))
	indices = order[n_test:] if train else order[:n_test]
	return FreyDataset(images[indices], indices)
