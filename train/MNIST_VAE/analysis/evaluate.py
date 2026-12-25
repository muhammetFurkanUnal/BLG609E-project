"""All metrics of Table 2 of the proposal and the post-hoc analyses of E3, for the trained VAEs of a sweep.

    cd train/MNIST_VAE
    python analysis/evaluate.py                          # every analysed run of sweep.json that has no metrics yet
    python analysis/evaluate.py --only mnist_d2          # only runs whose name contains the text
    python analysis/evaluate.py --redo                   # also runs that already have metrics
    python analysis/evaluate.py --stability              # E1: stability of the estimators in M and N' instead
    python analysis/evaluate.py --densities              # only fit the smooth densities (cpu; cached, see below)

It needs the hole analysis of holes.py (tau, hole rate and mismatch are read from holes.json, not computed
again) and the classifiers of train/CLASSIFIER. Output per run, in outputs/<sweep>/<run>/analysis/best/:

    metrics.json          every number below
    interpolation.npz     the points on the latent paths: t, both log-densities, confidence, same class or not
    smooth_density.pt     the Gaussian mixture f of the smooth hole criterion

analysis/make_report.py turns the metrics of all runs into the tables and figures of the report.

Two densities decide what a hole is. In both cases a point is a hole when its log-density is below the 1st
percentile of the log-density at the encodings of the (disjoint) test images:

    "exact"    q_N, the exact mixture of the 60,000 training posteriors: equation (6) of the proposal. For d = 16
               its components are so narrow that log q_N is thousands of nats below its peak at the encoding of
               almost every new image: it measures the distance to the nearest training code in units of that
               code's tiny width, not how populated a region is.
    "smooth"   f, a full-covariance Gaussian mixture (SMOOTH_COMPONENTS components) fitted by EM to one
               z ~ q(z|x) per training image: the population aggregate posterior, as in gmm_mismatch.py.

What is measured (z always lives in the latent space of one model):

    model quality    ELBO on all test images; log-likelihood log p(x) with 1,000 importance samples [18].
                     log p(x) = ELBO + gap: the gap (small, low variance) is estimated on LL_IMAGES images and
                     added to the ELBO of all 10,000, which is far cheaper than 10^7 decoder passes.
    structure        k-means with K = 10 on the training means; accuracy (best cluster-label matching) and NMI
                     on the test means. Linear probe: logistic regression, training -> test. Active units:
                     dimensions with Var_x[mu_j(x)] > 0.01 [18].
    generation       10,000 decoded prior samples: classifier-based hole rate (share with a confidence below a
                     threshold) and Frechet distance to the test images in classifier feature space. Decoder
                     blur alone also lowers the confidence, so the same numbers are computed for decoded
                     samples of the test posteriors ("posterior_samples"): the floor of the metric.
    agreement        do the density-based criteria and the classifier flag the same samples?
    memorisation     distance (Euclidean, pixels) from each sample to its nearest training image, and
                     "train_share": with 10,000 training and 10,000 test images as candidates, how often is the
                     nearest one a training image? 0.5 without memorisation; unlike the distance it does not
                     depend on how blurred or how typical the samples are.
    interpolation    straight paths between the means of PAIRS pairs of test images; every interior point is
                     marked as hole / no hole (both criteria) and gets the confidence of its decoded image.
    post-hoc prior   standard-normal models only: a 10-component Gaussian mixture fitted by EM to the training
                     encodings replaces N(0, I) for sampling; all generation metrics are repeated.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]  # the flat modules of the VAE folder
sys.path.append(str(HERE.parent.parent / "CLASSIFIER"))  # classifier.py only; must come last (config.py, train.py)

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import normalized_mutual_info_score
from sklearn.mixture import GaussianMixture

from classifier import load_classifier
from config import get_config
from dataset import build_dataset
from gmm_mismatch import fit_gmm, gmm_log_prob
from holes import load_checkpoint, log_q_hat, sample_prior
from model import LOG_2PI
from priors import ChunkedLogProb
from run_sweep import analysis_paths, analysis_settings, build_runs, load_sweep, resolve

DENSITY_SAMPLES = 20_000  # M of the hole rate (as in holes.py: the same samples, seed 0)
SAMPLES = 10_000  # decoded samples: classifier, Frechet distance, nearest neighbours
LL_IMAGES, LL_SAMPLES = 500, 1000
ELBO_SAMPLES = 5
PAIRS = 2000
STEPS = np.arange(1, 10) / 10  # interior points of a path
POSTHOC_COMPONENTS = 10
SMOOTH_COMPONENTS, SMOOTH_ITERATIONS = 100, 100


# --------------------------------------------------------------------------- #
# data and models
# --------------------------------------------------------------------------- #

def load_images(dataset: str, data_dir: Path) -> dict:
	"""{"train" / "test": (images (N, 1, 28, 28) in [0, 1], labels)} on the cpu."""
	out = {}
	for split in ("train", "test"):
		data = build_dataset(data_dir, train=split == "train", dataset=dataset)
		out[split] = (data.data.unsqueeze(1).float() / 255, data.targets.numpy())
	return out


@torch.no_grad()
def encode(model, images: torch.Tensor, device) -> tuple[torch.Tensor, torch.Tensor]:
	parts = [model.encoder(batch.to(device)) for batch in images.split(5000)]
	return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


@torch.no_grad()
def decode(model, z: torch.Tensor, device) -> torch.Tensor:
	"""Decoded images (N, 784) in [0, 1] on the device."""
	return torch.cat([torch.sigmoid(model.decoder(batch.to(device))) for batch in z.split(5000)])


@torch.no_grad()
def classify(clf, images: torch.Tensor, device) -> tuple[np.ndarray, np.ndarray]:
	"""(confidence (N,), features (N, F)) of images."""
	confidence, features = [], []
	for batch in images.split(2000):
		f = clf.features(batch.to(device))
		confidence.append(torch.softmax(clf.head(f) / clf.temperature, 1).max(1).values.cpu())
		features.append(f.cpu())
	return torch.cat(confidence).numpy(), torch.cat(features).double().numpy()


def sample_posteriors(mu: torch.Tensor, logvar: torch.Tensor, seed: int) -> torch.Tensor:
	"""One z ~ q(z|x) per row, on the cpu (the same numbers on every machine)."""
	eps = torch.randn(mu.shape, generator=torch.Generator().manual_seed(seed))
	return mu.cpu() + eps * torch.exp(0.5 * logvar.cpu())


class AggregatePosterior:
	"""log q_N(z) as in holes.log_q_hat, ten times faster: the squares are expanded into matrix products.

	The expansion loses precision when the codes are far apart and the components narrow (some VampPrior models),
	so it is compared with log_q_hat on a few points, and log_q_hat is used instead when they differ.
	"""

	def __init__(self, mu: torch.Tensor, logvar: torch.Tensor):
		self.mu, self.logvar = mu, logvar
		self.centre = mu.mean(0)
		centred, self.precision = mu - self.centre, torch.exp(-logvar)
		self.linear = centred * self.precision
		self.constant = -0.5 * (centred ** 2 * self.precision + logvar + LOG_2PI).sum(1) - math.log(len(mu))

	@torch.no_grad()
	def __call__(self, z: torch.Tensor) -> np.ndarray:
		z = z.to(self.mu.device)
		check = z[torch.linspace(0, len(z) - 1, min(200, len(z))).long()]
		exact, fast = log_q_hat(check, self.mu, self.logvar), self._fast(check)
		if ((fast - exact).abs() / exact.abs().clamp_min(1)).max() > 0.002:
			return log_q_hat(z, self.mu, self.logvar, max_elements=60_000_000).cpu().numpy()
		return self._fast(z).cpu().numpy()

	def _fast(self, z: torch.Tensor) -> torch.Tensor:
		parts = []
		for batch in (z - self.centre).split(1000):
			parts.append(torch.logsumexp(
				batch @ self.linear.T - 0.5 * batch ** 2 @ self.precision.T + self.constant, dim=1))
		return torch.cat(parts)


def smooth_density(mu_train: torch.Tensor, logvar_train: torch.Tensor, path: Path, checkpoint: Path) -> dict:
	"""The mixture f of the smooth hole criterion, fitted once per checkpoint and then read from path."""
	if path.is_file() and path.stat().st_mtime >= checkpoint.stat().st_mtime:
		return torch.load(path, weights_only=True)
	gmm = fit_gmm(sample_posteriors(mu_train, logvar_train, seed=3), SMOOTH_COMPONENTS, max_iter=SMOOTH_ITERATIONS)
	torch.save(gmm, path)
	return gmm


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #

def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
	"""||mean_a - mean_b||^2 + tr(A + B - 2 (A B)^(1/2)) of two feature sets [19].

	tr (A B)^(1/2) = sum of the square roots of the eigenvalues of A^(1/2) B A^(1/2), which is symmetric: this
	stays exact for singular covariances (some ReLU features are constant on real images).
	"""
	cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
	values, vectors = np.linalg.eigh(cov_a)
	root = (vectors * np.sqrt(values.clip(0))) @ vectors.T
	cross = np.sqrt(np.linalg.eigvalsh(root @ cov_b @ root).clip(0)).sum()
	return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(cov_a) + np.trace(cov_b) - 2 * cross)


def matched_accuracy(clusters: np.ndarray, labels: np.ndarray) -> float:
	"""Accuracy under the one-to-one matching of clusters to labels that maximises it [27]."""
	table = np.zeros((clusters.max() + 1, 10), dtype=int)
	np.add.at(table, (clusters, labels), 1)
	rows, columns = linear_sum_assignment(-table)
	return float(table[rows, columns].sum() / len(labels))


@torch.no_grad()
def nearest(queries: torch.Tensor, images: torch.Tensor, device) -> np.ndarray:
	"""Euclidean distance from every query to its nearest image."""
	reference = images.flatten(1).to(device)
	return torch.cat([torch.cdist(q.flatten(1).to(device), reference).min(1).values.cpu()
	                  for q in queries.split(500)]).numpy()


def memorisation(decoded: torch.Tensor, images: dict, device) -> dict:
	"""Nearest training image, and the balanced train / test comparison (see the module docstring).

	train_share is meaningless for reconstructions of test images (their nearest image is the original).
	"""
	train, test = images["train"][0], images["test"][0]
	subset = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(0))[:len(test)]]
	to_train = nearest(decoded, train, device)
	return {"distance_train": float(to_train.mean()), "distance_train_median": float(np.median(to_train)),
	        "train_share": float((nearest(decoded, subset, device) < nearest(decoded, test, device)).mean())}


def generation(model, clf, thresholds: dict, z: torch.Tensor, real_features: np.ndarray, images: dict | None,
               device) -> tuple[dict, np.ndarray]:
	"""Classifier-based hole rate, Frechet distance and memorisation of the decoded codes z."""
	decoded = decode(model, z, device)
	confidence, features = classify(clf, decoded, device)
	out = {"hole_rate_classifier": {k: float((confidence < t).mean()) for k, t in thresholds.items()},
	       "mean_confidence": float(confidence.mean()), "frechet": frechet_distance(features, real_features)}
	if images is not None:
		out["memorisation"] = memorisation(decoded, images, device)
	return out, confidence


def agreement(log_density: np.ndarray, tau: float, confidence: np.ndarray, threshold: float) -> dict:
	"""Do a density-based and the classifier-based criterion flag the same prior samples?"""
	hole, low = log_density < tau, confidence < threshold
	ranks = rankdata(-log_density)
	n_low = int(low.sum())
	auc = (ranks[low].sum() - n_low * (n_low + 1) / 2) / (n_low * (len(low) - n_low)) if 0 < n_low < len(low) else None
	share = lambda mask: float(low[mask].mean()) if mask.any() else None
	return {"low_confidence_in_holes": share(hole), "low_confidence_outside": share(~hole),
	        "mean_confidence_in_holes": float(confidence[hole].mean()) if hole.any() else None,
	        "mean_confidence_outside": float(confidence[~hole].mean()),
	        "auc_low_density_predicts_low_confidence": None if auc is None else float(auc)}


@torch.no_grad()
def likelihood(model, prior, images: torch.Tensor, mu, logvar, device) -> dict:
	"""ELBO of all test images and importance-sampled log-likelihood (see the module docstring)."""
	generator = torch.Generator(device=device).manual_seed(0)
	log_sigma = model.log_sigma_x()
	flat = images.flatten(1).to(device)

	def log_weights(x, m, lv, samples):  # log p(x|z) + log p(z) - log q(z|x), shape (samples, len(x))
		eps = torch.randn((samples, *m.shape), generator=generator, device=device)
		z = m + eps * torch.exp(0.5 * lv)
		mean = torch.sigmoid(model.decoder(z.flatten(0, 1))).view(samples, len(x), -1)
		log_x = -(0.5 * (x - mean) ** 2 * torch.exp(-2 * log_sigma) + log_sigma + 0.5 * LOG_2PI).sum(-1)
		log_q = -0.5 * (eps ** 2 + lv + LOG_2PI).sum(-1)
		return log_x + prior.log_prob(z) - log_q

	elbo = torch.cat([log_weights(flat[i:i + 1000], mu[i:i + 1000], logvar[i:i + 1000], ELBO_SAMPLES).mean(0)
	                  for i in range(0, len(flat), 1000)])
	chosen = torch.randperm(len(flat), generator=torch.Generator().manual_seed(0))[:LL_IMAGES].to(device)
	gaps = []
	for index in chosen.split(50):
		w = torch.cat([log_weights(flat[index], mu[index], logvar[index], 100) for _ in range(LL_SAMPLES // 100)])
		gaps.append(torch.logsumexp(w, 0) - math.log(len(w)) - w.mean(0))
	gap = torch.cat(gaps)
	return {"elbo": elbo.mean().item(), "iw_gap": gap.mean().item(),
	        "iw_gap_se": (gap.std() / math.sqrt(len(gap))).item(),
	        "log_likelihood": elbo.mean().item() + gap.mean().item(), "sigma_x": log_sigma.exp().item()}


def structure(mu_train: np.ndarray, y_train, mu_test: np.ndarray, y_test) -> dict:
	kmeans = KMeans(10, n_init=10, random_state=0).fit(mu_train)
	clusters = kmeans.predict(mu_test)
	centre, scale = mu_train.mean(0), mu_train.std(0) + 1e-8
	probe = LogisticRegression(max_iter=300).fit((mu_train - centre) / scale, y_train)
	return {"clustering_accuracy": matched_accuracy(clusters, y_test),
	        "nmi": float(normalized_mutual_info_score(y_test, clusters)),
	        "linear_probe": float(probe.score((mu_test - centre) / scale, y_test)),
	        "active_units": int((mu_test.var(0) > 0.01).sum())}


def reverse_mismatch(log_p: torch.Tensor, log_f: np.ndarray) -> dict:
	"""KL(p || f) = E_{z ~ p}[log p(z) - log f(z)], the direction that charges for holes (exploratory, not in the
	proposal). f has Gaussian tails, so a few far samples of a heavy-tailed prior dominate the mean: the median of
	the log-ratio is the robust version."""
	ratio = log_p.double().numpy() - log_f
	return {"mean": float(ratio.mean()), "median": float(np.median(ratio))}


def hole_effect(hole: np.ndarray, confidence: np.ndarray, low: np.ndarray, t: np.ndarray, same: np.ndarray) -> dict:
	"""Confidence of the points of latent paths inside and outside holes; all arrays (pairs, steps)."""
	if not hole.any() or hole.all():
		return {"hole_share": float(hole.mean())}
	# holes are more frequent in the middle of a path and between different classes, where the confidence is lower
	# anyway: compare points with the same t and the same kind of pair, weighted by the number of hole points
	matched, count = 0.0, 0
	for step in STEPS:
		for kind in (False, True):
			cell = (t == step) & (same == kind)
			inside, outside = cell & hole, cell & ~hole
			if inside.sum() and outside.sum():
				matched += inside.sum() * (confidence[inside].mean() - confidence[outside].mean())
				count += int(inside.sum())
	both = hole.any(1) & (~hole).any(1)  # paths with both kinds of points: compared within the path
	paired = np.array([confidence[i][hole[i]].mean() - confidence[i][~hole[i]].mean() for i in np.flatnonzero(both)])
	return {"hole_share": float(hole.mean()),
	        "in_holes": float(confidence[hole].mean()), "outside": float(confidence[~hole].mean()),
	        "low_confidence_in_holes": float(low[hole].mean()), "low_confidence_outside": float(low[~hole].mean()),
	        "low_confidence_points_in_holes": float(hole[low].mean()) if low.any() else None,
	        "matched_difference": float(matched / count) if count else None,
	        "paired_difference": float(paired.mean()) if len(paired) else None,
	        "paired_difference_se": float(paired.std(ddof=1) / math.sqrt(len(paired))) if len(paired) > 1 else None,
	        "paths_with_both": len(paired)}


def interpolation(model, clf, thresholds, mu, labels, criteria: dict, path: Path, device) -> dict:
	"""E3 (c). Paths between random pairs of test images (the same pairs for every model of a dataset)."""
	rng = np.random.default_rng(0)
	a = rng.integers(len(mu), size=PAIRS)
	b = (a + rng.integers(1, len(mu), size=PAIRS)) % len(mu)  # never the same image
	t = np.repeat(STEPS[None], PAIRS, 0)
	weight = torch.tensor(t, dtype=torch.float32)[..., None]
	z = ((1 - weight) * mu[a][:, None].cpu() + weight * mu[b][:, None].cpu()).flatten(0, 1)
	confidence = classify(clf, decode(model, z, device), device)[0].reshape(t.shape)
	same = np.repeat((labels[a] == labels[b])[:, None], t.shape[1], 1)
	ends = classify(clf, decode(model, torch.cat([mu[a], mu[b]]), device), device)[0]
	low = confidence < thresholds["real_p01"]
	margins = {name: log_density(z).reshape(t.shape) - tau for name, (log_density, tau) in criteria.items()}
	np.savez_compressed(path, t=t, confidence=confidence, same_class=same,
	                    **{f"log_density_minus_tau_{name}": margin for name, margin in margins.items()})
	return {"mean_confidence": float(confidence.mean()), "endpoint_confidence": float(ends.mean()),
	        "low_confidence": float(low.mean()), "endpoint_low_confidence": float((ends < thresholds["real_p01"]).mean()),
	        **{name: hole_effect(margin < 0, confidence, low, t, same) for name, margin in margins.items()}}


def posthoc(model, clf, thresholds, train_codes, test_codes, labels_test, prior, criteria: dict, real_features,
            images, seed: int, device) -> dict:
	"""E3 (a). Fit a mixture to one z ~ q(z|x) per training image and sample from it instead of N(0, I)."""
	z_train = sample_posteriors(*train_codes, seed=1).double().numpy()
	z_test = sample_posteriors(*test_codes, seed=2)
	log_p = prior.log_prob(z_test.to(device)).cpu().double().numpy()
	out = {}
	for kind in ("full", "diag"):  # full: the proposal; diag: the family of the trained MoG prior
		gmm = GaussianMixture(POSTHOC_COMPONENTS, covariance_type=kind, n_init=3, random_state=seed).fit(z_train)
		gmm.random_state = 1000 + seed  # for the samples
		z = gmm.sample(DENSITY_SAMPLES)[0]
		z = torch.tensor(z[np.random.default_rng(0).permutation(len(z))], dtype=torch.float32)  # sorted by component
		log_f = gmm.score_samples(z_test.double().numpy())
		metrics, _ = generation(model, clf, thresholds, z[:SAMPLES], real_features, images, device)
		clusters = gmm.predict(z_test.double().numpy())
		out[kind] = {
			"hole_rate": {name: float((log_density(z) < tau).mean()) for name, (log_density, tau) in criteria.items()},
			**metrics,
			# KL(q || p_posthoc) = KL(q || N(0, I)) - E_q[log p_posthoc - log N(0, I)]: added to the GMM mismatch
			"mismatch_reduction": float((log_f - log_p).mean()),
			"heldout_log_lik": float(log_f.mean()), "train_log_lik": float(gmm.score(z_train)),
			"component_accuracy": matched_accuracy(clusters, labels_test),
			"component_nmi": float(normalized_mutual_info_score(labels_test, clusters))}
	return out


# --------------------------------------------------------------------------- #
# one model
# --------------------------------------------------------------------------- #

@torch.no_grad()
def evaluate_run(run: dict, checkpoint: Path, holes_json: Path, images: dict, clf, info: dict, device) -> dict:
	holes = json.loads(holes_json.read_text(encoding="utf-8"))["results"]
	thresholds, tau = info["thresholds"], holes["tau"]
	model, cfg = load_checkpoint(checkpoint)  # on the cpu
	out_dir = holes_json.parent.parent
	prior_cpu = ChunkedLogProb(model.prior.distribution())
	z_prior = sample_prior(prior_cpu, DENSITY_SAMPLES, seed=0)  # the samples of holes.py
	log_p_prior = prior_cpu.log_prob(z_prior)  # before the VampPrior encoder moves to the device
	model.to(device)
	prior = ChunkedLogProb(model.prior.distribution())
	(x_train, y_train), (x_test, y_test) = images["train"], images["test"]
	mu_train, logvar_train = encode(model, x_train, device)
	mu_test, logvar_test = encode(model, x_test, device)

	z_posterior = sample_posteriors(mu_test, logvar_test, seed=0)
	gmm = smooth_density(mu_train, logvar_train, out_dir / "smooth_density.pt", checkpoint)
	log_f = lambda z: gmm_log_prob(z.cpu(), gmm).numpy()
	criteria = {"exact": (AggregatePosterior(mu_train, logvar_train), tau),
	            "smooth": (log_f, float(np.quantile(log_f(z_posterior), 0.01)))}
	log_density = {name: density(z_prior) for name, (density, _) in criteria.items()}
	hole_rate = {name: float((log_density[name] < criteria[name][1]).mean()) for name in criteria}
	if abs(hole_rate["exact"] - holes["hole_rate_mc"]) > 1e-3:  # the same samples: only rounding may differ
		raise RuntimeError(f"{run['name']}: hole rate {hole_rate['exact']:.4f}, holes.json: {holes['hole_rate_mc']:.4f}")

	real_features = classify(clf, x_test, device)[1]
	prior_metrics, confidence = generation(model, clf, thresholds, z_prior[:SAMPLES], real_features, images, device)
	posterior_metrics, _ = generation(model, clf, thresholds, z_posterior, real_features, images, device)
	prior_cfg = cfg.model.prior
	metrics = {
		"name": run["name"], "dataset": cfg.data.dataset, "latent_dim": cfg.model.latent_dim, "prior": prior_cfg.type,
		"seed": cfg.seed,
		"holes": {k: holes[k] for k in ("tau", "hole_rate_mc", "hole_rate_mc_se", "mismatch_kl", "mismatch_kl_se",
		                                "mismatch_kl_gmm", "mismatch_kl_gmm_se", "gmm_components", "average_kl_mc",
		                                "mutual_information", "mi_over_log_n", "reverse_kl")},
		"hole_rate": hole_rate, "reverse_mismatch": reverse_mismatch(log_p_prior, log_density["smooth"]),
		"quality": likelihood(model, prior, x_test, mu_test, logvar_test, device),
		"structure": structure(mu_train.cpu().double().numpy(), y_train, mu_test.cpu().double().numpy(), y_test),
		"prior_samples": prior_metrics,
		"posterior_samples": posterior_metrics,
		"agreement": {name: agreement(log_density[name][:SAMPLES], criteria[name][1], confidence,
		                              thresholds["real_p01"]) for name in criteria},
		"interpolation": interpolation(model, clf, thresholds, mu_test, y_test, criteria,
		                               out_dir / "interpolation.npz", device),
	}
	if prior_cfg.type == "mog":  # the mixture components themselves as clusters
		mixture = model.prior.distribution()
		log_joint = (mixture.component_distribution.log_prob(z_posterior.to(device)[:, None])
		             + mixture.mixture_distribution.logits)
		clusters = log_joint.argmax(1).cpu().numpy()
		weights = mixture.mixture_distribution.probs
		metrics["mog"] = {"component_accuracy": matched_accuracy(clusters, y_test),
		                  "component_nmi": float(normalized_mutual_info_score(y_test, clusters)),
		                  "used_components": int((weights > 0.01).sum())}
	if prior_cfg.type == "vamp":
		pseudo = model.prior.pseudo_inputs().flatten(1)
		metrics["pseudo_inputs"] = {
			**memorisation(pseudo, images, device),
			"decoded": memorisation(decode(model, encode(model, pseudo.view(-1, 1, 28, 28), device)[0], device),
			                        images, device)}
	if prior_cfg.type == "standard_normal":
		metrics["posthoc"] = posthoc(model, clf, thresholds, (mu_train, logvar_train), (mu_test, logvar_test), y_test,
		                             prior, criteria, real_features, images, cfg.seed, device)
	(out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
	return metrics


@torch.no_grad()
def stability(run: dict, checkpoint: Path, holes_json: Path, images: dict, device,
              m_values=(1000, 5000, 20_000), n_values=(1000, 5000, 10_000, 30_000, 60_000), seeds=(0, 1, 2)) -> dict:
	"""E1: spread of hole rate and exact mismatch in M (disjoint blocks of one large sample) and their
	dependence on the number N' of images in q_hat (random subsets, tau calibrated again for each)."""
	model, _ = load_checkpoint(checkpoint)
	prior = model.prior.distribution()
	model.to(device)
	mu, logvar = encode(model, images["train"][0], device)
	z_test = sample_posteriors(*encode(model, images["test"][0], device), seed=0).to(device)

	def estimate(mu_n, logvar_n, m, seed):
		log_q = AggregatePosterior(mu_n, logvar_n)
		hole = log_q(sample_prior(prior, m, seed)) < np.quantile(log_q(z_test), 0.01)
		generator = torch.Generator().manual_seed(seed)
		component = torch.randint(len(mu_n), (m,), generator=generator).to(device)
		z = sample_posteriors(mu_n[component], logvar_n[component], seed + 100)
		return hole.astype(float), log_q(z) - prior.log_prob(z).numpy()

	out = {"name": run["name"], "M": [], "N": []}
	hole, ratio = estimate(mu, logvar, 5 * max(m_values), 0)
	for m in m_values:
		out["M"].append({"M": m, **{f"{key}_{stat}": float(getattr(values.reshape(-1, m).mean(1), stat)(**kw))
		                            for key, values in (("hole_rate", hole), ("mismatch", ratio))
		                            for stat, kw in (("mean", {}), ("std", {"ddof": 1}))}})
	for n in n_values:
		results = []
		for seed in seeds:
			chosen = torch.randperm(len(mu), generator=torch.Generator().manual_seed(seed))[:n].to(device)
			h, r = estimate(mu[chosen], logvar[chosen], 10_000, seed)
			results.append((h.mean(), r.mean()))
		values = np.array(results)
		out["N"].append({"N_prime": n, "hole_rate_mean": values[:, 0].mean(), "hole_rate_std": values[:, 0].std(ddof=1),
		                 "mismatch_mean": values[:, 1].mean(), "mismatch_std": values[:, 1].std(ddof=1)})
	(holes_json.parent.parent / "stability.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
	return out


def memorisation_baseline(queries: torch.Tensor, index: torch.Tensor, images: dict, device) -> float:
	"""train_share of real training images that are not in the candidate set: the value without memorisation."""
	train, test = images["train"][0], images["test"][0]
	chosen = torch.randperm(len(train), generator=torch.Generator().manual_seed(0))[:len(test)]
	new = ~torch.isin(index, chosen)
	return float((nearest(queries[new], train[chosen], device) < nearest(queries[new], test, device)).mean())


def reference(images: dict, clf, info: dict, device) -> dict:
	"""The same metrics for REAL images: 10,000 training images take the place of the samples."""
	train, test = images["train"][0], images["test"][0]
	order = torch.randperm(len(train), generator=torch.Generator().manual_seed(1))
	confidence, features = classify(clf, train[order[:SAMPLES]], device)
	real_confidence, real_features = classify(clf, test, device)
	unseen = train[order[SAMPLES:2 * SAMPLES]]  # may share a few images with the subset: compare without them
	distances = memorisation_baseline(unseen, order[SAMPLES:2 * SAMPLES], images, device)
	return {"frechet_train_test": frechet_distance(features, real_features), "train_share": distances, "thresholds": info["thresholds"],
	        "test_confidence": float(real_confidence.mean()),
	        "test_below_threshold": {k: float((real_confidence < t).mean()) for k, t in info["thresholds"].items()},
	        "test_distance_train": float(nearest(test, train, device).mean())}


def main() -> None:
	parser = argparse.ArgumentParser(description="Table 2 metrics and E3 analyses for the runs of a sweep.")
	parser.add_argument("--sweep", type=Path, default=Path("sweep.json"))
	parser.add_argument("--only", default="", help="only runs whose name contains this text")
	parser.add_argument("--redo", action="store_true", help="also runs that already have metrics.json")
	parser.add_argument("--stability", action="store_true", help="E1 stability check (standard normal, seed 1)")
	parser.add_argument("--densities", action="store_true", help="only fit the smooth densities (cpu)")
	parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
	args = parser.parse_args()
	sweep = load_sweep(resolve(args.sweep))
	settings = analysis_settings(sweep)
	device = torch.device(args.device)
	runs = [run for run in build_runs(sweep, get_config()) if args.only in run["name"]]
	if args.stability:
		runs = [run for run in runs if run["config"].model.prior.type == "standard_normal" and run["config"].seed == 1]
	cache = {}
	if args.densities:
		for run in runs:
			checkpoint, holes_json = analysis_paths(run, settings)
			start = time.time()
			images = build_dataset(resolve(run["config"].data.data_dir), train=True, dataset=run["config"].data.dataset)
			codes = encode(load_checkpoint(checkpoint)[0], images.data.unsqueeze(1).float() / 255, "cpu")
			gmm = smooth_density(*codes, holes_json.parent.parent / "smooth_density.pt", checkpoint)
			print(f"{run['name']}: {gmm['iterations']} EM iterations, {time.time() - start:.0f}s", flush=True)
		return
	for run in runs:
		checkpoint, holes_json = analysis_paths(run, settings)
		target = holes_json.parent.parent / ("stability.json" if args.stability else "metrics.json")
		if not holes_json.is_file():
			print(f"{run['name']}: no hole analysis, skipped (python run_sweep.py)")
			continue
		if target.is_file() and not args.redo:
			continue
		dataset = run["config"].data.dataset
		if dataset not in cache:
			images = load_images(dataset, resolve(run["config"].data.data_dir))
			clf, info = load_classifier(dataset, device)
			cache = {dataset: (images, clf, info)}  # one dataset at a time in memory
			path = resolve(Path(sweep["output_dir"])) / f"reference_{dataset}.json"
			if not path.is_file() or args.redo:
				path.write_text(json.dumps(reference(images, clf, info, device), indent=2), encoding="utf-8")
		images, clf, info = cache[dataset]
		start = time.time()
		if args.stability:
			stability(run, checkpoint, holes_json, images, device)
			print(f"{run['name']}: stability, {time.time() - start:.0f}s", flush=True)
			continue
		m = evaluate_run(run, checkpoint, holes_json, images, clf, info, device)
		print(f"{run['name']}: LL {m['quality']['log_likelihood']:.1f} | cluster acc {m['structure']['clustering_accuracy']:.3f} "
		      f"| HR {m['hole_rate']['exact']:.3f} smooth {m['hole_rate']['smooth']:.3f} classifier {m['prior_samples']['hole_rate_classifier']['real_p01']:.3f} "
		      f"| FD {m['prior_samples']['frechet']:.1f} | {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
	main()
