"""Tables, figures and hypothesis tests of the final report, from the metrics.json of every run.

    cd train/MNIST_VAE
    python analysis/make_report.py              # everything (about a minute)
    python analysis/make_report.py --no-figures # only the csv / json / tex files

Input:  outputs/sweep_priors/<run>/analysis/best/{metrics.json, interpolation.npz, stability.json}
Output (tracked by git, unlike outputs/):
    results/metrics_per_model.csv      one row per trained model, every metric
    results/metrics_summary.csv        mean and standard deviation over the three seeds
    results/hypotheses.json            every number behind H1-H6
    results/stability.json             E1: the estimators against M and N'
    report/tables/*.tex, report/figures/*.pdf
"""

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
ROOT = HERE.parent.parent.parent

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

SWEEP = HERE.parent / "outputs" / "sweep_priors"
RESULTS, REPORT = ROOT / "results", ROOT / "report"
PRIORS = ["standard_normal", "student_t", "mog", "vamp"]
NAMES = {"standard_normal": r"$\mathcal{N}(0,I)$", "student_t": "Student-t", "mog": "MoG", "vamp": "VampPrior"}
DATASETS = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST"}
SETTINGS = [(dataset, d) for dataset in DATASETS for d in (2, 16)]
# runs whose KL term was (almost) zero for the first epochs, or that kept only 6 of 16 active units (see train.log)
COLLAPSED = {("mnist", 16, "vamp", 1), ("mnist", 16, "vamp", 2), ("mnist", 16, "vamp", 3), ("mnist", 2, "vamp", 2),
             ("mnist", 2, "vamp", 3), ("mnist", 16, "student_t", 1)}
# colour and marker of each prior: the colours pass the all-pairs colour-blindness check, the markers repeat them
COLORS = {"standard_normal": "#257de0", "student_t": "#f2a600", "mog": "#008a17", "vamp": "#ec4647"}
MARKERS = {"standard_normal": "o", "student_t": "^", "mog": "s", "vamp": "D"}
INK, MUTED = "#191919", "#666666"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5, "axes.linewidth": 0.5,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "pdf.fonttype": 42})


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #

def load() -> list[dict]:
	"""One flat row per model; the keys are the columns of metrics_per_model.csv."""
	rows = []
	for path in sorted(SWEEP.glob("*/analysis/best/metrics.json")):
		m = json.loads(path.read_text(encoding="utf-8"))
		interpolation = m["interpolation"]
		row = {
			"dataset": m["dataset"], "latent_dim": m["latent_dim"], "prior": m["prior"], "seed": m["seed"],
			"log_likelihood": m["quality"]["log_likelihood"], "elbo": m["quality"]["elbo"],
			"iw_gap_se": m["quality"]["iw_gap_se"], "sigma_x": m["quality"]["sigma_x"],
			"average_kl": m["holes"]["average_kl_mc"], "mutual_information": m["holes"]["mutual_information"],
			"active_units": m["structure"]["active_units"],
			"mismatch_exact": m["holes"]["mismatch_kl"], "mismatch_smooth": m["holes"]["mismatch_kl_gmm"],
			"reverse_mismatch_exact": m["holes"]["reverse_kl"], "reverse_mismatch_smooth": m["reverse_mismatch"]["mean"],
			"reverse_mismatch_smooth_median": m["reverse_mismatch"]["median"], "tau_exact": m["holes"]["tau"],
			"hole_cost": hole_cost(m["hole_rate"]["smooth"]),
			"hole_rate_exact": m["hole_rate"]["exact"], "hole_rate_smooth": m["hole_rate"]["smooth"],
			**{f"hole_rate_classifier_{k}": v for k, v in m["prior_samples"]["hole_rate_classifier"].items()},
			"hole_rate_classifier_floor": m["posterior_samples"]["hole_rate_classifier"]["real_p01"],
			"frechet": m["prior_samples"]["frechet"], "frechet_floor": m["posterior_samples"]["frechet"],
			"clustering_accuracy": m["structure"]["clustering_accuracy"], "nmi": m["structure"]["nmi"],
			"linear_probe": m["structure"]["linear_probe"],
			"distance_train": m["prior_samples"]["memorisation"]["distance_train"],
			"train_share": m["prior_samples"]["memorisation"]["train_share"],
			"interpolation_confidence": interpolation["mean_confidence"],
			"interpolation_low_confidence": interpolation["low_confidence"],
			"endpoint_confidence": interpolation["endpoint_confidence"],
			"auc_exact": m["agreement"]["exact"]["auc_low_density_predicts_low_confidence"],
			"auc_smooth": m["agreement"]["smooth"]["auc_low_density_predicts_low_confidence"],
			"mog_component_accuracy": m.get("mog", {}).get("component_accuracy"),
			"pseudo_distance_train": m.get("pseudo_inputs", {}).get("distance_train"),
			"pseudo_decoded_distance_train": m.get("pseudo_inputs", {}).get("decoded", {}).get("distance_train"),
		}
		for kind, p in m.get("posthoc", {}).items():
			row.update({
				f"posthoc_{kind}_mismatch_smooth": row["mismatch_smooth"] - p["mismatch_reduction"],
				f"posthoc_{kind}_hole_rate_exact": p["hole_rate"]["exact"],
				f"posthoc_{kind}_hole_rate_smooth": p["hole_rate"]["smooth"],
				f"posthoc_{kind}_hole_rate_classifier_real_p01": p["hole_rate_classifier"]["real_p01"],
				f"posthoc_{kind}_frechet": p["frechet"],
				f"posthoc_{kind}_component_accuracy": p["component_accuracy"],
				f"posthoc_{kind}_distance_train": p["memorisation"]["distance_train"],
				f"posthoc_{kind}_train_share": p["memorisation"]["train_share"],
				f"posthoc_{kind}_heldout_minus_train_log_lik": p["heldout_log_lik"] - p["train_log_lik"]})
		row["_metrics"], row["_dir"] = m, path.parent
		rows.append(row)
	key = lambda r: (list(DATASETS).index(r["dataset"]), r["latent_dim"], PRIORS.index(r["prior"]), r["seed"])
	return sorted(rows, key=key)


def hole_cost(h: float, q: float = 0.01) -> float:
	"""The part of KL(q || p) that holes alone account for: a lower bound by the data processing inequality.

	The hole region has prior mass h and, by the choice of tau, a share q of the encoded data. Merging all points
	inside and all points outside of it can only lower the KL: KL(q || p) >= KL(Bernoulli(q) || Bernoulli(h)).
	"""
	return q * np.log(q / h) + (1 - q) * np.log((1 - q) / (1 - h)) if h > 0 else 0.0


def values(rows: list[dict], column: str, dataset=None, d=None, prior=None) -> np.ndarray:
	return np.array([r[column] for r in rows if (dataset is None or r["dataset"] == dataset)
	                 and (d is None or r["latent_dim"] == d) and (prior is None or r["prior"] == prior)], dtype=float)


def write_csv(rows: list[dict]) -> None:
	columns = []
	for row in rows:
		columns += [c for c in row if not c.startswith("_") and c not in columns]
	with open(RESULTS / "metrics_per_model.csv", "w", newline="", encoding="utf-8") as f:
		writer = csv.writer(f)
		writer.writerow(columns)
		for row in rows:
			writer.writerow([f"{v:.6g}" if isinstance(v := row.get(c), float) else v for c in columns])
	with open(RESULTS / "metrics_summary.csv", "w", newline="", encoding="utf-8") as f:
		writer = csv.writer(f)
		numeric = [c for c in columns if c not in ("dataset", "latent_dim", "prior", "seed")]
		writer.writerow(["dataset", "latent_dim", "prior", "seeds", *(f"{c}_{s}" for c in numeric for s in ("mean", "std"))])
		for dataset, d in SETTINGS:
			for prior in PRIORS:
				group = [r for r in rows if (r["dataset"], r["latent_dim"], r["prior"]) == (dataset, d, prior)]
				cells = []
				for c in numeric:
					v = [r[c] for r in group if r.get(c) is not None]
					cells += [f"{np.mean(v):.6g}", f"{np.std(v, ddof=1):.6g}"] if len(v) > 1 else ["", ""]
				writer.writerow([dataset, d, prior, len(group), *cells])


# --------------------------------------------------------------------------- #
# hypotheses
# --------------------------------------------------------------------------- #

def rank_correlation(rows: list[dict], x: str, y: str, permutations: int = 20_000) -> dict:
	"""Spearman correlation of two columns over the models.

	pooled: all 48. per_setting: within one dataset and latent dimension (12 models). within: their mean, which
	removes the differences between datasets and dimensions; its p-value (two-sided) comes from permuting y
	inside each setting.
	"""
	groups = [(values(rows, x, *s), values(rows, y, *s)) for s in SETTINGS]
	ranks = [tuple((r - r.mean()) / np.linalg.norm(r - r.mean()) for r in (rankdata(a), rankdata(b))) for a, b in groups]
	within = np.mean([a @ b for a, b in ranks])
	rng = np.random.default_rng(0)
	null = np.mean([[a @ rng.permutation(b) for a, b in ranks] for _ in range(permutations)], axis=1)
	pooled = {f"d{d}": float(spearmanr(values(rows, x, d=d), values(rows, y, d=d))[0]) for d in (2, 16)}
	return {"pooled": float(spearmanr(values(rows, x), values(rows, y))[0]), **pooled,
	        "per_setting": {f"{s[0]}_d{s[1]}": float(spearmanr(a, b)[0]) for s, (a, b) in zip(SETTINGS, groups)},
	        "within": float(within), "within_p": float((np.sum(np.abs(null) >= abs(within) - 1e-12) + 1) / (permutations + 1))}


def within_prior_correlation(rows: list[dict], x: str, y: str, permutations: int = 20_000) -> dict:
	"""Correlation left when the type of prior is held fixed: Pearson correlation of log x and log y after removing
	the mean of every group of three seeds; p-value from permutations inside the groups."""
	groups = [(np.log(values(rows, x, *s, p)), np.log(values(rows, y, *s, p))) for s in SETTINGS for p in PRIORS]
	a, b = np.array([g[0] - g[0].mean() for g in groups]), np.array([g[1] - g[1].mean() for g in groups])
	scale = np.linalg.norm(a) * np.linalg.norm(b)
	r = (a * b).sum() / scale
	rng = np.random.default_rng(0)
	null = np.array([(a * rng.permuted(b, axis=1)).sum() / scale for _ in range(permutations)])
	return {"r": float(r), "p": float((np.sum(np.abs(null) >= abs(r) - 1e-12) + 1) / (permutations + 1))}


def contrast(rows: list[dict], column: str, a, b) -> dict:
	"""mean(a) - mean(b) per setting; separated: the seeds of a and b do not overlap at all."""
	out = {}
	for s in SETTINGS:
		va = np.concatenate([values(rows, column, *s, p) for p in np.atleast_1d(a)])
		vb = np.concatenate([values(rows, column, *s, p) for p in np.atleast_1d(b)])
		out[f"{s[0]}_d{s[1]}"] = {"a": va.mean(), "b": vb.mean(), "difference": va.mean() - vb.mean(),
		                          "separated": bool(va.min() > vb.max() or va.max() < vb.min())}
	return out


def path_density_auc(rows: list[dict]) -> dict:
	"""H2 without a threshold: how well does the density alone tell unrecognised from recognised path points?

	AUC of -log f (0.5: no relation), per model, averaged. matched: only points with the same position t on the path
	and the same kind of pair (same class or not) are compared, so it is not an effect of the middle of a path.
	low_confidence_*: share of unrecognised points on paths within a class and between two classes.
	"""
	out = {}
	for s in SETTINGS:
		threshold = json.loads((SWEEP / f"reference_{s[0]}.json").read_text())["thresholds"]["real_p01"]
		plain, matched, shares = [], [], {True: [], False: []}
		for r in rows:
			if (r["dataset"], r["latent_dim"]) == s:
				data = np.load(r["_dir"] / "interpolation.npz")
				density, low = data["log_density_minus_tau_smooth"], data["confidence"] < threshold
				plain.append(roc_auc_score(low.ravel(), -density.ravel()))
				for kind in shares:
					shares[kind].append(low[data["same_class"] == kind].mean())
				cells = [(data["t"] == t) & (data["same_class"] == kind) for t in np.unique(data["t"]) for kind in (False, True)]
				cells = [(low[c], -density[c]) for c in cells if 0 < low[c].sum() < c.sum()]
				weights = [y.sum() * (~y).sum() for y, _ in cells]
				matched.append(np.average([roc_auc_score(y, v) for y, v in cells], weights=weights))
		out[f"{s[0]}_d{s[1]}"] = {"auc": float(np.mean(plain)), "matched_auc": float(np.mean(matched)),
		                          "matched_auc_min": float(np.min(matched)), "matched_auc_max": float(np.max(matched)),
		                          "low_confidence_same_class": float(np.mean(shares[True])),
		                          "low_confidence_different_class": float(np.mean(shares[False]))}
	return out


def hypotheses(rows: list[dict]) -> dict:
	out = {}
	outcomes = ["hole_rate_exact", "hole_rate_smooth", "hole_rate_classifier_real_p01", "hole_rate_classifier_fixed_0.9",
	            "hole_rate_classifier_fixed_0.5", "frechet",
	            "clustering_accuracy", "nmi", "linear_probe", "interpolation_low_confidence", "log_likelihood"]
	out["H1"] = {f"{m} ~ {y}": rank_correlation(rows, m, y) for m in ("mismatch_smooth", "mismatch_exact") for y in outcomes}
	healthy = [r for r in rows if (r["dataset"], r["latent_dim"], r["prior"], r["seed"]) not in COLLAPSED]
	out["H1_without_collapsed_runs"] = {f"mismatch_smooth ~ {y}": rank_correlation(healthy, "mismatch_smooth", y)
	                                    for y in ("hole_rate_exact", "hole_rate_classifier_real_p01", "frechet", "clustering_accuracy")}
	out["H1_within_prior"] = {f"mismatch_smooth ~ {y}": within_prior_correlation(rows, "mismatch_smooth", y)
	                          for y in ("hole_rate_exact", "hole_rate_classifier_real_p01", "frechet")}
	out["exploratory_reverse_mismatch"] = {f"{m} ~ {y}": rank_correlation(rows, m, y) for m in (
		"reverse_mismatch_smooth", "reverse_mismatch_smooth_median", "reverse_mismatch_exact") for y in outcomes}
	out["hole_cost_share_of_mismatch"] = {f"{s[0]}_d{s[1]}": {p: float(np.mean(
		values(rows, "hole_cost", *s, p) / values(rows, "mismatch_smooth", *s, p))) for p in PRIORS} for s in SETTINGS}
	out["E1_metric_agreement"] = {f"{x} ~ hole_rate_classifier_real_p01": rank_correlation(
		rows, x, "hole_rate_classifier_real_p01") for x in ("hole_rate_exact", "hole_rate_smooth")}
	out["E1_auc"] = {f"{s[0]}_d{s[1]}": {k: float(values(rows, f"auc_{k}", *s).mean()) for k in ("exact", "smooth")}
	                 for s in SETTINGS}
	out["H2_density_auc"] = path_density_auc(rows)
	out["H2"] = {}
	for s in SETTINGS:
		for kind in ("exact", "smooth"):
			models = [r["_metrics"]["interpolation"][kind] for r in rows if (r["dataset"], r["latent_dim"]) == s]
			full = [m for m in models if m.get("matched_difference") is not None]
			pick = lambda key: np.array([m[key] for m in full if m.get(key) is not None])
			out["H2"][f"{s[0]}_d{s[1]}_{kind}"] = {
				"models": len(models), "models_with_holes": len(full), "hole_share": float(np.mean([m["hole_share"] for m in models])),
				**{key: float(pick(key).mean()) if len(pick(key)) else None for key in (
					"in_holes", "outside", "matched_difference", "paired_difference", "low_confidence_in_holes",
					"low_confidence_outside", "low_confidence_points_in_holes")},
				"models_with_negative_matched_difference": int((pick("matched_difference") < 0).sum())}
	multimodal, unimodal = ["mog", "vamp"], ["standard_normal", "student_t"]
	out["H3"] = {c: {"MoG - N": contrast(rows, c, "mog", "standard_normal"), "Vamp - N": contrast(rows, c, "vamp", "standard_normal"),
	                 "multimodal - unimodal": contrast(rows, c, multimodal, unimodal)}
	             for c in ("mismatch_smooth", "mismatch_exact", "hole_rate_exact", "hole_rate_smooth",
	                       "hole_rate_classifier_real_p01", "frechet", "clustering_accuracy", "nmi", "linear_probe",
	                       "log_likelihood")}
	out["H4"] = {c: contrast(rows, c, "student_t", "standard_normal")
	             for c in ("hole_rate_exact", "hole_rate_smooth", "hole_rate_classifier_real_p01", "frechet", "mismatch_smooth")}
	out["H5"] = {}
	for s in SETTINGS:
		entry = {}
		for c in ("mismatch_smooth", "hole_rate_exact", "hole_rate_smooth", "hole_rate_classifier_real_p01", "frechet"):
			normal, mog = values(rows, c, *s, "standard_normal").mean(), values(rows, c, *s, "mog").mean()
			entry[c] = {"normal": normal, "mog": mog}
			for kind in ("full", "diag"):
				post = values(rows, f"posthoc_{kind}_{c}", *s, "standard_normal").mean()
				entry[c][f"posthoc_{kind}"] = post
				entry[c][f"recovered_{kind}"] = (normal - post) / (normal - mog)  # > 1: better than the trained MoG
		entry["clustering_accuracy (k-means)"] = {
			"normal = posthoc": values(rows, "clustering_accuracy", *s, "standard_normal").mean(),
			"mog": values(rows, "clustering_accuracy", *s, "mog").mean()}
		entry["component_accuracy"] = {
			"posthoc_full": values(rows, "posthoc_full_component_accuracy", *s, "standard_normal").tolist(),
			"posthoc_diag": values(rows, "posthoc_diag_component_accuracy", *s, "standard_normal").tolist(),
			"mog": values(rows, "mog_component_accuracy", *s, "mog").tolist()}
		out["H5"][f"{s[0]}_d{s[1]}"] = entry
	out["H6"] = {
		**{c: {f"Vamp - {NAMES[p]}": contrast(rows, c, "vamp", p) for p in PRIORS[:3]}
		   for c in ("mismatch_smooth", "distance_train", "train_share")},
		"pseudo_inputs": {f"{s[0]}_d{s[1]}": {c: float(values(rows, c, *s, "vamp").mean()) for c in (
			"pseudo_distance_train", "pseudo_decoded_distance_train")} for s in SETTINGS},
		"distance ~ frechet": rank_correlation(rows, "frechet", "distance_train")}
	out["reference_real_images"] = {name: json.loads((SWEEP / f"reference_{name}.json").read_text()) for name in DATASETS}
	return out


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #

def cell(v: np.ndarray, digits: int, scale: float = 1.0, std: bool = True) -> str:
	if not std:
		return f"{scale * v.mean():.{digits}f}"
	return f"${scale * v.mean():.{digits}f}{{\\scriptstyle\\,\\pm\\,{scale * v.std(ddof=1):.{digits}f}}}$"


MAIN_COLUMNS = [("log_likelihood", r"$\mathcal{L}_{1000}\uparrow$", 0, 1), ("mismatch_smooth", r"$D_{\mathrm{smooth}}\downarrow$", 2, 1),
                ("hole_rate_exact", r"HR$_{\mathrm{exact}}\downarrow$", 1, 100),
                ("hole_rate_smooth", r"HR$_{\mathrm{smooth}}\downarrow$", 1, 100),
                ("hole_rate_classifier_real_p01", r"HR$_{\mathrm{clf}}\downarrow$", 1, 100), ("frechet", r"FD$\downarrow$", 0, 1),
                ("clustering_accuracy", r"Acc.$\uparrow$", 1, 100), ("linear_probe", r"Probe$\uparrow$", 1, 100),
                ("distance_train", r"NN dist.", 2, 1), ("train_share", r"Train sh.", 2, 1)]


def main_table(rows: list[dict]) -> str:
	lines = [r"\begin{tabular}{@{}ll" + "r" * len(MAIN_COLUMNS) + "@{}}", r"\toprule",
	         "Data, $d$ & Prior & " + " & ".join(c[1] for c in MAIN_COLUMNS) + r" \\"]
	for dataset, d in SETTINGS:
		lines.append(r"\midrule")
		for i, prior in enumerate(PRIORS):
			head = f"{'MNIST' if dataset == 'mnist' else 'Fashion'}, {d}" if i == 0 else ""
			lines.append(f"{head} & {NAMES[prior]} & " + " & ".join(
				cell(values(rows, c, dataset, d, prior), digits, scale, std=c != "train_share") for c, _, digits, scale in MAIN_COLUMNS) + r" \\")
	return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def posthoc_table(rows: list[dict]) -> str:
	columns = [("mismatch_smooth", r"$D_{\mathrm{smooth}}$", 2, 1), ("hole_rate_smooth", r"HR$_{\mathrm{smooth}}$", 1, 100),
	           ("hole_rate_classifier_real_p01", r"HR$_{\mathrm{clf}}$", 1, 100), ("frechet", "FD", 0, 1)]
	lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
	         "Data, $d$ & Prior & " + " & ".join(c[1] for c in columns) + r" & Comp. \\"]
	for dataset, d in SETTINGS:
		lines.append(r"\midrule")
		for i, (label, prior, prefix, component) in enumerate((
			(r"$\mathcal{N}(0,I)$", "standard_normal", "", None),
			(r"~+ diag. fit", "standard_normal", "posthoc_diag_", "posthoc_diag_component_accuracy"),
			(r"~+ full fit", "standard_normal", "posthoc_full_", "posthoc_full_component_accuracy"),
			("trained MoG", "mog", "", "mog_component_accuracy"))):
			head = f"{'MNIST' if dataset == 'mnist' else 'Fashion'}, {d}" if i == 0 else ""
			cells = [f"{scale * values(rows, prefix + c, dataset, d, prior).mean():.{digits}f}" for c, _, digits, scale in columns]
			cells.append(f"{100 * values(rows, component, dataset, d, prior).mean():.1f}" if component else "--")
			lines.append(f"{head} & {label} & " + " & ".join(cells) + r" \\")
	return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #

def save(fig, name: str) -> None:
	fig.savefig(REPORT / "figures" / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
	plt.close(fig)


def prior_legend() -> list[Line2D]:
	return [Line2D([], [], marker=MARKERS[p], linestyle="", color=COLORS[p], markeredgecolor="white", markeredgewidth=0.4,
	               markersize=5.5, label=NAMES[p]) for p in PRIORS]


def figure_mismatch_geometry(rows: list[dict], tests: dict) -> None:
	"""The central plot: outcome against mismatch, one point per model; filled MNIST, open Fashion-MNIST.

	Crosses: the standard-normal models sampled from the post-hoc mixture (not part of the correlations).
	"""
	panels = [(2, "hole_rate_exact", "density hole rate, exact (%)"), (2, "hole_rate_classifier_real_p01", "classifier hole rate (%)"),
	          (2, "clustering_accuracy", "clustering accuracy (%)"), (16, "hole_rate_smooth", "density hole rate, smooth (%)"),
	          (16, "hole_rate_classifier_real_p01", "classifier hole rate (%)"), (16, "clustering_accuracy", "clustering accuracy (%)")]
	fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.75), layout="constrained")
	for ax, (d, column, label) in zip(axes.flat, panels):
		for r in rows:
			if r["latent_dim"] == d:
				filled = r["dataset"] == "mnist"
				ax.scatter(r["mismatch_smooth"], 100 * r[column], marker=MARKERS[r["prior"]], s=26, zorder=3,
				           facecolor=COLORS[r["prior"]] if filled else "white", edgecolor="white" if filled else COLORS[r["prior"]],
				           linewidth=0.5 if filled else 1.1)
				if r["prior"] == "standard_normal" and f"posthoc_full_{column}" in r:
					ax.scatter(r["posthoc_full_mismatch_smooth"], 100 * r[f"posthoc_full_{column}"], s=20, zorder=2,
					           marker="x" if filled else "+", color=MUTED, linewidth=1)
		per = tests["H1"][f"mismatch_smooth ~ {column}"]["per_setting"]
		mnist, fashion = (f"{per[f'{name}_d{d}']:+.2f}".replace("-", "\u2212") for name in DATASETS)
		ax.set_title(f"$d={d}$;  $\\rho$ = {mnist} MNIST, {fashion} Fashion", color=INK)
		ax.set(ylabel=label)
		ax.set_ylim(bottom=0 if "hole" in column else None)
		ax.grid(color="#e8e8e8", linewidth=0.5, zorder=0)
	for ax in axes[1]:
		ax.set_xlabel(r"smooth mismatch $D_{\mathrm{smooth}}$ (nats)")
	kinds = [Line2D([], [], marker="o", linestyle="", color=MUTED, markeredgecolor="white", markersize=5.5, label="filled: MNIST"),
	         Line2D([], [], marker="o", linestyle="", markerfacecolor="white", color=MUTED, markersize=5, label="open: Fashion"),
	         Line2D([], [], marker="x", linestyle="", color=MUTED, markersize=4.5, label=r"$\times$/+: $\mathcal{N}(0,I)$ + post-hoc mixture")]
	fig.legend(handles=prior_legend() + kinds, loc="outside upper center", ncols=7, frameon=False, handletextpad=0.1,
	           columnspacing=1.1)
	save(fig, "mismatch_geometry")


@torch.no_grad()
def figure_latent_maps(seed: int = 1) -> None:
	"""d = 2, MNIST: encoded test images, prior density and holes for every prior."""
	from evaluate import AggregatePosterior, encode, load_images
	from holes import load_checkpoint
	from plots import PRIOR_MASSES
	from priors import ChunkedLogProb
	images = load_images("mnist", ROOT / "data")
	device = "mps" if torch.backends.mps.is_available() else "cpu"
	fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.95), layout="constrained")
	digits = plt.get_cmap("tab10")
	for ax, prior_name in zip(axes, PRIORS):
		run = SWEEP / f"{prior_name}_mnist_d2_s{seed}"
		model, _ = load_checkpoint(run / "checkpoints" / "best.pt")
		tau = json.loads((run / "analysis/best/holes/holes.json").read_text())["results"]["tau"]
		labels = images["test"][1]
		prior = ChunkedLogProb(model.prior.distribution())
		mu_test, _ = encode(model, images["test"][0], "cpu")
		torch.manual_seed(0)
		levels = sorted(torch.quantile(prior.log_prob(prior.sample((50_000,))), torch.tensor([1 - m for m in PRIOR_MASSES])).tolist())
		z = torch.cat([mu_test, prior.sample((10_000,))])  # a square around the bulk of the data and of the prior
		low, high = (torch.quantile(z, q, dim=0) for q in (0.004, 0.996))
		middle, half = (low + high) / 2, 0.56 * float((high - low).max())
		x_axis, y_axis = (torch.linspace(-half, half, 220) + m for m in middle)
		gy, gx = torch.meshgrid(y_axis, x_axis, indexing="ij")
		cells = torch.stack([gx.flatten(), gy.flatten()], 1)
		log_p = prior.log_prob(cells).view(220, 220).numpy()
		mu, logvar = encode(model.to(device), images["train"][0], device)  # last: it moves the VampPrior encoder too
		log_q = AggregatePosterior(mu, logvar)(cells).reshape(220, 220)
		hole = np.ma.masked_where(~((log_q < tau) & (log_p > levels[0])), np.ones_like(log_p))
		ax.contourf(x_axis, y_axis, hole.filled(0), levels=[0.5, 1.5], colors=["#f6b5b5"], zorder=1)
		ax.contour(x_axis, y_axis, log_p, levels=levels, colors=INK, linewidths=0.6, linestyles=[":", "--", "-"], zorder=4)
		ax.scatter(mu_test[:4000, 0], mu_test[:4000, 1], c=[digits(int(y)) for y in labels[:4000]], s=0.7, alpha=0.6,
		           linewidths=0, zorder=2, rasterized=True)
		placed = []
		for y in range(10):  # a label for every class whose median is not too close to one already labelled
			centre = mu_test[labels == y].median(0).values
			if all((centre - other).norm() > 0.13 * half for other in placed):
				placed.append(centre)
				ax.text(*centre.tolist(), str(y), ha="center", va="center", fontsize=8, fontweight="bold", zorder=5,
				        path_effects=[patheffects.withStroke(linewidth=1.8, foreground="white")])
		ax.set(xlim=(x_axis[0], x_axis[-1]), ylim=(y_axis[0], y_axis[-1]), aspect="equal")
		ax.set_title(NAMES[prior_name])
		ax.tick_params(length=2)
	handles = [Line2D([], [], color=INK, linewidth=0.8, linestyle="--", label="prior: 39 / 86 / 99% of its mass"),
	           Patch(color="#f6b5b5", label=r"hole: inside the 99% region, $\log\,q_N(z) < \tau$"),
	           Line2D([], [], marker="o", linestyle="", color=MUTED, markersize=3, label="encoded test images (label: class median)")]
	fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
	fig.savefig(REPORT / "figures" / "latent_maps.pdf", bbox_inches="tight", pad_inches=0.02, dpi=300)
	plt.close(fig)


def figure_interpolation(rows: list[dict]) -> None:
	"""H2: share of unrecognised images along latent paths against the position relative to the hole threshold."""
	fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.85), layout="constrained")
	for ax, d in zip(axes, (2, 16)):
		for prior in PRIORS:
			margin, low = [], []
			for r in rows:
				if r["latent_dim"] == d and r["prior"] == prior:
					data = np.load(r["_dir"] / "interpolation.npz")
					threshold = json.loads((SWEEP / f"reference_{r['dataset']}.json").read_text())["thresholds"]["real_p01"]
					margin.append(data["log_density_minus_tau_smooth"].ravel())
					low.append((data["confidence"] < threshold).ravel())
			margin, low = np.concatenate(margin), np.concatenate(low)
			edges = np.quantile(margin, np.linspace(0, 1, 11))
			index = np.clip(np.searchsorted(edges, margin, side="right") - 1, 0, 9)
			ax.plot([np.median(margin[index == i]) for i in range(10)], [100 * low[index == i].mean() for i in range(10)],
			        color=COLORS[prior], marker=MARKERS[prior], markersize=3.2, markeredgecolor="white", markeredgewidth=0.3,
			        linewidth=1.1, label=NAMES[prior])
		ax.axvline(0, color=MUTED, linewidth=0.7, linestyle="--")
		ax.set(title=f"$d={d}$", xlabel=r"$\log f(z)-\tau_f$")
		ax.set_ylim(bottom=0)
		ax.grid(color="#e8e8e8", linewidth=0.5)
	axes[0].set_ylabel("low-confidence points (%)")
	fig.legend(handles=prior_legend(), loc="outside upper center", ncols=4, frameon=False, handletextpad=0.1, columnspacing=0.8)
	save(fig, "interpolation")


@torch.no_grad()
def figure_samples(seed: int = 1, columns: int = 12) -> None:
	"""Random (not selected) decoded samples in d = 16; a red bar marks images the classifier does not recognise."""
	from classifier import load_classifier
	from evaluate import POSTHOC_COMPONENTS, decode, encode, load_images, sample_posteriors
	from holes import load_checkpoint, sample_prior
	from sklearn.mixture import GaussianMixture
	fig, axes = plt.subplots(2, 1, figsize=(3.35, 2.35), layout="constrained")
	fig.get_layout_engine().set(hspace=0.01, h_pad=0.01)
	for ax, dataset in zip(axes, DATASETS):
		clf, info = load_classifier(dataset, "cpu")
		images = load_images(dataset, ROOT / "data")
		strips, labels = [], []
		for name in ("standard_normal", "posthoc", "student_t", "mog", "vamp"):
			run = SWEEP / f"{'standard_normal' if name == 'posthoc' else name}_{dataset}_d16_s{seed}"
			model, _ = load_checkpoint(run / "checkpoints" / "best.pt")
			if name == "posthoc":  # the fit of evaluate.py
				codes = sample_posteriors(*encode(model, images["train"][0], "cpu"), seed=1).double().numpy()
				gmm = GaussianMixture(POSTHOC_COMPONENTS, covariance_type="full", n_init=3, random_state=seed).fit(codes)
				gmm.random_state = 1000 + seed
				z = gmm.sample(1000)[0]
				z = torch.tensor(z[np.random.default_rng(0).permutation(len(z))][:columns], dtype=torch.float32)
			else:
				z = sample_prior(model.prior.distribution(), columns, seed=0)
			strips.append(decode(model, z, "cpu"))
			labels.append({"posthoc": r"$\mathcal{N}(0,I)$+post-hoc"}.get(name) or NAMES[name])
		pixels = torch.cat(strips)
		low = (clf.confidence(pixels)[0] < info["thresholds"]["real_p01"]).view(len(strips), columns)
		cell_size = 31  # 28 pixels, 3 of padding
		canvas = np.ones((len(strips) * cell_size, columns * cell_size))
		for k, image in enumerate(pixels.view(-1, 28, 28).numpy()):
			i, j = divmod(k, columns)
			canvas[i * cell_size:i * cell_size + 28, j * cell_size:j * cell_size + 28] = 1 - image
		ax.imshow(canvas, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
		for i, j in low.nonzero().tolist():
			ax.plot([j * cell_size + 1, j * cell_size + 26], [i * cell_size + 28.6] * 2, color="#ec4647", linewidth=1.4)
		ax.set_yticks([i * cell_size + 14 for i in range(len(labels))], labels)
		ax.set_xticks([])
		ax.tick_params(length=0, labelcolor=INK)
		ax.spines[:].set_visible(False)
	save(fig, "samples")


def main() -> None:
	parser = argparse.ArgumentParser(description="Tables, figures and hypothesis tests of the report.")
	parser.add_argument("--no-figures", action="store_true")
	args = parser.parse_args()
	sys.path.append(str(ROOT / "train" / "CLASSIFIER"))
	for folder in (RESULTS, REPORT / "tables", REPORT / "figures"):
		folder.mkdir(parents=True, exist_ok=True)
	rows = load()
	if len(rows) != 48:
		print(f"warning: {len(rows)} of 48 models have metrics (python analysis/evaluate.py)")
	write_csv(rows)
	tests = hypotheses(rows)
	(RESULTS / "hypotheses.json").write_text(json.dumps(tests, indent=2, default=float), encoding="utf-8")
	(RESULTS / "stability.json").write_text(json.dumps(
		[json.loads(p.read_text()) for p in sorted(SWEEP.glob("*/analysis/best/stability.json"))], indent=2), encoding="utf-8")
	(REPORT / "tables" / "main.tex").write_text(main_table(rows), encoding="utf-8")
	(REPORT / "tables" / "posthoc.tex").write_text(posthoc_table(rows), encoding="utf-8")
	if not args.no_figures:
		figure_mismatch_geometry(rows, tests)
		figure_interpolation(rows)
		figure_latent_maps()
		figure_samples()
	print(f"wrote {RESULTS} and {REPORT}")


if __name__ == "__main__":
	main()
