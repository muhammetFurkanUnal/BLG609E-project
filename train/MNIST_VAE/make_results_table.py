"""Turn the sweep results (sweep_summary.csv) into presentation tables.

    cd train/MNIST_VAE
    python make_results_table.py                      # the output_dir of sweep.json
    python make_results_table.py --sweep-dir outputs/<other sweep>

Writes next to sweep_summary.csv:
    results_table.md          both tables in Markdown (paste into slides or the report)
    results_summary.csv       one row per configuration (prior, dataset, d): mean and std over the seeds
    results_per_model.csv     one row per model, with the standard errors of the estimates
"""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASET_NAMES = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST"}
PRIOR_NAMES = {"standard_normal": "N(0, I)", "student_t": "Student-t", "mog": "MoG", "vamp": "VampPrior"}


def load(path: Path) -> list[dict]:
	with open(path, newline="", encoding="utf-8") as f:
		rows = [row for row in csv.DictReader(f) if row.get("analysis") == "done"]
	for row in rows:
		row["prior"] = row.get("prior") or "standard_normal"  # summaries written before the prior column
		for key in ("model.latent_dim", "seed"):
			row[key] = int(row[key])
		for key in ("best_test_loss", "hole_rate", "hole_rate_se", "mismatch", "mismatch_se", "mismatch_loo",
		            "mi_over_log_n", "average_kl", "mutual_information", "mismatch_gmm", "mismatch_gmm_se"):
			row[key] = float(row[key]) if row.get(key) else math.nan  # GMM columns: missing in old summaries
	order = {name: i for i, name in enumerate(DATASET_NAMES)}
	prior_order = {name: i for i, name in enumerate(PRIOR_NAMES)}
	return sorted(rows, key=lambda r: (order.get(r["data.dataset"], 99), r["model.latent_dim"],
	                                   prior_order.get(r["prior"], 99), r["seed"]))


def mean_std(values: list[float]) -> tuple[float, float]:
	return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def summarize(rows: list[dict]) -> list[dict]:
	groups: dict[tuple, list[dict]] = {}
	for row in rows:
		groups.setdefault((row["data.dataset"], row["model.latent_dim"], row["prior"]), []).append(row)
	summary = []
	for (dataset, dim, prior), group in groups.items():
		entry = {"dataset": DATASET_NAMES.get(dataset, dataset), "latent_dim": dim,
		         "prior": PRIOR_NAMES.get(prior, prior), "seeds": len(group)}
		for key, name in (("best_test_loss", "test_loss"), ("hole_rate", "hole_rate"), ("mismatch", "mismatch"),
		                  ("mismatch_loo", "mismatch_loo"), ("mutual_information", "mutual_information"),
		                  ("mi_over_log_n", "mi_over_log_n"), ("average_kl", "average_kl"),
		                  ("mismatch_gmm", "mismatch_gmm")):
			entry[f"{name}_mean"], entry[f"{name}_std"] = mean_std([r[key] for r in group])
		summary.append(entry)
	return summary


def write_csv(path: Path, rows: list[dict]) -> None:
	with open(path, "w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=list(rows[0]))
		writer.writeheader()
		writer.writerows(rows)


def markdown(summary: list[dict], rows: list[dict]) -> str:
	lines = [
		"## Hole rate and prior–posterior mismatch",
		"",
		f"Mean ± standard deviation over {summary[0]['seeds']} seeds. Hole rate: share of prior samples with "
		"log q̂(z) < τ (q̂ from the training set, τ = 1st percentile on the test set). Mismatch (exact): "
		"KL(q_N(z) ‖ p(z)) of equation (3) for the mixture over the N training images, in nats; when "
		"I / log N ≈ 1 it equals average KL − log N and does not reflect the shape of the encoded data (†). "
		"Mismatch (GMM): KL of the population aggregate posterior, a lower bound from a Gaussian mixture "
		"fitted to the codes and evaluated on held-out test codes.",
		"",
		"| Dataset | d | Prior | Test loss | Hole rate (%) | Mismatch, GMM (nats) | Mismatch, exact (nats) | Avg. KL (nats) | I(x; z) (nats) | I / log N |",
		"|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
	]
	for s in summary:
		lines.append(
			f"| {s['dataset']} | {s['latent_dim']} | {s['prior']} | {s['test_loss_mean']:.1f} ± {s['test_loss_std']:.1f} "
			f"| {100 * s['hole_rate_mean']:.1f} ± {100 * s['hole_rate_std']:.1f} "
			f"| {s['mismatch_gmm_mean']:.2f} ± {s['mismatch_gmm_std']:.2f} "
			f"| {s['mismatch_mean']:.2f} ± {s['mismatch_std']:.2f}{' †' if s['mi_over_log_n_mean'] > 0.85 else ''} "
			f"| {s['average_kl_mean']:.2f} ± {s['average_kl_std']:.2f} "
			f"| {s['mutual_information_mean']:.2f} ± {s['mutual_information_std']:.2f} "
			f"| {s['mi_over_log_n_mean']:.2f} |")
	lines += [
		"",
		"## Per model",
		"",
		"± is the Monte Carlo standard error of the estimate (M = 20,000 samples).",
		"",
		"| Dataset | d | Prior | Seed | Test loss | Hole rate (%) | Mismatch, GMM (nats) | GMM K | Mismatch, exact (nats) | Leave-one-out mismatch | I / log N |",
		"|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
	]
	for r in rows:
		loo = f"{r['mismatch_loo']:.2f}" + (" *" if r["mi_over_log_n"] > 0.85 else "")
		lines.append(
			f"| {DATASET_NAMES.get(r['data.dataset'], r['data.dataset'])} | {r['model.latent_dim']} "
			f"| {PRIOR_NAMES.get(r['prior'], r['prior'])} | {r['seed']} "
			f"| {r['best_test_loss']:.1f} | {100 * r['hole_rate']:.2f} ± {100 * r['hole_rate_se']:.2f} "
			f"| {r['mismatch_gmm']:.3f} ± {r['mismatch_gmm_se']:.3f} | {r.get('gmm_components') or '-'} "
			f"| {r['mismatch']:.3f} ± {r['mismatch_se']:.3f} | {loo} | {r['mi_over_log_n']:.2f} |")
	lines += [
		"",
		"\\* I / log N close to 1: the mismatch is dominated by the small-scale part (every image in its own narrow "
		"cloud) and the leave-one-out estimate is strongly biased downwards (it can even be negative); do not "
		"interpret it. In 16 dimensions the density-based hole rate needs the classifier-based check.",
		"",
		"† I / log N > 0.85: the exact mismatch is dominated by average KL − log N; use the GMM mismatch.",
		"",
	]
	return "\n".join(lines)


def main() -> None:
	parser = argparse.ArgumentParser(description="Presentation tables from sweep_summary.csv.")
	parser.add_argument("--sweep-dir", type=Path, default=None, help="default: the output_dir of sweep.json")
	args = parser.parse_args()
	if args.sweep_dir is None:
		args.sweep_dir = Path(json.loads((HERE / "sweep.json").read_text(encoding="utf-8"))["output_dir"])
	sweep_dir = args.sweep_dir if args.sweep_dir.is_absolute() else HERE / args.sweep_dir
	rows = load(sweep_dir / "sweep_summary.csv")
	if not rows:
		raise SystemExit(f"no analysed runs in {sweep_dir / 'sweep_summary.csv'}")
	summary = summarize(rows)

	write_csv(sweep_dir / "results_summary.csv", summary)
	write_csv(sweep_dir / "results_per_model.csv", [{
		"dataset": DATASET_NAMES.get(r["data.dataset"], r["data.dataset"]), "latent_dim": r["model.latent_dim"],
		"prior": PRIOR_NAMES.get(r["prior"], r["prior"]), "seed": r["seed"], "test_loss": r["best_test_loss"], "hole_rate": r["hole_rate"],
		"hole_rate_se": r["hole_rate_se"], "mismatch": r["mismatch"], "mismatch_se": r["mismatch_se"],
		"mismatch_loo": r["mismatch_loo"], "mi_over_log_n": r["mi_over_log_n"], "average_kl": r["average_kl"],
		"mismatch_gmm": r["mismatch_gmm"], "mismatch_gmm_se": r["mismatch_gmm_se"],
		"gmm_components": r.get("gmm_components", ""),
	} for r in rows])
	text = markdown(summary, rows)
	(sweep_dir / "results_table.md").write_text(text, encoding="utf-8")
	print(text)
	for name in ("results_table.md", "results_summary.csv", "results_per_model.csv"):
		print(f"saved {sweep_dir / name}")


if __name__ == "__main__":
	main()
