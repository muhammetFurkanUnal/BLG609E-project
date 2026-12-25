"""Train every configuration of a sweep (a grid of settings) one after the other.

    cd train/MNIST_VAE
    python run_sweep.py --dry-run           # list the runs and their state, train nothing
    python run_sweep.py                     # train every unfinished run, then analyse it (hole analysis)
    python run_sweep.py --analyze-only      # no training: analyse the finished runs that have no analysis yet
    python run_sweep.py --analyze-only --reanalyze   # ... and redo existing analyses
    python run_sweep.py --no-analysis       # train only
    python run_sweep.py --only mnist_d2_s1  # only the named run(s) (combines with the options above)
    python run_sweep.py --sweep other.json  # another sweep file (default: sweep.json)

The sweep file (sweep.json) holds only what changes between runs; everything else comes from
config.json:

    "grid":       every combination of these values is one run (dotted config keys); a value can be a
                  whole section, e.g. "model.prior": [{"type": "standard_normal"}, {"type": "mog", "components": 10}]
    "overrides":  fixed changes for all runs of the sweep, e.g. {"training.num_epochs": 50}
    "run_name":   folder name of a run, filled from its config, e.g.
                  "{model.prior.type}_{data.dataset}_d{model.latent_dim}_s{seed}"
    "output_dir": where the run folders go (relative to this folder)
    "analysis":   settings of the hole analysis (analysis/holes.py) that runs after training:
                  {"checkpoint": "best", "m": 20000, "seed": 0, "checks": "quick"}; "checks": "full" adds
                  the slow stability check of E1, "none" skips the sanity checks; "plots": true also
                  writes the figures of test.py (scatter / PCA, interpolation, prior samples, ...)

Every run has a fixed folder, <output_dir>/<run_name>/, so the script can be stopped and started
again at any time: finished runs are skipped and an interrupted run continues from its last epoch.
A run whose saved config.json differs from the current one is not touched (it is reported as
"config changed"); delete or rename its folder to train it again.

The analysis of a run is written to <run>/analysis/<checkpoint>/: holes/ (holes.json, holes.log,
figures) and the figures of test.py. Each part counts as done when its file (holes.json,
interpolation.png) is newer than the checkpoint; a checkpoint that changed later (a resumed run) is
analysed again.

After every run, <output_dir>/sweep_summary.csv is rewritten with the state of all runs and, for the
analysed ones, hole rate, mismatch (equation (3)), leave-one-out mismatch, I / log N, average KL and
the GMM mismatch (population aggregate posterior, analysis/gmm_mismatch.py):
one row per model, the table behind the HR-vs-mismatch plot.
"""

import argparse
import csv
import itertools
import json
import sys
import time
import traceback
from pathlib import Path

import torch

from config import Config, flatten, get_config, with_overrides
from train import train

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "analysis"))
from holes import run_hole_analysis  # noqa: E402  (analysis/ is not a package)
from test import run_visual_analysis  # noqa: E402

ANALYSIS_DEFAULTS = {"checkpoint": "best", "m": 20000, "seed": 0, "checks": "quick", "plots": True,
                     "gmm_components": [1, 5, 10, 25, 50, 100, 200]}  # [] skips the GMM mismatch
# columns of sweep_summary.csv taken from holes.json -> results
RESULT_COLUMNS = {
	"hole_rate": "hole_rate_mc", "hole_rate_se": "hole_rate_mc_se",
	"mismatch": "mismatch_kl", "mismatch_se": "mismatch_kl_se",
	"mismatch_loo": "mismatch_kl_leave_one_out", "mi_over_log_n": "mi_over_log_n",
	"average_kl": "average_kl_mc", "mutual_information": "mutual_information",
	"mismatch_gmm": "mismatch_kl_gmm", "mismatch_gmm_se": "mismatch_kl_gmm_se", "gmm_components": "gmm_components",
}


def resolve(path: Path) -> Path:
	return path if path.is_absolute() else HERE / path


def load_sweep(path: Path) -> dict:
	sweep = json.loads(path.read_text(encoding="utf-8"))
	missing = {"output_dir", "run_name", "grid"} - set(sweep)
	if missing:
		raise SystemExit(f"{path}: missing keys {sorted(missing)}")
	return sweep


def build_runs(sweep: dict, base: Config) -> list[dict]:
	"""One entry per combination of the grid: {"name", "config", "run_dir"}."""
	base = with_overrides(base, sweep.get("overrides", {}))
	keys = list(sweep["grid"])
	runs = []
	for values in itertools.product(*(sweep["grid"][key] for key in keys)):
		cfg = with_overrides(base, dict(zip(keys, values)))
		# "{data.dataset}" reads cfg.data.dataset: every top-level section is passed by name
		name = sweep["run_name"].format(**{field: getattr(cfg, field) for field in Config.model_fields})
		runs.append({"name": name, "config": cfg, "run_dir": resolve(Path(sweep["output_dir"])) / name})
	names = [run["name"] for run in runs]
	duplicates = sorted({name for name in names if names.count(name) > 1})
	if duplicates:
		raise SystemExit(f"run_name gives the same folder to several runs: {duplicates}; add the grid keys to it")
	return runs


def config_difference(run: dict) -> dict[str, tuple]:
	"""Fields where the config.json saved in the run folder differs from the current config."""
	saved_path = run["run_dir"] / "config.json"
	if not saved_path.is_file():
		return {}
	saved = flatten(json.loads(saved_path.read_text(encoding="utf-8")))
	current = flatten(run["config"].model_dump(mode="json"))
	return {key: (saved.get(key), current.get(key)) for key in sorted(set(saved) | set(current))
	        if saved.get(key) != current.get(key)}


def run_state(run: dict) -> tuple[str, int, float | None]:
	"""(state, epochs done, best test loss) of a run, from its checkpoints/last.pt.

	state: "new", "partial", "done" or "config changed".
	"""
	if config_difference(run):
		return "config changed", 0, None
	last = run["run_dir"] / "checkpoints" / "last.pt"
	if not last.is_file():
		return "new", 0, None
	state = torch.load(last, map_location="cpu", weights_only=True)
	epochs = state["epoch"] + 1
	total = run["config"].training.num_epochs
	return ("done" if epochs >= total else "partial"), epochs, state["best_test_loss"]


def analysis_settings(sweep: dict) -> dict:
	settings = {**ANALYSIS_DEFAULTS, **sweep.get("analysis", {})}
	unknown = set(settings) - set(ANALYSIS_DEFAULTS)
	if unknown:
		raise SystemExit(f"unknown analysis settings in the sweep file: {sorted(unknown)}")
	return settings


def analysis_paths(run: dict, settings: dict) -> tuple[Path, Path]:
	"""(checkpoint, holes.json) of a run."""
	checkpoint = run["run_dir"] / "checkpoints" / f"{settings['checkpoint']}.pt"
	return checkpoint, run["run_dir"] / "analysis" / settings["checkpoint"] / "holes" / "holes.json"


def part_state(checkpoint: Path, marker: Path) -> str:
	""""done", "stale" (the checkpoint changed after the analysis), "missing" or "-" (no checkpoint yet)."""
	if not checkpoint.is_file():
		return "-"
	if not marker.is_file():
		return "missing"
	return "done" if marker.stat().st_mtime >= checkpoint.stat().st_mtime else "stale"


def analysis_parts(run: dict, settings: dict) -> dict[str, str]:
	"""State of each part of the analysis: {"holes": ..., "plots": ...} (plots only if enabled)."""
	checkpoint, holes_json = analysis_paths(run, settings)
	parts = {"holes": part_state(checkpoint, holes_json)}
	if settings["plots"]:
		parts["plots"] = part_state(checkpoint, holes_json.parent.parent / "interpolation.png")
	return parts


def analysis_state(run: dict, settings: dict) -> str:
	"""The state of the whole analysis: the least finished of its parts."""
	states = set(analysis_parts(run, settings).values())
	for state in ("-", "missing", "stale"):
		if state in states:
			return state
	return "done"


def analysis_results(run: dict, settings: dict) -> dict:
	_, holes_json = analysis_paths(run, settings)
	if analysis_parts(run, settings)["holes"] != "done":
		return {}
	return json.loads(holes_json.read_text(encoding="utf-8"))["results"]


def analyze(run: dict, settings: dict, redo: bool = False) -> None:
	"""Run the parts of the analysis that are missing or stale (all of them with redo)."""
	checkpoint, _ = analysis_paths(run, settings)
	parts = {name: redo or state != "done" for name, state in analysis_parts(run, settings).items()}
	print(f"\n=== analysis of {run['name']} ({checkpoint.name}): "
	      f"{', '.join(name for name, todo in parts.items() if todo)}")
	start = time.time()
	if parts["holes"]:
		run_hole_analysis(checkpoint, m=settings["m"], seed=settings["seed"], checks=settings["checks"],
		                  gmm_components=tuple(settings["gmm_components"]))
	if parts.get("plots"):
		run_visual_analysis(checkpoint)
	print(f"=== analysis of {run['name']} finished in {(time.time() - start) / 60:.1f} min")


def config_value(cfg: Config, key: str) -> str | int | float:
	"""The value of a dotted config key for the summary table; a section (e.g. "model.prior") as compact JSON."""
	value = cfg.model_dump(mode="json")
	for part in key.split("."):
		value = value[part]
	return json.dumps(value, sort_keys=True, separators=(",", ":")) if isinstance(value, dict) else value


def write_summary(runs: list[dict], sweep: dict, keys: list[str]) -> Path:
	path = resolve(Path(sweep["output_dir"])) / "sweep_summary.csv"
	path.parent.mkdir(parents=True, exist_ok=True)
	with open(path, "w", newline="", encoding="utf-8") as f:
		writer = csv.writer(f)
		settings = analysis_settings(sweep)
		writer.writerow(["name", "prior", *keys, "state", "epochs", "best_test_loss", "analysis", *RESULT_COLUMNS,
		                 "run_dir"])
		for run in runs:
			state, epochs, best = run_state(run)
			results = analysis_results(run, settings)
			writer.writerow([run["name"], run["config"].model.prior.type,
			                 *(config_value(run["config"], key) for key in keys), state, epochs,
			                 "" if best is None else f"{best:.4f}", analysis_state(run, settings),
			                 *(f"{results[field]:.6g}" if field in results else "" for field in RESULT_COLUMNS.values()),
			                 run["run_dir"]])
	return path


def print_table(runs: list[dict], settings: dict) -> None:
	width = max([24, *(len(run["name"]) for run in runs)])
	print(f"{'run':<{width}} {'state':<15} {'epochs':>7} {'test loss':>10}  {'analysis':<8} {'HR':>7} {'mismatch':>9} "
	      f"{'mm (LOO)':>9} {'I/logN':>7} {'mm (GMM)':>9}")
	for run in runs:
		state, epochs, best = run_state(run)
		total = run["config"].training.num_epochs
		r = analysis_results(run, settings)
		cells = ([f"{r['hole_rate_mc']:.2%}", f"{r['mismatch_kl']:.3f}", f"{r['mismatch_kl_leave_one_out']:.3f}",
		          f"{r['mi_over_log_n']:.2f}", f"{r['mismatch_kl_gmm']:.3f}" if "mismatch_kl_gmm" in r else "-"]
		         if r else ["-"] * 5)
		print(f"{run['name']:<{width}} {state:<15} {f'{epochs}/{total}':>7} {'-' if best is None else f'{best:.4f}':>10}  "
		      f"{analysis_state(run, settings):<8} {cells[0]:>7} {cells[1]:>9} {cells[2]:>9} {cells[3]:>7} {cells[4]:>9}")
		for key, (saved, current) in config_difference(run).items():
			print(f"    {key}: saved {saved!r}, now {current!r}")


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Train every configuration of a sweep file.")
	parser.add_argument("--sweep", type=Path, default=Path("sweep.json"), help="sweep file (default sweep.json)")
	parser.add_argument("--only", nargs="+", metavar="NAME", help="train only these runs")
	parser.add_argument("--dry-run", action="store_true", help="list the runs and their state, train nothing")
	parser.add_argument("--analyze-only", action="store_true", help="no training: analyse finished runs")
	parser.add_argument("--no-analysis", action="store_true", help="train only, no hole analysis")
	parser.add_argument("--reanalyze", action="store_true", help="redo analyses that are already done")
	parser.add_argument("--stop-on-error", action="store_true", help="stop at the first failed run (default: go on)")
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	if args.analyze_only and args.no_analysis:
		raise SystemExit("--analyze-only and --no-analysis exclude each other")
	sweep = load_sweep(resolve(args.sweep))
	keys = list(sweep["grid"])
	settings = analysis_settings(sweep)
	runs = build_runs(sweep, get_config())
	if args.only:
		unknown = set(args.only) - {run["name"] for run in runs}
		if unknown:
			raise SystemExit(f"unknown run names: {sorted(unknown)}")
		runs = [run for run in runs if run["name"] in args.only]

	print(f"sweep {sweep.get('name', args.sweep.stem)}: {len(runs)} runs, grid {sweep['grid']}, "
	      f"overrides {sweep.get('overrides', {})}, analysis {settings}")
	print_table(runs, settings)
	if args.dry_run:
		return

	def needs_analysis(run: dict) -> bool:
		if args.no_analysis or run_state(run)[0] != "done":
			return False
		state = analysis_state(run, settings)
		return state in ("missing", "stale") or (args.reanalyze and state == "done")

	failed = []

	def attempt(label: str, job) -> bool:
		"""Run job(); on an error print it, remember it and go on (unless --stop-on-error)."""
		try:
			job()
			return True
		except KeyboardInterrupt:
			print(f"\ninterrupted during {label}; run the script again to continue")
			write_summary(runs, sweep, keys)
			sys.exit(130)
		except Exception:
			traceback.print_exc()
			failed.append(label)
			if args.stop_on_error:
				write_summary(runs, sweep, keys)
				sys.exit(1)
			return False

	if not args.analyze_only:
		todo = [run for run in runs if run_state(run)[0] in ("new", "partial")]
		for i, run in enumerate(todo, 1):
			print(f"\n=== [{i}/{len(todo)}] {run['name']} -> {run['run_dir']}")
			start = time.time()
			if attempt(f"training {run['name']}", lambda: train(run["config"], run_dir=run["run_dir"])):
				print(f"=== {run['name']} trained in {(time.time() - start) / 60:.1f} min")
				if needs_analysis(run):  # analyse right away, so an interrupted sweep keeps its analyses
					attempt(f"analysis {run['name']}", lambda: analyze(run, settings, args.reanalyze))
			write_summary(runs, sweep, keys)

	# runs trained earlier (or in a sweep without analysis) that still have none
	for run in [run for run in runs if needs_analysis(run)]:
		attempt(f"analysis {run['name']}", lambda: analyze(run, settings, args.reanalyze))
		write_summary(runs, sweep, keys)

	print()
	print_table(runs, settings)
	print(f"summary: {write_summary(runs, sweep, keys)}")
	if failed:
		print(f"failed: {failed}")
		sys.exit(1)


if __name__ == "__main__":
	main()
