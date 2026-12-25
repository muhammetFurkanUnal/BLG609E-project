# Shaping the Latent Space

Does the prior–posterior mismatch explain holes and clustering in variational autoencoders?
Course project for BLG 609E by Muhammet Furkan Ünal.

Four priors (standard normal, Student-t, mixture of Gaussians, VampPrior) are trained with the same encoder,
decoder and training procedure on MNIST and Fashion-MNIST, with 2 and 16 latent dimensions and three seeds: 48
models. For every model the mismatch KL(q(z) ‖ p(z)) is estimated and compared with hole rates, clustering,
interpolation and memorisation.

- **Final report:** [report/report.pdf](report/report.pdf)
- **Plan and hypotheses:** [report/proposal.pdf](report/proposal.pdf)
- **All numbers:** [results/](results/)

## Layout

| Path | Content |
|---|---|
| `report/` | proposal, final report and its LaTeX source; `figures/` and `tables/` are generated |
| `results/` | `metrics_per_model.csv`, `metrics_summary.csv`, `hypotheses.json`, `stability.json` (generated) |
| `train/MNIST_VAE/` | the study: model, priors, training, sweep of 48 runs |
| `train/MNIST_VAE/analysis/` | estimators (`holes.py`, `gmm_mismatch.py`), metric suite (`evaluate.py`), its checks (`check_metrics.py`), report output (`make_report.py`) |
| `train/CLASSIFIER/` | the evaluation classifiers (one per dataset) |
| `train/MNIST_VAE_5CLASS/` | early side experiment on five digits, not part of the report |
| `scripts/gpu_test.py` | checks that PyTorch sees the GPU |

Checkpoints and logs go to `outputs/` folders and are not tracked; `data/` is downloaded on first use.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cd train/CLASSIFIER && python train.py          # classifiers
cd ../MNIST_VAE
python run_sweep.py                             # 48 VAEs + hole rate and mismatch; can be stopped and resumed
python analysis/evaluate.py                     # all other metrics and the post-hoc analyses
python analysis/evaluate.py --stability         # E1: stability of the estimators
python analysis/check_metrics.py                # optional: compares the metrics with reference implementations
python analysis/make_report.py                  # results/, report/tables/, report/figures/

cd ../../report                                 # needs a TeX distribution, e.g. BasicTeX
pdflatex report && bibtex report && pdflatex report && pdflatex report
```

Measured on an Apple M4 MacBook Air: classifiers 7 min, metric suite about 30 min (two processes). The settings of
the sweep are in `train/MNIST_VAE/config.json` and `sweep.json`.
