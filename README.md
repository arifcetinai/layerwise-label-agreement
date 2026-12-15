# Layer-Wise Label Agreement for Detecting Noisy Labels

This project investigates when and why layer-wise label agreement improves label error detection using frozen vision transformers. It evaluates layer aggregation, detector selection through injected label noise, and fundamental limitations of neighbour-based detection across 603 runs, 11 image datasets, and 3 pretrained backbones.

CS480 course project, University of Waterloo (Fall 2026), by Arif Cetin.

[Paper (PDF)](report/report.pdf)

## Files

| file | content |
|---|---|
| `01_layer_analysis.ipynb` | label agreement in every layer, equicorrelation model, linear probes |
| `02_detector_evaluation.ipynb` | detectors fitted on injected flips, multi-backbone combiners, WANN and SimiFeat |
| `03_injection_analysis.ipynb` | injected flips vs. real errors, controlled failure cases |
| `04_results.ipynb` | all tables and the figure of the paper |
| `methods.py` | agreement scores, detectors, injection, statistics |
| `data.py` | images, labels and runs (also downloads datasets and generates noise) |
| `features.py` | feature extraction and k-NN graphs (written to `CACHE_DIR`) |
| `baselines.py` | runs WANN and SimiFeat from their official code |
| `runs.csv` | the 603 runs; column `protocol` marks the pre-registered and Food-101N runs |
| `requirements.txt` | Python dependencies |
| `labels/` | label vectors not generated from a seed (CIFAR-N, real test errors, Food-101N, instance-dependent noise) |
| `results/` | per-run outputs of notebooks 01-03 |
| `results/tables/` | summary tables produced by notebook 04 |
| `report/` | LaTeX source, figure and `report.pdf` |

## Setup

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt jupyter
python data.py download
python data.py food101n /path/to/food101n.zip
export CACHE_DIR=/path/to/cache
python features.py all
```

- CIFAR-10/100 are downloaded automatically.
- Download MedMNIST v2 from [Zenodo](https://zenodo.org/records/10519652) into `data/medmnist/` (Blood, Derma and PathMNIST at 64 px; Blood and DermaMNIST at 28 px).
- Download [Food-101N](https://www.kaggle.com/datasets/kuanghueilee/food-101n) from Kaggle.
- Clone [WANN](https://github.com/francescodisalvo05/wann-noisy-labels) (commit `8797ea0`) and [SimiFeat](https://github.com/UCSC-REAL/SimiFeat) (commit `534af48`) into `../external/`.
- Allow approximately 45 GB of free space for the feature cache.

Run notebooks 01–04 in order using the same `CACHE_DIR`. Notebooks 01 and 02 skip completed runs; move the existing results aside to reproduce all experiments from scratch.

## AI-use disclosure

AI assistants (ChatGPT and Claude) were used as follows:

- **Literature search:** help finding related work.
- **Code:** minor edits and debugging. Generated code was used only for:
  - dataset-specific loading, preparation and integration code used when extending the benchmark to additional datasets;
  - the plotting code for the figure in `04_results.ipynb` (`report/figures/mechanism.pdf`).
- **Report:** grammar correction and improving readability.

The research questions, methodology, experiments, analysis and conclusions are the author's own, and the author is
responsible for all content.
