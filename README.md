# Machine Learning Final Project: Comparing Models on Three Tasks

| Member | Student ID | Responsible for |
| --- | --- | --- |
| 莊明達 | 4112056045 | Part A: Image classification on CIFAR-10 |
| 鄭仲軒 | 4112056048 | Part B: House price regression; Part C: Temperature forecasting |

The report is [`report/ML_final_report.pdf`](report/ML_final_report.pdf).

## AI assistance

Parts B and C were produced with substantial help from Claude Code (Anthropic, model Claude Opus 5.5), used by 鄭仲軒. Claude Code wrote most of the code in `part_b_housing.ipynb` and `part_c_climate.ipynb`, ran the experiments and drafted most of the report text. It also wrote `predict.py`, `requirements.txt` and this README. Part A (`part_a.ipynb`, `rocket2d.py`) is by 莊明達. See the AI assistance statement in the report.

## Files

| Path | Content |
| --- | --- |
| `part_a.ipynb` | Part A (A1-A4): traditional models, MLP, CNN, evaluation, clustering; then refits the two final models on all training images |
| `rocket2d.py` | Rocket2D feature transform used by Part A. A copy is kept in `models/`, because loading the Part A traditional model needs it |
| `part_b_housing.ipynb` | Part B: six regression models on California Housing |
| `part_c_climate.ipynb` | Part C: Linear Regression, Simple RNN, LSTM and GRU on Jena Climate |
| `predict.py` | Runs the four final models on the hidden test set |
| `models/` | The four final models, their preprocessing, and `rocket2d.py` (see below) |
| `requirements.txt` | Package versions (Python 3.13) |
| `pyproject.toml`, `uv.lock`, `.python-version` | uv project files of the development environment (Part A); `requirements.txt` is the CPU-only list for running `predict.py` |
| `selfcheck_data/` | 200-sample slices of our held-out test sets in the hidden-set format (`id`, `X`), plus their labels (`*_y_for_check.npy`) |
| `figures/` | Figures of Parts B and C (written by the notebooks) |
| `report/` | The PDF report; Part A figures and comparison table (written by `part_a.ipynb`) |
| `results/` | Saved Part C hyperparameter-search results, so the notebook can be re-run without repeating the search |

## Setup

Python 3.13. With pip:

```bash
python3.13 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

or with uv: `uv venv --python 3.13 && uv pip install -r requirements.txt`.

To re-run the experiments, put the TA's data files in `student_dataset/` next to this README:
`student_dataset/cifar_train.npz`, `student_dataset/housing_train.npz`, `student_dataset/climate_train.npz`.
`predict.py` does not need them.

## Reproducing the experiments

All random processes use seed 42. Run each part from this folder.

| Part | Command | Time | Writes |
| --- | --- | --- | --- |
| A | run all cells of `part_a.ipynb` | training times are listed in `report/part_a.md` (the CNN alone takes about 6.5 min on an NVIDIA GTX 1650 Ti, and is trained twice: on the train split, then on all images); uses CUDA if available, otherwise CPU, which is much slower | `models/cifar_*`, `report/figures/a*.png`, `report/a3_comparison.csv` |
| B | run all cells of `part_b_housing.ipynb` | about 1 min | `models/housing_model.joblib`, `figures/partB_*.png`, `selfcheck_data/housing_*` |
| C | run all cells of `part_c_climate.ipynb` | about 40 min on a 12-core CPU; set `RUN_SEARCH = False` in Section 4 to load `results/` instead (a few minutes) | `models/climate_*`, `figures/partC_*.png`, `results/partC_*.pkl`, `selfcheck_data/climate_*` |

Re-running a part overwrites its final models in `models/`.

## Prediction script

```bash
python predict.py --data-dir <folder> --out-dir <output folder>
```

It reads `cifar_hidden_X.npz`, `housing_hidden_X.npz` and `climate_hidden_X.npz` from `<folder>` and writes
`pred_cifar_classical.csv`, `pred_cifar_cnn.csv`, `pred_housing.csv` and `pred_climate.csv` (header `id,pred`) to
`<output folder>`. Classification predictions are class indices 0-9; regression predictions are in the original units
(100,000 USD for house prices, °C for temperature). The script only loads the saved models; it does not retrain or
select models. It runs on CPU (no GPU needed) in under a minute. Each task runs separately, so a failure in one task
does not stop the other files.

Self-check (writes four CSV files of 200 rows each):

```bash
python predict.py --data-dir selfcheck_data --out-dir selfcheck_out
```

This was tested in a fresh environment built from `requirements.txt`, in a folder that contained only `predict.py`,
`models/`, `requirements.txt` and the data files, as the instructions require.

## Final models

| Benchmark item | File(s) in `models/` | Model | Held-out test result |
| --- | --- | --- | --- |
| CIFAR-10 traditional model | `cifar_classical_full.joblib` | Rocket2D → StandardScaler → LogisticRegression (C = 0.1), refit on all 58,000 training images | accuracy 0.643* |
| CIFAR-10 CNN | `cifar_cnn_full.pt` | 6-conv VGG-style CNN (PyTorch state dict + channel statistics), refit on all 58,000 training images | accuracy 0.912* |
| House price model | `housing_model.joblib` | StandardScaler → RandomForestRegressor (200 trees) | RMSE 0.494 (100,000 USD) |
| Temperature model | `climate_gru.keras`, `climate_preprocess.npz` | GRU (128 units, recurrent dropout 0.3) | RMSE 3.252 °C |

\* The CIFAR-10 models are refit on all the data, so they have no held-out score. These are the test accuracies of the same
settings trained on the train split only (`cifar_classical.joblib`, `cifar_cnn.pt`, also in `models/`).

Hyperparameters are listed in the appendix of the report.
