# %%
import numpy as np
import torch
import torch.nn as nn

main = lambda: None
SEED = 42


# %%[markdown]
# # Part A: CIFAR-10 Classification

# %%[markdown]
# ## A1. Traditional models (How well can traditional methods do?)
# 1. Data split (train / validation / held-out test; ratios are up to you; use stratified sampling and fix the seed) and pixel standardization. You may flatten the images into vectors, or apply PCA first to shorten training time.
# 2. **Five required models**: Logistic Regression (multiclass), KNN, RBF-SVM, Random Forest, and one Boosting method (AdaBoost or Gradient Boosting).
# 3. Tune hyperparameters with K-fold Cross Validation and Grid Search. Tune at least `C` and `gamma` for SVM and `k` for KNN.
# 4. Ensemble experiment, choose one:
#    * (a) Hard / Soft Voting over 3 models, and compare the two.
#    * (b) Implement Bagging, and compare the Out-of-Bag score with the validation score.

# %%
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV as GridCV
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, FunctionTransformer as FT
from sklearn.pipeline import make_pipeline
from sklearn.base import BaseEstimator, ClassifierMixin, clone

D_cifar = np.load("student_dataset/cifar_train.npz")
X_cifar, y_cifar = D_cifar["X"].astype(np.float32) / 255, D_cifar["y"]  # pixel standardize

# 1. Data splits - stratified
idxs = np.arange(X_cifar.shape[0])
i_train, _i_t = train_test_split(idxs, test_size=0.4, stratify=y_cifar, random_state=SEED)
i_val, i_test = train_test_split(_i_t, test_size=0.5, stratify=y_cifar[_i_t], random_state=SEED)
print(f"Data split: {i_train.size=}  {i_val.size=}  {i_test.size=}")
del _i_t

# 2. Five required models / 3. Tune hyperparameters
from typing import TypedDict
from sklearn.linear_model import LogisticRegression as LogReg
from sklearn.neighbors import KNeighborsClassifier as KNN
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier as RF,
    HistGradientBoostingClassifier as HGBC,
    VotingClassifier as VotingC,
    BaggingClassifier as BaggingC,
)
from sklearn.kernel_approximation import Nystroem
from rocket2d import Rocket2D


class Result(TypedDict):
    accuracy: float
    macro_f1: float
    train_t: float
    eval_t: float


# hyperparams:
# knn - k
# svm - C, gamma


def tf_flat():
    return FT(lambda a: a.reshape(a.shape[0], -1))


def subsample_stratified(X, y, n: int, random_state=SEED):
    if n >= len(y):
        return X, y
    idx, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=random_state)
    return X[idx], y[idx]


class SubsampleGridCV(ClassifierMixin, BaseEstimator):
    """Grid search on a small stratified subsample, then refit the best params once on a larger one.

    For estimators whose fit cost grows super-linearly (e.g. RBF-SVC), this avoids paying the full-size
    cost for every (params x fold) combination. `n_refit=None` refits on all the data.
    """

    def __init__(self, estimator, param_grid, n_subsample=2000, n_refit=None, cv=None, n_jobs=-1, random_state=SEED):
        self.estimator = estimator
        self.param_grid = param_grid
        self.n_subsample = n_subsample
        self.n_refit = n_refit
        self.cv = cv
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        Xs, ys = subsample_stratified(X, y, self.n_subsample, self.random_state)
        self.search_ = GridCV(self.estimator, self.param_grid, cv=self.cv, n_jobs=self.n_jobs, refit=False).fit(Xs, ys)
        self.best_params_ = self.search_.best_params_
        Xr, yr = (X, y) if self.n_refit is None else subsample_stratified(X, y, self.n_refit, self.random_state)
        self.best_estimator_ = clone(self.estimator).set_params(**self.best_params_).fit(Xr, yr)
        self.classes_ = self.best_estimator_.classes_
        return self

    def predict(self, X):
        return self.best_estimator_.predict(X)


cv = StratifiedKFold(shuffle=True, random_state=SEED)
svc_gammas = np.array([0.1, 1, 10]) / 128

models = {
    "logreg": make_pipeline(Rocket2D(random_state=SEED), StandardScaler(), LogReg(C=0.1, tol=1e-3, max_iter=500, random_state=SEED)),
    "knn": make_pipeline(tf_flat(), StandardScaler(), PCA(128), GridCV(KNN(), {"n_neighbors": [1, 3, 5, 7, 9]}, cv=cv)),
    "svm": make_pipeline(
        tf_flat(),
        StandardScaler(),
        PCA(128),
        SubsampleGridCV(SVC(cache_size=1000, random_state=SEED), {"C": [0.1, 1, 10], "gamma": svc_gammas}, n_refit=10_000, cv=cv),
    ),
    "rf": make_pipeline(Rocket2D(random_state=SEED), RF(n_jobs=-1, random_state=SEED)),
    "gbm": make_pipeline(Rocket2D(random_state=SEED), HGBC(max_features=0.8, max_bins=15, random_state=SEED)),
}
results: dict[str, Result] = {}

# 3. fitting & tuning
from time import perf_counter
from sklearn.metrics import accuracy_score, f1_score


def evaluate(model, train_t: float) -> Result:
    t = perf_counter()
    y_true, y_pred = y_cifar[i_val], model.predict(X_cifar[i_val])
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 3),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 3),  # type: ignore
        "train_t": round(train_t, 3),
        "eval_t": round(perf_counter() - t, 3),
    }


print("\nBegin training individual models")
for model_name, model in models.items():
    print(f"  Training {model_name}")
    t1 = perf_counter()
    model.fit(X_cifar[i_train], y_cifar[i_train])
    results[model_name] = evaluate(model, perf_counter() - t1)
    print(f"    Results: {results[model_name]}")

# 4. Ensemble Experiment
voting = make_pipeline(
    Rocket2D(random_state=SEED),
    StandardScaler(),
    VotingC(
        [
            ("logreg", LogReg(C=0.1, tol=1e-3, max_iter=500, random_state=SEED)),
            ("rf", RF(n_jobs=-1, random_state=SEED)),
            ("gbm", HGBC(max_features=0.8, max_bins=15, random_state=SEED)),
        ],
        voting="soft",
    ),
)
print("\nBegin training voting ensemble")
t1 = perf_counter()
voting.fit(X_cifar[i_train], y_cifar[i_train])
voting_train_t = perf_counter() - t1
for mode in ("hard", "soft"):
    voting.set_params(votingclassifier__voting=mode)
    results[f"voting_{mode}"] = evaluate(voting, voting_train_t)
    print(f"  {mode.capitalize()} voting: {results[f'voting_{mode}']}")

# Hard voting takes the majority of predicted labels (ties -> lowest label); soft voting averages the
# predicted class probabilities, so a confident member can outvote two unsure ones.
_r = results
print(
    f"\nSoft - Hard voting: accuracy {_r['voting_soft']['accuracy'] - _r['voting_hard']['accuracy']:+.3f}, "
    f"macro F1 {_r['voting_soft']['macro_f1'] - _r['voting_hard']['macro_f1']:+.3f}; "
    f"best single member accuracy {max(_r[m]['accuracy'] for m in ('logreg', 'rf', 'gbm')):.3f}"
)
del _r


# %%[markdown]
# ## A2. Neural networks (How much better are neural networks than traditional methods?)
# 1. **MLP** (a fully connected Neural Network: layers of neurons, with an input layer, hidden layers and an output layer): at least 2 hidden layers, with a Softmax output layer. Use "ReLU + Adam" as the baseline and run two comparisons, each changing only one condition: replace ReLU with Sigmoid, and replace Adam with SGD. Plot the training / validation curves of the comparisons and briefly describe the differences.
# 2. **CNN**: design a network with Conv + ReLU + Pooling + Fully Connected + Softmax, with at least 2 convolutional layers. Plot the training / validation loss and accuracy curves.
