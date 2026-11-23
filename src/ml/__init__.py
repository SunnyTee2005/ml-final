# %%
import sys, os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

main = lambda: None
SEED = 42
if "src" in os.getcwd():  # ran as notebook
    p = str(Path().absolute().parents[1])
    os.chdir(p)
    sys.path.insert(0, p)

# %%[markdown]
# # Part A: CIFAR-10 Classification

# %%[markdown]
# ## **A1. Traditional models** (How well can traditional methods do?)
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
from sklearn.linear_model import LogisticRegressionCV as LogRegCV
from sklearn.neighbors import KNeighborsClassifier as KNN
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier as RF,
    HistGradientBoostingClassifier as HGBC,
    VotingClassifier as VotingC,
    BaggingClassifier as BaggingC,
)


class Result(TypedDict):
    accuracy: float
    macro_f1: float
    train_t: float
    eval_t: float


# hyperparams:
# knn - k
# svm - C, gamma
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.kernel_approximation import RBFSampler


def tf_flat():
    return FT(lambda a: a.reshape(a.shape[0], -1))


def subsample_stratified(X, y, n: int, random_state=SEED):
    if n >= len(y):
        return X, y
    idx, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=random_state)
    return X[idx], y[idx]


class SubsampledFit(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator, n: int = 5000, random_state=SEED):
        self.estimator, self.n, self.random_state = estimator, n, random_state

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(*subsample_stratified(X, y, self.n, self.random_state))
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)


cv = StratifiedKFold(shuffle=True, random_state=SEED)

models = {
    "logreg": make_pipeline(
        tf_flat(),
        # StandardScaler(),
        RBFSampler(gamma=1 / 3072, n_components=512, random_state=SEED),
        LogRegCV(scoring="neg_log_loss", l1_ratios=(0.0,), n_jobs=-1, random_state=SEED),
    ),
    # "knn": make_pipeline(tf_flat(), StandardScaler(), PCA(64), GridCV(KNN(), {"n_neighbors": [1, 3, 5, 7, 9]}, cv=cv)),
    # "svm": make_pipeline(
    #     tf_flat(),
    #     StandardScaler(),
    #     PCA(128),
    #     SubsampledFit(GridCV(SVC(cache_size=4000, random_state=SEED), {"C": np.logspace(-3, 3, 5), "gamma": np.logspace(-3, 3, 5)}, cv=cv)),
    # ),
    # "rf": make_pipeline(tf_flat(), RF(max_samples=0.7, n_jobs=-1, random_state=SEED)),
    # "gbm": make_pipeline(tf_flat(), HGBC(max_iter=2000, max_features=0.7, max_depth=6, max_bins=63, random_state=SEED)),
}
results: dict[str, Result] = {}

# 3. fitting & tuning
from time import perf_counter
from sklearn.metrics import accuracy_score, f1_score

print("\nBegin training individual models")
for model_name, model in models.items():
    print(f"  Training {model_name}")
    t1 = perf_counter()
    model.fit(X_cifar[i_train], y_cifar[i_train])
    t2 = perf_counter()
    y_true, y_pred = y_cifar[i_val], model.predict(X_cifar[i_val])
    results[model_name] = {
        "accuracy": round(accuracy_score(y_true, y_pred), 3),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 3),  # type: ignore
        "train_t": round(t2 - t1, 3),
        "eval_t": round(perf_counter() - t2, 3),
    }
    print(f"    Results: {results[model_name]}")

# 4. Ensemble Experiment


# %%
