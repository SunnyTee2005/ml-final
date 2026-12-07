# %%
import numpy as np
import torch
import torch.nn as nn

main = lambda: None
SEED = 42
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.85)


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
)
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

# Search ranges and best hyperparameters (for the report).
print("\nGrid search (5-fold stratified CV):")
print(f"  KNN  n_neighbors in [1, 3, 5, 7, 9] -> {models['knn'][-1].best_params_}")
print(
    f"  SVM  C in [0.1, 1, 10], gamma in {np.round(svc_gammas, 5).tolist()} (CV on a 2,000-image subsample, "
    f"refit on 10,000) -> {models['svm'][-1].best_params_}"
)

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
# **Ensemble vs single models** (validation split; numbers from the run of 2026-12-07, seed 42).
# Soft voting (0.643) beats hard voting (0.601) by 4.2 points, but only ties its best member, Logistic Regression (0.644).
# With hard voting, the two weaker members (Random Forest 0.503, Gradient Boosting 0.572) can outvote the strongest one.
# Soft voting weights each vote by confidence, which recovers Logistic Regression's level. It does not go beyond it
# because all three members see the same Rocket2D features, so their errors are strongly correlated.


# %%[markdown]
# ## A2. Neural networks (How much better are neural networks than traditional methods?)
# 1. **MLP** (a fully connected Neural Network: layers of neurons, with an input layer, hidden layers and an output layer): at least 2 hidden layers, with a Softmax output layer. Use "ReLU + Adam" as the baseline and run two comparisons, each changing only one condition: replace ReLU with Sigmoid, and replace Adam with SGD. Plot the training / validation curves of the comparisons and briefly describe the differences.
# 2. **CNN**: design a network with Conv + ReLU + Pooling + Fully Connected + Softmax, with at least 2 convolutional layers. Plot the training / validation loss and accuracy curves.

# %%
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import torch.nn.functional as F

from pathlib import Path

sns.set_theme(style="whitegrid")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FIG_DIR = Path("report/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def show(name: str, fig=None) -> None:
    """Save the current (or given) figure to report/figures/<name>.png for the report, then display it."""
    (fig or plt.gcf()).savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()


def to_nchw(X) -> torch.Tensor:
    return torch.as_tensor(X).permute(0, 3, 1, 2).contiguous()


def standardize(X) -> torch.Tensor:
    return (to_nchw(X) - ch_mean) / ch_std


_Xtr = to_nchw(X_cifar[i_train])
ch_mean, ch_std = _Xtr.mean((0, 2, 3), keepdim=True), _Xtr.std((0, 2, 3), keepdim=True)
del _Xtr

Xtr_t, ytr_t = standardize(X_cifar[i_train]).to(device), torch.as_tensor(y_cifar[i_train]).long().to(device)
Xva_t, yva_t = standardize(X_cifar[i_val]).to(device), torch.as_tensor(y_cifar[i_val]).long().to(device)


def augment(x: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """Random horizontal flip + random crop (reflect padding), per sample, on the GPU.

    The crop is one flat `gather`, so the output stays a contiguous NCHW tensor.
    """
    B, C, H, W = x.shape
    x = torch.where(torch.rand(B, 1, 1, 1, device=x.device) < 0.5, x.flip(3), x)
    xp = F.pad(x, (pad,) * 4, mode="reflect")
    Wp = W + 2 * pad
    rows = torch.randint(0, 2 * pad + 1, (B, 1), device=x.device) + torch.arange(H, device=x.device)
    cols = torch.randint(0, 2 * pad + 1, (B, 1), device=x.device) + torch.arange(W, device=x.device)
    flat = (rows[:, :, None] * Wp + cols[:, None, :]).view(B, 1, H * W).expand(B, C, H * W)
    return xp.flatten(2).gather(2, flat).view(B, C, H, W)


@torch.no_grad()
def nn_eval(net, X, y, bs=1000) -> tuple[float, float]:
    net.eval()
    loss = correct = 0.0
    for i in range(0, len(X), bs):
        out = net(X[i : i + bs])
        loss += F.cross_entropy(out, y[i : i + bs], reduction="sum").item()
        correct += (out.argmax(1) == y[i : i + bs]).sum().item()
    return loss / len(X), correct / len(X)


def train_nn(net, opt, epochs: int, bs=128, sched=None, augment_fn=None, name="") -> pd.DataFrame:
    """Mini-batch training; returns per-epoch train/val loss and accuracy in long form.

    Train metrics are running averages over the epoch (on augmented batches when `augment_fn` is set).
    At the end, the weights from the epoch with the best validation accuracy are restored (early-stopping style
    model selection on the validation split; the curves still show all epochs).
    """
    hist = []
    best_acc, best_state, best_ep = -1.0, None, 0
    for ep in range(1, epochs + 1):
        net.train()
        tot_loss = tot_correct = torch.zeros((), device=device)
        for idx in torch.randperm(len(Xtr_t), device=device).split(bs):
            xb, yb = Xtr_t[idx], ytr_t[idx]
            if augment_fn is not None:
                xb = augment_fn(xb)
            out = net(xb)
            loss = F.cross_entropy(out, yb)  # = Softmax output layer + negative log-likelihood
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            tot_loss = tot_loss + loss.detach() * len(idx)
            tot_correct = tot_correct + (out.argmax(1) == yb).sum()
        tr = (tot_loss.item() / len(Xtr_t), tot_correct.item() / len(Xtr_t))
        va = nn_eval(net, Xva_t, yva_t)
        hist += [{"epoch": ep, "split": s, "loss": l, "accuracy": a} for s, (l, a) in (("train", tr), ("validation", va))]
        if va[1] > best_acc:
            best_acc, best_ep = va[1], ep
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"    [{name}] epoch {ep:3d}  train loss {tr[0]:.3f} acc {tr[1]:.3f} | val loss {va[0]:.3f} acc {va[1]:.3f}")
    net.load_state_dict(best_state)
    print(f"    [{name}] restored weights from epoch {best_ep} (val acc {best_acc:.3f})")
    return pd.DataFrame(hist).assign(model=name)


class TorchClassifier:
    """sklearn-style `predict` / `predict_proba` wrapper so the nets plug into `evaluate` (and A3)."""

    def __init__(self, net):
        self.net = net

    @torch.no_grad()
    def predict_proba(self, X, bs=1000) -> np.ndarray:
        self.net.eval()
        Xt, out = standardize(X), []
        for i in range(0, len(Xt), bs):
            out.append(self.net(Xt[i : i + bs].to(device)).softmax(1).cpu())
        return torch.cat(out).numpy()

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(1)


def n_params(net) -> int:
    return sum(p.numel() for p in net.parameters())


def plot_curves(hist: pd.DataFrame, title: str, fname: str, **kw) -> sns.FacetGrid:
    """One panel per metric (loss / accuracy); solid = train, dashed = validation."""
    long = hist.melt(id_vars=[c for c in hist.columns if c not in ("loss", "accuracy")], var_name="metric")
    g = sns.relplot(long, x="epoch", y="value", style="split", col="metric", kind="line", height=3.2, aspect=1.3,
                    facet_kws={"sharey": False}, **kw)  # fmt: skip
    g.set_titles("{row_name} | {col_name}" if "row" in kw else "{col_name}").set_ylabels("")
    g.figure.suptitle(title, y=1.02)
    show(fname, g.figure)
    return g


# %%
MLP_EPOCHS, MLP_LR = 30, 3e-3


def make_mlp(act: type[nn.Module]) -> nn.Module:
    return nn.Sequential(
        nn.Flatten(), nn.Dropout(0.1),
        nn.Linear(3072, 512), nn.BatchNorm1d(512), act(), nn.Dropout(0.1),
        nn.Linear(512, 256), nn.BatchNorm1d(256), act(), nn.Dropout(0.1),
        nn.Linear(256, 10),  # softmax applied in the loss / predict_proba
    ).to(device)  # fmt: skip


optimizers = {"Adam": torch.optim.Adam, "SGD": torch.optim.SGD}
mlp_variants = {"ReLU + Adam": (nn.ReLU, "Adam"), "Sigmoid + Adam": (nn.Sigmoid, "Adam"), "ReLU + SGD": (nn.ReLU, "SGD")}
mlp_hist, mlp_nets = [], {}
print("\nBegin training MLPs")
for name, (act, opt_name) in mlp_variants.items():
    net = make_mlp(act)
    t1 = perf_counter()
    mlp_hist.append(train_nn(net, optimizers[opt_name](net.parameters(), lr=MLP_LR), MLP_EPOCHS, name=name))
    train_t = perf_counter() - t1
    mlp_nets[name] = net
    r = evaluate(TorchClassifier(net), train_t)
    if name == "ReLU + Adam":
        results["mlp"] = r
    print(f"  {name}: {r}")
mlp_hist = pd.concat(mlp_hist)
print(f"\nMLP architecture ({n_params(mlp_nets['ReLU + Adam']):,} parameters, {MLP_EPOCHS} epochs, lr {MLP_LR}, batch 128):")
print(mlp_nets["ReLU + Adam"])

comparisons = {"ReLU vs Sigmoid": ["ReLU + Adam", "Sigmoid + Adam"], "Adam vs SGD": ["ReLU + Adam", "ReLU + SGD"]}
plot_curves(
    pd.concat([mlp_hist[mlp_hist.model.isin(v)].assign(comparison=k) for k, v in comparisons.items()]),
    "MLP: training / validation curves",
    "a2_mlp_curves",
    hue="model",
    row="comparison",
)

# Per-variant summary for the write-up: best validation accuracy, and the train-val gap at the last epoch.
_last = mlp_hist[mlp_hist.epoch == MLP_EPOCHS].pivot(index="model", columns="split", values="accuracy")
print(
    pd.DataFrame({
        "best_val_acc": mlp_hist[mlp_hist.split == "validation"].groupby("model").accuracy.max(),
        "best_epoch": mlp_hist[mlp_hist.split == "validation"].set_index("epoch").groupby("model").accuracy.idxmax(),
        "final_train_acc": _last["train"],
        "final_val_acc": _last["validation"],
        "final_gap": _last["train"] - _last["validation"],
    }).round(3).to_string()
)  # fmt: skip
del _last

# %%[markdown]
# **MLP comparisons** (validation; 30 epochs, lr 3e-3, batch 128, 1,708,810 parameters; run of 2026-12-07).
# The weights of the best-validation epoch are kept. Best validation accuracy: ReLU + Adam 0.553 (epoch 19),
# Sigmoid + Adam 0.557 (epoch 21), ReLU + SGD 0.544 (epoch 28). So the three end within 1.3 points of each other;
# the differences are in how fast they fit the training set and how much they overfit.
# * **ReLU vs Sigmoid:** ReLU fits the training set much faster (train accuracy 0.870 vs 0.743 at epoch 30), because
#   sigmoid saturates and passes smaller gradients. ReLU's validation loss is lowest around epoch 7 and then rises to 1.88,
#   so it overfits early (final train-validation gap 0.32). Sigmoid's validation loss bottoms out later (about 1.31 at
#   epoch 15) and rises only slowly (gap 0.19). BatchNorm keeps the sigmoid inputs near its linear region, which is why
#   sigmoid is not worse here; the slower fit acts like extra regularization.
# * **Adam vs SGD:** plain SGD (no momentum, same lr) converges much more slowly. Its validation loss is still falling
#   at epoch 30 and train / validation stay close (gap 0.07), so it is still underfitting. Adam reaches about 0.55
#   validation accuracy by epoch 10 and then overfits.
# * A fully connected net on raw pixels has no translation invariance. It can memorize the training set (87% train
#   accuracy) but generalizes worse than Logistic Regression on Rocket2D convolutional features (0.644).

# %%
# 2. CNN: three [Conv-BN-ReLU] x2 + MaxPool stages (VGG style), then FC -> ReLU -> FC (Softmax).
# Trained with random crop + flip augmentation, AdamW and a one-cycle learning-rate schedule.
CNN_EPOCHS, CNN_LR, CNN_BS = 30, 3e-3, 128


def conv_bn_relu(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


cnn = nn.Sequential(
    conv_bn_relu(3, 64), conv_bn_relu(64, 64), nn.MaxPool2d(2),  # 32 -> 16
    conv_bn_relu(64, 128), conv_bn_relu(128, 128), nn.MaxPool2d(2),  # 16 -> 8
    conv_bn_relu(128, 256), conv_bn_relu(256, 256), nn.MaxPool2d(2),  # 8 -> 4
    nn.Flatten(), nn.Dropout(0.3),
    nn.Linear(256 * 4 * 4, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
    nn.Linear(256, 10),  # softmax applied in the loss / predict_proba
).to(device)  # fmt: skip
cnn_opt = torch.optim.AdamW(cnn.parameters(), lr=CNN_LR, weight_decay=5e-4)
cnn_sched = torch.optim.lr_scheduler.OneCycleLR(cnn_opt, max_lr=CNN_LR, epochs=CNN_EPOCHS, steps_per_epoch=-(-len(Xtr_t) // CNN_BS))

print(f"\nCNN architecture ({n_params(cnn):,} parameters, AdamW max lr {CNN_LR} one-cycle, {CNN_EPOCHS} epochs, batch {CNN_BS}):")
print(cnn)
print("Begin training CNN")
t1 = perf_counter()
cnn_hist = train_nn(cnn, cnn_opt, CNN_EPOCHS, bs=CNN_BS, sched=cnn_sched, augment_fn=augment, name="CNN")
results["cnn"] = evaluate(TorchClassifier(cnn), perf_counter() - t1)
print(f"  CNN: {results['cnn']}")
if device.type == "cuda":
    print(f"  Peak GPU memory allocated so far: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
plot_curves(cnn_hist, "CNN: training / validation curves (train metrics on augmented batches)", "a2_cnn_curves", hue="split")

# %%[markdown]
# **CNN** (2,197,706 parameters, 6 conv layers; AdamW with a one-cycle schedule peaking at lr 3e-3; 30 epochs; batch 128;
# run of 2026-12-07, 381 s on a GTX 1650 Ti).
# Validation accuracy reaches 0.914 (best at epoch 27, whose weights are kept). The validation curves are noisy during
# the first ~12 epochs, while the learning rate is high (warm-up peak around epoch 9). They smooth out and flatten as
# the one-cycle schedule anneals it. Training loss keeps falling to about 0.08, while validation loss levels off at
# about 0.32. The final gap (train 0.97 on augmented batches vs validation 0.91) is mild overfitting, much smaller than
# the MLP's, thanks to augmentation, weight sharing, dropout and weight decay.

# %%
# Save the final Part A models for predict.py (hidden test set).
# - Traditional: the whole Rocket2D -> StandardScaler -> LogReg pipeline. It takes raw images scaled to [0, 1]
#   (X / 255), and unpickling needs `rocket2d.Rocket2D` to be importable.
# - CNN: weights + the training-split channel statistics. Input: X / 255, then (x - ch_mean) / ch_std, in NCHW layout.
#   predict.py has to rebuild the same `nn.Sequential` architecture before loading the state dict.
import joblib

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)
joblib.dump(models["logreg"], MODEL_DIR / "cifar_classical.joblib")
torch.save(
    {
        "state_dict": {k: v.cpu() for k, v in cnn.state_dict().items()},
        "ch_mean": ch_mean.cpu(),
        "ch_std": ch_std.cpu(),
    },
    MODEL_DIR / "cifar_cnn.pt",
)
print(f"Saved {sorted(p.name for p in MODEL_DIR.iterdir())} to {MODEL_DIR.resolve()}")


# %%[markdown]
# ## A3. Evaluation and error analysis (Which model is best? Where does it go wrong?)
# 1. Compare all models on accuracy, macro-F1, training time and inference time (in one table).
# 2. Plot the Confusion Matrix of the best model. Then take only the "cat" and "dog" samples, do a binary classification, plot the Precision-Recall and ROC curves, and analyze why these two classes are easily confused.

# %%
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve, average_precision_score, roc_auc_score

CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
CAT, DOG = CIFAR_CLASSES.index("cat"), CIFAR_CLASSES.index("dog")

# 1. Final evaluation on the held-out test split.
final_models = {
    "Logistic Regression (Rocket2D)": models["logreg"],
    "KNN": models["knn"],
    "RBF-SVM": models["svm"],
    "Random Forest (Rocket2D)": models["rf"],
    "Gradient Boosting (Rocket2D)": models["gbm"],
    "Soft Voting (LR + RF + GB)": voting,
    "MLP (ReLU + Adam)": TorchClassifier(mlp_nets["ReLU + Adam"]),
    "CNN": TorchClassifier(cnn),
}
result_keys = dict(zip(final_models, ["logreg", "knn", "svm", "rf", "gbm", "voting_soft", "mlp", "cnn"]))
voting.set_params(votingclassifier__voting="soft")

X_test, y_test = X_cifar[i_test], y_cifar[i_test]
test_pred, rows = {}, []
for name, m in final_models.items():
    t1 = perf_counter()
    test_pred[name] = m.predict(X_test)
    infer_t = perf_counter() - t1
    rows.append({
        "model": name,
        "val accuracy": results[result_keys[name]]["accuracy"],
        "test accuracy": accuracy_score(y_test, test_pred[name]),
        "test macro-F1": f1_score(y_test, test_pred[name], average="macro"),
        "train time (s)": results[result_keys[name]]["train_t"],
        "inference time (s)": infer_t,
        "inference (ms / 1k img)": 1000 * infer_t / len(y_test) * 1000,
    })  # fmt: skip
comparison = pd.DataFrame(rows).set_index("model")
print(f"Model comparison (test split: {len(y_test):,} images; training time on {len(i_train):,} images)")
print(comparison.round(3).to_string())
comparison.round(4).to_csv(FIG_DIR.parent / "a3_comparison.csv")

# 2. Confusion matrix of the best model (chosen by validation accuracy).
best_name = str(comparison["val accuracy"].idxmax())
cm = confusion_matrix(y_test, test_pred[best_name], normalize="true")
plt.figure(figsize=(8, 6.5))
sns.heatmap(
    cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=CIFAR_CLASSES, yticklabels=CIFAR_CLASSES, cbar_kws={"label": "share of true class"}
)
plt.xlabel("Predicted class")
plt.ylabel("True class")
plt.title(f"Confusion matrix (row-normalized) - {best_name}, test split")
show("a3_confusion_matrix")

off = pd.DataFrame(cm, index=CIFAR_CLASSES, columns=CIFAR_CLASSES).rename_axis(index="true", columns="predicted").stack()
off = off[off.index.get_level_values(0) != off.index.get_level_values(1)].sort_values(ascending=False)
print(f"Most confused (true -> predicted, share of the true class) for {best_name}:")
print(off.head(8).round(3).to_string())

# Cat vs dog: restrict to cat / dog test images and use each model's renormalized score
# P(dog) / (P(cat) + P(dog)) as a binary classifier (positive class = dog).
cd_mask = np.isin(y_test, [CAT, DOG])
X_cd, y_cd = X_test[cd_mask], (y_test[cd_mask] == DOG).astype(int)
cd_models = [n for n in dict.fromkeys([best_name, "CNN", "Logistic Regression (Rocket2D)"]) if hasattr(final_models[n], "predict_proba")]
pr_curves, roc_curves, cd_scores = [], [], {}
for name in cd_models:
    p = final_models[name].predict_proba(X_cd)
    s = cd_scores[name] = p[:, DOG] / (p[:, CAT] + p[:, DOG] + 1e-12)
    prec, rec, _ = precision_recall_curve(y_cd, s)
    fpr, tpr, _ = roc_curve(y_cd, s)
    ap, auc = average_precision_score(y_cd, s), roc_auc_score(y_cd, s)
    print(f"  {name}: binary accuracy {((s > 0.5) == y_cd).mean():.3f}, AP {ap:.3f}, ROC-AUC {auc:.3f}")
    pr_curves.append(pd.DataFrame({"recall": rec, "precision": prec, "model": f"{name} (AP {ap:.3f})"}))
    roc_curves.append(pd.DataFrame({"false positive rate": fpr, "true positive rate": tpr, "model": f"{name} (AUC {auc:.3f})"}))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.lineplot(pd.concat(pr_curves), x="recall", y="precision", hue="model", estimator=None, sort=False, ax=axes[0])
axes[0].axhline(y_cd.mean(), color="grey", ls=":", lw=1, label="chance")
sns.lineplot(pd.concat(roc_curves), x="false positive rate", y="true positive rate", hue="model", estimator=None, sort=False, ax=axes[1])
axes[1].plot([0, 1], [0, 1], color="grey", ls=":", lw=1)
axes[0].set_title("Precision-Recall (positive = dog)")
axes[1].set_title("ROC (positive = dog)")
for ax in axes:
    ax.legend(fontsize=8, loc="lower left" if ax is axes[0] else "lower right")
fig.suptitle(f"Cat vs dog on the test split ({cd_mask.sum():,} images)", y=1.02)
show("a3_cat_dog_pr_roc", fig)

# Within the 10-class problem, how much of each class's error goes to the other one?
for a, b in ((CAT, DOG), (DOG, CAT)):
    wrong = (y_test == a) & (test_pred[best_name] != a)
    share = (test_pred[best_name][wrong] == b).mean()
    print(f"  {best_name}: {share:.1%} of misclassified {CIFAR_CLASSES[a]}s are predicted as {CIFAR_CLASSES[b]}")

# The most confident cat/dog mistakes of the best binary scorer, for a visual check.
_s = cd_scores[cd_models[0]]
_err = np.where((_s > 0.5) != y_cd)[0]
_err = _err[np.argsort(-np.abs(_s[_err] - 0.5))][:16]
fig, axes = plt.subplots(2, 8, figsize=(14, 4.2))
for ax, j in zip(axes.flat, _err):
    ax.imshow(X_cd[j])
    ax.set_title(f"true {'dog' if y_cd[j] else 'cat'}\nP(dog)={_s[j]:.2f}", fontsize=8)
for ax in axes.flat:
    ax.axis("off")
fig.suptitle(f"Most confident cat/dog mistakes - {cd_models[0]}")
show("a3_cat_dog_mistakes", fig)
del _s, _err

# %%[markdown]
# **A3 results** (test split, 11,600 images; models chosen on validation; run of 2026-12-07).
# * **Overall:** the CNN is best by a wide margin: test accuracy 0.914 and macro-F1 0.914. The best traditional model is
#   Logistic Regression on Rocket2D features (0.643 / 0.642), then Gradient Boosting (0.579), the MLP (0.543),
#   Random Forest (0.501), RBF-SVM (0.476) and KNN (0.354). Validation and test accuracy agree within 0.01 for every model.
#   The CNN costs the most to train (381 s vs 19-106 s for the others). At inference it takes about 0.11 ms per image on
#   the GPU, faster than the Rocket2D models (0.24-0.32 ms) and far faster than the RBF-SVM (1.8 ms per image).
# * **Confusion matrix (CNN):** cat <-> dog dominates the errors. 9.2% of cats are predicted as dog and 8.8% of dogs
#   as cat, and these two classes have the lowest recall (cat 0.82, dog 0.85). Next come bird -> airplane (3.0%),
#   cat -> bird (2.9%), deer -> cat (2.6%) and bird -> frog / dog (2.2-2.3%), all animal or sky confusions.
#   Vehicles (automobile 0.96, ship and truck 0.95) are rarely confused, mostly automobile <-> truck (2.2%).
# * **Cat vs dog:** using P(dog) / (P(cat) + P(dog)) as a binary score, the CNN reaches AP 0.968, ROC-AUC 0.964 and
#   0.897 binary accuracy, against AP 0.768 and AUC 0.784 for Logistic Regression on Rocket2D. About half of the CNN's
#   cat errors go to dog (51.9%), and 58.6% of its dog errors go to cat.
# * **Why cat and dog are confused:** they share almost every low-level cue that 32x32 images keep: four-legged furry
#   bodies, the same colours and fur textures, and similar indoor backgrounds (sofas, beds). What tells them apart (face
#   and ear shape, muzzle length) covers only a few pixels. The most confident mistakes are dark or
#   tricoloured animals, close-up faces cut off at the edge, and unusual poses (lying on the back, seen from behind),
#   where those few pixels are missing or ambiguous.


# %%[markdown]
# ## A4. Clustering (Without answers, what groups does the data form on its own?)
# 1. Take 10,000 samples from the training data, standardize them, reduce to 50 dimensions with PCA, and run **K-Means**:
#    * Try k from 2 to 15, plot the Elbow and Silhouette curves, and explain the k you choose and why (k does not have to equal 10).
#    * **Do not use labels** during clustering. Afterwards, compare the clusters with the true labels and explain how well the clusters match the true classes.
# 2. Use t-SNE to project the reduced data (10,000 samples) to 2D. Plot it twice, colored by true label and by K-Means cluster, and discuss which classes separate well and which overlap. t-SNE is for visualization only and must not be used as input to K-Means.

# %%
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    homogeneity_score,
    completeness_score,
)

# 1. 10,000 stratified samples from the training split -> standardize -> PCA(50).
i_clu, _ = train_test_split(i_train, train_size=10_000, stratify=y_cifar[i_train], random_state=SEED)
X_clu = X_cifar[i_clu].reshape(len(i_clu), -1)
y_clu = y_cifar[i_clu]
del _

clu_pca = make_pipeline(StandardScaler(), PCA(50, random_state=SEED))
Z_clu = clu_pca.fit_transform(X_clu)
print(f"PCA(50) keeps {clu_pca[-1].explained_variance_ratio_.sum():.1%} of the variance")

# k sweep: inertia (Elbow) and silhouette.
ks = range(2, 16)
km_fits = {k: KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z_clu) for k in ks}
k_sweep = pd.DataFrame(
    {
        "k": list(ks),
        "inertia": [km_fits[k].inertia_ for k in ks],
        "silhouette": [silhouette_score(Z_clu, km_fits[k].labels_, random_state=SEED) for k in ks],
    }
)
print(k_sweep.round(4).to_string(index=False))

# k is chosen by silhouette; the elbow curve has no clear knee.
K_CHOSEN = int(k_sweep.loc[k_sweep.silhouette.idxmax(), "k"])

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
for ax, metric, title in zip(axes, ("inertia", "silhouette"), ("Elbow (inertia)", "Silhouette score")):
    sns.lineplot(k_sweep, x="k", y=metric, marker="o", ax=ax)
    ax.axvline(K_CHOSEN, color="grey", ls="--", lw=1)
    ax.set(title=title, xticks=list(ks))
fig.suptitle(f"K-Means on PCA(50) of 10,000 CIFAR-10 images (chosen k = {K_CHOSEN})", y=1.03)
show("a4_elbow_silhouette", fig)

# Compare the chosen clustering with the true labels.
clu_labels = km_fits[K_CHOSEN].labels_
for k in dict.fromkeys([K_CHOSEN, 10]):  # k = 10 (the number of classes) only as a reference point
    lab = km_fits[k].labels_
    print(
        f"k = {k:2d} vs true classes: "
        f"ARI {adjusted_rand_score(y_clu, lab):.3f}, NMI {normalized_mutual_info_score(y_clu, lab):.3f}, "
        f"homogeneity {homogeneity_score(y_clu, lab):.3f}, completeness {completeness_score(y_clu, lab):.3f}"
    )
contingency = pd.crosstab(pd.Series(clu_labels, name="cluster"), pd.Series(np.array(CIFAR_CLASSES)[y_clu], name="true class"))[
    CIFAR_CLASSES
]
print("Majority class (share) per cluster:")
print(
    pd.DataFrame({
        "size": contingency.sum(axis=1),
        "majority": contingency.idxmax(axis=1),
        "share": (contingency.max(axis=1) / contingency.sum(axis=1)).round(3),
    }).to_string()
)  # fmt: skip

plt.figure(figsize=(9, 0.45 * K_CHOSEN + 1.5))
sns.heatmap(contingency.div(contingency.sum(axis=1), axis=0), annot=True, fmt=".2f", cmap="Blues", cbar_kws={"label": "share of cluster"})
plt.title(f"Class composition of each K-Means cluster (k = {K_CHOSEN})")
show("a4_cluster_composition")

# 2. t-SNE of the same PCA(50) data.
tsne_xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED, n_jobs=-1).fit_transform(Z_clu)
tsne_df = pd.DataFrame(
    {"t-SNE 1": tsne_xy[:, 0], "t-SNE 2": tsne_xy[:, 1], "true class": np.array(CIFAR_CLASSES)[y_clu], "cluster": clu_labels.astype(str)}
)

fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
for ax, hue, palette in zip(axes, ("true class", "cluster"), ("tab10", "tab10" if K_CHOSEN <= 10 else "tab20")):
    order = CIFAR_CLASSES if hue == "true class" else [str(c) for c in range(K_CHOSEN)]
    sns.scatterplot(tsne_df, x="t-SNE 1", y="t-SNE 2", hue=hue, hue_order=order, palette=palette, s=4, linewidth=0, alpha=0.7, ax=ax)
    ax.set_title(f"Colored by {hue}")
    ax.legend(title=hue, markerscale=3, fontsize=8, loc="upper right")
fig.suptitle("t-SNE of PCA(50) features (10,000 training images)")
show("a4_tsne", fig)

# %%[markdown]
# **A4 results** (10,000 training images; numbers from the run of 2026-12-07).
# * **PCA:** 50 components keep 83.9% of the pixel variance.
# * **Choice of k = 2:** the elbow curve falls smoothly with no clear knee (inertia 20.6M at k=2 -> 14.3M at k=15).
#   Silhouette is highest at k=2 (0.176) and drops sharply to 0.124 at k=3 and below 0.09 from k=5 on. So k=2 is the
#   only partition with clearly separated clusters. Every larger k cuts a continuous cloud of points more or less arbitrarily.
# * **Clusters vs true classes:** the match is weak (k=2: ARI 0.017, NMI 0.030). Even k=10, the number of classes, gets
#   only ARI 0.043 and NMI 0.082, and no cluster has a majority class above about 16%. The k=2 split is still interpretable.
#   Cluster 1 holds more airplanes (16%), ships (14%) and trucks (13%), images with smooth sky or sea backgrounds.
#   Cluster 0 holds more deer, frogs, cats and dogs (12-13% each), images with textured green or brown backgrounds. So
#   K-Means on pixels groups images by global colour, brightness and background, not by object.
# * **t-SNE:** vehicles (automobile, truck, ship, airplane) gather in the lower and right part of the map, and the
#   K-Means split follows the same left/right direction. The animal classes (bird, cat, deer, dog, frog, horse) are
#   spread across one overlapping cloud with no visible structure. No class forms its own island. Only a few small,
#   tight groups appear (near-duplicate images or uniform backgrounds). In raw pixel space no class separates cleanly.
#   Vehicles vs animals is the only coarse structure, which is why the supervised convolutional features (A2/A3) are needed.
