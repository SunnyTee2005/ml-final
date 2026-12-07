"""Final project prediction script.

Usage:
    python predict.py --data-dir <folder> --out-dir <output folder>

Reads cifar_hidden_X.npz, housing_hidden_X.npz and climate_hidden_X.npz from
<folder> and writes pred_cifar_classical.csv, pred_cifar_cnn.csv,
pred_housing.csv and pred_climate.csv (columns: id,pred) to <output folder>.

All models are loaded from models/ next to this file; nothing is retrained here.
"""
import argparse
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

MODEL_DIR = Path(__file__).resolve().parent / "models"


def load_hidden(data_dir, name):
    data = np.load(Path(data_dir) / f"{name}_hidden_X.npz")
    return data["id"], data["X"]


def save_csv(ids, preds, out_path):
    pd.DataFrame({"id": ids, "pred": preds}).to_csv(out_path, index=False)
    print(f"wrote {out_path} ({len(ids)} rows)")


# ---------------------------------------------------------------- Part B
def predict_housing(data_dir, out_dir):
    ids, X = load_hidden(data_dir, "housing")
    # Pipeline = StandardScaler + RandomForestRegressor (see part_b_housing.ipynb)
    model = joblib.load(MODEL_DIR / "housing_model.joblib")
    preds = model.predict(X.astype(np.float64))      # unit: 100,000 USD (same as training y)
    save_csv(ids, preds, Path(out_dir) / "pred_housing.csv")


# ---------------------------------------------------------------- Part A
def load_cifar(data_dir):
    ids, X = load_hidden(data_dir, "cifar")
    return ids, X.astype(np.float32) / 255.0          # both Part A models take images scaled to [0, 1], NHWC


def predict_cifar_classical(data_dir, out_dir):
    import sys
    # rocket2d.py must be importable to unpickle the model; a copy is kept in models/ so that
    # a folder holding only predict.py, models/ and requirements.txt is enough
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(MODEL_DIR))
    ids, X = load_cifar(data_dir)
    # Pipeline = Rocket2D -> StandardScaler -> LogisticRegression, refit on all training images (see part_a.ipynb)
    model = joblib.load(MODEL_DIR / "cifar_classical_full.joblib")
    preds = model.predict(X).astype(int)
    save_csv(ids, preds, Path(out_dir) / "pred_cifar_classical.csv")


def build_cifar_cnn():
    # Same architecture as `cnn` in part_a.ipynb; the weights are loaded from models/cifar_cnn_full.pt
    import torch.nn as nn

    def conv_bn_relu(c_in, c_out):
        return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))

    return nn.Sequential(
        conv_bn_relu(3, 64), conv_bn_relu(64, 64), nn.MaxPool2d(2),
        conv_bn_relu(64, 128), conv_bn_relu(128, 128), nn.MaxPool2d(2),
        conv_bn_relu(128, 256), conv_bn_relu(256, 256), nn.MaxPool2d(2),
        nn.Flatten(), nn.Dropout(0.3),
        nn.Linear(256 * 4 * 4, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
        nn.Linear(256, 10),
    )


def predict_cifar_cnn(data_dir, out_dir):
    import torch

    ids, X = load_cifar(data_dir)
    ckpt = torch.load(MODEL_DIR / "cifar_cnn_full.pt", map_location="cpu")   # runs on CPU; no GPU needed
    net = build_cifar_cnn()
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    # NHWC -> NCHW, then per-channel standardization with the training-data statistics stored in the checkpoint
    X_t = (torch.as_tensor(X).permute(0, 3, 1, 2).contiguous() - ckpt["ch_mean"]) / ckpt["ch_std"]
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_t), 1000):
            preds.append(net(X_t[i:i + 1000]).argmax(1))
    save_csv(ids, torch.cat(preds).numpy().astype(int), Path(out_dir) / "pred_cifar_cnn.csv")


# ---------------------------------------------------------------- Part C
def predict_climate(data_dir, out_dir):
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import keras

    ids, X = load_hidden(data_dir, "climate")
    X = X.astype("float32")
    # Standardization statistics + target scaling saved by part_c_climate.ipynb
    pp = np.load(MODEL_DIR / "climate_preprocess.npz")
    model = keras.models.load_model(MODEL_DIR / "climate_gru.keras")
    X_s = ((X - pp["feat_mean"]) / pp["feat_std"]).astype("float32")
    # The GRU predicts the standardized 24-h temperature change; convert back to °C
    delta = model.predict(X_s, batch_size=256, verbose=0).ravel() * float(pp["delta_std"]) + float(pp["delta_mean"])
    preds = delta + X[:, -1, int(pp["t_idx"])]        # + current temperature (last hour of the input)
    save_csv(ids, preds, Path(out_dir) / "pred_climate.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # Each task runs on its own, so one failure does not stop the other CSV files.
    tasks = [predict_cifar_classical, predict_cifar_cnn, predict_housing, predict_climate]
    for task in tasks:
        try:
            task(args.data_dir, args.out_dir)
        except Exception:
            print(f"[ERROR] {task.__name__} failed:")
            traceback.print_exc()


if __name__ == "__main__":
    main()
