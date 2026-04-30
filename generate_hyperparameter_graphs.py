import argparse
import gc
import json
import os
import random
import re
import time

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras import Input, Sequential
from tensorflow.keras.callbacks import EarlyStopping, TerminateOnNaN
from tensorflow.keras.layers import Activation, BatchNormalization, Dense, Dropout, GaussianNoise
from tensorflow.keras.regularizers import l2


SEED = 42
EPS = 1e-6
TARGET_COL_PATTERN = re.compile(r"^T\d+(?:\.\d+)?S$")


def is_spectral_target(col):
    return bool(TARGET_COL_PATTERN.match(str(col)))


def seed_everything():
    os.environ["PYTHONHASHSEED"] = str(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)


def save_figure(fig, outdir, name):
    png = os.path.join(outdir, f"{name}.png")
    pdf = os.path.join(outdir, f"{name}.pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print("saved:", png)


def prepare_data(data_path, subset_size):
    df = pd.read_csv(data_path)
    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    df["log_Rjb"] = np.log10(df["Rjb_km"].clip(lower=0.0) + 1.0)
    df["log_Vs30"] = np.log10(df["Vs30_m_s"].clip(lower=1e-8))
    df["log_Depth_km"] = np.log10(df["Depth_km"].clip(lower=0.0) + 1.0)

    fault_encoder = LabelEncoder()
    flag_encoder = LabelEncoder()
    df["Fault_Type_enc"] = fault_encoder.fit_transform(df["Fault_Type"].astype(str))
    df["Intra_Inter_Flag_enc"] = flag_encoder.fit_transform(df["Intra_Inter_Flag"].astype(str))

    input_cols = [
        "Mag",
        "Rjb_km",
        "log_Rjb",
        "Depth_km",
        "Fault_Type_enc",
        "log_Vs30",
        "Intra_Inter_Flag_enc",
        "log_Depth_km",
    ]
    sa_cols = [col for col in df.columns if is_spectral_target(col)]

    x = df[input_cols].astype(np.float32)
    y = pd.DataFrame(np.log10(df[sa_cols].astype(np.float32).values.clip(min=EPS)), columns=sa_cols)
    groups = df["EQID"].values

    split_1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    trainval_idx, _ = next(split_1.split(x, y, groups=groups))
    split_2 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_rel, val_rel = next(
        split_2.split(x.iloc[trainval_idx], y.iloc[trainval_idx], groups=groups[trainval_idx])
    )
    train_idx = trainval_idx[train_rel]
    val_idx = trainval_idx[val_rel]

    rng = np.random.default_rng(SEED)
    if len(train_idx) > subset_size:
        train_idx = rng.choice(train_idx, size=subset_size, replace=False)

    scaler_x = StandardScaler()
    scaler_y = StandardScaler()

    x_train = scaler_x.fit_transform(x.iloc[train_idx]).astype(np.float32)
    x_val = scaler_x.transform(x.iloc[val_idx]).astype(np.float32)
    y_train = scaler_y.fit_transform(y.iloc[train_idx]).astype(np.float32)
    y_val = scaler_y.transform(y.iloc[val_idx]).astype(np.float32)

    return x_train, y_train, x_val, y_val, input_cols, sa_cols


def build_model(input_dim, output_dim, lr=1e-3, neurons=128, dropout=0.05, noise=0.01):
    model = Sequential(
        [
            Input(shape=(input_dim,)),
            GaussianNoise(noise),
            Dense(neurons, use_bias=False, kernel_regularizer=l2(1e-5)),
            BatchNormalization(),
            Activation("swish"),
            Dropout(dropout),
            Dense(max(16, neurons // 2), use_bias=False, kernel_regularizer=l2(1e-5)),
            BatchNormalization(),
            Activation("swish"),
            Dropout(dropout * 0.5),
            Dense(output_dim, dtype="float32"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
        loss="mse",
        metrics=["mae"],
        jit_compile=True,
    )
    return model


def run_exp(x_train, y_train, x_val, y_val, lr=1e-3, batch=64, neurons=128, dropout=0.05, epochs=160):
    tf.keras.backend.clear_session()
    gc.collect()
    seed_everything()

    model = build_model(
        x_train.shape[1],
        y_train.shape[1],
        lr=lr,
        neurons=neurons,
        dropout=dropout,
    )

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch,
        verbose=0,
        callbacks=[
            EarlyStopping(
                monitor="val_loss",
                patience=12,
                min_delta=1e-4,
                restore_best_weights=True,
            ),
            TerminateOnNaN(),
        ],
    )

    best_idx = int(np.argmin(history.history["val_loss"]))
    return {
        "train_mse": float(history.history["loss"][best_idx]),
        "val_mse": float(history.history["val_loss"][best_idx]),
        "train_mae": float(history.history["mae"][best_idx]),
        "val_mae": float(history.history["val_mae"][best_idx]),
        "epochs_run": int(len(history.history["loss"])),
        "best_epoch": best_idx + 1,
    }


def run_studies(x_train, y_train, x_val, y_val, epochs):
    rows = []

    batch_sizes = [32, 64, 128, 256]
    for batch in batch_sizes:
        for lr in [1e-3, 5e-4]:
            result = run_exp(x_train, y_train, x_val, y_val, lr=lr, batch=batch, epochs=epochs)
            rows.append({"study": "batch_size", "batch": batch, "lr": lr, "dropout": 0.05, "neurons": 128, **result})
            print("done batch study:", rows[-1])

    learning_rates = [1e-3, 5e-4, 1e-4, 5e-5]
    for lr in learning_rates:
        for dropout in [0.05, 0.0]:
            result = run_exp(x_train, y_train, x_val, y_val, lr=lr, dropout=dropout, epochs=epochs)
            rows.append({"study": "learning_rate", "batch": 64, "lr": lr, "dropout": dropout, "neurons": 128, **result})
            print("done lr study:", rows[-1])

    neurons_list = [4, 9, 16, 32, 64]
    for neurons in neurons_list:
        result = run_exp(x_train, y_train, x_val, y_val, neurons=neurons, batch=128, epochs=epochs)
        rows.append({"study": "neurons", "batch": 128, "lr": 1e-3, "dropout": 0.05, "neurons": neurons, **result})
        print("done neuron study:", rows[-1])

    return pd.DataFrame(rows)


def plot_batch_size(results, outdir):
    data = results[results["study"] == "batch_size"].copy()
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for lr in [1e-3, 5e-4]:
        subset = data[data["lr"] == lr].sort_values("batch")
        ax.plot(subset["batch"], subset["train_mae"], marker="o", label=f"Train lr={lr:g}")
        ax.plot(subset["batch"], subset["val_mae"], marker="o", linestyle="--", label=f"Val lr={lr:g}")
    ax.set_xlabel("Batch size")
    ax.set_ylabel("MAE, scaled log-targets")
    ax.set_title("(A) Batch Size")
    ax.grid(True, alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, outdir, "hyperparameter_A_batch_size")


def plot_learning_rate(results, outdir):
    data = results[results["study"] == "learning_rate"].copy()
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for dropout, label in [(0.05, "dropout"), (0.0, "no dropout")]:
        subset = data[data["dropout"] == dropout].sort_values("lr")
        ax.plot(subset["lr"], subset["train_mae"], marker="o", label=f"Train {label}")
        ax.plot(subset["lr"], subset["val_mae"], marker="o", linestyle="--", label=f"Val {label}")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("MAE, scaled log-targets")
    ax.set_title("(B) Learning Rate")
    ax.grid(True, which="both", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, outdir, "hyperparameter_B_learning_rate")


def plot_neurons(results, outdir):
    data = results[results["study"] == "neurons"].copy().sort_values("neurons")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(data["neurons"], data["val_mse"], marker="o", label="Validation MSE")
    ax.plot(data["neurons"], data["train_mse"], marker="o", linestyle="--", label="Train MSE")
    ax.set_xlabel("Hidden neurons")
    ax.set_ylabel("MSE, scaled log-targets")
    ax.set_title("(C) Neurons vs MSE")
    ax.grid(True, alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, outdir, "hyperparameter_C_neurons_vs_mse")


def plot_combined(results, outdir):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    batch = results[results["study"] == "batch_size"].copy()
    for lr in [1e-3, 5e-4]:
        subset = batch[batch["lr"] == lr].sort_values("batch")
        axes[0].plot(subset["batch"], subset["train_mae"], marker="o", label=f"Train lr={lr:g}")
        axes[0].plot(subset["batch"], subset["val_mae"], marker="o", linestyle="--", label=f"Val lr={lr:g}")
    axes[0].set_xlabel("Batch size")
    axes[0].set_ylabel("MAE")
    axes[0].set_title("(A) Batch Size")
    axes[0].grid(True, alpha=0.5)
    axes[0].legend(fontsize=7)

    lr_data = results[results["study"] == "learning_rate"].copy()
    for dropout, label in [(0.05, "dropout"), (0.0, "no dropout")]:
        subset = lr_data[lr_data["dropout"] == dropout].sort_values("lr")
        axes[1].plot(subset["lr"], subset["train_mae"], marker="o", label=f"Train {label}")
        axes[1].plot(subset["lr"], subset["val_mae"], marker="o", linestyle="--", label=f"Val {label}")
    axes[1].set_xscale("log")
    axes[1].invert_xaxis()
    axes[1].set_xlabel("Learning rate")
    axes[1].set_ylabel("MAE")
    axes[1].set_title("(B) Learning Rate")
    axes[1].grid(True, which="both", alpha=0.5)
    axes[1].legend(fontsize=7)

    neurons = results[results["study"] == "neurons"].copy().sort_values("neurons")
    axes[2].plot(neurons["neurons"], neurons["val_mse"], marker="o", label="Validation MSE")
    axes[2].plot(neurons["neurons"], neurons["train_mse"], marker="o", linestyle="--", label="Train MSE")
    axes[2].set_xlabel("Hidden neurons")
    axes[2].set_ylabel("MSE")
    axes[2].set_title("(C) Neurons vs MSE")
    axes[2].grid(True, alpha=0.5)
    axes[2].legend(fontsize=7)

    fig.tight_layout()
    save_figure(fig, outdir, "hyperparameter_sensitivity_combined")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="DRS_GeoMean (1).csv")
    parser.add_argument("--outdir", default="ann_outputs/figures")
    parser.add_argument("--subset-size", type=int, default=6000)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()

    seed_everything()
    os.makedirs(args.outdir, exist_ok=True)
    results_path = os.path.join(args.outdir, "hyperparameter_sensitivity_results.csv")

    started = time.time()
    if args.reuse and os.path.exists(results_path):
        results = pd.read_csv(results_path)
    else:
        x_train, y_train, x_val, y_val, input_cols, sa_cols = prepare_data(
            args.data, args.subset_size
        )
        results = run_studies(x_train, y_train, x_val, y_val, args.epochs)
        results.to_csv(results_path, index=False)
        with open(os.path.join(args.outdir, "hyperparameter_sensitivity_metadata.json"), "w") as file:
            json.dump(
                {
                    "input_cols": input_cols,
                    "n_targets": len(sa_cols),
                    "subset_size": int(len(x_train)),
                    "validation_size": int(len(x_val)),
                    "epochs_limit": args.epochs,
                    "runtime_seconds": time.time() - started,
                },
                file,
                indent=2,
            )

    plot_batch_size(results, args.outdir)
    plot_learning_rate(results, args.outdir)
    plot_neurons(results, args.outdir)
    plot_combined(results, args.outdir)
    print("saved results:", results_path)
    print("runtime_seconds:", time.time() - started)


if __name__ == "__main__":
    main()
