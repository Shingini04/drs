import argparse
import gc
import json
import os
import pickle
import random
import re
import time
import warnings

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras import Input, Model
from tensorflow.keras.callbacks import Callback, EarlyStopping, TerminateOnNaN
from tensorflow.keras.layers import (
    Activation,
    Add,
    BatchNormalization,
    Dense,
    Dropout,
    GaussianNoise,
)
from tensorflow.keras.regularizers import l2

warnings.filterwarnings("ignore")


SEED = 42
EPS = 1e-6
DATA_PATH = "DRS_GeoMean (1).csv"
TARGET_COL_PATTERN = re.compile(r"^T\d+(?:\.\d+)?S$")


def seed_everything(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    tf.keras.utils.set_random_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def configure_tensorflow():
    if tf.config.list_physical_devices("GPU"):
        try:
            tf.keras.mixed_precision.set_global_policy("mixed_float16")
        except Exception:
            pass
    try:
        tf.config.optimizer.set_jit(True)
    except Exception:
        pass


def safe_label_encode(series):
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(series.astype(str))
    mapping = {str(cls): int(idx) for idx, cls in enumerate(encoder.classes_)}
    return encoded.astype(np.float32), encoder, mapping


def is_spectral_target(col):
    return bool(TARGET_COL_PATTERN.match(str(col)))


def load_and_prepare(data_path):
    df = pd.read_csv(data_path)
    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    required_cols = [
        "Mag",
        "Rjb_km",
        "Depth_km",
        "EQID",
        "Fault_Type",
        "Intra_Inter_Flag",
        "Vs30_m_s",
    ]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    sa_cols = [col for col in df.columns if is_spectral_target(col)]
    if not sa_cols:
        raise ValueError("No spectral target columns matching T...S were found.")

    df["log_Rjb"] = np.log10(df["Rjb_km"].clip(lower=0.0) + 1.0)
    df["log_Vs30"] = np.log10(df["Vs30_m_s"].clip(lower=1e-8))
    df["log_Depth_km"] = np.log10(df["Depth_km"].clip(lower=0.0) + 1.0)
    df["Fault_Type_enc"], fault_encoder, fault_mapping = safe_label_encode(df["Fault_Type"])
    df["Intra_Inter_Flag_enc"], flag_encoder, flag_mapping = safe_label_encode(
        df["Intra_Inter_Flag"]
    )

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

    x = df[input_cols].astype(np.float32)
    y_raw = df[sa_cols].astype(np.float32)
    y_log = pd.DataFrame(np.log10(y_raw.values.clip(min=EPS)), columns=sa_cols)

    metadata = {
        "input_cols": input_cols,
        "sa_cols": sa_cols,
        "fault_mapping": fault_mapping,
        "flag_mapping": flag_mapping,
        "extra_input": "log_Depth_km",
        "target_transform": "log10(clip(SA, 1e-6, inf))",
        "excluded_targets": ["PGD"],
    }
    encoders = {"fault": fault_encoder, "flag": flag_encoder}
    return df, x, y_log, df["EQID"].values, metadata, encoders


def grouped_split(x, y, groups):
    splitter_1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    trainval_idx, test_idx = next(splitter_1.split(x, y, groups=groups))

    x_trainval = x.iloc[trainval_idx].copy()
    y_trainval = y.iloc[trainval_idx].copy()
    groups_trainval = groups[trainval_idx]

    splitter_2 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_rel, val_rel = next(splitter_2.split(x_trainval, y_trainval, groups=groups_trainval))

    train_idx = trainval_idx[train_rel]
    val_idx = trainval_idx[val_rel]
    return train_idx, val_idx, test_idx


def residual_mlp_block(x, units, dropout, l2_value):
    shortcut = x
    h = Dense(units, use_bias=False, kernel_regularizer=l2(l2_value))(x)
    h = BatchNormalization()(h)
    h = Activation("swish")(h)
    h = Dropout(dropout)(h)
    h = Dense(units, use_bias=False, kernel_regularizer=l2(l2_value))(h)
    h = BatchNormalization()(h)

    if shortcut.shape[-1] != units:
        shortcut = Dense(units, use_bias=False, kernel_regularizer=l2(l2_value))(shortcut)
        shortcut = BatchNormalization()(shortcut)

    h = Add()([shortcut, h])
    h = Activation("swish")(h)
    return h


def build_model(input_dim, output_dim, cfg):
    inputs = Input(shape=(input_dim,), name="site_source_features")
    x = GaussianNoise(cfg["noise"])(inputs)
    x = Dense(cfg["stem"], use_bias=False, kernel_regularizer=l2(cfg["l2"]))(x)
    x = BatchNormalization()(x)
    x = Activation("swish")(x)

    for units in cfg["layers"]:
        x = residual_mlp_block(x, units, cfg["dropout"], cfg["l2"])

    x = Dense(cfg["head"], activation="swish", kernel_regularizer=l2(cfg["l2"]))(x)
    x = Dropout(cfg["dropout"] * 0.5)(x)
    outputs = Dense(output_dim, dtype="float32", name="log10_sa")(x)

    optimizer_cls = getattr(tf.keras.optimizers, "AdamW", tf.keras.optimizers.Adam)
    try:
        optimizer = optimizer_cls(
            learning_rate=cfg["lr"],
            weight_decay=cfg["weight_decay"],
            clipnorm=1.0,
        )
    except TypeError:
        optimizer = tf.keras.optimizers.Adam(learning_rate=cfg["lr"], clipnorm=1.0)

    model = Model(inputs, outputs, name="compact_residual_ann_gmm")
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.Huber(delta=0.75),
        metrics=["mae"],
        jit_compile=True,
    )
    return model


class CosineWarmupScheduler(Callback):
    def __init__(self, total_epochs, warmup_epochs=8, min_lr=1e-6, base_lr=7e-4):
        super().__init__()
        self.total_epochs = max(1, int(total_epochs))
        self.warmup_epochs = max(1, int(warmup_epochs))
        self.min_lr = float(min_lr)
        self.base_lr = float(base_lr)

    def on_epoch_begin(self, epoch, logs=None):
        if epoch < self.warmup_epochs:
            lr = self.base_lr * (epoch + 1) / self.warmup_epochs
        else:
            span = max(1, self.total_epochs - self.warmup_epochs)
            progress = (epoch - self.warmup_epochs) / span
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
                1.0 + np.cos(np.pi * progress)
            )
        self.model.optimizer.learning_rate.assign(lr)


class StopAfterSeconds(Callback):
    def __init__(self, max_seconds):
        super().__init__()
        self.max_seconds = float(max_seconds)
        self.started = None

    def on_train_begin(self, logs=None):
        self.started = time.time()

    def on_epoch_end(self, epoch, logs=None):
        if time.time() - self.started >= self.max_seconds:
            print(f"\nStopping early: training time reached {self.max_seconds:.0f} seconds.")
            self.model.stop_training = True


def make_dataset(x, y, batch_size, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((x.astype(np.float32), y.astype(np.float32)))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(x), seed=SEED, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def evaluate_predictions(y_true, y_pred, sa_cols):
    rows = []
    for idx, col in enumerate(sa_cols):
        rows.append(
            {
                "Target": col,
                "MAE_log10": mean_absolute_error(y_true[:, idx], y_pred[:, idx]),
                "RMSE_log10": np.sqrt(mean_squared_error(y_true[:, idx], y_pred[:, idx])),
                "R2_log10": r2_score(y_true[:, idx], y_pred[:, idx]),
            }
        )
    return pd.DataFrame(rows)


def residual_components(df_test, y_true, y_pred, sa_cols):
    rows = []
    work = df_test[["EQID"]].copy()
    for idx, col in enumerate(sa_cols):
        res = y_true[:, idx] - y_pred[:, idx]
        work["residual"] = res
        inter = work.groupby("EQID")["residual"].transform("mean")
        intra = res - inter.values
        tau = work.groupby("EQID")["residual"].mean().std()
        phi = np.std(intra, ddof=1)
        rows.append(
            {
                "Target": col,
                "Tau": tau,
                "Phi": phi,
                "Sigma": np.sqrt(tau**2 + phi**2),
                "MeanResidual": float(np.mean(res)),
            }
        )
    return pd.DataFrame(rows)


def extract_period(col):
    nums = re.findall(r"\d+\.?\d*", str(col))
    return float(nums[0]) if nums else np.nan


def nearest_period_cols(sa_cols, targets):
    periods = np.array([extract_period(col) for col in sa_cols], dtype=float)
    chosen_cols = []
    chosen_periods = []
    for target in targets:
        idx = int(np.nanargmin(np.abs(periods - target)))
        chosen_cols.append(sa_cols[idx])
        chosen_periods.append(periods[idx])
    return chosen_cols, chosen_periods


def safe_transform(encoder, requested_value):
    classes = list(encoder.classes_)
    value = str(requested_value)
    if value in classes:
        return int(encoder.transform([value])[0])
    numeric_classes = sorted(classes, key=lambda item: str(item))
    return int(encoder.transform([numeric_classes[0]])[0])


def plot_rjb_vea(
    df,
    model,
    scaler_x,
    scaler_y,
    metadata,
    encoders,
    output_path,
):
    sa_cols = metadata["sa_cols"]
    input_cols = metadata["input_cols"]
    period_cols, actual_periods = nearest_period_cols(sa_cols, [0.01, 0.10, 0.50, 2.00])

    vs30_bins = [
        ("$V_{s30}$ < 360 m/s", 0, 360, 250),
        ("360 <= $V_{s30}$ < 700 m/s", 360, 700, 500),
        ("$V_{s30}$ >= 700 m/s", 700, np.inf, 800),
    ]
    mag_scatter_bins = [
        ("Recorded (4<Mw<=5)", 4, 5),
        ("Recorded (5<Mw<=6)", 5, 6),
        ("Recorded (6<Mw<=7)", 6, 7),
        ("Recorded (7<Mw<=8)", 7, 8),
    ]
    pred_mags = [4.5, 5.5, 6.5, 7.5]
    rjb_grid = np.logspace(0, 2.7, 120)
    fixed_depth = float(np.nanmedian(df["Depth_km"]))
    fault_code = safe_transform(encoders["fault"], 0)
    flag_code = safe_transform(encoders["flag"], 0)

    def build_prediction_df(mag, vs30_value):
        rows = []
        for rjb in rjb_grid:
            rows.append(
                {
                    "Mag": mag,
                    "Rjb_km": rjb,
                    "log_Rjb": np.log10(rjb + 1.0),
                    "Depth_km": fixed_depth,
                    "Fault_Type_enc": fault_code,
                    "log_Vs30": np.log10(vs30_value),
                    "Intra_Inter_Flag_enc": flag_code,
                    "log_Depth_km": np.log10(fixed_depth + 1.0),
                }
            )
        return pd.DataFrame(rows)[input_cols].astype(np.float32)

    def predict_sa_curve(mag, vs30_value, period_col):
        xp = build_prediction_df(mag, vs30_value)
        yp_scaled = model.predict(scaler_x.transform(xp), verbose=0)
        yp_log = scaler_y.inverse_transform(yp_scaled)
        col_idx = sa_cols.index(period_col)
        yp = np.clip((10.0 ** yp_log[:, col_idx]), 1e-12, None)
        return np.maximum.accumulate(yp[::-1])[::-1]

    fig, axes = plt.subplots(nrows=4, ncols=3, figsize=(11, 9), sharex=True, sharey=True)
    scatter_colors = ["lightgreen", "blue", "gold", "red"]
    line_colors = ["green", "blue", "darkgoldenrod", "darkred"]

    for row, (period, period_col) in enumerate(zip(actual_periods, period_cols)):
        for col, (title, vs_min, vs_max, vs_mid) in enumerate(vs30_bins):
            ax = axes[row, col]
            df_vs = df[(df["Vs30_m_s"] >= vs_min) & (df["Vs30_m_s"] < vs_max)].copy()

            for idx, (label, mmin, mmax) in enumerate(mag_scatter_bins):
                data = df_vs[(df_vs["Mag"] > mmin) & (df_vs["Mag"] <= mmax)]
                if not data.empty:
                    ax.scatter(
                        data["Rjb_km"],
                        data[period_col],
                        s=14,
                        alpha=0.35,
                        facecolors="none",
                        edgecolors=scatter_colors[idx],
                        linewidths=0.8,
                        label=label if row == 3 and col == 0 else None,
                    )

            for idx, mag in enumerate(pred_mags):
                ax.plot(
                    rjb_grid,
                    predict_sa_curve(mag, vs_mid, period_col),
                    linewidth=2.0,
                    color=line_colors[idx],
                    label=f"Predicted Median Mw {mag}" if row == 3 and col == 0 else None,
                )

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, which="both", linestyle=":", alpha=0.55)
            ax.set_xlim(1, 500)
            if row == 0:
                ax.set_title(title, fontsize=13, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"T = {period:.2f} s", fontsize=12)

    fig.text(
        0.5,
        0.08,
        "Joyner-Boore Distance, $R_{JB}$ (km)",
        ha="center",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.5,
        "Equivalent Velocity, $V_{ea}$ (cm/s)",
        va="center",
        rotation="vertical",
        fontsize=15,
        fontweight="bold",
    )
    handles, labels = axes[3, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        fontsize=10,
        frameon=True,
        bbox_to_anchor=(0.5, 0.005),
    )
    plt.tight_layout(rect=[0.06, 0.11, 1, 0.95])
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_training_curves(history, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.history.get("loss", []), label="Train")
    axes[0].plot(history.history.get("val_loss", []), label="Validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Huber loss")
    axes[0].set_title("Loss Curve")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend()

    axes[1].plot(history.history.get("mae", []), label="Train")
    axes[1].plot(history.history.get("val_mae", []), label="Validation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].set_title("Scaled MAE Curve")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "training_curves.png"), dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA_PATH)
    parser.add_argument("--outdir", default="ann_outputs")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--max-train-seconds", type=float, default=210.0)
    args = parser.parse_args()

    start = time.time()
    seed_everything()
    configure_tensorflow()
    os.makedirs(args.outdir, exist_ok=True)

    df, x, y, groups, metadata, encoders = load_and_prepare(args.data)
    train_idx, val_idx, test_idx = grouped_split(x, y, groups)

    x_train_raw, x_val_raw, x_test_raw = x.iloc[train_idx], x.iloc[val_idx], x.iloc[test_idx]
    y_train_raw, y_val_raw, y_test_raw = y.iloc[train_idx], y.iloc[val_idx], y.iloc[test_idx]

    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    x_train = scaler_x.fit_transform(x_train_raw).astype(np.float32)
    x_val = scaler_x.transform(x_val_raw).astype(np.float32)
    x_test = scaler_x.transform(x_test_raw).astype(np.float32)
    y_train = scaler_y.fit_transform(y_train_raw).astype(np.float32)
    y_val = scaler_y.transform(y_val_raw).astype(np.float32)
    y_test = scaler_y.transform(y_test_raw).astype(np.float32)

    cfg = {
        "hidden_neurons": 9,
        "stem": 9,
        "layers": [9],
        "head": 9,
        "dropout": 0.06,
        "noise": 0.015,
        "l2": 3e-4,
        "weight_decay": 1e-5,
        "lr": 7e-4,
    }

    print("Loaded data shape:", df.shape)
    print("Input columns:", metadata["input_cols"])
    print("Extra chosen input:", metadata["extra_input"])
    print("Target columns:", len(metadata["sa_cols"]))
    print("Hidden neurons:", cfg["hidden_neurons"])
    print(
        "Split sizes:",
        f"train={len(train_idx)} ({len(np.unique(groups[train_idx]))} EQIDs),",
        f"val={len(val_idx)} ({len(np.unique(groups[val_idx]))} EQIDs),",
        f"test={len(test_idx)} ({len(np.unique(groups[test_idx]))} EQIDs)",
    )

    tf.keras.backend.clear_session()
    gc.collect()
    model = build_model(x_train.shape[1], y_train.shape[1], cfg)
    metadata["model_config"] = cfg
    train_ds = make_dataset(x_train, y_train, args.batch_size, shuffle=True)
    val_ds = make_dataset(x_val, y_val, args.batch_size)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        verbose=2,
        callbacks=[
            EarlyStopping(
                monitor="val_loss",
                patience=18,
                restore_best_weights=True,
                min_delta=1e-4,
                verbose=1,
            ),
            CosineWarmupScheduler(args.epochs, warmup_epochs=8, base_lr=cfg["lr"]),
            StopAfterSeconds(args.max_train_seconds),
            TerminateOnNaN(),
        ],
    )

    test_ds = make_dataset(x_test, y_test, args.batch_size)
    test_loss, test_mae_scaled = model.evaluate(test_ds, verbose=0)
    y_pred_scaled = model.predict(test_ds, verbose=0)
    y_pred = scaler_y.inverse_transform(y_pred_scaled)
    y_true = scaler_y.inverse_transform(y_test)

    metrics_df = evaluate_predictions(y_true, y_pred, metadata["sa_cols"])
    tau_phi_df = residual_components(df.iloc[test_idx].copy(), y_true, y_pred, metadata["sa_cols"])

    metrics_df.to_csv(os.path.join(args.outdir, "per_target_metrics_log10.csv"), index=False)
    tau_phi_df.to_csv(os.path.join(args.outdir, "tau_phi_sigma_per_period.csv"), index=False)
    plot_training_curves(history, args.outdir)
    plot_rjb_vea(
        df,
        model,
        scaler_x,
        scaler_y,
        metadata,
        encoders,
        os.path.join(args.outdir, "rjb_vs_vea_ann_medians.png"),
    )

    model_path = os.path.join(args.outdir, "best_final_model_research_ann.keras")
    artifacts_path = os.path.join(args.outdir, "preprocessing_artifacts.pkl")
    metadata_path = os.path.join(args.outdir, "metadata.json")
    model.save(model_path)
    with open(artifacts_path, "wb") as file:
        pickle.dump(
            {
                "scaler_x": scaler_x,
                "scaler_y": scaler_y,
                "encoders": encoders,
                "metadata": metadata,
            },
            file,
        )
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    overall = {
        "test_loss_scaled": float(test_loss),
        "test_mae_scaled": float(test_mae_scaled),
        "overall_mae_log10": float(mean_absolute_error(y_true.flatten(), y_pred.flatten())),
        "overall_rmse_log10": float(
            np.sqrt(mean_squared_error(y_true.flatten(), y_pred.flatten()))
        ),
        "overall_r2_log10": float(r2_score(y_true.flatten(), y_pred.flatten())),
        "mean_tau": float(tau_phi_df["Tau"].mean()),
        "mean_phi": float(tau_phi_df["Phi"].mean()),
        "mean_sigma": float(tau_phi_df["Sigma"].mean()),
        "epochs_run": int(len(history.history.get("loss", []))),
        "runtime_seconds": float(time.time() - start),
    }
    with open(os.path.join(args.outdir, "overall_summary.json"), "w", encoding="utf-8") as file:
        json.dump(overall, file, indent=2)

    print("\nOverall summary:")
    for key, value in overall.items():
        print(f"{key}: {value}")
    print("\nSaved outputs in:", args.outdir)
    print("Model:", model_path)
    print("Main figure:", os.path.join(args.outdir, "rjb_vs_vea_ann_medians.png"))


if __name__ == "__main__":
    main()
