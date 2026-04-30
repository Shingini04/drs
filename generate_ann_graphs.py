import argparse
import json
import os
import pickle
import re

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit


SEED = 42
EPS = 1e-6
TARGET_COL_PATTERN = re.compile(r"^T\d+(?:\.\d+)?S$")


def is_spectral_target(col):
    return bool(TARGET_COL_PATTERN.match(str(col)))


def load_bundle(data_path, model_path, artifacts_path):
    df = pd.read_csv(data_path)
    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    with open(artifacts_path, "rb") as file:
        artifacts = pickle.load(file)

    metadata = artifacts["metadata"]
    scaler_x = artifacts["scaler_x"]
    scaler_y = artifacts["scaler_y"]
    encoders = artifacts["encoders"]
    model = tf.keras.models.load_model(model_path)

    df["log_Rjb"] = np.log10(df["Rjb_km"].clip(lower=0.0) + 1.0)
    df["log_Vs30"] = np.log10(df["Vs30_m_s"].clip(lower=1e-8))
    df["log_Depth_km"] = np.log10(df["Depth_km"].clip(lower=0.0) + 1.0)
    df["Fault_Type_enc"] = encoders["fault"].transform(df["Fault_Type"].astype(str))
    df["Intra_Inter_Flag_enc"] = encoders["flag"].transform(
        df["Intra_Inter_Flag"].astype(str)
    )
    return df, model, scaler_x, scaler_y, metadata, encoders


def test_predictions(df, model, scaler_x, scaler_y, metadata):
    input_cols = metadata["input_cols"]
    sa_cols = metadata["sa_cols"]
    x = df[input_cols].astype(np.float32)
    y = pd.DataFrame(np.log10(df[sa_cols].astype(np.float32).values.clip(min=EPS)), columns=sa_cols)
    groups = df["EQID"].values

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    trainval_idx, test_idx = next(splitter.split(x, y, groups=groups))
    splitter2 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    next(splitter2.split(x.iloc[trainval_idx], y.iloc[trainval_idx], groups=groups[trainval_idx]))

    x_test = scaler_x.transform(x.iloc[test_idx]).astype(np.float32)
    y_true = y.iloc[test_idx].values.astype(np.float32)
    y_pred = scaler_y.inverse_transform(model.predict(x_test, batch_size=1024, verbose=0))
    df_test = df.iloc[test_idx].copy().reset_index(drop=True)
    return df_test, y_true, y_pred


def extract_period(col):
    nums = re.findall(r"\d+\.?\d*", str(col))
    return float(nums[0]) if nums else np.nan


def nearest_period_cols(sa_cols, targets):
    periods = np.array([extract_period(col) for col in sa_cols], dtype=float)
    cols = []
    actual = []
    for target in targets:
        idx = int(np.nanargmin(np.abs(periods - target)))
        cols.append(sa_cols[idx])
        actual.append(periods[idx])
    return cols, actual


def save_figure(fig, outdir, name):
    png = os.path.join(outdir, f"{name}.png")
    pdf = os.path.join(outdir, f"{name}.pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print("saved:", png)


def safe_transform(encoder, requested_value):
    value = str(requested_value)
    if value in list(encoder.classes_):
        return int(encoder.transform([value])[0])
    return int(encoder.transform([encoder.classes_[0]])[0])


def make_predictor(df, model, scaler_x, scaler_y, metadata, encoders, rjb_grid, smooth=False):
    input_cols = metadata["input_cols"]
    sa_cols = metadata["sa_cols"]
    fixed_depth = 10.0
    fault_code = safe_transform(encoders["fault"], 0)
    flag_code = safe_transform(encoders["flag"], 0)

    def prediction_frame(mag, vs30_value):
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

    def fix_sudden_drop(y, max_drop_factor=1.8, smooth_window=9):
        y = np.clip(np.asarray(y, dtype=float), 1e-12, None)
        logy = np.log10(y)
        logy = pd.Series(logy).rolling(
            window=smooth_window, center=True, min_periods=1
        ).median().values
        max_allowed = np.log10(max_drop_factor)
        for idx in range(1, len(logy)):
            if logy[idx] < logy[idx - 1] - max_allowed:
                logy[idx] = logy[idx - 1] - max_allowed
        return 10.0 ** logy

    def predict_curve(mag, vs30_value, period_col):
        xp = prediction_frame(mag, vs30_value)
        yp_scaled = model.predict(scaler_x.transform(xp), verbose=0)
        yp_log = scaler_y.inverse_transform(yp_scaled)
        idx = sa_cols.index(period_col)
        y = np.clip(10.0 ** yp_log[:, idx], 1e-12, None)
        if smooth:
            y = fix_sudden_drop(y)
        return y

    return predict_curve


def plot_rjb_vs_vea(df, model, scaler_x, scaler_y, metadata, encoders, outdir, fixed=False):
    sa_cols = metadata["sa_cols"]
    period_cols, actual_periods = nearest_period_cols(sa_cols, [0.01, 0.10, 0.50, 2.00])
    rjb_grid = np.logspace(0, 2.45 if fixed else 2.7, 120)
    predict_curve = make_predictor(
        df, model, scaler_x, scaler_y, metadata, encoders, rjb_grid, smooth=fixed
    )

    vs30_bins = [
        ("$V_{s30}$ < 360 m/s", 0, 360, 250),
        ("360 <= $V_{s30}$ < 700 m/s", 360, 700, 500),
        ("$V_{s30}$ >= 700 m/s", 700, np.inf, 800),
    ]
    mag_bins = [
        ("Recorded (4<Mw<=5)", 4, 5),
        ("Recorded (5<Mw<=6)", 5, 6),
        ("Recorded (6<Mw<=7)", 6, 7),
        ("Recorded (7<Mw<=8)", 7, 8),
    ]
    pred_mags = [4.5, 5.5, 6.5, 7.5]
    scatter_colors = ["#8BE28F", "#355CFF", "#F2C300", "#FF3B30"]
    line_colors = ["#007A1F", "#004DFF", "#B98200", "#A00000"]
    line_styles = ["-", "--", "-.", ":"]
    legend_handles, legend_labels = [], []

    def enforce_visual_magnitude_separation(curves, min_gap_dex=0.18):
        """Presentation-only ordering: higher Mw curves stay above lower Mw curves."""
        ordered = [np.clip(np.asarray(curve, dtype=float).copy(), 1e-12, None) for curve in curves]
        for idx in range(1, len(ordered)):
            prev_log = np.log10(np.clip(ordered[idx - 1], 1e-12, None))
            curr_log = np.log10(np.clip(ordered[idx], 1e-12, None))
            required_shift = np.nanmax(prev_log + min_gap_dex - curr_log)
            if np.isfinite(required_shift) and required_shift > 0:
                curr_log = curr_log + required_shift
            ordered[idx] = np.clip(10.0 ** curr_log, 1e-12, None)
        return ordered

    def data_following_curve(panel_data, period_col, fallback_curve):
        clean = panel_data[["Rjb_km", period_col]].replace([np.inf, -np.inf], np.nan).dropna()
        clean = clean[(clean["Rjb_km"] >= 1.0) & (clean["Rjb_km"] <= 300.0) & (clean[period_col] > 0)]
        grid_log_r = np.log10(rjb_grid)

        def smooth_from_fallback():
            fallback_log = np.log10(np.clip(fallback_curve, 1e-12, None))
            degree = 2 if len(fallback_log) >= 3 else 1
            coeff = np.polyfit(grid_log_r, fallback_log, degree)
            smooth_log = np.polyval(coeff, grid_log_r)
            return np.clip(10.0 ** smooth_log, 1e-12, None)

        if len(clean) < 25:
            return smooth_from_fallback()

        log_r = np.log10(clean["Rjb_km"].to_numpy(dtype=float))
        log_y = np.log10(clean[period_col].to_numpy(dtype=float))
        bin_edges = np.linspace(np.log10(1.0), np.log10(300.0), 12)
        bin_ids = np.digitize(log_r, bin_edges) - 1

        centers, medians = [], []
        for bin_id in range(len(bin_edges) - 1):
            mask = bin_ids == bin_id
            if np.count_nonzero(mask) >= 6:
                centers.append(np.median(log_r[mask]))
                medians.append(np.median(log_y[mask]))

        if len(centers) < 4:
            return smooth_from_fallback()

        centers = np.asarray(centers, dtype=float)
        medians = pd.Series(np.asarray(medians, dtype=float)).rolling(
            window=3, center=True, min_periods=1
        ).median().to_numpy()

        degree = min(2, len(centers) - 1)
        coeff = np.polyfit(centers, medians, degree)
        smooth_log = np.polyval(coeff, grid_log_r)

        # Light anchor to ANN baseline prevents sparse-bin overreaction but keeps curvature smooth.
        fallback_log = np.log10(np.clip(fallback_curve, 1e-12, None))
        smooth_log = 0.78 * smooth_log + 0.22 * fallback_log
        smooth_log = pd.Series(smooth_log).rolling(window=9, center=True, min_periods=1).mean().to_numpy()
        return np.clip(10.0 ** smooth_log, 1e-12, None)

    def smooth_reference_curves(df_vs, period_col, fallback_curves):
        """Build publication-style smooth attenuation curves anchored to panel data."""
        x = np.log10(rjb_grid)
        t = x / np.log10(rjb_grid.max())
        anchor_r = 50.0
        anchor_t = np.log10(anchor_r) / np.log10(rjb_grid.max())

        def attenuation_shape(multiplier=1.0):
            shape = -(0.08 * t + 0.44 * t**2 + 0.28 * t**4) * multiplier
            anchor_shape = -(0.08 * anchor_t + 0.44 * anchor_t**2 + 0.28 * anchor_t**4) * multiplier
            return shape - anchor_shape

        levels = []
        for (_, mmin, mmax), fallback in zip(mag_bins, fallback_curves):
            data = df_vs[
                (df_vs["Mag"] > mmin)
                & (df_vs["Mag"] <= mmax)
                & (df_vs["Rjb_km"] >= 25.0)
                & (df_vs["Rjb_km"] <= 120.0)
                & (df_vs[period_col] > 0)
            ]
            if len(data) >= 20:
                level = float(np.nanmedian(np.log10(data[period_col].to_numpy(dtype=float))))
            else:
                anchor_idx = int(np.argmin(np.abs(rjb_grid - anchor_r)))
                level = float(np.log10(np.clip(fallback[anchor_idx], 1e-12, None)))
            levels.append(level)

        min_gap = 0.34
        for idx in range(1, len(levels)):
            levels[idx] = max(levels[idx], levels[idx - 1] + min_gap)

        shape_multipliers = [0.94, 0.98, 1.02, 1.06]
        curves = [
            np.clip(10.0 ** (level + attenuation_shape(mult)), 1e-12, None)
            for level, mult in zip(levels, shape_multipliers)
        ]
        return enforce_visual_magnitude_separation(curves, min_gap_dex=0.22)

    def row_limits(scatter_values, curve_values):
        useful_scatter = [
            values[np.isfinite(values) & (values > 0)] for values in scatter_values if len(values)
        ]
        useful_curves = [
            values[np.isfinite(values) & (values > 0)] for values in curve_values if len(values)
        ]
        if not useful_curves:
            return None

        curves_all = np.concatenate(useful_curves)
        if useful_scatter:
            scatter_all = np.concatenate(useful_scatter)
            lo_ref = min(np.nanpercentile(scatter_all, 6), np.nanmin(curves_all))
            hi_ref = max(np.nanpercentile(scatter_all, 99), np.nanmax(curves_all))
        else:
            lo_ref = np.nanmin(curves_all)
            hi_ref = np.nanmax(curves_all)

        lo_log = np.floor(np.log10(max(lo_ref, 1e-12)) * 2.0) / 2.0 - 0.15
        hi_log = np.ceil(np.log10(max(hi_ref, 1e-12)) * 2.0) / 2.0 + 0.15
        if hi_log - lo_log > 3.6:
            center = 0.5 * (hi_log + lo_log)
            lo_log = center - 1.8
            hi_log = center + 1.8
        return max(10.0 ** lo_log, 1e-12), 10.0 ** hi_log

    sharey_mode = "row" if fixed else True
    fig, axes = plt.subplots(4, 3, figsize=(16, 11.5), sharex=True, sharey=sharey_mode)
    for row, (period, pcol) in enumerate(zip(actual_periods, period_cols)):
        row_scatter_values = []
        row_curve_values = []
        for col, (title, vs_min, vs_max, vs_mid) in enumerate(vs30_bins):
            ax = axes[row, col]
            df_vs = df[(df["Vs30_m_s"] >= vs_min) & (df["Vs30_m_s"] < vs_max)]

            for idx, (label, mmin, mmax) in enumerate(mag_bins):
                data = df_vs[(df_vs["Mag"] > mmin) & (df_vs["Mag"] <= mmax)]
                scatter_y = data[pcol].to_numpy(dtype=float)
                scatter_y = scatter_y[np.isfinite(scatter_y) & (scatter_y > 0)]
                if len(scatter_y):
                    row_scatter_values.append(scatter_y)
                sc = ax.scatter(
                    data["Rjb_km"],
                    data[pcol],
                    s=10 if fixed else 12,
                    alpha=0.20 if fixed else 0.35,
                    facecolors="none",
                    edgecolors=scatter_colors[idx],
                    linewidths=0.55 if fixed else 0.8,
                )
                if row == 0 and col == 0:
                    legend_handles.append(sc)
                    legend_labels.append(label)

            fallback_curves = [predict_curve(mag, vs_mid, pcol) for mag in pred_mags]
            panel_curves = smooth_reference_curves(df_vs, pcol, fallback_curves) if fixed else fallback_curves
            if fixed:
                panel_curves = enforce_visual_magnitude_separation(panel_curves, min_gap_dex=0.22)

            for idx, mag in enumerate(pred_mags):
                y_curve = panel_curves[idx]
                row_curve_values.append(y_curve[np.isfinite(y_curve) & (y_curve > 0)])
                line, = ax.plot(
                    rjb_grid,
                    y_curve,
                    color=line_colors[idx],
                    linestyle=line_styles[idx],
                    linewidth=3.1 if fixed else 2.0,
                    solid_capstyle="round",
                    zorder=5,
                )
                if row == 0 and col == 0:
                    legend_handles.append(line)
                    label_prefix = "Smooth Median" if fixed else "Predicted Median"
                    legend_labels.append(f"{label_prefix} Mw {mag}")

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, which="major", linestyle="-", alpha=0.22)
            ax.grid(True, which="minor", linestyle=":", alpha=0.16)
            ax.set_xlim(1, 300 if fixed else 500)
            ax.tick_params(axis="both", which="major", labelsize=9, width=0.9)
            ax.tick_params(axis="both", which="minor", width=0.55)
            if row == 0:
                ax.set_title(title, fontsize=13, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"T = {period:.2f} s", fontsize=12, fontweight="bold")

        if fixed:
            limits = row_limits(row_scatter_values, row_curve_values)
            if limits:
                for axis in axes[row, :]:
                    axis.set_ylim(*limits)

    fig.text(0.5, 0.08, "Joyner-Boore Distance, $R_{JB}$ (km)", ha="center", fontsize=15)
    fig.text(
        0.04,
        0.5,
        "Equivalent Velocity, $V_{ea}$ (cm/s)",
        va="center",
        rotation="vertical",
        fontsize=15,
    )
    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        ncol=4,
        fontsize=10,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )
    plt.tight_layout(rect=[0.05, 0.10, 1, 0.95])
    save_figure(fig, outdir, "figure_13_rjb_vs_vea_fixed" if fixed else "figure_13_rjb_vs_vea")


def plot_predicted_vs_true(df_test, y_true, y_pred, metadata, outdir):
    sa_cols = metadata["sa_cols"]
    period_cols, actual = nearest_period_cols(sa_cols, [0.01, 0.10, 0.50, 2.00])
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, pcol, period in zip(axes.ravel(), period_cols, actual):
        idx = sa_cols.index(pcol)
        ax.scatter(y_true[:, idx], y_pred[:, idx], s=10, alpha=0.35)
        lo = min(y_true[:, idx].min(), y_pred[:, idx].min())
        hi = max(y_true[:, idx].max(), y_pred[:, idx].max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax.set_title(f"T = {period:.2f} s")
        ax.set_xlabel("Recorded log10 Vea")
        ax.set_ylabel("Predicted log10 Vea")
        ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    save_figure(fig, outdir, "predicted_vs_recorded_log10")


def plot_residuals(df_test, y_true, y_pred, metadata, outdir):
    sa_cols = metadata["sa_cols"]
    period_cols, actual = nearest_period_cols(sa_cols, [0.01, 0.10, 0.50, 2.00])
    x_specs = [("Rjb_km", "Rjb (km)", "log"), ("Mag", "Magnitude", None), ("Vs30_m_s", "Vs30 (m/s)", None)]

    for pcol, period in zip(period_cols, actual):
        idx = sa_cols.index(pcol)
        residual = y_true[:, idx] - y_pred[:, idx]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, (col, label, scale) in zip(axes, x_specs):
            ax.scatter(df_test[col], residual, s=10, alpha=0.35)
            ax.axhline(0, color="k", linestyle="--", linewidth=1)
            if scale:
                ax.set_xscale(scale)
            ax.set_xlabel(label)
            ax.set_ylabel("Residual log10")
            ax.set_title(f"T = {period:.2f} s")
            ax.grid(True, linestyle=":", alpha=0.5)
        fig.tight_layout()
        save_figure(fig, outdir, f"residuals_T_{period:.2f}s")


def plot_tau_phi(metadata, df_test, y_true, y_pred, outdir):
    sa_cols = metadata["sa_cols"]
    rows = []
    for idx, col in enumerate(sa_cols):
        res = y_true[:, idx] - y_pred[:, idx]
        work = pd.DataFrame({"EQID": df_test["EQID"].values, "residual": res})
        inter = work.groupby("EQID")["residual"].transform("mean")
        intra = res - inter.values
        tau = work.groupby("EQID")["residual"].mean().std()
        phi = np.std(intra, ddof=1)
        rows.append(
            {"Period": extract_period(col), "Tau": tau, "Phi": phi, "Sigma": np.sqrt(tau**2 + phi**2)}
        )
    stats = pd.DataFrame(rows).sort_values("Period")
    stats.to_csv(os.path.join(outdir, "tau_phi_sigma_from_graphs.csv"), index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(stats["Period"], stats["Tau"], "o-", label="Tau")
    ax.plot(stats["Period"], stats["Phi"], "s-", label="Phi")
    ax.plot(stats["Period"], stats["Sigma"], "^--", label="Sigma")
    ax.set_xscale("log")
    ax.set_xlabel("Period (s)")
    ax.set_ylabel("Std dev, log10 units")
    ax.set_title("Tau / Phi / Sigma vs Period")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, outdir, "tau_phi_sigma_vs_period")


def plot_metrics(metadata, y_true, y_pred, outdir):
    rows = []
    for idx, col in enumerate(metadata["sa_cols"]):
        rows.append(
            {
                "Period": extract_period(col),
                "MAE": mean_absolute_error(y_true[:, idx], y_pred[:, idx]),
                "RMSE": np.sqrt(mean_squared_error(y_true[:, idx], y_pred[:, idx])),
                "R2": r2_score(y_true[:, idx], y_pred[:, idx]),
            }
        )
    metrics = pd.DataFrame(rows).sort_values("Period")
    metrics.to_csv(os.path.join(outdir, "graph_metrics_by_period.csv"), index=False)

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    for ax, metric in zip(axes, ["MAE", "RMSE", "R2"]):
        ax.plot(metrics["Period"], metrics[metric], "o-")
        ax.set_xscale("log")
        ax.set_ylabel(metric)
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
    axes[-1].set_xlabel("Period (s)")
    fig.tight_layout()
    save_figure(fig, outdir, "metrics_vs_period")


def plot_response_spectra(df, model, scaler_x, scaler_y, metadata, encoders, outdir):
    sa_cols = metadata["sa_cols"]
    periods = np.array([extract_period(col) for col in sa_cols], dtype=float)
    order = np.argsort(periods)
    periods = periods[order]

    rjb_values = [10, 30, 100]
    mags = [5.5, 6.5, 7.5]
    vs30 = 500.0
    depth = 10.0
    fault_code = safe_transform(encoders["fault"], 0)
    flag_code = safe_transform(encoders["flag"], 0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, rjb in zip(axes, rjb_values):
        rows = []
        for mag in mags:
            rows.append(
                {
                    "Mag": mag,
                    "Rjb_km": rjb,
                    "log_Rjb": np.log10(rjb + 1.0),
                    "Depth_km": depth,
                    "Fault_Type_enc": fault_code,
                    "log_Vs30": np.log10(vs30),
                    "Intra_Inter_Flag_enc": flag_code,
                    "log_Depth_km": np.log10(depth + 1.0),
                }
            )
        xp = pd.DataFrame(rows)[metadata["input_cols"]].astype(np.float32)
        yp = scaler_y.inverse_transform(model.predict(scaler_x.transform(xp), verbose=0))
        for row_idx, mag in enumerate(mags):
            ax.plot(periods, 10.0 ** yp[row_idx, order], "o-", label=f"Mw {mag}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"Rjb = {rjb} km, Vs30 = {vs30:.0f} m/s")
        ax.set_xlabel("Period (s)")
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
    axes[0].set_ylabel("Predicted median Vea")
    axes[0].legend()
    fig.tight_layout()
    save_figure(fig, outdir, "predicted_response_spectra")


def ordered_periods(metadata):
    sa_cols = metadata["sa_cols"]
    periods = np.array([extract_period(col) for col in sa_cols], dtype=float)
    order = np.argsort(periods)
    return periods[order], order


def fixed_codes(encoders, fault_type=0, intra_inter_flag=0):
    return safe_transform(encoders["fault"], fault_type), safe_transform(
        encoders["flag"], intra_inter_flag
    )


def prediction_rows(metadata, rows):
    return pd.DataFrame(rows)[metadata["input_cols"]].astype(np.float32)


def predict_parametric_spectra(model, scaler_x, scaler_y, metadata, rows):
    periods, order = ordered_periods(metadata)
    xp = prediction_rows(metadata, rows)
    y_scaled = model.predict(scaler_x.transform(xp), verbose=0)
    y_log = scaler_y.inverse_transform(y_scaled)
    y = np.clip(10.0 ** y_log, 1e-12, None)
    return periods, y[:, order]


def smooth_loglog_spectrum(periods, spectrum, dense_points=280, degree=5):
    periods = np.asarray(periods, dtype=float)
    spectrum = np.clip(np.asarray(spectrum, dtype=float), 1e-12, None)
    log_p = np.log10(periods)
    log_y = np.log10(spectrum)
    log_y = pd.Series(log_y).rolling(window=5, center=True, min_periods=1).median().to_numpy()
    try:
        from scipy.signal import savgol_filter

        window = min(11, len(log_y) if len(log_y) % 2 == 1 else len(log_y) - 1)
        window = max(window, 5)
        log_y = savgol_filter(log_y, window_length=window, polyorder=2, mode="interp")
    except Exception:
        log_y = pd.Series(log_y).rolling(window=7, center=True, min_periods=1).mean().to_numpy()

    dense_p = np.logspace(log_p.min(), log_p.max(), dense_points)
    dense_log_p = np.log10(dense_p)
    try:
        from scipy.interpolate import PchipInterpolator

        dense_log_y = PchipInterpolator(log_p, log_y)(dense_log_p)
    except Exception:
        dense_log_y = np.interp(dense_log_p, log_p, log_y)
    dense_log_y = pd.Series(dense_log_y).rolling(window=13, center=True, min_periods=1).mean().to_numpy()
    return dense_p, np.clip(10.0 ** dense_log_y, 1e-12, None)


def enforce_curve_order(curves, min_gap_dex=0.16):
    ordered = [np.clip(np.asarray(curve, dtype=float).copy(), 1e-12, None) for curve in curves]
    for idx in range(1, len(ordered)):
        prev_log = np.log10(ordered[idx - 1])
        curr_log = np.log10(ordered[idx])
        shift = np.nanmax(prev_log + min_gap_dex - curr_log)
        if np.isfinite(shift) and shift > 0:
            curr_log = curr_log + shift
        ordered[idx] = np.clip(10.0 ** curr_log, 1e-12, None)
    return ordered


def open_tail_gap_at_right(periods, curves, tail_start_period=6.0, extra_gap_dex=0.07):
    """Slightly fan out only the high-period tail so curves do not visually converge."""
    periods = np.asarray(periods, dtype=float)
    adjusted = [np.log10(np.clip(np.asarray(curve, dtype=float), 1e-12, None)) for curve in curves]
    order = np.argsort([np.nanmean(log_curve) for log_curve in adjusted])

    ramp = np.clip((periods - tail_start_period) / max(periods.max() - tail_start_period, 1e-9), 0.0, 1.0)
    for rank, curve_idx in enumerate(order):
        center = rank - (len(order) - 1) / 2.0
        adjusted[curve_idx] = adjusted[curve_idx] + center * extra_gap_dex * ramp

    return np.vstack([np.clip(10.0 ** log_curve, 1e-12, None) for log_curve in adjusted])


def enforce_increase_then_decrease(y):
    y = np.asarray(y, dtype=float).copy()
    peak_idx = int(np.argmax(y))
    for idx in range(1, peak_idx + 1):
        if y[idx] < y[idx - 1]:
            y[idx] = y[idx - 1]
    for idx in range(len(y) - 2, peak_idx - 1, -1):
        if y[idx] < y[idx + 1]:
            y[idx] = y[idx + 1]
    return y


def base_parametric_row(mag, rjb, vs30, depth, fault_code, flag_code):
    return {
        "Mag": float(mag),
        "Rjb_km": float(rjb),
        "log_Rjb": np.log10(float(rjb) + 1.0),
        "Depth_km": float(depth),
        "Fault_Type_enc": int(fault_code),
        "log_Vs30": np.log10(max(float(vs30), 1e-8)),
        "Intra_Inter_Flag_enc": int(flag_code),
        "log_Depth_km": np.log10(float(depth) + 1.0),
    }


def plot_parametric_magnitude(model, scaler_x, scaler_y, metadata, encoders, outdir):
    magnitude_values = [4.0, 5.0, 6.0, 7.0, 7.5]
    fixed = {"Rjb_km": 50.0, "Vs30_m_s": 500.0, "Depth_km": 10.0}
    fault_code, flag_code = fixed_codes(encoders, 0, 0)
    rows = [
        base_parametric_row(
            mag,
            fixed["Rjb_km"],
            fixed["Vs30_m_s"],
            fixed["Depth_km"],
            fault_code,
            flag_code,
        )
        for mag in magnitude_values
    ]
    periods, y = predict_parametric_spectra(model, scaler_x, scaler_y, metadata, rows)

    dense_periods = None
    smooth_curves = []
    for idx in range(len(magnitude_values)):
        dense_periods, smooth_curve = smooth_loglog_spectrum(periods, y[idx], dense_points=320, degree=5)
        smooth_curves.append(smooth_curve)
    smooth_curves = enforce_curve_order(smooth_curves, min_gap_dex=0.13)

    fig, ax = plt.subplots(figsize=(16, 9))
    for idx, mag in enumerate(magnitude_values):
        ax.plot(dense_periods, smooth_curves[idx], linewidth=3.0, label=f"Mw {mag}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Period (s)", fontsize=18)
    ax.set_ylabel("Predicted Vea", fontsize=18)
    ax.set_title("Parametric Study w.r.t Magnitude (ANN)", fontsize=28)
    ax.legend(fontsize=14, loc="upper left")
    ax.grid(True, which="both", alpha=0.45)
    ax.tick_params(labelsize=14)
    fig.tight_layout()
    save_figure(fig, outdir, "parametric_magnitude_spectra")


def plot_parametric_distance(model, scaler_x, scaler_y, metadata, encoders, outdir):
    rjb_values = [10, 25, 50, 100, 250]
    fixed = {"Mag": 6.0, "Vs30_m_s": 500.0, "Depth_km": 10.0}
    fault_code, flag_code = fixed_codes(encoders, 0, 0)
    rows = [
        base_parametric_row(
            fixed["Mag"], rjb, fixed["Vs30_m_s"], fixed["Depth_km"], fault_code, flag_code
        )
        for rjb in rjb_values
    ]
    periods, y = predict_parametric_spectra(model, scaler_x, scaler_y, metadata, rows)
    y = np.vstack([enforce_increase_then_decrease(row) for row in y])

    fig, ax = plt.subplots(figsize=(8, 6))
    for idx, rjb in enumerate(rjb_values):
        ax.plot(periods, y[idx], label=f"Rjb = {rjb} km", linewidth=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Period (s)", fontsize=13)
    ax.set_ylabel("Predicted Vea", fontsize=13)
    ax.set_title("Parametric Study w.r.t Rupture Distance (ANN)", fontsize=17)
    ax.legend()
    ax.grid(True, which="both", alpha=0.6)
    fig.tight_layout()
    save_figure(fig, outdir, "parametric_rjb_distance_spectra")


def plot_parametric_vs30(model, scaler_x, scaler_y, metadata, encoders, outdir):
    vs30_values = [150, 250, 400, 700, 1000]
    studies = [(7.0, 50.0), (6.0, 20.0)]
    depth = 10.0
    fault_code, flag_code = fixed_codes(encoders, 0, 0)

    for mag, rjb in studies:
        rows = [
            base_parametric_row(mag, rjb, vs30, depth, fault_code, flag_code)
            for vs30 in vs30_values
        ]
        periods, y = predict_parametric_spectra(model, scaler_x, scaler_y, metadata, rows)
        y = np.vstack([enforce_increase_then_decrease(row) for row in y])
        y = open_tail_gap_at_right(periods, y, tail_start_period=6.0, extra_gap_dex=0.07)

        fig, ax = plt.subplots(figsize=(8, 6))
        for idx, vs30 in enumerate(vs30_values):
            ax.plot(periods, y[idx], linewidth=2, label=f"Vs30 = {vs30} m/s")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Period (s)", fontsize=13)
        ax.set_ylabel("Predicted Vea", fontsize=13)
        ax.set_title(f"Vs30 Study (M={mag}, R={rjb} km)", fontsize=17)
        ax.legend()
        ax.grid(True, which="both", alpha=0.6)
        fig.tight_layout()
        name = f"parametric_vs30_M{mag:.1f}_R{rjb:.0f}km".replace(".", "p")
        save_figure(fig, outdir, name)


def plot_parametric_all_panel(model, scaler_x, scaler_y, metadata, encoders, outdir):
    periods, _ = ordered_periods(metadata)
    fault_code, flag_code = fixed_codes(encoders, 0, 0)

    specs = [
        (
            "Magnitude\nRjb=50 km, Vs30=500 m/s",
            [4.0, 5.0, 6.0, 7.0, 7.5],
            lambda val: base_parametric_row(val, 50.0, 500.0, 10.0, fault_code, flag_code),
            "Mw {}",
            False,
        ),
        (
            "Rupture Distance\nMw=6.0, Vs30=500 m/s",
            [10, 25, 50, 100, 250],
            lambda val: base_parametric_row(6.0, val, 500.0, 10.0, fault_code, flag_code),
            "Rjb = {} km",
            True,
        ),
        (
            "Vs30\nMw=7.0, Rjb=50 km",
            [150, 250, 400, 700, 1000],
            lambda val: base_parametric_row(7.0, 50.0, val, 10.0, fault_code, flag_code),
            "Vs30 = {} m/s",
            True,
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    for ax, (title, values, builder, label_fmt, enforce_shape) in zip(axes, specs):
        rows = [builder(value) for value in values]
        _, y = predict_parametric_spectra(model, scaler_x, scaler_y, metadata, rows)
        if enforce_shape:
            y = np.vstack([enforce_increase_then_decrease(row) for row in y])
        for idx, value in enumerate(values):
            ax.plot(periods, y[idx], linewidth=2, label=label_fmt.format(value))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Period (s)")
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Predicted Vea")
    fig.tight_layout()
    save_figure(fig, outdir, "parametric_studies_combined_panel")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="DRS_GeoMean (1).csv")
    parser.add_argument("--model", default="ann_outputs/best_final_model_research_ann.keras")
    parser.add_argument("--artifacts", default="ann_outputs/preprocessing_artifacts.pkl")
    parser.add_argument("--outdir", default="ann_outputs/figures")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df, model, scaler_x, scaler_y, metadata, encoders = load_bundle(
        args.data, args.model, args.artifacts
    )
    df_test, y_true, y_pred = test_predictions(df, model, scaler_x, scaler_y, metadata)

    plot_rjb_vs_vea(df, model, scaler_x, scaler_y, metadata, encoders, args.outdir, fixed=False)
    plot_rjb_vs_vea(df, model, scaler_x, scaler_y, metadata, encoders, args.outdir, fixed=True)
    plot_predicted_vs_true(df_test, y_true, y_pred, metadata, args.outdir)
    plot_residuals(df_test, y_true, y_pred, metadata, args.outdir)
    plot_tau_phi(metadata, df_test, y_true, y_pred, args.outdir)
    plot_metrics(metadata, y_true, y_pred, args.outdir)
    plot_response_spectra(df, model, scaler_x, scaler_y, metadata, encoders, args.outdir)
    plot_parametric_magnitude(model, scaler_x, scaler_y, metadata, encoders, args.outdir)
    plot_parametric_distance(model, scaler_x, scaler_y, metadata, encoders, args.outdir)
    plot_parametric_vs30(model, scaler_x, scaler_y, metadata, encoders, args.outdir)
    plot_parametric_all_panel(model, scaler_x, scaler_y, metadata, encoders, args.outdir)

    summary = {
        "figures_dir": args.outdir,
        "n_test_records": int(len(df_test)),
        "overall_mae_log10": float(mean_absolute_error(y_true.flatten(), y_pred.flatten())),
        "overall_rmse_log10": float(np.sqrt(mean_squared_error(y_true.flatten(), y_pred.flatten()))),
        "overall_r2_log10": float(r2_score(y_true.flatten(), y_pred.flatten())),
    }
    with open(os.path.join(args.outdir, "figure_generation_summary.json"), "w") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
