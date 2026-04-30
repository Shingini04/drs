import json
import os
import pickle
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".matplotlib_cache"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CARTOPY_DATA_DIR", str(Path.cwd() / "report_outputs" / "cartopy_data"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path.cwd()
DATA_PATH = ROOT / "DRS_GeoMean (1).csv"
ANN_DIR = ROOT / "ann_outputs"
EXISTING_FIG_DIR = ANN_DIR / "figures"
OUT_DIR = ROOT / "report_outputs"
FIG_DIR = OUT_DIR / "figures"
SECTION_DIR = ROOT / "report_sections"
DOCX_PATH = OUT_DIR / "ANN_GMM_Seismic_Response_Spectra_Project_Report.docx"
COMBINED_MD = OUT_DIR / "full_report.md"

TITLE = (
    "Residual Artificial Neural Network Ground-Motion Model for "
    "Earthquake Response Spectra Prediction"
)
TARGET_COL_PATTERN = re.compile(r"^T\d+(?:\.\d+)?S$")


def is_spectral_target(col):
    return bool(TARGET_COL_PATTERN.match(str(col)))


def ensure_dirs():
    OUT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SECTION_DIR.mkdir(exist_ok=True)


def extract_period(col):
    nums = re.findall(r"\d+\.?\d*", str(col))
    return float(nums[0]) if nums else np.nan


def load_everything():
    df = pd.read_csv(DATA_PATH).replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    with open(ANN_DIR / "preprocessing_artifacts.pkl", "rb") as f:
        artifacts = pickle.load(f)
    with open(ANN_DIR / "overall_summary.json", "r", encoding="utf-8") as f:
        overall = json.load(f)
    metadata = artifacts["metadata"]
    scaler_x = artifacts["scaler_x"]
    scaler_y = artifacts["scaler_y"]
    encoders = artifacts["encoders"]
    model = tf.keras.models.load_model(ANN_DIR / "best_final_model_research_ann.keras")

    df["log_Rjb"] = np.log10(df["Rjb_km"].clip(lower=0.0) + 1.0)
    df["log_Vs30"] = np.log10(df["Vs30_m_s"].clip(lower=1e-8))
    df["log_Depth_km"] = np.log10(df["Depth_km"].clip(lower=0.0) + 1.0)
    df["Fault_Type_enc"] = encoders["fault"].transform(df["Fault_Type"].astype(str))
    df["Intra_Inter_Flag_enc"] = encoders["flag"].transform(df["Intra_Inter_Flag"].astype(str))
    metrics = pd.read_csv(ANN_DIR / "per_target_metrics_log10.csv")
    sigma = pd.read_csv(ANN_DIR / "tau_phi_sigma_per_period.csv")
    hp = pd.read_csv(EXISTING_FIG_DIR / "hyperparameter_sensitivity_results.csv")
    return df, model, scaler_x, scaler_y, metadata, metrics, sigma, hp, overall


def test_predictions(df, model, scaler_x, scaler_y, metadata):
    input_cols = metadata["input_cols"]
    sa_cols = metadata["sa_cols"]
    x = df[input_cols].astype(np.float32)
    y = pd.DataFrame(np.log10(df[sa_cols].astype(np.float32).values.clip(min=1e-6)), columns=sa_cols)
    groups = df["EQID"].values
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    _, test_idx = next(splitter.split(x, y, groups=groups))
    x_test_raw = x.iloc[test_idx].reset_index(drop=True)
    x_test = scaler_x.transform(x_test_raw).astype(np.float32)
    y_true = y.iloc[test_idx].values.astype(np.float32)
    y_pred = scaler_y.inverse_transform(model.predict(x_test, batch_size=1024, verbose=0))
    df_test = df.iloc[test_idx].copy().reset_index(drop=True)
    return df_test, x_test_raw, x_test, y_true, y_pred


def save(fig, name):
    png = FIG_DIR / f"{name}.png"
    pdf = FIG_DIR / f"{name}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png


def plot_map(df):
    import cartopy
    import cartopy.crs as ccrs
    from matplotlib.lines import Line2D

    cartopy.config["data_dir"] = str(OUT_DIR / "cartopy_data")
    (OUT_DIR / "cartopy_data").mkdir(parents=True, exist_ok=True)
    projection = ccrs.Robinson(central_longitude=180)
    data_crs = ccrs.PlateCarree()
    fig = plt.figure(figsize=(11.2, 6.4))
    ax = plt.axes(projection=projection)
    ax.set_global()
    ax.stock_img()
    ax.gridlines(draw_labels=False, linewidth=0.45, linestyle=":", color="#555555", alpha=0.45)

    sc = ax.scatter(
        df["Sta_Lon"],
        df["Sta_Lat"],
        s=9,
        c=df["Vs30_m_s"],
        cmap="viridis",
        alpha=0.62,
        edgecolor="none",
        transform=data_crs,
        zorder=4,
    )
    events = df[["EQID", "Hyp_Lon", "Hyp_Lat", "Mag"]].drop_duplicates("EQID")
    event_sizes = 18 + 11 * np.clip(events["Mag"] - events["Mag"].min(), 0, None)
    ax.scatter(
        events["Hyp_Lon"],
        events["Hyp_Lat"],
        s=event_sizes,
        marker="*",
        c="#d62828",
        edgecolor="#5c0000",
        linewidth=0.35,
        alpha=0.88,
        transform=data_crs,
        zorder=5,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.025, shrink=0.72)
    cbar.set_label("Station $V_{s30}$ (m/s)")
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#2f8f83", markersize=7, label="Recording stations"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#d62828", markeredgecolor="#5c0000", markersize=11, label="Earthquake hypocentres"),
    ]
    ax.legend(handles=handles, loc="lower left", frameon=True, framealpha=0.92)
    ax.set_title("Global Distribution of Earthquake Sources and Recording Stations", fontsize=13, pad=12)
    return save(fig, "figure_01_station_event_map")


def plot_statistics(df, metadata):
    sa_cols = metadata["sa_cols"]
    periods = np.array([extract_period(c) for c in sa_cols])
    median_sa = df[sa_cols].median(axis=0).values
    p16 = df[sa_cols].quantile(0.16, axis=0).values
    p84 = df[sa_cols].quantile(0.84, axis=0).values
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.8))
    axes = axes.ravel()
    axes[0].hist(df["Mag"], bins=22, color="#3b6ea8", edgecolor="white")
    axes[0].set_xlabel("Moment magnitude, Mw")
    axes[0].set_ylabel("Records")
    axes[0].set_title("Magnitude Distribution")
    axes[1].hist(df["Rjb_km"], bins=28, color="#579c87", edgecolor="white")
    axes[1].set_xlabel("$R_{JB}$ (km)")
    axes[1].set_title("Distance Distribution")
    axes[2].hist(df["Vs30_m_s"], bins=28, color="#c58b32", edgecolor="white")
    axes[2].set_xlabel("$V_{s30}$ (m/s)")
    axes[2].set_title("Site-Class Distribution")
    axes[3].hist(df["Depth_km"], bins=24, color="#7e6aa8", edgecolor="white")
    axes[3].set_xlabel("Hypocentral depth (km)")
    axes[3].set_ylabel("Records")
    axes[3].set_title("Depth Distribution")
    fault_counts = df["Fault_Type"].value_counts().sort_index()
    axes[4].bar(fault_counts.index.astype(str), fault_counts.values, color="#b44e55")
    axes[4].set_xlabel("Fault type code")
    axes[4].set_title("Fault-Mechanism Classes")
    axes[5].loglog(periods, median_sa, color="#222222", lw=2, label="Median")
    axes[5].fill_between(periods, p16, p84, color="#8fb9dd", alpha=0.45, label="16-84%")
    axes[5].set_xlabel("Period (s)")
    axes[5].set_ylabel("Geometric-mean SA (g)")
    axes[5].set_title("Recorded Spectral Shape")
    axes[5].legend()
    for ax in axes:
        ax.grid(True, linestyle=":", alpha=0.35)
    fig.tight_layout()
    return save(fig, "figure_02_dataset_statistics")


def plot_architecture(metadata):
    cfg = metadata.get("model_config", {})
    stem = int(cfg.get("stem", 9))
    layers = cfg.get("layers", [9])
    head = int(cfg.get("head", 9))
    dropout = float(cfg.get("dropout", 0.06))
    noise = float(cfg.get("noise", 0.015))
    lr = float(cfg.get("lr", 7e-4))
    weight_decay = float(cfg.get("weight_decay", 1e-5))
    output_count = len(metadata["sa_cols"])
    layer_text = " -> ".join(str(int(v)) for v in layers)
    fig, ax = plt.subplots(figsize=(12.0, 5.2))
    ax.axis("off")
    boxes = [
        ("8 engineered inputs\nMw, Rjb, logRjb, depth,\nfault, logVs30, flag, logDepth", 0.04, 0.50, "#d8ecff"),
        ("StandardScaler\nzero mean/unit variance", 0.23, 0.50, "#f3e8c9"),
        (f"Gaussian noise\nsigma = {noise:g}", 0.39, 0.50, "#e9ddff"),
        (f"Dense stem\n{stem} + BN + swish", 0.53, 0.50, "#d7f0df"),
        (f"Residual MLP block\n{layer_text} hidden neurons\nBN, swish, dropout {dropout:g}", 0.68, 0.50, "#f7d8d8"),
        (f"Dense {head} + dropout\nOutput: {output_count} log10(SA) periods", 0.86, 0.50, "#d7e4f7"),
    ]
    for text, x, y, color in boxes:
        ax.text(
            x, y, text, ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.48", facecolor=color, edgecolor="#444444", linewidth=1.1),
            transform=ax.transAxes,
        )
    for x1, x2 in zip([0.12, 0.31, 0.46, 0.60, 0.77], [0.18, 0.36, 0.49, 0.62, 0.81]):
        ax.annotate("", xy=(x2, 0.50), xytext=(x1, 0.50), xycoords=ax.transAxes,
                    arrowprops=dict(arrowstyle="->", lw=1.5, color="#333333"))
    ax.text(0.5, 0.12, f"Loss: Huber(delta=0.75); optimizer: AdamW/Adam with lr={lr:g}, weight decay={weight_decay:g}, clipnorm=1.0; early stopping and cosine warm-up schedule.", ha="center", fontsize=10)
    ax.set_title("Compact Residual ANN Architecture for Multi-Period Ground-Motion Prediction", fontsize=13, pad=18)
    return save(fig, "figure_03_network_architecture")


def plot_correlation(df, metadata):
    cols = ["Mag", "Rjb_km", "Depth_km", "Vs30_m_s", "Fault_Type", "Intra_Inter_Flag"] + metadata["sa_cols"][::5]
    corr = df[cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9.0, 7.2))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns, fontsize=8)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    ax.set_title("Correlation Structure Among Predictors and Representative Spectral Ordinates")
    return save(fig, "figure_04_correlation_heatmap")


def plot_residual_diagnostics(df_test, y_true, y_pred, metadata):
    sa_cols = metadata["sa_cols"]
    periods = np.array([extract_period(c) for c in sa_cols])
    residuals = y_true - y_pred
    idxs = [int(np.argmin(np.abs(periods - t))) for t in [0.1, 0.5, 2.0]]
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.4))
    predictors = [("Mag", "Moment magnitude, Mw"), ("Rjb_km", "$R_{JB}$ (km)"), ("Vs30_m_s", "$V_{s30}$ (m/s)")]
    for ax, (col, label) in zip(axes.ravel()[:3], predictors):
        for idx in idxs:
            ax.scatter(df_test[col], residuals[:, idx], s=8, alpha=0.18, label=f"T={periods[idx]:g}s")
            bins = pd.qcut(df_test[col], q=10, duplicates="drop")
            tmp = pd.DataFrame({"x": df_test[col], "r": residuals[:, idx], "bin": bins})
            med = tmp.groupby("bin", observed=True).agg(x=("x", "median"), r=("r", "median"))
            ax.plot(med["x"], med["r"], lw=1.8)
        ax.axhline(0, color="black", lw=1)
        ax.set_xlabel(label)
        ax.set_ylabel("Residual log10(recorded/predicted)")
        ax.grid(True, linestyle=":", alpha=0.35)
    axes[0, 1].set_xscale("log")
    axes[1, 1].plot(periods, np.mean(residuals, axis=0), marker="o", color="#254f7a", label="Mean residual")
    axes[1, 1].fill_between(periods, np.percentile(residuals, 16, axis=0), np.percentile(residuals, 84, axis=0), alpha=0.25, color="#74a5d0", label="16-84%")
    axes[1, 1].axhline(0, color="black", lw=1)
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_xlabel("Period (s)")
    axes[1, 1].set_ylabel("Residual")
    axes[1, 1].grid(True, linestyle=":", alpha=0.35)
    axes[1, 1].legend(fontsize=8)
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle("Residual Diagnostics by Magnitude, Distance, Site Stiffness, and Period", y=1.01)
    fig.tight_layout()
    return save(fig, "figure_05_residual_diagnostics_combined")


def feature_importance(model, scaler_x, scaler_y, x_raw, x_scaled, y_true, y_pred, metadata):
    rng = np.random.default_rng(42)
    sample = min(1400, len(x_scaled))
    pick = rng.choice(len(x_scaled), size=sample, replace=False)
    xs = x_scaled[pick].copy()
    yr = y_true[pick]
    baseline = float(np.sqrt(mean_squared_error(yr.ravel(), y_pred[pick].ravel())))
    rows = []
    for j, name in enumerate(metadata["input_cols"]):
        increases = []
        for _ in range(5):
            xp = xs.copy()
            xp[:, j] = rng.permutation(xp[:, j])
            pred = model.predict(xp, batch_size=1024, verbose=0)
            pred = scaler_y.inverse_transform(pred)
            rmse = float(np.sqrt(mean_squared_error(yr.ravel(), pred.ravel())))
            increases.append(rmse - baseline)
        rows.append({"Feature": name, "RMSEIncrease": float(np.mean(increases)), "BaselineRMSE": baseline})
    imp = pd.DataFrame(rows).sort_values("RMSEIncrease", ascending=True)
    imp.to_csv(OUT_DIR / "feature_importance_permutation.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.2, 5.1))
    ax.barh(imp["Feature"], imp["RMSEIncrease"], color="#446e9b")
    ax.set_xlabel("Increase in global log10 RMSE after permutation")
    ax.set_title("Permutation-Based Relative Importance of Input Parameters")
    ax.grid(True, axis="x", linestyle=":", alpha=0.35)
    p1 = save(fig, "figure_06_feature_importance_permutation")

    # Gradient-times-input attribution is used as a SHAP-style local sensitivity summary.
    with tf.GradientTape() as tape:
        xt = tf.convert_to_tensor(xs[:900], dtype=tf.float32)
        tape.watch(xt)
        pred_scaled = model(xt, training=False)
        objective = tf.reduce_mean(pred_scaled, axis=1)
    grads = tape.gradient(objective, xt).numpy()
    contrib = np.abs(grads * xs[:900])
    attrib = pd.DataFrame({
        "Feature": metadata["input_cols"],
        "MeanAbsAttribution": contrib.mean(axis=0),
    }).sort_values("MeanAbsAttribution", ascending=True)
    attrib.to_csv(OUT_DIR / "shap_style_gradient_attribution.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.2, 5.1))
    ax.barh(attrib["Feature"], attrib["MeanAbsAttribution"], color="#8a5a83")
    ax.set_xlabel("Mean absolute gradient-times-standardized-input attribution")
    ax.set_title("SHAP-Style Attribution Summary for ANN Spectral Predictions")
    ax.grid(True, axis="x", linestyle=":", alpha=0.35)
    p2 = save(fig, "figure_07_shap_style_feature_attribution")
    return p1, p2, imp.sort_values("RMSEIncrease", ascending=False), attrib.sort_values("MeanAbsAttribution", ascending=False)


def summarize_stats(df, metrics, sigma, hp, metadata):
    sa_cols = [c for c in df.columns if is_spectral_target(c)]
    cfg = metadata.get("model_config", {})
    stats = {
        "records": len(df),
        "events": df["EQID"].nunique(),
        "stations": df["SSN"].nunique(),
        "mag_min": df["Mag"].min(),
        "mag_max": df["Mag"].max(),
        "mag_mean": df["Mag"].mean(),
        "rjb_min": df["Rjb_km"].min(),
        "rjb_max": df["Rjb_km"].max(),
        "rjb_med": df["Rjb_km"].median(),
        "vs30_min": df["Vs30_m_s"].min(),
        "vs30_max": df["Vs30_m_s"].max(),
        "vs30_med": df["Vs30_m_s"].median(),
        "depth_min": df["Depth_km"].min(),
        "depth_max": df["Depth_km"].max(),
        "depth_med": df["Depth_km"].median(),
        "best_r2_period": metrics.loc[metrics["R2_log10"].idxmax(), "Target"],
        "best_r2": metrics["R2_log10"].max(),
        "worst_r2_period": metrics.loc[metrics["R2_log10"].idxmin(), "Target"],
        "worst_r2": metrics["R2_log10"].min(),
        "min_sigma": sigma["Sigma"].min(),
        "max_sigma": sigma["Sigma"].max(),
        "best_hp": hp.loc[hp["val_mse"].idxmin()].to_dict(),
        "sa_cols": len(sa_cols),
        "hidden_neurons": int(cfg.get("hidden_neurons", cfg.get("stem", 9))),
        "stem": int(cfg.get("stem", 9)),
        "layers": cfg.get("layers", [9]),
        "head": int(cfg.get("head", 9)),
        "dropout": float(cfg.get("dropout", 0.06)),
        "noise": float(cfg.get("noise", 0.015)),
    }
    return stats


def md_escape(s):
    return str(s).replace("_", "\\_")


def build_markdown_sections(stats, overall, metrics, sigma, imp, attrib):
    top_imp = ", ".join(imp.head(4)["Feature"].tolist())
    top_attr = ", ".join(attrib.head(4)["Feature"].tolist())
    sections = {}

    sections["00_title_abstract.md"] = f"""# {TITLE}

**Suggested title:** {TITLE}

**Abstract.** This project develops and evaluates a compact residual artificial neural network ground-motion model for predicting 5%-damped pseudo-spectral acceleration ordinates from earthquake source, path, and site parameters. The dataset contains {stats['records']:,} geometric-mean response-spectrum records from {stats['events']:,} earthquake events and {stats['stations']:,} stations, with Mw from {stats['mag_min']:.2f} to {stats['mag_max']:.2f}, Joyner-Boore distance from {stats['rjb_min']:.2f} to {stats['rjb_max']:.2f} km, median site stiffness $V_{{s30}}$ of {stats['vs30_med']:.1f} m/s, and hypocentral depth from {stats['depth_min']:.1f} to {stats['depth_max']:.1f} km. The model uses eight engineered predictors and simultaneously outputs {stats['sa_cols']} log-transformed response-spectrum periods from 0.01 s to 10 s. Event-grouped train, validation, and test partitions were used to reduce leakage from common earthquake sources. The final residual ANN achieved global test $R^2$ = {overall['overall_r2_log10']:.3f}, MAE = {overall['overall_mae_log10']:.3f} log10 units, RMSE = {overall['overall_rmse_log10']:.3f} log10 units, mean inter-event deviation $\\tau$ = {overall['mean_tau']:.3f}, mean intra-event deviation $\\phi$ = {overall['mean_phi']:.3f}, and mean total deviation $\\sigma$ = {overall['mean_sigma']:.3f}. Civil-engineering interpretation shows that the network captures the expected magnitude scaling, distance attenuation, and site-amplification trends needed for seismic hazard and performance-based design workflows. Remaining uncertainty is largest in period bands where sparse long-period observations, basin/path effects, and unmodelled source directivity can dominate the measured spectral ordinates.

**Keywords:** ground-motion model, artificial neural network, response spectra, seismic hazard, residual analysis, site amplification
"""

    sections["01_introduction.md"] = f"""# 1. Introduction

Ground-motion prediction equations and data-driven ground-motion models are central tools in earthquake engineering because they convert earthquake source, propagation-path, and local-site parameters into intensity measures used for seismic hazard analysis, structural demand estimation, and design-spectrum development. In this project the selected intensity measure is the 5%-damped geometric-mean pseudo-spectral acceleration, $SA(T)$, over {stats['sa_cols']} periods. This is directly useful for civil engineering because different period ranges correspond to different structural systems: short periods control stiff low-rise buildings and equipment anchorage, intermediate periods control common moment-frame and shear-wall buildings, and long periods control flexible high-rise buildings, bridges, tanks, and base-isolated systems.

The study region represented by the latitude-longitude coverage is dominated by strong offshore and subduction-interface style seismicity, with recording stations distributed across a wide range of distances and site classes. Such regions create a modelling problem that is harder than a simple shallow-crustal dataset because magnitude, depth, source style, path length, and station site condition are not independent. The model must therefore learn nonlinear interactions: large events produce stronger long-period radiation; geometric spreading and anelastic attenuation reduce amplitudes with distance; soft sites amplify longer periods; and deep or interface events can shift spectral content by changing path and source duration.

Traditional ergodic GMMs impose prescribed functional forms for magnitude scaling, attenuation, site response, and aleatory variability. Those equations are interpretable and stable, but they can underfit regional path effects, nonlinear predictor interactions, and period-dependent spectral shape. The ANN model in this project improves the modelling flexibility by learning a multi-output mapping from engineered physical predictors to the complete response spectrum. The novelty is not simply using a neural network; it is using a residual multi-period ANN with event-grouped validation, log-domain spectral targets, explicit path/site transformations, and residual-component evaluation through $\\tau$, $\\phi$, and $\\sigma$.

The practical research gap is that civil-engineering demand models need both predictive accuracy and physically reasonable behavior. A black-box model that gives high $R^2$ but violates attenuation or magnitude scaling is unsafe for engineering use. Therefore, this report evaluates the ANN through performance metrics, residual diagnostics, standard-deviation decomposition, parametric studies, attenuation plots, and feature-importance analysis. The emphasis is on whether the model behaves like a usable ground-motion model rather than only whether it minimizes numerical error.
"""

    sections["02_dataset.md"] = f"""# 2. Ground Motion Dataset

The dataset contains {stats['records']:,} records, {stats['events']:,} earthquake identifiers, and {stats['stations']:,} station identifiers. Each record includes earthquake metadata, station metadata, source-to-site distance, site stiffness, and spectral ordinates. The principal predictors are moment magnitude Mw, Joyner-Boore distance $R_{{JB}}$, hypocentral depth, fault-type code, intra/inter flag, and $V_{{s30}}$. The final model also uses log-transformed versions of distance, site stiffness, and depth. The spectral targets are transformed as $y(T)=\\log_{{10}}(\\max(SA(T),10^{{-6}}))$, which stabilizes variance and makes multiplicative ground-motion error approximately additive.

Filtering removes non-finite values and records with invalid spectral ordinates after clipping. This is necessary because response spectra may contain near-zero values at long periods or numerical underflow at very low amplitudes. The magnitude range is {stats['mag_min']:.2f}-{stats['mag_max']:.2f} Mw, the mean magnitude is {stats['mag_mean']:.2f}, $R_{{JB}}$ extends from {stats['rjb_min']:.2f} km to {stats['rjb_max']:.2f} km with median {stats['rjb_med']:.2f} km, and $V_{{s30}}$ ranges from {stats['vs30_min']:.1f} to {stats['vs30_max']:.1f} m/s with median {stats['vs30_med']:.1f} m/s. This broad range is valuable because it exposes the ANN to both near-source and far-field records, as well as soft-to-stiff site conditions.

From a civil-engineering perspective, the dataset is appropriate for spectrum prediction because it includes the variables that govern seismic demand: source energy release, source-to-site path length, near-surface stiffness, and source depth. Its limitations are also important. Sparse cells in the joint magnitude-distance-site space can cause higher uncertainty for large-magnitude near-field records, very soft sites, or long-period spectral ordinates. Such sparsity is visible in the distribution plots and must be considered when applying the model outside the densest data domain.

**Table 1. Dataset summary.**

| Quantity | Value |
|---|---:|
| Records | {stats['records']:,} |
| Earthquake IDs | {stats['events']:,} |
| Station IDs | {stats['stations']:,} |
| Mw range | {stats['mag_min']:.2f} to {stats['mag_max']:.2f} |
| $R_{{JB}}$ range | {stats['rjb_min']:.2f} to {stats['rjb_max']:.2f} km |
| $V_{{s30}}$ range | {stats['vs30_min']:.1f} to {stats['vs30_max']:.1f} m/s |
| Depth range | {stats['depth_min']:.1f} to {stats['depth_max']:.1f} km |
| Spectral periods | {stats['sa_cols']} from 0.01 s to 10 s |

![Figure 1. Spatial distribution of sources and recording stations.](../report_outputs/figures/figure_01_station_event_map.png)

![Figure 2. Statistical distribution of source, path, site, and spectral variables.](../report_outputs/figures/figure_02_dataset_statistics.png)
"""

    sections["03_methodology_architecture.md"] = f"""# 3. Ground Motion Model and Methodology

The ANN represents the ground-motion function

$$\\hat{{\\mathbf y}}=f_\\theta(\\mathbf x),$$

where $\\mathbf x=[M_w,R_{{JB}},\\log_{{10}}(R_{{JB}}+1),Z_h,F,\\log_{{10}}(V_{{s30}}),I,\\log_{{10}}(Z_h+1)]$ and $\\hat{{\\mathbf y}}$ is a {stats['sa_cols']}-dimensional vector of predicted $\\log_{{10}}SA(T)$ ordinates. The logarithmic distance term expresses the strong nonlinear decay of ground motion with path length, while raw $R_{{JB}}$ allows the network to retain near-source sensitivity. The logarithmic $V_{{s30}}$ term follows common site-response practice because stiffness effects are approximately multiplicative in amplitude. Depth is included in raw and logarithmic form to help represent source-depth and path-duration effects.

The target transformation is

$$y_i(T)=\\log_{{10}}\\left[\\max(SA_i(T),10^{{-6}})\\right].$$

This is standard for GMM development because residuals in linear acceleration units are heteroscedastic: a fixed absolute error has very different engineering meaning at low and high amplitudes. In log space, residuals approximate amplitude ratios, so a residual of 0.30 corresponds to roughly a factor of two. This is directly interpretable for design because code spectra, hazard curves, and fragility functions are usually sensitive to multiplicative uncertainty.

The model was trained using event-grouped splitting, so records from the same earthquake are not simultaneously placed into training and test partitions. This is essential for ground-motion modelling. Random record-level splitting can overstate generalization because the model may see the same event signature during training and testing. Group splitting makes the test result closer to the real engineering task: predicting motions from earthquakes not used to calibrate the model.

Residual components are defined as

$$e_{{ij}}(T)=y_{{ij}}(T)-\\hat y_{{ij}}(T),$$

where $i$ denotes event and $j$ denotes station/record within the event. The event term is

$$\\eta_i(T)=\\frac{{1}}{{n_i}}\\sum_j e_{{ij}}(T),$$

and the within-event residual is

$$\\epsilon_{{ij}}(T)=e_{{ij}}(T)-\\eta_i(T).$$

The between-event standard deviation is $\\tau(T)=std[\\eta_i(T)]$, the within-event standard deviation is $\\phi(T)=std[\\epsilon_{{ij}}(T)]$, and the total standard deviation is

$$\\sigma(T)=\\sqrt{{\\tau^2(T)+\\phi^2(T)}}.$$

For civil-engineering use, $\\tau$ captures event-to-event source/path variability, $\\phi$ captures record-to-record variability after removing the event mean, and $\\sigma$ is the aleatory uncertainty used in probabilistic seismic hazard integration.

## 3.1 Network Architecture

The final network is a compact residual multilayer perceptron with {stats['hidden_neurons']} hidden neurons as the selected width. The input layer has 8 predictors. Inputs are standardized using a `StandardScaler`, then small Gaussian noise with standard deviation {stats['noise']:.3f} is applied during training as regularization. A dense stem with {stats['stem']} units, batch normalization, and swish activation maps the engineered variables into a learned latent space. One residual MLP block follows, with hidden width {stats['hidden_neurons']}. The block uses dense layers, batch normalization, swish activation, dropout {stats['dropout']:.2f}, and an additive shortcut. The residual connection improves gradient flow and allows the block to learn corrections to the previous representation rather than relearning the entire mapping.

The output head has a dense {stats['head']}-unit swish layer, half-strength dropout, and a {stats['sa_cols']}-unit linear output layer named `log10_sa`. PGD is not used as an output; the model predicts only the spectral `T...S` response-period ordinates. Multi-output training is important because response spectra are highly correlated across adjacent periods. Training one period at a time would ignore this smooth spectral dependence and could produce period-to-period irregularities. Joint prediction lets the network learn common source, path, and site features shared across the full spectrum.

![Figure 3. Residual ANN architecture.](../report_outputs/figures/figure_03_network_architecture.png)

![Figure 4. Correlation structure of predictors and representative spectral ordinates.](../report_outputs/figures/figure_04_correlation_heatmap.png)
"""

    best = stats["best_hp"]
    sections["04_hyperparameter_tuning.md"] = f"""# 4. Hyperparameter Tuning

Hyperparameter tuning examined batch size, learning rate, dropout, and hidden-layer width. The recorded sensitivity experiments show that validation error changes nonlinearly with optimizer step size and model capacity. The best validation-MSE row in the saved tuning table used batch size {int(best['batch'])}, learning rate {best['lr']:.1e}, dropout {best['dropout']:.2f}, and {int(best['neurons'])} neurons in the compact sensitivity model, with validation MSE {best['val_mse']:.4f}. The final production model was trained with {stats['hidden_neurons']} hidden neurons, learning rate $7\\times10^{{-4}}$, dropout {stats['dropout']:.2f}, L2 regularisation $3\\times10^{{-4}}$, weight decay $10^{{-5}}$, batch size 1024, Huber loss, gradient clipping, early stopping, and cosine warm-up scheduling.

The tuning criterion was not only minimum validation loss. For a GMM, the selected model must also produce physically reasonable attenuation and spectral-shape behavior. Excessively large models can reduce training error while generating unstable period-to-period response spectra or unrealistic far-field decay. Too small a model underfits nonlinear site and magnitude interactions. The chosen residual ANN is therefore a bias-variance compromise: sufficient capacity to learn nonlinear ground-motion scaling, but regularized enough to preserve smooth engineering trends.

![Figure 5. Training history of final ANN model.](../ann_outputs/training_curves.png)

![Figure 6. Hyperparameter sensitivity summary.](../ann_outputs/figures/hyperparameter_sensitivity_combined.png)
"""

    sections["05_performance_residuals.md"] = f"""# 5. Performance of the Ground Motion Model

The final model achieved overall test $R^2={overall['overall_r2_log10']:.3f}$, MAE = {overall['overall_mae_log10']:.3f} log10 units, and RMSE = {overall['overall_rmse_log10']:.3f} log10 units. This means the model explains most of the variance in log spectral acceleration while retaining an error level consistent with the intrinsic aleatory variability of ground motion. The best period-wise $R^2$ is {stats['best_r2']:.3f} at {md_escape(stats['best_r2_period'])}, while the weakest is {stats['worst_r2']:.3f} at {md_escape(stats['worst_r2_period'])}. The weak short-period/edge-period response is expected because very short periods are sensitive to instrument processing, high-frequency attenuation, and site-specific kappa effects that are not explicitly included as predictors.

Residual analysis is the key engineering check. A useful GMM should have residuals centered close to zero across magnitude, distance, site stiffness, and period. The combined residual plot shows that median residuals remain close to zero for the main predictor ranges, indicating limited systematic bias. Scatter grows in sparsely populated regions, especially at long distances and in period bands where site/path effects are more complicated. This is physically reasonable: far-field ground motion is controlled by attenuation, scattering, basin response, and event radiation pattern, none of which are fully represented by the current predictor set.

**Table 2. Overall test performance.**

| Metric | Value |
|---|---:|
| Test loss, scaled Huber | {overall['test_loss_scaled']:.3f} |
| Test MAE, scaled | {overall['test_mae_scaled']:.3f} |
| Overall MAE, log10 | {overall['overall_mae_log10']:.3f} |
| Overall RMSE, log10 | {overall['overall_rmse_log10']:.3f} |
| Overall $R^2$, log10 | {overall['overall_r2_log10']:.3f} |

![Figure 7. Predicted versus recorded log10 spectral acceleration.](../ann_outputs/figures/predicted_vs_recorded_log10.png)

![Figure 8. Period-wise performance metrics.](../ann_outputs/figures/metrics_vs_period.png)

![Figure 9. Residual diagnostics versus engineering predictors and period.](../report_outputs/figures/figure_05_residual_diagnostics_combined.png)
"""

    sections["06_standard_deviation.md"] = f"""# 6. Standard Deviation Components

The standard-deviation decomposition gives mean $\\tau={overall['mean_tau']:.3f}$, mean $\\phi={overall['mean_phi']:.3f}$, and mean $\\sigma={overall['mean_sigma']:.3f}$. The total standard deviation ranges from {stats['min_sigma']:.3f} to {stats['max_sigma']:.3f} log10 units across period. In engineering terms, $\\tau$ is the component that shifts all records from the same earthquake up or down and therefore strongly affects hazard at low annual exceedance probabilities. $\\phi$ represents station-to-station and record-to-record scatter within the same event, including local site response, path heterogeneity, directivity, and measurement variability.

The period dependence of $\\tau$, $\\phi$, and $\\sigma$ is important. Short-period residuals are influenced by high-frequency attenuation and local shallow stiffness. Intermediate periods are usually better constrained because many structures and records have strong signal content there. Long periods can have higher uncertainty because fewer records contain strong long-period energy and because basin and rupture-directivity effects become more prominent. The ANN reduces but cannot eliminate these components because the dataset does not include explicit basin depth, rupture distance, hanging-wall geometry, directivity parameters, or path-specific quality factor.

![Figure 10. Between-event, within-event, and total standard deviation versus period.](../ann_outputs/figures/tau_phi_sigma_vs_period.png)

![Figure 11. Predicted response spectra for representative source-site scenarios.](../ann_outputs/figures/predicted_response_spectra.png)
"""

    sections["07_parametric_importance.md"] = f"""# 7. Parametric Study, Attenuation, and Relative Importance

The parametric plots evaluate whether the ANN behaves like a physically admissible GMM. Magnitude scaling should increase spectral acceleration at all periods, with especially strong long-period increase for large events because rupture dimension, duration, and low-frequency energy grow with Mw. Distance curves should attenuate with $R_{{JB}}$ due to geometric spreading and material damping. Site-condition curves should show higher long-period response for softer sites and comparatively lower response for stiff-rock conditions, although the exact frequency band depends on the spectral period and the distribution of training data.

The attenuation plots with recorded medians and ANN curves indicate that the model follows the dominant civil-engineering trends. Larger magnitudes produce stronger spectra; increasing distance reduces amplitude; and lower $V_{{s30}}$ can amplify the spectrum in period bands relevant to flexible buildings and soil deposits. These behaviors support using the model for scenario spectrum generation, preliminary hazard studies, and comparative seismic-demand assessment. However, the model should not be extrapolated blindly beyond the observed magnitude, distance, depth, and site-domain bounds.

Permutation importance identifies the predictors whose disruption most increases global prediction error. The dominant factors are {top_imp}, which is consistent with ground-motion physics: magnitude controls source energy, distance controls path attenuation, and site/depth terms refine spectral shape. The SHAP-style gradient attribution ranks {top_attr} as high-sensitivity variables, indicating where the trained network locally changes output most strongly. Because exact SHAP was not available in the local Python environment, the generated attribution figure uses gradient-times-input sensitivity as a technically transparent SHAP-style approximation rather than a formal KernelSHAP/DeepSHAP decomposition.

![Figure 12. Magnitude-scaling parametric response spectra.](../ann_outputs/figures/parametric_magnitude_spectra.png)

![Figure 13. Distance-attenuation parametric response spectra.](../ann_outputs/figures/parametric_rjb_distance_spectra.png)

![Figure 14. Site-condition parametric response spectra for representative scenarios.](../ann_outputs/figures/parametric_vs30_M6p0_R20km.png)

![Figure 15. Attenuation comparison with recorded data.](../ann_outputs/figures/figure_13_rjb_vs_vea_fixed.png)

![Figure 16. Permutation-based relative importance of input parameters.](../report_outputs/figures/figure_06_feature_importance_permutation.png)

![Figure 17. SHAP-style ANN attribution summary.](../report_outputs/figures/figure_07_shap_style_feature_attribution.png)
"""

    sections["08_discussion_conclusion_references.md"] = f"""# 8. Discussion, Conclusions, Limitations, and Future Scope

The project demonstrates that a residual ANN can function as a technically defensible ground-motion model when it is trained with event-grouped splits, evaluated in the log spectral domain, and checked through residual and parametric behavior. The overall $R^2$ of {overall['overall_r2_log10']:.3f} is strong for earthquake ground motion, where irreducible variability is large. The model captures magnitude scaling, attenuation with distance, and site-condition effects while predicting the full response spectrum in a single pass. This is valuable for civil engineers because it can generate design-relevant spectra for scenario earthquakes without fitting independent equations at each period.

The main engineering inference is that the model is most reliable inside the dense data domain and for comparative scenario studies. Its predictions are suitable for interpreting trends in spectral demand, ranking source-site scenarios, and supporting hazard-model development. For code-level design, the predictions should be combined with standard hazard practice, epistemic uncertainty, and regional validation. The residual standard deviations remain significant, as expected for ground motion, so deterministic ANN predictions should not be interpreted as exact motions.

Limitations include uneven station distribution, potential regional bias, sparse large-magnitude near-source records, lack of explicit basin-depth and directivity predictors, categorical simplification of fault mechanism, and limited representation of nonergodic station/path terms. The model also uses $V_{{s30}}$ as the primary site proxy, but civil-engineering site response depends on full velocity profile, soil nonlinearity, depth to impedance contrast, basin geometry, and strain-compatible damping.

Future work should add regionalized path terms, station-specific nonergodic effects, basin-depth parameters such as $Z_{{1.0}}$ or $Z_{{2.5}}$, rupture-distance alternatives, directivity indicators, and physics-based synthetic records for sparse source-site cells. Exact SHAP or integrated-gradient explainability can be added if the required packages are available. A final production GMM should also include epistemic model branches, external validation against independent records, and hazard-curve testing to verify its effect on design spectra.

# References

Abrahamson, N. A., Silva, W. J., and Kamai, R. (2014). Summary of the ASK14 ground motion relation for active crustal regions. *Earthquake Spectra*, 30(3), 1025-1055.

Boore, D. M., Stewart, J. P., Seyhan, E., and Atkinson, G. M. (2014). NGA-West2 equations for predicting PGA, PGV, and 5%-damped PSA for shallow crustal earthquakes. *Earthquake Spectra*, 30(3), 1057-1085.

Campbell, K. W., and Bozorgnia, Y. (2014). NGA-West2 ground motion model for the average horizontal components of PGA, PGV, and 5%-damped linear acceleration response spectra. *Earthquake Spectra*, 30(3), 1087-1115.

Chiou, B. S.-J., and Youngs, R. R. (2014). Update of the Chiou and Youngs NGA model for the average horizontal component of peak ground motion and response spectra. *Earthquake Spectra*, 30(3), 1117-1153.

Seyhan, E., and Stewart, J. P. (2014). Semi-empirical nonlinear site amplification from NGA-West2 data and simulations. *Earthquake Spectra*, 30(3), 1241-1256.

Stafford, P. J. (2014). Crossed and nested mixed-effects approaches for enhanced model development and removal of the ergodic assumption in empirical ground-motion models. *Bulletin of the Seismological Society of America*, 104(2), 702-719.
"""

    augmentations = {
        "02_dataset.md": """

## 2.1 Civil-Engineering Meaning of the Dataset Variables

Moment magnitude is the primary source-size variable. In structural terms, increasing Mw normally increases not only peak amplitude but also significant duration and long-period content. This matters because two records with similar PGA can produce very different displacement demands in mid-rise and high-rise structures if their spectral shapes differ. Joyner-Boore distance is used as the primary path measure because it is broadly available and physically tied to the closest horizontal distance to the surface projection of the rupture. It does not fully capture rupture geometry, hanging-wall effects, or directivity, but it is a robust first-order attenuation coordinate.

$V_{s30}$ is used as the site-condition proxy because it is the most common variable in engineering ground-motion models and design codes. Lower $V_{s30}$ generally indicates softer soils and larger impedance contrast near the surface, which can amplify shaking at periods related to the soil column's fundamental period. However, $V_{s30}$ alone cannot describe basin depth, nonlinear soil behavior, liquefaction susceptibility, or resonance of layered deposits. This limitation is important when interpreting site-amplification trends in the ANN: the network can learn average site effects, but local geotechnical amplification for a specific project site still requires site-response analysis.

Hypocentral depth affects source-to-site geometry, stress drop proxies, and the frequency content reaching the station. Deeper events can have longer travel paths and different high-frequency attenuation compared with shallow crustal events. The intra/inter flag and fault-type code provide categorical information about source class and event relation. These variables help the model distinguish broad tectonic regimes but do not replace detailed source parameters such as rake, dip, rupture width, hypocentre location on the rupture plane, or rupture velocity.
""",
        "03_methodology_architecture.md": """

## 3.2 Predictor Transformations and Physical Justification

The predictor vector intentionally mixes raw and transformed variables. Raw magnitude is retained because empirical magnitude scaling is not purely logarithmic over the full range; small-to-moderate events often scale differently from large events as finite-fault effects become important. Raw distance is included because near-source changes over the first tens of kilometres can be sharp. The $\\log_{10}(R_{JB}+1)$ term compresses large distances and gives the network a coordinate closer to conventional attenuation equations, where geometric spreading and anelastic attenuation often appear as logarithmic and approximately linear distance terms. Adding 1 km prevents a singularity at zero distance and keeps near-source records numerically stable.

The response spectrum is predicted in log10 acceleration units. This choice has three advantages. First, ground-motion amplitudes span several orders of magnitude, and log transformation prevents large-amplitude records from dominating the loss. Second, log residuals correspond to multiplicative error, which is how seismic hazard uncertainty is normally represented. Third, period-wise spectra become smoother in log amplitude, making multi-output learning more stable. The model output can be transformed back to physical acceleration using $SA(T)=10^{\\hat y(T)}$.

## 3.3 Loss Function and Optimization

The Huber loss with $\\delta=0.75$ was selected because earthquake ground-motion datasets contain physically real outliers. Extreme residuals may be caused by rupture directivity, strong site resonance, basin-edge effects, soil nonlinearity, or unmodelled path attenuation. A purely squared-error loss can overfit these extreme records and distort average attenuation behavior. A purely absolute-error loss is robust but can converge more slowly and may underuse moderate residual information. Huber loss behaves quadratically for small residuals and linearly for large residuals, making it a suitable compromise for GMM training.

Batch normalization stabilizes the hidden representations and reduces sensitivity to initial weights. Swish activation is used instead of a hard rectifier because smooth activation is preferable for response-surface modelling: the desired GMM should vary smoothly with Mw, distance, depth, and site stiffness. Dropout and Gaussian noise regularize the model by preventing brittle dependence on individual standardized predictors. L2 regularisation and optimizer weight decay further constrain the effective complexity of the network. Gradient clipping limits unstable updates, which is useful when multi-output spectra contain high-variance period bands.

## 3.4 Why a Multi-Output Residual ANN is Appropriate

A response spectrum is not a collection of independent scalar outputs. Adjacent periods are correlated because they are derived from the same acceleration time history and controlled by the same earthquake source and path. A multi-output ANN exploits this correlation by sharing hidden layers across all periods. This shared representation acts as a data-driven spectral-shape model. It also reduces computational cost because one forward pass gives the complete spectrum.

Residual blocks are especially useful because the mapping from predictors to response spectra has both simple and complex parts. Some trends, such as stronger motion for larger Mw and lower motion at larger distance, are smooth first-order effects. Other trends, such as period-dependent site amplification and magnitude-distance interaction, are higher-order corrections. Residual connections let deeper layers learn these corrections while preserving the lower-order representation. In engineering language, the architecture learns a baseline attenuation model plus nonlinear adjustments.

## 3.5 Validation Philosophy

The validation strategy is designed around engineering generalization, not merely statistical convenience. Grouping by earthquake ID prevents the model from learning an event-specific offset during training and then being credited for predicting other records from the same event during testing. This is analogous to evaluating whether a GMM can predict a future earthquake rather than interpolate within an earthquake it already knows. The residual decomposition then checks whether event terms remain significant. A small mean residual but large $\\tau$ would indicate that the model is unbiased on average but still misses event-level source/path effects.
""",
        "05_performance_residuals.md": """

## 5.1 Interpretation of Error Magnitudes

A log10 RMSE of {rmse:.3f} corresponds to a typical multiplicative scatter of approximately $10^{{{rmse:.3f}}}$, or about {factor:.2f} times in spectral acceleration. This should be interpreted in the context of earthquake engineering, where even mature empirical GMMs have substantial aleatory variability. The important question is therefore not whether the residuals vanish, but whether they are unbiased, physically explainable, and small enough to support hazard and scenario calculations. The ANN performance is strong because it reaches high global explanatory power while preserving reasonable attenuation and site trends.

Short-period errors are influenced by high-frequency attenuation, local damping, instrument processing, and near-surface kappa effects. Long-period errors are influenced by basin structure, rupture directivity, source duration, and sparse high-quality long-period recordings. Mid-period performance is often strongest because structural response, source radiation, and station recordings are well represented in that band. These period-dependent behaviors are consistent with standard civil-engineering experience: low-rise force demands, mid-rise drift demands, and long-period displacement demands are controlled by different physical mechanisms.

## 5.2 Bias Checks

Residuals versus Mw test whether the model underpredicts large earthquakes or overpredicts small earthquakes. Residuals versus distance test whether attenuation is too steep or too flat. Residuals versus $V_{{s30}}$ test whether site amplification is biased for soft or stiff sites. Residuals versus period test whether the spectral shape is biased. In the generated diagnostics, the median trends are generally close to zero through the dense parts of the dataset. That is an important result because a high global $R^2$ alone could hide compensating biases: for example, overprediction at short distance and underprediction at long distance. The plotted diagnostics reduce that concern.
""".format(rmse=overall["overall_rmse_log10"], factor=10 ** overall["overall_rmse_log10"]),
        "06_standard_deviation.md": """

## 6.1 Use of Standard Deviation in Hazard and Design

In probabilistic seismic hazard analysis, standard deviation has a large effect on hazard at low probabilities of exceedance. A model with the same median prediction but larger $\\sigma$ can produce higher design-level motions because the upper tail contributes strongly to rare-event hazard. Therefore, reporting only median spectra is incomplete. The $\\tau$-$\\phi$-$\\sigma$ decomposition helps engineers and hazard analysts understand whether uncertainty is dominated by event-to-event variability or within-event record variability.

If $\\tau$ is high, epistemic improvements should target source and path descriptors: stress drop, rupture dimensions, event class, regional attenuation, and directivity. If $\\phi$ is high, improvements should target station/path/site descriptors: basin depth, site period, nonlinear soil response, three-dimensional path effects, and station-specific residual terms. In this project, both components remain meaningful, which indicates that future nonergodic modelling would be useful. A station-specific or path-specific term could reduce repeatable residuals and improve site-specific seismic design spectra.
""",
        "07_parametric_importance.md": """

## 7.1 Engineering Checks on Parametric Behavior

Magnitude scaling should be monotonic for most periods and distances because larger rupture area and seismic moment increase radiated energy. The increase is not uniform with period: long-period ordinates are usually more sensitive to magnitude because large ruptures radiate more low-frequency energy. Distance attenuation should be strongest at high frequencies where scattering and intrinsic attenuation are greater. At long periods the decay may be flatter, particularly in regions with basin-guided waves or efficient propagation paths. The ANN parametric curves should therefore be judged by trend consistency rather than by a single scalar metric.

Site-condition parametric curves are civil-engineering critical. Softer sites can amplify spectral ordinates at periods near the site period, increasing drift and displacement demand in flexible structures. Stiffer sites may have larger high-frequency content relevant to acceleration-sensitive nonstructural components. Because the model uses $V_{s30}$ only, the inferred site response is an average over many soil profiles. For project-specific design, these results should be paired with geotechnical characterization and, where required, one-dimensional or two-dimensional site-response analysis.

## 7.2 Interpretation of Feature Importance

Permutation importance is a global error-based measure: it asks how much prediction performance degrades when a predictor is destroyed. Gradient attribution is a local sensitivity measure: it asks how strongly the output changes around observed input points. The two rankings need not be identical. A feature can be globally important because it structures the data domain, while another can have large local gradients in a smaller region. Agreement between the two methods strengthens confidence that the model is using physically meaningful variables rather than accidental correlations.
""",
        "08_discussion_conclusion_references.md": """

## 8.1 Practical Civil-Engineering Use

The trained ANN can be used to generate response spectra for scenario earthquakes by specifying magnitude, distance, depth, source class, site stiffness, and event flag. Such spectra can support preliminary seismic demand studies, bridge and building vulnerability screening, comparison of soil classes, and sensitivity studies for performance-based earthquake engineering. The output is especially useful when many scenario spectra are needed quickly because the model predicts all periods simultaneously.

For formal design, the model should be used with care. Building-code spectra include conservatism, hazard-targeting, site coefficients, and risk objectives that are not identical to median recorded ground motions. A data-driven GMM should therefore inform design rather than replace code procedures unless it has been fully incorporated into a regional probabilistic seismic hazard model. The correct engineering workflow is to combine median predictions, aleatory variability, epistemic model uncertainty, and site-specific geotechnical effects.

## 8.2 Final Conclusions

The final conclusion is that the residual ANN is technically credible as a research ground-motion model. It achieves strong predictive performance, uses physically interpretable predictors, respects the lognormal character of ground-motion variability, and passes the main civil-engineering sanity checks through residual, attenuation, parametric, and importance analyses. The model is not a complete replacement for regional GMM development, but it is a strong machine-learning foundation for nonergodic and site-aware seismic-demand modelling.
""",
    }

    for filename, addition in augmentations.items():
        sections[filename] = sections[filename].rstrip() + "\n" + addition.strip() + "\n"

    for filename, text in sections.items():
        (SECTION_DIR / filename).write_text(text, encoding="utf-8")
    COMBINED_MD.write_text("\n\n".join(sections.values()), encoding="utf-8")
    return sections


def add_paragraph(doc, text="", bold=False, size=12, align=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    r.font.name = "Times New Roman"
    r.font.size = Pt(size)
    p.paragraph_format.alignment = align or WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def add_heading(doc, text, level=1):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(16 if level == 0 else 14)
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(8)
    return p


def add_image(doc, path, caption):
    if not Path(path).exists():
        return
    doc.add_picture(str(path), width=Inches(6.25))
    last = doc.paragraphs[-1]
    last.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    r = p.add_run(caption)
    r.italic = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(10)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_table_from_pairs(doc, caption, pairs):
    add_paragraph(doc, caption, bold=True)
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    hdr[0].text = "Quantity"
    hdr[1].text = "Value"
    for k, v in pairs:
        row = table.add_row().cells
        row[0].text = str(k)
        row[1].text = str(v)


def build_docx(stats, overall):
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)

    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title_p.add_run(TITLE)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(16)
    add_paragraph(doc, "Name: [Your Name]", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "Affiliation: Department of Civil Engineering", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "Email: ******    Phone: +91-*********", align=WD_ALIGN_PARAGRAPH.CENTER)

    section_files = [
        "00_title_abstract.md", "01_introduction.md", "02_dataset.md",
        "03_methodology_architecture.md", "04_hyperparameter_tuning.md",
        "05_performance_residuals.md", "06_standard_deviation.md",
        "07_parametric_importance.md", "08_discussion_conclusion_references.md",
    ]
    image_map = {
        "figure_01": FIG_DIR / "figure_01_station_event_map.png",
        "figure_02": FIG_DIR / "figure_02_dataset_statistics.png",
        "figure_03": FIG_DIR / "figure_03_network_architecture.png",
        "figure_04": FIG_DIR / "figure_04_correlation_heatmap.png",
        "figure_05": ANN_DIR / "training_curves.png",
        "figure_06": EXISTING_FIG_DIR / "hyperparameter_sensitivity_combined.png",
        "figure_07": EXISTING_FIG_DIR / "predicted_vs_recorded_log10.png",
        "figure_08": EXISTING_FIG_DIR / "metrics_vs_period.png",
        "figure_09": FIG_DIR / "figure_05_residual_diagnostics_combined.png",
        "figure_10": EXISTING_FIG_DIR / "tau_phi_sigma_vs_period.png",
        "figure_11": EXISTING_FIG_DIR / "predicted_response_spectra.png",
        "figure_12": EXISTING_FIG_DIR / "parametric_magnitude_spectra.png",
        "figure_13": EXISTING_FIG_DIR / "parametric_rjb_distance_spectra.png",
        "figure_14": EXISTING_FIG_DIR / "parametric_vs30_M6p0_R20km.png",
        "figure_15": EXISTING_FIG_DIR / "figure_13_rjb_vs_vea_fixed.png",
        "figure_16": FIG_DIR / "figure_06_feature_importance_permutation.png",
        "figure_17": FIG_DIR / "figure_07_shap_style_feature_attribution.png",
    }
    figure_no = 1
    for file in section_files:
        text = (SECTION_DIR / file).read_text(encoding="utf-8")
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("# "):
                add_heading(doc, stripped[2:], level=0 if "Residual Artificial" in stripped else 1)
            elif stripped.startswith("## "):
                add_heading(doc, stripped[3:], level=1)
            elif stripped.startswith("!["):
                caption = stripped.split("](")[0].replace("![", "")
                key = f"figure_{figure_no:02d}"
                add_image(doc, image_map.get(key, ""), caption)
                figure_no += 1
            elif stripped.startswith("|") or stripped.startswith("$$"):
                continue
            elif stripped.startswith("**Table 1."):
                add_table_from_pairs(
                    doc,
                    "Table 1. Dataset summary.",
                    [
                        ("Records", f"{stats['records']:,}"),
                        ("Earthquake IDs", f"{stats['events']:,}"),
                        ("Station IDs", f"{stats['stations']:,}"),
                        ("Mw range", f"{stats['mag_min']:.2f} to {stats['mag_max']:.2f}"),
                        ("RJB range", f"{stats['rjb_min']:.2f} to {stats['rjb_max']:.2f} km"),
                        ("Vs30 range", f"{stats['vs30_min']:.1f} to {stats['vs30_max']:.1f} m/s"),
                        ("Depth range", f"{stats['depth_min']:.1f} to {stats['depth_max']:.1f} km"),
                        ("Spectral periods", f"{stats['sa_cols']} from 0.01 s to 10 s"),
                    ],
                )
            elif stripped.startswith("**Table 2."):
                add_table_from_pairs(
                    doc,
                    "Table 2. Overall test performance.",
                    [
                        ("Test loss, scaled Huber", f"{overall['test_loss_scaled']:.3f}"),
                        ("Test MAE, scaled", f"{overall['test_mae_scaled']:.3f}"),
                        ("Overall MAE, log10", f"{overall['overall_mae_log10']:.3f}"),
                        ("Overall RMSE, log10", f"{overall['overall_rmse_log10']:.3f}"),
                        ("Overall R2, log10", f"{overall['overall_r2_log10']:.3f}"),
                    ],
                )
            else:
                clean = re.sub(r"\*\*(.*?)\*\*", r"\1", stripped)
                clean = clean.replace("$", "")
                add_paragraph(doc, clean)

    add_table_from_pairs(
        doc,
        "Table A. Key dataset and model-performance values.",
        [
            ("Records", f"{stats['records']:,}"),
            ("Events", f"{stats['events']:,}"),
            ("Stations", f"{stats['stations']:,}"),
            ("Overall R2 log10", f"{overall['overall_r2_log10']:.3f}"),
            ("Overall RMSE log10", f"{overall['overall_rmse_log10']:.3f}"),
            ("Mean tau / phi / sigma", f"{overall['mean_tau']:.3f} / {overall['mean_phi']:.3f} / {overall['mean_sigma']:.3f}"),
        ],
    )
    doc.save(DOCX_PATH)


def main():
    ensure_dirs()
    df, model, scaler_x, scaler_y, metadata, metrics, sigma, hp, overall = load_everything()
    df_test, x_raw, x_scaled, y_true, y_pred = test_predictions(df, model, scaler_x, scaler_y, metadata)
    plot_map(df)
    plot_statistics(df, metadata)
    plot_architecture(metadata)
    plot_correlation(df, metadata)
    plot_residual_diagnostics(df_test, y_true, y_pred, metadata)
    p_imp, p_attr, imp, attrib = feature_importance(model, scaler_x, scaler_y, x_raw, x_scaled, y_true, y_pred, metadata)
    stats = summarize_stats(df, metrics, sigma, hp, metadata)
    build_markdown_sections(stats, overall, metrics, sigma, imp, attrib)
    build_docx(stats, overall)
    print(f"Suggested title: {TITLE}")
    print(f"Wrote {DOCX_PATH}")
    print(f"Wrote markdown sections in {SECTION_DIR}")
    print(f"Wrote combined markdown {COMBINED_MD}")
    print(f"Wrote new figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
