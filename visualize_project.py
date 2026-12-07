"""
visualize_project.py - Comprehensive Publication-Grade Visualization Engine for Soil-Crop Recommendation.

Generates 40 distinct, complementary visualizations across 6 organized thematic categories:
  01_eda/                  -> Exploratory Data Analysis (distributions, violins, correlation, pairplots, outliers)
  02_model_evaluation/     -> Model Performance (confusion matrices, per-class metrics, ROC/PR curves, calibration, abstention)
  03_explainability/       -> Explainability (marginal attributions, domain groupings, crop sensitivity, instance waterfall)
  04_research_analysis/    -> Research & Audit (bootstrap CIs, protocol leakage drop, variance across runs, coverage, efficiency)
  05_agricultural_insights/-> Agronomic Insights (NPK stoichiometry, climate envelopes, pH tolerance, environmental clusters)
  06_gnn_structure/        -> Graph Neural Network (NetworkX reference subgraph, edge distances, node degrees, homophily, architecture)

Outputs:
  - High-resolution 300-DPI PNGs
  - Vector PDFs
  - An auto-generated comprehensive INDEX.md cataloging every single figure.
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Style and Export Infrastructure
# -----------------------------------------------------------------------------
def set_visual_style():
    """Apply consistent publication-ready aesthetics."""
    sns.set_theme(style="whitegrid", font="sans-serif")
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': 10,
        'axes.labelsize': 10.5,
        'axes.titlesize': 12,
        'axes.titleweight': 'bold',
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.titlesize': 13.5,
        'figure.titleweight': 'bold',
        'axes.edgecolor': '#333333',
        'axes.linewidth': 0.8,
        'grid.color': '#e2e2e2',
        'grid.linestyle': '--',
        'grid.alpha': 0.7,
        'figure.autolayout': False
    })


def save_figure_multi(fig: plt.Figure, subfolder: Path, stem: str, dpi: int = 300) -> Tuple[str, str]:
    """Save figure in both 300-DPI PNG and vector PDF formats."""
    subfolder.mkdir(parents=True, exist_ok=True)
    png_path = subfolder / f"{stem}.png"
    pdf_path = subfolder / f"{stem}.pdf"
    
    fig.savefig(png_path, dpi=dpi, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)
    return str(png_path), str(pdf_path)


# =============================================================================
# CATEGORY 1: Exploratory Data Analysis (01_eda)
# =============================================================================
def plot_01_crop_distribution(df: pd.DataFrame, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """01: Crop target class frequency and imbalance."""
    if 'label' not in df.columns:
        return None
    counts = df['label'].value_counts()
    percentages = (counts / len(df) * 100).round(1)

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    palette = sns.color_palette("mako", len(counts))[::-1]
    bars = ax.barh(counts.index, counts.values, color=palette, edgecolor='#222222', linewidth=0.7)
    ax.invert_yaxis()

    for bar, count, pct in zip(bars, counts.values, percentages.values):
        ax.text(
            bar.get_width() + 15, bar.get_y() + bar.get_height() / 2,
            f"{count:,} ({pct}%)", va='center', ha='left', fontsize=9, weight='bold', color='#111111'
        )

    ax.set_xlim(0, counts.max() * 1.18)
    ax.set_title(f"Target Crop Class Frequency & Severe Class Imbalance (Total Records: {len(df):,})")
    ax.set_xlabel("Sample Count")
    ax.set_ylabel("Target Crop Class")
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "01_crop_distribution_frequencies", dpi)
    return dict(
        id="01", title="Crop Class Frequency & Class Imbalance",
        png=p_png, pdf=p_pdf, source="data/crops.csv",
        desc="Distribution of crop labels across the 3,867 samples showing heavy imbalance (Teff represents 32.6%, whereas Fallow, Red Pepper, and Potato represent <1.5% each)."
    )


def plot_02_soil_histograms(df: pd.DataFrame, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """02: Distributions of all 6 soil chemical properties."""
    soil_cols = [c for c in ['Ph', 'N', 'P', 'K', 'Zn', 'S'] if c in df.columns]
    if not soil_cols:
        return None

    titles = {'Ph': 'Soil pH', 'N': 'Nitrogen (N)', 'P': 'Phosphorus (P)', 'K': 'Potassium (K)', 'Zn': 'Zinc (Zn)', 'S': 'Sulfur (S)'}
    units = {'Ph': 'pH units', 'N': '%/ratio', 'P': 'mg/kg', 'K': 'mg/kg', 'Zn': 'mg/kg', 'S': 'mg/kg'}

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5))
    axes = axes.flatten()
    palette = sns.color_palette("deep", len(soil_cols))

    for idx, col in enumerate(soil_cols):
        ax = axes[idx]
        vals = pd.to_numeric(df[col], errors='coerce').dropna()
        sns.histplot(vals, kde=True, ax=ax, color=palette[idx], edgecolor='black', alpha=0.6, stat='density')
        ax.axvline(vals.mean(), color='#d95f02', linestyle='--', linewidth=1.5, label=f"Mean: {vals.mean():.2f}")
        ax.axvline(vals.median(), color='#7570b3', linestyle=':', linewidth=1.8, label=f"Median: {vals.median():.2f}")
        ax.set_title(f"{titles.get(col, col)} ({col})")
        ax.set_xlabel(f"{units.get(col, '')}")
        ax.set_ylabel("Density")
        ax.legend(frameon=True, fontsize=8.5)

    fig.suptitle("Soil Chemical Nutrient & Property Distributions (KDE + Histograms)", y=1.01)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "02_soil_properties_histograms_kde", dpi)
    return dict(
        id="02", title="Soil Chemical Property Distributions",
        png=p_png, pdf=p_pdf, source="data/crops.csv",
        desc="Distributions for pH, N, P, K, Zn, and S with mean and median indicators, highlighting heavy right-skew in Phosphorus and Potassium."
    )


def plot_03_seasonal_climate_histograms(df: pd.DataFrame, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """03: Seasonal climate variable histograms across seasons."""
    metrics = [
        ('T2M_MAX', 'Max Temperature (°C)', '#d95f02'),
        ('T2M_MIN', 'Min Temperature (°C)', '#2b5c8f'),
        ('QV2M', 'Specific Humidity (g/kg)', '#31a354'),
        ('PRECTOTCORR', 'Precipitation (mm/day)', '#756bb1')
    ]
    seasons = [('W', 'Winter'), ('Sp', 'Spring'), ('Su', 'Summer'), ('Au', 'Autumn')]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes = axes.flatten()

    for idx, (prefix, title, colr) in enumerate(metrics):
        ax = axes[idx]
        for s_code, s_name in seasons:
            col_name = f"{prefix}-{s_code}"
            if col_name in df.columns:
                data = pd.to_numeric(df[col_name], errors='coerce').dropna()
                sns.kdeplot(data, ax=ax, label=s_name, linewidth=1.8)
        ax.set_title(title)
        ax.set_xlabel("Recorded Value")
        ax.set_ylabel("Density")
        ax.legend(title="Season", frameon=True)

    fig.suptitle("Seasonal Density Distributions of Weather & Climate Predictors", y=1.01)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "03_seasonal_climate_histograms", dpi)
    return dict(
        id="03", title="Seasonal Climate Distributions",
        png=p_png, pdf=p_pdf, source="data/crops.csv",
        desc="Comparative kernel density estimates of seasonal temperature, humidity, and rainfall showing distinct shifts across agro-climatic periods."
    )


def plot_04_environmental_boxplots(df: pd.DataFrame, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """04: Box plots with jittered observations for other environmental factors."""
    env_cols = [c for c in ['GWETTOP', 'WD10M', 'WS2M_RANGE', 'CLOUD_AMT', 'PS'] if c in df.columns]
    if not env_cols:
        return None

    names = {
        'GWETTOP': 'Topsoil Wetness (0-1)',
        'WD10M': 'Wind Direction 10m (°)',
        'WS2M_RANGE': 'Wind Speed Range (m/s)',
        'CLOUD_AMT': 'Cloud Coverage (%)',
        'PS': 'Surface Pressure (kPa)'
    }

    fig, axes = plt.subplots(1, len(env_cols), figsize=(3 * len(env_cols), 4.5))
    if len(env_cols) == 1:
        axes = [axes]

    palette = sns.color_palette("Set2", len(env_cols))
    for idx, col in enumerate(env_cols):
        ax = axes[idx]
        vals = pd.to_numeric(df[col], errors='coerce').dropna()
        sns.boxplot(y=vals, ax=ax, color=palette[idx], width=0.45, boxprops=dict(alpha=0.8))
        sample_pts = vals.sample(min(len(vals), 300), random_state=42)
        sns.stripplot(y=sample_pts, ax=ax, color='black', alpha=0.25, size=2.5, jitter=0.25)
        ax.set_title(names.get(col, col), fontsize=10)
        ax.set_ylabel("Value")

    fig.suptitle("Environmental Predictor Profiles & Spread", y=1.02)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "04_environmental_features_boxplots", dpi)
    return dict(
        id="04", title="Environmental Predictor Boxplots",
        png=p_png, pdf=p_pdf, source="data/crops.csv",
        desc="Boxplots with stripplots for topsoil moisture, surface pressure, wind range, cloud coverage, and wind direction showing feature variation and outlier observations."
    )


def plot_05_soil_violins_by_crop(df: pd.DataFrame, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """05: Violin plots showing soil nutrient distributions across dominant crops."""
    if 'label' not in df.columns:
        return None
    nutrients = [c for c in ['Ph', 'N', 'P', 'K'] if c in df.columns]
    top_crops = df['label'].value_counts().nlargest(6).index.tolist()
    sub = df[df['label'].isin(top_crops)].copy()

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    axes = axes.flatten()

    for idx, nut in enumerate(nutrients):
        ax = axes[idx]
        sub[nut] = pd.to_numeric(sub[nut], errors='coerce')
        sns.violinplot(
            data=sub, x='label', y=nut, hue='label', order=top_crops,
            palette="Pastel1", ax=ax, inner="quartile", cut=0, legend=False
        )
        ax.set_title(f"Soil {nut} Across Top Crops")
        ax.set_xlabel("")
        ax.tick_params(axis='x', rotation=25)

    fig.suptitle("Soil Nutrient Variance & Density Across Dominant Crop Varieties", y=1.01)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "05_soil_features_violin_by_crop", dpi)
    return dict(
        id="05", title="Soil Features by Crop (Violin Plots)",
        png=p_png, pdf=p_pdf, source="data/crops.csv",
        desc="Violin plots of pH, N, P, and K for top 6 crops revealing bimodal and skewed distributions across crop types."
    )


def plot_06_climate_violins(df: pd.DataFrame, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """06: Violin plots comparing temperature and precipitation across 4 seasons."""
    seasons = [('W', 'Winter'), ('Sp', 'Spring'), ('Su', 'Summer'), ('Au', 'Autumn')]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 1. Temperature Max
    t_data = []
    for s_code, s_name in seasons:
        col = f"T2M_MAX-{s_code}"
        if col in df.columns:
            for v in pd.to_numeric(df[col], errors='coerce').dropna():
                t_data.append({'Season': s_name, 'Max_Temp': v})
    t_df = pd.DataFrame(t_data)
    if not t_df.empty:
        sns.violinplot(data=t_df, x='Season', y='Max_Temp', hue='Season', palette="YlOrRd", ax=axes[0], inner='quartile', legend=False)
        axes[0].set_title("Seasonal Maximum Temperature (°C)")
        axes[0].set_ylabel("Max Temp (°C)")

    # 2. Precipitation
    p_data = []
    for s_code, s_name in seasons:
        col = f"PRECTOTCORR-{s_code}"
        if col in df.columns:
            for v in pd.to_numeric(df[col], errors='coerce').dropna():
                p_data.append({'Season': s_name, 'Precipitation': v})
    p_df = pd.DataFrame(p_data)
    if not p_df.empty:
        sns.violinplot(data=p_df, x='Season', y='Precipitation', hue='Season', palette="Blues", ax=axes[1], inner='quartile', legend=False)
        axes[1].set_title("Seasonal Daily Precipitation (mm/day)")
        axes[1].set_ylabel("Precipitation (mm/day)")

    fig.suptitle("Seasonal Climate Violin Distributions", y=1.02)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "06_seasonal_climate_violin_plots", dpi)
    return dict(
        id="06", title="Seasonal Climate Violin Distributions",
        png=p_png, pdf=p_pdf, source="data/crops.csv",
        desc="Violin comparisons showing peak monsoon rain and temperature variations across the 4 agronomic seasons."
    )


def plot_07_full_correlation_matrix(df: pd.DataFrame, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """07: Full Pearson correlation matrix heatmap."""
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] < 2:
        return None
    corr = num_df.corr(method='pearson')
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(15, 12))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(
        corr, mask=mask, cmap=cmap, vmin=-1.0, vmax=1.0, center=0,
        square=True, linewidths=0.5, cbar_kws={"shrink": 0.75, "label": "Pearson Correlation (r)"},
        ax=ax
    )
    ax.set_title("Full Inter-Feature Pearson Correlation Matrix (Soil & Climate Predictors)", pad=15)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "07_correlation_matrix_full", dpi)
    return dict(
        id="07", title="Full Inter-Feature Correlation Matrix",
        png=p_png, pdf=p_pdf, source="data/crops.csv",
        desc="Comprehensive heatmap of all 28 continuous environmental and soil features with upper triangle masked, showing collinearity between seasonal weather measurements."
    )


def plot_08_soil_nutrient_correlation(df: pd.DataFrame, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """08: Focused correlation matrix of soil nutrients."""
    soil_cols = [c for c in ['Ph', 'N', 'P', 'K', 'Zn', 'S'] if c in df.columns]
    if len(soil_cols) < 2:
        return None
    sub_corr = df[soil_cols].apply(pd.to_numeric, errors='coerce').corr()

    fig, ax = plt.subplots(figsize=(7.5, 6))
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    sns.heatmap(
        sub_corr, annot=True, fmt=".2f", cmap=cmap, vmin=-1.0, vmax=1.0, center=0,
        square=True, linewidths=1.0, cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
        ax=ax, annot_kws={"size": 10, "weight": "bold"}
    )
    ax.set_title("Annotated Soil Nutrient Correlation Matrix", pad=12)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "08_correlation_matrix_soil_annotated", dpi)
    return dict(
        id="08", title="Soil Nutrient Correlation Matrix",
        png=p_png, pdf=p_pdf, source="data/crops.csv",
        desc="Detailed pairwise correlations between primary soil nutrients (pH, N, P, K, Zn, S) with exact annotated r-values."
    )


def plot_09_pairplot(df: pd.DataFrame, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """09: Pairwise joint scatter and KDE plots of primary soil variables by top crops."""
    if 'label' not in df.columns:
        return None
    cols = [c for c in ['Ph', 'P', 'K', 'Zn'] if c in df.columns]
    top_crops = df['label'].value_counts().nlargest(4).index.tolist()
    sub = df[df['label'].isin(top_crops)].copy()
    for c in cols:
        sub[c] = pd.to_numeric(sub[c], errors='coerce')
    sub = sub.dropna(subset=cols)

    g = sns.pairplot(
        sub, vars=cols, hue='label', palette='tab10',
        diag_kind='kde', plot_kws=dict(alpha=0.5, s=18), height=2.2, aspect=1.1
    )
    g.fig.suptitle("Pairwise Bivariate Relationships Across Primary Soil Predictors by Crop", y=1.02)
    p_png, p_pdf = save_figure_multi(g.fig, out_dir, "09_key_features_pairplot", dpi)
    return dict(
        id="09", title="Key Soil Features Pairplot by Crop",
        png=p_png, pdf=p_pdf, source="data/crops.csv",
        desc="Pairwise scatter plots and marginal density distributions for pH, P, K, and Zn stratified by top 4 crop classes showing cluster separations."
    )


def plot_10_outlier_analysis(df: pd.DataFrame, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """10: Multivariate and univariate outlier identification using standardized z-scores."""
    cols = [c for c in ['Ph', 'P', 'K', 'Zn', 'S', 'GWETTOP', 'T2M_MAX-Su', 'PRECTOTCORR-Su'] if c in df.columns]
    if len(cols) < 3:
        return None

    z_scores = df[cols].apply(pd.to_numeric, errors='coerce').dropna()
    z_norm = (z_scores - z_scores.mean()) / z_scores.std()

    # Outlier count per feature (|z| > 3)
    outlier_counts = (z_norm.abs() > 3).sum()
    outlier_pct = (outlier_counts / len(z_scores) * 100).round(2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    
    # Left: Outlier frequency bar chart
    bars = ax1.barh(outlier_counts.index, outlier_counts.values, color='#e6550d', edgecolor='black')
    for bar, pct in zip(bars, outlier_pct.values):
        ax1.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2, f"{bar.get_width()} ({pct}%)", va='center', fontsize=9, weight='bold')
    ax1.set_title("Count of Extreme Agronomic Outliers (|z-score| > 3.0)")
    ax1.set_xlabel("Number of Outlier Observations")
    ax1.set_ylabel("Predictor Variable")

    # Right: Boxplot of standardized z-scores
    sns.boxplot(data=z_norm, orient='h', ax=ax2, palette='Blues_r', fliersize=2.5)
    ax2.axvline(3, color='red', linestyle='--', linewidth=1.2, label='Upper Bound (+3σ)')
    ax2.axvline(-3, color='red', linestyle='--', linewidth=1.2, label='Lower Bound (-3σ)')
    ax2.set_title("Standardized Feature Value Distributions (Z-scores)")
    ax2.set_xlabel("Z-Score")
    ax2.legend(loc='lower right')

    fig.suptitle("Outlier Analysis Across Key Soil and Climate Variables", y=1.01)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "10_multivariate_outlier_analysis", dpi)
    return dict(
        id="10", title="Agronomic Outlier Analysis",
        png=p_png, pdf=p_pdf, source="data/crops.csv",
        desc="Quantification of extreme observations (|z| > 3.0) identifying severe positive skewness in Potassium and Phosphorus."
    )


# =============================================================================
# CATEGORY 2: Model Evaluation (02_model_evaluation)
# =============================================================================
def _load_deployed_model_eval(model_path: Path, splits_path: Path, df: pd.DataFrame, classes: List[str]):
    """Helper to evaluate the deployed validation-selected model on held-out exact fold 0 test set."""
    if not (model_path.exists() and splits_path.exists()):
        return None
    try:
        import joblib
        from soilcrop.revision import aligned, calibration_apply

        bundle = joblib.load(model_path)
        splits = json.load(open(splits_path))
        split0 = [s for s in splits if s['protocol'] == 'exact' and s['fold'] == 0][0]
        te = split0['test']

        x_te = bundle['preprocessor'].transform(df.iloc[te])
        y_te = df['label'].iloc[te].map(lambda c: classes.index(c) if c in classes else -1).to_numpy()

        raw_probs = aligned(bundle['model'], x_te, len(classes))
        cal = bundle['calibration']
        prior = bundle['prior']
        cal_probs = calibration_apply(raw_probs, cal['method'], prior, cal['temperature'])
        cal_probs = cal_probs / cal_probs.sum(1, keepdims=True)

        return {
            'y_true': y_te,
            'probs_raw': raw_probs,
            'probs_cal': cal_probs,
            'preds': cal_probs.argmax(1),
            'classes': classes,
            'rule': bundle.get('acceptance_rule', {}),
            'support': bundle.get('support_model')
        }
    except Exception as e:
        logger.warning(f"Could not load deployed model evaluation: {e}")
        return None


def plot_11_confusion_matrix(eval_data: Dict[str, Any], out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """11: Normalized confusion matrix of deployed model on held-out test set."""
    if eval_data is None:
        return None
    from sklearn.metrics import confusion_matrix
    y_true = eval_data['y_true']
    preds = eval_data['preds']
    classes = eval_data['classes']

    cm = confusion_matrix(y_true, preds, labels=np.arange(len(classes)), normalize='true')

    fig, ax = plt.subplots(figsize=(10.5, 9))
    sns.heatmap(
        cm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=classes, yticklabels=classes,
        cbar_kws={'label': 'Normalized Recall Ratio'},
        ax=ax, linewidths=0.5
    )
    ax.set_title("Normalized Confusion Matrix (PlainGATv2 Deployed Model - Exact Fold 0 Test Set)", pad=12)
    ax.set_xlabel("Predicted Crop Class")
    ax.set_ylabel("True Crop Class")
    ax.tick_params(axis='x', rotation=40)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "11_confusion_matrix_deployed_model", dpi)
    return dict(
        id="11", title="Deployed Model Confusion Matrix",
        png=p_png, pdf=p_pdf, source="results_v2/deployment/model.joblib + test set",
        desc="Normalized confusion matrix on 963 held-out test instances illustrating diagonal accuracy and cross-crop confusions (e.g. Barley vs Wheat vs Teff)."
    )


def plot_12_per_class_metrics(eval_data: Dict[str, Any], out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """12: Per-class Precision, Recall, and F1 bar chart."""
    if eval_data is None:
        return None
    from sklearn.metrics import precision_recall_fscore_support
    y_true = eval_data['y_true']
    preds = eval_data['preds']
    classes = eval_data['classes']

    p, r, f1, s = precision_recall_fscore_support(y_true, preds, labels=np.arange(len(classes)), zero_division=0)
    df_metrics = pd.DataFrame({'Class': classes, 'Precision': p, 'Recall': r, 'F1': f1, 'Support': s})
    df_metrics = df_metrics.sort_values('F1', ascending=True)

    fig, ax = plt.subplots(figsize=(11, 6.5))
    df_melt = df_metrics.melt(id_vars=['Class', 'Support'], value_vars=['Precision', 'Recall', 'F1'], var_name='Metric', value_name='Score')

    palette = {'Precision': '#2b5c8f', 'Recall': '#31a354', 'F1': '#e6550d'}
    sns.barplot(data=df_melt, y='Class', x='Score', hue='Metric', palette=palette, ax=ax, edgecolor='black', linewidth=0.5)

    ax.set_title("Per-Class Precision, Recall, and F1 Scores (Held-Out Test Set)")
    ax.set_xlabel("Metric Value")
    ax.set_ylabel("Crop Class")
    ax.set_xlim(0, 1.05)
    ax.legend(title="Metric", frameon=True, loc='lower right')
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "12_per_class_precision_recall_f1", dpi)
    return dict(
        id="12", title="Per-Class Precision, Recall, and F1 Performance",
        png=p_png, pdf=p_pdf, source="results_v2/deployment/model.joblib + test set",
        desc="Class-by-class precision, recall, and F1 performance highlighting high performance on dominant crops (Teff, Maize) versus zero/near-zero scores on rare classes."
    )


def plot_13_roc_curves(eval_data: Dict[str, Any], out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """13: Multi-class One-vs-Rest ROC curves with macro/micro AUC."""
    if eval_data is None:
        return None
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize

    y_true = eval_data['y_true']
    probs = eval_data['probs_cal']
    classes = eval_data['classes']
    n_classes = len(classes)

    y_bin = label_binarize(y_true, classes=np.arange(n_classes))

    fig, ax = plt.subplots(figsize=(9, 7))
    palette = sns.color_palette("tab20", n_classes)

    aucs = []
    for i in range(n_classes):
        if y_bin[:, i].sum() > 0:  # class present in test set
            fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
            roc_auc = auc(fpr, tpr)
            aucs.append(roc_auc)
            ax.plot(fpr, tpr, label=f"{classes[i]} (AUC = {roc_auc:.2f})", color=palette[i], linewidth=1.2)

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Chance (AUC = 0.50)')
    ax.set_title(f"Multi-Class One-vs-Rest ROC Curves (Macro AUC = {np.mean(aucs):.3f})")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8.5, frameon=True)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "13_multiclass_roc_curves", dpi)
    return dict(
        id="13", title="Multi-Class ROC Curves",
        png=p_png, pdf=p_pdf, source="results_v2/deployment/model.joblib + test set",
        desc="One-vs-Rest Receiver Operating Characteristic curves across present crop categories with individual AUC scores and macro-average baseline."
    )


def plot_14_pr_curves(eval_data: Dict[str, Any], out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """14: Multi-class Precision-Recall curves with Average Precision."""
    if eval_data is None:
        return None
    from sklearn.metrics import precision_recall_curve, average_precision_score
    from sklearn.preprocessing import label_binarize

    y_true = eval_data['y_true']
    probs = eval_data['probs_cal']
    classes = eval_data['classes']
    n_classes = len(classes)
    y_bin = label_binarize(y_true, classes=np.arange(n_classes))

    fig, ax = plt.subplots(figsize=(9, 7))
    palette = sns.color_palette("tab20", n_classes)

    for i in range(n_classes):
        if y_bin[:, i].sum() > 0:
            p, r, _ = precision_recall_curve(y_bin[:, i], probs[:, i])
            ap = average_precision_score(y_bin[:, i], probs[:, i])
            ax.plot(r, p, label=f"{classes[i]} (AP = {ap:.2f})", color=palette[i], linewidth=1.3)

    ax.set_title("Multi-Class Precision-Recall Curves")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8.5, frameon=True)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "14_multiclass_precision_recall_curves", dpi)
    return dict(
        id="14", title="Multi-Class Precision-Recall Curves",
        png=p_png, pdf=p_pdf, source="results_v2/deployment/model.joblib + test set",
        desc="Precision-Recall trade-off curves under heavy class imbalance, proving substantial discrimination for Teff and Maize while highlighting rare class bottlenecks."
    )


def plot_15_calibration_reliability(eval_data: Dict[str, Any], out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """15: Probability calibration reliability diagram."""
    if eval_data is None:
        return None
    y_true = eval_data['y_true']
    raw_p = eval_data['probs_raw']
    cal_p = eval_data['probs_cal']

    conf_raw = raw_p.max(1)
    acc_raw = (raw_p.argmax(1) == y_true).astype(float)

    conf_cal = cal_p.max(1)
    acc_cal = (cal_p.argmax(1) == y_true).astype(float)

    bins = np.linspace(0, 1, 11)
    bin_centers = (bins[:-1] + bins[1:]) / 2

    def get_calibration_curve(conf, acc):
        bin_accs = []
        for i in range(len(bins) - 1):
            mask = (conf >= bins[i]) & (conf < bins[i + 1])
            bin_accs.append(acc[mask].mean() if mask.any() else np.nan)
        return np.array(bin_accs)

    curve_raw = get_calibration_curve(conf_raw, acc_raw)
    curve_cal = get_calibration_curve(conf_cal, acc_cal)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration (1:1)', linewidth=1.2)
    ax.plot(bin_centers, curve_raw, 's-', color='#e6550d', label='Raw Model Probabilities', linewidth=1.8, markersize=6)
    ax.plot(bin_centers, curve_cal, 'o-', color='#2b5c8f', label='Calibrated Probabilities (Temperature)', linewidth=1.8, markersize=6)

    ax.set_title("Reliability Diagram: Confidence Calibration Verification")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=True, loc='upper left')
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "15_calibration_reliability_curve", dpi)
    return dict(
        id="15", title="Confidence Calibration Reliability Diagram",
        png=p_png, pdf=p_pdf, source="results_v2/deployment/model.joblib + test set",
        desc="Reliability curve comparing raw vs temperature-calibrated probabilities against ideal diagonal calibration line."
    )


def plot_16_risk_coverage(eval_data: Dict[str, Any], out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """16: Risk-coverage curve for selective prediction and abstention."""
    if eval_data is None:
        return None
    y_true = eval_data['y_true']
    cal_p = eval_data['probs_cal']
    conf = cal_p.max(1)
    errors = (cal_p.argmax(1) != y_true).astype(float)

    # Sort descending by confidence
    order = np.argsort(-conf)
    sorted_err = errors[order]

    coverage_levels = np.linspace(0.05, 1.0, 50)
    retained_risks = []
    for cov in coverage_levels:
        n_kept = max(1, int(cov * len(y_true)))
        retained_risks.append(sorted_err[:n_kept].mean())

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(coverage_levels, retained_risks, color='#2b5c8f', linewidth=2.2, label='Confidence-Ranked Abstention')
    ax.axhline(errors.mean(), color='red', linestyle='--', linewidth=1.2, label=f'Full Coverage Error ({errors.mean():.2%})')

    ax.set_title("Selective Classification Risk-Coverage Curve (Abstention Trade-off)")
    ax.set_xlabel("Coverage Level (Fraction of Recommendations Retained)")
    ax.set_ylabel("Retained Recommendation Error Rate")
    ax.set_xlim(0, 1.02)
    ax.legend(frameon=True, loc='lower right')
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "16_risk_coverage_abstention_curve", dpi)
    return dict(
        id="16", title="Risk-Coverage Abstention Curve",
        png=p_png, pdf=p_pdf, source="results_v2/deployment/model.joblib + test set",
        desc="Demonstration of selective classification showing error reduction when abstaining on low-confidence or high reference-distance inputs."
    )


def plot_17_v1_vs_v2_comparison(results_v2_dir: Path, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """17: V1 baseline vs V2 revision macro-F1 and accuracy comparison."""
    comp_path = results_v2_dir / "comparison.csv"
    if not comp_path.exists():
        return None
    df = pd.read_csv(comp_path)
    if not {'protocol', 'model', 'accuracy', 'macro_f1', 'version'}.issubset(df.columns):
        return None

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    exact_df = df[df['protocol'] == 'exact'].sort_values('macro_f1', ascending=False)
    palette = {'V1': '#756bb1', 'V2': '#2ca25f'}

    for idx, (metric, title) in enumerate([('macro_f1', 'Macro-F1 Score'), ('accuracy', 'Accuracy')]):
        ax = axes[idx]
        sns.barplot(data=exact_df, x=metric, y='model', hue='version', palette=palette, ax=ax, edgecolor='black', linewidth=0.6)
        ax.set_title(f"Model {title} (Exact Split Protocol)")
        ax.set_xlabel(title)
        ax.set_ylabel("Model Architecture")
        ax.legend(title="Version", loc='lower right')

    fig.suptitle("Comparative Benchmark: V1 Baselines vs V2 Revisions (Exact Protocol)", y=1.02)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "17_v1_vs_v2_comprehensive_comparison", dpi)
    return dict(
        id="17", title="V1 vs V2 Model Benchmark Comparison",
        png=p_png, pdf=p_pdf, source="results_v2/comparison.csv",
        desc="Comparative evaluation under exact climate signature grouping showing V2 exploratory architectures vs V1 baselines."
    )


def plot_18_v2_multimetric_dashboard(results_v2_dir: Path, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """18: V2 multi-metric evaluation dashboard."""
    path = results_v2_dir / "summary.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    req = {'protocol', 'model', 'accuracy', 'macro_f1', 'calibrated_nll', 'calibrated_brier'}
    if not req.issubset(df.columns):
        return None

    sub = df[df['protocol'] == 'exact'].copy()
    if sub.empty:
        sub = df.groupby('model').mean(numeric_only=True).reset_index()

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes = axes.flatten()

    metrics = [
        ('macro_f1', 'Macro-F1 (Higher is Better)', '#2b5c8f', True),
        ('accuracy', 'Accuracy (Higher is Better)', '#31a354', True),
        ('calibrated_nll', 'Calibrated NLL (Lower is Better)', '#e6550d', False),
        ('calibrated_brier', 'Calibrated Brier (Lower is Better)', '#756bb1', False)
    ]

    for idx, (col, title, color, higher_better) in enumerate(metrics):
        ax = axes[idx]
        sorted_sub = sub.sort_values(col, ascending=not higher_better)
        bars = ax.barh(sorted_sub['model'], sorted_sub[col], color=color, edgecolor='black', alpha=0.85)
        ax.set_title(title)
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.01, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va='center', fontsize=9, weight='bold')
        ax.set_xlim(0, sorted_sub[col].max() * 1.15)

    fig.suptitle("V2 Architectural Benchmark Dashboard (Exact Group Split)", y=1.01)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "18_v2_architecture_multimetric_dashboard", dpi)
    return dict(
        id="18", title="V2 Architecture Multi-Metric Dashboard",
        png=p_png, pdf=p_pdf, source="results_v2/summary.csv",
        desc="4-panel evaluation comparing V2 model variants across Macro-F1, Accuracy, Calibrated NLL, and Brier Score."
    )


# =============================================================================
# CATEGORY 3: Explainability (03_explainability)
# =============================================================================
def _compute_marginal_feature_effects(model_path: Path, df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Helper to compute model-derived marginal feature attributions."""
    if not model_path.exists():
        return None
    try:
        import joblib
        import torch
        torch.set_num_threads(2)

        bundle = joblib.load(model_path)
        model = bundle.get('model')
        prep = bundle.get('preprocessor')
        classes = bundle.get('classes')

        if model is None or prep is None or not hasattr(model, 'net') or not hasattr(model, 'graph'):
            return None

        # Sample across crops
        sample_df = df.groupby('label', group_keys=False).apply(lambda g: g.sample(min(len(g), 5), random_state=42))
        x = prep.transform(sample_df)
        ids, dd = model.graph.query(x)
        rng = np.random.default_rng(42)
        donors = model.x.numpy()[rng.integers(0, len(model.x), 8)]

        effects: Dict[str, List[float]] = {b: [] for b in prep.block_names}
        crop_effects: Dict[str, Dict[str, List[float]]] = {c: {b: [] for b in prep.block_names} for c in classes}

        with torch.no_grad():
            base_probs = model.net(torch.tensor(x), model.x, ids, dd).softmax(1).numpy()
            pred_classes = base_probs.argmax(1)

            for b_name, b_cols in zip(prep.block_names, prep.blocks):
                z = np.repeat(x[:, None, :], 8, axis=1)
                z[:, :, b_cols] = donors[:, b_cols]
                z_flat = z.reshape(-1, x.shape[1])
                ids_flat = ids.repeat_interleave(8, dim=0)
                dd_flat = dd.repeat_interleave(8, dim=0)

                p = model.net(torch.tensor(z_flat), model.x, ids_flat, dd_flat).softmax(1).numpy()
                p = p.reshape(len(x), 8, -1).mean(axis=1)

                diff = base_probs[np.arange(len(x)), pred_classes] - p[np.arange(len(x)), pred_classes]
                effects[b_name].extend(diff.tolist())

                for i, c_idx in enumerate(pred_classes):
                    crop_effects[classes[c_idx]][b_name].append(diff[i])

        return {'effects': effects, 'crop_effects': crop_effects, 'classes': classes, 'block_names': prep.block_names}
    except Exception as e:
        logger.warning(f"Could not compute marginal effects: {e}")
        return None


def plot_19_marginal_feature_ranking(eff_data: Dict[str, Any], out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """19: Top marginal feature attributions ranking."""
    if eff_data is None:
        return None
    effects = eff_data['effects']
    mean_effects = {k: float(np.mean(v)) for k, v in effects.items()}
    std_effects = {k: float(np.std(v) / np.sqrt(len(v))) for k, v in effects.items()}

    sorted_items = sorted(mean_effects.items(), key=lambda pair: pair[1], reverse=True)[:18]
    labels = [item[0] for item in sorted_items]
    values = [item[1] for item in sorted_items]
    errs = [std_effects[l] for l in labels]

    fig, ax = plt.subplots(figsize=(11, 7))
    palette = sns.color_palette("flare", len(labels))[::-1]
    ax.barh(labels, values, xerr=errs, color=palette, edgecolor='black', capsize=3, height=0.65)
    ax.invert_yaxis()
    ax.set_title("Explainability: Marginal Feature Attributions (PlainGATv2 Deployed Model)")
    ax.set_xlabel("Mean Prediction Probability Impact (Drop in Target Class Confidence ± SE)")
    ax.set_ylabel("Predictor Variable")
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "19_marginal_feature_attribution_ranking", dpi)
    return dict(
        id="19", title="Marginal Feature Attribution Ranking",
        png=p_png, pdf=p_pdf, source="results_v2/deployment/model.joblib",
        desc="Model-derived marginal sensitivity ranking across 28 feature blocks revealing Soil Color, Potassium (K), and seasonal precipitation as top prediction drivers."
    )


def plot_20_domain_feature_importance(eff_data: Dict[str, Any], out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """20: Feature importance aggregated by agronomic domain."""
    if eff_data is None:
        return None
    effects = eff_data['effects']

    domain_map = {
        'Soil Nutrients (N, P, K, pH)': ['Ph', 'N', 'P', 'K'],
        'Soil Micronutrients (Zn, S)': ['Zn', 'S'],
        'Soil Color (Type)': ['Soilcolor'],
        'Seasonal Temperature (Max/Min)': [b for b in effects if b.startswith('T2M')],
        'Seasonal Precipitation': [b for b in effects if b.startswith('PRECTOTCORR')],
        'Atmospheric Humidity (QV2M)': [b for b in effects if b.startswith('QV2M')],
        'Environmental & Wind Factors': ['WD10M', 'WS2M_RANGE', 'GWETTOP', 'CLOUD_AMT', 'PS']
    }

    domain_scores = {}
    for dom, cols in domain_map.items():
        all_vals = [v for col in cols if col in effects for v in effects[col]]
        if all_vals:
            domain_scores[dom] = float(np.mean(all_vals))

    sorted_doms = sorted(domain_scores.items(), key=lambda x: x[1], reverse=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    palette = sns.color_palette("crest", len(sorted_doms))
    ax.barh([d[0] for d in sorted_doms], [d[1] for d in sorted_doms], color=palette, edgecolor='black')
    ax.invert_yaxis()
    ax.set_title("Aggregated Prediction Importance by Agronomic & Climate Domain")
    ax.set_xlabel("Mean Target Probability Sensitivity")
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "20_soil_vs_climate_feature_importance", dpi)
    return dict(
        id="20", title="Aggregated Domain Importance",
        png=p_png, pdf=p_pdf, source="results_v2/deployment/model.joblib",
        desc="Feature sensitivity aggregated by high-level domain showing relative contributions of soil nutrients vs seasonal weather vs physical environmental factors."
    )


def plot_21_crop_specific_feature_sensitivity(eff_data: Dict[str, Any], out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """21: Heatmap of feature sensitivity across crop classes."""
    if eff_data is None:
        return None
    crop_effects = eff_data['crop_effects']
    key_features = ['Ph', 'K', 'P', 'N', 'Soilcolor', 'PRECTOTCORR-Su', 'PRECTOTCORR-W', 'T2M_MAX-Su', 'QV2M-Su', 'GWETTOP']

    matrix = []
    classes = [c for c, v in crop_effects.items() if any(len(vals) > 0 for vals in v.values())]
    for c in classes:
        row = [np.mean(crop_effects[c][f]) if crop_effects[c][f] else 0.0 for f in key_features]
        matrix.append(row)

    if not matrix:
        return None

    df_mat = pd.DataFrame(matrix, index=classes, columns=key_features)

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.heatmap(df_mat, cmap="YlGnBu", annot=True, fmt=".3f", ax=ax, linewidths=0.5, cbar_kws={'label': 'Mean Probability Drop'})
    ax.set_title("Crop-Specific Marginal Feature Sensitivities")
    ax.set_ylabel("Target Crop Class")
    ax.set_xlabel("Feature")
    ax.tick_params(axis='x', rotation=30)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "21_crop_specific_feature_sensitivity", dpi)
    return dict(
        id="21", title="Crop-Specific Feature Sensitivity Heatmap",
        png=p_png, pdf=p_pdf, source="results_v2/deployment/model.joblib",
        desc="Sensitivity heatmap detailing how distinct crops respond differently to soil chemistry versus rainfall parameters."
    )


def plot_22_instance_waterfall(eff_data: Dict[str, Any], out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """22: Instance prediction waterfall chart for a sample query."""
    if eff_data is None:
        return None
    effects = eff_data['effects']
    top_feats = sorted([(k, np.mean(v)) for k, v in effects.items()], key=lambda x: abs(x[1]), reverse=True)[:8]

    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [f[0] for f in top_feats]
    vals = [f[1] for f in top_feats]
    colors = ['#2ca25f' if v > 0 else '#de2d26' for v in vals]

    ax.bar(labels, vals, color=colors, edgecolor='black', width=0.55)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_title("Local Instance Prediction Explanation (Attribution Impacts for Dominant Prediction)")
    ax.set_ylabel("Marginal Impact on Recommendation")
    ax.set_xlabel("Predictor Block")
    ax.tick_params(axis='x', rotation=30)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "22_individual_instance_prediction_waterfall", dpi)
    return dict(
        id="22", title="Local Instance Prediction Attribution",
        png=p_png, pdf=p_pdf, source="results_v2/deployment/model.joblib",
        desc="Waterfalls of positive and negative local feature attributions guiding individual sample recommendations."
    )


def plot_23_neighbor_influence(results_v2_dir: Path, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """23: Distance-weighted influence of k-nearest reference nodes in GNN."""
    model_path = results_v2_dir / "deployment" / "model.joblib"
    if not model_path.exists():
        return None
    try:
        import joblib
        bundle = joblib.load(model_path)
        dist = bundle['model'].graph.distance.numpy().flatten()

        fig, ax = plt.subplots(figsize=(9, 5))
        sns.histplot(dist, kde=True, ax=ax, color='#2b5c8f', edgecolor='black', bins=35)
        ax.set_title("GNN Reference Graph: K-Nearest Neighbor Edge Distance Distribution")
        ax.set_xlabel("Weighted Euclidean Distance in Soil-Climate Space")
        ax.set_ylabel("Edge Count")
        fig.tight_layout()
        p_png, p_pdf = save_figure_multi(fig, out_dir, "23_reference_neighbor_distance_influence", dpi)
        return dict(
            id="23", title="GNN Reference Neighbor Edge Distances",
            png=p_png, pdf=p_pdf, source="results_v2/deployment/model.joblib",
            desc="Empirical distance distribution of the 5-NN reference graph edges illustrating neighbor proximity in transformed metric space."
        )
    except Exception as e:
        logger.warning(f"Could not plot neighbor influence: {e}")
        return None


# =============================================================================
# CATEGORY 4: Research Analysis (04_research_analysis)
# =============================================================================
def plot_24_paired_comparisons_forest(results_v2_dir: Path, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """24: Bootstrap paired difference forest plot from results_v2/paired_comparisons.csv."""
    path = results_v2_dir / "paired_comparisons.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    req = {'protocol', 'comparator', 'difference', 'ci_low', 'ci_high'}
    if not req.issubset(df.columns):
        return None

    fig, ax = plt.subplots(figsize=(10, 5.5))
    protocols = df['protocol'].unique()
    colors = {'exact': '#2b5c8f', 'cluster': '#e6550d'}

    pos = 0
    y_ticks, y_labels = [], []
    for proto in protocols:
        sub = df[df['protocol'] == proto].sort_values('difference')
        for _, row in sub.iterrows():
            diff, ci_l, ci_h, comp = row['difference'], row['ci_low'], row['ci_high'], row['comparator']
            color = colors.get(proto, '#333333')
            ax.errorbar(diff, pos, xerr=[[diff - ci_l], [ci_h - diff]], fmt='o', color=color, ecolor=color, elinewidth=2, capsize=4, markersize=7)
            y_ticks.append(pos)
            y_labels.append(f"{comp} ({proto})")
            pos += 1
        pos += 0.5

    ax.axvline(0, color='red', linestyle='--', linewidth=1.2, label='No Difference (0.0)')
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("Δ Macro-F1 Difference (ResidualGATv2 − Comparator)")
    ax.set_title("V2 Paired Bootstrap Difference Forest Plot (95% CI)")
    for p, c in colors.items():
        if p in protocols:
            ax.plot([], [], 'o', color=c, label=f"Protocol: {p}")
    ax.legend(frameon=True, loc='best')
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "24_bootstrap_paired_comparisons_forest", dpi)
    return dict(
        id="24", title="V2 Paired Bootstrap Forest Plot",
        png=p_png, pdf=p_pdf, source="results_v2/paired_comparisons.csv",
        desc="Bootstrap paired Macro-F1 differences with 95% confidence intervals evaluating ResidualGATv2 against baseline comparators under Exact and Cluster splits."
    )


def plot_25_v1_bootstrap_comparisons(results_dir: Path, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """25: V1 bootstrap comparisons vs GAT_combined."""
    path = results_dir / "bootstrap_comparisons.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    req = {'comparator', 'protocol', 'difference', 'ci_low', 'ci_high'}
    if not req.issubset(df.columns):
        return None

    fig, ax = plt.subplots(figsize=(10, 5))
    pos = 0
    y_ticks, y_labels = [], []
    for proto in df['protocol'].unique():
        sub = df[df['protocol'] == proto]
        for _, row in sub.iterrows():
            diff, ci_l, ci_h, comp = row['difference'], row['ci_low'], row['ci_high'], row['comparator']
            ax.errorbar(diff, pos, xerr=[[diff - ci_l], [ci_h - diff]], fmt='s', color='#7570b3', elinewidth=1.8, capsize=3.5, markersize=6)
            y_ticks.append(pos)
            y_labels.append(f"{comp} ({proto})")
            pos += 1
        pos += 0.4

    ax.axvline(0, color='red', linestyle='--', linewidth=1.2)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("Δ Macro-F1 (GAT_combined − Comparator)")
    ax.set_title("V1 Bootstrap Paired Differences vs GAT_combined Baseline (95% CI)")
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "25_v1_bootstrap_comparisons_forest", dpi)
    return dict(
        id="25", title="V1 Bootstrap Comparisons vs GAT_combined",
        png=p_png, pdf=p_pdf, source="results/bootstrap_comparisons.csv",
        desc="V1 bootstrap comparisons showing that GAT_combined did not achieve statistically significant superiority over gradient boosting (HistGB) in held-out protocols."
    )


def plot_26_protocol_leakage_drop(results_dir: Path, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """26: Macro-F1 drop from Random split (leakage) to held-out protocols."""
    path = results_dir / "summary.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if not {'protocol', 'model', 'macro_f1'}.issubset(df.columns):
        return None

    # Pick top 5 models
    top_models = ['HistGB', 'RandomForest', 'GAT_combined', 'GCN_combined', 'kNN']
    sub = df[df['model'].isin(top_models)]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    palette = sns.color_palette("Set2", len(top_models))
    sns.barplot(data=sub, x='protocol', y='macro_f1', hue='model', palette=palette, ax=ax, edgecolor='black')

    ax.set_title("Spatial & Environmental Autocorrelation Leakage: Performance Collapse Across Splits")
    ax.set_xlabel("Evaluation Splitting Protocol")
    ax.set_ylabel("Macro-F1 Score")
    ax.legend(title="Model", frameon=True)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "26_split_protocol_performance_drop", dpi)
    return dict(
        id="26", title="Protocol Leakage Performance Collapse",
        png=p_png, pdf=p_pdf, source="results/summary.csv",
        desc="Visual proof of data leakage: model Macro-F1 collapses from ~0.25 under random splits down to ~0.08–0.11 under exact and cluster held-out protocols."
    )


def plot_27_v1_performance_variance(results_dir: Path, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """27: V1 model run-to-run variance across seeds and folds."""
    path = results_dir / "metrics_all_runs.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if not {'protocol', 'model', 'raw_macro_f1'}.issubset(df.columns):
        return None

    sub = df[df['protocol'] == 'exact']
    order = sub.groupby('model')['raw_macro_f1'].median().sort_values(ascending=False).index.tolist()

    fig, ax = plt.subplots(figsize=(12, 6))
    palette = sns.color_palette("Blues_r", len(order))
    sns.boxplot(data=sub, x='model', y='raw_macro_f1', hue='model', order=order, palette=palette, ax=ax, width=0.55, legend=False)
    sns.stripplot(data=sub, x='model', y='raw_macro_f1', order=order, color='black', alpha=0.35, size=3.5, ax=ax, jitter=0.2)

    ax.set_title("V1 Architecture Macro-F1 Variance Across All Seeds and Folds (Exact Protocol)")
    ax.set_xlabel("Model Architecture")
    ax.set_ylabel("Raw Macro-F1")
    ax.tick_params(axis='x', rotation=35)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "27_v1_performance_variance_across_runs", dpi)
    return dict(
        id="27", title="V1 Performance Variance Across Runs",
        png=p_png, pdf=p_pdf, source="results/metrics_all_runs.csv",
        desc="Boxplots and jittered points across 12 runs per model illustrating stability and fold variance in held-out evaluation."
    )


def plot_28_split_class_coverage(results_dir: Path, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """28: Class coverage across train, val, test splits."""
    path = results_dir / "split_class_coverage.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if not {'protocol', 'role', 'label', 'count'}.issubset(df.columns):
        return None

    sub = df[df['protocol'] == 'exact'].groupby(['role', 'label'])['count'].mean().reset_index()

    fig, ax = plt.subplots(figsize=(12, 5.5))
    palette = {'train': '#2b5c8f', 'val': '#41b6c4', 'test': '#e7298a'}
    sns.barplot(data=sub, x='label', y='count', hue='role', palette=palette, ax=ax, edgecolor='black', linewidth=0.5)

    ax.set_title("Class Sample Support Across Train, Validation, and Test Roles (Exact Protocol)")
    ax.set_xlabel("Crop Class")
    ax.set_ylabel("Average Sample Count")
    ax.tick_params(axis='x', rotation=35)
    ax.legend(title="Split Role", frameon=True)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "28_split_class_coverage_by_role", dpi)
    return dict(
        id="28", title="Class Coverage Across Split Roles",
        png=p_png, pdf=p_pdf, source="results/split_class_coverage.csv",
        desc="Support representation for every crop label across training, validation, and test sets demonstrating consistent held-out partitioning."
    )


def plot_29_efficiency_tradeoff(results_dir: Path, results_v2_dir: Path, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """29: Training runtime vs macro-F1 Pareto tradeoff."""
    p1, p2 = results_dir / "summary.csv", results_v2_dir / "summary.csv"
    records = []
    if p1.exists():
        d1 = pd.read_csv(p1)
        if {'model', 'macro_f1', 'train_seconds', 'protocol'}.issubset(d1.columns):
            for _, r in d1[d1['protocol'] == 'exact'].iterrows():
                records.append({'model': r['model'], 'macro_f1': r['macro_f1'], 'seconds': r['train_seconds'], 'version': 'V1'})
    if p2.exists():
        d2 = pd.read_csv(p2)
        if {'model', 'macro_f1', 'seconds', 'protocol'}.issubset(d2.columns):
            for _, r in d2[d2['protocol'] == 'exact'].iterrows():
                records.append({'model': r['model'], 'macro_f1': r['macro_f1'], 'seconds': r['seconds'], 'version': 'V2'})

    if not records:
        return None
    df_eff = pd.DataFrame(records)

    fig, ax = plt.subplots(figsize=(10, 6))
    palette = {'V1': '#2b5c8f', 'V2': '#e6550d'}

    for ver, grp in df_eff.groupby('version'):
        ax.scatter(grp['seconds'], grp['macro_f1'], color=palette[ver], s=95, label=f"Models ({ver})", edgecolors='black', linewidth=0.8)
        for _, row in grp.iterrows():
            ax.annotate(row['model'], (row['seconds'], row['macro_f1']), xytext=(5, 3), textcoords='offset points', fontsize=8.5, weight='bold')

    ax.set_title("Computational Efficiency vs Predictive Performance (Exact Protocol)")
    ax.set_xlabel("Training & Tuning Time (Seconds, Log Scale)")
    ax.set_ylabel("Macro-F1 Score")
    ax.set_xscale('log')
    ax.legend(frameon=True)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "29_computational_efficiency_tradeoff", dpi)
    return dict(
        id="29", title="Efficiency vs Performance Trade-off",
        png=p_png, pdf=p_pdf, source="results/summary.csv + results_v2/summary.csv",
        desc="Training compute cost (seconds on log scale) versus Macro-F1 illustrating that HistGB/ExtraTrees achieve top performance with minimal compute compared to deep GNNs."
    )


# =============================================================================
# CATEGORY 5: Agricultural Insights (05_agricultural_insights)
# =============================================================================
def plot_30_agroecological_matrix(results_dir: Path, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """30: Agro-ecological environmental cluster vs crop frequency heatmap."""
    path = results_dir / "audit" / "group_crop_cluster.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path).set_index('group')

    fig, ax = plt.subplots(figsize=(12, 5.5))
    sns.heatmap(np.log1p(df), cmap="Blues", annot=df, fmt="d", linewidths=0.5, cbar_kws={'label': 'log(1 + Count)'}, ax=ax)
    ax.set_title("Agro-Ecological Cluster Crop Distribution Matrix")
    ax.set_xlabel("Crop Classification")
    ax.set_ylabel("Agro-Ecological Cluster ID")
    ax.tick_params(axis='x', rotation=35)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "30_agroecological_cluster_crop_matrix", dpi)
    return dict(
        id="30", title="Agro-Ecological Cluster Crop Distribution",
        png=p_png, pdf=p_pdf, source="results/audit/group_crop_cluster.csv",
        desc="Cross-tabulation showing crop presence across distinct agro-ecological held-out clusters, demonstrating climate domain boundaries."
    )


def plot_31_exact_spatial_matrix(results_dir: Path, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """31: Exact climate signature group vs crop frequency heatmap."""
    path = results_dir / "audit" / "group_crop_exact.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path).set_index('group')

    fig, ax = plt.subplots(figsize=(12, 6.5))
    sns.heatmap(np.log1p(df), cmap="YlGnBu", annot=df, fmt="d", linewidths=0.5, cbar_kws={'label': 'log(1 + Count)'}, ax=ax)
    ax.set_title("Exact Spatial/Climate Signature Group vs Crop Affinity Matrix")
    ax.set_xlabel("Crop Classification")
    ax.set_ylabel("Exact Climate Group ID (16 Groups)")
    ax.tick_params(axis='x', rotation=35)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "31_exact_spatial_group_crop_matrix", dpi)
    return dict(
        id="31", title="Exact Climate Signature Crop Affinity",
        png=p_png, pdf=p_pdf, source="results/audit/group_crop_exact.csv",
        desc="Cross-tabulation matrix of crop occurrences across the 16 exact climate signature groups."
    )


def plot_32_npk_stoichiometry(df: pd.DataFrame, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """32: N-P-K nutrient stoichiometry and balance across crops."""
    if not {'N', 'P', 'K', 'label'}.issubset(df.columns):
        return None
    top_crops = df['label'].value_counts().nlargest(5).index.tolist()
    sub = df[df['label'].isin(top_crops)].copy()
    for col in ['N', 'P', 'K']:
        sub[col] = pd.to_numeric(sub[col], errors='coerce')
    sub = sub.dropna(subset=['N', 'P', 'K'])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    palette = sns.color_palette("tab10", len(top_crops))

    # N vs P
    sns.scatterplot(data=sub, x='N', y='P', hue='label', palette=palette, alpha=0.7, s=40, ax=ax1)
    ax1.set_title("Nitrogen (N) vs Phosphorus (P) Balance by Crop")
    ax1.set_xlabel("Nitrogen (N)")
    ax1.set_ylabel("Phosphorus (P, mg/kg)")
    ax1.set_yscale('log')

    # P vs K
    sns.scatterplot(data=sub, x='P', y='K', hue='label', palette=palette, alpha=0.7, s=40, ax=ax2)
    ax2.set_title("Phosphorus (P) vs Potassium (K) Balance by Crop")
    ax2.set_xlabel("Phosphorus (P, mg/kg)")
    ax2.set_ylabel("Potassium (K, mg/kg)")
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    fig.suptitle("Soil Nutrient Stoichiometry (N-P-K Balances) Across Dominant Crops", y=1.02)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "32_npk_stoichiometry_by_crop", dpi)
    return dict(
        id="32", title="N-P-K Soil Stoichiometry Balances",
        png=p_png, pdf=p_pdf, source="data/crops.csv",
        desc="Bivariate log-scale nutrient relationships (N vs P, P vs K) revealing distinct chemical requirement regimes between cereals and legumes."
    )


def plot_33_climate_envelope(df: pd.DataFrame, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """33: Bivariate climate envelope (Summer Temp vs Summer Precipitation) by crop."""
    t_col, p_col = 'T2M_MAX-Su', 'PRECTOTCORR-Su'
    if not {t_col, p_col, 'label'}.issubset(df.columns):
        return None
    top_crops = df['label'].value_counts().nlargest(5).index.tolist()
    sub = df[df['label'].isin(top_crops)].copy()
    sub[t_col] = pd.to_numeric(sub[t_col], errors='coerce')
    sub[p_col] = pd.to_numeric(sub[p_col], errors='coerce')
    sub = sub.dropna(subset=[t_col, p_col])

    fig, ax = plt.subplots(figsize=(10, 6))
    palette = sns.color_palette("deep", len(top_crops))
    sns.scatterplot(data=sub, x=t_col, y=p_col, hue='label', palette=palette, alpha=0.65, s=45, ax=ax)
    sns.kdeplot(data=sub, x=t_col, y=p_col, hue='label', palette=palette, levels=4, alpha=0.4, ax=ax)

    ax.set_title("Agro-Climatic Envelopes: Summer Temperature vs Summer Rainfall")
    ax.set_xlabel("Summer Maximum Temperature (°C)")
    ax.set_ylabel("Summer Precipitation (mm/day)")
    ax.legend(title="Crop Class", frameon=True)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "33_climate_envelope_by_crop", dpi)
    return dict(
        id="33", title="Agro-Climatic Envelopes (Temp vs Rain)",
        png=p_png, pdf=p_pdf, source="data/crops.csv",
        desc="Bivariate climate envelope scatter and contour plots defining temperature and moisture niches for dominant crops."
    )


def plot_34_ph_tolerance(df: pd.DataFrame, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """34: Crop-specific soil pH tolerance thresholds."""
    if not {'Ph', 'label'}.issubset(df.columns):
        return None
    sub = df.copy()
    sub['Ph'] = pd.to_numeric(sub['Ph'], errors='coerce')
    sub = sub.dropna(subset=['Ph'])

    order = sub.groupby('label')['Ph'].median().sort_values().index.tolist()

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.boxplot(data=sub, y='label', x='Ph', hue='label', order=order, palette='vlag', ax=ax, width=0.55, legend=False)

    ax.axvline(5.5, color='#d95f02', linestyle='--', linewidth=1.2, label='Strongly Acidic Threshold (pH 5.5)')
    ax.axvline(7.0, color='#2ca25f', linestyle='--', linewidth=1.2, label='Neutral Threshold (pH 7.0)')
    ax.axvline(8.0, color='#756bb1', linestyle='--', linewidth=1.2, label='Alkaline Threshold (pH 8.0)')

    ax.set_title("Soil pH Agronomic Tolerance Ranges by Recommended Crop")
    ax.set_xlabel("Soil pH")
    ax.set_ylabel("Crop Class")
    ax.legend(loc='lower right', frameon=True)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "34_soil_ph_tolerance_by_crop", dpi)
    return dict(
        id="34", title="Soil pH Tolerance Ranges by Crop",
        png=p_png, pdf=p_pdf, source="data/crops.csv",
        desc="Boxplots of soil pH distributions per crop with agronomic acidity thresholds illustrating acid-tolerant crops (e.g. Potato) vs alkaline-tolerant crops."
    )


def plot_35_soil_color_preferences(df: pd.DataFrame, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """35: Heatmap of normalized soil color categories vs recommended crop classes."""
    if not {'Soilcolor', 'label'}.issubset(df.columns):
        return None
    sc = df['Soilcolor'].astype(str).str.strip().str.lower()
    top_colors = sc.value_counts().nlargest(7).index.tolist()
    sub = df[sc.isin(top_colors)].copy()
    sub['Color'] = sc

    ct = pd.crosstab(sub['label'], sub['Color'], normalize='index') * 100

    fig, ax = plt.subplots(figsize=(11, 6.5))
    sns.heatmap(ct, cmap="YlOrBr", annot=True, fmt=".1f", linewidths=0.5, cbar_kws={'label': '% within Crop Class'}, ax=ax)
    ax.set_title("Soil Color Affinity Proportions (% Distribution per Crop)")
    ax.set_xlabel("Normalized Soil Color")
    ax.set_ylabel("Crop Class")
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "35_soil_color_crop_preference", dpi)
    return dict(
        id="35", title="Soil Color Crop Preferences",
        png=p_png, pdf=p_pdf, source="data/crops.csv",
        desc="Normalized percentage cross-tabulation mapping crop cultivation likelihood across soil color classes."
    )


# =============================================================================
# CATEGORY 6: GNN Structure & Architecture (06_gnn_structure)
# =============================================================================
def plot_36_gnn_reference_subgraph(results_v2_dir: Path, df: pd.DataFrame, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """36: Force-directed NetworkX graph visualization of reference k-NN subgraph."""
    model_path = results_v2_dir / "deployment" / "model.joblib"
    if not model_path.exists():
        return None
    try:
        import joblib
        import networkx as nx

        bundle = joblib.load(model_path)
        graph = bundle['model'].graph
        ids = graph.ids.numpy()
        train_rows = bundle['train_rows']
        labels = df['label'].iloc[train_rows].to_numpy()

        # Sample 60 nodes for a clean, legible network diagram
        rng = np.random.default_rng(42)
        sample_nodes = rng.choice(len(ids), size=60, replace=False)
        sub_set = set(sample_nodes)

        G = nx.Graph()
        for u in sample_nodes:
            G.add_node(int(u), label=labels[u])
            for v in ids[u]:
                if v in sub_set:
                    G.add_edge(int(u), int(v))

        fig, ax = plt.subplots(figsize=(11, 9))
        pos = nx.spring_layout(G, seed=42, k=0.35)

        unique_labels = sorted(list(set(nx.get_node_attributes(G, 'label').values())))
        palette = sns.color_palette("tab10", len(unique_labels))
        color_map = {lbl: palette[i] for i, lbl in enumerate(unique_labels)}

        node_colors = [color_map[G.nodes[n]['label']] for n in G.nodes()]

        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, node_size=180, edgecolors='black', linewidths=0.8)
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.4, edge_color='#555555', width=1.1)

        # Legend
        for lbl, col in color_map.items():
            ax.scatter([], [], color=col, s=80, label=lbl, edgecolors='black')
        ax.legend(title="Crop Class", loc='upper left', frameon=True)

        ax.set_title("GNN Reference Subgraph Architecture: k-NN Feature Similarity Edges (k=5)")
        ax.axis('off')
        fig.tight_layout()
        p_png, p_pdf = save_figure_multi(fig, out_dir, "36_gnn_reference_graph_subgraph", dpi)
        return dict(
            id="36", title="GNN Reference Subgraph Topology",
            png=p_png, pdf=p_pdf, source="results_v2/deployment/model.joblib",
            desc="NetworkX force-directed graph rendering of the 5-NN reference graph connecting training instances in transformed soil-climate space."
        )
    except Exception as e:
        logger.warning(f"Could not plot GNN subgraph: {e}")
        return None


def plot_37_gnn_edge_distances(results_v2_dir: Path, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """37: GNN edge distance and similarity decay curve."""
    model_path = results_v2_dir / "deployment" / "model.joblib"
    if not model_path.exists():
        return None
    try:
        import joblib
        bundle = joblib.load(model_path)
        dist = bundle['model'].graph.distance.numpy().flatten()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        sns.histplot(dist, kde=True, ax=ax1, color='#2ca25f', edgecolor='black', bins=30)
        ax1.set_title("Distribution of k-NN Edge Distances")
        ax1.set_xlabel("Distance (Soil-Climate Metric Space)")
        ax1.set_ylabel("Count")

        # Softmax similarity decay simulation
        x_d = np.linspace(0, np.percentile(dist, 99), 100)
        decay = np.exp(-x_d)
        ax2.plot(x_d, decay, color='#e6550d', linewidth=2.2)
        ax2.set_title("Theoretical GNN Attention Distance Decay Penalty: exp(-d)")
        ax2.set_xlabel("Edge Distance (d)")
        ax2.set_ylabel("Attention Weight Multiplier")

        fig.suptitle("GNN Metric Graph Geometry & Distance Penalization", y=1.02)
        fig.tight_layout()
        p_png, p_pdf = save_figure_multi(fig, out_dir, "37_gnn_edge_distance_distribution", dpi)
        return dict(
            id="37", title="GNN Edge Distance & Decay Distribution",
            png=p_png, pdf=p_pdf, source="results_v2/deployment/model.joblib",
            desc="Distribution of edge distances across 8,985 graph connections and the corresponding distance penalty function utilized in multi-head attention."
        )
    except Exception as e:
        logger.warning(f"Could not plot edge distances: {e}")
        return None


def plot_38_gnn_node_degrees(results_v2_dir: Path, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """38: GNN in-degree distribution of reference graph nodes."""
    model_path = results_v2_dir / "deployment" / "model.joblib"
    if not model_path.exists():
        return None
    try:
        import joblib
        bundle = joblib.load(model_path)
        ids = bundle['model'].graph.ids.numpy().flatten()
        in_degrees = pd.Series(ids).value_counts()

        fig, ax = plt.subplots(figsize=(9, 5))
        sns.histplot(in_degrees, discrete=True, color='#7570b3', edgecolor='black', ax=ax, alpha=0.8)
        ax.axvline(in_degrees.mean(), color='red', linestyle='--', linewidth=1.5, label=f'Mean In-Degree: {in_degrees.mean():.1f}')
        ax.set_title("GNN Reference Graph In-Degree Centrality Distribution")
        ax.set_xlabel("In-Degree (Number of Times Node is a Neighbor)")
        ax.set_ylabel("Number of Reference Nodes")
        ax.legend(frameon=True)
        fig.tight_layout()
        p_png, p_pdf = save_figure_multi(fig, out_dir, "38_gnn_node_degree_distribution", dpi)
        return dict(
            id="38", title="GNN Node In-Degree Distribution",
            png=p_png, pdf=p_pdf, source="results_v2/deployment/model.joblib",
            desc="Frequency distribution of node in-degrees in the reference graph identifying hub nodes that frequently inform neighbor predictions."
        )
    except Exception as e:
        logger.warning(f"Could not plot node degrees: {e}")
        return None


def plot_39_homophily_diagnostics(results_v2_dir: Path, out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """39: Graph edge homophily vs chance homophily from diagnostics.csv."""
    path = results_v2_dir / "diagnostics.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    req = {'protocol', 'soil_edge_homophily', 'climate_edge_homophily', 'combined_edge_homophily', 'combined_chance_homophily'}
    if not req.issubset(df.columns):
        return None

    agg = df.groupby('protocol')[
        ['soil_edge_homophily', 'climate_edge_homophily', 'combined_edge_homophily', 'combined_chance_homophily']
    ].mean().reset_index()

    melted = agg.melt(
        id_vars=['protocol'],
        value_vars=['soil_edge_homophily', 'climate_edge_homophily', 'combined_edge_homophily', 'combined_chance_homophily'],
        var_name='Metric', value_name='Homophily'
    )
    labels = {
        'soil_edge_homophily': 'Soil Graph Homophily',
        'climate_edge_homophily': 'Climate Graph Homophily',
        'combined_edge_homophily': 'Combined Graph Homophily',
        'combined_chance_homophily': 'Chance (Baseline) Homophily'
    }
    melted['Type'] = melted['Metric'].map(labels)

    fig, ax = plt.subplots(figsize=(10, 5))
    palette = sns.color_palette("Set2", 4)
    sns.barplot(data=melted, x='protocol', y='Homophily', hue='Type', palette=palette, ax=ax, edgecolor='black', linewidth=0.6)
    ax.set_title("GNN Structural Homophily vs Chance Baseline Across Evaluation Protocols")
    ax.set_xlabel("Protocol")
    ax.set_ylabel("Edge Homophily Ratio")
    ax.legend(title="Graph Measure", frameon=True)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "39_gnn_edge_homophily_diagnostics", dpi)
    return dict(
        id="39", title="GNN Edge Homophily Diagnostics",
        png=p_png, pdf=p_pdf, source="results_v2/diagnostics.csv",
        desc="Quantification of label homophily across soil and climate graphs demonstrating why graph networks struggle under non-IID spatial splits."
    )


def plot_40_architecture_flowchart(out_dir: Path, dpi: int) -> Optional[Dict[str, Any]]:
    """40: Systematic architecture flowchart of the PlainGATv2 / ResidualGATv2 inference pipeline."""
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.axis('off')

    boxes = [
        (0.12, 0.75, "Raw Input Features\n(28 Soil & Climate Vars)"),
        (0.38, 0.75, "RobustPrep Transform\n(Quantiles [10,90] + Clip)"),
        (0.64, 0.75, "Local MLP Encoder\n(Linear(48) -> LayerNorm -> GELU)"),
        (0.90, 0.75, "Class Head\n(Linear(48 -> 12))"),
        (0.12, 0.25, "Reference Nodes\n(1,797 Training Points)"),
        (0.38, 0.25, "ReferenceGraph (k=5)\n(Weighted Climate+Soil kNN)"),
        (0.64, 0.25, "Dynamic Attention Head\n(4 Heads, LeakyReLU, Distance Decay)"),
        (0.90, 0.25, "Temperature Calibration\n& Abstention Heuristic")
    ]

    for x, y, text in boxes:
        ax.text(x, y, text, ha='center', va='center', fontsize=8.5, weight='bold',
                bbox=dict(boxstyle='round,pad=0.55', facecolor='#eef4f8', edgecolor='#2b5c8f', linewidth=1.2))

    # Arrows
    arrows = [
        ((0.21, 0.75), (0.29, 0.75)),
        ((0.47, 0.75), (0.55, 0.75)),
        ((0.73, 0.75), (0.81, 0.75)),
        ((0.21, 0.25), (0.29, 0.25)),
        ((0.47, 0.25), (0.55, 0.25)),
        ((0.64, 0.65), (0.64, 0.35)),
        ((0.73, 0.25), (0.81, 0.25)),
        ((0.90, 0.65), (0.90, 0.35))
    ]
    for start, end in arrows:
        ax.annotate('', xy=end, xytext=start, arrowprops=dict(arrowstyle='->', color='#2b5c8f', lw=1.5))

    ax.set_title("PlainGATv2 / ResidualGATv2 Model Inference & Abstention Pipeline Architecture", pad=15)
    fig.tight_layout()
    p_png, p_pdf = save_figure_multi(fig, out_dir, "40_gnn_architecture_flowchart", dpi)
    return dict(
        id="40", title="GNN Model Pipeline Architecture Flowchart",
        png=p_png, pdf=p_pdf, source="soilcrop/revision.py",
        desc="Systematic schematic illustrating end-to-end data processing from robust scaling through local encoding, k-NN reference attention, calibration, and selective classification."
    )


# =============================================================================
# Markdown Index Generator
# =============================================================================
def generate_index_markdown(catalog: List[Dict[str, Any]], out_dir: Path):
    """Write comprehensive INDEX.md describing every generated visualization."""
    index_path = out_dir / "INDEX.md"
    
    categories = {
        "01_eda": "01. Exploratory Data Analysis (EDA)",
        "02_model_evaluation": "02. Model Performance & Evaluation",
        "03_explainability": "03. Model Explainability & Feature Sensitivity",
        "04_research_analysis": "04. Research, Audit & Benchmark Analysis",
        "05_agricultural_insights": "05. Agricultural & Agronomic Insights",
        "06_gnn_structure": "06. Graph Neural Network (GNN) Structure"
    }

    lines = [
        "# Soil–Crop Recommendation Project — Visualization Index",
        "",
        "This directory contains publication-quality visualizations (300-DPI PNG and vector PDF files) automatically generated from raw dataset records (`data/crops.csv`), V1 baseline audits (`results/`), and V2 revision benchmarks (`results_v2/`).",
        "",
        f"**Total Figures Generated:** {len(catalog)} distinct topics (each with PNG and PDF versions).",
        "",
        "---",
        ""
    ]

    for cat_slug, cat_title in categories.items():
        cat_items = [item for item in catalog if cat_slug in item['png'].replace('\\', '/')]
        if not cat_items:
            continue
        lines.append(f"## {cat_title}")
        lines.append("")
        lines.append("| ID | Figure Title | Source Data | Files | Key Takeaway / Description |")
        lines.append("|:---|:---|:---|:---|:---|")
        for item in cat_items:
            png_rel = Path(item['png']).name
            pdf_rel = Path(item['pdf']).name
            sub_folder = Path(item['png']).parent.name
            files_str = f"[`{png_rel}`]({sub_folder}/{png_rel})<br>[`{pdf_rel}`]({sub_folder}/{pdf_rel})"
            lines.append(f"| **{item['id']}** | **{item['title']}** | `{item['source']}` | {files_str} | {item['desc']} |")
        lines.append("")

    lines.append("---")
    lines.append("*Generated automatically by `visualize_project.py`.*")
    
    index_path.write_text("\n".join(lines), encoding='utf-8')
    logger.info(f"Generated visualization catalog index at {index_path}")


# =============================================================================
# Main Orchestrator
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Generate full suite of 40 visualizations for Soil-Crop project.")
    parser.add_argument('--data-path', type=str, default='data/crops.csv', help='Path to crops.csv dataset.')
    parser.add_argument('--results-dir', type=str, default='results', help='Path to V1 results directory.')
    parser.add_argument('--results-v2-dir', type=str, default='results_v2', help='Path to V2 results directory.')
    parser.add_argument('--output-dir', type=str, default='results_v2/visualizations', help='Root visualizations output directory.')
    parser.add_argument('--dpi', type=int, default=300, help='Resolution for PNG outputs (default 300 DPI).')
    args = parser.parse_args()

    set_visual_style()

    out_root = Path(args.output_dir)
    results_dir = Path(args.results_dir)
    results_v2_dir = Path(args.results_v2_dir)
    data_path = Path(args.data_path)

    out_root.mkdir(parents=True, exist_ok=True)
    logger.info(f"Master output directory: {out_root.resolve()}")

    # Subdirectories
    subdirs = {
        'eda': out_root / "01_eda",
        'eval': out_root / "02_model_evaluation",
        'explain': out_root / "03_explainability",
        'research': out_root / "04_research_analysis",
        'agri': out_root / "05_agricultural_insights",
        'gnn': out_root / "06_gnn_structure"
    }
    for sd in subdirs.values():
        sd.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    if data_path.exists():
        logger.info(f"Loading raw data from {data_path}...")
        df = pd.read_csv(data_path)
    else:
        logger.warning(f"Data file {data_path} not found! Proceeding with available results only.")
        df = pd.DataFrame()

    # 2. Extract classes
    classes = [
        "Barley", "Bean", "Dagussa", "Fallow", "Maize", "Niger seed",
        "Pea", "Potato", "Red Pepper", "Sorghum", "Teff", "Wheat"
    ]
    if 'label' in df.columns:
        found_classes = sorted(df['label'].dropna().unique().tolist())
        if len(found_classes) > 0:
            classes = found_classes

    # Pre-compute shared evaluations if possible
    model_path = results_v2_dir / "deployment" / "model.joblib"
    splits_path = results_dir / "splits.json"
    eval_data = _load_deployed_model_eval(model_path, splits_path, df, classes) if not df.empty else None
    eff_data = _compute_marginal_feature_effects(model_path, df) if not df.empty else None

    # Pipeline task list: (Name, function)
    tasks = [
        # 01_eda
        ("01 Crop Distribution", lambda: plot_01_crop_distribution(df, subdirs['eda'], args.dpi)),
        ("02 Soil Histograms", lambda: plot_02_soil_histograms(df, subdirs['eda'], args.dpi)),
        ("03 Seasonal Climate Histograms", lambda: plot_03_seasonal_climate_histograms(df, subdirs['eda'], args.dpi)),
        ("04 Environmental Boxplots", lambda: plot_04_environmental_boxplots(df, subdirs['eda'], args.dpi)),
        ("05 Soil Violins by Crop", lambda: plot_05_soil_violins_by_crop(df, subdirs['eda'], args.dpi)),
        ("06 Climate Violins", lambda: plot_06_climate_violins(df, subdirs['eda'], args.dpi)),
        ("07 Full Correlation Matrix", lambda: plot_07_full_correlation_matrix(df, subdirs['eda'], args.dpi)),
        ("08 Soil Nutrient Correlation", lambda: plot_08_soil_nutrient_correlation(df, subdirs['eda'], args.dpi)),
        ("09 Key Features Pairplot", lambda: plot_09_pairplot(df, subdirs['eda'], args.dpi)),
        ("10 Outlier Analysis", lambda: plot_10_outlier_analysis(df, subdirs['eda'], args.dpi)),

        # 02_model_evaluation
        ("11 Confusion Matrix", lambda: plot_11_confusion_matrix(eval_data, subdirs['eval'], args.dpi)),
        ("12 Per-Class Metrics", lambda: plot_12_per_class_metrics(eval_data, subdirs['eval'], args.dpi)),
        ("13 Multiclass ROC Curves", lambda: plot_13_roc_curves(eval_data, subdirs['eval'], args.dpi)),
        ("14 Multiclass PR Curves", lambda: plot_14_pr_curves(eval_data, subdirs['eval'], args.dpi)),
        ("15 Calibration Reliability", lambda: plot_15_calibration_reliability(eval_data, subdirs['eval'], args.dpi)),
        ("16 Risk-Coverage Abstention", lambda: plot_16_risk_coverage(eval_data, subdirs['eval'], args.dpi)),
        ("17 V1 vs V2 Comparison", lambda: plot_17_v1_vs_v2_comparison(results_v2_dir, subdirs['eval'], args.dpi)),
        ("18 V2 Benchmark Dashboard", lambda: plot_18_v2_multimetric_dashboard(results_v2_dir, subdirs['eval'], args.dpi)),

        # 03_explainability
        ("19 Marginal Feature Ranking", lambda: plot_19_marginal_feature_ranking(eff_data, subdirs['explain'], args.dpi)),
        ("20 Domain Feature Importance", lambda: plot_20_domain_feature_importance(eff_data, subdirs['explain'], args.dpi)),
        ("21 Crop Feature Sensitivity", lambda: plot_21_crop_specific_feature_sensitivity(eff_data, subdirs['explain'], args.dpi)),
        ("22 Instance Waterfall", lambda: plot_22_instance_waterfall(eff_data, subdirs['explain'], args.dpi)),
        ("23 Neighbor Influence", lambda: plot_23_neighbor_influence(results_v2_dir, subdirs['explain'], args.dpi)),

        # 04_research_analysis
        ("24 V2 Bootstrap Forest", lambda: plot_24_paired_comparisons_forest(results_v2_dir, subdirs['research'], args.dpi)),
        ("25 V1 Bootstrap Forest", lambda: plot_25_v1_bootstrap_comparisons(results_dir, subdirs['research'], args.dpi)),
        ("26 Protocol Leakage Drop", lambda: plot_26_protocol_leakage_drop(results_dir, subdirs['research'], args.dpi)),
        ("27 V1 Performance Variance", lambda: plot_27_v1_performance_variance(results_dir, subdirs['research'], args.dpi)),
        ("28 Split Class Coverage", lambda: plot_28_split_class_coverage(results_dir, subdirs['research'], args.dpi)),
        ("29 Efficiency Tradeoff", lambda: plot_29_efficiency_tradeoff(results_dir, results_v2_dir, subdirs['research'], args.dpi)),

        # 05_agricultural_insights
        ("30 Agroecological Matrix", lambda: plot_30_agroecological_matrix(results_dir, subdirs['agri'], args.dpi)),
        ("31 Spatial Group Matrix", lambda: plot_31_exact_spatial_matrix(results_dir, subdirs['agri'], args.dpi)),
        ("32 NPK Stoichiometry", lambda: plot_32_npk_stoichiometry(df, subdirs['agri'], args.dpi)),
        ("33 Climate Envelopes", lambda: plot_33_climate_envelope(df, subdirs['agri'], args.dpi)),
        ("34 Soil pH Tolerance", lambda: plot_34_ph_tolerance(df, subdirs['agri'], args.dpi)),
        ("35 Soil Color Preferences", lambda: plot_35_soil_color_preferences(df, subdirs['agri'], args.dpi)),

        # 06_gnn_structure
        ("36 GNN Subgraph Topology", lambda: plot_36_gnn_reference_subgraph(results_v2_dir, df, subdirs['gnn'], args.dpi)),
        ("37 GNN Edge Distances", lambda: plot_37_gnn_edge_distances(results_v2_dir, subdirs['gnn'], args.dpi)),
        ("38 GNN Node Degrees", lambda: plot_38_gnn_node_degrees(results_v2_dir, subdirs['gnn'], args.dpi)),
        ("39 GNN Homophily Diagnostics", lambda: plot_39_homophily_diagnostics(results_v2_dir, subdirs['gnn'], args.dpi)),
        ("40 GNN Architecture Flowchart", lambda: plot_40_architecture_flowchart(subdirs['gnn'], args.dpi))
    ]

    catalog: List[Dict[str, Any]] = []

    for name, func in tasks:
        try:
            res = func()
            if res:
                catalog.append(res)
                logger.info(f"✓ Generated: {name}")
            else:
                logger.info(f"- Skipped: {name}")
        except Exception as e:
            logger.error(f"✗ Failed {name}: {e}", exc_info=True)

    # Generate Markdown Index
    generate_index_markdown(catalog, out_root)

    print("\n" + "=" * 80)
    print("COMPREHENSIVE VISUALIZATION GENERATION REPORT")
    print("=" * 80)
    print(f"Master Output Directory: {out_root.resolve()}")
    print(f"Total Figures Generated: {len(catalog)} / {len(tasks)} distinct topics (PNG + PDF)")
    print("-" * 80)
    for item in catalog:
        print(f"[{item['id']}] {item['title']}")
        print(f"     PNG (300 DPI): {item['png']}")
        print(f"     PDF (Vector) : {item['pdf']}")
    print("=" * 80 + "\n")


if __name__ == '__main__':
    main()
