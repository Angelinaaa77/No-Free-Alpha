"""All project figures. Each function saves a png to outputs/ and returns the figure."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from data import OUTPUTS, TARGET
from eda import DAYS_PLACEHOLDER, default_rate_by

REPAID, DEFAULT = "#4C72B0", "#C44E52"


def set_style():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight"})


def _save(fig, name):
    OUTPUTS.mkdir(exist_ok=True)
    fig.savefig(OUTPUTS / name)
    return fig


def plot_target_distribution(df):
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Repaid (0)", "Default (1)"], counts.values, color=[REPAID, DEFAULT])
    for bar, n in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, n, f"{n:,}\n({n / counts.sum():.1%})", ha="center", va="bottom")
    ax.set_ylabel("Applications")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_title("Target distribution (dev set)")
    return _save(fig, "target_distribution.png")


def plot_missing(summary, top=25):
    """Top-N missing columns. AVG/MODE/MEDI versions of a housing stat share one bar (same missing rows)."""
    s = summary.assign(group=summary["column"].str.replace(r"_(AVG|MODE|MEDI)$", "_*", regex=True))
    s = s.drop_duplicates("group").head(top).iloc[::-1]
    higher = s["default_rate_missing"] > s["default_rate_present"]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(s["group"], s["missing_pct"], color=np.where(higher, DEFAULT, REPAID))
    ax.set_xlabel("Missing (%)")
    ax.set_xlim(0, 100)
    ax.set_title(f"Top {top} missing columns (_* = AVG/MODE/MEDI triplet)")
    ax.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=DEFAULT), plt.Rectangle((0, 0), 1, 1, color=REPAID)],
        labels=["missing rows default more", "missing rows default less"],
        loc="lower right",
    )
    return _save(fig, "missing_values.png")


def plot_correlation(df, cols):
    """Spearman correlation: rank-based, so the extreme income and placeholder values do not dominate."""
    data = df[cols].copy()
    if "DAYS_EMPLOYED" in data:
        data["DAYS_EMPLOYED"] = data["DAYS_EMPLOYED"].replace(DAYS_PLACEHOLDER, np.nan)
    corr = data.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool), k=1), cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 8}, ax=ax, cbar_kws={"shrink": 0.7})
    ax.set_title("Spearman correlation: target and selected variables")
    return _save(fig, "correlation_heatmap.png")


def plot_key_distributions(df):
    """Density of the strongest numeric signals, split by target."""
    data = df.assign(AGE_YEARS=-df["DAYS_BIRTH"] / 365.25)
    cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "AGE_YEARS"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, col in zip(axes.flat, cols):
        for label, color, name in [(0, REPAID, "Repaid"), (1, DEFAULT, "Default")]:
            sns.kdeplot(data.loc[data[TARGET] == label, col].dropna(), ax=ax, color=color, label=name,
                        fill=True, alpha=0.25, common_norm=False)
        ax.set_title(col)
        ax.set_xlabel("")
    axes[0, 0].legend()
    fig.suptitle("Distributions by target (each curve integrates to 1)")
    fig.tight_layout()
    return _save(fig, "key_distributions.png")


def plot_default_rates(df):
    """Default rate across age bands, EXT_SOURCE_3 quintiles, and education."""
    base = df[TARGET].mean()
    data = df.assign(AGE_YEARS=-df["DAYS_BIRTH"] / 365.25)
    panels = [
        ("Age (years)", default_rate_by(data, "AGE_YEARS", bins=[20, 30, 40, 50, 60, 70])),
        ("EXT_SOURCE_3 quintile", default_rate_by(data, "EXT_SOURCE_3", q=5)),
        ("Education", default_rate_by(data, "NAME_EDUCATION_TYPE").sort_values("default_rate")),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (title, t) in zip(axes, panels):
        labels = [str(i) for i in t.index]
        if title.startswith("EXT"):
            labels = [f"Q{i + 1}" for i in range(len(t))]
        ax.bar(labels, 100 * t["default_rate"], color=REPAID)
        ax.axhline(100 * base, color=DEFAULT, ls="--", lw=1, label=f"overall {base:.1%}")
        ax.set_title(title)
        ax.set_ylabel("Default rate (%)")
        ax.tick_params(axis="x", rotation=30)
        for lbl in ax.get_xticklabels():
            lbl.set_horizontalalignment("right")
    axes[0].legend()
    fig.tight_layout()
    return _save(fig, "default_rate_by_group.png")


def plot_univariate_auc(uni, top=20, id_col="SK_ID_CURR"):
    """Top-N single-feature CV AUCs, with the ID column added as a no-signal reference."""
    s = pd.concat([uni.head(top), uni[uni["feature"] == id_col]]).drop_duplicates("feature").iloc[::-1]
    colors = np.where(s["feature"] == id_col, "grey", REPAID)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(s["feature"], s["auc"], color=colors)
    ax.axvline(0.5, color="black", lw=1, ls=":", label="random (0.5)")
    ax.set_xlim(0.45, max(0.75, s["auc"].max() + 0.02))
    ax.set_xlabel("5-fold CV AUC using this feature alone")
    ax.set_title(f"Single-feature AUC: top {top} (grey = ID, should be ~0.5)")
    ax.legend(loc="lower right")
    return _save(fig, "univariate_auc.png")


def plot_adversarial(importance, auc, dev, test, top=10):
    """Left: which features tell dev and test apart. Right: the clearest example, contract type mix."""
    imp = importance.head(top).iloc[::-1]
    mix = pd.concat({"dev": dev["NAME_CONTRACT_TYPE"].value_counts(normalize=True),
                     "test": test["NAME_CONTRACT_TYPE"].value_counts(normalize=True)}, axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.4, 1]})
    axes[0].barh(imp.index, 100 * imp.values, color=DEFAULT)
    axes[0].set_xlabel("Share of total gain (%)")
    axes[0].set_title(f"Dev vs test classifier: AUC {auc:.2f} (0.5 = no shift)")
    (100 * mix).T.plot.bar(stacked=True, ax=axes[1], color=[REPAID, DEFAULT], rot=0)
    axes[1].set_ylabel("Share of loans (%)")
    axes[1].set_title("Contract type mix")
    for i, col in enumerate(mix.columns):
        axes[1].text(i, 100, f"revolving {100 * mix.loc['Revolving loans', col]:.1f}%", ha="center", va="bottom")
    axes[1].set_ylim(0, 110)
    axes[1].legend(loc="lower center")
    fig.tight_layout()
    return _save(fig, "adversarial_shift.png")


def plot_cv_results(summary, filename, title="5-fold CV AUC"):
    """Mean CV AUC per model (bar) with each fold as a dot, so fold-to-fold spread is visible."""
    s = summary.sort_values("cv_auc_mean")
    fold_cols = [c for c in s.columns if c.startswith("fold_")]
    fig, ax = plt.subplots(figsize=(8, 0.9 * len(s) + 1.5))
    y = np.arange(len(s))
    ax.barh(y, s["cv_auc_mean"], color=REPAID, alpha=0.8)
    for i, (_, row) in enumerate(s.iterrows()):
        ax.scatter(row[fold_cols].astype(float), [i] * len(fold_cols), color="black", s=14, zorder=3)
        ax.text(row[fold_cols].astype(float).max() + 0.002, i, f"{row['cv_auc_mean']:.4f} ± {row['cv_auc_std']:.4f}",
                va="center")
    ax.set_yticks(y, s["model"])
    lo = s[fold_cols].min().min()
    ax.set_xlim(lo - 0.02, s[fold_cols].max().max() + 0.03)
    ax.set_xlabel("AUC (bar = mean, dots = individual folds)")
    ax.set_title(title)
    return _save(fig, filename)


def plot_feature_steps(steps, filename="feature_steps_cv_auc.png"):
    """Cumulative CV AUC as feature blocks are added in order (top to bottom), folds as dots."""
    fold_cols = [c for c in steps.columns if c.startswith("fold_")]
    fig, ax = plt.subplots(figsize=(9, 0.7 * len(steps) + 1.5))
    y = np.arange(len(steps))[::-1]
    ax.plot(steps["cv_auc_mean"], y, color=REPAID, marker="o", zorder=2)
    for yi, (_, row) in zip(y, steps.iterrows()):
        folds = row[fold_cols].astype(float)
        ax.scatter(folds, [yi] * len(folds), color="black", s=12, zorder=3)
        gain = "" if np.isnan(row["gain"]) else f"  ({row['gain']:+.4f})"
        ax.text(folds.max() + 0.002, yi, f"{row['cv_auc_mean']:.4f}{gain}   {int(row['n_features'])} features",
                va="center")
    ax.set_yticks(y, steps["model"])
    ax.set_xlim(steps[fold_cols].min().min() - 0.01, steps[fold_cols].max().max() + 0.035)
    ax.set_xlabel("5-fold CV AUC (line = mean, dots = folds, bracket = gain over the row above)")
    ax.set_title("Adding feature blocks one at a time (fixed LightGBM)")
    return _save(fig, filename)


def plot_optuna_history(trials, filename="optuna_history.png"):
    """CV AUC of each finished trial and the best-so-far line; pruned trials marked on the axis."""
    done = trials[trials["state"] == "COMPLETE"]
    pruned = trials[trials["state"] == "PRUNED"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.scatter(done["number"], done["value"], color=REPAID, s=22, label="finished trial (5-fold CV AUC)")
    ax.plot(done["number"], done["value"].cummax(), color=DEFAULT, label="best so far")
    lo = done["value"].min()
    ax.scatter(pruned["number"], [lo - 0.0015] * len(pruned), marker="x", color="grey", s=18,
               label=f"pruned early ({len(pruned)})")
    ax.set_xlabel("trial")
    ax.set_ylabel("CV AUC")
    ax.set_title("Optuna search for LightGBM")
    ax.legend(loc="lower right")
    return _save(fig, filename)


def plot_roc_pr(y, preds, filename="roc_pr_curves.png"):
    """ROC and precision-recall curves for several models on the same rows."""
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        a1.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, p):.4f})")
        prec, rec, _ = precision_recall_curve(y, p)
        a2.plot(rec, prec, label=f"{name} (AP {average_precision_score(y, p):.3f})")
    a1.plot([0, 1], [0, 1], color="grey", ls="--", lw=1, label="random")
    a2.axhline(np.mean(y), color="grey", ls="--", lw=1, label=f"random ({np.mean(y):.3f})")
    a1.set(xlabel="False positive rate (repaid loans flagged)", ylabel="True positive rate (defaults caught)",
           title="ROC curve (holdout)")
    a2.set(xlabel="Recall (share of defaults caught)", ylabel="Precision (flagged who default)",
           title="Precision-recall curve (holdout)")
    a1.legend(loc="lower right")
    a2.legend(loc="upper right")
    return _save(fig, filename)


def plot_threshold(table, chosen, filename="threshold_tradeoff.png"):
    """Precision, recall and share flagged as the cut-off moves; chosen cut-offs marked."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(table["threshold"], table["recall"], label="recall (defaults caught)", color=DEFAULT)
    ax.plot(table["threshold"], table["precision"], label="precision (flagged who default)", color=REPAID)
    ax.plot(table["threshold"], table["flagged_share"], label="share of applicants flagged", color="grey")
    for k, (name, t) in enumerate(sorted(chosen.items(), key=lambda kv: kv[1])):
        ax.axvline(t, ls="--", lw=1, color="black")
        ax.text(t, 1.02 + 0.07 * (k % 2), f"{name} ({t:.3f})", ha="center", va="bottom", fontsize=9)
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("probability cut-off (log scale)")
    ax.set_title("Cut-off trade-off on dev out-of-fold predictions", pad=48)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)
    return _save(fig, filename)


def plot_confusion(m, title, filename="confusion_matrix.png"):
    """Confusion matrix with counts and row shares (row = true outcome)."""
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]]).astype(int)
    share = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({share[i, j]:.1%} of row)", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else "black")
    ax.set_xticks([0, 1], ["predicted repaid", "predicted default"])
    ax.set_yticks([0, 1], ["repaid", "defaulted"])
    ax.grid(False)
    ax.set_title(title)
    return _save(fig, filename)


def plot_importance(importance, feature_block, block_share, top=25, filename="feature_importance.png"):
    """Top features by gain, coloured by source table, plus each table's share of total gain."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 8), gridspec_kw={"width_ratios": [2, 1], "wspace": 0.55})
    top_imp = (importance / importance.sum()).head(top)[::-1]
    colors = dict(zip(block_share.index, sns.color_palette("tab10", len(block_share))))
    a1.barh(top_imp.index, top_imp.to_numpy(), color=[colors[feature_block[f]] for f in top_imp.index])
    a1.set_xlabel("share of total gain")
    a1.set_title(f"Top {top} features (LightGBM gain)")
    a2.barh(block_share.index[::-1], block_share.to_numpy()[::-1], color=[colors[b] for b in block_share.index[::-1]])
    a2.set_xlabel("share of total gain")
    a2.set_title("Gain by source table")
    return _save(fig, filename)


def plot_calibration(y, preds, filename="imbalance_calibration.png"):
    """Reliability curve: mean predicted probability vs observed default rate in 20 equal-size bins.
    A calibrated model sits on the diagonal."""
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for name, p in preds.items():
        bins = pd.qcut(p, 20, duplicates="drop")
        cal = pd.DataFrame({"p": p, "y": np.asarray(y)}).groupby(bins, observed=True).mean()
        ax.plot(cal.p, cal.y, marker="o", ms=4, label=name)
    lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="perfect calibration")
    ax.set_xlabel("mean predicted probability (bin)")
    ax.set_ylabel("observed default rate (bin)")
    ax.set_title("Calibration on dev out-of-fold predictions")
    ax.legend(fontsize=9)
    return _save(fig, filename)
