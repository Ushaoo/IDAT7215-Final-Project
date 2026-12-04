"""Render report figures from the archived grouped evaluation. No retraining is required."""

import argparse
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import dates, ticker
from matplotlib.text import Text
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


MODELS = {
    "vgg16": "VGG16",
    "mobilenet_v2": "MobileNetV2",
    "resnet50": "ResNet50",
    "mobilenet_v3_small": "MobileNetV3-Small",
}
ARMS = {
    "raw": "Raw mixed",
    "expanded": "Expanded + local",
    "global_pool": "Expanded + global",
    "balanced_global": "Global + balanced",
}
ARM_SHORT = [
    "Raw mixed",
    "Expanded\n+ local",
    "Expanded\n+ global",
    "Global\n+ balanced",
]
ARM_COLOR = ["#73849b", "#ae641f", "#087f80", "#4a56a6"]
MODEL_COLOR = ["#285b90", "#b25b24", "#087c73", "#684f8c"]
INK = "#172843"
FAINT = "#dee7ef"
N_IMAGES = 1557


def setup():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#a5b7c8",
            "axes.grid": False,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def title(fig, heading, subtitle):
    fig.suptitle(heading + "\n", x=0.02, ha="left", size=16, weight="bold")
    # An independent figure-level title line gives the plotting layout room to reserve both lines.
    subtitle_y = 0.98 - 22 / (72 * fig.get_figheight())
    fig.text(0.02, subtitle_y, subtitle, va="top", size=9, color="#465b73")


def export(fig, output, name):
    for label in fig.findobj(match=Text):
        assert not re.search(
            r"\b(codex|openai|chatgpt|ai reviewer)\b", label.get_text(), re.I
        )
    fig.savefig(output / f"{name}.png", dpi=230, metadata={"Software": "Matplotlib"})
    plt.close(fig)


def score_axes(ax, label="Macro-F1"):
    ax.set(ylim=(0, 1.08), yticks=np.arange(0, 1.01, 0.2), ylabel=label)
    ax.grid(axis="y", color=FAINT)


def grouped_bars(ax, names, series, colors, *, digits=3, maximum=1.08, label=None):
    positions = np.arange(len(names))
    width = 0.76 / len(series)
    for i, ((caption, values), color) in enumerate(zip(series.items(), colors)):
        bars = ax.bar(
            positions + (i - (len(series) - 1) / 2) * width,
            values,
            width * 0.93,
            label=caption,
            color=color,
        )
        ax.bar_label(
            bars, [f"{float(v):.{digits}f}" for v in values], padding=3, fontsize=8
        )
    ax.set(xticks=positions, xticklabels=names, ylim=(0, maximum), ylabel=label)
    ax.grid(axis="y", color=FAINT)


def figure_inputs(results, repository):
    manifest = pd.read_csv(results / "split.csv")
    summary = pd.read_csv(results / "summary.csv")
    metrics = []
    predictions = []
    for model in MODELS:
        metrics.append(pd.read_csv(results / model / "metrics.csv"))
        pred = (
            pd.read_csv(results / model / "out_of_fold.csv.gz")
            .query("seed == 42")
            .copy()
        )
        pred["model"] = model
        predictions.append(pred)
    metrics = pd.concat(metrics, ignore_index=True)
    predictions = pd.concat(predictions, ignore_index=True)
    assert len(manifest) == manifest.sha256.nunique() == 4845
    assert len(metrics) == 192 and len(predictions) == 16 * N_IMAGES
    for (model, arm), rows in predictions.groupby(["model", "arm"]):
        assert rows.path.is_unique and len(rows) == N_IMAGES
        aggregate = np.zeros((2, 2), dtype=int)
        for fold, pred in rows.groupby("fold"):
            expected = (
                manifest.loc[manifest[f"fold{fold}"] == "test"]
                .set_index("path")
                .label.sort_index()
            )
            pd.testing.assert_series_equal(
                expected, pred.set_index("path").label.sort_index()
            )
            observed_matrix = confusion_matrix(
                pred.label, pred.p_defect.gt(0.5), labels=[0, 1]
            )
            given = metrics.query(
                "model == @model and arm == @arm and seed == 42 and fold == @fold"
            ).iloc[0]
            np.testing.assert_array_equal(
                observed_matrix.ravel(),
                given[["tn", "fp", "fn", "tp"]].to_numpy(dtype=int),
            )
            aggregate += observed_matrix
        np.testing.assert_array_equal(aggregate.sum(axis=1), [798, 759])
    study = pd.read_csv(repository / "data/split.csv")
    assert len(study) == 271
    return manifest, summary, metrics, predictions, study


def datasets(out, manifest):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), layout="constrained")
    title(
        fig,
        "Images and held-out evaluation",
        "4,845 public image files. SMIS originals and derivatives appear only in training.",
    )
    categories = [
        ("SMIS original", "smis", 0),
        ("SMIS augmented", "smis", 1),
        ("Kaggle", "kaggle", 0),
    ]
    # Data preparation calls the university laboratory source "smis".
    totals = [
        manifest[
            (manifest.source == source) & (manifest.augmented == augmented)
        ].label.value_counts()
        for _, source, augmented in categories
    ]
    plots = axes[0]
    left = np.zeros(3)
    for j, (name, color) in enumerate(
        (("Normal", "#607899"), ("Defective", "#087f80"))
    ):
        values = [s[j] for s in totals]
        bars = plots.barh(
            [v[0] for v in categories], values, left=left, color=color, label=name
        )
        plots.bar_label(
            bars,
            [str(v) if v >= 350 else "" for v in values],
            label_type="center",
            color="white",
            fontsize=9,
        )
        left += values
    for i, n in enumerate(left):
        plots.text(n + 42, i, f"{int(n):,}", va="center")
    plots.invert_yaxis()
    plots.set(xlim=(0, 3550), xlabel="Image files", title="Source composition")
    plots.legend(loc="upper right", frameon=False)
    axis = axes[1]
    folds = [f"fold{i}" for i in range(4)]
    bottom = np.zeros(4)
    for name, color in (("train", "#617790"), ("val", "#087f80"), ("test", "#b16220")):
        heights = [int(manifest[fold].eq(name).sum()) for fold in folds]
        bars = axis.bar(
            range(4),
            heights,
            bottom=bottom,
            color=color,
            label={"train": "Train", "val": "Validation", "test": "Test"}[name],
        )
        axis.bar_label(
            bars,
            [str(v) for v in heights],
            label_type="center",
            color="white",
            fontsize=8,
        )
        bottom += heights
    axis.set(
        xticks=range(4),
        xticklabels=[f"Fold {i + 1}" for i in range(4)],
        ylabel="Image assignments in each fold",
        ylim=(0, 5600),
        title="Grouped protocol",
    )
    axis.legend(loc="upper center", ncol=3, frameon=False)
    export(fig, out, "01_dataset_and_splits")


def references_and_ablation(out, results, summary):
    ref = (
        pd.read_csv(results / "reference_summary.csv")
        .pivot(index="model", columns="scheme", values="macro_f1")
        .loc[list(MODELS)]
    )
    fig, ax = plt.subplots(figsize=(10, 5.4), layout="constrained")
    title(
        fig,
        "Random versus grouped evaluation",
        "Kaggle only · baseline head · split-dependent training size and test composition",
    )
    grouped_bars(
        ax,
        list(MODELS.values()),
        {"Random image split": ref.random, "Held-out families": ref.grouped},
        ["#687d98", "#087f80"],
        label="Mean Macro-F1",
    )
    ax.set_ylim(0, 1.17)
    ax.legend(loc="upper center", ncol=2, frameon=False)
    export(fig, out, "02_random_vs_grouped")

    fig, ax = plt.subplots(figsize=(11.3, 5.5), layout="constrained")
    title(
        fig,
        "Four-model ablation on the same held-out folds",
        "Mean of four folds and three training seeds · equal weight per fold",
    )
    pivot = summary.pivot(index="model", columns="arm", values="macro_f1").loc[
        list(MODELS)
    ]
    grouped_bars(
        ax,
        list(MODELS.values()),
        {ARMS[a]: pivot[a] for a in ARMS},
        ARM_COLOR,
        label="Mean Macro-F1",
    )
    ax.legend(loc="upper right", ncol=2, frameon=False)
    export(fig, out, "03_pooling_ablation")


def folds_and_seeds(out, metrics):
    groups = [
        "bed_not_stick / scratch",
        "leg_broken / scratch_2",
        "no_bottom / scratch_3",
        "no_support / scratch_4",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    title(
        fig,
        "Where each model fails or succeeds",
        "Held-out family pairs · Macro-F1 averaged over seeds 42, 43 and 44",
    )
    for ax, (model, name) in zip(axes.ravel(), MODELS.items()):
        mat = (
            metrics[metrics.model == model]
            .pivot_table(index="fold", columns="arm", values="macro_f1")
            .reindex(index=range(4), columns=list(ARMS))
            .to_numpy()
        )
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
        for i, row in enumerate(mat):
            for j, value in enumerate(row):
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="white" if value > 0.65 else INK,
                )
        ax.set(
            xticks=range(4),
            xticklabels=ARM_SHORT,
            yticks=range(4),
            yticklabels=groups,
            title=name,
        )
    fig.colorbar(im, ax=axes, shrink=0.78, label="Macro-F1")
    export(fig, out, "04_macro_f1_by_fold")

    means = metrics.groupby(["model", "arm", "seed"]).macro_f1.mean()
    fig, axes = plt.subplots(
        2, 2, figsize=(10.8, 7.5), layout="constrained", sharey=True
    )
    title(
        fig,
        "Sensitivity to training seed",
        "Each dot is one seed averaged over four folds. Horizontal marks are three-seed means.",
    )
    for ax, (model, name) in zip(axes.ravel(), MODELS.items()):
        for i, (arm, color) in enumerate(zip(ARMS, ARM_COLOR)):
            vals = means.loc[(model, arm)].to_numpy()
            ax.scatter(
                i + np.array([-0.12, 0, 0.12]), vals, color=color, s=45, zorder=3
            )
            ax.hlines(vals.mean(), i - 0.25, i + 0.25, color=color, lw=2.5)
        ax.set(xticks=range(4), xticklabels=ARM_SHORT, title=name)
        score_axes(ax)
    export(fig, out, "05_seed_sensitivity")


def confusion_figures(out, predictions):
    for model, name in MODELS.items():
        fig, axes = plt.subplots(2, 2, figsize=(8.2, 8.3), layout="constrained")
        title(
            fig,
            f"{name} · confusion matrices",
            "Seed 42 · one out-of-fold result per image · 1,557 images in each matrix",
        )
        for ax, (arm, caption) in zip(axes.ravel(), ARMS.items()):
            sample = predictions.query("model == @model and arm == @arm")
            counts = confusion_matrix(
                sample.label, sample.p_defect.gt(0.5), labels=[0, 1]
            )
            rate = counts / counts.sum(axis=1, keepdims=True)
            im = ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
            for row in range(2):
                for col in range(2):
                    ax.text(
                        col,
                        row,
                        f"{counts[row, col]:,}\n{rate[row, col]:.1%}",
                        fontsize=12,
                        ha="center",
                        va="center",
                        color="white" if rate[row, col] > 0.58 else INK,
                    )
            ax.set(
                title=caption,
                xlabel="Predicted label",
                ylabel="Actual label",
                xticks=range(2),
                xticklabels=["Normal", "Defective"],
                yticks=range(2),
                yticklabels=["Normal", "Defective"],
            )
            for spine in ax.spines.values():
                spine.set_visible(False)
        fig.colorbar(im, ax=axes, shrink=0.76, label="Share of actual class")
        export(fig, out, f"06_confusion_{model}")


def tradeoffs_and_curves(out, summary, predictions):
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), layout="constrained", sharey=True)
    title(
        fig,
        "Error rates and accuracy on held-out groups",
        "Each bar averages four test folds and three training seeds.",
    )
    formatter = ticker.PercentFormatter(xmax=1)
    for ax, metric, heading in zip(
        axes,
        ["recall", "fpr", "accuracy"],
        ["Defective images detected", "Normal images flagged", "Accuracy"],
    ):
        pivot = summary.pivot(index="model", columns="arm", values=metric).reindex(
            list(MODELS)
        )
        pos = np.arange(len(MODELS))
        for i, (arm, color) in enumerate(zip(ARMS, ARM_COLOR)):
            ax.barh(
                pos + (i - 1.5) * 0.18, pivot[arm], 0.16, label=ARMS[arm], color=color
            )
        ax.set(
            yticks=pos, yticklabels=list(MODELS.values()), title=heading, xlim=(0, 1)
        )
        ax.xaxis.set_major_formatter(formatter)
        ax.grid(axis="x", color=FAINT)
    axes[0].invert_yaxis()
    axes[0].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    export(fig, out, "07_classification_tradeoffs")

    curve_points = []
    for (model, arm), rows in predictions.groupby(["model", "arm"]):
        tn, fp, fn, tp = confusion_matrix(
            rows.label, rows.p_defect.gt(0.5), labels=[0, 1]
        ).ravel()
        curve_points.append(
            dict(
                model=model,
                arm=arm,
                seed=42,
                n=len(rows),
                tn=tn,
                fp=fp,
                fn=fn,
                tp=tp,
                roc_auc=roc_auc_score(rows.label, rows.p_defect),
                average_precision=average_precision_score(rows.label, rows.p_defect),
            )
        )
    pd.DataFrame(curve_points).to_csv(out / "figure_values_seed42.csv", index=False)

    for kind in ("roc", "precision_recall"):
        fig, axes = plt.subplots(2, 2, figsize=(10.3, 8.5), layout="constrained")
        heading = (
            "ROC curves across classification thresholds"
            if kind == "roc"
            else "Precision–recall curves across classification thresholds"
        )
        title(
            fig,
            heading,
            "Seed 42 · pooled out-of-fold scores · all four arms per model",
        )
        for ax, (model, name) in zip(axes.ravel(), MODELS.items()):
            for arm, color in zip(ARMS, ARM_COLOR):
                x = predictions.query("model == @model and arm == @arm")
                y, p = x.label, x.p_defect
                if kind == "roc":
                    xx, yy, _ = roc_curve(y, p)
                    score = f"AUC {roc_auc_score(y, p):.3f}"
                else:
                    yy, xx, _ = precision_recall_curve(y, p)
                    score = f"AP {average_precision_score(y, p):.3f}"
                ax.plot(xx, yy, color=color, lw=1.7, label=f"{ARMS[arm]} · {score}")
            if kind == "roc":
                ax.plot([0, 1], [0, 1], color="#9ca9b8", linestyle="--", lw=1)
            else:
                ax.axhline(759 / N_IMAGES, color="#9ca9b8", linestyle="--", lw=1)
            ax.set(
                xlim=(0, 1),
                ylim=(0, 1.025),
                title=name,
                xlabel="False-positive rate" if kind == "roc" else "Recall",
                ylabel="True-positive rate" if kind == "roc" else "Precision",
            )
            ax.legend(
                frameon=True,
                loc="lower right" if kind == "roc" else "lower left",
                fontsize=7,
            )
            ax.grid(color=FAINT, alpha=0.7)
        export(fig, out, f"08_{kind}")


def stress_and_efficiency(out, results):
    stress = pd.read_csv(results / "stress_summary.csv")
    order = [
        ("clean", 0),
        ("gaussian_noise", 0.2),
        ("motion_blur", 13),
        ("brightness", 0.6),
        ("brightness", 1.4),
    ]
    condition_labels = [
        "Clean",
        "Noise\nσ=.20",
        "Blur\nk=13",
        "Light\n×.6",
        "Light\n×1.4",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.9), layout="constrained", sharey=True)
    title(
        fig,
        "Robustness to test-image changes",
        "Seed 42 · Macro-F1 averaged over the four held-out folds · four training arms",
    )
    for ax, (model, name) in zip(axes.ravel(), MODELS.items()):
        selected = stress.query("model == @model").set_index(
            ["arm", "condition", "level"]
        )
        for (arm, caption), color, mark in zip(
            ARMS.items(), ARM_COLOR, ("o", "s", "^", "D")
        ):
            vals = [
                selected.loc[(arm, condition, level), "macro_f1"]
                for condition, level in order
            ]
            ax.plot(range(5), vals, marker=mark, color=color, lw=1.8, label=caption)
        ax.set(xticks=range(5), xticklabels=condition_labels, title=name)
        score_axes(ax)
    axes[0, 0].legend(loc="upper right", frameon=False, fontsize=8)
    export(fig, out, "09_robustness_by_model")

    eff = pd.read_csv(results / "efficiency.csv").set_index("model").loc[list(MODELS)]
    fig, axes = plt.subplots(
        1, 2, figsize=(12.0, 5.0), layout="constrained", sharey=True
    )
    title(
        fig,
        "Model size and measured CPU latency",
        "Mac CPU · 4 threads · FP32 · batch size 1 · prepared-input forward pass",
    )
    yy = np.arange(4)
    bars = axes[0].barh(yy, eff.parameters / 1e6, color=MODEL_COLOR)
    axes[0].bar_label(bars, fmt="%.2f M", padding=4)
    axes[0].set(
        yticks=yy,
        yticklabels=list(MODELS.values()),
        xlabel="Parameters (millions)",
        xlim=(0, 29),
    )
    med = eff.median_ms.to_numpy()
    axes[1].barh(yy, med, color=MODEL_COLOR, alpha=0.94)
    axes[1].errorbar(
        eff.p95_ms,
        yy,
        fmt="|",
        markersize=15,
        markeredgewidth=2,
        color=INK,
        label="P95",
    )
    for y, value, p95 in zip(yy, med, eff.p95_ms):
        axes[1].text(p95 + 0.9, y, f"{value:.1f} / {p95:.1f}", va="center", fontsize=8)
    axes[1].set(xlabel="Latency (ms) · median / P95", xlim=(0, max(eff.p95_ms) * 1.27))
    axes[1].legend(frameon=False, loc="upper right")
    axes[0].invert_yaxis()
    for ax in axes:
        ax.grid(axis="x", color=FAINT)
    export(fig, out, "10_cpu_efficiency")


def localization(out, results):
    data = pd.read_csv(results / "codex_localization_summary.csv")
    primary = (
        data.query("overlap_threshold == 0.5").set_index("model").loc[list(MODELS)]
    )
    assert primary.assessable.eq(13).all() and primary.unsure.eq(7).all()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), layout="constrained")
    title(
        fig,
        "Grad-CAM overlap with visible defects",
        "Paired visual assessment · 13 assessable images out of 20 · 7 unresolved",
    )
    x = np.arange(4)
    for offset, field, name, color in [
        (-0.17, "control_yes", "Local pooling", ARM_COLOR[1]),
        (0.17, "global_yes", "Global pooling", ARM_COLOR[2]),
    ]:
        values = primary[field]
        bars = axes[0].bar(x + offset, values, 0.32, label=name, color=color)
        axes[0].bar_label(bars, [f"{v}/13" for v in values], padding=3, fontsize=9)
    axes[0].set(
        xticks=x,
        xticklabels=list(MODELS.values()),
        ylim=(0, 14),
        title="50% hotspot overlap threshold",
        ylabel="Images meeting the rule",
    )
    axes[0].tick_params(axis="x", rotation=18)
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].grid(axis="y", color=FAINT)
    for (arch, name), color in zip(MODELS.items(), MODEL_COLOR):
        part = data.query("model == @arch").sort_values("overlap_threshold")
        axes[1].plot(
            part.overlap_threshold * 100,
            part.global_yes - part.control_yes,
            marker="o",
            lw=1.8,
            label=name,
            color=color,
        )
    axes[1].axhline(0, color="#bdcada", lw=1)
    axes[1].set(
        title="Sensitivity to the overlap threshold",
        xticks=[40, 50, 60],
        ylim=(-1, 9),
        xlabel="Required hotspot overlap (%)",
        ylabel="Extra qualifying images with global pooling",
    )
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", color=FAINT)
    export(fig, out, "11_localization_overlap")


def audit_figures(out, evidence, study):
    headers = pd.read_json(evidence / "camera_headers.json")
    original = study.merge(headers[["path", "time"]], on="path", validate="one_to_one")
    assert len(original) == 271
    times = pd.to_datetime(original.time, format="%Y:%m:%d %H:%M:%S")
    fig, ax = plt.subplots(figsize=(11, 3.8), layout="constrained")
    title(
        fig,
        "Original lab images by acquisition time",
        "271 original images · EXIF camera clock on 6 October 2021",
    )
    for role, color, mark in zip(
        ("train", "val", "test"), ("#6d859e", "#087f80", "#b16220"), ("|", "x", "o")
    ):
        mask = original.split.eq(role)
        ax.scatter(
            times[mask],
            original.loc[mask, "label"]
            + {"train": -0.15, "val": 0, "test": 0.15}[role],
            s=37,
            color=color,
            marker=mark,
            label={"train": "Train", "val": "Validation", "test": "Test"}[role],
        )
    ax.xaxis.set_major_formatter(dates.DateFormatter("%H:%M"))
    ax.set(
        ylim=(-0.4, 1.7),
        yticks=[0, 1],
        yticklabels=["Normal", "Defective"],
        xlabel="EXIF time (camera clock)",
    )
    ax.legend(loc="upper center", ncol=3, frameon=False)
    ax.grid(axis="x", color=FAINT)
    export(fig, out, "12_original_split_capture_timeline")

    ext = pd.read_csv(evidence / "external_predictions.csv")
    assert len(ext) == N_IMAGES
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 5.4), layout="constrained")
    title(
        fig,
        "Original lab models on external images",
        "Existing checkpoints applied directly to all 1,557 Kaggle images",
    )
    for ax, arch in zip(axes, ("resnet50", "mobilenet_v3_small")):
        counts = confusion_matrix(ext.label, ext[arch].gt(0.5), labels=[0, 1])
        rate = counts / counts.sum(axis=1, keepdims=True)
        im = ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
        for row in range(2):
            for col in range(2):
                ax.text(
                    col,
                    row,
                    f"{counts[row, col]:,}\n{rate[row, col]:.1%}",
                    ha="center",
                    va="center",
                    color="white" if rate[row, col] > 0.58 else INK,
                )
        ax.set(
            title=MODELS[arch],
            xlabel="Predicted label",
            ylabel="Actual label",
            xticks=range(2),
            xticklabels=["Normal", "Defective"],
            yticks=range(2),
            yticklabels=["Normal", "Defective"],
        )
    fig.colorbar(im, ax=axes, shrink=0.7, label="Share of actual class")
    export(fig, out, "13_original_models_external_test")

    pilot = pd.read_csv(evidence / "mobile_pilot_results.csv")
    by_fold = pilot.pivot_table(
        index="fold", columns="mode", values="macro_f1"
    ).sort_index()
    fig, ax = plt.subplots(figsize=(10.4, 5.4), layout="constrained")
    title(
        fig,
        "MobileNetV3-Small training-data pilot",
        "Kaggle-only adaptation · four held-out folds · each displayed value averages three seeds",
    )
    grouped_bars(
        ax,
        [f"Fold {int(i) + 1}" for i in by_fold.index],
        {
            "Original lab head": by_fold.old,
            "188 training images": by_fold.small,
            "755–802 training images": by_fold.full,
        },
        ["#73849b", "#087f80", "#4a56a6"],
        label="Macro-F1",
        maximum=1.22,
    )
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=9)
    export(fig, out, "14_external_training_pilot")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    grouped = Path(__file__).resolve().parent
    output = args.output or grouped / "report" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    results = grouped / "results"
    setup()
    manifest, summary, metrics, predictions, original = figure_inputs(
        results, grouped.parent
    )
    datasets(output, manifest)
    references_and_ablation(output, results, summary)
    folds_and_seeds(output, metrics)
    confusion_figures(output, predictions)
    tradeoffs_and_curves(output, summary, predictions)
    stress_and_efficiency(output, results)
    localization(output, results)
    audit_figures(output, grouped / "report" / "evidence", original)
    for model in MODELS:
        shutil.copyfile(
            results / model / "gradcam.png", output / f"15_gradcam_{model}.png"
        )
    print(f"Report figures written to {output}")


if __name__ == "__main__":
    main()
