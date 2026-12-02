"""结果可视化：混淆矩阵、ROC/PR 曲线、回归诊断与相关性热力图。

所有图表都在内存中生成，以 data URI 返回，不写入磁盘。
"""

from __future__ import annotations

import base64
import io
from typing import Any

import matplotlib

# 必须在 pyplot 之前指定无界面后端，否则服务器环境可能弹窗或报错
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_curve,
)

# 中文字体优先级；找不到时 matplotlib 会回退到 DejaVu Sans
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"

MAX_CORR_COLUMNS = 12
MAX_CORR_ROWS = 5000


def _fig_to_uri(fig) -> str:
    """把 matplotlib 图像编码成 data URI。"""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", facecolor="white", dpi=130)
    plt.close(fig)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def correlation_heatmap_png(
    df: pd.DataFrame,
    max_columns: int = MAX_CORR_COLUMNS,
    max_rows: int = MAX_CORR_ROWS,
) -> str | None:
    """数值列相关性热力图，最多 12 列；过多行时抽样。"""
    numeric = df.select_dtypes(include=[np.number])
    numeric = numeric.loc[:, numeric.notna().any(axis=0)]
    if numeric.shape[1] < 2:
        return None

    # 优先展示方差较大的列，避免全部是常量列
    if numeric.shape[1] > max_columns:
        variances = numeric.var(numeric_only=True).sort_values(ascending=False)
        numeric = numeric[list(variances.index[:max_columns])]

    if len(numeric) > max_rows:
        numeric = numeric.sample(max_rows, random_state=42)

    corr = numeric.corr(numeric_only=True)
    if corr.empty:
        return None
    labels = [str(column) for column in corr.columns]
    values = corr.to_numpy(dtype=float)

    side = max(4.2, 0.62 * len(labels) + 2.0)
    fig, ax = plt.subplots(figsize=(side, side * 0.84))
    image = ax.imshow(values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_title("数值特征相关性热力图", fontsize=12, fontweight="bold")

    if len(labels) <= 8:
        for row in range(len(labels)):
            for col in range(len(labels)):
                value = values[row, col]
                if np.isnan(value):
                    continue
                color = "white" if abs(value) > 0.55 else "#1f2937"
                ax.text(
                    col,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=color,
                )

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return _fig_to_uri(fig)


def confusion_matrix_png(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> str:
    """混淆矩阵热力图，格子里同时标注数量与行归一化百分比。"""
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix, dtype=float),
        where=row_totals != 0,
    ) * 100

    size = max(4.6, 0.7 * len(labels) + 2.6)
    fig, ax = plt.subplots(figsize=(size, size * 0.82))
    ax.imshow(normalized, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    ax.set_title("混淆矩阵（折外预测）", fontsize=12, fontweight="bold")

    for row in range(len(labels)):
        for col in range(len(labels)):
            count = int(matrix[row, col])
            pct = normalized[row, col]
            color = "white" if pct > 55 else "#111827"
            ax.text(
                col,
                row,
                f"{count}\n{pct:.1f}%",
                ha="center",
                va="center",
                fontsize=9,
                color=color,
            )
    fig.tight_layout()
    return _fig_to_uri(fig)


def _binary_roc_pr(y_true: np.ndarray, proba: np.ndarray, labels: list[str]) -> dict[str, Any]:
    positive = proba[:, 1]
    target = (y_true == 1).astype(int)
    fpr, tpr, _ = roc_curve(target, positive)
    roc_auc = float(auc(fpr, tpr))

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot(fpr, tpr, color="#4338ca", lw=2, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], color="#9ca3af", ls="--", lw=1)
    ax.set_xlabel("假阳性率 FPR")
    ax.set_ylabel("真阳性率 TPR")
    ax.set_title(f"ROC 曲线（正类：{labels[1]}）", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    roc_uri = _fig_to_uri(fig)

    precision, recall, _ = precision_recall_curve(target, positive)
    ap = float(average_precision_score(target, positive))
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot(recall, precision, color="#0f766e", lw=2, label=f"AP = {ap:.4f}")
    ax.set_xlabel("召回率 Recall")
    ax.set_ylabel("精确率 Precision")
    ax.set_title(f"PR 曲线（正类：{labels[1]}）", fontsize=11, fontweight="bold")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    pr_uri = _fig_to_uri(fig)

    return {
        "roc_image": roc_uri,
        "roc_note": f"正类为「{labels[1]}」，AUC = {roc_auc:.4f}",
        "roc_auc": round(roc_auc, 4),
        "pr_image": pr_uri,
        "pr_note": f"正类为「{labels[1]}」，平均精度 AP = {ap:.4f}",
        "pr_ap": round(ap, 4),
    }


def _macro_curves(y_true: np.ndarray, proba: np.ndarray, labels: list[str]) -> dict[str, Any]:
    """多分类宏平均 ROC / PR（一对多，按类别平均）。"""
    n_classes = len(labels)
    all_fpr = np.unique(
        np.concatenate(
            [roc_curve((y_true == index).astype(int), proba[:, index])[0] for index in range(n_classes)]
        )
    )
    mean_tpr = np.zeros_like(all_fpr)
    aucs = []
    for index in range(n_classes):
        fpr, tpr, _ = roc_curve((y_true == index).astype(int), proba[:, index])
        aucs.append(float(auc(fpr, tpr)))
        mean_tpr += np.interp(all_fpr, fpr, tpr)
    mean_tpr /= n_classes
    macro_auc = float(np.mean(aucs))

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot(all_fpr, mean_tpr, color="#4338ca", lw=2, label=f"macro AUC = {macro_auc:.4f}")
    ax.plot([0, 1], [0, 1], color="#9ca3af", ls="--", lw=1)
    ax.set_xlabel("假阳性率 FPR")
    ax.set_ylabel("真阳性率 TPR")
    ax.set_title("宏平均 ROC 曲线（一对多）", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    roc_uri = _fig_to_uri(fig)

    recall_grid = np.linspace(0, 1, 200)
    mean_precision = np.zeros_like(recall_grid)
    aps = []
    for index in range(n_classes):
        precision, recall, _ = precision_recall_curve(
            (y_true == index).astype(int), proba[:, index]
        )
        aps.append(float(average_precision_score((y_true == index).astype(int), proba[:, index])))
        # 插值时按召回率升序，保证曲线单调可读
        mean_precision += np.interp(recall_grid, recall[::-1], precision[::-1])
    mean_precision /= n_classes
    macro_ap = float(np.mean(aps))

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot(recall_grid, mean_precision, color="#0f766e", lw=2, label=f"macro AP = {macro_ap:.4f}")
    ax.set_xlabel("召回率 Recall")
    ax.set_ylabel("精确率 Precision")
    ax.set_title("宏平均 PR 曲线（一对多）", fontsize=11, fontweight="bold")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    pr_uri = _fig_to_uri(fig)

    return {
        "roc_image": roc_uri,
        "roc_note": f"{n_classes} 类宏平均（一对多），macro AUC = {macro_auc:.4f}",
        "roc_auc": round(macro_auc, 4),
        "pr_image": pr_uri,
        "pr_note": f"{n_classes} 类宏平均（一对多），macro AP = {macro_ap:.4f}",
        "pr_ap": round(macro_ap, 4),
    }


def _classification_visuals(run: dict[str, Any]) -> dict[str, Any]:
    y_true = np.asarray(run["oof_true"]).astype(int)
    classes = [str(item) for item in run.get("classes") or []]
    proba = run.get("oof_proba")
    if proba is not None:
        proba = np.asarray(proba, dtype=float)
        y_pred = proba.argmax(axis=1)
    else:
        y_pred = np.asarray(run["oof_pred"]).astype(int)

    if not classes:
        classes = [str(index) for index in range(int(y_true.max()) + 1)]
    labels = [str(item) for item in classes]

    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix, dtype=float),
        where=row_totals != 0,
    )
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(labels))), zero_division=0
    )
    per_class = [
        {
            "label": labels[index],
            "precision": round(float(precision[index]), 4),
            "recall": round(float(recall[index]), 4),
            "f1": round(float(f1[index]), 4),
            "support": int(support[index]),
        }
        for index in range(len(labels))
    ]

    result: dict[str, Any] = {
        "type": "classification",
        "confusion_image": confusion_matrix_png(y_true, y_pred, labels),
        "confusion": {
            "labels": labels,
            "counts": matrix.tolist(),
            "normalized": np.round(normalized * 100, 1).tolist(),
            "per_class": per_class,
        },
        "roc_image": None,
        "pr_image": None,
        "roc_note": "",
        "pr_note": "",
    }

    if proba is None:
        result["roc_note"] = "当前模型未提供概率输出，仅展示混淆矩阵。"
        result["pr_note"] = result["roc_note"]
        return result

    if len(labels) < 2:
        note = "目标列只有一个类别，仅展示混淆矩阵。"
        result["roc_note"] = note
        result["pr_note"] = note
        return result
    if len(labels) == 2:
        result.update(_binary_roc_pr(y_true, proba, labels))
    elif len(labels) <= 8:
        result.update(_macro_curves(y_true, proba, labels))
    else:
        note = f"类别数较多（{len(labels)} 类），仅展示混淆矩阵，避免曲线难以阅读。"
        result["roc_note"] = note
        result["pr_note"] = note
    return result


def _regression_visuals(run: dict[str, Any]) -> dict[str, Any]:
    y_true = np.asarray(run["oof_true"], dtype=float)
    y_pred = np.asarray(run["oof_pred"], dtype=float)
    residuals = y_pred - y_true

    low = float(min(y_true.min(), y_pred.min()))
    high = float(max(y_true.max(), y_pred.max()))
    pad = (high - low) * 0.05 or 1.0
    lower, upper = low - pad, high + pad

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.scatter(y_true, y_pred, s=16, alpha=0.6, color="#4338ca", edgecolors="none")
    ax.plot([lower, upper], [lower, upper], color="#ef4444", ls="--", lw=1.2, label="理想预测线")
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_xlabel("真实值")
    ax.set_ylabel("预测值")
    ax.set_title("预测值 vs 真实值（折外预测）", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    scatter_uri = _fig_to_uri(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    bins = int(min(40, max(10, np.sqrt(len(residuals)) * 2)))
    ax.hist(residuals, bins=bins, color="#6366f1", edgecolor="white", alpha=0.9)
    ax.axvline(0, color="#ef4444", ls="--", lw=1.2)
    ax.set_xlabel("残差（预测值 - 真实值）")
    ax.set_ylabel("样本数")
    ax.set_title("残差分布", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    residual_uri = _fig_to_uri(fig)

    return {
        "type": "regression",
        "scatter_image": scatter_uri,
        "residual_image": residual_uri,
        "residual_stats": {
            "mean": round(float(residuals.mean()), 4),
            "std": round(float(residuals.std()), 4),
        },
    }


def build_visuals(run: dict[str, Any]) -> dict[str, Any]:
    """根据训练结果生成完整可视化信息，失败时返回可展示的说明。"""
    try:
        if run.get("task") == "classification":
            return _classification_visuals(run)
        return _regression_visuals(run)
    except Exception as exc:  # 图表失败不应影响结果页本身
        plt.close("all")
        return {"type": run.get("task"), "error": f"图表生成失败：{exc}"}
