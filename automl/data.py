"""数据读取、清洗与基础画像。

这里只做与业务无关的通用处理，方便 app.py 直接复用。
"""

from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
import pandas as pd

# 依次尝试的编码，兼容 Excel 导出的中文 CSV（带 BOM / GBK）
_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030")


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """规范列名并去掉完全空白的行。"""
    df = df.copy()
    df = df.dropna(axis=0, how="all")

    columns: list[str] = []
    used: dict[str, int] = {}
    for index, column in enumerate(df.columns):
        name = str(column).strip() or f"列{index + 1}"
        if name in used:
            used[name] += 1
            name = f"{name}_{used[name]}"
        else:
            used[name] = 0
        columns.append(name)

    df.columns = columns
    return df.reset_index(drop=True)


def load_csv(source: Any) -> pd.DataFrame:
    """从文件对象或路径读取 CSV，自动尝试常见编码。

    交给 pandas 处理引号、逗号、转义等细节，不自行拆分文本。
    """
    if isinstance(source, (str, bytes)) or hasattr(source, "__fspath__"):
        with open(source, "rb") as handle:
            raw = handle.read()
    else:
        raw = source.read()
        if isinstance(raw, str):
            raw = raw.encode("utf-8")

    if not raw:
        raise ValueError("文件内容为空")

    last_error: Exception | None = None
    for encoding in _ENCODINGS:
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=encoding)
            return clean_frame(df)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise ValueError("文件为空或不是有效的 CSV") from exc
        except Exception as exc:  # 解析错误直接返回，避免无意义的编码重试
            raise ValueError(f"CSV 解析失败：{exc}") from exc

    raise ValueError(f"无法识别文件编码：{last_error}")


def label_text(value: Any) -> str:
    """把目标值转成适合展示的文本。"""
    if isinstance(value, (bool, np.bool_)):
        return "是" if value else "否"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def is_missing(value: Any) -> bool:
    """逐元素判断缺失值，兼容标量与奇怪的对象类型。"""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def format_cell(value: Any) -> str:
    """表格预览用的短文本。"""
    if is_missing(value):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4g}"
    return str(value)


def dataframe_preview(df: pd.DataFrame, rows: int = 10) -> dict[str, Any]:
    """返回 JSON 友好的表格预览结构。"""
    head = df.head(rows)
    return {
        "columns": [str(c) for c in head.columns],
        "rows": [[format_cell(v) for v in row] for row in head.itertuples(index=False, name=None)],
    }


def dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """数据集层面的汇总信息。"""
    if df.empty:
        raise ValueError("数据集没有有效的行")
    numeric = df.select_dtypes(include=[np.number])
    total_cells = max(int(df.shape[0] * df.shape[1]), 1)
    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "numeric_cols": int(numeric.shape[1]),
        "categorical_cols": int(df.shape[1] - numeric.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "missing_pct": round(float(df.isna().sum().sum()) / total_cells * 100, 2),
        "duplicated_rows": int(df.duplicated().sum()),
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1024 / 1024, 2),
    }


def data_quality_report(
    df: pd.DataFrame, target: str | None = None, task: str | None = None
) -> dict[str, Any]:
    """数据质量摘要：缺失、重复、IQR 异常值与类别不平衡。"""
    total_cells = max(int(df.shape[0] * df.shape[1]), 1)
    missing_cells = int(df.isna().sum().sum())

    numeric_columns = [
        column
        for column in df.select_dtypes(include=[np.number]).columns
        if column != target
    ]
    outlier_columns: list[dict[str, Any]] = []
    outlier_total = 0
    for column in numeric_columns:
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        if len(series) < 4:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            continue
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((series < low) | (series > high)).sum())
        if count:
            outlier_total += count
            outlier_columns.append({"name": str(column), "count": count})

    outlier_columns.sort(key=lambda item: item["count"], reverse=True)

    imbalance = None
    if task == "classification" and target in df.columns:
        labels = df[target].dropna().map(label_text)
        counts = labels.value_counts()
        if int(counts.size) >= 2:
            majority = int(counts.max())
            minority = int(counts.min())
            imbalance = {
                "ratio": round(float(majority / max(minority, 1)), 2),
                "majority_label": str(counts.idxmax()),
                "majority_count": majority,
                "minority_label": str(counts.idxmin()),
                "minority_count": minority,
                "n_classes": int(counts.size),
            }

    return {
        "missing_cells": missing_cells,
        "missing_pct": round(missing_cells / total_cells * 100, 2),
        "duplicated_rows": int(df.duplicated().sum()),
        "numeric_checked": len(numeric_columns),
        "outlier_total": outlier_total,
        "outlier_columns": outlier_columns[:8],
        "imbalance": imbalance,
        "task": task,
    }


def column_profiles(df: pd.DataFrame) -> list[dict[str, Any]]:
    """逐列的数据类型、缺失、唯一值与样例。"""
    profiles: list[dict[str, Any]] = []
    for column in df.columns:
        series = df[column]
        sample_values = []
        for value in series.dropna().unique()[:3]:
            sample_values.append(format_cell(value)[:24])
        profiles.append(
            {
                "name": str(column),
                "dtype": str(series.dtype),
                "non_null": int(series.notna().sum()),
                "missing": int(series.isna().sum()),
                "missing_pct": round(float(series.isna().mean()) * 100, 1),
                "unique": int(series.nunique(dropna=True)),
                "sample": "、".join(sample_values) if sample_values else "—",
            }
        )
    return profiles


def infer_task(df: pd.DataFrame, target: str) -> str:
    """根据目标列推断任务类型。

    非数值列视为分类；数值列唯一值不超过 10 个也视为分类（常见 0/1 标签）。
    """
    if target not in df.columns:
        raise ValueError(f"目标列不存在：{target}")
    series = df[target]
    if pd.api.types.is_bool_dtype(series):
        return "classification"
    if pd.api.types.is_numeric_dtype(series):
        unique = int(series.nunique(dropna=True))
        return "classification" if unique <= 10 else "regression"
    return "classification"


def target_distribution(df: pd.DataFrame, target: str, task: str | None = None) -> dict[str, Any]:
    """目标列分布：分类返回类别计数，回归返回描述统计与直方图。"""
    if target not in df.columns:
        raise ValueError(f"目标列不存在：{target}")
    task = task or infer_task(df, target)
    series = df[target]
    missing = int(series.isna().sum())

    result: dict[str, Any] = {
        "target": target,
        "task": task,
        "missing": missing,
        "valid": int(series.notna().sum()),
    }

    if task == "classification":
        labels = series.dropna().map(label_text)
        counts = labels.value_counts()
        total = int(counts.sum())
        if total == 0:
            raise ValueError("目标列没有可用的标签")

        top = counts.head(12)
        result["n_classes"] = int(counts.size)
        result["counts"] = [
            {
                "label": str(label),
                "count": int(count),
                "pct": round(count / total * 100, 1),
            }
            for label, count in top.items()
        ]
        result["other"] = int(counts.iloc[12:].sum())
        result["imbalance"] = round(float(counts.max() / max(int(counts.min()), 1)), 2)
        if counts.size > 12:
            result["note"] = f"类别较多，仅展示前 12 类（共 {counts.size} 类）"
    else:
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if numeric.empty:
            raise ValueError("目标列没有可用的数值，无法按回归处理")
        describe = numeric.describe(percentiles=[0.25, 0.5, 0.75])
        result["stats"] = {
            "count": int(describe["count"]),
            "mean": round(float(describe["mean"]), 4),
            "std": round(float(describe["std"]), 4) if pd.notna(describe["std"]) else 0.0,
            "min": round(float(describe["min"]), 4),
            "q25": round(float(describe["25%"]), 4),
            "median": round(float(describe["50%"]), 4),
            "q75": round(float(describe["75%"]), 4),
            "max": round(float(describe["max"]), 4),
        }
        bin_count = min(12, max(4, int(math.sqrt(len(numeric)))))
        counts, edges = np.histogram(numeric.to_numpy(dtype=float), bins=bin_count)
        peak = int(counts.max()) or 1
        result["histogram"] = [
            {
                "left": round(float(edges[i]), 4),
                "right": round(float(edges[i + 1]), 4),
                "count": int(counts[i]),
                "height": round(int(counts[i]) / peak * 100, 1),
            }
            for i in range(len(counts))
        ]

    return result
