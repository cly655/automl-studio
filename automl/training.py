"""AutoML 核心：预处理、5 折交叉验证、指标对比与特征重要性。"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

try:  # LightGBM 属于可选依赖，缺失时自动降级
    from lightgbm import LGBMClassifier, LGBMRegressor

    HAS_LIGHTGBM = True
except Exception:  # pragma: no cover - 取决于本机环境
    LGBMClassifier = None
    LGBMRegressor = None
    HAS_LIGHTGBM = False

from . import data as data_utils

RANDOM_STATE = 42
DEFAULT_CV_FOLDS = 5

# 指标列定义，前端据此渲染表格
CLASSIFICATION_METRICS = [
    {"key": "accuracy", "label": "Accuracy", "direction": "higher"},
    {"key": "f1_macro", "label": "F1 (macro)", "direction": "higher"},
    {"key": "f1_weighted", "label": "F1 (weighted)", "direction": "higher"},
]
REGRESSION_METRICS = [
    {"key": "rmse", "label": "RMSE", "direction": "lower"},
    {"key": "mae", "label": "MAE", "direction": "lower"},
    {"key": "r2", "label": "R²", "direction": "higher"},
]

_CLASSIFICATION_SCORING = {
    "accuracy": "accuracy",
    "f1_macro": "f1_macro",
    "f1_weighted": "f1_weighted",
}
_REGRESSION_SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}

_PRIMARY_METRIC = {"classification": "f1_macro", "regression": "r2"}


def _build_random_forest(random_state: int, task: str):
    # 单线程在中小型表格数据上通常更快，也避免部分 Windows 环境的线程开销
    if task == "classification":
        return RandomForestClassifier(
            n_estimators=200, random_state=random_state, n_jobs=1, class_weight="balanced_subsample"
        )
    return RandomForestRegressor(n_estimators=200, random_state=random_state, n_jobs=1)


def _build_extra_trees(random_state: int, task: str):
    if task == "classification":
        return ExtraTreesClassifier(
            n_estimators=200, random_state=random_state, n_jobs=1, class_weight="balanced"
        )
    return ExtraTreesRegressor(n_estimators=200, random_state=random_state, n_jobs=1)


def _build_lightgbm(random_state: int, task: str):
    common = dict(
        n_estimators=200,
        learning_rate=0.08,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_state,
        n_jobs=1,
        verbosity=-1,
    )
    if task == "classification":
        return LGBMClassifier(**common)
    return LGBMRegressor(**common)


MODEL_SPECS: dict[str, dict[str, dict[str, Any]]] = {
    "classification": {
        "LogisticRegression": {
            "label": "逻辑回归",
            "desc": "线性基线，训练快、易解释",
            "build": lambda rs, task: LogisticRegression(max_iter=3000, random_state=rs),
        },
        "RandomForest": {
            "label": "随机森林",
            "desc": "装袋树模型，对缺失与异常值稳健",
            "build": lambda rs, task: _build_random_forest(rs, "classification"),
        },
        "ExtraTrees": {
            "label": "极端随机树",
            "desc": "随机分裂的树集成，方差更低",
            "build": lambda rs, task: _build_extra_trees(rs, "classification"),
        },
        "LightGBM": {
            "label": "LightGBM",
            "desc": "高效的梯度提升框架（可选）",
            "build": lambda rs, task: _build_lightgbm(rs, "classification"),
        },
    },
    "regression": {
        "LinearRegression": {
            "label": "线性回归",
            "desc": "最小二乘线性基线",
            "build": lambda rs, task: LinearRegression(),
        },
        "RandomForest": {
            "label": "随机森林",
            "desc": "装袋树模型，非线性拟合能力强",
            "build": lambda rs, task: _build_random_forest(rs, "regression"),
        },
        "ExtraTrees": {
            "label": "极端随机树",
            "desc": "随机分裂的树集成，方差更低",
            "build": lambda rs, task: _build_extra_trees(rs, "regression"),
        },
        "LightGBM": {
            "label": "LightGBM",
            "desc": "高效的梯度提升框架（可选）",
            "build": lambda rs, task: _build_lightgbm(rs, "regression"),
        },
    },
}


def available_models(task: str) -> list[dict[str, Any]]:
    """返回某任务下可用的模型列表，供页面渲染复选框。"""
    specs = MODEL_SPECS["classification" if task == "classification" else "regression"]
    options = []
    for key, spec in specs.items():
        if key == "LightGBM" and not HAS_LIGHTGBM:
            continue
        options.append({"key": key, "label": spec["label"], "desc": spec["desc"]})
    return options


def _model_keys(task: str) -> list[str]:
    return [item["key"] for item in available_models(task)]


def _make_estimator(key: str, task: str, random_state: int):
    specs = MODEL_SPECS[task]
    if key not in specs:
        raise ValueError(f"模型 {key} 不支持 {task} 任务")
    if key == "LightGBM" and not HAS_LIGHTGBM:
        raise ValueError("当前环境未安装 LightGBM")
    return specs[key]["build"](random_state, task)


def _build_preprocessor(
    numeric_cols: list[str], categorical_cols: list[str], scale: bool
) -> ColumnTransformer:
    """数值列中位数填充（线性模型再标准化），类别列众数填充 + 独热编码。"""
    transformers: list[tuple[str, Any, list[str]]] = []

    if numeric_cols:
        numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(numeric_steps), numeric_cols))

    if categorical_cols:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                        max_categories=40,
                    ),
                ),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def _build_pipeline(task: str, model_key: str, random_state: int, numeric_cols, categorical_cols) -> Pipeline:
    # 线性模型需要标准化；树模型对量纲不敏感，保留原始数值更直观
    scale = model_key in {"LogisticRegression", "LinearRegression"}
    return Pipeline(
        [
            ("preprocess", _build_preprocessor(numeric_cols, categorical_cols, scale)),
            ("model", _make_estimator(model_key, task, random_state)),
        ]
    )


def _is_missing(value: Any) -> bool:
    return data_utils.is_missing(value)


def _cast_categorical(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """把类别列统一成字符串对象，保证训练与预测时的编码一致。"""
    for column in columns:
        series = df[column].astype(object)
        df[column] = series.map(lambda v: np.nan if _is_missing(v) else data_utils.label_text(v))
    return df


def _coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """把“看起来是数字”的文本列转成数值，减少无谓的类别编码。"""
    for column in df.columns:
        if pd.api.types.is_numeric_dtype(df[column]):
            continue
        series = df[column]
        converted = pd.to_numeric(series, errors="coerce")
        non_null = int(series.notna().sum())
        if non_null and int(converted.notna().sum()) >= non_null * 0.9:
            df[column] = converted
    return df


def _prepare_data(df: pd.DataFrame, target: str, task: str) -> dict[str, Any]:
    """拆分特征与目标，处理缺失、类型和高基数类别。"""
    warnings: list[str] = []

    data = df.copy()
    missing_target = int(data[target].isna().sum())
    if missing_target:
        data = data.loc[data[target].notna()]
        warnings.append(f"目标列有 {missing_target} 行缺失，已剔除")

    if task == "regression":
        numeric_target = pd.to_numeric(data[target], errors="coerce")
        invalid = int(numeric_target.isna().sum())
        if invalid:
            data = data.loc[numeric_target.notna()]
            warnings.append(f"目标列有 {invalid} 行无法转换为数值，已剔除")
        y = pd.to_numeric(data[target], errors="coerce").to_numpy(dtype=float)
        encoder = None
        classes: list[str] = []
    else:
        labels = data[target].map(data_utils.label_text)
        encoder = LabelEncoder()
        y = encoder.fit_transform(labels)
        classes = [str(c) for c in encoder.classes_]

    if len(data) < 10:
        raise ValueError("剔除缺失后样本量不足 10 行，无法可靠建模")

    # 剔除行后重排索引，保证后面按位置取 y 时与 X 完全对齐
    data = data.reset_index(drop=True)
    X = data.drop(columns=[target])

    empty_columns = [column for column in X.columns if X[column].isna().all()]
    if empty_columns:
        X = X.drop(columns=empty_columns)
        warnings.append(f"已忽略 {len(empty_columns)} 个全为空的列")

    X = _coerce_numeric(X)
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        X[numeric_cols] = X[numeric_cols].replace([np.inf, -np.inf], np.nan)

    categorical_cols = [column for column in X.columns if column not in numeric_cols]
    kept: list[str] = []
    dropped_high_cardinality: list[str] = []
    for column in categorical_cols:
        unique = int(X[column].nunique(dropna=True))
        if unique > 60 and unique > len(X) * 0.2:
            dropped_high_cardinality.append(column)
        else:
            kept.append(column)
    if dropped_high_cardinality:
        warnings.append(
            f"已忽略 {len(dropped_high_cardinality)} 个高基数类别列："
            + "、".join(dropped_high_cardinality[:3])
        )
    categorical_cols = kept
    X = X[numeric_cols + categorical_cols]
    X = _cast_categorical(X, categorical_cols)

    if X.shape[1] == 0:
        raise ValueError("没有可用于建模的特征列，请检查数据")

    if task == "classification":
        counts = np.bincount(y)
        if counts.min() < 2:
            raise ValueError("目标列中某些类别的样本少于 2 条，无法做交叉验证")
        if len(classes) > 50:
            warnings.append(f"目标列有 {len(classes)} 个类别，分类任务可能并不合适")

    return {
        "X": X,
        "y": y,
        "classes": classes,
        "encoder": encoder,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "warnings": warnings,
        "n_rows": int(len(X)),
    }


def _aggregate_importance(
    pipeline: Pipeline, feature_names: list[str]
) -> tuple[dict[str, float], str] | tuple[None, str]:
    """优先使用模型自带重要性，并映射回原始列名。"""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocess"]
    estimator = pipeline.named_steps["model"]

    try:
        output_names = [str(name) for name in preprocessor.get_feature_names_out()]
    except Exception:
        output_names = []

    values: np.ndarray | None = None
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
        method = "树模型内置重要性"
    elif hasattr(estimator, "coef_"):
        coefficients = np.asarray(estimator.coef_, dtype=float)
        if coefficients.ndim == 1:
            values = np.abs(coefficients)
        else:
            values = np.abs(coefficients).mean(axis=0)
        method = "线性模型系数绝对值"
    else:
        return None, ""

    if values is None or not output_names or len(values) != len(output_names):
        return None, ""

    totals: dict[str, float] = {}
    for output_name, value in zip(output_names, values):
        body = output_name.split("__", 1)[-1]
        if body in feature_names:
            original = body
        else:
            candidates = [name for name in feature_names if body.startswith(f"{name}_")]
            original = max(candidates, key=len) if candidates else body
        totals[original] = totals.get(original, 0.0) + abs(float(value))

    if not totals or max(totals.values(), default=0.0) <= 0:
        return None, ""
    return totals, method


def _permutation_importance(
    pipeline: Pipeline, X: pd.DataFrame, y: np.ndarray, task: str, random_state: int
) -> tuple[dict[str, float], str]:
    """兜底方案：在留出样本上做置换重要性（按原始列计算，天然可解释）。"""
    sample_size = min(len(X), 800)
    if sample_size < len(X):
        X_sample = X.sample(sample_size, random_state=random_state)
        y_sample = y[X_sample.index]
    else:
        X_sample, y_sample = X, y

    scoring = "f1_macro" if task == "classification" else "r2"
    result = permutation_importance(
        pipeline,
        X_sample,
        y_sample,
        scoring=scoring,
        n_repeats=5,
        random_state=random_state,
        # 单进程执行：避免在部分 Windows 环境下多进程启动过慢或卡住
        n_jobs=1,
    )
    totals = {
        str(column): max(float(value), 0.0)
        for column, value in zip(X.columns, result.importances_mean)
    }
    return totals, "置换重要性（permutation importance）"


def _format_importance(totals: dict[str, float], limit: int = 15) -> list[dict[str, Any]]:
    """归一化成占比，并给出相对最大值的条形宽度。"""
    positive = {key: value for key, value in totals.items() if value > 0}
    if not positive:
        return []
    total = sum(positive.values())
    peak = max(positive.values())
    ordered = sorted(positive.items(), key=lambda item: item[1], reverse=True)[:limit]
    return [
        {
            "feature": feature,
            "importance": round(value / total, 4),
            "bar": round(value / peak * 100, 1),
        }
        for feature, value in ordered
    ]


def _decode(values: np.ndarray, classes: list[str]) -> np.ndarray:
    if not classes:
        return values
    classes_array = np.asarray(classes, dtype=object)
    return classes_array[values.astype(int)]


def train_model(
    df: pd.DataFrame,
    target: str,
    task: str = "auto",
    model_keys: list[str] | None = None,
    cv_folds: int = DEFAULT_CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """完整训练流程：预处理 → 5 折 CV → 选最佳模型 → 拟合全量 → 重要性。"""
    started = time.perf_counter()
    if target not in df.columns:
        raise ValueError(f"目标列不存在：{target}")
    if task not in {"auto", "classification", "regression"}:
        task = "auto"
    if task == "auto":
        task = data_utils.infer_task(df, target)

    prepared = _prepare_data(df, target, task)
    X: pd.DataFrame = prepared["X"]
    y: np.ndarray = prepared["y"]
    warnings: list[str] = prepared["warnings"]
    classes: list[str] = prepared["classes"]
    numeric_cols: list[str] = prepared["numeric_cols"]
    categorical_cols: list[str] = prepared["categorical_cols"]

    # 交叉验证折数：受最小类别样本量限制
    if task == "classification":
        min_class = int(np.bincount(y).min())
        folds = max(2, min(cv_folds, min_class))
        if folds < cv_folds:
            warnings.append(f"最小类别仅 {min_class} 条样本，交叉验证折数自动降为 {folds}")
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    else:
        folds = max(2, min(cv_folds, len(X)))
        if folds < cv_folds:
            warnings.append(f"样本量较小，交叉验证折数自动降为 {folds}")
        splitter = KFold(n_splits=folds, shuffle=True, random_state=random_state)

    default_keys = _model_keys(task)
    requested = [key for key in (model_keys or []) if key]
    selected_keys = [key for key in requested if key in default_keys] or default_keys

    scoring = _CLASSIFICATION_SCORING if task == "classification" else _REGRESSION_SCORING
    metric_columns = CLASSIFICATION_METRICS if task == "classification" else REGRESSION_METRICS
    primary = _PRIMARY_METRIC[task]

    rows: list[dict[str, Any]] = []
    failures: list[str] = []

    for key in selected_keys:
        spec = MODEL_SPECS[task][key]
        try:
            pipeline = _build_pipeline(task, key, random_state, numeric_cols, categorical_cols)
            began = time.perf_counter()
            scores = cross_validate(
                pipeline,
                X,
                y,
                cv=splitter,
                scoring=scoring,
                n_jobs=1,
                error_score="raise",
            )
            elapsed = time.perf_counter() - began

            metrics: dict[str, float] = {}
            stds: dict[str, float] = {}
            for metric in metric_columns:
                name = metric["key"]
                values = np.asarray(scores[f"test_{name}"], dtype=float)
                if name in {"rmse", "mae"}:
                    values = -values  # 负误差指标取反
                metrics[name] = round(float(values.mean()), 4)
                stds[name] = round(float(values.std()), 4)

            rows.append(
                {
                    "key": key,
                    "label": spec["label"],
                    "desc": spec["desc"],
                    "metrics": metrics,
                    "std": stds,
                    "time": round(elapsed, 2),
                }
            )
        except Exception as exc:
            failures.append(f"{spec['label']}：{exc}")

    if not rows:
        detail = "；".join(failures) if failures else "未知错误"
        raise ValueError(f"所有模型训练失败：{detail}")
    if failures:
        warnings.append("部分模型训练失败，已跳过：" + "；".join(failures))

    rows.sort(key=lambda row: row["metrics"].get(primary, 0.0), reverse=True)
    best = rows[0]

    # 用全量数据重新拟合最佳模型
    best_pipeline = _build_pipeline(
        task, best["key"], random_state, numeric_cols, categorical_cols
    )
    best_pipeline.fit(X, y)

    # 训练集上的折外预测（每个样本都由没见过它的模型预测），可用于诚实导出
    oof_pipeline = _build_pipeline(task, best["key"], random_state, numeric_cols, categorical_cols)
    try:
        oof_raw = cross_val_predict(oof_pipeline, X, y, cv=splitter, n_jobs=1)
    except Exception:
        oof_raw = best_pipeline.predict(X)

    oof = pd.DataFrame({"行号": np.arange(1, len(X) + 1)})
    if task == "classification":
        oof["真实标签"] = _decode(y, classes)
        oof["预测标签"] = _decode(np.asarray(oof_raw), classes)
        oof["是否正确"] = (oof["真实标签"] == oof["预测标签"]).map({True: "是", False: "否"})
    else:
        oof["真实值"] = np.round(y, 6)
        oof["预测值"] = np.round(np.asarray(oof_raw, dtype=float), 6)
        oof["残差"] = np.round(np.asarray(oof_raw, dtype=float) - y, 6)

    importance_totals, importance_method = _aggregate_importance(best_pipeline, list(X.columns))
    if importance_totals is None:
        importance_totals, importance_method = _permutation_importance(
            best_pipeline, X, y, task, random_state
        )
    importance = _format_importance(importance_totals)

    duration = round(time.perf_counter() - started, 2)

    return {
        "task": task,
        "target": target,
        "model_rows": rows,
        "best_model": best["key"],
        "best_label": best["label"],
        "best_score": best["metrics"][primary],
        "primary_metric": primary,
        "metric_columns": metric_columns,
        "importance": importance,
        "importance_method": importance_method,
        "cv_folds": folds,
        "n_rows": int(len(X)),
        "n_features": int(X.shape[1]),
        "numeric_features": len(numeric_cols),
        "categorical_features": len(categorical_cols),
        "classes": classes,
        "warnings": warnings,
        "duration": duration,
        "oof": oof,
        "oof_preview": data_utils.dataframe_preview(oof, 12),
        "pipeline": best_pipeline,
        "feature_columns": list(X.columns),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
    }


def predict_dataframe(run: dict[str, Any], df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """用已训练的最佳模型给新数据打分，返回预测表和提示信息。"""
    pipeline: Pipeline = run["pipeline"]
    features: list[str] = run["feature_columns"]
    numeric_cols: list[str] = run["numeric_columns"]
    categorical_cols: list[str] = run["categorical_columns"]
    task: str = run["task"]
    classes: list[str] = run.get("classes") or []

    if not features:
        raise ValueError("训练结果缺少特征信息，请重新训练")

    warnings: list[str] = []
    missing = [column for column in features if column not in df.columns]
    if len(missing) == len(features):
        raise ValueError("测试集中没有与训练特征同名的列，请确认表头")
    if missing:
        warnings.append(
            f"测试集缺少 {len(missing)} 个训练特征（"
            + "、".join(missing[:3])
            + "），已按缺失值填充"
        )

    X = df.reindex(columns=features).copy()
    for column in numeric_cols:
        X[column] = pd.to_numeric(X[column], errors="coerce")
    if numeric_cols:
        X[numeric_cols] = X[numeric_cols].replace([np.inf, -np.inf], np.nan)
    X = _cast_categorical(X, categorical_cols)

    raw_predictions = np.asarray(pipeline.predict(X))
    result = pd.DataFrame({"行号": np.arange(1, len(df) + 1)})

    if run.get("target") in df.columns:
        result["真实值"] = df[run["target"]].to_numpy()

    if task == "classification":
        predicted_labels = _decode(raw_predictions, classes)
        result["预测标签"] = predicted_labels
        if run.get("target") in df.columns:
            actual = df[run["target"]].map(data_utils.label_text).to_numpy()
            result["是否正确"] = np.where(actual == predicted_labels, "是", "否")
        try:
            probabilities = pipeline.predict_proba(X)
            result["预测置信度"] = np.round(probabilities.max(axis=1), 4)
            for index, label in enumerate(classes):
                if index < probabilities.shape[1]:
                    result[f"概率_{label}"] = np.round(probabilities[:, index], 4)
        except Exception:
            pass
    else:
        result["预测值"] = np.round(raw_predictions.astype(float), 6)

    return result, warnings
