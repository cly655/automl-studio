"""新增功能测试：提升模型、调参、可视化、模型导出、历史与示例数据集。"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import create_app  # noqa: E402
from automl import plots, training  # noqa: E402


@pytest.fixture()
def client():
    app = create_app({"TESTING": True})
    with app.test_client() as test_client:
        yield test_client


def _extract(pattern: str, html: str) -> str:
    match = re.search(pattern, html)
    assert match, f"页面中未找到 {pattern}"
    return match.group(1)


def test_boosting_models_registered():
    """XGBoost / CatBoost 在当前环境可用，并出现在两个任务的模型列表中。"""
    assert training.HAS_XGBOOST, "当前环境未安装 XGBoost"
    assert training.HAS_CATBOOST, "当前环境未安装 CatBoost"

    for task in ("classification", "regression"):
        keys = {item["key"] for item in training.available_models(task)}
        assert {"XGBoost", "CatBoost"} <= keys


def test_tuned_training_and_visuals():
    """tune=True 时记录最佳参数，并生成混淆矩阵与宏平均 ROC/PR。"""
    df = pd.read_csv(ROOT / "samples" / "iris.csv")
    run = training.train_model(
        df,
        "species",
        model_keys=["RandomForest"],
        cv_folds=3,
        tune=True,
        tune_iter=2,
    )
    assert run["tuned"] is True
    assert run["best_params"], "调参后应记录最佳参数"
    assert all(key.startswith("model__") for key in run["best_params"])
    assert run["tune_time"] > 0
    assert run["model_rows"][0]["tuned"] is True

    # 标签必须来自折外概率 argmax
    proba = np.asarray(run["oof_proba"])
    assert proba.ndim == 2 and proba.shape[0] == run["n_rows"]
    assert np.array_equal(np.asarray(run["oof_pred"]), proba.argmax(axis=1))

    visuals = plots.build_visuals(run)
    assert visuals["confusion_image"].startswith("data:image/png;base64,")
    assert visuals["roc_image"].startswith("data:image/png;base64,")
    assert visuals["pr_image"].startswith("data:image/png;base64,")
    assert len(visuals["confusion"]["labels"]) == 3
    assert len(visuals["confusion"]["per_class"]) == 3
    assert visuals["roc_auc"] is not None


def test_binary_roc_curve():
    """二分类任务输出 ROC 曲线、PR 曲线和 AUC。"""
    df = pd.read_csv(ROOT / "samples" / "breast_cancer.csv")
    run = training.train_model(
        df,
        "diagnosis",
        model_keys=["LogisticRegression"],
        cv_folds=3,
    )
    visuals = plots.build_visuals(run)
    assert visuals["confusion_image"].startswith("data:image/png;base64,")
    assert visuals["roc_image"].startswith("data:image/png;base64,")
    assert visuals["pr_image"].startswith("data:image/png;base64,")
    assert 0.7 <= visuals["roc_auc"] <= 1.0
    assert visuals["confusion"]["labels"] == sorted(visuals["confusion"]["labels"])


def test_iris_end_to_end_boosting_and_downloads(client):
    """上传 iris → 训练 XGBoost/CatBoost → 可视化 → 下载模型/模型卡 → 历史。"""
    response = client.post(
        "/upload",
        data={"sample_key": "iris"},
        follow_redirects=True,
    )
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "数据质量" in html
    assert "data:image/png;base64," in html  # 相关性热力图
    data_id = _extract(r'data-data-id="([0-9a-f]+)"', html)

    trained = client.post(
        "/train",
        data={
            "data_id": data_id,
            "target": "species",
            "task": "auto",
            "models": ["RandomForest", "XGBoost", "CatBoost"],
        },
        follow_redirects=True,
    )
    assert trained.status_code == 200
    result_html = trained.get_data(as_text=True)
    assert "模型指标对比" in result_html
    assert "XGBoost" in result_html and "CatBoost" in result_html
    assert "结果可视化" in result_html
    assert result_html.count("data:image/png;base64,") >= 3
    assert "下载模型 .joblib" in result_html
    assert "下载模型卡 .json" in result_html
    run_id = _extract(r"/results/([0-9a-f]+)", result_html)

    model = client.get(f"/results/{run_id}/model")
    assert model.status_code == 200
    assert len(model.data) > 1000
    assert ".joblib" in model.headers["Content-Disposition"]

    card = client.get(f"/results/{run_id}/modelcard")
    assert card.status_code == 200
    payload = card.get_json()
    assert payload["target"] == "species"
    assert payload["task"] == "classification"
    assert payload["best_model"]["key"] in {"RandomForest", "XGBoost", "CatBoost"}
    assert payload["dataset"]["n_rows"] == 150
    assert "species" not in payload["features"]
    assert payload["libraries"]["scikit-learn"] != "未安装"
    assert ".json" in card.headers["Content-Disposition"]

    history = client.get("/history")
    assert history.status_code == 200
    history_html = history.get_data(as_text=True)
    assert "实验历史" in history_html
    assert "species" in history_html
    assert f"/results/{run_id}" in history_html
    assert "进程内存储" in history_html


def test_diabetes_regression_flow(client):
    """加载 diabetes 示例，跑通回归训练与残差可视化。"""
    response = client.post(
        "/upload",
        data={"sample_key": "diabetes"},
        follow_redirects=True,
    )
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    data_id = _extract(r'data-data-id="([0-9a-f]+)"', html)

    trained = client.post(
        "/train",
        data={
            "data_id": data_id,
            "target": "disease_progression",
            "task": "auto",
            "models": ["LinearRegression"],
        },
        follow_redirects=True,
    )
    assert trained.status_code == 200
    result_html = trained.get_data(as_text=True)
    assert "回归任务" in result_html
    assert "预测值 vs 真实值" in result_html
    assert "残差分布" in result_html
    assert "残差均值" in result_html
    assert result_html.count("data:image/png;base64,") >= 2
    assert "未调参" in result_html


def test_upload_rejects_unknown_sample(client):
    """非法样例 key 不能读取任意路径。"""
    response = client.post(
        "/upload",
        data={"sample_key": "../app"},
        follow_redirects=True,
    )
    assert response.status_code == 200
    assert "示例数据集不存在" in response.get_data(as_text=True)
