"""端到端冒烟测试：上传 → 选目标列 → 训练 → 指标 → 下载预测。"""

from __future__ import annotations

import io
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import create_app  # noqa: E402


@pytest.fixture()
def client():
    app = create_app({"TESTING": True})
    with app.test_client() as test_client:
        yield test_client


def _upload(client, content: bytes, filename: str = "data.csv"):
    """上传字节内容并返回跟随重定向后的响应。"""
    return client.post(
        "/upload",
        data={"file": (io.BytesIO(content), filename)},
        content_type="multipart/form-data",
        follow_redirects=True,
    )


def _extract_id(html: str, pattern: str) -> str:
    match = re.search(pattern, html)
    assert match, f"页面中未找到 {pattern}"
    return match.group(1)


def test_index_page(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.get_data(as_text=True)
    assert "上传数据" in body
    assert "使用内置示例数据" in body


def test_sample_end_to_end(client):
    sample_bytes = (ROOT / "sample.csv").read_bytes()
    response = _upload(client, sample_bytes, "sample.csv")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "前 10 行预览" in html
    assert "sepal_length" in html
    assert "150 行" in html

    data_id = _extract_id(html, r'data-data-id="([0-9a-f]+)"')

    # 目标列分布接口
    api = client.get(f"/api/target/{data_id}?target=species&task=auto")
    assert api.status_code == 200
    payload = api.get_json()
    assert payload["task"] == "classification"
    assert payload["n_classes"] == 3
    assert sum(item["count"] for item in payload["counts"]) == 150

    # 训练完整流程（默认启用全部可用模型）
    trained = client.post(
        "/train",
        data={"data_id": data_id, "target": "species", "task": "auto"},
        follow_redirects=True,
    )
    assert trained.status_code == 200
    result_html = trained.get_data(as_text=True)
    assert "模型指标对比" in result_html
    assert "Accuracy" in result_html
    assert "最佳模型" in result_html
    assert "随机森林" in result_html
    assert "特征重要性" in result_html
    assert "下载预测 CSV" in result_html

    run_id = _extract_id(result_html, r"/results/([0-9a-f]+)")
    download = client.get(f"/download/predictions/{run_id}?kind=oof")
    assert download.status_code == 200
    csv_text = download.data.decode("utf-8-sig")
    assert csv_text.splitlines()[0] == "行号,真实标签,预测标签,是否正确"
    assert len(csv_text.strip().splitlines()) == 151

    # 额外上传测试集，用最佳模型预测并下载结果
    test_lines = sample_bytes.decode("utf-8").strip().splitlines()[:11]
    test_bytes = ("\n".join(test_lines) + "\n").encode("utf-8")
    predicted = client.post(
        f"/results/{run_id}/predict",
        data={"file": (io.BytesIO(test_bytes), "test.csv")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert predicted.status_code == 200
    predicted_html = predicted.get_data(as_text=True)
    assert "测试集预测" in predicted_html

    test_download = client.get(f"/download/predictions/{run_id}?kind=test")
    assert test_download.status_code == 200
    test_csv = test_download.data.decode("utf-8-sig")
    assert "预测标签" in test_csv.splitlines()[0]
    assert len(test_csv.strip().splitlines()) == 11


def test_regression_flow(client):
    rows = ["x,y"]
    for index in range(1, 81):
        rows.append(f"{index},{2.5 * index + 10}")
    response = _upload(client, ("\n".join(rows) + "\n").encode("utf-8"), "regression.csv")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    data_id = _extract_id(html, r'data-data-id="([0-9a-f]+)"')

    api = client.get(f"/api/target/{data_id}?target=y&task=auto")
    assert api.get_json()["task"] == "regression"

    trained = client.post(
        "/train",
        data={"data_id": data_id, "target": "y", "task": "auto", "models": "LinearRegression"},
        follow_redirects=True,
    )
    assert trained.status_code == 200
    result_html = trained.get_data(as_text=True)
    assert "回归任务" in result_html
    assert "RMSE" in result_html
    assert "线性回归" in result_html


def test_load_csv_with_chinese_columns_and_quotes():
    from automl.data import load_csv

    raw = (
        "城市,销量,备注\n"
        '北京,100,"含,逗号"\n'
        '上海,120,"带""引号"""\n'
        "广州,80,普通\n"
    ).encode("gb18030")

    df = load_csv(io.BytesIO(raw))
    assert list(df.columns) == ["城市", "销量", "备注"]
    assert df.shape == (3, 3)
    assert df.loc[0, "备注"] == "含,逗号"
    assert df.loc[1, "备注"] == '带"引号"'
