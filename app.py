"""AutoML Studio 应用入口。

本地运行：
    python app.py
然后访问 http://127.0.0.1:5000
"""

from __future__ import annotations

import io
import os
import secrets
from functools import lru_cache

import pandas as pd
from flask import (
    Blueprint,
    Flask,
    abort,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge

from automl import data as data_utils
from automl import store, training

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_PATH = os.path.join(BASE_DIR, "sample.csv")
MAX_UPLOAD_MB = 32

main = Blueprint("main", __name__)


@lru_cache(maxsize=1)
def _sample_preview() -> dict | None:
    """示例数据只读一次，首页展示前 5 行。"""
    if not os.path.exists(SAMPLE_PATH):
        return None
    try:
        df = data_utils.load_csv(SAMPLE_PATH)
        return data_utils.dataframe_preview(df, 5)
    except Exception:
        return None


def _csv_response(df: pd.DataFrame, filename: str):
    """统一用带 BOM 的 UTF-8 导出，Excel 打开中文不乱码。"""
    buffer = io.BytesIO(df.to_csv(index=False).encode("utf-8-sig"))
    buffer.seek(0)
    return send_file(buffer, mimetype="text/csv", as_attachment=True, download_name=filename)


def _model_options() -> dict:
    return {
        "classification": training.available_models("classification"),
        "regression": training.available_models("regression"),
    }


@main.route("/")
def index():
    sample = _sample_preview()
    return render_template(
        "index.html",
        sample_exists=sample is not None,
        sample_preview=sample,
        max_upload_mb=MAX_UPLOAD_MB,
    )


@main.post("/upload")
def upload():
    """接收上传文件或加载内置示例数据。"""
    use_sample = request.form.get("use_sample") == "1"
    if use_sample:
        if not os.path.exists(SAMPLE_PATH):
            flash("示例数据缺失，请检查 sample.csv", "error")
            return redirect(url_for("main.index"))
        filename = "sample.csv"
        source = SAMPLE_PATH
    else:
        uploaded = request.files.get("file")
        if uploaded is None or not uploaded.filename:
            flash("请先选择一个 CSV 文件", "error")
            return redirect(url_for("main.index"))
        filename = os.path.basename(uploaded.filename)
        if not filename.lower().endswith((".csv", ".txt")):
            flash("目前仅支持 CSV 文件（.csv / .txt）", "error")
            return redirect(url_for("main.index"))
        source = uploaded

    try:
        df = data_utils.load_csv(source)
    except ValueError as exc:
        flash(f"读取失败：{exc}", "error")
        return redirect(url_for("main.index"))
    except Exception as exc:  # 兜底，避免直接把堆栈抛给用户
        flash(f"读取文件时出现异常：{exc}", "error")
        return redirect(url_for("main.index"))

    if df.empty:
        flash("文件里没有有效数据行", "error")
        return redirect(url_for("main.index"))
    if df.shape[1] < 2:
        flash("至少需要 1 列特征和 1 列目标，当前只有 1 列", "error")
        return redirect(url_for("main.index"))

    data_id = store.save_dataset(df, filename)
    session["data_id"] = data_id
    return redirect(url_for("main.profile", data_id=data_id))


@main.get("/dataset/<data_id>")
def profile(data_id: str):
    """数据概览页：预览、列信息、目标列设置。"""
    entry = store.get_dataset(data_id)
    if entry is None:
        abort(404)

    df: pd.DataFrame = entry["df"]
    summary = data_utils.dataset_summary(df)
    columns = data_utils.column_profiles(df)
    preview = data_utils.dataframe_preview(df, 10)
    suggested_target = str(df.columns[-1])

    return render_template(
        "profile.html",
        data_id=data_id,
        filename=entry["filename"],
        summary=summary,
        columns=columns,
        preview=preview,
        column_names=[str(column) for column in df.columns],
        suggested_target=suggested_target,
        models=_model_options(),
        cv_folds=training.DEFAULT_CV_FOLDS,
    )


@main.get("/api/target/<data_id>")
def api_target(data_id: str):
    """前端切换目标列/任务类型时，异步获取分布信息。"""
    entry = store.get_dataset(data_id)
    if entry is None:
        return jsonify({"error": "数据不存在或已过期，请重新上传"}), 404

    df: pd.DataFrame = entry["df"]
    target = request.args.get("target", "")
    requested_task = request.args.get("task", "auto")
    if target not in df.columns:
        return jsonify({"error": "目标列不存在"}), 400
    if requested_task not in {"auto", "classification", "regression"}:
        requested_task = "auto"

    inferred = data_utils.infer_task(df, target)
    effective = inferred if requested_task == "auto" else requested_task
    try:
        distribution = data_utils.target_distribution(df, target, effective)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    distribution["inferred_task"] = inferred
    distribution["task"] = effective
    return jsonify(distribution)


@main.post("/train")
def train():
    """选择目标列与模型后开始训练。"""
    data_id = request.form.get("data_id") or session.get("data_id")
    entry = store.get_dataset(data_id)
    if entry is None:
        flash("数据已过期，请重新上传", "error")
        return redirect(url_for("main.index"))

    df: pd.DataFrame = entry["df"]
    target = (request.form.get("target") or "").strip()
    if not target or target not in df.columns:
        flash("请选择有效的目标列", "error")
        return redirect(url_for("main.profile", data_id=data_id))

    task = request.form.get("task", "auto")
    model_keys = request.form.getlist("models")
    effective_task = data_utils.infer_task(df, target) if task == "auto" else task

    try:
        result = training.train_model(df, target, task=task, model_keys=model_keys)
    except ValueError as exc:
        flash(f"训练未完成：{exc}", "error")
        return redirect(url_for("main.profile", data_id=data_id))
    except Exception as exc:  # 记录日志，页面只显示友好提示
        current_app.logger.exception("训练失败")
        flash(f"训练失败：{exc}", "error")
        return redirect(url_for("main.profile", data_id=data_id))

    result["data_id"] = data_id
    result["filename"] = entry["filename"]
    result["requested_task"] = task
    result["inferred_task"] = effective_task
    run_id = store.save_run(result)
    return redirect(url_for("main.results", run_id=run_id))


@main.get("/results/<run_id>")
def results(run_id: str):
    """结果页：指标、最佳模型、特征重要性、预测导出。"""
    run = store.get_run(run_id)
    if run is None:
        abort(404)

    test_predictions = run.get("test_predictions")
    prediction_df = test_predictions if test_predictions is not None else run["oof"]
    preview = data_utils.dataframe_preview(prediction_df, 12)
    dataset = store.get_dataset(run.get("data_id"))

    return render_template(
        "results.html",
        run=run,
        preview=preview,
        prediction_source="test" if test_predictions is not None else "oof",
        prediction_rows=int(len(prediction_df)),
        test_filename=run.get("test_filename"),
        dataset_exists=dataset is not None,
    )


@main.post("/results/<run_id>/predict")
def predict(run_id: str):
    """上传测试集，用最佳模型输出预测结果。"""
    run = store.get_run(run_id)
    if run is None:
        abort(404)

    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        flash("请选择要预测的测试集 CSV", "error")
        return redirect(url_for("main.results", run_id=run_id))

    try:
        test_df = data_utils.load_csv(uploaded)
    except ValueError as exc:
        flash(f"测试集读取失败：{exc}", "error")
        return redirect(url_for("main.results", run_id=run_id))

    if test_df.empty:
        flash("测试集没有有效数据行", "error")
        return redirect(url_for("main.results", run_id=run_id))

    try:
        predictions, warnings = training.predict_dataframe(run, test_df)
    except ValueError as exc:
        flash(f"预测失败：{exc}", "error")
        return redirect(url_for("main.results", run_id=run_id))
    except Exception as exc:
        current_app.logger.exception("测试集预测失败")
        flash(f"预测失败：{exc}", "error")
        return redirect(url_for("main.results", run_id=run_id))

    store.set_test_predictions(run_id, predictions, os.path.basename(uploaded.filename))
    for warning in warnings:
        flash(warning, "info")
    flash(f"已生成 {len(predictions)} 条预测结果", "success")
    return redirect(url_for("main.results", run_id=run_id))


@main.get("/download/predictions/<run_id>")
def download_predictions(run_id: str):
    """下载折外预测或测试集预测。"""
    run = store.get_run(run_id)
    if run is None:
        abort(404)

    kind = request.args.get("kind", "oof")
    if kind == "test":
        df = run.get("test_predictions")
        if df is None:
            abort(404)
        filename = f"predictions_test_{run['target']}.csv"
    else:
        df = run["oof"]
        filename = f"predictions_cv_{run['target']}.csv"

    return _csv_response(df, filename)


@main.get("/sample.csv")
def download_sample():
    """下载内置示例数据。"""
    if not os.path.exists(SAMPLE_PATH):
        abort(404)
    return send_file(SAMPLE_PATH, mimetype="text/csv", as_attachment=True, download_name="sample.csv")


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=os.environ.get("AUTOML_SECRET_KEY") or secrets.token_hex(16),
        MAX_CONTENT_LENGTH=MAX_UPLOAD_MB * 1024 * 1024,
    )
    if test_config:
        app.config.update(test_config)

    app.register_blueprint(main)

    @app.template_filter("fmt")
    def format_number(value, digits: int = 4):
        """模板里统一数字格式。"""
        if value is None:
            return "—"
        try:
            return f"{float(value):.{digits}f}"
        except (TypeError, ValueError):
            return str(value)

    @app.template_filter("metric_pct")
    def metric_percent(value):
        """特征重要性条宽度。"""
        try:
            return max(0.0, min(100.0, float(value)))
        except (TypeError, ValueError):
            return 0.0

    @app.errorhandler(RequestEntityTooLarge)
    def handle_large_file(error):
        flash(f"文件太大，当前上限为 {MAX_UPLOAD_MB} MB", "error")
        return redirect(url_for("main.index"))

    @app.errorhandler(404)
    def handle_not_found(error):
        return (
            render_template(
                "error.html",
                code=404,
                title="找不到页面或数据",
                message="链接可能已失效，内存中的上传数据在服务重启后会被清空。",
            ),
            404,
        )

    return app


app = create_app()


if __name__ == "__main__":
    debug = os.environ.get("AUTOML_DEBUG") == "1"
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=debug)
