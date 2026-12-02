"""进程内的数据与训练结果存储。

这是一个演示型项目，不引入数据库；数据和模型放在内存里，
按最近使用保留有限条数，避免长时间运行占用过多内存。
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from typing import Any

import pandas as pd

_LOCK = threading.RLock()
_DATASETS: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
_RUNS: "OrderedDict[str, dict[str, Any]]" = OrderedDict()

MAX_DATASETS = 8
MAX_RUNS = 20


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


def _trim(store: "OrderedDict[str, dict[str, Any]]", limit: int) -> None:
    while len(store) > limit:
        store.popitem(last=False)


def save_dataset(df: pd.DataFrame, filename: str) -> str:
    """保存上传的数据，返回数据 ID。"""
    data_id = _new_id()
    with _LOCK:
        _DATASETS[data_id] = {
            "df": df,
            "filename": filename,
            "created_at": time.time(),
        }
        _trim(_DATASETS, MAX_DATASETS)
    return data_id


def get_dataset(data_id: str | None) -> dict[str, Any] | None:
    """按 ID 获取数据；命中后移动到最近使用位置。"""
    if not data_id:
        return None
    with _LOCK:
        entry = _DATASETS.get(data_id)
        if entry is not None:
            _DATASETS.move_to_end(data_id)
        return entry


def save_run(payload: dict[str, Any]) -> str:
    """保存一次训练结果，返回运行 ID。"""
    run_id = _new_id()
    payload = dict(payload)
    payload["id"] = run_id
    payload["created_at"] = time.time()
    with _LOCK:
        _RUNS[run_id] = payload
        _trim(_RUNS, MAX_RUNS)
    return run_id


def get_run(run_id: str | None) -> dict[str, Any] | None:
    """按 ID 获取训练结果。"""
    if not run_id:
        return None
    with _LOCK:
        entry = _RUNS.get(run_id)
        if entry is not None:
            _RUNS.move_to_end(run_id)
        return entry


def list_runs() -> list[dict[str, Any]]:
    """返回进程内所有运行的摘要，按时间倒序（最新在前）。"""
    summaries: list[dict[str, Any]] = []
    with _LOCK:
        for run_id, run in reversed(list(_RUNS.items())):
            primary = run.get("primary_metric", "")
            label = ""
            for column in run.get("metric_columns") or []:
                if column.get("key") == primary:
                    label = column.get("label", primary)
                    break
            summaries.append(
                {
                    "id": run_id,
                    "target": run.get("target", ""),
                    "task": run.get("task", ""),
                    "filename": run.get("filename", ""),
                    "best_model": run.get("best_model", ""),
                    "best_label": run.get("best_label", ""),
                    "best_score": run.get("best_score"),
                    "primary_metric": primary,
                    "primary_label": label or primary,
                    "duration": run.get("duration"),
                    "cv_folds": run.get("cv_folds"),
                    "n_rows": run.get("n_rows"),
                    "tuned": bool(run.get("tuned")),
                    "created_at": run.get("created_at"),
                }
            )
    return summaries


def set_test_predictions(run_id: str, predictions: pd.DataFrame, filename: str) -> bool:
    """把测试集预测结果挂到已有运行记录上。"""
    with _LOCK:
        entry = _RUNS.get(run_id)
        if entry is None:
            return False
        entry["test_predictions"] = predictions
        entry["test_filename"] = filename
        return True
