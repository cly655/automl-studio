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
MAX_RUNS = 8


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


def set_test_predictions(run_id: str, predictions: pd.DataFrame, filename: str) -> bool:
    """把测试集预测结果挂到已有运行记录上。"""
    with _LOCK:
        entry = _RUNS.get(run_id)
        if entry is None:
            return False
        entry["test_predictions"] = predictions
        entry["test_filename"] = filename
        return True
