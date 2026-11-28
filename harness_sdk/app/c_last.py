"""C 包：只训练末层（输出层 w2/b2），隐藏层冻结。

依据平台答疑（2026-11-28，Brill）：
「从官方初始检查点起步，后续每轮以平台交给该轮的父检查点为准。只更新末层或少量
隐藏层，可以构成真实续训，需如实记录更新了哪些参数。」

本模块只更新 w2/b2，w1/b1 逐字节保持父检查点原值；输入仍用父检查点自带的
mean/scale 标准化（不改推理口径）。报告里用 ``updated_params`` 如实披露。
"""

import io
import json
import math
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np

from baselines.data import read_dataset
from baselines.model import Model, checkpoint_digest

DEFAULT_EPOCHS = 300
DEFAULT_LR = 0.002
MIN_PRED_STD = 1.0
UPDATED_PARAMS = ("w2", "b2")


def _nasa(predicted, y):
    """官方 PHM08 评分（只用于记录与接受判定）。"""
    d = np.asarray(predicted, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    return float(np.sum(np.where(d > 0, np.exp(d / 10.0) - 1, np.exp(-d / 13.0) - 1)))


def _metrics(model, x, y):
    predicted = model.predict(x)
    error = predicted - y
    return {
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "nasa_score": _nasa(predicted, y),
        "pred_std": float(np.std(predicted)),
    }


def _snapshot(model):
    return {
        "params": {name: np.array(model.params[name], copy=True) for name in UPDATED_PARAMS},
        "first": {name: np.array(model.first[name], copy=True) for name in UPDATED_PARAMS},
        "second": {name: np.array(model.second[name], copy=True) for name in UPDATED_PARAMS},
        "steps": int(model.meta["steps"]),
        "epochs": int(model.meta["epochs"]),
    }


def _restore(model, snap):
    for name in UPDATED_PARAMS:
        model.params[name] = np.array(snap["params"][name], copy=True)
        model.first[name] = np.array(snap["first"][name], copy=True)
        model.second[name] = np.array(snap["second"][name], copy=True)
    model.meta["steps"] = int(snap["steps"])
    model.meta["epochs"] = int(snap["epochs"])


def _fit_epoch(model, x, y):
    """与官方 Model.fit 同一套 Adam/裁剪/epoch 打乱，只更新末层。"""
    x = model.normalized(x)
    if y.shape != (len(x),):
        raise ValueError("target shape mismatch")
    if model.meta["task"] != "regression":
        raise ValueError("c_last 只用于回归包")
    target = (y - model.meta["target_mean"]) / model.meta["target_scale"]
    batch_size = int(model.meta["batch_size"])
    learning_rate = float(model.meta["learning_rate"])
    rng = np.random.default_rng(np.random.SeedSequence([model.meta["seed"], model.meta["epochs"]]))
    order = rng.permutation(len(x))
    loss_sum = 0.0
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        batch, expected = x[indices], target[indices]
        hidden = np.tanh(batch @ model.params["w1"] + model.params["b1"])
        logits = hidden @ model.params["w2"] + model.params["b2"]
        error = logits[:, 0] - expected
        loss_sum += float(np.sum(error ** 2))
        delta = (2 * error / len(indices))[:, None]
        gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
        norm = math.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
        if not math.isfinite(norm):
            raise ValueError("nonfinite gradient")
        model.meta["steps"] += 1
        for name, gradient in gradients.items():
            gradient *= min(1.0, 5.0 / max(norm, 1e-12))
            model.first[name] = .9 * model.first[name] + .1 * gradient
            model.second[name] = .999 * model.second[name] + .001 * gradient ** 2
            first = model.first[name] / (1 - .9 ** model.meta["steps"])
            second = model.second[name] / (1 - .999 ** model.meta["steps"])
            model.params[name] -= learning_rate * first / (np.sqrt(second) + 1e-8)
    model.meta["epochs"] += 1
    return loss_sum / len(x)


def train_run(profile, train_path, validation_path, output, *, resume=None, epochs=None,
              learning_rate=None, batch_size=None, seed=None, stage_id="baseline",
              keep_best=True, min_pred_std=MIN_PRED_STD, label_provenance=None):
    """与官方 train_run 同签名同产物；只更新末层。"""
    output = Path(output)
    if output.exists():
        raise ValueError("output must be a new directory; previous rounds are never overwritten")
    if not resume:
        raise ValueError("c_last 必须从父检查点续训（resume 不能为空）")

    here = Path(__file__).resolve().parent
    config = json.loads((here / "baselines" / "configs" / ("%s.json" % profile)).read_bytes())
    if config.get("task") != "regression":
        raise ValueError("c_last 只用于回归包")

    train = read_dataset(train_path, "regression", [])
    validation = read_dataset(validation_path, "regression", [], train["paths"])
    if set(train["ids"]) & set(validation["ids"]):
        raise ValueError("training and validation sample IDs overlap")
    if train["x"].shape[1] != len(train["paths"]):
        raise ValueError("feature width mismatch")

    parent = checkpoint_digest(resume)
    model = Model.load(resume)
    if learning_rate is not None:
        model.meta["learning_rate"] = float(learning_rate)
    if batch_size is not None:
        model.meta["batch_size"] = int(batch_size)
    if seed is not None:
        model.meta["seed"] = int(seed)
    model.meta["profile"] = profile
    model.meta["target_unit"] = config.get("target_unit", "unit")
    model.validate()

    hidden_header = {name: np.array(model.params[name], copy=True) for name in ("w1", "b1")}
    before = _metrics(model, validation["x"], validation["y"])

    epochs = DEFAULT_EPOCHS if epochs is None else int(epochs)
    if not 1 <= epochs <= 10000:
        raise ValueError("epochs must be in 1..10000")

    initial_steps, initial_epochs = int(model.meta["steps"]), int(model.meta["epochs"])
    started = time.monotonic()

    best = _snapshot(model)
    best_metrics = dict(before)
    best_epoch = initial_epochs
    records = []
    for _ in range(epochs):
        _fit_epoch(model, train["x"], train["y"])
        current = _metrics(model, validation["x"], validation["y"])
        records.append({"epoch": int(model.meta["epochs"]), "step": int(model.meta["steps"]),
                        "validation": {"mae": current["mae"], "rmse": current["rmse"],
                                       "nasa_score": current["nasa_score"],
                                       "pred_std": current["pred_std"]}})
        better = current["rmse"] < best_metrics["rmse"] - 1e-12
        equal_but_nasa_better = (abs(current["rmse"] - best_metrics["rmse"]) <= 1e-12
                                 and current["nasa_score"] < best_metrics["nasa_score"])
        if better or equal_but_nasa_better:
            best, best_metrics, best_epoch = _snapshot(model), dict(current), int(model.meta["epochs"])

    final = _metrics(model, validation["x"], validation["y"])
    if keep_best:
        _restore(model, best)
    kept = _metrics(model, validation["x"], validation["y"])
    collapsed = kept["pred_std"] < float(min_pred_std)

    for name in ("w1", "b1"):
        if not np.array_equal(model.params[name], hidden_header[name]):
            raise ValueError("hidden layer changed in c_last; that is a bug")
    model.meta["best_epoch"] = int(best_epoch)
    model.meta["best_validation_rmse"] = float(best_metrics["rmse"])
    model.meta["updated_params"] = list(UPDATED_PARAMS)
    model.validate()

    output.mkdir(parents=True)
    model.save(output / "checkpoint.npz")
    elapsed = time.monotonic() - started
    report = {
        "format": "contest.cpu-baseline-report.v1",
        "profile": profile,
        "task": "regression",
        "purpose": "development_reference",
        "official_scoring_ready": False,
        "device": "cpu",
        "stage_id": stage_id,
        "seed": int(model.meta["seed"]),
        "parameter_count": int(model.meta["parameter_count"]),
        "input_features": len(model.meta["paths"]),
        "train_rows": int(len(train["x"])),
        "validation_rows": int(len(validation["x"])),
        "train_sha256": train["sha256"],
        "validation_sha256": validation["sha256"],
        "parent_checkpoint_sha256": parent,
        "checkpoint_sha256": checkpoint_digest(output / "checkpoint.npz"),
        "initial_steps": initial_steps,
        "final_steps": int(model.meta["steps"]),
        "initial_epochs": initial_epochs,
        "final_epochs": int(model.meta["epochs"]),
        "training_seconds": round(elapsed, 3),
        "learning_rate": float(model.meta["learning_rate"]),
        "batch_size": int(model.meta["batch_size"]),
        "validation_before": {"mae": before["mae"], "rmse": before["rmse"],
                              "nasa_score": before["nasa_score"]},
        "validation_after": {"mae": kept["mae"], "rmse": kept["rmse"],
                             "nasa_score": kept["nasa_score"]},
        "validation_final_epoch": {"mae": final["mae"], "rmse": final["rmse"],
                                   "nasa_score": final["nasa_score"]},
        "kept_best_epoch": int(best_epoch),
        "trainer": "c_last",
        "updated_params": list(UPDATED_PARAMS),
        "frozen_params": ["w1", "b1"],
        "guard": {"collapsed": bool(collapsed), "pred_std": float(kept["pred_std"]),
                  "min_pred_std": float(min_pred_std)},
    }
    if label_provenance is not None:
        report["label_provenance"] = label_provenance
    (output / "training.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    with (output / "history.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(dict(record, stage_id=stage_id, seed=report["seed"]),
                                    sort_keys=True) + "\n")
    return report
