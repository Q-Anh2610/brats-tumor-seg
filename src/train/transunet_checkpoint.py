"""Checkpoint đầy đủ tại ranh giới epoch cho TransUNet, ghi thay thế an toàn."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch

from src.train.early_stopping import EarlyStopping

FORMAT_VERSION = 2
FULL_KEYS = {
    "optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict", "early_stopping_state",
    "rng_state", "history", "splits_snapshot", "best_model_state_dict", "best_epoch", "best_dice",
}


def save_atomic(value: dict, destination: Path) -> None:
    """Giữ checkpoint trước nếu lần ghi mới bị ngắt; chỉ đổi tên khi ghi xong."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        torch.save(value, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def cpu_state(model: torch.nn.Module) -> dict:
    """Giữ bản độc lập của best weights, không thay đổi khi optimizer chạy tiếp."""
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def capture_rng() -> dict:
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None and torch.cuda.is_available():
        if len(state["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
        else:
            print("Số GPU khác checkpoint; RNG CUDA không được phục hồi nguyên trạng.", flush=True)


def stopper_state(stopper: EarlyStopping) -> dict:
    return {key: getattr(stopper, key) for key in [
        "patience", "min_delta", "best_score", "reference_score", "bad_epochs", "is_best",
    ]}


def restore_stopper(stopper: EarlyStopping, state: dict) -> None:
    if stopper.patience != state["patience"] or stopper.min_delta != state["min_delta"]:
        raise ValueError("Không đổi patience/min_delta trong một lần resume")
    if not isinstance(state["bad_epochs"], int) or state["bad_epochs"] < 0:
        raise ValueError("Bộ đếm Early Stopping không hợp lệ")
    for key in ["best_score", "reference_score"]:
        if state[key] is not None and not math.isfinite(float(state[key])):
            raise ValueError("Trạng thái Early Stopping không hợp lệ")
    for key in ["best_score", "reference_score", "bad_epochs", "is_best"]:
        setattr(stopper, key, state[key])


def load_full(path: Path) -> dict:
    # Chỉ dùng checkpoint của mình hoặc nguồn tin cậy: chứa optimizer và RNG Python.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    missing = FULL_KEYS - checkpoint.keys()
    if checkpoint.get("checkpoint_format") != FORMAT_VERSION or missing:
        raise ValueError(
            "Checkpoint cũ chỉ có trọng số, không thể resume đầy đủ. "
            "Dùng thư mục mới để train lại; không tự giả lập optimizer cũ. "
            f"Trường còn thiếu: {sorted(missing)}"
        )
    epoch = int(checkpoint["epoch"])
    if epoch < 0 or [int(r["epoch"]) for r in checkpoint["history"]] != list(range(1, epoch + 1)):
        raise ValueError("Lịch sử checkpoint không liên tục hoặc không khớp epoch")
    if epoch > 0 and checkpoint["best_model_state_dict"] is None:
        raise ValueError("Checkpoint thiếu bản trọng số tốt nhất đã ghi")
    return checkpoint


def make_full(model, optimizer, scheduler, scaler, stopper, *, epoch, config,
              history, splits_snapshot, best_weights, best_epoch, best_dice,
              cumulative_cost) -> dict:
    return dict(
        checkpoint_format=FORMAT_VERSION, epoch=epoch, config=config,
        model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
        scheduler_state_dict=scheduler.state_dict(), scaler_state_dict=scaler.state_dict(),
        early_stopping_state=stopper_state(stopper), rng_state=capture_rng(),
        history=history, splits_snapshot=splits_snapshot, best_model_state_dict=best_weights,
        best_epoch=best_epoch, best_dice=best_dice, val_dice_3d=history[-1]["val_dice_3d"] if history else None,
        cumulative_cost=cumulative_cost,
    )
