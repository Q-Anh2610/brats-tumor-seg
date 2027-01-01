"""Ghi chi phí tính toán và môi trường thí nghiệm TransUNet."""

from __future__ import annotations

import importlib.metadata
import json
import math
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def device_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def environment_manifest() -> dict:
    versions = {}
    for package in ["torch", "torchvision", "timm", "numpy", "albumentations",
                    "segmentation-models-pytorch", "nibabel", "scipy"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"created_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(), "versions": versions, "git_commit": commit}


def training_cost(model: torch.nn.Module, device: torch.device, cfg: dict,
                  history: list[dict], total_seconds: float, best_epoch: int,
                  best_dice: float) -> dict:
    times = [r["sec"] for r in history]
    return {
        "model_name": "transunet_r50_vit_b16", "encoder_name": cfg["model"]["encoder_name"],
        "pretrained": cfg["model"]["pretrained"],
        "pretraining_dataset": "ImageNet-21k" if cfg["model"]["pretrained"] else None,
        "params": sum(p.numel() for p in model.parameters()),
        "total_params": sum(p.numel() for p in model.parameters()),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / 2**20, 2) if device.type == "cuda" else None,
        "training_peak_vram_scope": "peak PyTorch allocated memory during train + validation, not reserved/device-total memory",
        "gpu_name": device_name(device), "batch_size": cfg["training"]["batch_size"],
        "seed": cfg["project"]["seed"], "amp": cfg["training"]["amp"] and device.type == "cuda",
        "epochs_completed": len(history), "best_epoch": best_epoch,
        "best_val_dice_3d": best_dice, "total_train_sec": round(total_seconds, 3),
        "sec_per_epoch": round(sum(times) / len(times), 3) if times else None,
        "avg_sec_per_epoch": round(sum(times) / len(times), 3) if times else None,
        "infer_sec_per_case": None,
        "epoch_time_scope": "train + validation; CUDA synchronized; excludes checkpoint/plot writes",
        "total_time_scope": "epoch loop including checkpoint/CSV/plot writes; excludes model load/cache creation",
        "loss": cfg["loss"], "early_stopping_min_delta": cfg["training"].get("early_stopping_min_delta", 0),
    }


def merge_inference_cost(training: dict, inference: dict) -> dict:
    """Bổ sung số đo inference, giữ nguyên GPU/batch/VRAM của lần train."""
    if training.get("model_name") != "transunet_r50_vit_b16":
        raise ValueError("compute_cost.json không thuộc TransUNet")
    seconds = float(inference["infer_sec_per_case"])
    if not math.isfinite(seconds) or seconds < 0 or inference["n_cases"] < 1:
        raise ValueError("Số đo inference không hợp lệ")
    result = dict(training)
    result.update(
        infer_sec_per_case=seconds,
        inference_gpu_name=inference["gpu_name"],
        inference_batch_size=inference["batch_size"],
        inference_n_cases=inference["n_cases"],
        inference_peak_vram_mb=inference["infer_peak_vram_mb"],
        inference_time_scope=inference["inference_time_scope"],
        inference_save_features=inference["save_features"],
    )
    return result
