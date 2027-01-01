"""Huấn luyện TransUNet theo giao thức v1.1, có dừng sớm và log chi phí."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.datasets.brats2d_dataset import BraTS2DDataset, prepare_mmap_cache
from src.eval.nifti_io import read_split
from src.models.transunet import ENCODER_NAME, build_transunet
from src.models.unetpp import SoftDiceBCELoss
from src.train.early_stopping import EarlyStopping
from src.train.train_unetpp import (
    make_grad_scaler, save_training_curves, set_seed, train_one_epoch, validate_epoch,
)
from src.train.transunet_runtime import environment_manifest, sync, training_cost, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train_transunet.yaml"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("/content/brats_npy_cache"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int, help="Seed train; không thay split bệnh nhân")
    parser.add_argument("--loss", choices=["dice_bce", "dice"], help="Ablation loss, giữ nguyên các thiết lập khác")
    parser.add_argument("--no-pretrained", action="store_true", help="Chỉ dùng khi chủ đích train từ đầu/kiểm thử")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tc, mc = cfg["training"], cfg["model"]
    if mc["name"] != "transunet" or mc["encoder_name"] != ENCODER_NAME:
        raise ValueError("Yêu cầu model transunet R50–ViT-B/16 đã chốt")
    if args.epochs is not None: tc["epochs"] = args.epochs
    if args.batch_size is not None: tc["batch_size"] = args.batch_size
    if args.seed is not None: cfg["project"]["seed"] = args.seed
    if args.no_pretrained: mc["pretrained"] = False
    if args.loss == "dice":
        cfg["loss"].update(name="dice", bce_weight=0.0, dice_weight=1.0)
    elif args.loss == "dice_bce":
        cfg["loss"].update(name="bce_plus_soft_dice", bce_weight=0.5, dice_weight=0.5)
    if tc["epochs"] < 1 or tc["batch_size"] < 1:
        raise ValueError("Epochs và batch_size phải >= 1")
    if cfg["loss"]["bce_weight"] < 0 or cfg["loss"]["dice_weight"] < 0 or (
            cfg["loss"]["bce_weight"] + cfg["loss"]["dice_weight"] <= 0):
        raise ValueError("Trọng số loss không hợp lệ")
    stopper = EarlyStopping(int(tc["early_stopping_patience"]), float(tc.get("early_stopping_min_delta", 0)))
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Thư mục kết quả đã có file; chọn thư mục run mới")
    set_seed(int(cfg["project"]["seed"]))
    split_file = Path(cfg["splits"]["splits_file"])
    train_ids, val_ids = read_split(split_file, "train"), read_split(split_file, "val")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(tc["amp"]) and device.type == "cuda"
    print(f"Thiết bị: {device} | Epochs: {tc['epochs']} | Batch: {tc['batch_size']} | AMP: {amp}")
    manifest = prepare_mmap_cache(args.data_dir, args.cache_dir, train_ids + val_ids)
    train_ds = BraTS2DDataset(args.cache_dir, manifest, train_ids, is_train=True,
        aug_cfg=cfg["augmentation"], neg_slice_ratio=float(tc["train_neg_slice_ratio"]),
        brain_only=True, seed=int(cfg["project"]["seed"]))
    val_ds = BraTS2DDataset(args.cache_dir, manifest, val_ids, is_train=False,
        neg_slice_ratio=1.0, brain_only=False, seed=int(cfg["project"]["seed"]))
    if len(train_ds) < tc["batch_size"]:
        raise ValueError("Không đủ lát cho một batch train; giảm batch_size")
    loader_options = dict(batch_size=int(tc["batch_size"]), num_workers=int(tc["num_workers"]),
                          pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, shuffle=False, **loader_options)
    model = build_transunet(int(mc["in_channels"]), int(mc["classes"]),
                           bool(mc["pretrained"]), int(cfg["data"]["image_size"])).to(device)
    lc = cfg["loss"]
    criterion = SoftDiceBCELoss(float(lc["bce_weight"]), float(lc["dice_weight"]), float(lc["dice_smooth"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tc["lr"]), weight_decay=float(tc["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(tc["epochs"]), eta_min=1e-6)
    scaler = make_grad_scaler(amp)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (args.output_dir / "splits_used.json").write_text(split_file.read_text(encoding="utf-8"), encoding="utf-8")
    write_json(args.output_dir / "environment.json", environment_manifest())
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    history, best_dice, best_epoch = [], -1.0, 0
    sync(device)
    start = time.perf_counter()
    print(f"Train: {len(train_ds)} lát / {len(train_ids)} ca | Val: {len(val_ds)} lát / {len(val_ids)} ca")
    for epoch in range(1, int(tc["epochs"]) + 1):
        sync(device)
        epoch_start = time.perf_counter()
        train_ds.resample_epoch(epoch)
        train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_options)
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, amp)
        val_loss, dice, dice_sd = validate_epoch(model, val_loader, criterion, device, amp,
                                                threshold=float(cfg["evaluation"]["threshold"]))
        stop = stopper.update(dice)
        scheduler.step()
        sync(device)
        history.append(dict(epoch=epoch, lr=float(optimizer.param_groups[0]["lr"]),
            train_loss=train_loss, val_loss=val_loss, val_dice_3d=dice, val_dice_std=dice_sd,
            sec=round(time.perf_counter() - epoch_start, 3),
            early_stop_reference=stopper.reference_score, early_stop_wait=stopper.bad_epochs))
        checkpoint = dict(epoch=epoch, model_state_dict=model.state_dict(), val_dice_3d=dice, config=cfg)
        torch.save(checkpoint, args.output_dir / "last_model.pth")
        if stopper.is_best:
            best_dice, best_epoch = dice, epoch
            torch.save(checkpoint, args.output_dir / "best_model.pth")
            print(f"  --> Lưu best_model.pth: Val Dice={dice:.5f}")
        with (args.output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        save_training_curves(history, args.output_dir / "training_curves.png")
        sync(device)
        write_json(args.output_dir / "compute_cost.json", training_cost(
            model, device, cfg, history, time.perf_counter() - start, best_epoch, best_dice))
        print(f"[Epoch {epoch:02d}/{tc['epochs']}] train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
              f"val_dice_3d={dice:.5f} ± {dice_sd:.5f} | Early stopping: {stopper.bad_epochs}/{stopper.patience}")
        if stop:
            print(f"Dừng sớm: không tăng quá {stopper.min_delta:g} so với mốc {stopper.reference_score:.5f}")
            break
    print(f"Hoàn tất. Best epoch={best_epoch}, Val Dice={best_dice:.5f}; kết quả: {args.output_dir}")


if __name__ == "__main__":
    main()
