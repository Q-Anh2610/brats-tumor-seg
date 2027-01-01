"""Train TransUNet: log trực tiếp, checkpoint đầy đủ, resume từ epoch đã lưu."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from src.datasets.brats2d_dataset import BraTS2DDataset, prepare_mmap_cache
from src.models.transunet import ENCODER_NAME, build_transunet
from src.models.unetpp import SoftDiceBCELoss
from src.train.early_stopping import EarlyStopping
from src.train.train_unetpp import make_grad_scaler, save_training_curves, set_seed, train_one_epoch, validate_epoch
from src.train.transunet_checkpoint import cpu_state, load_full, make_full, restore_rng, restore_stopper, save_atomic
from src.train.transunet_runtime import device_name, environment_manifest, sync, training_cost, write_json


def split_ids(snapshot: dict) -> tuple[list[str], list[str]]:
    seen = set()
    groups = snapshot["splits"]
    for name, ids in groups.items():
        if not isinstance(ids, list) or len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError("Split có ID trùng hoặc bệnh nhân rò rỉ giữa các tập")
        if any(not isinstance(cid, str) or Path(cid).name != cid or not cid.startswith("BraTS20_Training_") for cid in ids):
            raise ValueError("ID bệnh nhân không hợp lệ")
        if snapshot.get("counts", {}).get(name, len(ids)) != len(ids):
            raise ValueError("Số ca không khớp split")
        seen.update(ids)
    if not groups.get("train") or not groups.get("val"):
        raise ValueError("Train/validation không được rỗng")
    return groups["train"], groups["val"]


def write_history(path: Path, history: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train_transunet.yaml"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("/content/brats_npy_cache"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int, help="Seed train, không thay split")
    parser.add_argument("--loss", choices=["dice_bce", "dice"])
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--resume", type=Path, help="last_model.pth đầy đủ do code mới tạo")
    parser.add_argument("--stop-after-epoch", type=int, help="Tạm dừng sau epoch này, giữ max epochs của scheduler")
    args = parser.parse_args()
    checkpoint = load_full(args.resume) if args.resume else None
    cfg = copy.deepcopy(checkpoint["config"]) if checkpoint else yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tc, mc = cfg["training"], cfg["model"]
    if mc["name"] != "transunet" or mc["encoder_name"] != ENCODER_NAME:
        raise ValueError("Yêu cầu model TransUNet R50–ViT-B/16")
    for key, value in [("epochs", args.epochs), ("batch_size", args.batch_size)]:
        if value is not None:
            if checkpoint and value != tc[key]:
                raise ValueError(f"Không đổi {key} khi resume")
            tc[key] = value
    if args.seed is not None:
        if checkpoint and args.seed != cfg["project"]["seed"]:
            raise ValueError("Không đổi seed khi resume")
        cfg["project"]["seed"] = args.seed
    if checkpoint and (args.loss is not None or args.no_pretrained):
        raise ValueError("Không đổi loss/pretrained trong một lần resume")
    if args.no_pretrained:
        mc.update(pretrained=False, pretraining_dataset=None)
    if args.loss == "dice":
        cfg["loss"].update(name="dice", bce_weight=0.0, dice_weight=1.0)
    elif args.loss == "dice_bce":
        cfg["loss"].update(name="bce_plus_soft_dice", bce_weight=0.5, dice_weight=0.5)
    if tc["epochs"] < 1 or tc["batch_size"] < 1:
        raise ValueError("Epochs/batch_size phải >= 1")
    if args.stop_after_epoch is not None and args.stop_after_epoch < 1:
        raise ValueError("stop-after-epoch phải >= 1")
    lc = cfg["loss"]
    if any(not math.isfinite(float(lc[k])) or lc[k] < 0 for k in ["bce_weight", "dice_weight"]) or lc["bce_weight"] + lc["dice_weight"] <= 0:
        raise ValueError("Trọng số loss không hợp lệ")
    stopper = EarlyStopping(int(tc["early_stopping_patience"]), float(tc.get("early_stopping_min_delta", 0)))
    completed = int(checkpoint["epoch"]) if checkpoint else 0
    history = copy.deepcopy(checkpoint["history"]) if checkpoint else []
    snapshot = checkpoint["splits_snapshot"] if checkpoint else json.loads(Path(cfg["splits"]["splits_file"]).read_text(encoding="utf-8"))
    train_ids, val_ids = split_ids(snapshot)
    if checkpoint:
        restore_stopper(stopper, checkpoint["early_stopping_state"])
        if completed >= tc["epochs"] or stopper.bad_epochs >= stopper.patience:
            print(f"Checkpoint đã hoàn thành ở epoch {completed}; không train lại.", flush=True)
            return
    same_run = bool(args.resume and args.resume.resolve() == (args.output_dir / "last_model.pth").resolve())
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not same_run:
        raise RuntimeError("Thư mục đã có file. Dùng --resume với last_model.pth của run này hoặc chọn run mới")
    if args.stop_after_epoch is not None and completed >= args.stop_after_epoch:
        print("Đã đạt stop-after-epoch; bỏ tham số này khi muốn train tiếp.", flush=True)
        return
    set_seed(int(cfg["project"]["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(tc["amp"]) and device.type == "cuda"
    print(f"Thiết bị: {device} | Epoch bắt đầu: {completed + 1}/{tc['epochs']} | Batch: {tc['batch_size']} | AMP: {amp}", flush=True)
    print("Đang chuẩn bị cache và dữ liệu...", flush=True)
    manifest = prepare_mmap_cache(args.data_dir, args.cache_dir, train_ids + val_ids)
    train_ds = BraTS2DDataset(args.cache_dir, manifest, train_ids, is_train=True,
        aug_cfg=cfg["augmentation"], neg_slice_ratio=float(tc["train_neg_slice_ratio"]), brain_only=True, seed=int(cfg["project"]["seed"]))
    val_ds = BraTS2DDataset(args.cache_dir, manifest, val_ids, is_train=False,
        neg_slice_ratio=1.0, brain_only=False, seed=int(cfg["project"]["seed"]))
    if len(train_ds) < tc["batch_size"]:
        raise ValueError("Không đủ lát cho một batch; giảm batch_size")
    loader_options = dict(batch_size=int(tc["batch_size"]), num_workers=int(tc["num_workers"]), pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, shuffle=False, **loader_options)
    print("Đang tạo model/nạp encoder; lần đầu có thể cần tải pretrained...", flush=True)
    model = build_transunet(int(mc["in_channels"]), int(mc["classes"]),
        bool(mc["pretrained"]) and checkpoint is None, int(cfg["data"]["image_size"])).to(device)
    criterion = SoftDiceBCELoss(float(lc["bce_weight"]), float(lc["dice_weight"]), float(lc["dice_smooth"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tc["lr"]), weight_decay=float(tc["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(tc["epochs"]), eta_min=1e-6)
    scaler = make_grad_scaler(amp)
    best_weights, best_epoch, best_dice = None, 0, -1.0
    parent_cost = {}
    if checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        best_weights = checkpoint["best_model_state_dict"]
        best_epoch, best_dice = int(checkpoint["best_epoch"]), float(checkpoint["best_dice"])
        parent_cost = checkpoint.get("cumulative_cost", {})
        cost_file = args.resume.parent / "compute_cost.json"
        if cost_file.is_file():
            logged = json.loads(cost_file.read_text(encoding="utf-8"))
            if logged.get("epochs_completed") == completed and logged.get("model_name") == "transunet_r50_vit_b16":
                parent_cost = logged
        restore_rng(checkpoint["rng_state"])
        del checkpoint
        print(f"Đã phục hồi optimizer, scheduler, AMP và Early Stopping. Tiếp tục epoch {completed + 1}.", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    write_json(args.output_dir / "splits_used.json", snapshot)
    write_json(args.output_dir / f"environment_epoch_{completed + 1:04d}.json", environment_manifest())
    if not (args.output_dir / "environment.json").exists():
        write_json(args.output_dir / "environment.json", environment_manifest())
    if history:
        write_history(args.output_dir / "training_history.csv", history)
    if best_weights is not None:
        save_atomic(dict(epoch=best_epoch, model_state_dict=best_weights, val_dice_3d=best_dice, config=cfg), args.output_dir / "best_model.pth")
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    base_seconds = float(parent_cost.get("total_train_sec", 0.0))
    previous_peak = parent_cost.get("peak_vram_mb")
    if not math.isfinite(base_seconds) or base_seconds < 0:
        raise ValueError("Thời gian trong checkpoint không hợp lệ")
    sync(device)
    start = time.perf_counter()

    def report(status):
        value = training_cost(model, device, cfg, history, base_seconds + time.perf_counter() - start, best_epoch, best_dice)
        if previous_peak is not None:
            value["peak_vram_mb"] = max(previous_peak, value["peak_vram_mb"] or 0)
        value.update(training_status=status,
            resume_count=int(parent_cost.get("resume_count", 0)) + int(args.resume is not None),
            resume_source=str(args.resume) if args.resume else None, start_epoch_this_session=completed + 1,
            epochs_this_session=len(history) - completed,
            total_time_scope="completed epoch sessions incl checkpoint/CSV/plot writes; excludes setup, downtime and lost partial epochs",
            resume_determinism_note="Restores recorded RNG; worker/augmentation RNG and hardware can affect bitwise reproducibility")
        previous_devices = parent_cost.get("training_gpu_names", [parent_cost["gpu_name"]] if parent_cost.get("gpu_name") else [])
        value["training_gpu_names"] = sorted(set(previous_devices + [device_name(device)]))
        value["training_peak_vram_scope"] = "maximum recorded PyTorch allocated peak over completed sessions; see training_gpu_names"
        return value

    if not args.resume:
        print("Đang lưu checkpoint khởi đầu để có thể resume ngay từ epoch 1...", flush=True)
        save_atomic(make_full(model, optimizer, scheduler, scaler, stopper, epoch=0, config=cfg,
            history=[], splits_snapshot=snapshot, best_weights=None, best_epoch=0, best_dice=-1.0,
            cumulative_cost=report("running")), args.output_dir / "last_model.pth")
    print(f"Train: {len(train_ds)} lát / {len(train_ids)} ca | Val: {len(val_ds)} lát / {len(val_ids)} ca", flush=True)
    for epoch in range(completed + 1, int(tc["epochs"]) + 1):
        sync(device)
        epoch_start = time.perf_counter()
        print(f"\nBắt đầu epoch {epoch:02d}/{tc['epochs']} | lr={optimizer.param_groups[0]['lr']:.3e}", flush=True)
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
        print(f"[Epoch {epoch:02d}/{tc['epochs']}] train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
              f"val_dice_3d={dice:.5f} ± {dice_sd:.5f} | Early stopping: {stopper.bad_epochs}/{stopper.patience} "
              f"({history[-1]['sec']:.1f}s)", flush=True)
        optimizer.zero_grad(set_to_none=True)
        if stopper.is_best:
            best_dice, best_epoch = dice, epoch
            best_weights = cpu_state(model)
            save_atomic(dict(epoch=epoch, model_state_dict=best_weights, val_dice_3d=dice, config=cfg), args.output_dir / "best_model.pth")
            print(f"  --> Đã lưu best_model.pth (epoch {epoch}, Dice={dice:.5f})", flush=True)
        write_history(args.output_dir / "training_history.csv", history)
        save_training_curves(history, args.output_dir / "training_curves.png")
        paused = args.stop_after_epoch is not None and epoch >= args.stop_after_epoch
        status = "early_stopped" if stop else "completed" if epoch == tc["epochs"] else "paused" if paused else "running"
        print("Đang lưu last_model.pth đầy đủ (model + optimizer + trạng thái resume)...", flush=True)
        save_atomic(make_full(model, optimizer, scheduler, scaler, stopper, epoch=epoch, config=cfg,
            history=history, splits_snapshot=snapshot, best_weights=best_weights, best_epoch=best_epoch,
            best_dice=best_dice, cumulative_cost=report(status)), args.output_dir / "last_model.pth")
        write_json(args.output_dir / "compute_cost.json", report(status))
        print(f"Đã lưu đầy đủ epoch {epoch}. Có thể resume từ epoch {epoch + 1} nếu bị ngắt.", flush=True)
        if stop or paused:
            print("Dừng sớm theo validation." if stop else "Tạm dừng có kế hoạch; dùng --resume để chạy tiếp.", flush=True)
            break
    print(f"Hoàn tất phiên chạy. Best epoch={best_epoch}, Val Dice={best_dice:.5f}; kết quả: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
