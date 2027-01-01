"""Suy luận TransUNet theo lát, khôi phục NIfTI 3D và ghi thời gian suy luận."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from tqdm import tqdm

from src.datasets.brats2d_dataset import prepare_mmap_cache
from src.eval.nifti_io import read_split
from src.models.transunet import build_transunet
from src.train.predict_3d import restore_case_probabilities_to_orig_grid
from src.train.transunet_runtime import device_name, environment_manifest, sync, write_json


def collect_cases(data_dir: Path, dataset: str, splits: Path, split_name: str,
                  case_id: str | None = None) -> tuple[list[str], dict[str, str]]:
    """BraTS 2020 dùng split cố định; Africa dùng index.json, không đưa vào train."""
    groups = {}
    if dataset == "brats2020":
        ids = read_split(splits, split_name)
    else:
        records = json.loads((data_dir / "index.json").read_text(encoding="utf-8"))
        ids = [r["case_id"] for r in records]
        groups = {r["case_id"]: r["group"] for r in records}
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Danh sách ca rỗng hoặc có ID trùng")
    if any(not isinstance(cid, str) or Path(cid).name != cid or '/' in cid or '\\' in cid for cid in ids):
        raise ValueError("ID ca không hợp lệ")
    if case_id:
        if case_id not in ids:
            raise ValueError("case-id không thuộc tập được yêu cầu")
        ids = [case_id]
    missing = [cid for cid in ids if not (data_dir / "cases" / f"{cid}.npz").is_file()
               or not (data_dir / "metadata" / f"{cid}.json").is_file()]
    if missing:
        raise FileNotFoundError(f"Thiếu NPZ/metadata: {missing[:10]}")
    return ids, groups


@torch.no_grad()
def predict_case(model, images, brain_slices, device, batch_size, save_features=False):
    probabilities, feature_sum, feature_count = [], None, 0
    for start in range(0, len(images), batch_size):
        end = min(start + batch_size, len(images))
        x = torch.from_numpy(np.array(images[start:end], dtype=np.float32)).to(device)
        if save_features:
            logits, features = model.forward_with_features(x)
            selected = np.asarray(brain_slices[start:end], dtype=bool)
            if selected.any():
                current = features.cpu().numpy()[selected].sum(0, dtype=np.float64)
                feature_sum = current if feature_sum is None else feature_sum + current
                feature_count += int(selected.sum())
        else:
            logits = model(x)
        probabilities.append(torch.sigmoid(logits).squeeze(1).cpu().numpy())
    vector = feature_sum / feature_count if feature_count else None
    return np.concatenate(probabilities, axis=0), vector


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, default=Path("/content/brats_npy_cache"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--splits", type=Path, default=Path("configs/splits.json"))
    p.add_argument("--split-name", choices=["train", "val", "test"], default="test")
    p.add_argument("--dataset", choices=["brats2020", "africa"], default="brats2020")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--case-id", help="Kiểm thử một ca; manifest đánh dấu subset")
    p.add_argument("--save-features", action="store_true", help="Xuất vector encoder theo ca để làm PCA/t-SNE")
    p.add_argument("--compute-cost", type=Path, help="File compute_cost.json cần bổ sung số liệu inference")
    a = p.parse_args()
    if a.batch_size < 1: p.error("batch-size phải >= 1")
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        p.error("Thư mục dự đoán đã có file; chọn thư mục mới")
    ids, groups = collect_cases(a.data_dir, a.dataset, a.splits, a.split_name, a.case_id)
    # Chỉ nạp checkpoint do bạn tạo hoặc nguồn tin cậy (có chứa cấu hình Python).
    checkpoint = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    if cfg["model"]["name"] != "transunet":
        raise ValueError("Checkpoint không thuộc TransUNet")
    threshold = float(cfg["evaluation"]["threshold"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_transunet(int(cfg["model"]["in_channels"]), int(cfg["model"]["classes"]),
                           pretrained=False, image_size=int(cfg["data"]["image_size"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint
    model.to(device).eval()
    manifest = prepare_mmap_cache(a.data_dir, a.cache_dir, ids)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rows, features, timings = [], [], []
    # Warm-up một lát trước khi đo thời gian, không ảnh hưởng trọng số.
    first = np.load(a.cache_dir / f"{ids[0]}_img.npy", mmap_mode="r")
    with torch.no_grad(): model(torch.from_numpy(np.array(first[:1], dtype=np.float32)).to(device))
    sync(device)
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    for cid in tqdm(ids, desc=f"TransUNet predict {a.dataset}"):
        meta = json.loads((a.data_dir / "metadata" / f"{cid}.json").read_text(encoding="utf-8"))
        images = np.load(a.cache_dir / f"{cid}_img.npy", mmap_mode="r")
        masks = np.load(a.cache_dir / f"{cid}_msk.npy", mmap_mode="r")
        sync(device)
        start = time.perf_counter()
        probabilities, vector = predict_case(model, images, manifest[cid]["slice_has_brain"],
                                               device, a.batch_size, a.save_features)
        sync(device)
        seconds = time.perf_counter() - start
        timings.append(seconds)
        native = restore_case_probabilities_to_orig_grid(probabilities, meta)
        pred = (native >= threshold).astype(np.uint8)
        nii = nib.Nifti1Image(pred, np.asarray(meta["orig_affine"], dtype=np.float64))
        nii.set_data_dtype(np.uint8)
        nii.header.set_xyzt_units("mm")
        nib.save(nii, str(a.out_dir / f"{cid}_pred_wt.nii.gz"))
        quick_pred, gt = probabilities >= threshold, np.asarray(masks) > 0
        denominator = int(quick_pred.sum()) + int(gt.sum())
        quick_dice = 2 * int(np.logical_and(quick_pred, gt).sum()) / denominator if denominator else 1.0
        rows.append(dict(case_id=cid, group=groups.get(cid, "BraTS2020"),
            pred_voxels_orig=int(pred.sum()), pred_empty=int(not pred.any()),
            quick_dice_224=quick_dice, infer_sec=seconds))
        if a.save_features:
            if vector is None: raise ValueError(f"{cid}: không có lát não để trích đặc trưng")
            features.append(dict(case_id=cid, dataset=a.dataset, group=groups.get(cid, "BraTS2020"),
                                 **{f"f{i:03d}": float(v) for i, v in enumerate(vector)}))
    label = "africa" if a.dataset == "africa" else a.split_name
    for filename, data in [(f"pred_summary_{label}.csv", rows), (f"encoder_features_{label}.csv", features)]:
        if data:
            with (a.out_dir / filename).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    info = environment_manifest()
    info.update(dataset=a.dataset, split_name=label, subset=bool(a.case_id), n_cases=len(ids),
        case_ids=ids, checkpoint=str(a.checkpoint), gpu_name=device_name(device),
        batch_size=a.batch_size, save_features=a.save_features,
        infer_sec_per_case=sum(timings)/len(timings),
        infer_peak_vram_mb=torch.cuda.max_memory_allocated(device)/2**20 if device.type == "cuda" else None,
        inference_time_scope="all slices incl CPU/GPU transfer and optional features; excludes warmup, restore, NIfTI writes",
        feature_scope="mean of brain-slice encoder vectors; ground truth not used for slice selection")
    write_json(a.out_dir / "inference_cost.json", info)
    cost_path = a.compute_cost or a.checkpoint.parent / "compute_cost.json"
    # Chỉ cập nhật chi phí chính thức khi chạy đủ split test, không dùng lần thử một ca/Africa.
    if cost_path.exists() and not a.case_id and a.dataset == "brats2020" and a.split_name == "test":
        cost = json.loads(cost_path.read_text(encoding="utf-8"))
        if cost.get("model_name") != "transunet_r50_vit_b16":
            raise ValueError("compute_cost.json không thuộc TransUNet")
        cost.update(infer_sec_per_case=info["infer_sec_per_case"], inference_gpu_name=info["gpu_name"],
                    inference_batch_size=a.batch_size, inference_n_cases=len(ids),
                    inference_time_scope=info["inference_time_scope"])
        write_json(cost_path, cost)
    print(f"Đã xuất {len(ids)} mask 3D, đơn vị mm. Dice 224 chỉ dùng kiểm tra nhanh.")
    print("Chạy src.eval.evaluate với NIfTI gốc để có Dice/IoU/HD95 chính thức trên BraTS 2020.")


if __name__ == "__main__":
    main()
