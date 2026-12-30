"""Suy luận lát 2D/2.5D và khôi phục mask 3D về lưới gốc <case_id>_pred_wt.nii.gz theo Quy ước v1.1 Mục 9."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import nibabel as nib
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.datasets.brats25d_dataset import extract_25d_stack, prepare_mmap_cache
from src.models.unetpp import build_unetpp_2d


def restore_case_probabilities_to_orig_grid(
    probs_224: np.ndarray,
    meta: dict,
) -> np.ndarray:
    """
    Khôi phục bản đồ xác suất [Z, 224, 224] về lưới không gian gốc (trước khi áp ngưỡng 0.5).
    Thứ tự Quy ước v1.1:
      224x224 -> resize bilinear về padded_shape_xy -> bỏ padding -> đặt vào crop_bbox
      của ras_shape -> ghép theo Z -> đảo phép đổi hướng về orig_shape.
    """
    padded_h, padded_w = [int(v) for v in meta["padded_shape_xy"]]
    pad_xy = meta["pad_xy"]
    x_before = int(pad_xy["x_before"])
    x_after = int(pad_xy["x_after"])
    y_before = int(pad_xy["y_before"])
    y_after = int(pad_xy["y_after"])

    bbox = meta["crop_bbox"]
    x_start, x_end = int(bbox["x_start"]), int(bbox["x_end"])
    y_start, y_end = int(bbox["y_start"]), int(bbox["y_end"])
    ras_shape = tuple(int(v) for v in meta["ras_shape"])
    orig_shape = tuple(int(v) for v in meta["orig_shape"])

    # 1. Nội suy bilinear từ 224x224 về padded_shape_xy
    t = torch.from_numpy(probs_224).unsqueeze(1).float()  # [Z, 1, 224, 224]
    t_padded = F.interpolate(t, size=(padded_h, padded_w), mode="bilinear", align_corners=False)
    arr_padded = t_padded.squeeze(1).numpy()  # [Z, padded_h, padded_w]

    # 2. Bỏ padding (tránh lỗi slice [:-0] khi after == 0)
    x_slice_end = padded_h - x_after
    y_slice_end = padded_w - y_after
    arr_crop = arr_padded[:, x_before:x_slice_end, y_before:y_slice_end]  # [Z, crop_h, crop_w]

    # 3. Đặt lại vào vùng crop của volume RAS+ (ngoài vùng crop đặt xác suất 0)
    prob_ras = np.zeros(ras_shape, dtype=np.float32)
    prob_ras[x_start:x_end, y_start:y_end, :] = np.transpose(arr_crop, (1, 2, 0))

    # 4. Đảo phép đổi hướng từ RAS+ về lưới gốc
    orig_affine = np.array(meta["orig_affine"], dtype=np.float64)
    orig_ornt = io_orientation(orig_affine)
    ras_ornt_target = axcodes2ornt(("R", "A", "S"))
    inv_ornt = ornt_transform(ras_ornt_target, orig_ornt)
    prob_orig = apply_orientation(prob_ras, inv_ornt)

    if prob_orig.shape != orig_shape:
        raise RuntimeError(f"{meta['case_id']}: Shape sau khôi phục {prob_orig.shape} != {orig_shape}")

    return prob_orig


@torch.no_grad()
def predict_case_probs(
    model: torch.nn.Module,
    img_mmap: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
    num_slices: int = 1,
) -> np.ndarray:
    """Dự đoán toàn bộ Z lát của 1 ca (2D hoặc 2.5D) -> bản đồ xác suất [Z, 224, 224]."""
    num_z = int(img_mmap.shape[0])
    probs_list = []
    for start in range(0, num_z, batch_size):
        end = min(start + batch_size, num_z)
        if num_slices == 1:
            arr = np.array(img_mmap[start:end], dtype=np.float32)
        else:
            arr = np.stack(
                [extract_25d_stack(img_mmap, z, num_slices) for z in range(start, end)],
                axis=0,
            )
        batch = torch.from_numpy(arr).to(device)
        logits = model(batch)
        probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
        probs_list.append(probs)
    return np.concatenate(probs_list, axis=0)


def resolve_case_ids(
    data_dir: Path,
    splits_path: Path | None,
    split_name: str,
    all_cases: bool,
) -> tuple[list[str], str]:
    """Lấy danh sách case_id từ splits.json hoặc toàn bộ metadata/*.json (dùng cho BraTS-Africa)."""
    if all_cases:
        meta_dir = data_dir / "metadata"
        if not meta_dir.is_dir():
            raise FileNotFoundError(f"Không tìm thấy thư mục metadata: {meta_dir}")
        case_ids = sorted(p.stem for p in meta_dir.glob("*.json"))
        if not case_ids:
            raise ValueError(f"Không tìm thấy file .json nào trong {meta_dir}")
        return case_ids, "all"

    if splits_path is None or not splits_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file splits: {splits_path}")
    splits_data = json.loads(splits_path.read_text(encoding="utf-8"))
    case_ids = splits_data["splits"][split_name]
    return case_ids, split_name


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dự đoán và khôi phục mask 3D cho tập test/val (BraTS 2020) hoặc toàn bộ tập ngoài nguồn (BraTS-Africa)"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="Thư mục chứa cases/ và metadata/")
    parser.add_argument("--cache-dir", type=Path, default=Path("/content/brats_npy_cache"))
    parser.add_argument("--splits", type=Path, default=Path("configs/splits.json"))
    parser.add_argument("--split-name", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument(
        "--all-cases",
        action="store_true",
        help="Dự đoán toàn bộ ca có trong <data-dir>/metadata/*.json (dùng cho BraTS-Africa 146 ca)",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Thư mục lưu <case_id>_pred_wt.nii.gz")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    m_cfg = cfg["model"]
    num_slices = int(m_cfg.get("num_slices", 1))
    in_channels = int(m_cfg["in_channels"])
    threshold = float(cfg["evaluation"]["threshold"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_unetpp_2d(
        encoder_name=m_cfg["encoder_name"],
        encoder_weights=None,
        in_channels=in_channels,
        classes=int(m_cfg["classes"]),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    case_ids, tag = resolve_case_ids(args.data_dir, args.splits, args.split_name, args.all_cases)
    prepare_mmap_cache(args.data_dir, args.cache_dir, case_ids)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = args.data_dir / "metadata"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    summary_rows = []
    t_start = time.time()
    for cid in tqdm(case_ids, desc=f"Predicting 3D ({tag}, S={num_slices})"):
        meta = json.loads((meta_dir / f"{cid}.json").read_text(encoding="utf-8"))
        img_mmap = np.load(args.cache_dir / f"{cid}_img.npy", mmap_mode="r")
        msk_mmap = np.load(args.cache_dir / f"{cid}_msk.npy", mmap_mode="r")

        probs_224 = predict_case_probs(
            model,
            img_mmap,
            device=device,
            batch_size=args.batch_size,
            num_slices=num_slices,
        )
        prob_orig = restore_case_probabilities_to_orig_grid(probs_224, meta)

        # Chỉ áp ngưỡng sau khi khôi phục về lưới gốc & ghi chuẩn đơn vị không gian mm
        pred_wt_orig = (prob_orig >= threshold).astype(np.uint8)
        orig_affine = np.array(meta["orig_affine"], dtype=np.float64)
        out_nii = nib.Nifti1Image(pred_wt_orig, affine=orig_affine)
        out_nii.set_data_dtype(np.uint8)
        out_nii.header.set_xyzt_units("mm")
        nib.save(out_nii, str(args.out_dir / f"{cid}_pred_wt.nii.gz"))

        # Tính sơ bộ Dice 224 để kiểm tra nhanh trước khi chạy module eval chính thức
        pred_224 = (probs_224 >= threshold).astype(np.uint8)
        gt_224 = (np.array(msk_mmap) >= 1).astype(np.uint8)
        inter = float((pred_224 & gt_224).sum())
        p_sum, g_sum = float(pred_224.sum()), float(gt_224.sum())
        quick_dice = (
            1.0
            if (p_sum == 0 and g_sum == 0)
            else (0.0 if (p_sum == 0 or g_sum == 0) else (2.0 * inter) / (p_sum + g_sum))
        )

        summary_rows.append(
            {
                "case_id": cid,
                "pred_voxels_orig": int(pred_wt_orig.sum()),
                "pred_empty": int(pred_wt_orig.sum() == 0),
                "quick_dice_224": round(quick_dice, 5),
            }
        )

    total_sec = time.time() - t_start
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        if device.type == "cuda"
        else 0.0
    )
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"

    csv_path = args.out_dir / f"pred_summary_{tag}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    infer_cost = {
        "model_name": m_cfg.get("name", "unetplusplus"),
        "encoder_name": m_cfg.get("encoder_name", "resnet34"),
        "num_slices": num_slices,
        "in_channels": in_channels,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "checkpoint": str(args.checkpoint),
        "split_tag": tag,
        "num_cases": len(case_ids),
        "batch_size": int(args.batch_size),
        "gpu_name": gpu_name,
        "total_infer_sec": round(total_sec, 2),
        "avg_infer_sec_per_case": round(total_sec / max(len(case_ids), 1), 3),
        "peak_vram_mb": peak_vram_mb,
    }
    (args.out_dir / f"inference_cost_{tag}.json").write_text(
        json.dumps(infer_cost, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    dices = [r["quick_dice_224"] for r in summary_rows]
    n_empty = sum(r["pred_empty"] for r in summary_rows)
    print(f"Đã xuất {len(case_ids)} file *_pred_wt.nii.gz (đơn vị mm) vào {args.out_dir}")
    print(
        f"Quick check (lưới 224): Dice = {np.mean(dices):.4f} ± {np.std(dices, ddof=1):.4f} "
        f"| Ca dự đoán rỗng: {n_empty}/{len(case_ids)}"
    )
    print(
        f"Chi phí suy luận ({gpu_name}): {infer_cost['avg_infer_sec_per_case']}s/ca "
        f"| Peak VRAM: {peak_vram_mb} MB | Params: {total_params:,}"
    )


if __name__ == "__main__":
    main()
