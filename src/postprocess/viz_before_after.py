"""Vẽ ảnh so sánh Trước vs Sau hậu xử lý 3D tại lát cắt chứa cụm nhiễu dương tính giả bị loại lớn nhất."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
import numpy as np

from src.eval.nifti_io import find_raw_file


def to_ras(nii: nib.Nifti1Image) -> np.ndarray:
    arr = np.asarray(nii.dataobj)
    ornt = io_orientation(nii.affine)
    ras_ornt = axcodes2ornt(("R", "A", "S"))
    xform = ornt_transform(ornt, ras_ornt)
    return apply_orientation(arr, xform)


def normalize_slice(sl: np.ndarray) -> np.ndarray:
    nz = sl[sl > 0]
    if nz.size == 0:
        return np.zeros_like(sl, dtype=np.float32)
    p1, p99 = np.percentile(nz, [1, 99])
    if p99 <= p1:
        return np.zeros_like(sl, dtype=np.float32)
    return np.clip((sl.astype(np.float32) - p1) / (p99 - p1), 0.0, 1.0)


def overlay_mask(gray: np.ndarray, mask: np.ndarray, color: tuple[float, float, float], alpha: float = 0.5) -> np.ndarray:
    rgb = np.stack([gray, gray, gray], axis=-1)
    m = mask > 0
    for c in range(3):
        rgb[..., c] = np.where(m, (1 - alpha) * rgb[..., c] + alpha * color[c], rgb[..., c])
    return np.clip(rgb, 0.0, 1.0)


def load_per_case_map(csv_path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["case_id"]] = {
                "dice": float(row["dice"]),
                "hd95_mm": float(row["hd95_mm"]),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Vẽ so sánh Trước/Sau hậu xử lý 3D cho các ca ngoại lai HD95")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--pred-before-dir", type=Path, required=True)
    parser.add_argument("--pred-after-dir", type=Path, required=True)
    parser.add_argument("--eval-before-csv", type=Path, required=True)
    parser.add_argument("--eval-after-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=4, help="Số ca có mức giảm HD95 lớn nhất để vẽ")
    args = parser.parse_args()

    before_map = load_per_case_map(args.eval_before_csv)
    after_map = load_per_case_map(args.eval_after_csv)

    # Chọn Top-K ca có mức giảm HD95 lớn nhất
    deltas = []
    for cid, bm in before_map.items():
        if cid in after_map and np.isfinite(bm["hd95_mm"]) and np.isfinite(after_map[cid]["hd95_mm"]):
            deltas.append((bm["hd95_mm"] - after_map[cid]["hd95_mm"], cid))
    deltas.sort(reverse=True)
    selected_ids = [cid for delta, cid in deltas[: args.top_k] if delta > 0]
    if not selected_ids:
        selected_ids = [cid for _, cid in deltas[: args.top_k]]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for cid in selected_ids:
        flair = to_ras(nib.load(str(find_raw_file(args.raw_dir, cid, "flair"))))
        gt_raw = to_ras(nib.load(str(find_raw_file(args.raw_dir, cid, "seg"))))
        gt = (gt_raw > 0).astype(np.uint8)
        pred_b = (to_ras(nib.load(str(args.pred_before_dir / f"{cid}_pred_wt.nii.gz"))) > 0).astype(np.uint8)
        pred_a = (to_ras(nib.load(str(args.pred_after_dir / f"{cid}_pred_wt.nii.gz"))) > 0).astype(np.uint8)

        removed = ((pred_b > 0) & (pred_a == 0)).astype(np.uint8)
        removed_per_z = removed.sum(axis=(0, 1))
        if removed_per_z.max() > 0:
            z = int(np.argmax(removed_per_z))
            slice_note = f"z={z} (lát chứa cụm nhiễu bị lọc lớn nhất: {int(removed_per_z[z])} px)"
        else:
            z = int(np.argmax(gt.sum(axis=(0, 1))))
            slice_note = f"z={z} (lát GT lớn nhất)"

        # Xoay 90 độ cho đúng hướng nhìn chuẩn y khoa (RAS+ axial)
        fl_sl = np.rot90(normalize_slice(flair[:, :, z]))
        gt_sl = np.rot90(gt[:, :, z])
        pb_sl = np.rot90(pred_b[:, :, z])
        pa_sl = np.rot90(pred_a[:, :, z])
        rm_sl = np.rot90(removed[:, :, z])

        bm, am = before_map[cid], after_map[cid]

        fig, axes = plt.subplots(1, 4, figsize=(15, 4.0))
        axes[0].imshow(fl_sl, cmap="gray")
        axes[0].set_title("FLAIR gốc")

        axes[1].imshow(overlay_mask(fl_sl, gt_sl, (0.15, 0.85, 0.25), alpha=0.55))
        axes[1].set_title("Ground Truth (WT)")

        # Trước PP: vùng dự đoán màu hồng, cụm nhiễu bị xóa tô màu vàng cho nổi bật
        vis_before = overlay_mask(fl_sl, pb_sl, (0.95, 0.25, 0.65), alpha=0.50)
        # Tô viền/vùng bị lọc bằng màu vàng nổi bật
        rm_mask = rm_sl > 0
        vis_before[rm_mask] = [1.0, 0.90, 0.10]
        axes[2].imshow(vis_before)
        axes[2].set_title(f"Trước PP (vàng = nhiễu lọc)\nDice={bm['dice']:.4f} | HD95={bm['hd95_mm']:.1f}mm")

        axes[3].imshow(overlay_mask(fl_sl, pa_sl, (0.15, 0.60, 0.98), alpha=0.55))
        axes[3].set_title(f"Sau hậu xử lý 3D\nDice={am['dice']:.4f} | HD95={am['hd95_mm']:.1f}mm")

        for ax in axes:
            ax.axis("off")

        fig.suptitle(f"{cid} — RAS+ Axial {slice_note}", fontsize=11, fontweight="bold")
        plt.tight_layout()
        out_png = args.out_dir / f"pp_compare_{cid}_z{z:03d}.png"
        fig.savefig(out_png, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"Đã lưu {out_png} (HD95: {bm['hd95_mm']:.2f} -> {am['hd95_mm']:.2f} mm)")


if __name__ == "__main__":
    main()
