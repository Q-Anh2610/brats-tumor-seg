"""Đánh giá kiểm thử ngoài nguồn BraTS-Africa (146 ca = 95 Glioma + 51 U khác) bằng công thức chuẩn metrics_3d."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.eval.metrics_3d import metrics_3d


def restore_gt_mask_from_224(mask_224: np.ndarray, meta: dict) -> np.ndarray:
    """Khôi phục mask WT nhị phân [Z, 224, 224] từ bộ Africa NPZ về lưới không gian gốc bằng nearest."""
    padded_h, padded_w = [int(v) for v in meta["padded_shape_xy"]]
    pad_xy = meta["pad_xy"]
    xb, xa = int(pad_xy["x_before"]), int(pad_xy["x_after"])
    yb, ya = int(pad_xy["y_before"]), int(pad_xy["y_after"])
    bbox = meta["crop_bbox"]
    x0, x1 = int(bbox["x_start"]), int(bbox["x_end"])
    y0, y1 = int(bbox["y_start"]), int(bbox["y_end"])
    ras_shape = tuple(int(v) for v in meta["ras_shape"])
    orig_shape = tuple(int(v) for v in meta["orig_shape"])

    t = torch.from_numpy(mask_224.astype(np.float32)).unsqueeze(1)
    t_pad = F.interpolate(t, size=(padded_h, padded_w), mode="nearest")
    arr_pad = t_pad.squeeze(1).numpy()
    arr_crop = arr_pad[:, xb : padded_h - xa, yb : padded_w - ya]

    gt_ras = np.zeros(ras_shape, dtype=np.uint8)
    gt_ras[x0:x1, y0:y1, :] = np.transpose(arr_crop > 0.5, (1, 2, 0)).astype(np.uint8)

    orig_affine = np.array(meta["orig_affine"], dtype=np.float64)
    orig_ornt = io_orientation(orig_affine)
    ras_ornt_target = axcodes2ornt(("R", "A", "S"))
    inv_ornt = ornt_transform(ras_ornt_target, orig_ornt)
    gt_orig = apply_orientation(gt_ras, inv_ornt)
    if gt_orig.shape != orig_shape:
        raise RuntimeError(f"{meta['case_id']}: shape GT khôi phục {gt_orig.shape} != {orig_shape}")
    return gt_orig.astype(bool)


def summarize_group(df: pd.DataFrame, group_label: str) -> dict:
    d = df["dice"].to_numpy(dtype=float)
    iou = df["iou"].to_numpy(dtype=float)
    h = df["hd95_mm"].to_numpy(dtype=float)
    h_fin = h[np.isfinite(h)]
    return {
        "cohort": group_label,
        "n_cases": int(len(df)),
        "n_pred_empty": int(df["pred_empty"].sum()),
        "n_hd95_finite": int(len(h_fin)),
        "dice_mean": round(float(d.mean()), 5),
        "dice_sd": round(float(d.std(ddof=1)), 5) if len(d) > 1 else 0.0,
        "dice_median": round(float(np.median(d)), 5),
        "iou_mean": round(float(iou.mean()), 5),
        "iou_sd": round(float(iou.std(ddof=1)), 5) if len(iou) > 1 else 0.0,
        "hd95_mean_all": round(float(h.mean()), 3) if len(h_fin) == len(h) else "inf",
        "hd95_sd_all": round(float(h.std(ddof=1)), 3) if len(h_fin) == len(h) and len(h) > 1 else "N/A",
        "hd95_mean_finite": round(float(h_fin.mean()), 3) if len(h_fin) else "N/A",
        "hd95_sd_finite": round(float(h_fin.std(ddof=1)), 3) if len(h_fin) > 1 else "N/A",
        "hd95_median_finite": round(float(np.median(h_fin)), 3) if len(h_fin) else "N/A",
    }


def save_africa_overlays(
    africa_dir: Path,
    pred_dir: Path,
    per_case_df: pd.DataFrame,
    out_dir: Path,
    model_label: str,
) -> None:
    """Vẽ 6 ca minh họa (cao/trung vị/thấp cho cả 95_Glioma và 51_OtherNeoplasms) ở không gian 224x224."""
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    for grp in ["95_Glioma", "51_OtherNeoplasms"]:
        sub = per_case_df[per_case_df["group"] == grp].sort_values("dice").reset_index(drop=True)
        if len(sub) < 3:
            continue
        picks = [
            ("Cao nhất", sub.iloc[-1]),
            ("Trung vị", sub.iloc[len(sub) // 2]),
            ("Thấp nhất", sub.iloc[0]),
        ]

        fig, axes = plt.subplots(3, 3, figsize=(10.5, 10.0))
        for r_idx, (tag, row) in enumerate(picks):
            cid = row["case_id"]
            meta = json.loads((africa_dir / "metadata" / f"{cid}.json").read_text(encoding="utf-8"))
            with np.load(africa_dir / "cases" / f"{cid}.npz") as npz:
                imgs = npz["images"]  # [Z, 4, 224, 224]
                gt_224 = npz["masks"]  # [Z, 224, 224]

            # Tải pred 3D gốc và đưa về không gian RAS+ rồi chiếu nhanh về lát có GT lớn nhất
            pred_nii = nib.load(str(pred_dir / f"{cid}_pred_wt.nii.gz"))
            pred_orig = (np.asarray(pred_nii.dataobj) > 0).astype(np.float32)
            orig_ornt = io_orientation(np.array(meta["orig_affine"], dtype=np.float64))
            ras_ornt = ornt_transform(orig_ornt, axcodes2ornt(("R", "A", "S")))
            pred_ras = apply_orientation(pred_orig, ras_ornt)

            bbox = meta["crop_bbox"]
            pad_xy = meta["pad_xy"]
            p_crop = pred_ras[bbox["x_start"] : bbox["x_end"], bbox["y_start"] : bbox["y_end"], :]
            p_pad = np.pad(p_crop, ((pad_xy["x_before"], pad_xy["x_after"]), (pad_xy["y_before"], pad_xy["y_after"]), (0, 0)))
            p_t = torch.from_numpy(np.transpose(p_pad, (2, 0, 1))).unsqueeze(1)
            pred_224 = (F.interpolate(p_t, size=(224, 224), mode="nearest").squeeze(1).numpy() > 0.5).astype(np.uint8)

            z = int(np.argmax(gt_224.reshape(gt_224.shape[0], -1).sum(axis=1)))
            flair = imgs[z, 3].astype(np.float32)  # kênh 3 = FLAIR
            nz = flair[flair != 0]
            if nz.size > 0:
                p1, p99 = np.percentile(nz, [1, 99])
                fl_n = np.clip((flair - p1) / max(p99 - p1, 1e-6), 0.0, 1.0)
            else:
                fl_n = np.zeros_like(flair)

            fl_r = np.rot90(fl_n)
            gt_r = np.rot90(gt_224[z])
            pr_r = np.rot90(pred_224[z])

            def ov(gray, m, col):
                rgb = np.stack([gray, gray, gray], axis=-1)
                for c in range(3):
                    rgb[..., c] = np.where(m > 0, 0.5 * rgb[..., c] + 0.5 * col[c], rgb[..., c])
                return np.clip(rgb, 0.0, 1.0)

            axes[r_idx, 0].imshow(fl_r, cmap="gray")
            axes[r_idx, 0].set_title(f"{tag}: {cid} (z={z})", fontsize=9)
            axes[r_idx, 1].imshow(ov(fl_r, gt_r, (0.15, 0.85, 0.25)))
            axes[r_idx, 1].set_title("Ground Truth (WT)", fontsize=9)
            axes[r_idx, 2].imshow(ov(fl_r, pr_r, (0.95, 0.25, 0.65)))
            h_str = f"{row['hd95_mm']:.1f}mm" if np.isfinite(row["hd95_mm"]) else "inf"
            axes[r_idx, 2].set_title(f"Dự đoán | Dice={row['dice']:.3f}, HD95={h_str}", fontsize=9)
            for c_i in range(3):
                axes[r_idx, c_i].axis("off")

        fig.suptitle(f"Kiểm thử ngoài nguồn BraTS-Africa ({grp}) — {model_label}", fontsize=11.5, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(fig_dir / f"africa_overlay_{grp}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá 146 ca BraTS-Africa (tách 95 Glioma & 51 U khác)")
    parser.add_argument("--africa-dir", type=Path, required=True, help="Thư mục BraTS-Africa đã giải nén (cases/, metadata/, index.json)")
    parser.add_argument("--pred-dir", type=Path, required=True, help="Thư mục chứa 146 file *_pred_wt.nii.gz")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-label", type=str, default="U-Net++")
    parser.add_argument("--save-overlays", action="store_true")
    args = parser.parse_args()

    index = json.loads((args.africa_dir / "index.json").read_text(encoding="utf-8"))
    rows = []
    for rec in tqdm(index, desc=f"Evaluating BraTS-Africa ({args.model_label})"):
        cid = rec["case_id"]
        grp = rec["group"]
        meta = json.loads((args.africa_dir / "metadata" / f"{cid}.json").read_text(encoding="utf-8"))
        with np.load(args.africa_dir / "cases" / f"{cid}.npz") as npz:
            gt_224 = npz["masks"]

        gt_orig = restore_gt_mask_from_224(gt_224, meta)
        pred_nii = nib.load(str(args.pred_dir / f"{cid}_pred_wt.nii.gz"))
        pred_orig = (np.asarray(pred_nii.dataobj) > 0)
        if pred_orig.shape != gt_orig.shape:
            raise ValueError(f"{cid}: shape pred {pred_orig.shape} != gt {gt_orig.shape}")

        spacing = np.asarray(meta["orig_zooms_mm"], dtype=float)
        m = metrics_3d(pred_orig, gt_orig, spacing)
        rows.append({"case_id": cid, "group": grp, **m})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_case_df = pd.DataFrame(rows)
    per_case_df.to_csv(args.out_dir / "per_case.csv", index=False)

    summary_rows = [
        summarize_group(per_case_df[per_case_df["group"] == "95_Glioma"], "Africa_95_Glioma"),
        summarize_group(per_case_df[per_case_df["group"] == "51_OtherNeoplasms"], "Africa_51_OtherNeoplasms"),
        summarize_group(per_case_df, "Africa_All_146"),
    ]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.out_dir / "summary_by_cohort.csv", index=False)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_label": args.model_label,
        "africa_dir": str(args.africa_dir),
        "pred_dir": str(args.pred_dir),
        "n_cases": len(rows),
        "gt_source": "restored_nearest_from_brats_africa_preprocessed_224_v11_npz",
        "metrics_engine": "src.eval.metrics_3d.metrics_3d (exact 6-connectivity HD95 in mm)",
        "note": "Pred NIfTI files (*_pred_wt.nii.gz, mm unit) are also saved on native 240x240x155 grid for optional raw TCIA NIfTI cross-check by Member B.",
    }
    (args.out_dir / "eval_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if args.save_overlays:
        save_africa_overlays(args.africa_dir, args.pred_dir, per_case_df, args.out_dir, args.model_label)

    print(f"\n=== KẾT QUẢ EXTERNAL TEST BRATS-AFRICA: {args.model_label} ===")
    print(summary_df[["cohort", "n_cases", "n_pred_empty", "dice_mean", "dice_sd", "iou_mean", "hd95_mean_finite", "hd95_median_finite"]].to_string(index=False))


if __name__ == "__main__":
    main()
