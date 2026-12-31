"""Chọn chiến lược hậu xử lý 3D tối ưu trên tập VAL (không rò rỉ dữ liệu Test), dùng đúng công thức src.eval."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.eval.metrics_3d import metrics_3d
from src.eval.nifti_io import load_case, read_split
from src.postprocess.postprocess_3d import postprocess_mask_3d


DEFAULT_CANDIDATES: list[dict] = [
    {"name": "raw", "mode": "raw", "min_voxels": 0, "rel_ratio": 0.0},
    {"name": "lcc", "mode": "lcc", "min_voxels": 0, "rel_ratio": 0.0},
    {"name": "min_200", "mode": "min_size", "min_voxels": 200, "rel_ratio": 0.0},
    {"name": "min_500", "mode": "min_size", "min_voxels": 500, "rel_ratio": 0.0},
    {"name": "min_1000", "mode": "min_size", "min_voxels": 1000, "rel_ratio": 0.0},
    {"name": "min_2000", "mode": "min_size", "min_voxels": 2000, "rel_ratio": 0.0},
    {"name": "rel_0.05", "mode": "rel_size", "min_voxels": 0, "rel_ratio": 0.05},
    {"name": "rel_0.10", "mode": "rel_size", "min_voxels": 0, "rel_ratio": 0.10},
    {"name": "rel_0.20", "mode": "rel_size", "min_voxels": 0, "rel_ratio": 0.20},
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Khảo sát và chọn chiến lược hậu xử lý 3D trên tập VAL")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Thư mục chứa các ca BraTS20_Training_* gốc")
    parser.add_argument("--pred-dir", type=Path, required=True, help="Thư mục chứa 55 file *_pred_wt.nii.gz tập val")
    parser.add_argument("--splits", type=Path, default=Path("configs/splits.json"))
    parser.add_argument("--split-name", type=str, default="val", choices=["val"])
    parser.add_argument("--connectivity", type=int, default=26, choices=[6, 18, 26])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--assume-unknown-mm", action="store_true")
    args = parser.parse_args()

    case_ids = read_split(args.splits, args.split_name)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Tải toàn bộ 55 ca VAL 1 lần để đo nhanh tất cả 9 chiến lược
    loaded_cases: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for cid in tqdm(case_ids, desc="Loading VAL GT & Pred"):
        _, _, gt, pred, spacing, _, _ = load_case(
            args.raw_dir, args.pred_dir, cid, assume_unknown_mm=args.assume_unknown_mm
        )
        loaded_cases.append((cid, gt, pred, spacing))

    summary_rows: list[dict] = []
    for cand in DEFAULT_CANDIDATES:
        dices, ious, hd95s = [], [], []
        n_modified = 0
        n_empty = 0
        for _, gt, pred, spacing in tqdm(loaded_cases, desc=f"Eval VAL [{cand['name']}]", leave=False):
            cleaned, stats = postprocess_mask_3d(
                pred,
                mode=cand["mode"],
                min_voxels=cand["min_voxels"],
                rel_ratio=cand["rel_ratio"],
                connectivity=args.connectivity,
            )
            if stats["voxels_removed"] > 0:
                n_modified += 1
            m = metrics_3d(cleaned.astype(bool), gt, spacing)
            dices.append(m["dice"])
            ious.append(m["iou"])
            hd95s.append(m["hd95_mm"])
            if m["pred_empty"]:
                n_empty += 1

        d_arr = np.asarray(dices, dtype=float)
        i_arr = np.asarray(ious, dtype=float)
        h_arr = np.asarray(hd95s, dtype=float)
        finite_h = h_arr[np.isfinite(h_arr)]

        row = {
            "strategy": cand["name"],
            "mode": cand["mode"],
            "min_voxels": cand["min_voxels"],
            "rel_ratio": cand["rel_ratio"],
            "connectivity": args.connectivity,
            "dice_mean": round(float(d_arr.mean()), 5),
            "dice_sd": round(float(d_arr.std(ddof=1)), 5),
            "dice_median": round(float(np.median(d_arr)), 5),
            "iou_mean": round(float(i_arr.mean()), 5),
            "iou_sd": round(float(i_arr.std(ddof=1)), 5),
            "hd95_mean": round(float(h_arr.mean()), 3) if len(finite_h) == len(h_arr) else float("inf"),
            "hd95_sd": round(float(h_arr.std(ddof=1)), 3) if len(finite_h) == len(h_arr) else float("nan"),
            "hd95_median": round(float(np.median(finite_h)), 3) if len(finite_h) else float("inf"),
            "cases_modified": n_modified,
            "pred_empty": n_empty,
        }
        summary_rows.append(row)
        print(
            f"[{cand['name']:8s}] Dice={row['dice_mean']:.4f} ± {row['dice_sd']:.4f} | "
            f"IoU={row['iou_mean']:.4f} | HD95={row['hd95_mean']:.2f} ± {row['hd95_sd']:.2f} mm "
            f"(med={row['hd95_median']:.2f}) | modified={n_modified}/55"
        )

    csv_path = args.out_dir / "val_tuning_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Quy tắc chọn minh bạch trên VAL: ưu tiên chiến lược có Dice >= max_dice - 0.0005 và HD95 mean nhỏ nhất
    pp_only = [r for r in summary_rows if r["strategy"] != "raw" and np.isfinite(r["hd95_mean"])]
    max_dice = max(r["dice_mean"] for r in pp_only)
    near_best_dice = [r for r in pp_only if r["dice_mean"] >= max_dice - 0.0005]
    best = min(near_best_dice, key=lambda r: (r["hd95_mean"], -r["dice_mean"]))

    best_cfg = {
        "selection_rule": "Among non-raw strategies with val dice_mean >= max_dice - 0.0005, pick lowest val hd95_mean.",
        "selected": best,
        "raw_baseline": summary_rows[0],
    }
    (args.out_dir / "val_best_config.json").write_text(
        json.dumps(best_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n==> Chiến lược chọn từ VAL: {best['strategy']} (Dice={best['dice_mean']:.4f}, HD95={best['hd95_mean']:.2f} mm)")


if __name__ == "__main__":
    main()
