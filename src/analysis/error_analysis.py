"""Bước A6 – Phân tích lỗi chuyên sâu trên tập Test BraTS 2020 theo thể tích u và vị trí lát trục Z."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from tqdm import tqdm

from src.eval.nifti_io import find_raw_file, read_split


def to_ras_binary(nii: nib.Nifti1Image) -> np.ndarray:
    arr = np.asarray(nii.dataobj)
    ornt = io_orientation(nii.affine)
    ras_ornt = axcodes2ornt(("R", "A", "S"))
    xform = ornt_transform(ornt, ras_ornt)
    return (apply_orientation(arr, xform) > 0).astype(np.uint8)


def binary_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = float(np.logical_and(pred > 0, gt > 0).sum())
    ps = float((pred > 0).sum())
    gs = float((gt > 0).sum())
    if ps == 0.0 and gs == 0.0:
        return 1.0
    if ps == 0.0 or gs == 0.0:
        return 0.0
    return (2.0 * inter) / (ps + gs)


def analyze_by_volume(
    eda_csv: Path,
    model_eval_csvs: dict[str, Path],
    out_dir: Path,
) -> pd.DataFrame:
    """Phân nhóm 55 ca test thành 3 nhóm thể tích WT bằng nhau (Nhỏ / Vừa / Lớn) và tính thống kê."""
    eda = pd.read_csv(eda_csv)
    eda_test = eda[eda["split"] == "test"][
        ["case_id", "wt_volume_ml", "wt_ratio_in_brain", "num_tumor_slices"]
    ].copy()

    q1, q2 = np.quantile(eda_test["wt_volume_ml"], [1 / 3, 2 / 3])
    labels = [
        f"Nhỏ (<{q1:.1f} mL)",
        f"Vừa ({q1:.1f}–{q2:.1f} mL)",
        f"Lớn (>{q2:.1f} mL)",
    ]
    eda_test["vol_group"] = pd.cut(
        eda_test["wt_volume_ml"],
        bins=[-np.inf, q1, q2, np.inf],
        labels=labels,
    )

    summary_rows = []
    merged_all = eda_test.copy()
    corr_rows = []

    for model_name, csv_path in model_eval_csvs.items():
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        m = eda_test.merge(df[["case_id", "dice", "iou", "hd95_mm"]], on="case_id", how="inner")
        merged_all = merged_all.merge(
            df[["case_id", "dice", "hd95_mm"]].rename(
                columns={"dice": f"dice_{model_name}", "hd95_mm": f"hd95_{model_name}"}
            ),
            on="case_id",
            how="left",
        )

        rho_d, p_d = spearmanr(m["wt_volume_ml"], m["dice"])
        rho_h, p_h = spearmanr(m["wt_volume_ml"], m["hd95_mm"])
        corr_rows.append(
            {
                "model": model_name,
                "spearman_vol_vs_dice": round(float(rho_d), 4),
                "p_vol_vs_dice": round(float(p_d), 5),
                "spearman_vol_vs_hd95": round(float(rho_h), 4),
                "p_vol_vs_hd95": round(float(p_h), 5),
            }
        )

        for grp in labels:
            sub = m[m["vol_group"] == grp]
            summary_rows.append(
                {
                    "model": model_name,
                    "volume_group": grp,
                    "n_cases": int(len(sub)),
                    "wt_vol_mean_ml": round(float(sub["wt_volume_ml"].mean()), 2),
                    "dice_mean": round(float(sub["dice"].mean()), 4),
                    "dice_sd": round(float(sub["dice"].std(ddof=1)), 4),
                    "dice_median": round(float(sub["dice"].median()), 4),
                    "iou_mean": round(float(sub["iou"].mean()), 4),
                    "hd95_mean": round(float(sub["hd95_mm"].mean()), 2),
                    "hd95_sd": round(float(sub["hd95_mm"].std(ddof=1)), 2),
                    "hd95_median": round(float(sub["hd95_mm"].median()), 2),
                }
            )

    vol_df = pd.DataFrame(summary_rows)
    vol_df.to_csv(out_dir / "error_by_volume_group.csv", index=False)
    pd.DataFrame(corr_rows).to_csv(out_dir / "volume_metric_correlations.csv", index=False)

    # Xuất Top 10 ca Dice thấp nhất theo mô hình tốt nhất (2.5D-3 + LCC hoặc mô hình đầu tiên có mặt)
    sort_col = (
        "dice_unetpp_25d_s3_lcc"
        if "dice_unetpp_25d_s3_lcc" in merged_all.columns
        else [c for c in merged_all.columns if c.startswith("dice_")][0]
    )
    merged_all.sort_values(sort_col).to_csv(out_dir / "test_cases_all_models_sorted.csv", index=False)

    # Vẽ biểu đồ Dice & HD95 theo nhóm thể tích (so sánh các mô hình sau LCC)
    plot_models = [m for m in ["unetpp_2d_lcc", "unetpp_25d_s3_lcc", "unetpp_25d_s5_lcc", "unetpp_25d_s3_no_aug_lcc"] if m in vol_df["model"].unique()]
    if not plot_models:
        plot_models = list(vol_df["model"].unique())[:4]

    pretty = {
        "unetpp_2d_lcc": "2D + LCC",
        "unetpp_25d_s3_lcc": "2.5D-3 + LCC",
        "unetpp_25d_s5_lcc": "2.5D-5 + LCC",
        "unetpp_25d_s3_no_aug_lcc": "2.5D-3 No-Aug + LCC",
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x = np.arange(len(labels))
    width = 0.8 / max(len(plot_models), 1)

    for i, mname in enumerate(plot_models):
        sub = vol_df[vol_df["model"] == mname].set_index("volume_group").loc[labels]
        offset = (i - (len(plot_models) - 1) / 2) * width
        axes[0].bar(x + offset, sub["dice_mean"], width=width, label=pretty.get(mname, mname))
        axes[1].bar(x + offset, sub["hd95_mean"], width=width, label=pretty.get(mname, mname))

    axes[0].set_title("Dice 3D trung bình theo nhóm thể tích khối u")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylabel("Dice 3D")
    axes[0].set_ylim(0.75, 1.0)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("HD95 trung bình (mm) theo nhóm thể tích khối u")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_ylabel("HD95 (mm)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_dir / "fig_error_by_volume.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return vol_df


def analyze_by_slice_position(
    raw_dir: Path,
    splits_path: Path,
    pred_dirs: dict[str, Path],
    out_dir: Path,
) -> pd.DataFrame:
    """
    Phân tích Dice theo vị trí lát cắt dọc trục Z trong phạm vi khối u GT:
      - Đầu khối u (Start): 20% lát đầu tiên chứa u
      - Giữa khối u (Middle): 60% lát ở giữa
      - Cuối khối u (End): 20% lát cuối cùng chứa u
      - Cực biên (Start + End gộp): trực tiếp kiểm chứng giả thuyết RQ1
      - Ngoài vùng u (Non-tumor): tổng số voxel dương tính giả ngoài đoạn [z_min, z_max]
    """
    case_ids = read_split(splits_path, "test")
    active_models = {k: v for k, v in pred_dirs.items() if v.is_dir()}
    if not active_models:
        raise FileNotFoundError("Không tìm thấy thư mục dự đoán nào để phân tích theo vị trí lát.")

    per_case_rows = []
    for cid in tqdm(case_ids, desc="Slice-position error analysis (55 test cases)"):
        gt = to_ras_binary(nib.load(str(find_raw_file(raw_dir, cid, "seg"))))
        tumor_z = np.where(gt.sum(axis=(0, 1)) > 0)[0]
        if len(tumor_z) == 0:
            continue
        z_min, z_max = int(tumor_z[0]), int(tumor_z[-1])
        span = z_max - z_min + 1
        n_edge = max(1, int(round(span * 0.20)))
        if 2 * n_edge >= span:
            n_edge = max(1, span // 3)

        start_idx = np.arange(z_min, z_min + n_edge)
        end_idx = np.arange(z_max - n_edge + 1, z_max + 1)
        mid_idx = np.arange(z_min + n_edge, z_max - n_edge + 1)
        edge_idx = np.concatenate([start_idx, end_idx])
        outside_mask = np.ones(gt.shape[2], dtype=bool)
        outside_mask[z_min : z_max + 1] = False

        for mname, pdir in active_models.items():
            pred = to_ras_binary(nib.load(str(pdir / f"{cid}_pred_wt.nii.gz")))
            per_case_rows.append(
                {
                    "model": mname,
                    "case_id": cid,
                    "tumor_span_slices": span,
                    "dice_start": round(binary_dice(pred[:, :, start_idx], gt[:, :, start_idx]), 5),
                    "dice_middle": round(binary_dice(pred[:, :, mid_idx], gt[:, :, mid_idx]), 5) if len(mid_idx) else np.nan,
                    "dice_end": round(binary_dice(pred[:, :, end_idx], gt[:, :, end_idx]), 5),
                    "dice_edges_combined": round(binary_dice(pred[:, :, edge_idx], gt[:, :, edge_idx]), 5),
                    "fp_voxels_outside_span": int(pred[:, :, outside_mask].sum()),
                }
            )

    pc_df = pd.DataFrame(per_case_rows)
    pc_df.to_csv(out_dir / "error_by_slice_position_per_case.csv", index=False)

    summary_rows = []
    for mname in active_models:
        sub = pc_df[pc_df["model"] == mname]
        summary_rows.append(
            {
                "model": mname,
                "dice_start_mean": round(float(sub["dice_start"].mean()), 4),
                "dice_start_sd": round(float(sub["dice_start"].std(ddof=1)), 4),
                "dice_middle_mean": round(float(sub["dice_middle"].mean()), 4),
                "dice_middle_sd": round(float(sub["dice_middle"].std(ddof=1)), 4),
                "dice_end_mean": round(float(sub["dice_end"].mean()), 4),
                "dice_end_sd": round(float(sub["dice_end"].std(ddof=1)), 4),
                "dice_edges_mean": round(float(sub["dice_edges_combined"].mean()), 4),
                "dice_edges_sd": round(float(sub["dice_edges_combined"].std(ddof=1)), 4),
                "fp_outside_mean_voxels": round(float(sub["fp_voxels_outside_span"].mean()), 1),
                "fp_outside_cases": int((sub["fp_voxels_outside_span"] > 0).sum()),
            }
        )
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(out_dir / "error_by_slice_position.csv", index=False)

    # Kiểm định Wilcoxon 2.5D-3 vs 2D ở từng vùng lát (đầu / giữa / cuối / cực biên)
    w_rows = []
    for base_m, cmp_m in [("unetpp_2d_lcc", "unetpp_25d_s3_lcc"), ("unetpp_2d_raw", "unetpp_25d_s3_raw")]:
        if base_m in active_models and cmp_m in active_models:
            db = pc_df[pc_df["model"] == base_m].sort_values("case_id")
            dc = pc_df[pc_df["model"] == cmp_m].sort_values("case_id")
            for col in ["dice_start", "dice_middle", "dice_end", "dice_edges_combined"]:
                diff = dc[col].values - db[col].values
                nz = diff[diff != 0]
                p = float(wilcoxon(dc[col].values, db[col].values).pvalue) if len(nz) > 0 else 1.0
                w_rows.append(
                    {
                        "comparison": f"{cmp_m} vs {base_m}",
                        "region": col,
                        "delta_mean": round(float(diff.mean()), 5),
                        "improved_cases": int((diff > 0).sum()),
                        "wilcoxon_p": round(p, 5),
                    }
                )
    if w_rows:
        pd.DataFrame(w_rows).to_csv(out_dir / "slice_position_wilcoxon.csv", index=False)

    # Vẽ biểu đồ so sánh theo vị trí lát cắt
    plot_models = [m for m in ["unetpp_2d_lcc", "unetpp_25d_s3_lcc", "unetpp_25d_s5_lcc"] if m in active_models]
    if not plot_models:
        plot_models = list(active_models.keys())[:3]
    pretty = {
        "unetpp_2d_lcc": "U-Net++ 2D + LCC",
        "unetpp_25d_s3_lcc": "U-Net++ 2.5D-3 + LCC",
        "unetpp_25d_s5_lcc": "U-Net++ 2.5D-5 + LCC",
        "unetpp_2d_raw": "U-Net++ 2D (Raw)",
        "unetpp_25d_s3_raw": "U-Net++ 2.5D-3 (Raw)",
    }

    regions = ["dice_start_mean", "dice_middle_mean", "dice_end_mean"]
    reg_labels = ["20% lát đầu khối u\n(Start)", "60% lát giữa khối u\n(Middle)", "20% lát cuối khối u\n(End)"]
    x = np.arange(len(regions))
    width = 0.72 / max(len(plot_models), 1)

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for i, mname in enumerate(plot_models):
        row = sum_df[sum_df["model"] == mname].iloc[0]
        vals = [row[r] for r in regions]
        offset = (i - (len(plot_models) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width=width, label=pretty.get(mname, mname))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_title("Hiệu năng Dice theo vị trí lát cắt dọc trục Z (55 ca Test BraTS 2020)")
    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels, fontsize=9.5)
    ax.set_ylabel("Dice 3D theo vùng lát")
    ax.set_ylim(0.65, 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "fig_error_by_slice_position.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    return sum_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Phân tích lỗi Bước A6 theo thể tích u và vị trí lát cắt")
    parser.add_argument("--eda-csv", type=Path, default=Path("results/eda_brats2020_cases.csv"))
    parser.add_argument("--splits", type=Path, default=Path("configs/splits.json"))
    parser.add_argument("--raw-dir", type=Path, default=None, help="Thư mục BraTS 2020 raw (cần cho phân tích vị trí lát)")
    parser.add_argument("--pred-2d-raw", type=Path, default=None)
    parser.add_argument("--pred-2d-lcc", type=Path, default=None)
    parser.add_argument("--pred-25d-s3-raw", type=Path, default=None)
    parser.add_argument("--pred-25d-s3-lcc", type=Path, default=None)
    parser.add_argument("--pred-25d-s5-lcc", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    eval_csvs = {
        "unetpp_2d_raw": Path("results/unetpp_2d/eval_run02/per_case.csv"),
        "unetpp_2d_lcc": Path("results/unetpp_postprocess/unetpp_2d_lcc_eval_test/per_case.csv"),
        "unetpp_25d_s3_raw": Path("results/unetpp_25d_s3/eval_test/per_case.csv"),
        "unetpp_25d_s3_lcc": Path("results/unetpp_postprocess/unetpp_25d_s3_lcc_eval_test/per_case.csv"),
        "unetpp_25d_s5_raw": Path("results/unetpp_25d_s5/eval_test/per_case.csv"),
        "unetpp_25d_s5_lcc": Path("results/unetpp_postprocess/unetpp_25d_s5_lcc_eval_test/per_case.csv"),
        "unetpp_25d_s3_no_aug_raw": Path("results/unetpp_ablation_no_aug/eval_test/per_case.csv"),
        "unetpp_25d_s3_no_aug_lcc": Path("results/unetpp_postprocess/unetpp_25d_s3_no_aug_lcc_eval_test/per_case.csv"),
    }
    vol_df = analyze_by_volume(args.eda_csv, eval_csvs, args.out_dir)
    print("=== PHÂN TÍCH LỖI THEO THỂ TÍCH U ===")
    print(vol_df[vol_df["model"].isin(["unetpp_2d_lcc", "unetpp_25d_s3_lcc", "unetpp_25d_s5_lcc"])].to_string(index=False))

    if args.raw_dir is not None:
        pred_dirs = {}
        for key, p in [
            ("unetpp_2d_raw", args.pred_2d_raw),
            ("unetpp_2d_lcc", args.pred_2d_lcc),
            ("unetpp_25d_s3_raw", args.pred_25d_s3_raw),
            ("unetpp_25d_s3_lcc", args.pred_25d_s3_lcc),
            ("unetpp_25d_s5_lcc", args.pred_25d_s5_lcc),
        ]:
            if p is not None and p.is_dir():
                pred_dirs[key] = p
        if pred_dirs:
            sp_df = analyze_by_slice_position(args.raw_dir, args.splits, pred_dirs, args.out_dir)
            print("\n=== PHÂN TÍCH LỖI THEO VỊ TRÍ LÁT TRỤC Z ===")
            print(sp_df.to_string(index=False))


if __name__ == "__main__":
    main()
