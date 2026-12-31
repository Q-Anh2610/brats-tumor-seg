"""Bước A7 – Trực quan hóa 3D: 3 mặt cắt trực giao (Axial/Coronal/Sagittal) và khối bề mặt 3D (Marching Cubes)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import nibabel as nib
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
import numpy as np
from skimage.measure import marching_cubes

from src.eval.nifti_io import find_raw_file


def to_ras(nii: nib.Nifti1Image) -> np.ndarray:
    arr = np.asarray(nii.dataobj)
    ornt = io_orientation(nii.affine)
    ras_ornt = axcodes2ornt(("R", "A", "S"))
    xform = ornt_transform(ornt, ras_ornt)
    return apply_orientation(arr, xform)


def normalize_2d(sl: np.ndarray) -> np.ndarray:
    nz = sl[sl > 0]
    if nz.size == 0:
        return np.zeros_like(sl, dtype=np.float32)
    p1, p99 = np.percentile(nz, [1, 99])
    if p99 <= p1:
        return np.zeros_like(sl, dtype=np.float32)
    return np.clip((sl.astype(np.float32) - p1) / (p99 - p1), 0.0, 1.0)


def render_three_planes(
    flair_ras: np.ndarray,
    gt_ras: np.ndarray,
    pred_ras: np.ndarray,
    case_id: str,
    title_metrics: str,
    out_path: Path,
) -> None:
    """Vẽ 3 mặt cắt trực giao (Axial, Coronal, Sagittal) đi qua tâm khối u GT."""
    coords = np.argwhere(gt_ras > 0)
    if len(coords) > 0:
        cx, cy, cz = [int(round(v)) for v in coords.mean(axis=0)]
    else:
        cx, cy, cz = [s // 2 for s in flair_ras.shape]

    planes = [
        ("Axial (Z=" + str(cz) + ")", np.rot90(flair_ras[:, :, cz]), np.rot90(gt_ras[:, :, cz]), np.rot90(pred_ras[:, :, cz])),
        ("Coronal (Y=" + str(cy) + ")", np.rot90(flair_ras[:, cy, :]), np.rot90(gt_ras[:, cy, :]), np.rot90(pred_ras[:, cy, :])),
        ("Sagittal (X=" + str(cx) + ")", np.rot90(flair_ras[cx, :, :]), np.rot90(gt_ras[cx, :, :]), np.rot90(pred_ras[cx, :, :])),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    for ax, (label, fl, gt, pr) in zip(axes, planes):
        norm = normalize_2d(fl)
        ax.imshow(norm, cmap="gray")
        if gt.any():
            ax.contour(gt, levels=[0.5], colors=["#22c55e"], linewidths=1.6)
        if pr.any():
            ax.contour(pr, levels=[0.5], colors=["#ec4899"], linewidths=1.5, linestyles="--")
        ax.set_title(label, fontsize=10.5)
        ax.axis("off")

    # Chú thích màu đường viền
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color="#22c55e", lw=2, label="Ground Truth (WT)"),
        Line2D([0], [0], color="#ec4899", lw=2, ls="--", label="Dự đoán (U-Net++ 2.5D-3 + LCC)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=10)
    fig.suptitle(f"Trực quan 3 mặt cắt trực giao — {case_id} ({title_metrics})", fontsize=11.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_mesh_on_ax(ax, mask: np.ndarray, color: str, alpha: float, step_size: int = 2) -> None:
    if mask.sum() < 8:
        return
    verts, faces, _, _ = marching_cubes(mask.astype(np.float32), level=0.5, step_size=step_size)
    mesh = Poly3DCollection(verts[faces], alpha=alpha, facecolor=color, edgecolor="none")
    ax.add_collection3d(mesh)


def render_3d_mesh(
    gt_ras: np.ndarray,
    pred_ras: np.ndarray,
    case_id: str,
    title_metrics: str,
    out_path: Path,
) -> None:
    """Dựng khối bề mặt 3D (Marching Cubes) đặt cạnh nhau: GT, Dự đoán và Chồng lớp 3D."""
    union = (gt_ras > 0) | (pred_ras > 0)
    coords = np.argwhere(union)
    if len(coords) == 0:
        return
    mins = np.maximum(0, coords.min(axis=0) - 5)
    maxs = np.minimum(np.array(gt_ras.shape) - 1, coords.max(axis=0) + 5)

    gt_crop = gt_ras[mins[0] : maxs[0] + 1, mins[1] : maxs[1] + 1, mins[2] : maxs[2] + 1]
    pr_crop = pred_ras[mins[0] : maxs[0] + 1, mins[1] : maxs[1] + 1, mins[2] : maxs[2] + 1]

    fig = plt.figure(figsize=(13.5, 4.6))
    panels = [
        ("Ground Truth 3D (WT)", [(gt_crop, "#22c55e", 0.75)]),
        ("Dự đoán 3D (U-Net++ 2.5D-3 + LCC)", [(pr_crop, "#3b82f6", 0.75)]),
        ("Chồng lớp 3D (Xanh=GT, Hồng=Dự đoán)", [(gt_crop, "#22c55e", 0.45), (pr_crop, "#ec4899", 0.45)]),
    ]
    sx, sy, sz = gt_crop.shape
    max_range = max(sx, sy, sz)

    for idx, (title, layers) in enumerate(panels, 1):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        for vol, col, alp in layers:
            plot_mesh_on_ax(ax, vol, color=col, alpha=alp, step_size=2)
        ax.set_xlim(0, max_range)
        ax.set_ylim(0, max_range)
        ax.set_zlim(0, max_range)
        ax.set_xlabel("R-L (mm)", fontsize=8)
        ax.set_ylabel("A-P (mm)", fontsize=8)
        ax.set_zlabel("I-S (mm)", fontsize=8)
        ax.view_init(elev=22, azim=40)
        ax.set_title(title, fontsize=10)

    fig.suptitle(f"Khối phân đoạn khối u 3D — {case_id} ({title_metrics})", fontsize=11.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Trực quan hóa 3D (3 mặt cắt + khối bề mặt 3D)")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--eval-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--case-ids",
        nargs="+",
        default=["BraTS20_Training_347", "BraTS20_Training_259", "BraTS20_Training_048"],
    )
    args = parser.parse_args()

    metrics_map = {}
    with args.eval_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            metrics_map[row["case_id"]] = f"Dice={float(row['dice']):.4f}, HD95={float(row['hd95_mm']):.2f} mm"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for cid in args.case_ids:
        flair_ras = to_ras(nib.load(str(find_raw_file(args.raw_dir, cid, "flair"))))
        gt_ras = (to_ras(nib.load(str(find_raw_file(args.raw_dir, cid, "seg")))) > 0).astype(np.uint8)
        pred_ras = (to_ras(nib.load(str(args.pred_dir / f"{cid}_pred_wt.nii.gz"))) > 0).astype(np.uint8)
        m_str = metrics_map.get(cid, "")

        render_three_planes(flair_ras, gt_ras, pred_ras, cid, m_str, args.out_dir / f"viz3d_planes_{cid}.png")
        render_3d_mesh(gt_ras, pred_ras, cid, m_str, args.out_dir / f"viz3d_mesh_{cid}.png")
        print(f"Đã xuất 3 mặt cắt + khối 3D cho {cid} ({m_str})")


if __name__ == "__main__":
    main()
