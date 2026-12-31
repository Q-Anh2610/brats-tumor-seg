"""Hậu xử lý 3D trên mask NIfTI nhị phân (<case_id>_pred_wt.nii.gz) bằng thành phần liên thông."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import generate_binary_structure, label as cc_label
from tqdm import tqdm


def make_structure(connectivity: int) -> np.ndarray:
    if connectivity == 6:
        return generate_binary_structure(3, 1)
    if connectivity == 18:
        return generate_binary_structure(3, 2)
    if connectivity == 26:
        return generate_binary_structure(3, 3)
    raise ValueError(f"connectivity phải là 6, 18 hoặc 26; nhận được {connectivity}")


def postprocess_mask_3d(
    mask: np.ndarray,
    mode: str = "lcc",
    min_voxels: int = 500,
    rel_ratio: float = 0.10,
    connectivity: int = 26,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Lọc thành phần liên thông 3D trên mask nhị phân [X, Y, Z].

    Các chế độ hỗ trợ:
      - 'raw': giữ nguyên không xử lý.
      - 'lcc': chỉ giữ thành phần liên thông lớn nhất (Largest Connected Component).
      - 'min_size': loại các cụm có thể tích < min_voxels (nếu mọi cụm đều nhỏ hơn ngưỡng,
                    vẫn giữ lại cụm lớn nhất để không tạo mask rỗng gây HD95 = inf).
      - 'rel_size': giữ các cụm có thể tích >= rel_ratio * max_component_size.
    """
    binary = (mask > 0).astype(np.uint8)
    voxels_before = int(binary.sum())

    if voxels_before == 0 or mode == "raw":
        stats = {
            "n_comp_before": 0 if voxels_before == 0 else int(cc_label(binary, structure=make_structure(connectivity))[1]),
            "n_comp_after": 0 if voxels_before == 0 else int(cc_label(binary, structure=make_structure(connectivity))[1]),
            "voxels_before": voxels_before,
            "voxels_after": voxels_before,
            "voxels_removed": 0,
        }
        return binary, stats

    struct = make_structure(connectivity)
    labeled, n_comp = cc_label(binary, structure=struct)
    if n_comp <= 1:
        return binary, {
            "n_comp_before": int(n_comp),
            "n_comp_after": int(n_comp),
            "voxels_before": voxels_before,
            "voxels_after": voxels_before,
            "voxels_removed": 0,
        }

    # Đếm kích thước từng thành phần (nhãn 1..n_comp)
    sizes = np.bincount(labeled.ravel())[1:]  # bỏ nhãn nền 0
    max_idx = int(np.argmax(sizes))
    max_size = int(sizes[max_idx])

    if mode == "lcc":
        keep_labels = [max_idx + 1]
    elif mode == "min_size":
        keep_labels = [i + 1 for i, sz in enumerate(sizes) if int(sz) >= int(min_voxels)]
        if not keep_labels:
            keep_labels = [max_idx + 1]
    elif mode == "rel_size":
        thresh = max_size * float(rel_ratio)
        keep_labels = [i + 1 for i, sz in enumerate(sizes) if float(sz) >= thresh]
        if not keep_labels:
            keep_labels = [max_idx + 1]
    else:
        raise ValueError(f"Chế độ hậu xử lý không hợp lệ: {mode}")

    out = np.isin(labeled, keep_labels).astype(np.uint8)
    voxels_after = int(out.sum())
    return out, {
        "n_comp_before": int(n_comp),
        "n_comp_after": int(len(keep_labels)),
        "voxels_before": voxels_before,
        "voxels_after": voxels_after,
        "voxels_removed": int(voxels_before - voxels_after),
    }


def apply_postprocess_dir(
    in_dir: Path,
    out_dir: Path,
    mode: str = "lcc",
    min_voxels: int = 500,
    rel_ratio: float = 0.10,
    connectivity: int = 26,
) -> list[dict]:
    """Áp dụng hậu xử lý 3D cho toàn bộ file *_pred_wt.nii.gz trong in_dir và lưu sang out_dir."""
    pred_files = sorted(Path(in_dir).glob("*_pred_wt.nii.gz"))
    if not pred_files:
        raise FileNotFoundError(f"Không tìm thấy file *_pred_wt.nii.gz nào trong {in_dir}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for pf in tqdm(pred_files, desc=f"Postprocess 3D ({mode})"):
        cid = pf.name[: -len("_pred_wt.nii.gz")]
        nii = nib.load(str(pf))
        arr = np.asarray(nii.dataobj)
        cleaned, stats = postprocess_mask_3d(
            arr,
            mode=mode,
            min_voxels=min_voxels,
            rel_ratio=rel_ratio,
            connectivity=connectivity,
        )
        out_nii = nib.Nifti1Image(cleaned, affine=nii.affine)
        out_nii.set_data_dtype(np.uint8)
        out_nii.header.set_xyzt_units("mm")
        nib.save(out_nii, str(out_dir / pf.name))

        removed_pct = (
            round(100.0 * stats["voxels_removed"] / stats["voxels_before"], 3)
            if stats["voxels_before"] > 0
            else 0.0
        )
        rows.append({"case_id": cid, **stats, "removed_pct": removed_pct})

    csv_path = out_dir / "postprocess_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    cfg_meta = {
        "in_dir": str(Path(in_dir).resolve()),
        "out_dir": str(out_dir.resolve()),
        "mode": mode,
        "min_voxels": int(min_voxels),
        "rel_ratio": float(rel_ratio),
        "connectivity": int(connectivity),
        "n_cases": len(rows),
        "cases_modified": sum(1 for r in rows if r["voxels_removed"] > 0),
        "total_voxels_removed": sum(int(r["voxels_removed"]) for r in rows),
    }
    (out_dir / "postprocess_config.json").write_text(
        json.dumps(cfg_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"Hoàn tất hậu xử lý ({mode}) trên {len(rows)} ca -> {out_dir} | "
        f"Số ca được lọc nhiễu: {cfg_meta['cases_modified']}/{len(rows)}"
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Áp dụng hậu xử lý 3D cho thư mục mask *_pred_wt.nii.gz")
    parser.add_argument("--in-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mode", type=str, default="lcc", choices=["raw", "lcc", "min_size", "rel_size"])
    parser.add_argument("--min-voxels", type=int, default=500)
    parser.add_argument("--rel-ratio", type=float, default=0.10)
    parser.add_argument("--connectivity", type=int, default=26, choices=[6, 18, 26])
    args = parser.parse_args()

    apply_postprocess_dir(
        in_dir=args.in_dir,
        out_dir=args.out_dir,
        mode=args.mode,
        min_voxels=args.min_voxels,
        rel_ratio=args.rel_ratio,
        connectivity=args.connectivity,
    )


if __name__ == "__main__":
    main()
