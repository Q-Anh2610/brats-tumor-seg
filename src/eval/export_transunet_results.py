"""Kiểm tra và đóng gói kết quả nhỏ của TransUNet, không chứa checkpoint/MRI."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import zipfile
from pathlib import Path

from src.eval.nifti_io import read_split


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require_cases(rows: list[dict], expected: list[str], label: str) -> None:
    ids = [r["case_id"] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError(f"{label}: ID trùng hoặc không khớp đầy đủ tập test")


def collect_results(run_dir: Path, pred_dir: Path, eval_dir: Path, splits: Path) -> tuple[dict[str, Path], dict]:
    """Chỉ nhận bảng full test và overlay, đối chiếu hash mask đã được chấm."""
    expected = read_split(splits, "test")
    files = {name: run_dir / name for name in [
        "training_history.csv", "training_curves.png", "compute_cost.json",
        "config_used.yaml", "splits_used.json", "environment.json",
    ]}
    files.update({f"eval_test/{name}": eval_dir / name for name in [
        "per_case.csv", "summary.csv", "run_manifest.json", "figures/selection.json",
    ]})
    files.update({name: pred_dir / name for name in ["pred_summary_test.csv", "inference_cost.json"]})
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Thiếu kết quả: {missing}")
    if sha256(run_dir / "splits_used.json") != sha256(splits):
        raise ValueError("Split đánh giá khác bản split đã lưu lúc train")
    scores = read_csv(eval_dir / "per_case.csv")
    require_cases(scores, expected, "per_case.csv")
    require_cases(read_csv(pred_dir / "pred_summary_test.csv"), expected, "pred_summary_test.csv")
    for row in scores:
        for metric in ["dice", "iou"]:
            value = float(row[metric])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{row['case_id']}: {metric} không hợp lệ")
        distance = float(row["hd95_mm"])
        if math.isnan(distance) or distance < 0:
            raise ValueError("HD95 không hợp lệ; giữ inf khi có mask rỗng, không thay bằng 0")
    summary = read_csv(eval_dir / "summary.csv")
    if {r["metric"] for r in summary} != {"dice", "iou", "hd95_mm"} or len(summary) != 3:
        raise ValueError("summary.csv thiếu hoặc trùng metric")
    if any(int(r["n_total"]) != len(expected) for r in summary):
        raise ValueError("Số ca trong summary.csv không khớp tập test")
    evaluation = json.loads((eval_dir / "run_manifest.json").read_text(encoding="utf-8"))
    if (evaluation.get("scope") != "full_split" or evaluation.get("split_name") != "test"
            or evaluation.get("n_cases") != len(expected)
            or evaluation.get("split_sha256") != sha256(splits)
            or evaluation.get("metrics", {}).get("grid") != "original"):
        raise ValueError("Manifest không phải đánh giá đầy đủ test trên lưới gốc")
    audited = evaluation.get("inputs", [])
    require_cases(audited, expected, "manifest inputs")
    for record in audited:
        pred = pred_dir / f"{record['case_id']}_pred_wt.nii.gz"
        if not pred.is_file() or sha256(pred) != record.get("pred_sha256"):
            raise ValueError(f"Mask đã thay đổi sau đánh giá: {record['case_id']}")
    inference = json.loads((pred_dir / "inference_cost.json").read_text(encoding="utf-8"))
    if (inference.get("dataset") != "brats2020" or inference.get("split_name") != "test"
            or inference.get("subset") is not False or inference.get("n_cases") != len(expected)
            or len(inference.get("case_ids", [])) != len(expected)
            or set(inference.get("case_ids", [])) != set(expected)):
        raise ValueError("Log inference không phải full test BraTS 2020")
    cost = json.loads((run_dir / "compute_cost.json").read_text(encoding="utf-8"))
    if cost.get("model_name") != "transunet_r50_vit_b16":
        raise ValueError("compute_cost.json không thuộc TransUNet")
    keys = {"params", "trainable_params", "peak_vram_mb", "gpu_name", "batch_size", "seed",
            "sec_per_epoch", "total_train_sec", "infer_sec_per_case", "inference_gpu_name",
            "inference_batch_size", "inference_n_cases", "inference_peak_vram_mb"}
    if not keys.issubset(cost):
        raise ValueError(f"Log chi phí còn thiếu trường: {sorted(keys - set(cost))}")
    if cost["inference_n_cases"] != len(expected) or cost["infer_sec_per_case"] is None:
        raise ValueError("Chưa có phép đo inference đầy đủ test")
    if not math.isclose(float(cost["infer_sec_per_case"]), float(inference["infer_sec_per_case"]), rel_tol=1e-9):
        raise ValueError("Chi phí inference không khớp log của bộ dự đoán")
    selection = json.loads((eval_dir / "figures/selection.json").read_text(encoding="utf-8"))
    if not isinstance(selection, list) or len(selection) < 6:
        raise ValueError("Cần ít nhất sáu overlay đại diện")
    selected_ids = [r["case_id"] for r in selection]
    if len(selected_ids) != len(set(selected_ids)) or not set(selected_ids).issubset(expected):
        raise ValueError("Overlay trùng bệnh nhân hoặc ngoài tập test")
    for record in selection:
        name = record["figure"]
        if Path(name).name != name or not name.endswith(".png"):
            raise ValueError("Tên file overlay không hợp lệ")
        image = eval_dir / "figures" / name
        if not image.is_file() or image.stat().st_size == 0:
            raise FileNotFoundError(f"Thiếu hình: {image}")
        files[f"eval_test/figures/{name}"] = image
    feature_csv = pred_dir / "encoder_features_test.csv"
    if feature_csv.is_file():
        require_cases(read_csv(feature_csv), expected, "encoder_features_test.csv")
        files[feature_csv.name] = feature_csv
    return files, {"case_ids": expected, "cost": cost, "summary": summary}


def export_results(run_dir: Path, pred_dir: Path, eval_dir: Path, splits: Path, destination: Path) -> Path:
    if destination.suffix.lower() != ".zip":
        raise ValueError("File xuất phải có đuôi .zip, không ghi đè bảng kết quả")
    files, report = collect_results(run_dir, pred_dir, eval_dir, splits)
    run_name = run_dir.name
    if not run_name or run_name in {".", ".."}:
        raise ValueError("Tên run không hợp lệ")
    prefix = f"results/transunet/{run_name}"
    export_manifest = {
        "model": "transunet_r50_vit_b16", "run": run_name, "n_cases": len(report["case_ids"]),
        "case_ids": report["case_ids"], "split_sha256": sha256(splits),
        "files": {rel: sha256(path) for rel, path in files.items()},
        "excludes": ["checkpoint .pth", "MRI/mask NIfTI", "NPZ/cache", "kaggle.json"],
    }
    readme = f"""# TransUNet – {run_name}

Đánh giá đầy đủ {len(report['case_ids'])} ca test BraTS 2020 trên lưới gốc.
`per_case.csv`, `summary.csv` là điểm chính thức; pred_summary_test chỉ kiểm tra lưới 224.
compute_cost.json giữ GPU/batch/VRAM train và suy luận ở các trường riêng biệt.
Đọc epoch_time_scope, total_time_scope và inference_time_scope khi so sánh chi phí.
Checkpoint và mask NIfTI giữ trên Drive, không nằm trong gói này.
export_manifest.json ghi hash các file được đóng gói.
"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for rel, path in files.items():
                archive.write(path, f"{prefix}/{rel}")
            archive.writestr(f"{prefix}/README_RESULTS.md", readme)
            archive.writestr(f"{prefix}/export_manifest.json", json.dumps(export_manifest, ensure_ascii=False, indent=2))
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--pred-dir", type=Path)
    p.add_argument("--eval-dir", type=Path)
    p.add_argument("--splits", type=Path)
    p.add_argument("--zip-path", type=Path)
    a = p.parse_args()
    pred = a.pred_dir or a.run_dir / "preds_test_3d"
    evaluation = a.eval_dir or a.run_dir / "eval_test"
    splits = a.splits or a.run_dir / "splits_used.json"
    destination = a.zip_path or a.run_dir / "transunet_results_for_git.zip"
    print("Đã kiểm tra và đóng gói:", export_results(a.run_dir, pred, evaluation, splits, destination))


if __name__ == "__main__":
    main()
