"""Dữ liệu giả: kiểm tra chi phí và ZIP, không phải kết quả trên BraTS thật."""

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from test_eval_viz_midterm import create_fixture
from src.eval.export_transunet_results import collect_results, export_results
from src.train.transunet_runtime import merge_inference_cost, write_json


class TransUNetResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.base = Path(cls.directory.name)
        raw, pred, split, ids = create_fixture(cls.base)
        run = cls.base / "run01_seed42"
        run.mkdir()
        eval_dir = run / "eval_test"
        env = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg")
        commands = [
            ["src.eval.evaluate", "--raw-dir", str(raw), "--pred-dir", str(pred),
             "--splits", str(split), "--out-dir", str(eval_dir)],
            ["src.viz.overlay", "--raw-dir", str(raw), "--pred-dir", str(pred),
             "--metrics-csv", str(eval_dir / "per_case.csv"),
             "--out-dir", str(eval_dir / "figures"), "--per-group", "2"],
        ]
        for cmd in commands:
            subprocess.run([sys.executable, "-m", *cmd], env=env, check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for name, content in {
            "training_history.csv": "epoch,sec\n1,2\n2,3\n",
            "config_used.yaml": "model:\n  name: transunet\n",
            "environment.json": "{}",
        }.items(): (run / name).write_text(content)
        (run / "training_curves.png").write_bytes(b"synthetic-training-curve-fixture")
        shutil.copy2(split, run / "splits_used.json")
        with (pred / "pred_summary_test.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["case_id", "quick_dice_224"])
            w.writeheader()
            w.writerows(dict(case_id=cid, quick_dice_224=0.9) for cid in ids)
        inference = dict(dataset="brats2020", split_name="test", subset=False,
            n_cases=len(ids), case_ids=ids, gpu_name="synthetic-inference-device", batch_size=4,
            infer_sec_per_case=0.5, infer_peak_vram_mb=7.0,
            inference_time_scope="synthetic fixture only", save_features=False)
        training = dict(model_name="transunet_r50_vit_b16", params=100, trainable_params=100,
            peak_vram_mb=99.0, gpu_name="synthetic-training-device", batch_size=4, seed=42,
            sec_per_epoch=2.5, total_train_sec=5)
        write_json(pred / "inference_cost.json", inference)
        write_json(run / "compute_cost.json", merge_inference_cost(training, inference))
        cls.ids = ids

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        shutil.copytree(self.base / "run01_seed42", self.root / "run01_seed42")
        shutil.copytree(self.base / "pred", self.root / "pred")
        self.run = self.root / "run01_seed42"
        self.pred = self.root / "pred"
        self.evaluation = self.run / "eval_test"
        self.splits = self.run / "splits_used.json"

    def tearDown(self):
        self.temp.cleanup()

    def test_zip_has_results_prefix_and_excludes_heavy_or_secret_files(self):
        (self.run / "best_model.pth").write_text("synthetic checkpoint excluded")
        (self.run / "kaggle.json").write_text('{"key":"synthetic-do-not-export"}')
        destination = self.run / "transunet_results_for_git.zip"
        export_results(self.run, self.pred, self.evaluation, self.splits, destination)
        with zipfile.ZipFile(destination) as z:
            names = z.namelist()
            self.assertTrue(all(n.startswith("results/transunet/run01_seed42/") for n in names))
            self.assertFalse(any(n.endswith((".pth", ".nii.gz", "kaggle.json", ".npz")) for n in names))
            self.assertEqual(sum(n.endswith(".png") and "/figures/" in n for n in names), 6)
            self.assertIn("results/transunet/run01_seed42/export_manifest.json", names)
        self.assertFalse(destination.with_suffix(".zip.tmp").exists())

    def test_modified_prediction_is_rejected(self):
        (self.pred / f"{self.ids[0]}_pred_wt.nii.gz").write_bytes(b"changed-after-eval")
        with self.assertRaisesRegex(ValueError, "Mask đã thay đổi"):
            collect_results(self.run, self.pred, self.evaluation, self.splits)

    def test_export_cannot_overwrite_a_result_json(self):
        path = self.run / "compute_cost.json"
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "đuôi .zip"):
            export_results(self.run, self.pred, self.evaluation, self.splits, path)
        self.assertEqual(path.read_bytes(), before)

    def test_wrong_case_and_subset_manifest_are_rejected(self):
        manifest = self.evaluation / "run_manifest.json"
        value = json.loads(manifest.read_text(encoding="utf-8"))
        value["scope"] = "subset_smoke_test"
        write_json(manifest, value)
        with self.assertRaisesRegex(ValueError, "đánh giá đầy đủ"):
            collect_results(self.run, self.pred, self.evaluation, self.splits)

    def test_missing_overlay_is_rejected(self):
        next((self.evaluation / "figures").glob("*.png")).unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Thiếu hình"):
            collect_results(self.run, self.pred, self.evaluation, self.splits)

    def test_inference_cost_must_match_prediction_log(self):
        path = self.run / "compute_cost.json"
        value = json.loads(path.read_text())
        value["infer_sec_per_case"] = 999
        write_json(path, value)
        with self.assertRaisesRegex(ValueError, "không khớp log"):
            collect_results(self.run, self.pred, self.evaluation, self.splits)

    def test_inference_merge_preserves_training_measurements(self):
        training = dict(model_name="transunet_r50_vit_b16", peak_vram_mb=99,
                        gpu_name="train GPU", batch_size=8)
        inference = dict(infer_sec_per_case=0.2, n_cases=55, gpu_name="inference GPU",
                         batch_size=4, infer_peak_vram_mb=12, inference_time_scope="forward",
                         save_features=True)
        updated = merge_inference_cost(training, inference)
        self.assertEqual(updated["peak_vram_mb"], 99)
        self.assertEqual(updated["gpu_name"], "train GPU")
        self.assertEqual(updated["batch_size"], 8)
        self.assertEqual(updated["inference_peak_vram_mb"], 12)
        self.assertEqual(updated["inference_batch_size"], 4)
        self.assertNotIn("infer_sec_per_case", training)

    def test_invalid_inference_measurement_is_rejected(self):
        training = dict(model_name="transunet_r50_vit_b16")
        for bad in [float("nan"), float("inf"), -1]:
            with self.assertRaises(ValueError):
                merge_inference_cost(training, dict(infer_sec_per_case=bad, n_cases=55))


if __name__ == "__main__":
    unittest.main()
