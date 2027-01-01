"""Kiểm thử resume/ghi checkpoint/log trên dữ liệu giả và model nhỏ, không train BraTS."""

import contextlib
import io
import json
import random
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from src.train.early_stopping import EarlyStopping
from src.train.live_output import run_live
from src.train.transunet_checkpoint import capture_rng, load_full, restore_rng, restore_stopper, save_atomic, stopper_state
from src.train import train_transunet as training


class CheckpointTests(unittest.TestCase):
    def test_atomic_failure_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last_model.pth"
            save_atomic({"epoch": 3}, path)
            before = path.read_bytes()
            def fail(value, temporary):
                Path(temporary).write_bytes(b"partial")
                raise RuntimeError("synthetic write interruption")
            with patch("src.train.transunet_checkpoint.torch.save", side_effect=fail):
                with self.assertRaises(RuntimeError): save_atomic({"epoch": 4}, path)
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse(path.with_suffix(".pth.tmp").exists())

    def test_legacy_weights_only_checkpoint_is_not_misrepresented_as_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last_model.pth"
            save_atomic({"epoch": 8, "model_state_dict": {}}, path)
            with self.assertRaisesRegex(ValueError, "Checkpoint cũ chỉ có trọng số"):
                load_full(path)

    def test_rng_restore(self):
        random.seed(42); np.random.seed(42); torch.manual_seed(42)
        state = capture_rng()
        expected = (random.random(), np.random.rand(), torch.rand(3))
        restore_rng(state)
        actual = (random.random(), np.random.rand(), torch.rand(3))
        self.assertEqual(expected[0], actual[0])
        self.assertEqual(expected[1], actual[1])
        torch.testing.assert_close(expected[2], actual[2], rtol=0, atol=0)

    def test_early_stopping_wait_is_preserved(self):
        original = EarlyStopping(10, 0.001)
        for score in [0.9, 0.9001, 0.899]: original.update(score)
        resumed = EarlyStopping(10, 0.001)
        restore_stopper(resumed, stopper_state(original))
        self.assertEqual(resumed.bad_epochs, 2)
        resumed.update(0.899)
        self.assertEqual(resumed.bad_epochs, 3)
        with self.assertRaises(ValueError):
            restore_stopper(EarlyStopping(5, 0.001), stopper_state(original))


class LiveOutputTests(unittest.TestCase):
    def test_output_is_forwarded_before_child_finishes(self):
        observed = []
        class Capture(io.StringIO):
            def write(self, value):
                if "child-first" in value: observed.append(time.perf_counter())
                return super().write(value)
        stream = Capture()
        command = [sys.executable, "-u", "-c", "import time; print('child-first'); time.sleep(0.4); print('child-last')"]
        with contextlib.redirect_stdout(stream): run_live(command)
        end = time.perf_counter()
        self.assertIn("child-last", stream.getvalue())
        self.assertEqual(len(observed), 1)
        self.assertGreater(end - observed[0], 0.2)

    def test_failed_child_raises(self):
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError) as caught:
                run_live([sys.executable, "-u", "-c", "raise SystemExit(7)"])
        self.assertEqual(caught.exception.returncode, 7)


class ResumeIntegrationTests(unittest.TestCase):
    def test_train_pause_resume_matches_continuous_optimizer_and_scheduler(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, cache = root / "data", root / "cache"
            (data / "cases").mkdir(parents=True)
            rng = np.random.default_rng(42)
            ids = [f"BraTS20_Training_{i:03d}" for i in [1, 2, 3]]
            for cid in ids:
                images = rng.normal(size=(2, 4, 224, 224)).astype(np.float32)
                masks = np.zeros((2, 224, 224), dtype=np.uint8)
                masks[:, 60:160, 70:170] = 1
                np.savez(data / "cases" / f"{cid}.npz", images=images, masks=masks,
                    slice_has_tumor=np.ones(2,dtype=np.uint8), slice_has_brain=np.ones(2,dtype=np.uint8))
            split = root / "splits.json"
            split.write_text(json.dumps({"splits": {"train": [ids[0]], "val": [ids[1]], "test": [ids[2]]}}))
            cfg = yaml.safe_load(Path("configs/train_transunet.yaml").read_text(encoding="utf-8"))
            cfg["splits"]["splits_file"] = str(split)
            cfg["model"]["pretrained"] = False
            cfg["training"].update(epochs=2,batch_size=2,num_workers=0,amp=False)
            cfg["augmentation"]["horizontal_flip_p"] = 0
            cfg["augmentation"]["vertical_flip_p"] = 0
            cfg["augmentation"]["affine"]["p"] = 0
            cfg["augmentation"]["intensity"].update(brightness_contrast_p=0,gaussian_noise_p=0)
            config = root / "config.yaml"
            config.write_text(yaml.safe_dump(cfg))
            def run(output, *extra):
                argv = ["train_transunet", "--config", str(config), "--data-dir", str(data),
                        "--cache-dir", str(cache), "--output-dir", str(output), *map(str, extra)]
                with patch.object(sys,"argv",argv), patch.object(training,"build_transunet",side_effect=lambda *a:torch.nn.Conv2d(4,1,1)), contextlib.redirect_stdout(io.StringIO()):
                    training.main()
            continuous, resumed = root / "continuous", root / "resumed"
            run(continuous)
            run(resumed, "--stop-after-epoch", 1)
            pause = load_full(resumed / "last_model.pth")
            self.assertEqual(pause["epoch"], 1)
            self.assertTrue(pause["optimizer_state_dict"]["state"])
            run(resumed, "--resume", resumed / "last_model.pth")
            a, b = load_full(continuous / "last_model.pth"), load_full(resumed / "last_model.pth")
            self.assertEqual([r["epoch"] for r in b["history"]], [1, 2])
            self.assertEqual(a["scheduler_state_dict"], b["scheduler_state_dict"])
            self.assertEqual(a["early_stopping_state"], b["early_stopping_state"])
            for key in a["model_state_dict"]:
                torch.testing.assert_close(a["model_state_dict"][key], b["model_state_dict"][key], rtol=0, atol=0)
            for key, state in a["optimizer_state_dict"]["state"].items():
                for name, value in state.items():
                    torch.testing.assert_close(value,b["optimizer_state_dict"]["state"][key][name],rtol=0,atol=0)
            self.assertEqual(json.loads((resumed/"compute_cost.json").read_text())["training_status"],"completed")
            before = (resumed/"last_model.pth").read_bytes()
            run(resumed, "--resume", resumed / "last_model.pth")
            self.assertEqual((resumed/"last_model.pth").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
