"""Kiểm thử TransUNet thật trên CPU; không tải pretrained hoặc dữ liệu BraTS."""

import gc
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.models.transunet import build_transunet
from src.models.unetpp import SoftDiceBCELoss
from src.train.predict_transunet import collect_cases
from src.train.transunet_runtime import training_cost, write_json


class TransUNetModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = build_transunet(pretrained=False)

    @classmethod
    def tearDownClass(cls):
        del cls.model
        gc.collect()

    def tearDown(self):
        self.model.zero_grad(set_to_none=True)
        gc.collect()

    def test_01_encoder_matches_timm_and_skip_shapes(self):
        self.model.eval()
        x = torch.randn(1, 4, 224, 224)
        with torch.no_grad():
            encoded, skips = self.model.encode(x)
            expected = self.model.encoder.forward_features(x)
        self.assertEqual(tuple(encoded.shape), (1, 768, 14, 14))
        self.assertEqual([tuple(s.shape[1:]) for s in skips],
                         [(512, 28, 28), (256, 56, 56), (64, 112, 112)])
        self.assertEqual(tuple(expected.shape), (1, 196, 768))
        torch.testing.assert_close(encoded.flatten(2).transpose(1, 2), expected)

    def test_02_binary_logits_gradient_and_weight_update(self):
        self.model.train()
        x = torch.randn(1, 4, 224, 224)
        y = torch.zeros(1, 1, 224, 224)
        y[:, :, 50:150, 60:160] = 1
        opt = torch.optim.SGD(self.model.parameters(), lr=0.01)
        logits = self.model(x)
        self.assertEqual(tuple(logits.shape), tuple(y.shape))
        loss = SoftDiceBCELoss()(logits, y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        first = self.model.encoder.patch_embed.backbone.stem.conv
        for parameter in [first.weight, self.model.encoder.blocks[0].attn.qkv.weight,
                          self.model.segmentation_head.weight]:
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0)
        self.assertTrue((first.weight.grad.abs().sum(dim=(0,2,3)) > 0).all())
        before = self.model.segmentation_head.weight.detach().clone()
        opt.step()
        self.assertFalse(torch.equal(before, self.model.segmentation_head.weight))

    def test_03_checkpoint_roundtrip_needs_no_pretrained_download(self):
        self.model.eval()
        x = torch.randn(1, 4, 224, 224)
        with torch.no_grad(): expected = self.model(x)
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "checkpoint.pth"
            torch.save(self.model.state_dict(), p)
            restored = build_transunet(pretrained=False).eval()
            restored.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
            with torch.no_grad(): actual = restored(x)
            torch.testing.assert_close(actual, expected)
            del restored

    def test_04_feature_vector_and_prediction_agree(self):
        self.model.eval()
        x = torch.randn(1, 4, 224, 224)
        with torch.no_grad():
            logits, features = self.model.forward_with_features(x)
            expected = self.model(x)
        self.assertEqual(tuple(features.shape), (1, 768))
        self.assertTrue(torch.isfinite(features).all())
        torch.testing.assert_close(logits, expected)

    def test_05_reject_wrong_shape_and_configuration(self):
        for x in [torch.zeros(1,3,224,224), torch.zeros(1,4,128,128), torch.zeros(4,224,224)]:
            with self.assertRaises(ValueError): self.model(x)
        with self.assertRaises(ValueError): build_transunet(in_channels=3, pretrained=False)
        with self.assertRaises(ValueError): build_transunet(classes=2, pretrained=False)


class TransUNetPipelineTests(unittest.TestCase):
    def test_case_selection_uses_fixed_split_and_marks_explicit_subset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'cases').mkdir()
            (root/'metadata').mkdir()
            ids = [f'BraTS20_Training_{i:03d}' for i in [1,2,3]]
            split = root/'splits.json'
            write_json(split, {'splits':dict(train=[ids[0]],val=[ids[1]],test=[ids[2]])})
            for cid in ids:
                (root/'cases'/f'{cid}.npz').touch()
                (root/'metadata'/f'{cid}.json').write_text('{}')
            chosen,_=collect_cases(root,'brats2020',split,'test')
            self.assertEqual(chosen,[ids[2]])
            with self.assertRaises(ValueError):
                collect_cases(root,'brats2020',split,'test',ids[0])
            write_json(root/'index.json',[dict(case_id='Africa_001',group='95_Glioma')])
            (root/'cases/Africa_001.npz').touch()
            (root/'metadata/Africa_001.json').write_text('{}')
            chosen,groups=collect_cases(root,'africa',split,'test')
            self.assertEqual(chosen,['Africa_001'])
            self.assertEqual(groups['Africa_001'],'95_Glioma')

    def test_compute_cost_schema_on_cpu(self):
        cfg = dict(model=dict(encoder_name='test',pretrained=False),
                   project=dict(seed=42), training=dict(batch_size=4,amp=True), loss=dict(name='dice'))
        model=torch.nn.Linear(3,1)
        report=training_cost(model,torch.device('cpu'),cfg,[dict(sec=2),dict(sec=4)],9,2,0.9)
        self.assertEqual(report['params'],4)
        self.assertEqual(report['sec_per_epoch'],3)
        self.assertEqual(report['epochs_completed'],2)
        self.assertIsNone(report['peak_vram_mb'])
        self.assertIsNone(report['infer_sec_per_case'])
        self.assertFalse(report['amp'])
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'compute_cost.json'
            write_json(p,report)
            self.assertEqual(json.loads(p.read_text())['best_epoch'],2)
            self.assertFalse(p.with_suffix('.json.tmp').exists())


if __name__ == '__main__':
    unittest.main()
