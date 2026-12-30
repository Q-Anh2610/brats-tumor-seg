"""Kiểm tra hợp đồng model, gradient, chuyển 4 kênh và checkpoint, không tải mạng."""
import io
import unittest
from unittest.mock import patch

import torch
from transformers import SegformerConfig, SegformerModel

from src.models.segformer import build_segformer_b0


class SegFormerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_full_resolution_binary_logits_and_gradient(self):
        model = build_segformer_b0(pretrained=False)
        x = torch.randn(2, 4, 224, 224)
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, 1, 224, 224))
        targets = torch.zeros_like(logits)
        targets[:, :, 70:130, 70:130] = 1
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
        loss.backward()
        first = model.network.segformer.encoder.patch_embeddings[0].proj
        last = model.network.decode_head.classifier
        for grad in [first.weight.grad, last.weight.grad]:
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad.abs().sum()), 0)

    def test_checkpoint_roundtrip_offline(self):
        model = build_segformer_b0(pretrained=False).eval()
        x = torch.randn(1, 4, 64, 96)
        with torch.no_grad():
            expected = model(x)
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        buf.seek(0)
        restored = build_segformer_b0(pretrained=False).eval()
        restored.load_state_dict(torch.load(buf, weights_only=True))
        with torch.no_grad():
            torch.testing.assert_close(expected, restored(x))

    def test_pretrained_rgb_adaptation_preserves_identical_channel_response(self):
        encoder = SegformerModel(SegformerConfig())
        old = encoder.encoder.patch_embeddings[0].proj
        old_weight = old.weight.detach().clone()
        old_bias = old.bias.detach().clone()
        with patch('src.models.segformer.SegformerModel.from_pretrained',
                   return_value=(encoder, {'missing_keys': [], 'mismatched_keys': []})):
            model = build_segformer_b0(pretrained=True)
        new = model.network.segformer.encoder.patch_embeddings[0].proj
        self.assertEqual(new.in_channels, 4)
        torch.testing.assert_close(new.weight.sum(1), old_weight.sum(1))
        torch.testing.assert_close(new.bias, old_bias)

    def test_reject_incompatible_channels_or_classes(self):
        with self.assertRaises(ValueError):
            build_segformer_b0(in_channels=3, pretrained=False)
        with self.assertRaises(ValueError):
            build_segformer_b0(classes=2, pretrained=False)


if __name__ == '__main__':
    unittest.main()
