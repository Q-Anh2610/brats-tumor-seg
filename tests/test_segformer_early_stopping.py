"""Kiểm tra dừng sớm và chọn checkpoint mà không cần GPU/dataset."""

import math
import unittest

from src.train.early_stopping import EarlyStopping


class EarlyStoppingTests(unittest.TestCase):
    def test_first_epoch_sets_reference(self):
        stopper = EarlyStopping(patience=10, min_delta=0.001)
        self.assertFalse(stopper.update(0.9))
        self.assertTrue(stopper.is_best)
        self.assertEqual(stopper.reference_score, 0.9)
        self.assertEqual(stopper.bad_epochs, 0)

    def test_small_gains_keep_best_checkpoint_without_resetting_wait(self):
        stopper = EarlyStopping(patience=10, min_delta=0.001)
        saved = []
        for epoch, dice in enumerate([0.9, 0.9004, 0.9008], 1):
            stopper.update(dice)
            if stopper.is_best:
                saved.append((epoch, dice))
        self.assertEqual(saved[-1], (3, 0.9008))
        self.assertEqual(stopper.best_score, 0.9008)
        self.assertEqual(stopper.reference_score, 0.9)
        self.assertEqual(stopper.bad_epochs, 2)

    def test_cumulative_gain_over_threshold_resets_wait(self):
        stopper = EarlyStopping(patience=10, min_delta=0.001)
        waits = []
        for dice in [0.9, 0.9004, 0.9008, 0.9012]:
            self.assertFalse(stopper.update(dice))
            waits.append(stopper.bad_epochs)
        self.assertEqual(waits, [0, 1, 2, 0])
        self.assertEqual(stopper.reference_score, 0.9012)

    def test_stop_at_tenth_bad_epoch_and_retain_small_best_gain(self):
        stopper = EarlyStopping(patience=10, min_delta=0.001)
        stopper.update(0.9)
        for _ in range(9):
            self.assertFalse(stopper.update(0.9001))
        self.assertTrue(stopper.update(0.9001))
        self.assertEqual(stopper.bad_epochs, 10)
        self.assertEqual(stopper.best_score, 0.9001)

    def test_equal_and_declining_scores_do_not_reset_wait(self):
        stopper = EarlyStopping(patience=3, min_delta=0.001)
        stopper.update(0.9)
        self.assertFalse(stopper.update(0.9))
        self.assertFalse(stopper.is_best)
        self.assertFalse(stopper.update(0.89))
        self.assertTrue(stopper.update(0.88))

    def test_threshold_is_strict(self):
        # Số biểu diễn chính xác dạng nhị phân, tránh nhập nhằng do float.
        stopper = EarlyStopping(patience=3, min_delta=0.125)
        stopper.update(0.5)
        stopper.update(0.625)
        self.assertEqual(stopper.bad_epochs, 1)
        stopper.update(0.75)
        self.assertEqual(stopper.bad_epochs, 0)

    def test_zero_delta_preserves_original_behavior(self):
        stopper = EarlyStopping(patience=2)
        stopper.update(0.9)
        stopper.update(0.900001)
        self.assertEqual(stopper.bad_epochs, 0)
        self.assertFalse(stopper.update(0.900001))
        self.assertTrue(stopper.update(0.899))

    def test_invalid_configuration_is_rejected(self):
        for patience, delta in [(0, 0.001), (-1, 0.001), (10, -0.1),
                                (10, math.nan), (10, math.inf)]:
            with self.subTest(patience=patience, delta=delta):
                with self.assertRaises(ValueError):
                    EarlyStopping(patience, delta)

    def test_nonfinite_score_does_not_change_state(self):
        stopper = EarlyStopping(patience=10, min_delta=0.001)
        stopper.update(0.9)
        for score in [math.nan, math.inf, -math.inf]:
            with self.assertRaises(ValueError):
                stopper.update(score)
        self.assertEqual(stopper.best_score, 0.9)
        self.assertEqual(stopper.reference_score, 0.9)
        self.assertEqual(stopper.bad_epochs, 0)


if __name__ == '__main__':
    unittest.main()
