"""Kiểm tra ghép cặp, HD95 vô hạn và phạm vi fit PCA, không dùng GPU."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

MODULE = Path(__file__).resolve().parents[1] / 'src/analysis/stats_and_domain.py'
spec = importlib.util.spec_from_file_location('stats_and_domain_under_test', MODULE)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class StatisticalAnalysisTests(unittest.TestCase):
    def test_patient_alignment_reorders_and_rejects_missing_or_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'scores.csv'
            frame = pd.DataFrame({'case_id': ['b', 'a'], 'dice': [0.6, 0.8], 'iou': [0.4, 0.7], 'hd95_mm': [2., 1.]})
            frame.to_csv(path, index=False)
            actual = analysis.load_scores(path, ['a', 'b'])
            self.assertEqual(actual.index.tolist(), ['a', 'b'])
            self.assertEqual(actual.loc['a', 'dice'], 0.8)
            with self.assertRaises(ValueError):
                analysis.load_scores(path, ['a', 'c'])
            frame.loc[1, 'case_id'] = 'b'
            frame.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                analysis.load_scores(path, ['a', 'b'])

    def test_holm_known_adjustment_and_nan(self):
        np.testing.assert_allclose(analysis.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertTrue(np.isnan(analysis.holm([0.02, np.nan])[1]))
        with self.assertRaises(ValueError):
            analysis.holm([1.1])

    def test_hd95_excludes_only_nonfinite_pairs_and_reports_ids(self):
        a = pd.DataFrame({'hd95_mm': [np.inf, 1., 2., 3.]}, index=['empty', 'x', 'y', 'z'])
        b = pd.DataFrame({'hd95_mm': [np.inf, 2., 4., 5.]}, index=a.index)
        result = analysis.signed_test(a, b, 'hd95_mm', resamples=999)
        self.assertEqual(result['n_total'], 4)
        self.assertEqual(result['n_pairs_used'], 3)
        self.assertEqual(result['n_nonfinite_pairs_excluded'], 1)
        self.assertEqual(result['excluded_case_ids'], '["empty"]')
        self.assertEqual(result['wins_a'], 3)
        self.assertGreater(result['rank_biserial_favoring_a'], 0)
        with self.assertRaises(ValueError):
            analysis.signed_test(a, b.iloc[::-1], 'hd95_mm')

    def test_equal_differences_are_not_significant_and_sign_reversal_matches(self):
        a = pd.DataFrame({'dice': [0., .4, .6, .8, .9]}, index=list('abcde'))
        same = analysis.signed_test(a, a, 'dice', resamples=999)
        self.assertEqual(same['p_raw'], 1.)
        self.assertEqual(same['n_zero_differences'], 5)
        b = a.copy()
        b['dice'] = [0., .3, .4, .5, .6]
        ab = analysis.signed_test(a, b, 'dice', resamples=999)
        ba = analysis.signed_test(b, a, 'dice', resamples=999)
        self.assertAlmostEqual(ab['p_raw'], ba['p_raw'])
        self.assertAlmostEqual(ab['rank_biserial_favoring_a'], -ba['rank_biserial_favoring_a'])
        self.assertEqual(ab['n_zero_differences'], 1)

    def test_target_domain_does_not_change_source_scaler_or_pca(self):
        rng = np.random.default_rng(3)
        source = rng.normal(size=(10, 5))
        target = rng.normal(size=(7, 5))
        xy, scaler, pca = analysis.source_pca(source, target)
        changed, changed_scaler, _ = analysis.source_pca(source, target + 1000)
        np.testing.assert_allclose(scaler.mean_, source.mean(axis=0))
        np.testing.assert_allclose(scaler.mean_, changed_scaler.mean_)
        np.testing.assert_allclose(xy[:10], changed[:10])
        self.assertEqual(xy.shape, (17, 2))
        self.assertEqual(pca.n_components_, 2)

    def test_spearman_permutation_known_small_sample_and_constant(self):
        x = np.column_stack([np.arange(4), np.ones(4)])
        rho, p = analysis.correlation_permutations(x, np.arange(4), seed=42, resamples=9999)
        self.assertAlmostEqual(rho[0], 1.)
        # For four distinct ordered values the two extreme permutations have probability 2/24.
        self.assertLess(abs(p[0] - 2 / 24), 0.02)
        self.assertTrue(np.isnan(rho[1]) and np.isnan(p[1]))


if __name__ == '__main__':
    unittest.main()
