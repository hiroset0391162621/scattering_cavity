import math
import unittest

import numpy as np

from validation.resampling import gaps, lowest, quantile, resamples, shares


class ResamplingTest(unittest.TestCase):
    def test_all_resamples_are_counted(self):
        """重複を許して n 個選ぶ組は C(2n-1, n) 通りで，確率の和は 1．どの配置も平均して 1 回ずつ選ばれる．"""
        for n in (2, 3, 6):
            counts, weights = resamples(n)
            self.assertEqual(len(counts), math.comb(2 * n - 1, n))
            self.assertEqual(len({tuple(row) for row in counts}), len(counts))
            np.testing.assert_array_equal(counts.sum(1), n)
            self.assertAlmostEqual(weights.sum(), 1.0)
            np.testing.assert_allclose(weights @ counts, 1.0)
        counts, weights = resamples(6)
        self.assertAlmostEqual(weights[(counts == 1).all(1)][0], math.factorial(6) / 6 ** 6)
        self.assertAlmostEqual(weights[(counts == 6).any(1)].sum(), 6 / 6 ** 6)

    def test_rows_of_shares(self):
        """重みの行は，全部の配置，配置 1 つずつ，再標本の順で，どの行も和が 1．"""
        rows = shares(3)
        self.assertEqual(rows.shape, (1 + 3 + 10, 3))
        np.testing.assert_allclose(rows.sum(1), 1.0)
        np.testing.assert_allclose(rows[0], 1 / 3)
        np.testing.assert_array_equal(rows[1:4], np.eye(3))

    def test_weighted_quantile(self):
        values, even = np.array([3.0, 1.0, 2.0, 4.0]), np.full(4, 0.25)
        np.testing.assert_array_equal(quantile(values, even, (0.0, 0.25, 0.26, 0.5, 0.76, 1.0)), [1, 1, 2, 2, 4, 4])
        uneven = np.array([0.1, 0.1, 0.7, 0.1])                         # 値 2 に重みの 7 割がある
        np.testing.assert_array_equal(quantile(values, uneven, (0.05, 0.2, 0.5, 0.8, 0.95)), [1, 2, 2, 2, 4])

    def test_gaps_skip_what_was_not_measured(self):
        """測れなかった帯域（nan）は除き，表の範囲の外（理論値が nan）は無限大にする．"""
        theory = np.array([[[1.0, 2.0], [2.0, 2.0]], [[np.nan, np.nan], [4.0, 1.0]]])     # (半長, 密度, 帯域)
        measured = np.array([[1.0, 2.0], [2.0, np.nan]])                                    # (行, 帯域)
        found = gaps(theory, measured)
        np.testing.assert_allclose(found[0], [[0.0, np.log(2)], [np.inf, np.log(4)]])
        np.testing.assert_allclose(found[1], [[np.log(2), 0.0], [np.inf, np.log(2)]])
        i, j, value = lowest(found)
        np.testing.assert_array_equal([i, j], [[0, 0], [0, 1]])
        np.testing.assert_allclose(value, 0.0)


if __name__ == '__main__':
    unittest.main()
