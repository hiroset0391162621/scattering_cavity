"""validation/lengths.py（長さに分布のあるクラックの平均的な波）の確認．理論の表がなければ，表を使う試験は飛ばす．"""
import unittest
import warnings

import numpy as np

from crackscatter import Family
from crackscatter.population import PowerLaw
from crackscatter.theory import effective_wavenumbers
from validation import lengths
from validation import stiffness as st
from validation.dense_media import UNIT


class Weights(unittest.TestCase):
    def test_weights_follow_the_power_law(self):
        pairs, exponents = np.array([(0, 12), (3, 3), (4, 6)]), np.array([1.0, 3.0, 4.5])
        weights = lengths.mixing_weights(pairs, exponents)
        np.testing.assert_allclose(weights.sum(-1), 1.0)
        # 下限 = 上限の組は，その半長だけ
        self.assertEqual(np.flatnonzero(weights[1, 0]).tolist(), [3 * lengths.EVERY])
        # 内側の点では，重みが a^(3 − γ) に比例する
        inner = slice(4 * lengths.EVERY + 1, 6 * lengths.EVERY)
        for e, exponent in enumerate(exponents):
            ratio = weights[2, e, inner] / st.HALVES[inner] ** (3 - exponent)
            np.testing.assert_allclose(ratio, ratio[0])
        # γ = 3 では，長さの対数について一様
        np.testing.assert_allclose(weights[0, 1, 1:-1], weights[0, 1, 1])

    def test_weights_agree_with_the_package(self):
        """密度の割合で重みをつけた半長の平均が，PowerLaw の代表の長さでの値と合う．"""
        weights = lengths.mixing_weights(np.array([(0, 12), (2, 9)]), np.array([2.0, 3.5]))
        for p, (i, j) in enumerate(((0, 12), (2, 9))):
            for e, exponent in enumerate((2.0, 3.5)):
                length, share = PowerLaw(2 * lengths.CUTS[i], 2 * lengths.CUTS[j], exponent).classes()
                self.assertAlmostEqual(weights[p, e] @ st.HALVES / (share @ length / 2), 1.0, delta=2e-3)

    def test_grid_is_part_of_the_single_length_grid(self):
        self.assertTrue(set(lengths.CUTS) <= set(st.HALVES))
        self.assertTrue(np.isin(np.round(lengths.DENSITIES, 12), np.round(st.finer(st.DENSITY), 12)).all())
        self.assertEqual(len(lengths.PAIRS), 91)


@unittest.skipUnless(st.TABLE.exists(), '理論の表（results/stiffness_table.npz）がない')
class Models(unittest.TestCase):
    def test_single_length_member_is_the_single_length_model(self):
        table, densities = st.load_table(), lengths.DENSITIES[[4, 20]]
        weights = lengths.mixing_weights(np.array([(2, 2), (9, 9)]), np.array([1.0, 4.0]))
        speed, rate = lengths.mixed_waves(table[12], weights, densities)                   # (波, 帯域, 組, 指数, 密度)
        expected = st.model_waves(table[12], lengths.CUTS[[2, 9]], densities)                 # (波, 帯域, 半長, 密度)
        for e in range(2):
            np.testing.assert_allclose(speed[:, :, :, e], expected[0], rtol=1e-6)
            np.testing.assert_allclose(rate[:, :, :, e], expected[1], rtol=1e-5)

    def test_mixture_is_close_to_the_theory_without_approximation(self):
        """混ぜる近似の波数の増分が，PowerLaw を渡した理論の値に近い（密度 0.1 で 3% 以内）．"""
        table, omega, density = st.load_table(), np.array([1.068, 4.272]) + 0.0594j, 0.1
        weights = lengths.mixing_weights(np.array([(0, 12)]), np.array([3.5]))[0, 0]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for c in (0, 10):
                family = Family(density, PowerLaw(2 * lengths.CUTS[0], 2 * lengths.CUTS[-1], 3.5), st.FILLINGS[c])
                exact = np.array([effective_wavenumbers(UNIT, family, o) for o in omega])           # (周波数, 波)
                for w, speed0 in enumerate(st.SPEEDS):
                    single = st.increments(table[c][..., w], st.HALVES, np.array([density]), omega, speed0)[:, 0]
                    np.testing.assert_allclose(weights @ single, exact[:, w] - omega / speed0, rtol=0.03)

    def test_exact_values_of_a_single_length(self):
        """上限が下限以下なら，長さの揃ったクラックとして計算する．"""
        family = Family(0.05, 2 * 0.8, st.FILLINGS[0])
        expected = st.family_values(family)
        found = lengths.exact_values(0, 0.8, 0.8, 3.0, 0.05)
        for a, b in zip(found, expected):
            np.testing.assert_allclose(a, b)


class Search(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        shape = (2, 2, 3, len(lengths.PAIRS), len(lengths.EXPONENTS), 3)
        self.speed, self.rate = 1 - 0.1 * rng.random(shape), 0.02 + 0.2 * rng.random(shape)
        self.limits = dict(ratio=0.3, speed=0.01, rate_P=0.5, rate_S=0.3)
        self.zero = np.zeros((2, 3))

    def seen_at(self, index):
        c, p, e, d = index
        speed, rate = self.speed[c, :, :, p, e, d], self.rate[c, :, :, p, e, d]
        return dict(speed=speed, rate=rate, ratio=st.ratio_of(speed, rate), usable=np.ones((2, 3), bool),
                    speed_error=self.zero, rate_error=self.zero, ratio_error=np.zeros(3))

    def test_finds_the_model_the_values_came_from(self):
        index = (1, 40, 5, 2)                           # 下限 < 上限の組
        self.assertLess(*lengths.PAIRS[index[1]])
        found = lengths.gaps_of(self.speed, self.rate, self.seen_at(index), self.limits)
        self.assertEqual(found.shape, (2, 3, len(lengths.PAIRS), len(lengths.EXPONENTS), 3))
        for s in range(3):
            gap, at = lengths.ranked(found[:, s], 3)[0]
            self.assertEqual(at, index)
            self.assertAlmostEqual(gap, 0.0)

    def test_single_length_pairs_are_counted_once(self):
        single = int(np.flatnonzero(lengths.PAIRS[:, 0] == lengths.PAIRS[:, 1])[2])
        found = lengths.gaps_of(self.speed, self.rate, self.seen_at((0, single, 4, 1)), self.limits)
        self.assertTrue(np.isinf(found[:, :, single, 1:]).all())
        self.assertTrue(np.isfinite(found[:, :, single, 0]).all())
        ranks = lengths.ranked(found[:, 2], 5)
        self.assertEqual(sorted(g for g, _ in ranks), [g for g, _ in ranks])
        self.assertEqual(len({at for _, at in ranks}), 5)

    def test_kinds_together_give_the_last_stage(self):
        """量の種類ごとの差の最大が，段階 3 の差に等しい（使えない帯域があっても）．"""
        seen = self.seen_at((1, 40, 5, 2))
        seen['speed'] = seen['speed'] + 0.004                   # どのモデルとも一致しないようにずらす
        seen['usable'] = np.array([[True, True, True], [True, True, False]])
        found = lengths.gaps_of(self.speed, self.rate, seen, self.limits)
        pieces = lengths.scaled_parts(self.speed, self.rate, seen, self.limits)
        self.assertEqual(set(pieces), set(st.KINDS))
        together = np.max([pieces[kind] for kind in st.KINDS], 0)
        wide = lengths.PAIRS[:, 0] < lengths.PAIRS[:, 1]
        np.testing.assert_allclose(together[:, wide], found[:, 2][:, wide])
        np.testing.assert_allclose(pieces['ratio'][:, wide], found[:, 0][:, wide])

    def test_kinds_of_one_model(self):
        """1 つのモデルの量ごとの差の最大が，段階 3 の差に等しく，比の差が段階 1 の差に等しい．"""
        seen = self.seen_at((1, 40, 5, 2))
        seen['rate'] = seen['rate'] * 1.2
        seen['usable'] = np.array([[True, True, True], [True, True, False]])
        speed, rate = self.speed[0, :, :, 7, 3, 1], self.rate[0, :, :, 7, 3, 1]
        each = lengths.kind_gaps(seen, self.limits, speed, rate)
        stages = st.gaps(seen, self.limits, speed, rate)
        self.assertEqual(set(each), {'ratio', 'speed', 'paths'})
        self.assertAlmostEqual(max(each.values()), float(stages[2]))
        self.assertAlmostEqual(each['ratio'], float(stages[0]))
        self.assertAlmostEqual(max(each['ratio'], each['speed']), float(stages[1]))

    def test_beyond_grid_lies_outside_the_searched_range(self):
        self.assertGreater(min(lengths.BEYOND), lengths.CUTS[-1])
        self.assertTrue(all(0 <= c < len(st.FILLINGS) for c in lengths.BEYOND_FILLINGS))

    def test_verdicts(self):
        self.assertEqual(lengths.decided(0.8, [0.9], 3.0), ('重なる', 0.9))
        self.assertEqual(lengths.decided(0.8, [1.2, 0.95], 3.0), ('重なる', 0.95))
        self.assertEqual(lengths.decided(0.8, [1.2, 1.1], 3.0), ('区別は弱い', 1.1))        # 近似では 1 以下だが，確かめられなかった
        self.assertEqual(lengths.decided(1.05, [0.98], 3.0), ('重なる', 0.98))
        self.assertEqual(lengths.decided(1.5, [1.6], 3.0), ('区別は弱い', 1.5))
        self.assertEqual(lengths.decided(3.5, [3.4], 3.0), ('重ならない', 3.5))

    def test_grid_model(self):
        c, low, high, exponent, density = lengths.grid_model((5, 1, 3, 7))
        i, j = lengths.PAIRS[1]
        self.assertEqual((c, low, high), (5, float(lengths.CUTS[i]), float(lengths.CUTS[j])))
        self.assertEqual((exponent, density), (float(lengths.EXPONENTS[3]), float(lengths.DENSITIES[7])))


if __name__ == '__main__':
    unittest.main()
