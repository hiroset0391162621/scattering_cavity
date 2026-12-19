import unittest
import warnings

import numpy as np

from crackscatter import Family, KawaharaYamashita, Rock, coherent_wave, energy_transport
from validation.limits import interface, long_wave, short_wave

ROCK = Rock(3 ** 0.5 * 1000, 1000.0, 2300.0)        # ν = 0.25


class LimitTest(unittest.TestCase):
    def test_reciprocity(self):
        """P波から S波への散乱係数は，逆向きの vp/vs 倍（2 次元），2(vp/vs)² 倍（3 次元）になる．"""
        for filling in ('dry', 'liquid'):
            for dimension, expected in ((2, 3 ** 0.5), (3, 6.0)):
                for g in (long_wave(dimension, filling)['g'], short_wave(dimension, filling, n=1500)['g']):
                    self.assertAlmostEqual(g[0, 1] / g[1, 0], expected, delta=2e-3 * expected)

    def test_dry_cracks_scatter_the_three_ways_alike(self):
        """空のクラックでは，P→S と S→S の散乱係数が P→P の 2–4 倍に収まる（3 次元，どちらの極限でも）．
        開口が変化しないクラックでは，S→S が P→P の 4.7 倍以上になる．"""
        dry = [long_wave(3, 'dry')['g']] + [short_wave(3, 'dry', n=1500)[key] for key in ('turned', 'momentum')]
        for g in dry:
            self.assertTrue(2.0 < g[0, 1] / g[0, 0] < 4.0 and 2.0 < g[1, 1] / g[0, 0] < 4.0)
        liquid = [long_wave(3, 'liquid')['g']] + [short_wave(3, 'liquid', n=1500)[key] for key in ('turned', 'momentum')]
        for g in liquid:
            self.assertGreater(g[1, 1] / g[0, 0], 4.7)

    def test_energy_at_an_interface(self):
        """面に入ったエネルギーは，反射と透過の合計に等しい．"""
        for filling in ('dry', 'liquid'):
            for kind in 'PS':
                for angle in np.radians([3.0, 20.0, 34.0, 36.0, 60.0, 85.0]):
                    waves, _ = interface(kind, angle, filling)
                    self.assertAlmostEqual(sum(share for share, _ in waves.values()), 1.0, delta=1e-9)

    def test_three_dimensions_follow_hudson(self):
        """3 次元の長波長の極限は，Hudson (1981) の式 (54)(57)(62) を向きについて平均した値になる．"""
        k = 3 ** 0.5
        a, b = 1.5 + k ** -5, 2 + 15 / (4 * k) - 10 / k ** 3 + 8 / k ** 5
        u11, u33 = 16 / 7, 2.0                              # λ = μ のときの式 (12)(20)
        for filling, u3 in (('dry', u33), ('liquid', 0.0)):
            # γ = (ω/vs) ε (ω a/v)³ […] / (30π)，Q⁻¹ = 2 v γ / ω．向きの平均は cos²θ → 1/3，cos²2θ → 7/15，sin²2θ → 8/15
            shear = 2 * (a * u11 ** 2 * (1 / 3 + 7 / 15) / 2 + b * u3 ** 2 * (8 / 15) / 2) / (30 * np.pi)
            compressional = 2 * k * (a * u11 ** 2 * 8 / 15 + b * u3 ** 2 * (k ** 4 - 8 * k ** 2 / 3 + 32 / 15)) / (30 * np.pi * k ** 3)
            found = long_wave(3, filling)
            self.assertAlmostEqual(found['qs'], shear, delta=1e-9)
            self.assertAlmostEqual(found['ratio'], compressional / shear, delta=1e-9)

    def test_two_dimensions_match_the_theory(self):
        """2 次元の極限は，クラックの少ない場合の理論値と合う（開口が変化しないクラック）．"""
        family = Family(1e-3, 100.0, KawaharaYamashita())
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            slow = coherent_wave(ROCK, family, 0.1, form='ky')                  # S 波の波数 × 半長 = 0.031
            fast = energy_transport(ROCK, family, 25 * ROCK.vs / (2 * np.pi * 50.0))    # 同 25
        expected = long_wave(2, 'liquid')
        reach = 2 * np.pi * 0.1 * 50.0 / ROCK.vs
        self.assertAlmostEqual(slow.S.qinv[0] / (1e-3 * reach ** 2), expected['qs'], delta=2e-3 * expected['qs'])
        self.assertAlmostEqual(slow.P.qinv[0] / slow.S.qinv[0], expected['ratio'], delta=2e-3)
        found = [1e-3 * mode.transport_mean_free_path[0] / 50.0 for mode in (fast.P, fast.S)]
        np.testing.assert_allclose(found, short_wave(2, 'liquid', n=1500)['transport'], rtol=0.04)


if __name__ == '__main__':
    unittest.main()
