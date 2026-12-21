import unittest

import numpy as np

from crackscatter import LineMoment
from crackscatter.kernel import Medium
from validation import finite_difference as fd
from validation import random_medium as rm
from validation.dense_media import UNIT


class FiniteDifferenceTest(unittest.TestCase):
    def test_uniform_medium_matches_line_moment(self):
        """一様な媒質での応答が，線状のモーメントの解析解に合う（爆発と断層型．吸収境界からの反射も含めた確認）．"""
        h, window, width = 0.125, 10.0, 0.35
        n = 144
        model = fd.Model.uniform(n, UNIT)
        dt = fd.time_step(model, h)
        steps = int(np.ceil((6 * width + window) / dt))
        when = dt * (np.arange(steps) + 0.5)
        rate = np.exp(-(when - 6 * width) ** 2 / (2 * width ** 2))
        origin, where = (-(n // 2 - 0.5) * h, -(n // 2) * h), (n // 2 - 1, n // 2)
        angle = np.radians([20.0, 110.0, 200.0, 290.0, 65.0])
        x, z = 3.0 * np.cos(angle), 3.0 * np.sin(angle)
        omega = 2 * np.pi * np.array([2, 4, 6]) / window + 1j * np.log(300.0) / window
        for moment in ((1.0, 1.0), (1.0, -1.0)):
            t, vx, vz = fd.simulate(model, h, dt, steps, origin, (where, moment), rate, (x, z))
            found = np.array([fd.spectrum(t, vx, omega), fd.spectrum(t, vz, omega)]) / fd.spectrum(t, rate, omega)[None, :, None]
            exact = np.array([LineMoment(0.0, 0.0, *moment, 0.0).displacement(Medium.at(UNIT, w), x, z) for w in omega])
            exact = exact.transpose(1, 0, 2)
            error = np.sqrt((np.abs(found - exact) ** 2).sum((0, 2)) / (np.abs(exact) ** 2).sum((0, 2)))
            self.assertLess(error.max(), 0.02)

    def test_sampler_is_exact_for_cubics(self):
        """観測点での値の取り出しは 3 次の補間なので，3 次式なら厳密に合う．"""
        n, h, start = 12, 0.5, (-1.0, 2.0)
        x, z = start[0] + h * np.arange(n), start[1] + h * np.arange(n)
        cubic = lambda u, v: 1 + u - 2 * v + 0.5 * u * v ** 2 - 0.25 * u ** 3 + 0.1 * v ** 3
        field = cubic(x[:, None], z[None, :])
        px, pz = np.array([0.13, 1.9, 3.02]), np.array([2.6, 4.44, 6.01])
        np.testing.assert_allclose(fd.Sampler(px, pz, *start, h, n)(field), cubic(px, pz), rtol=1e-12)

    def test_fluctuation_does_not_depend_on_the_grid(self):
        """ゆらぎの場は乱数の格子で決まり，差分法の格子間隔を変えても同じ場になる．標準偏差は 1．"""
        spectrum = rm.base_spectrum(0.5, 1.0, 3)
        coarse, fine = rm.sample(spectrum, 512, (0.0, 0.0)), rm.sample(spectrum, 1024, (0.0, 0.0))
        self.assertAlmostEqual(coarse.std(), 1.0, places=6)
        np.testing.assert_allclose(fine[::2, ::2], coarse, atol=1e-9)
        shifted = rm.sample(spectrum, 512, (rm.BOX / 512, 0.0))                 # 格子 1 つ分ずらすと，隣の点の値になる
        np.testing.assert_allclose(shifted, np.roll(coarse, -1, axis=0), atol=1e-9)

    def test_fluctuation_is_confined(self):
        """ゆらぎは震源のまわりと領域の外で 0 になり，頭打ちの値を超えない．"""
        spacing = 0.5
        n, origin, where = rm.grid(spacing)
        x, z = fd.node_positions(n, spacing, origin, 'normal')
        self.assertAlmostEqual(x[where[0]], 0.0)
        self.assertAlmostEqual(z[where[1]], 0.0)
        xi = rm.fluctuation('gaussian', 1, 'normal', spacing)
        r = np.hypot(x[:, None], z[None, :])
        self.assertTrue((xi[(r <= rm.CLEAR[0]) | (r >= rm.EDGE[1])] == 0).all())
        self.assertLessEqual(np.abs(xi).max(), rm.CLIP * rm.MEDIA['gaussian']['strength'])
        self.assertGreater(xi[(r > rm.CLEAR[1]) & (r < rm.EDGE[0])].std(), 0.8 * rm.MEDIA['gaussian']['strength'])

    def test_speed_falls_back_when_the_mean_wave_is_lost(self):
        """平均的な波が測れない帯域では，一つ低い帯域の速度を使う．最も低い帯域で測れなければ，母岩の速度を使う．"""
        waves = {'low': (0.97, 8.0, 0.8), 'middle': (0.99, 2.5, 0.4), 'high': (1.08, 0.7, 0.04)}
        self.assertEqual(rm.shear_speeds(waves), {'low': 0.97, 'middle': 0.99, 'high': 0.99})
        waves['low'] = (0.9, 1.0, 0.1)
        self.assertEqual(rm.shear_speeds(waves)['low'], UNIT.vs)
        self.assertEqual(rm.shear_speeds(waves, UNIT.vp)['low'], UNIT.vp)       # P波に使うときは，母岩の P波速度に戻る

    def test_verdict_follows_the_preset_criteria(self):
        """一段階の方法の判定は，事前に決めた 2 つの値で 3 つに分かれる．"""
        fine, poor = rm.CRITERIA['couple']
        self.assertEqual([rm.verdict(v, 'couple') for v in (fine, (fine + poor) / 2, poor)], ['合う', '区別は弱い', '合わない'])

    def test_limits_of_the_ratio_fit_come_from_the_crack_synthetics(self):
        """減衰の比を加えた第 2 段階の基準は，正しい中身での差の最大値と，取り違えた中身での差の最小値．

        空とガス入りは区別できないので，空の合成波形にガス入りを仮定した値は，どちらにも数えない．
        """
        reference = {'dry': {'dry': 0.10, 'gas': 0.05, 'liquid': 1.1}, 'liquid': {'dry': 1.2, 'gas': 0.9, 'liquid': 0.3}}
        self.assertEqual(rm.joint_limits(reference), (0.3, 0.9))
        self.assertEqual([rm.judged(v, 0.3, 0.9) for v in (0.3, 0.6, 0.9)], ['合う', '区別は弱い', '合わない'])
        self.assertEqual([rm.kind(name) for name in ('dry', 'gas', 'liquid')], ['dry or gas', 'dry or gas', 'liquid'])

    def test_rough_estimate_has_the_right_limits(self):
        """1 回散乱の近似の概算は，波長が長いと等方散乱の値になり，波長が短いと前方への散乱が強くなる．"""
        deviation = 0.2
        path, transport = rm.born('exponential', deviation, np.array([0.01, 4.0]))
        self.assertAlmostEqual(path[0] * 2 * np.pi * 0.01 ** 3 * deviation ** 2, 1.0, places=3)
        self.assertAlmostEqual(transport[0] / path[0], 1.0, places=3)
        self.assertGreater(transport[1], 3 * path[1])


if __name__ == '__main__':
    unittest.main()
