import unittest
import warnings

import numpy as np

from crackscatter import (CrackSet, Dry, Family, Fluid, FluidFilled, PlaneWave, PowerLaw, Rock, ValidityWarning,
                          arrangement_effect, coherent_wave, random_cracks)
from crackscatter.arrangement import far_amplitudes, _window, _window_transform
from crackscatter.direct import CrackSystem

ROCK = Rock(1732.0, 1000.0, 2300.0)
WATER = FluidFilled(Fluid.water(), aperture=0.01)
BOX = (0.0, 1200.0, 0.0, 1200.0)


def scattered_anywhere(n, length, seed, fillings=(WATER,)):
    """交わることも許して，完全にランダムに置いたクラック．"""
    rng = np.random.default_rng(seed)
    half = np.full(n, length / 2) if np.isscalar(length) else length.sample(n, rng) / 2
    return CrackSet(rng.uniform(*BOX[:2], n), rng.uniform(*BOX[2:], n), rng.uniform(0, np.pi, n), half,
                    list(fillings), rng.integers(0, len(fillings), n))


class ArrangementTest(unittest.TestCase):
    def test_amplitudes_match_direct_calculation(self):
        """1 本のクラックの散乱断面積が，直接計算と一致する．"""
        for filling in (WATER, Dry()):
            crack = CrackSet(*(np.array([v]) for v in (0.0, 0.0, 0.7, 30.0)), [filling], np.array([0]))
            omega = 2 * np.pi * 9.0
            field = CrackSystem(ROCK, crack, 9.0, extra_basis=6).solve([PlaneWave('P'), PlaneWave('S')])
            for i, (kind, k) in enumerate(zip('PS', ROCK.wavenumbers(omega))):
                far, _ = far_amplitudes(ROCK, omega, crack, kind)
                section = k ** 3 / 4 * np.sum(np.mean(np.abs(far) ** 2, 1))
                self.assertAlmostEqual(section / field.cross_sections(i)['scattered'], 1.0, delta=1e-3)

    def test_directions_match_direct_calculation(self):
        """散乱波の向きの分布が，直接計算で求めた遠方の変位（P波は動径成分，S波は接線成分）と一致する．"""
        crack = CrackSet(*(np.array([v]) for v in (0.0, 0.0, 0.6, 60.0)), [Dry()], np.array([0]))
        freq, far_away, speed = 12.0, 4.0e5, (ROCK.vp, ROCK.vs)
        waves = [PlaneWave('P'), PlaneWave('S')]
        field = CrackSystem(ROCK, crack, freq, extra_basis=8).solve(waves)
        toward = 2 * np.pi * (np.arange(48) + 0.5) / 48
        u = field.scattered(far_away * np.sin(toward), far_away * np.cos(toward))
        for i, (kind, k) in enumerate(zip('PS', ROCK.wavenumbers(2 * np.pi * freq))):
            far, (gx, gz) = far_amplitudes(ROCK, 2 * np.pi * freq, crack, kind, 48)
            np.testing.assert_allclose(np.arctan2(gx[:, 0], gz[:, 0]) % (2 * np.pi), toward)
            radial, across = u[i, 0] * gx[:, 0] + u[i, 1] * gz[:, 0], u[i, 0] * gz[:, 0] - u[i, 1] * gx[:, 0]
            flux = np.array([np.abs(radial) ** 2 * speed[0], np.abs(across) ** 2 * speed[1]])
            measured = flux * far_away / (waves[i].amplitude ** 2 * speed[i])              # 断面積 [m/rad]
            expected = k ** 3 / (8 * np.pi) * np.abs(far[:, :, 0]) ** 2
            np.testing.assert_allclose(expected, measured, atol=1e-3 * measured.max())
            np.testing.assert_allclose(field.scattering_pattern(i, 48)[1], measured, atol=1e-3 * measured.max())
            self.assertGreater(measured[i, 0], 3 * measured[i, 24])          # 前方への散乱が後方より強い

    def test_window(self):
        u, q = np.linspace(-30, 50, 20001), np.array([0.0, 0.05, 0.3])
        numerical = [np.trapezoid(_window(u, -30, 50) * np.exp(-1j * p * u), u) for p in q]
        np.testing.assert_allclose(_window_transform(q, -30, 50), numerical, atol=1e-6)

    def test_unrelated_positions_give_one(self):
        layouts = [scattered_anywhere(600, PowerLaw(20.0, 100.0, 3.0), s, (WATER, Dry())) for s in range(8)]
        population = [Family(0.05, PowerLaw(20.0, 100.0, 3.0), f) for f in (WATER, Dry())]
        effect = arrangement_effect(ROCK, population, 6.0, layouts, BOX)
        self.assertAlmostEqual(effect['S'][0], 1.0, delta=0.2)
        self.assertAlmostEqual(effect['P'][0], 1.0, delta=0.2)

    def test_pairs_give_two(self):
        """波長に比べて十分近い 2 本は 1 本の 2 倍の振幅の波を出すので，エネルギーは 1 本あたり 2 倍になる．"""
        layouts = []
        for s in range(8):
            one = scattered_anywhere(300, 40.0, s)
            twice = [np.r_[v, v] for v in (one.x, one.z, one.angle, one.half_length)]
            layouts.append(CrackSet(*twice, one.filling, np.r_[one.kind, one.kind]))
        effect = arrangement_effect(ROCK, Family(0.05, 40.0, WATER), 5.0, layouts, BOX)
        self.assertAlmostEqual(effect['S'][0], 2.0, delta=0.4)

    def test_even_spacing_weakens_and_clusters_strengthen(self):
        family, blob = Family(0.15, 40.0, WATER), lambda x, z: 1.0 if np.hypot(x - 600, z - 600) < 300 else 0.15
        even = [random_cracks(family, BOX, s, gap=0.5) for s in range(3)]
        dense = [random_cracks(Family(0.05, 40.0, WATER), BOX, s, weight=blob) for s in range(3)]
        self.assertLess(arrangement_effect(ROCK, family, 4.0, even, BOX)['S'][0], 0.85)
        self.assertGreater(arrangement_effect(ROCK, Family(0.05, 40.0, WATER), 1.5, dense, BOX)['S'][0], 1.2)

    def test_error_estimate(self):
        """1 通りの配置から求めた値のばらつきと，見積もった誤差が同じ程度になる．"""
        family = Family(0.05, 40.0, WATER)
        effects = [arrangement_effect(ROCK, family, 5.0, [scattered_anywhere(180, 40.0, 10 * s + i) for i in range(6)], BOX)
                   for s in range(8)]
        spread, estimated = np.std([e['S'][0] for e in effects], ddof=1), np.mean([e['S_error'][0] for e in effects])
        self.assertTrue(0.4 < estimated / spread < 2.5)
        self.assertTrue(np.isnan(arrangement_effect(ROCK, family, 5.0, [scattered_anywhere(180, 40.0, 0)], BOX)['S_error'][0]))

    def test_warns_for_short_waves(self):
        """波長がクラック長の 2 倍より短いと，直接計算と合わないことを知らせる．"""
        layouts = [scattered_anywhere(180, 40.0, 0)]
        with self.assertWarns(ValidityWarning):
            arrangement_effect(ROCK, Family(0.05, 40.0, WATER), 15.0, layouts, BOX)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            arrangement_effect(ROCK, Family(0.05, 40.0, WATER), 5.0, layouts, BOX)

    def test_directions_of_the_effect(self):
        """交わらない配置で弱まるのは，波長が短くなると主に前方への散乱である．"""
        family = Family(0.2, 40.0, Dry())
        layouts = [random_cracks(family, BOX, s) for s in range(6)]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            effect = arrangement_effect(ROCK, family, 16.0, layouts, BOX)       # S 波の波数 × 半長 = 2
        ahead, behind = np.cos(effect['angle']) > 0.7, np.cos(effect['angle']) < -0.7
        ratio = effect['by_angle']['S'][0, 1]
        self.assertLess(ratio[ahead].mean(), 0.85 * ratio[behind].mean())
        self.assertEqual(effect['by_angle']['P'].shape, (1, 2, len(effect['angle'])))

    def test_rejects_different_fillings(self):
        with self.assertRaises(ValueError):
            arrangement_effect(ROCK, Family(0.05, 40.0, Dry()), 5.0, [scattered_anywhere(180, 40.0, 0)], BOX)

    def test_applying_the_effect(self):
        viscous = FluidFilled(Fluid.magma(1e5), aperture=0.2)
        wave = coherent_wave(ROCK, Family(0.1, 40.0, viscous), [3.0, 6.0]).S
        half = wave.with_arrangement(np.array([0.5, 0.5]))
        np.testing.assert_allclose(half.mean_free_path, 2 * wave.mean_free_path)
        np.testing.assert_allclose(half.absorption_length, wave.absorption_length)
        np.testing.assert_allclose(half.velocity, wave.velocity)


if __name__ == '__main__':
    unittest.main()
