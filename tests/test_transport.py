import unittest
import warnings

import numpy as np

from crackscatter import Dry, Family, Fluid, FluidFilled, KawaharaYamashita, PowerLaw, Rock, coherent_wave
from crackscatter.transport import energy_transport, scattering_pattern, transport_lengths

ROCK = Rock(1732.0, 1000.0, 2300.0)
WATER = FluidFilled(Fluid.water(), aperture=0.01)


def quiet(function, *args, **options):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return function(*args, **options)


class PatternTest(unittest.TestCase):
    def test_energy_is_conserved(self):
        """向きについて積分した散乱の強さが，前方への散乱から求めた減衰（元の K&Y の式）と一致する．"""
        for filling in (Dry(), KawaharaYamashita(), WATER):
            family, freq = Family(0.01, PowerLaw(40.0, 120.0, 3.0), filling), 9.0
            angle, pattern = scattering_pattern(ROCK, family, 2 * np.pi * freq)
            total = pattern.sum((1, 2)) * (angle[1] - angle[0])
            wave = coherent_wave(ROCK, family, freq, form='ky')
            np.testing.assert_allclose(total, [1 / wave.P.mean_free_path[0], 1 / wave.S.mean_free_path[0]], rtol=2e-3)

    def test_conversion_obeys_reciprocity(self):
        """P波から S波への変換は，逆向きの変換の vp/vs 倍になる．"""
        for filling in (Dry(), KawaharaYamashita()):
            angle, pattern = scattering_pattern(ROCK, Family(0.01, 100.0, filling), 2 * np.pi * 7.0)
            convert = pattern.sum(2)
            self.assertAlmostEqual(convert[0, 1] / convert[1, 0], ROCK.vp / ROCK.vs, delta=1e-3)
            np.testing.assert_allclose(pattern, pattern[:, :, ::-1], atol=1e-6 * pattern.max())     # 左右対称

    def test_long_and_short_waves(self):
        """長い波は 1 回の散乱で向きを忘れる．短い波は前方に散乱されやすく，向きを忘れるまでが長い．"""
        long = scattering_pattern(ROCK, Family(0.01, 100.0), 2 * np.pi * 0.3)       # S 波の波数 × 半長 = 0.09
        short = scattering_pattern(ROCK, Family(0.01, 100.0), 2 * np.pi * 25.0)     # 同 7.9
        for (angle, pattern), low, high in ((long, 0.999, 1.002), (short, 1.5, 2.2)):
            strength = pattern.sum((1, 2)) * (angle[1] - angle[0])
            self.assertTrue(low < transport_lengths(angle, pattern)[1] * strength[1] < high)

    def test_short_wave_limit(self):
        """短い波では，空のクラックは自由表面の鏡として働く．反射係数から求めた値に近づく．"""
        def reflection(kind, angle):
            """法線から angle で入った波の，(同じ波のまま反射される割合, 変換される割合, 変換波の角度)"""
            p = np.sin(angle) / (ROCK.vp if kind == 'P' else ROCK.vs)
            if p * ROCK.vp >= 1:
                return 1.0, 0.0, 0.0
            ci, cj = np.sqrt(1 - (p * ROCK.vp) ** 2) / ROCK.vp, np.sqrt(1 - (p * ROCK.vs) ** 2) / ROCK.vs
            a, b = (1 / ROCK.vs ** 2 - 2 * p ** 2) ** 2, 4 * p ** 2 * ci * cj
            same = ((a - b) / (a + b)) ** 2
            return same, 1 - same, np.arcsin(p * (ROCK.vs if kind == 'P' else ROCK.vp))

        n = 4000
        tilt = (np.arange(n) + 0.5) * (np.pi / 2) / n               # 波の進む向きとクラックの法線のなす角
        total, forward = np.zeros((2, 2)), np.zeros((2, 2))         # クラックの長さ × 本数密度 を単位とする
        for i, kind in enumerate('PS'):
            for angle in tilt:
                same, converted, other = reflection(kind, angle)
                seen = np.cos(angle) / n
                total[i, i] += seen * (1 + same)                    # 前方への回折と，同じ波のままの反射
                forward[i, i] += seen * (1 + same * np.cos(np.pi - 2 * angle))
                total[i, 1 - i] += seen * converted
                forward[i, 1 - i] += seen * converted * np.cos(np.pi - angle - other)
        keep = total.sum(1) - forward.diagonal()
        det = keep[0] * keep[1] - forward[0, 1] * forward[1, 0]
        mirror = (keep[1] + forward[0, 1]) / det / 2, (keep[0] + forward[1, 0]) / det / 2      # ℓ* ε / a
        np.testing.assert_allclose(mirror, (0.496, 0.656), atol=1e-3)

        family, freq = Family(0.01, 100.0), 25 * ROCK.vs / (2 * np.pi * 50.0)       # S 波の波数 × 半長 = 25
        result = quiet(energy_transport, ROCK, family, freq)
        found = [0.01 * mode.transport_mean_free_path[0] / 50.0 for mode in (result.P, result.S)]
        np.testing.assert_allclose(found, mirror, rtol=0.03)

    def test_no_conversion_limit(self):
        """変換がなければ，輸送平均自由行程は 平均自由行程 / (1 - 余弦の平均) になる．"""
        angle = 2 * np.pi * (np.arange(64) + 0.5) / 64
        pattern = np.zeros((2, 2, 64))
        pattern[0, 0], pattern[1, 1] = 0.01 * (1 + 0.5 * np.cos(angle)), 0.02 * (1 - 0.3 * np.cos(angle))
        lp, ls = transport_lengths(angle, pattern)
        self.assertAlmostEqual(lp, 1 / (0.02 * np.pi) / (1 - 0.25), delta=1e-6)
        self.assertAlmostEqual(ls, 1 / (0.04 * np.pi) / (1 + 0.15), delta=1e-6)

    def test_aligned_cracks_are_rejected(self):
        with self.assertRaises(ValueError):
            scattering_pattern(ROCK, Family(0.01, 100.0, angle=0.0), 2 * np.pi * 5.0)


class TransportTest(unittest.TestCase):
    def test_strength_follows_the_coherent_wave(self):
        family, freq = Family(0.2, PowerLaw(20.0, 100.0, 3.0), WATER), [2.0, 8.0]
        result, wave = quiet(energy_transport, ROCK, family, freq), quiet(coherent_wave, ROCK, family, freq)
        step = result.angle[1] - result.angle[0]
        for i, (mode, reference) in enumerate(((result.P, wave.P), (result.S, wave.S))):
            np.testing.assert_allclose(mode.mean_free_path, reference.mean_free_path)
            np.testing.assert_allclose(result.pattern[:, i].sum((1, 2)) * step, 1 / reference.mean_free_path)
            np.testing.assert_allclose(mode.velocity, reference.velocity)
            self.assertTrue(np.all(mode.transport_mean_free_path > 0.99 * mode.mean_free_path))
            self.assertTrue(np.all(mode.conversion_length > mode.mean_free_path))
        # つり合ったときのエネルギーの比は，2 次元では速度の比の 2 乗
        np.testing.assert_allclose(result.s_to_p_energy, (result.P.velocity / result.S.velocity) ** 2, rtol=0.05)
        expected = (result.P.velocity * result.P.transport_mean_free_path
                    + result.s_to_p_energy * result.S.velocity * result.S.transport_mean_free_path) / (
                        2 * (1 + result.s_to_p_energy))
        np.testing.assert_allclose(result.diffusivity, expected)

    def test_arrangement_scales_the_strength(self):
        family = Family(0.2, 60.0, Dry())
        plain = quiet(energy_transport, ROCK, family, 4.0)
        even = quiet(energy_transport, ROCK, family, 4.0, arrangement=dict(P=np.array([0.5]), S=np.array([0.5])))
        np.testing.assert_allclose(even.S.transport_mean_free_path, 2 * plain.S.transport_mean_free_path)
        np.testing.assert_allclose(even.diffusivity, 2 * plain.diffusivity)


if __name__ == '__main__':
    unittest.main()
