"""validation.stiffness の部品の確認．理論の表（作るのに数分かかる）は使わない．"""
import unittest
import warnings

import numpy as np

import validation.envelope_data as data
from crackscatter import Dry, Family, KawaharaYamashita
from crackscatter.theory import effective_wavenumbers
from validation import random_medium as rm
from validation import stiffness as st
from validation.dense_media import UNIT, gas


def wavenumbers(family, omega):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.array([effective_wavenumbers(UNIT, family, w) for w in np.atleast_1d(omega)])


class TestStiffness(unittest.TestCase):
    def test_spring_filling_reaches_both_ends(self):
        """硬さを 0 と無限大に近づけると，空のクラックと，開口の変化しないクラックの波数になる．"""
        for stiffness, end in ((1e-6, Dry()), (1e6, KawaharaYamashita())):
            np.testing.assert_allclose(wavenumbers(Family(0.1, 2.0, st.spring(stiffness)), 1.3),
                                       wavenumbers(Family(0.1, 2.0, end), 1.3), rtol=1e-5)
        # 長さ 2 では，これまでの「ガス入り」の中身と同じ波数になる
        np.testing.assert_array_equal(wavenumbers(Family(0.1, 2.0, st.spring(1.0)), 1.3), wavenumbers(Family(0.1, 2.0, gas(1.0)), 1.3))
        self.assertEqual(st.LABELS[0], 'dry')
        self.assertEqual(st.LABELS[-1], 'liquid')
        self.assertIn('1', st.LABELS)                                  # これまでの「ガス入り（C = 1）」が格子にある
        self.assertEqual(len(st.FILLINGS), len(st.STIFFNESS) + 2)

    def test_fit_of_a_model_wave_agrees_with_the_measurement_code(self):
        """fitted は，同じ比に rm.mean_wave を使ったときと同じ速度と γ を返す．"""
        reach = np.array(list(data.RINGS))[:, None] - rm.INNER
        for band in data.BANDS:
            used, omega, share = rm.band_frequencies(band)
            centre = (share * omega.real).sum()
            for slow0, rate0 in ((0.05, 0.02), (0.02, 0.15), (0.08, 0.4)):
                # 周波数とともに変わる遅さの増分と，周波数の 2 乗に比例する減衰
                change = omega.real * slow0 * (centre / omega.real) ** 0.3 + 1j * rate0 * (omega.real / centre) ** 2
                slow, rate = st.fitted(change[None, :], omega, share)
                full = np.zeros((len(data.RINGS), len(data.OMEGA)), complex)
                full[:, used] = np.exp(1j * change * reach)
                speed, path, _ = rm.mean_wave(None, 'couple', full)[band]
                self.assertAlmostEqual(1 / (1 + slow[0]), speed, 5)
                self.assertAlmostEqual(0.5 / rate[0] / path, 1.0, 4)

    def test_extension_to_complex_frequency(self):
        """実数の周波数の表から延ばした波数の差が，複素数の周波数で直接求めた値に合う（半長と密度は表の点の間）．"""
        densities, ka = np.array([0.01, 0.02, 0.03, 0.04]), np.geomspace(0.5, 4.0, 20)
        table = np.array([wavenumbers(Family(density, 2.0, st.spring(1.0)), ka) for density in densities])     # (密度, 波数, 波)
        omega = rm.band_frequencies('middle')[1][::5]
        half, density = 1.2, 0.025
        exact = wavenumbers(Family(density, 2 * half, st.spring(1.0)), omega)   # 長さを変えても，硬さ C は 1 のまま
        for w, speed0 in enumerate(st.SPEEDS):
            change = st.increments(table[..., w], np.array([half]), np.array([density]), omega, speed0, densities, ka)[0, 0]
            np.testing.assert_allclose(change, exact[:, w] - omega / speed0, rtol=0.01)
        with self.assertRaises(ValueError):
            st.increments(table[..., 0], np.array([3.0]), np.array([density]), omega, UNIT.vp, densities, ka)

    def test_gaps_and_verdicts(self):
        seen = dict(speed=np.array([[0.98, 0.99, 1.0], [0.95, 0.97, 0.99]]), rate=np.array([[0.02, 0.05, 0.1], [0.05, 0.1, 0.5]]),
                    usable=np.array([[True, True, True], [True, True, False]]), speed_error=np.zeros((2, 3)),
                    rate_error=np.zeros((2, 3)), ratio_error=np.array([0.0, 0.3, 0.0]))
        seen['ratio'] = st.ratio_of(seen['speed'], seen['rate'])
        limits = dict(ratio=0.2, speed=0.01, rate_P=0.5, rate_S=0.25)
        gaps = lambda speed, rate: st.gaps(seen, limits, speed[..., None, None], rate[..., None, None])[:, 0, 0]
        np.testing.assert_allclose(gaps(seen['speed'], seen['rate']), 0, atol=1e-12)

        rate = seen['rate'].copy()
        rate[0, 0] *= np.exp(0.1)                       # 低い帯域の P波の γ：比の差は 0.1 / 0.2，γ の差は 0.1 / 0.5
        np.testing.assert_allclose(gaps(seen['speed'], rate), [0.5, 0.5, 0.5])
        rate = seen['rate'].copy()
        rate[1, 1] *= np.exp(0.3)                       # 中間の帯域の S波の γ：比の許容幅は誤差の 2 倍の 0.6，γ は 0.25
        np.testing.assert_allclose(gaps(seen['speed'], rate), [0.5, 0.5, 1.2])
        rate = seen['rate'].copy()
        rate[1, 2] *= 100                               # 使わない帯域（高い帯域の S波）は，差に入らない
        np.testing.assert_allclose(gaps(seen['speed'], rate), 0, atol=1e-12)
        speed = seen['speed'].copy()
        speed[1, 0] -= 0.02                             # 低い帯域の S波の速度：比も少し変わる
        found = gaps(speed, seen['rate'])
        self.assertAlmostEqual(found[0], abs(np.log(0.93 / 0.95)) / 0.2)
        np.testing.assert_allclose(found[1:], 2.0)

        self.assertEqual([st.judged(value, 3.0) for value in (1.0, 2.0, 3.0)], ['重なる', '区別は弱い', '重ならない'])
        at = {'dry': (seen['speed'] + 0.004, seen['rate'] * np.exp(0.2))}
        found = st.tolerances({'dry': seen}, at)
        self.assertAlmostEqual(found['speed'], 0.004)
        self.assertAlmostEqual(found['rate_S'], 0.2)
        self.assertAlmostEqual(found['ratio'], abs(np.log(0.984 / 0.98 * 0.95 / 0.954)), 6)

    def test_search_finds_the_model_that_made_the_data(self):
        """モデルの 1 つをそのまま測った値にすると，その硬さ，半長，密度で差が 0 になる．"""
        rng = np.random.default_rng(3)
        models = [(0.9 + 0.1 * rng.random((2, 3, 4, 5)), 0.02 + 0.3 * rng.random((2, 3, 4, 5))) for _ in range(3)]
        speed, rate = (values[:, :, 2, 3] for values in models[1])
        seen = dict(speed=speed, rate=rate, ratio=st.ratio_of(speed, rate), usable=np.ones((2, 3), bool),
                    speed_error=np.zeros((2, 3)), rate_error=np.zeros((2, 3)), ratio_error=np.zeros(3))
        limits = dict(ratio=0.2, speed=0.01, rate_P=0.5, rate_S=0.25)
        best, at_half, at_density = st.search(models, seen, limits)
        self.assertEqual(best.shape, (3, 3))
        np.testing.assert_allclose(best[1], 0, atol=1e-12)
        self.assertTrue((best[[0, 2]] > 0).all())
        self.assertEqual((list(at_half[1]), list(at_density[1])), ([2, 2, 2], [3, 3, 3]))
        only = st.search(models, seen, limits, 2)[0]
        np.testing.assert_allclose(only[0], best[2])


if __name__ == '__main__':
    unittest.main()
