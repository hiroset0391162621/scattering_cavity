import unittest
import warnings

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import spherical_jn

from crackscatter import (Dry, Family, Fluid, FluidFilled, KawaharaYamashita, PowerLaw, Rock, ValidityWarning,
                          coherent_wave, disc)
from crackscatter.disc.radiative import _turn
from crackscatter.disc.single import DiscResponse, moments, overlap, radial
from crackscatter.disc.theory import classes
from crackscatter.disc.transport import cross_sections
from validation.disc import cartesian_slip, one_wave, removed_energy, steady, tiling
from validation.limits import long_wave, short_wave

VPVS = 3 ** 0.5                         # ν = 0.25
UNIT = Rock(VPVS, 1.0, 1.0)             # 円盤の半径 1，S波の速度 1 を単位にした母岩
GAS = FluidFilled(Fluid(1.0, 1e-3), aperture=2.0, flow=False)


def quiet(function, *args, **options):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return function(*args, **options)


class SingleDiscTest(unittest.TestCase):
    def test_expansion_functions(self):
        """展開の関数の波数表示 j_l(s)/s と，関数どうしの積の積分．"""
        order = np.arange(8)
        np.testing.assert_allclose(radial(order, np.array([0.0, 1e-9]))[:, 1], 1 / 3, rtol=1e-9)
        np.testing.assert_allclose(radial(order, np.array([2.5]))[0], spherical_jn(order, 2.5) / 2.5, rtol=1e-12)
        table = overlap(9)
        for a, b in ((1, 1), (1, 3), (2, 4), (5, 9)):
            value = sum(quad(lambda s: spherical_jn(a, s) * spherical_jn(b, s) / s, low, high, limit=400)[0]
                        for low, high in ((1e-12, 10), (10, 100), (100, 1000), (1000, 4000)))
            self.assertAlmostEqual(table[a, b], value, delta=3e-7)

    def test_matrix_against_integration_on_the_real_axis(self):
        """吸収のある母岩なら実軸上でそのまま積分できるので，別の経路の計算と比べられる．"""
        K, P = 1.7 * (1 + 0.05j), 1.7 * (1 + 0.04j) / VPVS
        g = 1 - (P / K) ** 2

        def kernels(s):
            p, q = -1j * np.sqrt(P * P - s * s), -1j * np.sqrt(K * K - s * s)
            R = (2 * s * s - K * K) ** 2 - 4 * s * s * p * q
            return -R / (2 * K * K * p) - g * s, -R / (2 * K * K * q) - g * s, (q - s) / 2

        found = moments(P, K, 1.0, 6)
        for which in range(3):
            for a, b in ((1, 1), (1, 3), (2, 4), (4, 4)):
                parts = [quad(lambda s: part(kernels(s)[which]) * spherical_jn(a, s) * spherical_jn(b, s) / s,
                              low, high, limit=3000)[0]
                         for part in (np.real, np.imag) for low, high in ((1e-9, 3), (3, 40), (40, 600))]
                self.assertAlmostEqual(found[which, 0, a, b], sum(parts[:3]) + 1j * sum(parts[3:]), delta=2e-6)

    def test_static_solution(self):
        """長波長の極限は静的な厳密解．開口は 8(1-ν)/3，すべりは 16(1-ν)/(3(2-ν))（単位 a³ × 応力 / μ）．"""
        for ratio in (VPVS, 2.2):
            nu = (ratio ** 2 - 2) / (2 * (ratio ** 2 - 1))
            parts = DiscResponse(Rock(ratio, 1.0, 1.0), 1e-4, 2.0, Dry()).to_plane_wave(1e-4, np.array([0.0, 0.7]))
            values = [part['compliance'][0].real for part in parts]
            np.testing.assert_allclose(values[0], 8 * (1 - nu) / 3, rtol=1e-6)
            np.testing.assert_allclose(values[1:], 16 * (1 - nu) / (3 * (2 - nu)), rtol=1e-6)

    def test_stiff_filling_stops_the_opening(self):
        """硬い中身では開口が ばねの強さの逆数 × 面積 になり，すべりは空のクラックと同じ．

        一様な開口は縁で閉じる関数の和では表しにくいので，項数 11 では 1% 弱の差が残る．
        """
        soft = DiscResponse(UNIT, 1e-4, 1.0, Dry()).to_plane_wave(1e-4, np.array([0.3]))
        stiff = DiscResponse(UNIT, 1e-4, 1.0, FluidFilled(Fluid(1e4, 1e-3), aperture=2.0, flow=False))
        parts = stiff.to_plane_wave(1e-4, np.array([0.3]))
        self.assertAlmostEqual(parts[0]['compliance'][0, 0].real * 5e3 / np.pi, 1.0, delta=1e-2)
        self.assertAlmostEqual(parts[1]['compliance'][0, 0].real, soft[1]['compliance'][0, 0].real, places=9)
        none = DiscResponse(UNIT, 1e-4, 1.0, KawaharaYamashita()).to_plane_wave(1e-4, np.array([0.3]))
        self.assertEqual(abs(none[0]['compliance'][0, 0]), 0.0)

    def test_energy_is_conserved(self):
        """向きについて積分した散乱波のエネルギーと，中身に吸収された分の和が，前方への散乱から求めた値と一致する．"""
        for filling in (Dry(), GAS, KawaharaYamashita(0.5)):
            for reach in (1.0, 4.0):
                response = DiscResponse(UNIT, reach, 1.0, filling)
                angle, section = cross_sections(response, reach / VPVS, reach, 64)
                scattered = section[0].sum((-2, -1)) * (angle[1] - angle[0])
                lost = removed_energy(response, reach / VPVS, reach, 48)
                np.testing.assert_allclose(scattered + lost[:, 1], lost[:, 0], rtol=1e-6)
                if filling.absorbs:
                    self.assertTrue(np.all(lost[:, 1] > 0.1 * lost[:, 0]))

    def test_conversion_obeys_reciprocity(self):
        """P波から S波への変換は，逆向きの変換の 2 (vp/vs)² 倍になる（S波は振動の向きが 2 つある）．"""
        rock = Rock(2.0, 1.0, 1.0)
        _, section = cross_sections(DiscResponse(rock, 3.0, 1.0, Dry()), 1.5, 3.0, 64)
        strength = section[0].sum(-1)
        self.assertAlmostEqual(strength[0, 1] / strength[1, 0], 8.0, places=5)

    def test_slip_in_cartesian_components(self):
        """面内のずれを x と y の成分のまま組み立てた計算と一致する（向きの扱いの確認）．"""
        for filling in (Dry(), KawaharaYamashita(0.7)):
            response = DiscResponse(UNIT, 2.0, 1.0, filling)
            for k, sine in ((response.ks, 0.8), (response.kp, 1.0)):
                parts = response.to_plane_wave(k, np.array([sine]))
                other = cartesian_slip(UNIT, 2.0, filling, k * sine, 0.7, response.highest)
                np.testing.assert_allclose([parts[1]['compliance'][0, 0], parts[2]['compliance'][0, 0]], other,
                                           rtol=1e-10)

    def test_more_terms_change_little(self):
        sine = np.array([0.0, 0.5, 1.0])
        values = [np.array([part['compliance'][0] for part in DiscResponse(UNIT, 8.0, 1.0, Dry(), highest)
                            .to_plane_wave(8.0, sine)]) for highest in (None, 30)]
        np.testing.assert_allclose(values[0], values[1], rtol=1e-6)

    def test_sizes_are_solved_together(self):
        """半径の違うクラックをまとめて解いても，1 枚ずつ解いた値と同じ．"""
        together = DiscResponse(UNIT, 1.5, [0.5, 2.0], GAS).to_plane_wave(1.5, np.array([0.4]))
        for i, radius in enumerate((0.5, 2.0)):
            alone = DiscResponse(UNIT, 1.5, radius, GAS, DiscResponse(UNIT, 1.5, [0.5, 2.0], GAS).highest)
            for a, b in zip(together, alone.to_plane_wave(1.5, np.array([0.4]))):
                self.assertAlmostEqual(a['compliance'][i, 0], b['compliance'][0, 0], places=10)

    def test_flow_along_the_crack_is_refused(self):
        with self.assertRaises(NotImplementedError):
            DiscResponse(UNIT, 1.0, 1.0, FluidFilled(Fluid.water(), aperture=0.01))


class DiscMediumTest(unittest.TestCase):
    def test_long_waves_follow_hudson(self):
        """波長が長い極限の減衰は，Hudson (1981) の式を向きについて平均した値になる．"""
        for case, filling in (('dry', Dry()), ('liquid', KawaharaYamashita())):
            wave = disc.coherent_wave(UNIT, Family(1e-4, 2.0, filling), 0.05 / (2 * np.pi), form='ky')
            limit = long_wave(3, case)
            self.assertAlmostEqual(wave.S.qinv[0] / 1e-4 / 0.05 ** 3 / limit['qs'], 1.0, delta=2e-3)
            self.assertAlmostEqual(wave.P.qinv[0] / wave.S.qinv[0] / limit['ratio'], 1.0, delta=2e-3)

    def test_short_waves_see_the_area(self):
        """波長が短い極限では，平均自由行程が，面の反射と透過から求めた値に近づく．"""
        for case, filling in (('dry', Dry()), ('liquid', KawaharaYamashita())):
            wave = disc.coherent_wave(UNIT, Family(1e-3, 2.0, filling), 40.0 / (2 * np.pi), form='ky')
            found = np.array([wave.P.mean_free_path[0], wave.S.mean_free_path[0]]) * 1e-3
            np.testing.assert_allclose(found, short_wave(3, case, n=600)['free'], rtol=0.04)

    def test_long_waves_add_static_compliance(self):
        """'compliance' は，クラック同士の影響を無視した静的な弾性率の式に一致する．"""
        nu, density = 0.25, 0.1
        wave = disc.coherent_wave(UNIT, Family(density, 2.0, Dry()), 1e-4, form='compliance')
        shear = wave.S.velocity[0] ** 2
        bulk = wave.P.velocity[0] ** 2 - 4 * shear / 3
        self.assertAlmostEqual(shear, 1 / (1 + 32 / 45 * (1 - nu) * (5 - nu) / (2 - nu) * density), places=6)
        self.assertAlmostEqual(bulk / (3 - 4 / 3), 1 / (1 + 16 / 9 * (1 - nu ** 2) / (1 - 2 * nu) * density), places=6)

    def test_long_waves_soften_gradually(self):
        """'differential' は，静的な式を密度について積分した解に一致する．"""
        def change(density, y):
            v = (3 * y[1] - 2 * y[0]) / (2 * (3 * y[1] + y[0]))
            return [-y[0] * 32 / 45 * (1 - v) * (5 - v) / (2 - v), -y[1] * 16 / 9 * (1 - v ** 2) / (1 - 2 * v)]

        shear, bulk = solve_ivp(change, (0, 0.2), [1.0, 3 - 4 / 3], rtol=1e-10, atol=1e-12).y[:, -1]
        wave = disc.coherent_wave(UNIT, Family(0.2, 2.0, Dry()), 1e-4)
        self.assertAlmostEqual(wave.S.velocity[0], np.sqrt(shear), places=3)
        self.assertAlmostEqual(wave.P.velocity[0], np.sqrt(bulk + 4 * shear / 3), places=3)

    def test_forms_agree_when_sparse(self):
        family, freq = Family(1e-3, 2.0, GAS), 2.0 / (2 * np.pi)
        waves = [disc.coherent_wave(UNIT, family, freq, form=form) for form in ('ky', 'k2', 'compliance', 'differential')]
        for wave in waves[1:]:
            self.assertAlmostEqual(wave.S.wavenumber[0] / waves[0].S.wavenumber[0], 1.0, delta=1e-5)
            self.assertAlmostEqual(wave.P.crack_decay[0] / waves[0].P.crack_decay[0], 1.0, delta=1e-2)

    def test_sizes_add_up(self):
        """直径が分布するとき，密度は直径の 3 乗 × 枚数に比例して分かれ，1 次の理論の減衰は足し算になる．"""
        family, freq = Family(0.05, PowerLaw(1.0, 4.0, 2.5), Dry()), 0.3
        radius, density = classes(family)
        self.assertAlmostEqual(density.sum(), 0.05, places=12)
        length = np.linspace(1.0, 4.0, 200001)
        weight = length ** (3 - 2.5)
        self.assertAlmostEqual((density * 2 * radius).sum() / 0.05, (weight * length).sum() / weight.sum(), places=5)
        whole = disc.coherent_wave(UNIT, family, freq, form='ky')
        parts = [disc.coherent_wave(UNIT, Family(d, 2 * a, Dry()), freq, form='ky') for a, d in zip(radius, density)]
        self.assertAlmostEqual(sum(p.S.crack_decay[0] for p in parts) / whole.S.crack_decay[0], 1.0, places=9)

    def test_absorption_share(self):
        """中身の粘性で失われる割合は，クラック 1 枚の値と同じ（密度が低いとき）．"""
        filling, reach = KawaharaYamashita(0.5), 2.0
        wave = disc.coherent_wave(UNIT, Family(1e-4, 2.0, filling), reach / (2 * np.pi))
        lost = removed_energy(DiscResponse(UNIT, reach, 1.0, filling), reach / VPVS, reach)
        np.testing.assert_allclose([wave.P.absorbed_share[0], wave.S.absorbed_share[0]], lost[:, 1] / lost[:, 0],
                                   rtol=1e-3)
        self.assertEqual(disc.coherent_wave(UNIT, Family(0.05, 2.0, Dry()), 0.3).S.absorbed_share[0], 0.0)

    def test_absorbing_rock(self):
        """母岩に吸収があっても，クラックによる減衰は吸収のない母岩での値のまま．"""
        family, freq = Family(0.05, 2.0, Dry()), 0.3
        plain = disc.coherent_wave(UNIT, family, freq)
        lossy = disc.coherent_wave(Rock(VPVS, 1.0, 1.0, qp=80.0, qs=50.0, fref=freq), family, freq)
        self.assertAlmostEqual(lossy.S.crack_decay[0], plain.S.crack_decay[0], places=12)
        self.assertGreater(lossy.S.qinv[0], plain.S.qinv[0] + 0.9 / 50)

    def test_attenuation_integrates_to_the_static_softening(self):
        """因果律から導かれる総和則．P波の減衰を周波数について積分した値は，静的な弾性率の低下で決まる．

        P波より速い波はないので，平均的な P波の屈折率は周波数の上半平面で正則になる．波長が長い極限と短い極限の
        あいだの周波数の値を，まとめて確かめることになる．
        """
        reach, density = np.geomspace(0.03, 30.0, 70), 1e-5
        for filling in (Dry(), KawaharaYamashita()):
            family = Family(density, 2.0, filling)
            wave = disc.coherent_wave(UNIT, family, reach / (2 * np.pi), form='ky').P
            still = disc.coherent_wave(UNIT, family, 1e-4, form='ky').P
            total = ((0.5 * (wave.qinv[1:] + wave.qinv[:-1]) * np.diff(np.log(reach))).sum()
                     + wave.qinv[0] / 3 + wave.qinv[-1])            # 両端の外は 3 乗と -1 乗で延ばす
            self.assertAlmostEqual(total / (np.pi * (VPVS / still.velocity[0] - 1)), 1.0, delta=5e-3)

    def test_three_dimensions_scatter_long_waves_less(self):
        """同じ数値の密度なら，波長が長いとき，円盤は 2 次元のクラックよりずっと弱く散乱する．"""
        family, freq = Family(1e-3, 2.0, Dry()), 0.05 / (2 * np.pi)
        ratio = (disc.coherent_wave(UNIT, family, freq, form='ky').S.qinv[0]
                 / coherent_wave(UNIT, family, freq, form='ky').S.qinv[0])
        self.assertAlmostEqual(ratio / (0.05 * long_wave(3, 'dry')['qs'] / long_wave(2, 'dry')['qs']), 1.0, delta=0.02)
        self.assertLess(ratio, 0.01)

    def test_limits_of_use(self):
        with self.assertRaises(ValueError):
            disc.coherent_wave(UNIT, Family(0.05, 2.0, Dry(), angle=30.0), 0.3)
        with self.assertRaises(ValueError):
            disc.coherent_wave(UNIT, Family(0.05, 2.0, Dry()), 0.3, form='other')
        with self.assertWarns(ValidityWarning):
            disc.coherent_wave(UNIT, Family(0.35, 2.0, Dry()), 0.3)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            disc.coherent_wave(UNIT, Family(0.25, 2.0, Dry()), 0.3)


class DiscTransportTest(unittest.TestCase):
    def test_strength_follows_the_coherent_wave(self):
        """散乱の向きの分布を足し合わせると，平均的な波の平均自由行程の逆数になる．"""
        family, freq = Family(0.1, 2.0, GAS), np.array([1.0, 3.0]) / (2 * np.pi)
        spread, wave = disc.energy_transport(UNIT, family, freq), disc.coherent_wave(UNIT, family, freq)
        total = spread.pattern.sum((-2, -1)) * (spread.angle[1] - spread.angle[0])
        np.testing.assert_allclose(total, 1 / np.array([wave.P.mean_free_path, wave.S.mean_free_path]).T, rtol=1e-9)
        self.assertAlmostEqual(spread.angle[0] + spread.angle[-1], np.pi, places=12)

    def test_long_waves(self):
        """波長が長いと前と後ろに同じだけ散乱されるので，輸送平均自由行程は平均自由行程と同じになる．"""
        spread = disc.energy_transport(UNIT, Family(1e-3, 2.0, Dry()), 0.2 / (2 * np.pi))
        limit = long_wave(3, 'dry')
        strength = spread.pattern[0].sum(-1)
        self.assertAlmostEqual(spread.S.transport_mean_free_path[0] / spread.S.mean_free_path[0], 1.0, delta=5e-3)
        self.assertAlmostEqual(strength[0, 1] / strength[0, 0] / (limit['g'][0, 1] / limit['g'][0, 0]), 1.0, delta=0.02)
        self.assertAlmostEqual(strength[1, 1] / strength[0, 0] / (limit['g'][1, 1] / limit['g'][0, 0]), 1.0, delta=0.02)

    def test_short_waves(self):
        """波長が短いと，輸送平均自由行程は，面の反射と透過から求めた値に近づく．"""
        spread = quiet(disc.energy_transport, UNIT, Family(1e-3, 2.0, Dry()), 20.0 / (2 * np.pi))
        found = np.array([spread.P.transport_mean_free_path[0], spread.S.transport_mean_free_path[0]]) * 1e-3
        np.testing.assert_allclose(found, short_wave(3, 'dry', n=600)['transport'], rtol=0.1)

    def test_balance_of_p_and_s(self):
        """つり合ったときの S波と P波のエネルギーの比は 2 (vp/vs)³（3 次元），拡散係数は 速度 × 輸送平均自由行程 ÷ 3．"""
        spread = disc.energy_transport(UNIT, Family(1e-3, 2.0, Dry()), 2.0 / (2 * np.pi))
        self.assertAlmostEqual(spread.s_to_p_energy[0] / (2 * VPVS ** 3), 1.0, delta=5e-3)
        share = spread.s_to_p_energy[0] / (1 + spread.s_to_p_energy[0])
        expected = ((1 - share) * spread.P.velocity[0] * spread.P.transport_mean_free_path[0]
                    + share * spread.S.velocity[0] * spread.S.transport_mean_free_path[0]) / 3
        self.assertAlmostEqual(spread.diffusivity[0] / expected, 1.0, places=9)

    def test_aligned_cracks_are_rejected(self):
        with self.assertRaises(ValueError):
            disc.energy_transport(UNIT, Family(0.05, 2.0, Dry(), angle=0.0), 0.3)


class DiscWalkTest(unittest.TestCase):
    def test_turning(self):
        """散乱のあとの向きは単位ベクトルで，もとの向きとなす角が散乱角になる．真上や真下を向いていてもよい．"""
        rng = np.random.default_rng(0)
        before = rng.normal(size=(2000, 3))
        before /= np.linalg.norm(before, axis=1, keepdims=True)
        before[:2] = (0, 0, 1), (0, 0, -1)
        polar, azimuth = rng.uniform(0, np.pi, 2000), rng.uniform(0, 2 * np.pi, 2000)
        after = _turn(before, polar, azimuth)
        np.testing.assert_allclose(np.linalg.norm(after, axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.sum(before * after, 1), np.cos(polar), atol=1e-12)
        same = _turn(np.tile(before[5], (4000, 1)), np.full(4000, 0.9), rng.uniform(0, 2 * np.pi, 4000))
        np.testing.assert_allclose(same.mean(0), np.cos(0.9) * before[5], atol=0.04)

    def test_without_scattering(self):
        """散乱されない粒は，球殻を 厚さ ÷ 速さ の時間で通り抜ける．"""
        radii, edges = np.array([2.0, 5.0]), np.linspace(0, 6, 13)
        result = disc.random_walk(one_wave(1.3, 1e12), radii, edges, p_share=0.0, n=4000, ring_width=0.4)
        volume = 4 * np.pi / 3 * ((radii + 0.2) ** 3 - (radii - 0.2) ** 3)
        np.testing.assert_allclose((result.S * np.diff(edges)).sum(1), 0.4 / 1.3 / volume, rtol=1e-9)
        self.assertEqual(result.P.max(), 0.0)

    def test_matches_exact_time_integral(self):
        """等方散乱で吸収があるとき，エネルギー密度の時間積分が厳密な式に一致する．"""
        velocity, free, tau, width = 1.3, 2.0, 7.0, 0.4
        radii, edges = np.array([3.0]), np.linspace(0, 8 * tau, 81)
        result = disc.random_walk(one_wave(velocity, free), radii, edges, p_share=0.0, n=60_000, seed=1,
                                  absorption_time=tau, ring_width=width)
        decay = 1 / free + 1 / (velocity * tau)
        node, weight = np.polynomial.legendre.leggauss(4)
        low, high = 3.0 - width / 2, 3.0 + width / 2
        volume = 4 * np.pi / 3 * (high ** 3 - low ** 3)
        scattered = sum(w * width / 2 * 4 * np.pi * x ** 2 * steady(x, velocity, free, tau)
                        for w, x in zip(weight, 3.0 + width / 2 * node)) / volume
        direct = (np.exp(-decay * low) - np.exp(-decay * high)) / (decay * velocity) / volume
        self.assertAlmostEqual((result.S[0] * np.diff(edges)).sum() / (scattered + direct), 1.0, delta=0.02)

    def test_mean_square_distance(self):
        """距離の 2 乗の平均は 2 ℓ*² (x - 1 + exp(-x))，x = 速さ × 時間 ÷ ℓ*（前方に散乱されやすい場合も同じ）．"""
        velocity, free, forward = 1.3, 2.0, 0.3
        edges = np.arange(0, 12.0001, 1.0)
        radii, volume, square = tiling(velocity * 12 + 0.25, 0.25)
        result = disc.random_walk(one_wave(velocity, free, forward), radii, edges, p_share=0.0, n=30_000, seed=3,
                                  ring_width=0.25)
        self.assertAlmostEqual((result.S * volume[:, None]).sum(0).min(), 1.0, places=9)
        reach = free / (1 - forward)
        exact = lambda t: 2 * reach ** 2 * (velocity * t / reach - 1 + np.exp(-velocity * t / reach))
        spread = (result.S * (volume * square)[:, None]).sum(0)
        self.assertAlmostEqual(spread[-1] / quad(exact, 11, 12)[0], 1.0, delta=0.03)

    def test_balance_of_p_and_s(self):
        """クラックの散乱を繰り返すと，P波と S波のエネルギーの比が energy_transport の値になる．"""
        m = quiet(disc.energy_transport, UNIT, Family(0.1, 2.0, Dry()), 3.0 / (2 * np.pi))
        edges = np.linspace(0, 400, 21)
        radii, volume, _ = tiling(m.P.velocity[0] * 400 + 4, 4.0)
        result = disc.random_walk(m, radii, edges, p_share=1.0, n=20_000, seed=2, ring_width=4.0)
        energy = [(part * volume[:, None]).sum(0) for part in (result.P, result.S)]
        np.testing.assert_allclose(energy[0] + energy[1], 1.0, rtol=1e-9)
        self.assertAlmostEqual(energy[1][10:].sum() / energy[0][10:].sum() / m.s_to_p_energy[0], 1.0, delta=0.05)

    def test_several_regions(self):
        """クラックのある球の半径を並びで与えると，同じ粒から，半径ごとに計算し直したのと同じ量が求まる．"""
        m = quiet(disc.energy_transport, UNIT, Family(0.1, 2.0, Dry()), 3.0 / (2 * np.pi))
        edges = np.linspace(0, 120, 61)
        radii, volume, _ = tiling(14.0, 2.0)                            # どの球殻も，最も小さい球の中にある
        options = dict(ring_width=2.0, clear_radius=1.5, outside_velocity=(UNIT.vp, UNIT.vs))
        regions = [20.0, 16.0, 30.0]
        many = disc.random_walk(m, radii, edges, None, regions, 0.25, 30_000, seed=5, **options)
        # 最も大きい半径の結果は，その半径だけを与えた計算と粒の動きが同じなので，丸めの範囲で一致する
        top = disc.random_walk(m, radii, edges, None, 30.0, 0.25, 30_000, seed=5, **options)
        for name in ('P', 'S', 'P_error', 'S_error', 'total_error'):
            np.testing.assert_allclose(getattr(many[2], name), getattr(top, name), rtol=1e-10, atol=1e-18)
        # 小さい半径の結果は，別の乱数でその半径だけを計算したものと，乱数による誤差の範囲で合う
        late = edges[1:] > 40
        inside = [(result.total * volume[:, None]).sum(0)[late].sum() for result in many]
        for k in (0, 1):
            other = disc.random_walk(m, radii, edges, None, regions[k], 0.25, 30_000, seed=6, **options)
            self.assertAlmostEqual(inside[k] / (other.total * volume[:, None]).sum(0)[late].sum(), 1.0, delta=0.06)
        # 球が小さいほど，外へ逃げる分だけ中に残るエネルギーが少ない
        self.assertLess(inside[1], 0.8 * inside[0])
        self.assertLess(inside[0], 0.8 * inside[2])
        self.assertTrue((many[1].total <= many[0].total + 1e-15).all())
        endless = disc.random_walk(m, radii, edges, None, [16.0, np.inf], 0.25, 4_000, seed=5, **options)
        whole = disc.random_walk(m, radii, edges, None, None, 0.25, 4_000, seed=5, **options)
        np.testing.assert_allclose(endless[1].total, whole.total, rtol=1e-10, atol=1e-18)
        with self.assertRaises(ValueError):                             # 球殻が，最も小さい球の外にある
            disc.random_walk(m, radii, edges, None, [10.0, 30.0], 0.25, 100, seed=5, ring_width=2.0)

    def test_entry_from_crack_model(self):
        """直径，密度，中身から包絡線まで．P波は S波より先に着き，クラックが多いほどコーダが強い．

        S波の到着（1.5 s）より前の S波は，P波から変わった分だけなので，ごく小さい．
        """
        rock, freqs, radii, edges = Rock(), [3.0, 4.0, 5.0], [1500.0], np.arange(0, 6.0001, 0.25)
        results = [quiet(disc.energy_envelope, rock, Family(density, 300.0, Dry()), freqs, None, radii, edges,
                         p_share=0.2, n=12_000, seed=1, ring_width=150.0) for density in (0.02, 0.1)]
        for result in results:
            self.assertEqual(result.P.shape, (1, 24))
            self.assertTrue(np.all(result.total[0, :2] == 0))
            self.assertGreater(result.P[0, 3:6].sum(), 0)
            self.assertLess(result.S[0, :5].sum(), 0.1 * result.S[0, 5:8].sum())
        coda = slice(12, 24)
        self.assertGreater(results[1].total[0, coda].sum(), 1.5 * results[0].total[0, coda].sum())
        speed = disc.energy_velocity(rock, Family(0.1, 300.0, Dry()), freqs)
        self.assertTrue(np.all(speed <= [rock.vp, rock.vs]))
        self.assertTrue(np.all(speed > 0.7 * np.array([rock.vp, rock.vs])))


if __name__ == '__main__':
    unittest.main()
