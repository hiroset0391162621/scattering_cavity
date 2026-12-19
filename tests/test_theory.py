import unittest
import warnings

import numpy as np

from crackscatter import (Dry, Family, Fluid, FluidFilled, KawaharaYamashita, PlaneWave, PowerLaw, Rock,
                          ValidityWarning, coherent_wave, random_cracks, smear_small_cracks)
from crackscatter.direct import CrackSystem
from crackscatter.theory import FORMS, effective_wavenumbers

ROCK = Rock(3 ** 0.5 * 1000, 1000.0, 2300.0)        # ν = 0.25
WATER = FluidFilled(Fluid.water(), aperture=0.01)


def quiet(*args, **options):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ValidityWarning)
        return coherent_wave(*args, **options)


class TheoryTest(unittest.TestCase):
    def test_long_waves_soften_gradually(self):
        """長波長では，微分的な方法の既知の解（空のクラックで平面ひずみのヤング率が exp(-πε) 倍）になる．"""
        density = 0.3
        wave = coherent_wave(ROCK, Family(density, 20.0), 0.01)
        shear, plane = wave.S.velocity[0] ** 2, wave.P.velocity[0] ** 2
        modulus = 4 * shear * (1 - shear / plane) / (4 * 1e6 * (1 - 1 / 3))
        self.assertAlmostEqual(modulus / np.exp(-np.pi * density), 1.0, delta=3e-3)

    def test_long_waves_add_static_compliance(self):
        """form='compliance' の長波長の速度は，クラックの静的なコンプライアンスを足した弾性体と同じになる．

        ν=0.25 の平面ひずみで向きがランダムなら，空のクラックは 1/μ と 1/κ（κ=λ+μ）を
        どちらも π(1-ν)ε/μ だけ増やす．
        """
        density = 0.2
        added = np.pi * 0.75 * density
        shear, bulk = 1 / (1 + added), 1 / (1 / 2 + added)      # μ を単位とした剛性率と体積弾性率
        wave = quiet(ROCK, Family(density, 20.0), 0.01, form='compliance')
        self.assertAlmostEqual(wave.S.velocity[0] / 1000, shear ** 0.5, delta=1e-4)
        self.assertAlmostEqual(wave.P.velocity[0] / 1000, (shear + bulk) ** 0.5, delta=1e-4)
        # 開口が変化しない場合：体積弾性率は変わらず，すべりだけが効く
        wave = quiet(ROCK, Family(density, 20.0, KawaharaYamashita()), 0.01, form='compliance')
        shear = 1 / (1 + added / 2)
        self.assertAlmostEqual(wave.S.velocity[0] / 1000, shear ** 0.5, delta=1e-4)
        self.assertAlmostEqual(wave.P.velocity[0] / 1000, (shear + 2) ** 0.5, delta=1e-4)

    def test_long_wave_scattering(self):
        """長波長でクラックが少ないとき，減衰は，静的な食い違いを波源とする放射の解析解になる．

        半長 a のクラックに応力 σ がかかると，食い違いの面積は π(1-ν)a²σ/μ になる（開口もすべりも同じ）．
        これが出す P波と S波のエネルギーを向きについて平均すると，K = vp/vs，L = (K²-2)² + 2(K²-2) + 3/2 として

            Qs⁻¹ = ε (ks a)² π² (1-ν)² [(2L/K⁴ + 1) + (1/K⁴ + 1)] / 16
            Qp⁻¹ = ε (kp a)² π² (1-ν)² [L (2L/K⁴ + 1) + (1/K⁴ + 1) / 2] / 8

        となる．角かっこの中の前の項が開口，後の項がすべりによる．ν = 0.25 では Qp⁻¹/Qs⁻¹ = 2.05．
        開口が変化しないクラックではすべりだけが残り，比は (vs/vp)² = 1/3 になる．
        """
        density, half, freq = 1e-3, 10.0, 0.5                   # S 波の波数 × 半長 = 0.031
        k2 = (ROCK.vp / ROCK.vs) ** 2
        level = np.pi ** 2 * (k2 / (2 * (k2 - 1))) ** 2 * density * (2 * np.pi * freq * half) ** 2
        spread = (k2 - 2) ** 2 + 2 * (k2 - 2) + 1.5
        opening, slip = 2 * spread / k2 ** 2 + 1, 1 / k2 ** 2 + 1
        dry = quiet(ROCK, Family(density, 2 * half), freq, form='ky')
        self.assertAlmostEqual(dry.S.qinv[0], level / ROCK.vs ** 2 * (opening + slip) / 16, delta=2e-3 * dry.S.qinv[0])
        self.assertAlmostEqual(dry.P.qinv[0], level / ROCK.vp ** 2 * (spread * opening + slip / 2) / 8,
                               delta=2e-3 * dry.P.qinv[0])
        self.assertAlmostEqual(dry.P.qinv[0] / dry.S.qinv[0], 2.048, delta=5e-3)
        closed = quiet(ROCK, Family(density, 2 * half, KawaharaYamashita()), freq, form='ky')
        self.assertAlmostEqual(closed.S.qinv[0], level / ROCK.vs ** 2 * slip / 16, delta=2e-3 * closed.S.qinv[0])
        self.assertAlmostEqual(closed.P.qinv[0] / closed.S.qinv[0], 1 / k2, delta=2e-3)

    def test_forms_agree_when_sparse(self):
        waves = [quiet(ROCK, Family(1e-4, 40.0, WATER), [3.0, 10.0], form=f) for f in FORMS]
        for kind in 'PS':
            q = [getattr(w, kind).qinv for w in waves]
            for other in q[1:]:
                np.testing.assert_allclose(other, q[0], rtol=2e-3)

    def test_first_order_form_matches_single_cracks(self):
        """元の K&Y の形は，1本ずつの直接計算の平均と同じ減衰を与える．"""
        freq, density, length = 8.0, 0.05, 40.0
        wave = quiet(ROCK, Family(density, length, WATER, angle=25.0), freq, form='ky')
        crack = random_cracks(Family(400.0 / 1e4, length, WATER, angle=25.0), (0, 100, 0, 100))
        self.assertEqual(len(crack), 1)
        system = CrackSystem(ROCK, crack, freq)
        for kind in 'PS':
            removed = system.solve(PlaneWave(kind)).cross_sections()['removed']
            w = getattr(wave, kind)
            self.assertAlmostEqual(2 * w.wavenumber.imag[0] / (density / 400.0 * removed), 1.0, delta=1e-4)

    def test_direction(self):
        """ランダムな向きなら進行方向によらず，揃った向きならクラックと波を一緒に回しても変わらない．"""
        for a, b in ((Family(0.2, 40.0, WATER), Family(0.2, 40.0, WATER)),
                     (Family(0.1, 40.0, angle=0.0), Family(0.1, 40.0, angle=-35.0))):
            first, second = quiet(ROCK, a, 5.0, angle=10.0), quiet(ROCK, b, 5.0, angle=45.0)
            for kind in 'PS':
                self.assertAlmostEqual(getattr(second, kind).wavenumber[0] / getattr(first, kind).wavenumber[0], 1.0,
                                       delta=1e-6)

    def test_gradual_form_needs_random_orientation(self):
        aligned = Family(0.05, 40.0, angle=0.0)
        with self.assertRaises(ValueError):
            coherent_wave(ROCK, aligned, 5.0, form='differential')
        default, explicit = coherent_wave(ROCK, aligned, 5.0), coherent_wave(ROCK, aligned, 5.0, form='compliance')
        self.assertEqual(default.S.qinv[0], explicit.S.qinv[0])

    def test_absorption_share(self):
        freq = [2.0, 8.0]
        inviscid = quiet(ROCK, Family(0.1, 40.0, KawaharaYamashita()), freq)
        viscous = quiet(ROCK, Family(0.1, 40.0, KawaharaYamashita(5.0)), freq)
        np.testing.assert_allclose(inviscid.S.absorbed_share, 0.0, atol=1e-9)
        self.assertTrue(np.all(viscous.S.absorbed_share > 0.5))
        total = 1 / viscous.S.mean_free_path + 1 / viscous.S.absorption_length
        np.testing.assert_allclose(total, 2 * viscous.S.wavenumber.imag, rtol=1e-9)

    def test_absorbing_rock(self):
        """母岩に吸収があっても，クラックによる減衰は正で，全体の減衰はほぼ両者の和になる．"""
        absorbing = Rock(3 ** 0.5 * 1000, 1000.0, 2300.0, qp=90.0, qs=40.0)
        for filling in (WATER, FluidFilled(Fluid.magma(1e6), aperture=0.1)):
            family, freq = Family(0.2, PowerLaw(20.0, 100.0, 3.0), filling), [0.3, 3.0, 8.0]
            lossy, elastic = coherent_wave(absorbing, family, freq), coherent_wave(ROCK, family, freq)
            for kind, q in (('P', 90.0), ('S', 40.0)):
                a, b = getattr(lossy, kind), getattr(elastic, kind)
                self.assertTrue(np.all(a.mean_free_path > 0) and np.all((a.absorbed_share >= 0) & (a.absorbed_share <= 1)))
                self.assertTrue(all(np.isrealobj(v) for v in (a.mean_free_path, a.absorption_length, a.velocity, a.qinv)))
                np.testing.assert_allclose(a.mean_free_path, b.mean_free_path, rtol=0.15)
                np.testing.assert_allclose(a.qinv, b.qinv + 1 / q, rtol=0.2)

    def test_share_is_a_fraction_in_dense_media(self):
        """減衰の大きい媒質でも，吸収の割合は 0 から 1 の間に収まる．"""
        steam = FluidFilled(Fluid.gas(1e5, 400.0), aperture=0.001)
        for filling in (steam, KawaharaYamashita(2.0)):
            wave = coherent_wave(ROCK, Family(0.4, PowerLaw(20.0, 200.0, 2.5), filling), [0.3, 3.0])
            for w in (wave.P, wave.S):
                self.assertTrue(np.all((w.absorbed_share >= 0) & (w.absorbed_share <= 1)))

    def test_small_cracks_can_be_moved_into_the_rock(self):
        small, large = Family(0.03, 1.0, WATER), Family(0.03, 60.0, WATER)
        together = quiet(ROCK, [small, large], 4.0)
        split = quiet(smear_small_cracks(ROCK, small), large, 4.0)
        for kind in 'PS':
            self.assertAlmostEqual(getattr(split, kind).wavenumber[0] / getattr(together, kind).wavenumber[0], 1.0,
                                   delta=1e-3)
        with self.assertRaises(ValueError):
            smear_small_cracks(ROCK, Family(0.03, 1.0, angle=0.0))

    def test_complex_frequency(self):
        w = 2 * np.pi * 4
        real, shifted = (effective_wavenumbers(ROCK, Family(0.1, 40.0, WATER), w * (1 + 1j * e)) for e in (0, 1e-6))
        np.testing.assert_allclose(shifted, real, rtol=1e-5)

    def test_warnings(self):
        with self.assertWarns(ValidityWarning):
            coherent_wave(ROCK, Family(0.5, 20.0, WATER), 2.0)
        with self.assertWarns(ValidityWarning):
            coherent_wave(ROCK, Family(0.2, 20.0, angle=0.0), 2.0)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            coherent_wave(ROCK, Family(0.3, 20.0, Dry()), 2.0)


class PopulationTest(unittest.TestCase):
    def test_power_law(self):
        law = PowerLaw(10, 200, 3.0)
        length, share = law.classes()
        edge = 60.0         # 指数 3 なら密度は長さの対数に比例する
        fine = PowerLaw(10, 200, 3.0).classes(400)
        self.assertAlmostEqual(fine[1][fine[0] < edge].sum(), np.log(6) / np.log(20), delta=0.01)
        self.assertAlmostEqual(share.sum(), 1.0)
        cracks = random_cracks([Family(0.2, law, WATER), Family(0.1, 30.0)], (-400, 400, 0, 600), seed=4)
        self.assertAlmostEqual(cracks.density(800 * 600), 0.3, delta=0.01)
        self.assertAlmostEqual(np.sum(cracks.half_length[cracks.kind == 1] ** 2) / 4.8e5, 0.1, delta=1e-3)

    def test_clustering(self):
        inside = lambda x, z: 1.0 if np.hypot(x, z - 300) < 150 else 0.1
        cracks = random_cracks(Family(0.05, 20.0), (-400, 400, 0, 600), seed=1, weight=inside)
        near = np.hypot(cracks.x, cracks.z - 300) < 150
        share = np.pi * 150 ** 2 / 4.8e5
        self.assertAlmostEqual(near.mean(), share / (share + 0.1 * (1 - share)), delta=0.08)


class MediaTest(unittest.TestCase):
    def test_constant_q(self):
        rock = Rock(1800.0, 1000.0, 2300.0, qp=80.0, qs=40.0, fref=2.0)
        for f in (0.5, 2.0, 20.0):
            kp, ks = rock.wavenumbers(2 * np.pi * f)
            self.assertAlmostEqual(2 * ks.imag / ks.real * 40, 1.0, delta=0.01)
            self.assertAlmostEqual(2 * kp.imag / kp.real * 80, 1.0, delta=0.01)
        self.assertAlmostEqual(2 * np.pi * 2.0 / rock.wavenumbers(4 * np.pi)[1].real, 1000.0, places=6)

    def test_bubbles_soften_water(self):
        mixed = Fluid.water().with_bubbles(Fluid.gas(5e6, 573.0), 0.1)
        self.assertAlmostEqual(mixed.bulk_modulus / 6.5e7, 1.0, delta=0.03)      # ほぼ K_gas / 体積分率
        self.assertAlmostEqual(mixed.density, 900 + 0.1 * Fluid.gas(5e6, 573.0).density)

    def test_filling_needs_one_thickness(self):
        with self.assertRaises(ValueError):
            FluidFilled(Fluid.water())


if __name__ == '__main__':
    unittest.main()
