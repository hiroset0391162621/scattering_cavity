import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import jv

from crackscatter import (CrackSet, CrackSystem, Dry, Fluid, FluidFilled, KawaharaYamashita, PlaneWave, Rock)
from crackscatter.crack import self_traction

VPVS = 3 ** 0.5         # ν = 0.25
UNIT = Rock(VPVS, 1.0, 1.0)


def one_crack(angle=0.0, half_length=1.0, filling=Dry()):
    return CrackSet(np.zeros(1), np.zeros(1), np.array([np.radians(angle)]), np.array([half_length]), [filling],
                    np.zeros(1, int))


class SingleCrackTest(unittest.TestCase):
    def test_matrix_against_integration_on_the_real_axis(self):
        """吸収のある母岩なら実軸上でそのまま積分できるので，別の経路の計算と比べられる．"""
        K, P = 1.7 * (1 + 0.05j), 1.7 * (1 + 0.04j) / VPVS
        g = 2 * (1 - (P / K) ** 2)

        def integrand(s, m, n, which):
            p, q = -1j * np.sqrt(P * P - s * s), -1j * np.sqrt(K * K - s * s)
            R = (2 * s * s - K * K) ** 2 - 4 * s * s * p * q
            impedance = -R / (2 * K * K * (p, q)[which])
            return (impedance - g * s / 2) * jv(m + 1, s) * jv(n + 1, s) / s ** 2

        for which, matrix in enumerate(self_traction(P, K, 1.0, 4)):
            for m, n in ((0, 0), (0, 2), (1, 3), (3, 3)):
                parts = [quad(lambda s: part(integrand(s, m, n, which)), a, b, limit=3000)[0]
                         for part in (np.real, np.imag) for a, b in ((1e-9, 3), (3, 40), (40, 600))]
                value = sum(parts[:3]) + 1j * sum(parts[3:])
                value = np.pi * (m + 1) * (n + 1) * (1j) ** m * (-1j) ** n * value + (m == n) * np.pi * (m + 1) * g / 4
                self.assertAlmostEqual(matrix[0, m, n], value, delta=2e-6)

    def test_static_opening(self):
        """長波長の極限は静的な厳密解 D = 2(1-ν)(応力/μ) sqrt(a²-x²)．"""
        system = CrackSystem(UNIT, one_crack(half_length=2.0), omega=1e-4)
        t = np.array([0.0, 0.5, 0.9])
        exact = 1.5 * 2.0 * np.sqrt(1 - t * t)
        opening = system.solve(PlaneWave('P')).jump(0, t)[0] / (1j * system.medium.kp * 3)
        slip = system.solve(PlaneWave('S')).jump(0, t)[1] / (1j * system.medium.ks)
        np.testing.assert_allclose(opening, exact, rtol=1e-6)
        np.testing.assert_allclose(slip, exact, rtol=1e-6)

    def test_energy_balance(self):
        rock = Rock(1800.0, 1000.0, 2300.0)
        cases = (Dry(), FluidFilled(Fluid.water(), aperture=0.002), FluidFilled(Fluid.magma(1e4), aperture=0.05),
                 FluidFilled(Fluid.gas(5e6, 573.0), aspect=1e-3), KawaharaYamashita(0.5))
        for filling in cases:
            for freq in (2.0, 12.0):
                for wave in (PlaneWave('P', 50), PlaneWave('S', 20)):
                    field = CrackSystem(rock, one_crack(15, 25.0, filling), freq).solve(wave)
                    e = field.cross_sections()
                    self.assertAlmostEqual((e['scattered'] + e['absorbed']) / e['removed'], 1.0, delta=1e-6)

    def test_short_waves_see_twice_the_length(self):
        e = CrackSystem(UNIT, one_crack(), omega=40.0).solve(PlaneWave('S')).cross_sections()
        self.assertAlmostEqual(e['removed'] / 4.0, 1.0, delta=0.02)

    def test_published_attenuation_curves(self):
        """Kawahara & Yamashita (1992) の Q^-1/密度（SV波，垂直入射）．

        河原 (2001, 地震2, 54, 図5) に転載された曲線から読み取った値．読み取り誤差は 5% 程度．
        """
        published = {0.0: {0.5: 0.222, 2.0: 1.83, 5.0: 0.785},
                     0.5: {0.5: 0.956, 2.0: 0.977, 5.0: 0.390},
                     5.0: {0.5: 0.662, 2.0: 0.180, 5.0: 0.0737}}
        for sigma, values in published.items():
            for ka, value in values.items():
                system = CrackSystem(UNIT, one_crack(filling=KawaharaYamashita(sigma)), omega=ka)
                removed = system.solve(PlaneWave('S')).cross_sections()['removed']
                self.assertAlmostEqual(removed / ka / value, 1.0, delta=0.07)

    def test_fluid_limits(self):
        """硬い流体の薄い膜は K&Y の条件に，ごく柔らかい流体は空のクラックに近づく．

        厚い膜だと，硬い流体でもクラックに沿って動けるので開口は止まらない．
        """
        wave = PlaneWave('P', 30)
        amplitude = lambda f: CrackSystem(UNIT, one_crack(filling=f), omega=1.0).solve(wave).forward_amplitude()[0]
        for flow in (True, False):
            hard = FluidFilled(Fluid(1e7, 1e4), aperture=1e-3, flow=flow)
            soft = FluidFilled(Fluid(1e-7, 1e-9), aperture=1.0, flow=flow)
            self.assertAlmostEqual(amplitude(hard) / amplitude(KawaharaYamashita()), 1.0, delta=1e-4)
            self.assertAlmostEqual(amplitude(soft) / amplitude(Dry()), 1.0, delta=1e-4)


if __name__ == '__main__':
    unittest.main()
