import unittest

import numpy as np

from crackscatter import (CrackSet, Family, Fluid, FluidFilled, LineMoment, PlaneWave, Ricker, Rock, random_cracks,
                          seismograms)

ROCK = Rock(1800.0, 1000.0, 2300.0)
NONE = CrackSet(*np.empty((4, 0)), [], np.empty(0, int))


class SeismogramTest(unittest.TestCase):
    def test_wavelet_spectrum(self):
        wavelet, t = Ricker(4.0), np.linspace(-1, 3, 8001)
        for omega in (10.0, 30.0 + 2j):
            numeric = np.trapezoid(wavelet(t) * np.exp(1j * omega * t), t)
            self.assertAlmostEqual(wavelet.spectrum(omega) / numeric, 1.0, delta=1e-6)

    def test_explosion_without_cracks(self):
        """2次元の爆発：変位 = -(1/ρα²) ∂/∂r [g * s]，g = H(t-r/α) / (2π sqrt(t²-(r/α)²))．"""
        wavelet, r = Ricker(5.0), 700.0
        got = seismograms(ROCK, NONE, LineMoment(0.0, 0.0), ([r * 0.6], [r * 0.8]), wavelet, 1.5, fmax=20.0)

        def potential(distance, t):
            # t' = (r/α) cosh(q) と置くと特異性が消える
            q = np.linspace(0, 4, 4001)
            return np.trapezoid(wavelet(t[:, None] - distance / 1800 * np.cosh(q)), q, axis=1) / (2 * np.pi)

        d = 0.5
        radial = -(potential(r + d, got.time) - potential(r - d, got.time)) / (2 * d) / (2300 * 1800 ** 2)
        scale = np.abs(radial).max()
        np.testing.assert_allclose(got.total[0, 0], 0.6 * radial, atol=0.005 * scale)
        np.testing.assert_allclose(got.total[0, 1], 0.8 * radial, atol=0.005 * scale)

    def test_scattered_waves(self):
        """散乱波は因果律を守り，波形の枠の長さを変えても同じになる．"""
        box = (-100, 100, 200, 350)
        cracks = random_cracks(Family(0.15, 40.0, FluidFilled(Fluid.water(), aperture=0.01)), box, seed=2)
        source, receivers = PlaneWave('S', origin=(0.0, 0.0)), ([0.0, 50.0], [600.0, 100.0])
        short, long = (seismograms(ROCK, cracks, source, receivers, Ricker(4.0), T, dt=0.01) for T in (2.0, 3.0))
        size = np.abs(short.incident).max()
        self.assertAlmostEqual(size, 1.0, delta=0.02)
        np.testing.assert_allclose(short.total, long.total[:, :, :len(short.time)], atol=0.005)
        self.assertGreater(np.abs(short.scattered).max(), 0.1)
        one = seismograms(ROCK, cracks, source, ([50.0], [100.0]), Ricker(4.0), 2.0, dt=0.01)
        np.testing.assert_allclose(one.total[0], short.total[1], atol=1e-9)
        # 最も早い散乱波：S波でクラックの下端に届き，P波で観測点に向かう
        bottom = cracks.ends()[:, 1].min()
        for i, z in enumerate(receivers[1]):
            earliest = bottom / 1000 + max(z - cracks.ends()[:, 1].max(), bottom - z) / 1800 + Ricker(4.0).centre - 0.3
            self.assertLess(np.abs(short.scattered[i][:, short.time < earliest]).max(), 0.005)
        with self.assertRaises(ValueError):
            seismograms(ROCK, cracks, PlaneWave('S', origin=(0.0, 300.0)), receivers, Ricker(4.0), 2.0)


if __name__ == '__main__':
    unittest.main()
