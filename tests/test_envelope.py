import unittest

import numpy as np

from crackscatter.envelope import diffusion, direct, scattered, scattered_mean


class EnvelopeTest(unittest.TestCase):
    def test_energy_is_conserved(self):
        """散乱された波を面について積分した量と，直達波に残る量 exp(-vt/ℓ) の和が 1 になる．"""
        velocity, free_path = 2.0, 3.0
        u, w = np.polynomial.legendre.leggauss(200)
        u, w = (u + 1) / 2, w / 2
        for t in (0.5, 4.0, 30.0):
            reach = velocity * t
            r = reach * np.sqrt(1 - u ** 4)                         # 波面のすぐ後ろの発散を消す置き換え
            jacobian = 2 * reach * u ** 3 / np.sqrt(1 - u ** 4)
            inside = (scattered(r, t, velocity, free_path) * 2 * np.pi * r * jacobian * w).sum()
            self.assertAlmostEqual(inside + np.exp(-reach / free_path), 1.0, delta=2e-4)

    def test_direct_wave(self):
        """直達波の時間積分に円周と速度を掛けると，散乱されずに残る割合になる．吸収は時間で効く．"""
        velocity, free_path, r = 2.0, 3.0, 5.0
        self.assertAlmostEqual(direct(r, velocity, free_path) * 2 * np.pi * r * velocity, np.exp(-r / free_path))
        self.assertAlmostEqual(direct(r, velocity, free_path, 7.0) / direct(r, velocity, free_path),
                               np.exp(-r / velocity / 7.0))

    def test_absorption(self):
        r, t = np.array([1.0, 4.0]), 6.0
        for function, strength in ((scattered, (2.0, 3.0)), (diffusion, (3.0,))):
            ratio = function(r, t, *strength, 5.0) / function(r, t, *strength)
            np.testing.assert_allclose(ratio, np.exp(-t / 5.0))

    def test_late_time_is_diffusion(self):
        """多重散乱が進むと，拡散係数 vℓ/2 の拡散の式に近づく．"""
        velocity, free_path, r = 2.0, 3.0, 4.0
        for t, tolerance in ((15.0, 0.05), (240.0, 0.002)):
            ratio = scattered(r, t, velocity, free_path) / diffusion(r, t, velocity * free_path / 2)
            self.assertAlmostEqual(float(ratio), 1.0, delta=tolerance)

    def test_time_average(self):
        """区間の平均が，細かく刻んだ積分と一致する．到着時刻をまたぐ区間や，到着前の区間でも使える．"""
        velocity, free_path, r = 2.0, 3.0, 4.0
        arrival = r / velocity

        def reference(start, end):
            first = max(start, arrival)
            u = (np.arange(200000) + 0.5) / 200000
            t = first + (end - first) * u ** 2
            return (scattered(r, t, velocity, free_path) * 2 * u).mean() * (end - first) / (end - start)

        for start, end in ((arrival - 0.3, arrival + 0.2), (arrival, arrival + 0.01), (3.0, 3.5)):
            self.assertAlmostEqual(float(scattered_mean(r, start, end, velocity, free_path)) / reference(start, end),
                                   1.0, delta=1e-3)
        self.assertEqual(float(scattered_mean(r, 0.5, 1.5, velocity, free_path)), 0.0)
        both = scattered_mean(np.array([[2.0], [4.0]]), np.array([1.0, 3.0, 5.0]), np.array([1.5, 3.5, 5.5]),
                              velocity, free_path)
        self.assertEqual(both.shape, (2, 3))


if __name__ == '__main__':
    unittest.main()
