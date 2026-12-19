import unittest

import numpy as np
from scipy.special import hankel1

from crackscatter import LineForce, LineMoment, PlaneWave, Rock
from crackscatter.kernel import HankelTable, Medium


def stress_by_difference(source, medium, x, z, d=1e-3):
    """変位の数値微分から求めた応力/μ (xx, zz, xz)．"""
    u = lambda a, b: np.array(source.displacement(medium, np.array([a]), np.array([b]))).ravel()
    dx = (8 * (u(x + d, z) - u(x - d, z)) - (u(x + 2 * d, z) - u(x - 2 * d, z))) / (12 * d)
    dz = (8 * (u(x, z + d) - u(x, z - d)) - (u(x, z + 2 * d) - u(x, z - 2 * d))) / (12 * d)
    trace = medium.lam * (dx[0] + dz[1])
    return trace + 2 * dx[0], trace + 2 * dz[1], dx[1] + dz[0]


class SourceTest(unittest.TestCase):
    def setUp(self):
        self.media = [Medium.at(Rock(1.8, 1.0, 1.3), w) for w in (1.3, 1.3 + 0.2j)]
        self.media.append(Medium.at(Rock(1.8, 1.0, 1.3, qp=50, qs=30), 1.3))

    def test_hankel_table(self):
        r = np.geomspace(0.01, 400, 5000)
        for k in (0.7, 0.7 + 0.05j, 0.2j):
            for n, h in enumerate(HankelTable(k, 0.01, 400)(r, 4)):
                np.testing.assert_allclose(h, hankel1(n, k * r), rtol=1e-11)

    def test_line_force_is_the_green_function(self):
        x, z = 0.8, -0.5
        r = np.hypot(x, z)
        for m in self.media:
            def second(k):       # ∂x∂x H0(kr), ∂x∂z H0(kr)
                h1, h2 = hankel1(1, k * r), hankel1(2, k * r)
                return -k * h1 / r + k ** 2 * h2 * x * x / r ** 2, k ** 2 * h2 * x * z / r ** 2
            (sxx, sxz), (pxx, pxz) = second(m.ks), second(m.kp)
            scale = 0.25j / m.mu
            expected = scale * (hankel1(0, m.ks * r) + (sxx - pxx) / m.ks ** 2), scale * (sxz - pxz) / m.ks ** 2
            ux, uz = LineForce(0.2, 0.1, fx=1.0, fz=0.0).displacement(m, 0.2 + x, 0.1 + z)
            np.testing.assert_allclose([ux, uz], expected, rtol=1e-10)

    def test_traction_is_the_derivative_of_displacement(self):
        sources = [PlaneWave('P', 35), PlaneWave('S', -20, origin=(0.3, 0.1), amplitude=2.0),
                   LineForce(0.1, -0.2, 0.7, -1.1), LineMoment(0.1, -0.2, 1.0, -0.4, 0.6)]
        t = np.array([np.cos(0.6), np.sin(0.6)])
        n = np.array([-t[1], t[0]])
        for m in self.media:
            for s in sources:
                xx, zz, xz = stress_by_difference(s, m, 1.1, 0.7)
                pull = np.array([xx * n[0] + xz * n[1], xz * n[0] + zz * n[1]])
                for v in (n, t):
                    value = s.traction(m, np.array([1.1]), np.array([0.7]), *v, *n)
                    np.testing.assert_allclose(value, v @ pull, rtol=1e-7)


if __name__ == '__main__':
    unittest.main()
