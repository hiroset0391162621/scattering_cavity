import unittest

import numpy as np

from crackscatter import (CrackSet, CrackSystem, Dry, Family, Fluid, FluidFilled, KawaharaYamashita, LineForce,
                          LineMoment, PlaneWave, PowerLaw, Rock, random_cracks)
from crackscatter.population import segment_gap

UNIT = Rock(3 ** 0.5, 1.0, 1.0)         # ν = 0.25
ROCK = Rock(1800.0, 1000.0, 2300.0)
WATER = FluidFilled(Fluid.water(), aperture=0.01)
MAGMA = FluidFilled(Fluid.magma(1e4), aspect=1e-3)


def mixed_cracks(seed=3):
    """長さも中身も違うクラックを密に置いた例．"""
    population = [Family(0.12, PowerLaw(10, 80, 2.5)), Family(0.12, 50.0, WATER), Family(0.06, 30.0, MAGMA, angle=70)]
    return random_cracks(population, (0, 220, 0, 160), seed)


def collinear_volumes(ends):
    """一様な引張を受ける共線クラック 2 本の開口の面積（静的な厳密解，ν=0.25，応力/μ = 1）．

    D'(x) = ∓ 2(1-ν) (x² + C1 x + C2) / sqrt|Π(x - x_i)|．C1, C2 は両端で開口が 0 になる条件で決まる．
    """
    t = np.cos((np.arange(200) + 0.5) * np.pi / 200)
    moments = []
    for b, c in ends:
        x = (b + c) / 2 + (c - b) / 2 * t
        others = np.prod([np.abs(x - e) for pair in ends if pair != (b, c) for e in pair], axis=0)
        moments.append([np.mean(x ** n / np.sqrt(others)) * np.pi for n in range(4)])
    m = np.array(moments)
    c1, c2 = np.linalg.solve(m[:, [1, 0]], -m[:, 2])
    return np.array([-1, 1]) * 1.5 * (m[:, 3] + c1 * m[:, 2] + c2 * m[:, 1])       # ∫D dx = -∫x D' dx


class DirectTest(unittest.TestCase):
    def test_two_collinear_cracks_of_different_length(self):
        """相互作用を含む静的な厳密解．すき間は短い方の半長の 1/10．"""
        ends = ((-2.0, 0.0), (0.05, 1.05))
        exact = collinear_volumes(ends)
        x, a = np.mean(ends, axis=1), np.diff(ends, axis=1).ravel() / 2
        cracks = CrackSet(x, np.zeros(2), np.zeros(2), a, [Dry()], np.zeros(2, int))
        system = CrackSystem(UNIT, cracks, omega=1e-4, refine=30)
        for part, wave, load in ((0, PlaneWave('P'), 3 * system.medium.kp), (1, PlaneWave('S'), system.medium.ks)):
            c = system.solve(wave).coefficients[system.offset + part * system.n_basis, 0]
            np.testing.assert_allclose(c * a * np.pi / 2 / (1j * load), exact, rtol=2e-4)
        alone = 1.5 * np.pi / 2 * a ** 2 * 2
        self.assertTrue(np.all(exact > 1.1 * alone / 2))          # 相互作用が効く条件であることの確認

    def test_crack_faces(self):
        """クラック面の近くの変位から，面に働く応力とずれを求め直す．"""
        cracks = mixed_cracks()
        system = CrackSystem(ROCK, cracks, 6.0, extra_basis=25)      # 面の 1 点の応力は収束が遅い
        field = system.solve(LineMoment(-60.0, -40.0))
        checked = 0
        for i in np.argsort(-cracks.half_length):
            a, (tx, tz) = cracks.half_length[i], cracks.tangent[:, i]
            nx, nz = -tz, tx
            t0 = 0.2
            x, z = cracks.x[i] + t0 * a * tx, cracks.z[i] + t0 * a * tz
            everyone = cracks.x, cracks.z, *cracks.tangent, cracks.half_length
            probe = (x, z, nx, nz, 0.12 * a)
            others = [v[np.arange(len(cracks)) != i] for v in everyone]
            if segment_gap(probe, others).min() < 0.1 * a:
                continue
            d, s = 0.03 * a, 0.01 * a
            at = lambda p, q: field.total(x + p * tx + q * nx, z + p * tz + q * nz)[0, :, 0]
            # 両側から面へ外挿した変位の差 = ずれ
            side = [3 * at(0, e * s) - 3 * at(0, 2 * e * s) + at(0, 3 * e * s) for e in (1, -1)]
            jump = side[0] - side[1]
            opening, slip = field.jump(i, [t0])
            np.testing.assert_allclose([jump @ [nx, nz], jump @ [tx, tz]], [opening[0], slip[0]],
                                       atol=0.01 * max(abs(opening[0]), abs(slip[0])))
            # 面の法線応力とせん断応力 = 中身が及ぼす応力（空なら 0）
            if not isinstance(cracks.filling[cracks.kind[i]], Dry):
                continue

            def traction(q):
                along = (at(s, q) - at(-s, q)) / (2 * s)
                across = (at(0, q + s) - at(0, q - s)) / (2 * s)
                n, v = np.array([nx, nz]), np.array([tx, tz])
                lam = system.medium.lam
                return np.array([(lam + 2) * across @ n + lam * along @ v, across @ v + along @ n])

            face = 3 * traction(d) - 3 * traction(2 * d) + traction(3 * d)
            incident = LineMoment(-60.0, -40.0).traction(system.medium, np.array([x]), np.array([z]), nx, nz, nx, nz)
            self.assertLess(np.abs(face).max(), 0.02 * np.abs(incident).max())
            checked += 1
            if checked == 3:
                break
        self.assertEqual(checked, 3)

    def test_reciprocity(self):
        """力と観測点を入れ替えても，変位は同じになる．"""
        system = CrackSystem(ROCK, mixed_cracks(), 5.0)
        a, b = (-30.0, 20.0), (250.0, 130.0)
        from_a = system.solve([LineForce(*a, 1, 0), LineForce(*a, 0, 1)])
        from_b = system.solve([LineForce(*b, 1, 0), LineForce(*b, 0, 1)])
        at_b, at_a = from_a.scattered(*b)[:, :, 0], from_b.scattered(*a)[:, :, 0]
        np.testing.assert_allclose(at_b, at_a.T, atol=1e-6 * abs(at_b).max())
        self.assertGreater(abs(at_b).max(), 0.05 * abs(from_a.incident(*b)).max())

    def test_energy_balance(self):
        for freq in (3.0, 10.0):
            field = CrackSystem(ROCK, mixed_cracks(), freq).solve([PlaneWave('P', 20), PlaneWave('S', -35)])
            for source in (0, 1):
                e = field.cross_sections(source)
                self.assertAlmostEqual((e['scattered'] + e['absorbed']) / e['removed'], 1.0, delta=1e-5)
                self.assertGreater(e['absorbed'] / e['removed'], 0.01)

    def test_forward_amplitude_adds_up_to_the_removed_energy(self):
        field = CrackSystem(ROCK, mixed_cracks(), 5.0).solve([PlaneWave('P', 20, amplitude=3.0), PlaneWave('S', -35)])
        for source in (0, 1):
            forward = -2 * field.forward_amplitude(source).sum().real
            self.assertAlmostEqual(forward / field.cross_sections(source)['removed'], 1.0, delta=1e-9)

    def test_complex_frequency_is_smooth(self):
        """角周波数の虚部を小さくすると，実数の場合の答えに近づく．"""
        cracks, w = mixed_cracks(), 2 * np.pi * 5
        u = [CrackSystem(ROCK, cracks, omega=w * (1 + 1j * e)).solve(LineForce(-30.0, 20.0)).total(250.0, 130.0)
             for e in (0, 1e-5)]
        np.testing.assert_allclose(u[0], u[1], atol=1e-3 * abs(u[0]).max())

    def test_without_opening(self):
        """開口の未知数を省いた計算は，開口をほぼ止める硬い流体を詰めた計算と一致する．"""
        stiff = FluidFilled(Fluid(1e16, 1.0), aperture=1e-3, flow=False)
        waves = [PlaneWave('P', 20), PlaneWave('S', -35)]
        fields = []
        for filling in (KawaharaYamashita(), stiff):
            population = [Family(0.15, PowerLaw(10, 80, 2.5), filling), Family(0.1, 40.0)]
            fields.append(CrackSystem(ROCK, random_cracks(population, (0, 220, 0, 160), 5), 6.0).solve(waves))
        self.assertLess(fields[0].system.size, 0.75 * fields[1].system.size)
        for source in (0, 1):
            a, b = (f.forward_amplitude(source) for f in fields)
            np.testing.assert_allclose(a, b, atol=1e-5 * np.abs(b).max())
            a, b = (f.scattered([-50.0, 300.0], [90.0, 10.0])[source] for f in fields)
            np.testing.assert_allclose(a, b, atol=1e-5 * np.abs(b).max())

    def test_gap_between_segments(self):
        gap = lambda p, q: float(segment_gap(p, q))
        self.assertAlmostEqual(gap((0, 0, 1, 0, 1), (3, 0, 1, 0, 1)), 1.0)            # 一直線
        self.assertEqual(gap((0, 0, 1, 0, 1), (1.5, 0, 1, 0, 1)), 0.0)                # 一直線で重なる
        self.assertAlmostEqual(gap((0, 0, 1, 0, 1), (0.3, 0.2, 1, 0, 1)), 0.2)        # 平行
        self.assertEqual(gap((0, 0, 1, 0, 1), (0.5, 0.1, 0, 1, 1)), 0.0)              # 交差
        self.assertAlmostEqual(gap((0, 0, 1, 0, 1), (0.5, 1.3, 0, 1, 1)), 0.3)        # T 字の手前

    def test_refuses_what_it_cannot_solve(self):
        crossing = CrackSet(np.zeros(2), np.zeros(2), np.array([0.0, 1.0]), np.ones(2), [Dry()], np.zeros(2, int))
        with self.assertRaises(ValueError):
            CrackSystem(UNIT, crossing, 1.0)
        with self.assertRaises(MemoryError):
            CrackSystem(ROCK, mixed_cracks(), 1.0, memory_limit_gb=1e-4)
        with self.assertRaises(RuntimeError):
            random_cracks(Family(3.0, 20.0), (0, 100, 0, 100), max_tries=50)


if __name__ == '__main__':
    unittest.main()
