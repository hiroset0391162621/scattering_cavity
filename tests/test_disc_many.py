import unittest

import numpy as np

from validation import disc_many as dm
from validation.disc_point import DiscSolution, moment_displacement

FILLINGS = {'dry': ((0.0, 0.0), True), 'gas': ((0.5, 0.0), True), 'liquid': ((0.0, 0.0), False)}
# 互いに交わらない 3 枚．最も近い組の隙間は 0.33
CENTRES = np.array([[0.0, 0.0, 0.0], [2.3, 0.1, -0.2], [0.9, -1.9, 0.6]])
NORMALS = np.array([[0.0, 0.0, 1.0], [1.0, 0.3, 0.1], [0.3, 1.0, 0.8]])
SOURCE, FORCE = np.array([[1.6, 0.5, 2.3]]), np.array([[0.4, -0.5, 0.77]])
# 遠い 2 枚を加えた 5 枚．中心の距離が 4 以上の組（隙間を測らずに，最も粗い積分点を使う組）が 6 つある
WIDE_CENTRES = np.vstack([CENTRES, [[4.6, 0.5, -1.0], [-3.2, 2.9, 1.1]]])
WIDE_NORMALS = np.vstack([NORMALS, [[0.2, -0.6, 0.7], [0.9, 0.1, -0.4]]])


class ManyDiscsTest(unittest.TestCase):
    """何枚かのクラックの境界積分法（validation/disc_many.py）．"""

    def test_layout_helpers(self):
        """交わりの判定と隙間：平行に重ねた 2 枚と，T 字に突き合わせた 2 枚．"""
        flat, upright = dm.frames([[0.0, 0.0, 1.0]])[0], dm.frames([[1.0, 0.0, 0.0]])[0]
        origin = np.zeros(3)
        self.assertAlmostEqual(dm.gap(origin, flat, np.array([0.3, 0.0, 0.7]), flat), 0.7, delta=1e-9)
        self.assertAlmostEqual(dm.gap(origin, flat, np.array([0.0, 0.0, 1.25]), upright), 0.25, delta=1e-3)
        self.assertAlmostEqual(dm.gap(origin, flat, np.array([2.5, 0.0, 0.0]), flat), 0.5, delta=1e-3)
        others = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 1.25], [0.5, 0.0, 0.2], [1.5, 0.0, 0.2]])
        crossing = dm.intersects(origin, flat[2], others, np.tile(upright[2], (4, 1)))
        self.assertEqual(crossing.tolist(), [True, False, True, False])
        order, index = dm.functions(5)
        self.assertEqual(len(order), 15)                                 # l(l + 1)/2 個
        self.assertTrue(np.all(index <= 5) and np.all((index - np.abs(order)) % 2 == 1))

    def test_traction_formula(self):
        """モーメントが作る応力の式が，モーメントによる変位の数値微分と一致する．"""
        rng = np.random.default_rng(3)
        ks = 2.0 + 0.1j
        kp = ks / 3 ** 0.5
        symmetric = lambda: (lambda t: t + t.swapaxes(-1, -2))(rng.normal(size=(1, 3, 3, 3)) + 1j * rng.normal(size=(1, 3, 3, 3)))
        tests, trials = symmetric(), symmetric()
        x, step = np.array([0.7, -0.4, 1.1]), 1e-5
        found = dm.traction_kernel(x[None, None, None, :], tests, trials, kp, ks)[0, :, :, 0, 0]
        for j in range(3):
            gradient = np.stack([(moment_displacement(x + step * e, trials[0, j], kp, ks)
                                  - moment_displacement(x - step * e, trials[0, j], kp, ks)) / (2 * step) for e in np.eye(3)], -1)
            for i in range(3):
                self.assertAlmostEqual(found[i, j] / (tests[0, i] * gradient).sum(), 1.0, delta=1e-7)

    def test_one_disc_is_the_single_solution(self):
        """1 枚だけなら，クラック 1 枚の解（disc_point.DiscSolution）と一致する（向きと位置を変えても）．"""
        rng = np.random.default_rng(4)
        ks = 2.0 + 0.1j
        kp = ks / 3 ** 0.5
        centre, normal = np.array([[0.3, -0.2, 0.5]]), np.array([[0.3, -0.5, 0.8]])
        receivers = 3.0 * rng.normal(size=(5, 3)) + np.array([0.0, 0.0, 6.0])
        one = dm.Coupled(centre, normal, kp, ks, highest=10)
        axes = one.axes[0]
        load = one.load(SOURCE, FORCE)
        for springs, opens in FILLINGS.values():
            found = one.radiate(one.solve(load, springs, opens), receivers, radial=16)
            single = DiscSolution(kp, ks, springs, opens, highest=10, radial=16)
            known = single.scattered((SOURCE - centre) @ axes.T, FORCE @ axes.T, (receivers - centre) @ axes.T) @ axes
            np.testing.assert_allclose(found, known, rtol=0, atol=1e-11 * np.abs(known).max())

    def test_energy_balance_and_reciprocity(self):
        """震源からの波の応力がクラックの面でした仕事が，遠くの球面を出ていく散乱波のエネルギーに等しい．

        クラックどうしの相互作用が正しくないと，クラックごとの散乱波の干渉の分だけ合わなくなる（遠い組の相互作用を
        落とすと，最大で 3% ずれる）．近い組と遠い組の両方を含む 5 枚で確かめる．あわせて，震源と観測点を入れ替えても同じ値に
        なることを見る．
        """
        nodes, weights = np.polynomial.legendre.leggauss(28)
        phi = 2 * np.pi * (np.arange(56) + 0.5) / 56
        sine = np.sqrt(1 - nodes ** 2)
        ways = np.stack([np.outer(sine, np.cos(phi)), np.outer(sine, np.sin(phi)), np.outer(nodes, np.ones(56))],
                        -1).reshape(-1, 3)
        solid = np.repeat(weights * 2 * np.pi / 56, 56)
        ks, far = 2.0, 3000.0
        kp = ks / 3 ** 0.5
        many = dm.Coupled(WIDE_CENTRES, WIDE_NORMALS, kp, ks)
        self.assertEqual(int(np.isinf(many.gaps).sum()), 5 + 2 * 6)       # 対角の 5 つと，遠い 6 組
        self.assertGreater(np.abs(many.coupling[:3 * many.size, -3 * many.size:]).max(), 1e-4)
        load = many.load(SOURCE, FORCE)
        there, push = np.array([[-2.0, 1.2, -1.5]]), np.array([[0.3, 0.9, -0.2]])
        back = many.load(there, push)
        for springs, opens in FILLINGS.values():
            found = many.solve(load, springs, opens)
            work = ks / 2 * np.imag(many.work(found, load))
            u = many.radiate(found, far * ways)
            along = np.einsum('ia,ia->i', u, ways)
            across = u - along[:, None] * ways
            flux = ks ** 2 / 2 * far ** 2 * (solid * (3 ** 0.5 * np.abs(along) ** 2
                                                      + np.einsum('ia,ia->i', across, across.conj()).real)).sum()
            self.assertAlmostEqual(flux / work, 1.0, delta=1e-3)
            forward = many.radiate(found, there)[0] @ push[0]
            reverse = many.radiate(many.solve(back, springs, opens), SOURCE)[0] @ FORCE[0]
            self.assertAlmostEqual(reverse / forward, 1.0, delta=1e-9)

    def test_default_accuracy(self):
        """既定の展開の次数と積分点の数で，次数と積分点を増やした解との差が 1e-4 より小さい（隙間 0.33 の組を含む並び）．"""
        receivers = 5.0 * dm.frames(np.random.default_rng(5).normal(size=(12, 3)))[:, 2]
        for ks in (0.5 + 0.08j, 3.0 + 0.08j):
            kp = ks / 3 ** 0.5
            rough = dm.Coupled(CENTRES, NORMALS, kp, ks)
            fine = dm.Coupled(CENTRES, NORMALS, kp, ks, highest=rough.highest + 4, levels=((2.0, 10), (1.0, 12), (0.3, 20), (0.0, 28)))
            for springs, opens in FILLINGS.values():
                found = rough.radiate(rough.solve(rough.load(SOURCE, FORCE), springs, opens), receivers)
                known = fine.radiate(fine.solve(fine.load(SOURCE, FORCE, radial=24), springs, opens), receivers, radial=20)
                self.assertLess(np.abs(found - known).max() / np.abs(known).max(), 1e-4)

    def test_distant_discs_scatter_independently(self):
        """遠く離した 2 枚では，相互作用による変化が距離とともに小さくなる．"""
        ks = 1.5 + 0.05j
        kp = ks / 3 ** 0.5
        receivers = np.array([[0.5, 3.0, 2.0], [-2.0, -1.0, 4.0]])
        change = []
        for distance in (10.0, 40.0):
            centres = np.array([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]])
            both = dm.Coupled(centres, NORMALS[:2], kp, ks)
            found = both.radiate(both.solve(both.load(SOURCE, FORCE)), receivers)
            alone = 0.0
            for k in range(2):
                one = dm.Coupled(centres[k:k + 1], NORMALS[k:k + 1], kp, ks)
                alone = alone + one.radiate(one.solve(one.load(SOURCE, FORCE)), receivers)
            change.append(np.abs(found - alone).max() / np.abs(alone).max())
        self.assertLess(change[0], 0.02)
        self.assertLess(change[1], change[0] / 4)
        # 積分点の指定を空にすると，相互作用を入れない
        apart = dm.Coupled(CENTRES, NORMALS, kp, ks, levels=())
        self.assertFalse(apart.coupling.any())
        self.assertTrue(dm.Coupled(CENTRES, NORMALS, kp, ks).coupling.any())


if __name__ == '__main__':
    unittest.main()
