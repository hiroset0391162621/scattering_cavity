import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.special import jv, spherical_jn

from crackscatter import Dry, KawaharaYamashita
from crackscatter.disc.single import DiscResponse, moments
from validation import disc_grid as dg
from validation import rotated_grid as rg
from validation.dense_media import UNIT
from validation.disc_point import (DiscSolution, disc_nodes, force_displacement, force_gradient, moment_displacement,
                                   shapes)


def strain_of(jump, step):
    """食い違い jump と段 step が作るひずみ（xx, yy, zz, xy, xz, yz．せん断は工学ひずみ）．"""
    d, m = jump, step
    return np.array([d[0] * m[0], d[1] * m[1], d[2] * m[2], d[0] * m[1] + d[1] * m[0], d[0] * m[2] + d[2] * m[0],
                     d[1] * m[2] + d[2] * m[1]])


def tensor(six):
    xx, yy, zz, xy, xz, yz = six
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


class ExactSolutionTest(unittest.TestCase):
    """クラック 1 枚と点の力の厳密な解（validation/disc_point.py）．"""

    def test_radial_functions(self):
        """展開の関数を面の上で積分すると，波数の表示 j_l(s)/s になる．"""
        r, _, weight = disc_nodes(40, 8)
        for order in (0, 1, 3):
            shape = shapes(order, 9, r)
            for n in range(len(shape)):
                for s in (0.3, 2.0, 7.5):
                    value = (weight * shape[n] * jv(order, s * r)).sum() / (2 * np.pi)
                    self.assertAlmostEqual(value, spherical_jn(order + 2 * n + 1, s) / s, delta=1e-12)

    def test_point_force_field(self):
        """点の力による変位の勾配は数値微分に，モーメントの放射は力の対の極限に一致する．"""
        kp, ks = 2.0 / 3 ** 0.5, 2.0
        x, force, step = np.array([[0.7, -0.4, 1.1], [2.0, 0.3, -0.5]]), np.array([0.3, -0.8, 0.5]), 1e-5
        numeric = np.stack([(force_displacement(x + step * e, force, kp, ks)
                             - force_displacement(x - step * e, force, kp, ks)) / (2 * step) for e in np.eye(3)], -1)
        np.testing.assert_allclose(force_gradient(x, force, kp, ks), numeric, atol=1e-9)
        moment = np.array([[0.2, 0.5, -0.3], [0.5, -0.7, 0.1], [-0.3, 0.1, 0.9]])
        pairs = sum(moment[p, q] * (force_displacement(x - step * np.eye(3)[q], np.eye(3)[p], kp, ks)
                                    - force_displacement(x + step * np.eye(3)[q], np.eye(3)[p], kp, ks)) / (2 * step)
                    for p in range(3) for q in range(3))
        np.testing.assert_allclose(moment_displacement(x, moment, kp, ks), pairs, atol=1e-9)

    def test_plane_wave_response_matches_the_disc_solver(self):
        """平面波の応力を与えたときのずれの量が，crackscatter.disc のクラック 1 枚の解と一致する．"""
        for filling in (Dry(), KawaharaYamashita()):
            for reach in (0.5, 2.0):
                omega = reach * UNIT.vs
                kp, ks = UNIT.wavenumbers(omega)
                known = DiscResponse(UNIT, omega, 1.0, filling)
                mine = DiscSolution(kp, ks, filling.springs(UNIT, omega, 1.0), filling.opens, radial=24)
                px = mine.points[:, 0]
                for k in (kp, ks):
                    for sine in (0.0, 0.35):
                        wave = np.exp(1j * k * sine * px)
                        expected = [part['compliance'][0, 0] for part in known.to_plane_wave(k, [sine])]
                        for part, axis in ((0, 2), (1, 0), (2, 1)):          # 法線は z，面に沿う 2 成分は x と y のずれ
                            if part == 0 and not filling.opens:
                                continue
                            traction = np.zeros((len(px), 3), complex)
                            traction[:, part] = wave
                            value = (mine.weight * mine.slip(traction)[:, axis] * wave.conj()).sum()
                            self.assertAlmostEqual(value / expected[part], 1.0, delta=1e-10)

    def test_energy_balance(self):
        """点の力の波がクラックの面でした仕事が，遠くの球面を出ていく散乱波のエネルギーに等しい（空のクラック）．"""
        nodes, weights = np.polynomial.legendre.leggauss(40)
        phi = 2 * np.pi * (np.arange(80) + 0.5) / 80
        sine = np.sqrt(1 - nodes ** 2)
        ways = np.stack([np.outer(sine, np.cos(phi)), np.outer(sine, np.sin(phi)), np.outer(nodes, np.ones(80))],
                        -1).reshape(-1, 3)
        solid = np.repeat(weights * 2 * np.pi / 80, 80)
        reach, far = 2.0, 400.0
        kp, ks = UNIT.wavenumbers(reach * UNIT.vs)
        mine = DiscSolution(kp, ks, radial=20)
        traction = mine.stress_of_force(np.array([1.6, 0.5, 2.3]), np.array([0.4, -0.5, 0.77]))
        slip = mine.slip(traction)                                       # 応力の成分は (法線, x, y)，ずれは (x, y, z)
        work = reach / 2 * np.imag((mine.weight[:, None] * traction.conj() * slip[:, [2, 0, 1]]).sum())
        u = mine.radiate(slip, far * ways)
        along = np.einsum('ia,ia->i', u, ways)
        across = u - along[:, None] * ways
        flux = reach ** 2 / 2 * far ** 2 * (solid * (UNIT.vp * np.abs(along) ** 2
                                                     + np.einsum('ia,ia->i', across, across.conj()).real)).sum()
        self.assertAlmostEqual(flux / work, 1.0, delta=1e-3)

    def test_static_slip_matches_closed_forms(self):
        """波長が半径よりずっと長いとき，面のずれが，静的なクラックの閉じた式になる（一様な応力と，半径に比例する応力）．"""
        nu, ks = 0.25, 1e-3
        mine = DiscSolution(ks / 3 ** 0.5, ks, highest=14, radial=24)
        r, theta = mine.r, mine.theta
        c, s, none = np.cos(theta), np.sin(theta), np.zeros_like(r)
        linear = 8 / (3 * np.pi)                                         # 半径に比例する応力での係数（× 下の因子）
        cases = [((none + 1, none, none), lambda d: d[:, 2], 4 * (1 - nu) / np.pi),                 # 一様に開く
                 ((none, none + 1, none), lambda d: d[:, 0], 8 * (1 - nu) / (np.pi * (2 - nu))),     # 一様にずらす
                 ((none, r * c, r * s), lambda d: (d[:, 0] * c + d[:, 1] * s) / r, linear * (1 - nu)),   # 半径の向き
                 ((none, -r * s, r * c), lambda d: (d[:, 1] * c - d[:, 0] * s) / r, linear),             # ねじる
                 ((r * c, none, none), lambda d: d[:, 2] / (r * c), linear * (1 - nu))]              # 傾けて開く
        for traction, pick, known in cases:
            found = pick(mine.slip(np.stack(traction, 1).astype(complex)))
            np.testing.assert_allclose(found, known, rtol=1e-4)

    def test_dynamic_matrices_by_direct_integration(self):
        """行列の動的な部分が，境界条件を数値で解いて求めた面の硬さを，実軸に沿ってそのまま積分した値に一致する．

        面のずれ exp(isx) が面に作る応力を，面の上側の P波と S波の振幅についての 2 元の式から求める（ずれの半分が
        上側の変位で，もう一方の応力の成分は対称性から 0）．波数に虚部があるので，実軸の上に特異点はない．
        """
        K = 2.0 + 0.1875j
        P = K / 3 ** 0.5
        lame, g2, step = (K / P) ** 2 - 2, (P / K) ** 2, 2e-3
        s = step * (np.arange(150000) + 0.5)
        nu_p, nu_s = -1j * np.sqrt(P * P - s * s + 0j), -1j * np.sqrt(K * K - s * s + 0j)
        ux, uz = np.stack([1j * s, nu_s], 1), np.stack([-nu_p, 1j * s], 1)       # 2 つの波の振幅に掛かる係数
        szz = np.stack([-lame * P * P + 2 * nu_p ** 2, -2j * s * nu_s], 1)
        sxz = np.stack([-2j * s * nu_p, -(nu_s ** 2 + s * s)], 1)
        half = np.tile([0.5, 0.0], (len(s), 1))[..., None]
        amplitudes = lambda moved, free: np.linalg.solve(np.stack([moved, free], 1), half)[..., 0]
        hardness = [-(szz * amplitudes(uz, sxz)).sum(1) - (1 - g2) * s,          # 開口
                    -(sxz * amplitudes(ux, szz)).sum(1) - (1 - g2) * s,          # 波数に沿うずれ
                    nu_s / 2 - s / 2]                                            # 波数に直交するずれ
        bessel = spherical_jn(np.arange(6)[:, None], s)
        known = moments(P, K, 1.0, 5)[:, 0]
        for part, values in zip(known, hardness):
            direct = (bessel * (values / s * step)) @ bessel.T
            for l in range(1, 6):
                for other in range(l, 6, 2):
                    self.assertAlmostEqual(direct[l, other], part[l, other], delta=1e-6)

    def test_radiation_is_reciprocal_to_loading(self):
        """面のずれが出す波は，受ける点に置いた力が面に作る応力で，ずれに重みをつけて足したものに等しい．"""
        kp, ks = (2.0 + 0.1875j) / 3 ** 0.5, 2.0 + 0.1875j
        mine = DiscSolution(kp, ks, radial=8)
        rng = np.random.default_rng(1)
        slip = rng.normal(size=(len(mine.r), 3)) + 1j * rng.normal(size=(len(mine.r), 3))
        receivers = np.array([[0.4, 1.9, -1.6], [-2.2, 0.3, 1.1], [0.2, -0.1, 2.5]])
        radiated = mine.radiate(slip, receivers)
        for i, x in enumerate(receivers):
            for c, push in enumerate(np.eye(3)):
                stress = mine.stress_of_force(x, push)[:, [1, 2, 0]]             # 成分を (x, y, 法線) の順にそろえる
                self.assertAlmostEqual(radiated[i, c], (mine.weight[:, None] * slip * stress).sum(), delta=1e-12)

    def test_thick_slit_estimate(self):
        """すき間としての見積もりは，格子が細かいと，格子の数の対数に比例して増える（係数は閉じた式）．"""
        for mode, known in (('uniform', (3 - 0.25) / (2 * np.pi * (2 - 0.25))), ('radial', 1 / np.pi)):
            growth = dg.slit_shift(4000, mode) - dg.slit_shift(2000, mode)
            self.assertAlmostEqual(growth / np.log(2), known, delta=0.01 * known)
        self.assertAlmostEqual(dg.slit_shift(32) - dg.slit_shift(8), 0.29, delta=0.01)

    def test_waveform_from_the_exact_solution(self):
        """厳密な解の波形：周波数ごとの値に直すと元の値に戻り，震源が働く前は 0．"""
        spot = dg.layout(6, 'free1')
        when = 0.05 * (np.arange(320) + 0.5)
        series = dg.source_series(0.05 * np.arange(320))
        known = dg.exact_waveform(spot, when, series)
        self.assertLess(np.abs(known[when < 0.2]).max(), 1e-3 * np.abs(known).max())
        omega = np.array([1.0, 2.0, 4.0]) + 1j * dg.DAMPING
        back = rg.spectrum(when, known, omega) / rg.spectrum(0.05 * np.arange(320), series, omega)[:, None, None]
        for found, w in zip(back, omega):
            direct = dg.exact(spot, w)
            self.assertLess(np.abs(found - direct).max(), 1e-3 * np.abs(direct).max())
        # 震源の波形を取り替える重みは，波形を直接取り替えたのと同じ．取り替えた波形は幅が広く，時刻 0 より前から
        # 始まるので，負の時刻も含めて確かめる
        slow = lambda time: (1 - 2 * (time - dg.DELAY) ** 2) * np.exp(-(time - dg.DELAY) ** 2)       # 中心の角周波数 2
        long = 0.05 * (np.arange(-120, 320) + 0.5)
        other = dg.exact_waveform(spot, long, series, passed=dg.other_pulse(2.0))
        wanted = rg.spectrum(0.05 * np.arange(-200, 320), slow(0.05 * np.arange(-200, 320)), omega)
        back = rg.spectrum(long, other, omega) / wanted[:, None, None]
        for found, w in zip(back, omega[:2]):
            direct = dg.exact(spot, w)
            self.assertLess(np.abs(found - direct).max(), 1e-2 * np.abs(direct).max())


class RotatedGridTest(unittest.TestCase):
    """3 次元の差分法（validation/rotated_grid.py）と，クラック 1 枚の散乱の比較（validation/disc_grid.py）．"""

    def test_checkerboard_is_removed_and_smooth_fields_stay(self):
        """箱にひずみを作らない並びは 1 回で消え，なめらかな場はほとんど変わらない．"""
        n = 12
        i, j, k = np.meshgrid(*[np.arange(n + 1)] * 3, indexing='ij')
        calm = rg._Checker((n + 1,) * 3, np.ones((n, n, n)), np.float64)
        inside = (slice(1, -1),) * 3
        for pattern in ((-1.0) ** (i + j), (-1.0) ** (j + k), (-1.0) ** (i + k), (-1.0) ** (i + j + k),
                        (-1.0) ** (i + j) * np.cos(0.3 * k)):
            v = pattern.copy()
            calm(v)
            self.assertLess(np.abs(v[inside]).max(), 1e-12)
        smooth = np.sin(0.2 * i + 0.1) * np.cos(0.15 * j) * np.sin(0.1 * k + 0.3)
        v = smooth.copy()
        calm(v)
        self.assertLess(np.abs(v - smooth).max(), 2e-4)

    def test_crack_stiffness(self):
        """自由にした食い違いは応力を生まず，行列は対称で負にならない．"""
        normal, step = np.array([0.3, 0.5, 0.81]), np.array([1.0, 2.0, 3.0])
        n = normal / np.linalg.norm(normal)
        t = np.cross(n, [1.0, 0.0, 0.0])
        t /= np.linalg.norm(t)
        for opening, slip in ((1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (0.4, 0.7)):
            matrix = rg.crack_stiffness(1.2, 0.9, normal, opening, slip, step)
            np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
            self.assertGreater(np.linalg.eigvalsh(matrix).min(), -1e-12)
            for share, jump in ((opening, n), (slip, t), (slip, np.cross(n, t))):
                stress = np.abs(matrix @ strain_of(jump, step)).max()
                if share == 1.0:
                    self.assertLess(stress, 1e-12)
                else:
                    self.assertGreater(stress, 0.1)

    def test_crack_stiffness_along_the_normal(self):
        """段が法線の向きなら，面に働く応力が 0 になり，面に沿う向きには平面応力の母岩として働く．"""
        lame, shear = 1.2, 0.9
        normal = np.array([0.3, -0.5, 0.81])
        n = normal / np.linalg.norm(normal)
        t = np.cross(n, [1.0, 0.0, 0.0])
        t /= np.linalg.norm(t)
        rng = np.random.default_rng(3)
        dry, liquid = rg.crack_stiffness(lame, shear, normal), rg.crack_stiffness(lame, shear, normal, opening=0.0)
        for _ in range(5):
            strain = rng.normal(size=6)
            np.testing.assert_allclose(tensor(dry @ strain) @ n, 0.0, atol=1e-12)
            traction = tensor(liquid @ strain) @ n
            np.testing.assert_allclose(traction - (traction @ n) * n, 0.0, atol=1e-12)    # 面に沿う成分だけが 0
        stretched = tensor(dry @ strain_of(t, t))
        self.assertAlmostEqual(t @ stretched @ t, 2 * lame * shear / (lame + 2 * shear) + 2 * shear)
        full = rg.crack_stiffness(lame, shear, normal, opening=0.0, slip=0.0)
        np.testing.assert_allclose(rg.crack_stiffness(lame, shear, normal, 0.3, 0.3), 0.7 * full + 0.3 * dry, atol=1e-12)

    def test_crack_stiffness_with_a_spring(self):
        """開口にばねを入れると，法線の向きには母岩とばねを直列につないだ硬さになる．ばねが 0 なら空，十分に硬ければ液体入り．"""
        lame, shear, spring = 1.2, 0.9, 0.7
        flat = np.array([0.0, 0.0, 1.0])
        pressed = rg.crack_stiffness(lame, shear, flat, spring=spring) @ strain_of(flat, flat)
        self.assertAlmostEqual(pressed[2], (lame + 2 * shear) * spring / (lame + 2 * shear + spring))
        normal, step = np.array([0.3, -0.5, 0.81]), np.array([1.0, -2.0, 3.0])
        dry, liquid = rg.crack_stiffness(lame, shear, normal, step=step), rg.crack_stiffness(lame, shear, normal, 0.0, step=step)
        np.testing.assert_allclose(rg.crack_stiffness(lame, shear, normal, step=step, spring=0.0), dry, atol=1e-12)
        np.testing.assert_allclose(rg.crack_stiffness(lame, shear, normal, step=step, spring=1e12), liquid, atol=1e-9)
        between = rg.crack_stiffness(lame, shear, normal, step=step, spring=spring)
        self.assertGreater(np.linalg.eigvalsh(between - dry).min(), -1e-12)             # 空より硬く，液体入りより柔らかい
        self.assertGreater(np.linalg.eigvalsh(liquid - between).min(), -1e-12)

    def test_crack_cells(self):
        """クラックにする箱：数は面積 × 層の厚さに合い，段の和は法線の向きで，両側の母岩の箱は格子点を共有しない．"""
        shape, h, radius = (44, 44, 44), 0.1, 1.2
        rng = np.random.default_rng(5)
        for _ in range(3):
            normal = rng.normal(size=3)
            normal /= np.linalg.norm(normal)
            centre = h * (22 + rng.uniform(0, 1, 3))
            cells, steps, away = rg.crack_cells(shape, h, centre, normal, radius)
            self.assertAlmostEqual(len(cells) / (np.pi * (radius / h) ** 2 * np.abs(normal).sum()), 1.0, delta=0.03)
            self.assertLessEqual(away.max(), radius)
            total = steps.sum(0) / np.linalg.norm(steps.sum(0))
            self.assertGreater(total @ normal, 0.999)
            crack = np.zeros(shape, bool)
            crack.ravel()[cells] = True
            index = np.argwhere(np.ones(shape, bool))
            x = h * (index + 0.5) - centre
            height = x @ normal
            near = (np.sqrt(np.maximum((x * x).sum(1) - height ** 2, 0)) < radius - 2 * h) & (np.abs(height) < 3 * h)
            rock = near & ~crack.ravel()
            corners = np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing='ij'), -1).reshape(-1, 3)
            sides = []
            for sign in (1, -1):
                nodes = (index[rock & (sign * height > 0)][:, None, :] + corners).reshape(-1, 3)
                sides.append({tuple(node) for node in nodes})
            self.assertGreater(min(len(side) for side in sides), 100)
            self.assertFalse(sides[0] & sides[1])

    def test_scattering_by_one_crack(self):
        """粗い格子（半径あたり 6 個）で，直達波と，補正したクラックの散乱波が厳密な解に合う．

        置き方は，補正の値を決めるのに使っていない向きと位置（free1）．
        """
        reach = np.array([1.0, 2.0])
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(dg, 'FOLDER', Path(folder)):
            for way in ('none', 'dry', 'liquid'):
                dg.compute((6, 'free1', way, 'general'))
            for way in ('dry', 'liquid'):
                energy, misfit, direct = dg.compare(6, 'free1', way, 'general', reach=reach).T
                self.assertLess(direct.max(), 0.1)
                self.assertLess(np.abs(energy - 1).max(), 0.3)
                self.assertLess(misfit.max(), 0.3)
                # 記録の全体を同じ重みで数えた比較と，震源の波形を取り替えた波形のままの比較
                case = dg.Case(6, 'free1', way, 'general')
                energy, misfit, direct = dg.whole(case, reach).T
                self.assertLess(np.abs(energy - 1).max(), 0.3)
                self.assertLess(misfit.max(), 0.3)
                self.assertLess(np.abs(direct - 1).max(), 0.1)
                misfit, energy, direct = dg.pulse_fit(case, 1.4)
                self.assertLess(misfit, 0.3)
                self.assertLess(abs(energy - 1), 0.2)
                self.assertLess(direct, 0.1)


if __name__ == '__main__':
    unittest.main()
