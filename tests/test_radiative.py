import unittest
import warnings

import numpy as np

from crackscatter import Dry, Family, Fluid, FluidFilled, Rock, coherent_wave
from crackscatter.envelope import direct, scattered_mean
from crackscatter.radiative import _deposit, energy_envelope, energy_velocity, random_walk
from crackscatter.transport import EnergyTransport, ModeTransport, energy_transport

UNIT = Rock(3 ** 0.5, 1.0, 1.0)         # クラックの半長 1，S波の速度 1 を単位にした母岩
DRY = Family(0.1, 2.0, Dry())
FREQ = 2.0 / (2 * np.pi)                # S波の波数 × 半長 = 2


def quiet(function, *args, **options):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return function(*args, **options)


def simple(velocity, mean_free_path, absorption_length=np.inf, n_angles=48):
    """等方散乱で，P波と S波が互いに変わらない媒質．引数は (P, S) の組，または周波数ごとのその並び．"""
    velocity, free, absorbed = (np.broadcast_to(np.asarray(v, float), np.broadcast_shapes(np.shape(velocity), (1, 2)))
                                for v in (velocity, mean_free_path, absorption_length))
    angle = 2 * np.pi * (np.arange(n_angles) + 0.5) / n_angles
    pattern = np.zeros((len(velocity), 2, 2, n_angles))
    for i in (0, 1):
        pattern[:, i, i] = 1 / (2 * np.pi * free[:, i, None])
    freq = np.ones(len(velocity))
    P, S = (ModeTransport(freq, velocity[:, i], free[:, i], free[:, i], np.full(len(velocity), np.inf), absorbed[:, i])
            for i in (0, 1))
    return EnergyTransport(P, S, velocity[:, 1] * free[:, 1] / 2, np.ones(len(velocity)), angle, pattern)


def tiling(reach, width):
    """原点から reach までをすき間なく覆うリング．戻り値は (半径, 面積, 半径の 2 乗の平均)．"""
    inner = np.arange(0, reach, width)
    outer = inner + width
    return (inner + outer) / 2, np.pi * (outer ** 2 - inner ** 2), (inner ** 2 + outer ** 2) / 2


def straight(ring, edges, zones, absorption_time):
    """散乱されずにまっすぐ進む粒が，リング ring = (内側, 外側) に作るエネルギー密度（式）．

    zones は，粒が順に通る区間 (内側の半径, 外側の半径, 速さ, 吸収の距離) の並び．
    """
    total, entered, weight = np.zeros(len(edges) - 1), 0.0, 1.0
    for inside, outside, speed, absorbed in zones:
        rate = 1 / absorption_time + speed / absorbed
        low, high = max(inside, ring[0]), min(outside, ring[1])
        if high > low:
            start, stop = entered + (low - inside) / speed, entered + (high - inside) / speed
            first, last = np.maximum(start, edges[:-1]), np.minimum(stop, edges[1:])
            part = weight * (np.exp(-rate * (first - entered)) - np.exp(-rate * (last - entered))) / rate
            total += np.where(last > first, part, 0.0)
        weight *= np.exp(-rate * (outside - inside) / speed)
        entered += (outside - inside) / speed
    return total / (np.pi * (ring[1] ** 2 - ring[0] ** 2)) / np.diff(edges)


class TallyTest(unittest.TestCase):
    def test_time_spent_in_rings(self):
        """まっすぐ進む粒がリングの中で過ごす時間が，経路を細かく刻んで数えた値と一致する．"""
        rng = np.random.default_rng(1)
        n, pieces = 60, 20_000
        x, z = rng.uniform(-3, 3, (2, n))
        heading = rng.uniform(0, 2 * np.pi, n)
        dx, dz = np.sin(heading), np.cos(heading)
        start, speed, length = rng.uniform(0, 2, n), rng.uniform(0.5, 2, n), rng.uniform(0.2, 9, n)
        weight, decay, mode = rng.uniform(0.5, 1.5, n), rng.uniform(0, 0.5, n), rng.integers(0, 2, n)
        inner, outer = np.array([0.0, 0.9, 1.2, 2.5, 4.0]), np.array([0.4, 1.3, 1.9, 3.5, 4.2])    # 重なりとすき間を含む
        edges = np.array([0.5, 1.0, 1.7, 3.0, 6.0])
        tally = np.zeros((2, len(inner), len(edges) - 1))
        _deposit(tally, mode, x, z, dx, dz, start, speed, length, weight, decay, inner, outer, edges)
        way = (np.arange(pieces) + 0.5) / pieces * length[:, None]
        radius = np.hypot(x[:, None] + way * dx[:, None], z[:, None] + way * dz[:, None])
        time = start[:, None] + way / speed[:, None]
        amount = weight[:, None] * np.exp(-decay[:, None] * way / speed[:, None]) * (length / speed / pieces)[:, None]
        counted = np.zeros_like(tally)
        for j in range(len(inner)):
            for k in range(len(edges) - 1):
                inside = (radius >= inner[j]) & (radius < outer[j]) & (time >= edges[k]) & (time < edges[k + 1])
                np.add.at(counted[:, j, k], mode, (amount * inside).sum(1))
        self.assertGreater((tally > 0).mean(), 0.5)
        np.testing.assert_allclose(tally, counted, atol=2e-4 * tally.max())

    def test_without_scattering(self):
        """散乱がなければ，速度の違う区間と 2 種類の吸収を通ったあとのエネルギー密度が式と一致する．"""
        speed, absorbed, outside = (2.0, 1.1), (7.0, 4.0), (2.4, 1.3)
        clear, region, tau = 1.5, 9.0, 30.0
        radii, edges = np.array([12.0, 0.8, 9.1, 5.0, 1.6]), np.linspace(0, 14, 57)    # 境目をまたぐリングを含む．順不同
        result = random_walk(simple(speed, np.inf, absorbed), radii, edges, None, region, 0.3, 64,
                             absorption_time=tau, clear_radius=clear, ring_width=0.5, outside_velocity=outside)
        for i, (values, share) in enumerate(((result.P, 0.3), (result.S, 0.7))):
            zones = [(0.0, clear, outside[i], np.inf), (clear, region, speed[i], absorbed[i]),
                     (region, 1e3, outside[i], np.inf)]
            for j, r in enumerate(radii):
                expected = share * straight((r - 0.25, r + 0.25), edges, zones, tau)
                self.assertGreater(expected.max(), 0)
                np.testing.assert_allclose(values[j], expected, rtol=1e-9, atol=1e-15)
        self.assertLess(result.total_error.max(), 1e-12)


class IsotropicTest(unittest.TestCase):
    def test_matches_formula(self):
        """波が 1 種類で等方散乱のとき，Paasschens (1997) の式（crackscatter.envelope）と一致する．"""
        velocity, free, tau = 1.3, 2.0, 9.0
        radii, edges = np.array([2.0, 5.0]), np.linspace(0, 16, 33)
        medium = simple(velocity, free)
        for share in (0.0, 1.0):                                        # S波だけ，P波だけ
            result = random_walk(medium, radii, edges, p_share=share, n=80_000, seed=2, absorption_time=tau,
                                 ring_width=0.2)
            values, empty = (result.P, result.S) if share else (result.S, result.P)
            self.assertEqual(empty.max(), 0.0)
            for j, r in enumerate(radii):
                later = edges[:-1] > (r + 0.1) / velocity + 0.5                # 直達波が通り過ぎたあと
                formula = scattered_mean(r, edges[:-1], edges[1:], velocity, free, tau)
                self.assertAlmostEqual(values[j, later].sum() / formula[later].sum(), 1.0, delta=0.02)
                whole = (values[j] * np.diff(edges)).sum()
                expected = direct(r, velocity, free, tau) + (formula * np.diff(edges)).sum()
                self.assertAlmostEqual(whole / expected, 1.0, delta=0.01)
                self.assertLess(np.abs(values[j] - formula)[later].max(), 4 * result.total_error[j, later].max())

    def test_band_average(self):
        """周波数ごとに散乱の強さが違うとき，重みをつけた平均になる．"""
        velocity, free, weights = [(1.0, 1.0), (1.2, 1.2)], [(1.5, 1.5), (4.0, 4.0)], np.array([1.0, 3.0])
        radii, edges = np.array([3.0]), np.linspace(0, 12, 25)
        result = random_walk(simple(velocity, free), radii, edges, weights, p_share=0.0, n=80_000, seed=4,
                             ring_width=0.3)
        formula = sum(w * scattered_mean(3.0, edges[:-1], edges[1:], v[1], f[1], np.inf)
                      for w, v, f in zip(weights / weights.sum(), velocity, free))
        later = edges[:-1] > 3.3
        self.assertAlmostEqual(result.S[0, later].sum() / formula[later].sum(), 1.0, delta=0.03)
        whole = (result.S[0] * np.diff(edges)).sum()
        expected = (formula * np.diff(edges)).sum() + sum(w * direct(3.0, v[1], f[1], np.inf) for w, v, f
                                                          in zip(weights / weights.sum(), velocity, free))
        self.assertAlmostEqual(whole / expected, 1.0, delta=0.02)


class CrackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.medium = quiet(energy_transport, UNIT, DRY, FREQ)
        cls.speed = np.array([cls.medium.P.velocity[0], cls.medium.S.velocity[0]])

    def test_unbounded(self):
        """エネルギーが保存し，P波と S波の割合が変換の強さから決まる速さでつり合いに近づき，広がりが拡散になる．"""
        medium, edges = self.medium, np.linspace(0, 96, 97)
        radii, area, square = tiling(self.speed.max() * 96 + 2, 2.0)
        result = random_walk(medium, radii, edges, p_share=1.0, n=40_000, seed=3, ring_width=2.0)
        p_energy, energy = (result.P * area[:, None]).sum(0), (result.total * area[:, None]).sum(0)
        np.testing.assert_allclose(energy, 1.0, rtol=1e-9)
        rate = self.speed[0] / medium.P.conversion_length[0] + self.speed[1] / medium.S.conversion_length[0]
        settled = 1 / (1 + medium.s_to_p_energy[0])
        fading = (np.exp(-rate * edges[:-1]) - np.exp(-rate * edges[1:])) / (rate * np.diff(edges))
        np.testing.assert_allclose(p_energy, settled + (1 - settled) * fading, atol=0.012)
        self.assertAlmostEqual(p_energy[48:].mean() / settled, 1.0, delta=0.02)
        spread = (result.total * (area * square)[:, None]).sum(0)
        growth = np.polyfit(result.time[48:], spread[48:], 1)[0]
        self.assertAlmostEqual(growth / (4 * medium.diffusivity[0]), 1.0, delta=0.06)

    def test_finite_region(self):
        """クラックが円の中だけにあるとき，外に出たエネルギーは戻らず，中のエネルギーは拡散の式に近い速さで減る．"""
        medium, radius, edges = self.medium, 20.0, np.linspace(0, 120, 61)
        radii, area, _ = tiling(UNIT.vp * 120 + 2, 2.0)
        result = random_walk(medium, radii, edges, None, radius, 0.25, 24_000, seed=5, ring_width=2.0,
                             outside_velocity=(UNIT.vp, UNIT.vs))
        energy = result.total * area[:, None]
        np.testing.assert_allclose(energy.sum(0), 1.0, rtol=1e-9)
        inside = energy[radii < radius].sum(0)
        self.assertTrue((np.diff(inside[5:]) < 0).all())
        share = np.array([1, medium.s_to_p_energy[0]]) / (1 + medium.s_to_p_energy[0])
        transport = 2 * medium.diffusivity[0] / (share * self.speed).sum()
        expected = medium.diffusivity[0] * (2.405 / (radius + 0.82 * transport)) ** 2
        late = (inside < 0.3) & (inside > 0.03)
        measured = -np.polyfit(result.time[late], np.log(inside[late]), 1)[0]
        self.assertAlmostEqual(measured / expected, 1.0, delta=0.15)
        # 円の外のリングには，P波が円を出てからまっすぐ届く時刻より前にエネルギーが来ない
        far = np.argmin(np.abs(radii - 61.0))
        arrival = radius / self.speed[0] + (radii[far] - 1.0 - radius) / UNIT.vp
        self.assertEqual(result.total[far, edges[1:] < arrival].max(), 0.0)
        self.assertGreater(result.total[far].max(), 0.0)

    def test_several_regions(self):
        """円の半径を並びで与えると，同じ粒から，半径ごとに計算し直したのと同じ量が求まる．"""
        medium, edges = self.medium, np.linspace(0, 120, 61)
        radii, area, _ = tiling(14.0, 2.0)                              # どのリングも，最も小さい円の中にある
        options = dict(ring_width=2.0, clear_radius=1.5, outside_velocity=(UNIT.vp, UNIT.vs))
        regions = [20.0, 16.0, 30.0]
        many = random_walk(medium, radii, edges, None, regions, 0.25, 60_000, seed=5, **options)
        self.assertEqual(len(many), 3)
        # 最も大きい半径の結果は，その半径だけを与えた計算と粒の動きが同じなので，丸めの範囲で一致する
        top = random_walk(medium, radii, edges, None, 30.0, 0.25, 60_000, seed=5, **options)
        for name in ('P', 'S', 'P_error', 'S_error', 'total_error'):
            np.testing.assert_allclose(getattr(many[2], name), getattr(top, name), rtol=1e-10, atol=1e-18)
        single = random_walk(medium, radii, edges, None, 20.0, 0.25, 60_000, seed=5, **options)
        alone = random_walk(medium, radii, edges, None, [20.0], 0.25, 60_000, seed=5, **options)
        np.testing.assert_array_equal(alone[0].total, single.total)
        # 小さい半径の結果は，別の乱数でその半径だけを計算したものと，乱数による誤差の範囲で合う
        late = edges[1:] > 40
        inside = [(result.total * area[:, None]).sum(0)[late].sum() for result in many]
        for k in (0, 1):
            other = random_walk(medium, radii, edges, None, regions[k], 0.25, 60_000, seed=6, **options)
            self.assertAlmostEqual(inside[k] / (other.total * area[:, None]).sum(0)[late].sum(), 1.0, delta=0.04)
        # 円が小さいほど，外へ逃げる分だけ中に残るエネルギーが少ない
        self.assertLess(inside[1], 0.8 * inside[0])
        self.assertLess(inside[0], 0.8 * inside[2])
        self.assertTrue((many[1].total <= many[0].total + 1e-15).all())
        self.assertTrue((many[0].total <= many[2].total + 1e-15).all())
        endless = random_walk(medium, radii, edges, None, [16.0, np.inf], 0.25, 6_000, seed=5, **options)
        whole = random_walk(medium, radii, edges, None, None, 0.25, 6_000, seed=5, **options)
        np.testing.assert_allclose(endless[1].total, whole.total, rtol=1e-10, atol=1e-18)
        with self.assertRaises(ValueError):                             # リングが，最も小さい円の外にある
            random_walk(medium, radii, edges, None, [10.0, 30.0], 0.25, 100, seed=5, ring_width=2.0)

    def test_absorption_by_filling(self):
        """中身の粘性による吸収があるとき，P波と S波のエネルギーが，変換と吸収の割合から決まる式どおりに減る．"""
        family = Family(0.1, 2.0, FluidFilled(Fluid(1.0, 1.0, 0.01), aperture=0.2))
        medium = quiet(energy_transport, UNIT, family, FREQ)
        speed = np.array([medium.P.velocity[0], medium.S.velocity[0]])
        absorb = speed / np.array([medium.P.absorption_length[0], medium.S.absorption_length[0]])
        convert = speed / np.array([medium.P.conversion_length[0], medium.S.conversion_length[0]])
        change = np.array([[-absorb[0] - convert[0], convert[1]], [convert[0], -absorb[1] - convert[1]]])
        edges = np.linspace(0, 40, 21)
        radii, area, _ = tiling(speed.max() * 40 + 2, 2.0)
        result = quiet(energy_envelope, UNIT, family, FREQ, None, radii, edges, None, 0.5, 30_000, 9, ring_width=2.0,
                       speed='phase')
        measured = np.array([(result.P * area[:, None]).sum(0), (result.S * area[:, None]).sum(0)])
        # d(E_P, E_S)/dt = change (E_P, E_S) の解を，時間の区間ごとに平均する
        rates, vectors = np.linalg.eig(change)
        grow = (np.exp(np.outer(edges[1:], rates)) - np.exp(np.outer(edges[:-1], rates))) / rates
        expected = (vectors @ (grow / np.diff(edges)[:, None] * np.linalg.solve(vectors, [0.5, 0.5])).T).real
        self.assertLess(expected[:, -1].sum(), 0.6)                     # 吸収がはっきり効く条件になっている
        np.testing.assert_allclose(measured, expected, atol=0.008)

    def test_energy_velocity(self):
        """エネルギーが進む速さは，長い波では平均的な波の速度，短い波では母岩の速度になり，母岩の速度を超えない．"""
        freqs = np.array([0.1, 1.0, 6.0]) / (2 * np.pi)
        for filling in (Dry(), FluidFilled(Fluid(1.0, 1.0, 0.01), aperture=0.2)):
            family = Family(0.1, 2.0, filling)
            speed, wave = quiet(energy_velocity, UNIT, family, freqs), quiet(coherent_wave, UNIT, family, freqs)
            phase = np.stack([wave.P.velocity, wave.S.velocity], -1)
            self.assertEqual(speed.shape, (3, 2))
            self.assertTrue((speed <= [UNIT.vp, UNIT.vs]).all())
            np.testing.assert_allclose(speed[0], phase[0], rtol=0.01)
            self.assertLess(speed[0, 1], 0.95 * UNIT.vs)                # 長い波でははっきり遅い
            self.assertTrue((speed[1] > phase[1]).all())                # その間では位相速度より速い
            np.testing.assert_allclose(speed[2], [UNIT.vp, UNIT.vs], rtol=0.02)

    def test_entry_from_crack_model(self):
        """クラックのモデルから直接求めた結果が，energy_transport を経た計算と同じになる．リングの順序によらない．"""
        radii, edges = np.array([12.0, 6.0, 44.0]), np.linspace(0, 32, 33)
        freqs, weights = np.array([0.8, 1.0, 1.25]) * FREQ, [1.0, 2.0, 1.0]
        medium = quiet(energy_transport, UNIT, DRY, freqs)
        for speed, velocity in (('phase', None), ('group', quiet(energy_velocity, UNIT, DRY, freqs))):
            first = quiet(energy_envelope, UNIT, DRY, freqs, weights, radii, edges, 40.0, 0.25, 6_000, 7,
                          clear_radius=1.5, speed=speed)
            second = random_walk(medium, radii[::-1], edges, weights, 40.0, 0.25, 6_000, 7, clear_radius=1.5,
                                 velocity=velocity, outside_velocity=(UNIT.vp, UNIT.vs))
            self.assertEqual(first.P.shape, (3, 32))
            self.assertAlmostEqual(first.ring_width, 0.6)
            for name in ('P', 'S', 'P_error', 'S_error', 'total_error'):
                np.testing.assert_allclose(getattr(first, name), getattr(second, name)[::-1], rtol=1e-10, atol=1e-18)
            self.assertTrue((first.total[:, -1] > 0).all())
        with self.assertRaises(ValueError):
            random_walk(self.medium, radii, edges, None, 1.0, clear_radius=1.5)


if __name__ == '__main__':
    unittest.main()
