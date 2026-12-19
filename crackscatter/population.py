"""クラックの集まり：長さの分布，向き，密度と，重ならない配置の生成．

座標は x が水平，z が鉛直上向き．クラックの角度は x 軸から反時計回りに測る（0 度で水平）．
密度は 2 次元のクラック密度 ε = Σa²/面積（a は半長）．
"""
from dataclasses import dataclass, field

import numpy as np

from .media import Dry


@dataclass(frozen=True)
class PowerLaw:
    """長さ L の本数が L^-exponent に比例する分布（shortest <= L <= longest）．"""

    shortest: float
    longest: float
    exponent: float

    def classes(self, n=48):
        """理論で使う代表の長さと，それぞれが密度に占める割合．"""
        x, w = np.polynomial.legendre.leggauss(n)
        log_ratio = np.log(self.longest / self.shortest)
        length = self.shortest * np.exp(log_ratio * (x + 1) / 2)
        share = w * length ** (3 - self.exponent)
        return length, share / share.sum()

    def _moment(self, k):
        """∫L^(k-exponent) dL"""
        q = k + 1 - self.exponent
        if abs(q) < 1e-9:
            return np.log(self.longest / self.shortest)
        return (self.longest ** q - self.shortest ** q) / q

    def mean_square(self):
        return self._moment(2) / self._moment(0)

    def sample(self, n, rng):
        """n 本の長さ．分布を n 等分して 1 本ずつ引くので，密度のばらつきが小さい．"""
        u, q = (np.arange(n) + rng.random(n)) / n, 1 - self.exponent
        if abs(q) < 1e-9:
            return self.shortest * (self.longest / self.shortest) ** u
        return (self.shortest ** q + u * (self.longest ** q - self.shortest ** q)) ** (1 / q)


@dataclass(frozen=True)
class Family:
    """密度，長さ，中身，向きの決まり方が同じクラックの集まり．

    length : 長さ [m]（一定値）または PowerLaw
    angle  : None ならランダムな向き．数値ならその角度 [度] に揃う
    spread : 角度のばらつき（標準偏差 [度]）．angle を与えたときだけ使う
    """

    density: float
    length: object
    filling: object = field(default_factory=Dry)
    angle: float | None = None
    spread: float = 0.0

    def classes(self):
        """半長と，その密度の組．

        流体の入ったクラックは決まった長さで鋭く共鳴するので，代表の長さを細かく取る．
        """
        if isinstance(self.length, PowerLaw):
            length, share = self.length.classes(240 if getattr(self.filling, 'flow', False) else 48)
            return length / 2, self.density * share
        return np.array([self.length / 2]), np.array([self.density])

    def orientations(self, n=24):
        """角度 [rad] と重み．"""
        if self.angle is None:
            return (np.arange(n) + 0.5) * np.pi / n, np.full(n, 1 / n)
        if self.spread == 0:
            return np.array([np.radians(self.angle)]), np.ones(1)
        u = np.linspace(-4, 4, n + 1)
        w = np.exp(-u * u / 2)
        return np.radians(self.angle + self.spread * u), w / w.sum()

    def sample(self, area, rng):
        """面積 area に入る本数だけ，半長と角度を引く．"""
        power = isinstance(self.length, PowerLaw)
        mean_square = self.length.mean_square() if power else self.length ** 2
        n = int(round(self.density * area / (mean_square / 4)))
        length = self.length.sample(n, rng) if power else np.full(n, float(self.length))
        if self.angle is None:
            angle = rng.uniform(0, np.pi, n)
        else:
            angle = np.radians(rng.normal(self.angle, self.spread, n))
        return length / 2, angle


def as_families(population):
    return (population,) if isinstance(population, Family) else tuple(population)


@dataclass
class CrackSet:
    """配置の決まったクラック．angle は rad，filling は中身の一覧で kind がその番号．"""

    x: np.ndarray
    z: np.ndarray
    angle: np.ndarray
    half_length: np.ndarray
    filling: list
    kind: np.ndarray

    def __len__(self):
        return len(self.x)

    @property
    def tangent(self):
        return np.array([np.cos(self.angle), np.sin(self.angle)])

    def ends(self):
        """両端の座標．形は (2 端, xz, 本数)．"""
        centre, reach = np.array([self.x, self.z]), self.half_length * self.tangent
        return np.array([centre - reach, centre + reach])

    def density(self, area):
        return np.sum(self.half_length ** 2) / area


def point_segment_distance(px, pz, x, z, tx, tz, a):
    """点と線分（中心 x, z，方向 t，半長 a）の距離．"""
    dx, dz = px - x, pz - z
    s = np.clip(dx * tx + dz * tz, -a, a)
    return np.hypot(dx - s * tx, dz - s * tz)


def segment_gap(p, q):
    """線分同士の最短距離．p, q は (x, z, tx, tz, a) の組で，交わっていれば 0．"""
    gap = np.inf
    for (x, z, tx, tz, a), other in ((p, q), (q, p)):
        for end in (-1, 1):
            gap = np.minimum(gap, point_segment_distance(x + end * a * tx, z + end * a * tz, *other))
    x1, z1, tx1, tz1, a1 = p
    x2, z2, tx2, tz2, a2 = q
    cross = tx1 * tz2 - tz1 * tx2
    parallel = np.abs(cross) < 1e-12           # 平行なら，重なりは端点の距離で分かる
    cross = np.where(parallel, 1.0, cross)
    dx, dz = x2 - x1, z2 - z1
    s1, s2 = (dx * tz2 - dz * tx2) / cross, (dx * tz1 - dz * tx1) / cross
    return np.where(~parallel & (np.abs(s1) < a1) & (np.abs(s2) < a2), 0.0, gap)


def random_cracks(population, box, seed=0, gap=0.1, weight=None, max_tries=3000):
    """box = (xmin, xmax, zmin, zmax) の中に，互いに交わらないようにクラックをランダムに置く．

    gap    : 最短距離の下限．2 本のうち短い方の半長に対する比
    weight : 0 から 1 を返す関数 weight(x, z)．場所によって密集させたいときに使う．
             密度の指定は box 全体の平均のままなので，weight の大きい場所の密度はそれより高くなる．
             重なって置けないときは近くで置き場所を探すので，密集の度合いはおおむね保たれる
    """
    rng = np.random.default_rng(seed)
    x0, x1, z0, z1 = box
    families = as_families(population)
    drawn = [(a, th, i) for i, f in enumerate(families)
             for a, th in zip(*f.sample((x1 - x0) * (z1 - z0), rng))]
    drawn.sort(key=lambda c: -c[0])     # 長いものから置く
    n = len(drawn)
    a = np.array([c[0] for c in drawn])
    th = np.array([c[1] for c in drawn])
    kind = np.array([c[2] for c in drawn], int)
    tx, tz, x, z = np.cos(th), np.sin(th), np.empty(n), np.empty(n)
    for i in range(n):
        local = 0
        for _ in range(max_tries):
            if local:
                px, pz = rng.normal((px, pz), a[i])
                local -= 1
                if not (x0 <= px <= x1 and z0 <= pz <= z1):
                    continue
            else:
                px, pz = rng.uniform(x0, x1), rng.uniform(z0, z1)
                if weight is not None:
                    if rng.random() > weight(px, pz):
                        continue
                    local = 30
            close = np.hypot(x[:i] - px, z[:i] - pz) < a[:i] + (1 + gap) * a[i]
            others = [v[:i][close] for v in (x, z, tx, tz, a)]
            if not close.any() or np.all(segment_gap((px, pz, tx[i], tz[i], a[i]), others) >= gap * a[i]):
                x[i], z[i] = px, pz
                break
        else:
            raise RuntimeError(f'{n} 本のうち {i} 本で置き場所がなくなりました．密度か gap を下げてください')
    return CrackSet(x, z, th, a, [f.filling for f in families], kind)
