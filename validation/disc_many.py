"""円盤状のクラック（半径 1）を何枚か置いたときの，点の力から出た波の解（境界積分法）．クラックどうしの相互作用をすべて含む．

クラック 1 枚の解（validation/disc_point.py）と同じ展開の関数で，全部のクラックの面のずれを表す．クラック i の面には，
震源からの波の応力に加えて，ほかのクラックのずれが出す波の応力が働く．これを展開の関数に射影すると，1 つの周波数に
ついて 1 つの連立方程式になる：
    A a_i − Σ_{j≠i} C_ij a_j = b_i
a_i はクラック i のずれの展開の係数，A は 1 枚のクラックの行列（自分のずれが自分の面に作る応力と，中身のばね），
C_ij はクラック j のずれがクラック i の面に作る応力，b_i は震源からの波の応力である．C_ij は，弾性波の式（力による
変位の 2 階微分）を面の積分点で足し合わせて作り，近い組ほど積分点を増やす．C_ij は中身によらないので，1 つの周波数で
1 回作れば，中身を替えた計算に使い回せる．

クラックは互いに交わらないこと．近づくほど，展開の次数（highest）と積分点（LEVELS）を増やす必要がある．既定の値は，
隙間が半径の 0.33 倍以上の並びで確かめた（tests/test_disc_many.py）．

長さの単位はクラックの半径，応力の単位は剛性率，時間の因子は exp(-iωt)．係数の並びは，クラックごとに
（開口，D+，D-）の順で，それぞれ展開の関数（functions）の数だけある．D± = Dx ± iDy は面に沿うずれ．
"""
import numpy as np
from scipy.linalg import lu_factor, lu_solve

from crackscatter.disc.single import overlap
from validation.disc_point import DiscSolution, disc_nodes, force_gradient, moment_displacement, shapes

PAD, LEAST = 4, 6                   # 展開の最高次 l は，S波の波数 × 半径 + PAD と LEAST の大きい方
# 相互作用の積分点：(隙間の下限, 動径方向の点数)．隙間がこの値以上の組に，その点数を使う
LEVELS = ((2.0, 6), (1.0, 8), (0.3, 12), (0.0, 20))
PAIRS = 400_000                     # 一度に計算する積分点の組の数（メモリの節約）


def frames(normals):
    """クラックごとの座標軸．形は (クラック, 3, 3) で，行は順に，面に沿う 2 つの向きと法線．"""
    n = np.atleast_2d(np.asarray(normals, float))
    n = n / np.linalg.norm(n, axis=1)[:, None]
    helper = np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    first = np.cross(helper, n)
    first /= np.linalg.norm(first, axis=1)[:, None]
    return np.stack([first, np.cross(n, first), n], 1)


def to_disc(points, centre, normal):
    """点の並び（形は (点, 3)）から，半径 1 の円盤までの距離．"""
    rel = points - centre
    height = rel @ normal
    away = np.sqrt(np.maximum(np.einsum('ia,ia->i', rel, rel) - height ** 2, 0.0))
    return np.hypot(height, np.maximum(away - 1.0, 0.0))


def rim(centre, frame, count=360):
    t = 2 * np.pi * np.arange(count) / count
    return centre + np.cos(t)[:, None] * frame[0] + np.sin(t)[:, None] * frame[1]


def gap(centre, frame, other_centre, other_frame):
    """交わらない 2 枚の円盤の最短距離．どちらかの縁の点から相手の面までの距離の最小（縁は 1 度刻み）．"""
    return min(to_disc(rim(centre, frame), other_centre, other_frame[2]).min(),
               to_disc(rim(other_centre, other_frame), centre, frame[2]).min())


def intersects(centre, normal, centres, normals):
    """円盤 (centre, normal) が，円盤の並び (centres, normals) のそれぞれと交わるか．2 つの面の交線の上で，弦が重なるかを見る．"""
    line = np.cross(normal, normals)
    size = np.einsum('ia,ia->i', line, line)
    ok = size > 1e-12
    size = np.where(ok, size, 1.0)
    height, heights = normal @ centre, np.einsum('ia,ia->i', normals, centres)
    foot = (height * np.cross(normals, line) + heights[:, None] * np.cross(line, normal)) / size[:, None]
    along = line / np.sqrt(size)[:, None]
    one, two = np.einsum('ia,ia->i', centre - foot, along), np.einsum('ia,ia->i', centres - foot, along)
    half = lambda c, t: 1 - (np.einsum('ia,ia->i', c - foot, c - foot) - t ** 2)
    first, second = half(centre, one), half(centres, two)
    both = ok & (first > 0) & (second > 0)
    return both & (np.abs(one - two) < np.sqrt(np.maximum(first, 0)) + np.sqrt(np.maximum(second, 0)))


def functions(highest):
    """展開の関数の並び：(方位角の次数 p, l = |p| + 2n + 1)．l が highest 以下のものを，p の小さい順に並べる．"""
    counts = [(p, (highest - abs(p) - 1) // 2 + 1) for p in range(1 - highest, highest)]
    return (np.concatenate([np.full(count, p) for p, count in counts]),
            np.concatenate([abs(p) + 1 + 2 * np.arange(count) for p, count in counts]))


class _Nodes:
    """面の積分点と，そこでの展開の関数．left は応力を射影する重み，right はずれの係数から積分点の値 × 重みを作る．"""

    def __init__(self, highest, radial):
        r, theta, self.weight = disc_nodes(radial)
        self.plane = np.stack([r * np.cos(theta), r * np.sin(theta)], 1)
        values = np.concatenate([shapes(p, highest, r) * np.exp(1j * p * theta) for p in range(1 - highest, highest)])
        self.left = values.conj() * self.weight / (2 * np.pi)
        self.right = values * self.weight

    def points(self, centres, axes):
        """クラックごとの積分点の位置．形は (クラック, 点, 3)．"""
        return centres[:, None, :] + np.einsum('qa,nab->nqb', self.plane, axes[:, :2])


def _radial(k, distance):
    """((1/R) d/dR)^n (exp(ikR)/R) の n = 1, 2, 3, 4．"""
    z = 1j * k * distance
    e, z2, r2 = np.exp(z), z * z, distance * distance
    r3 = r2 * distance
    r5 = r3 * r2
    r7 = r5 * r2
    return (e * (z - 1) / r3, e * (z2 - 3 * z + 3) / r5, e * (z2 * z - 6 * z2 + 15 * z - 15) / r7,
            e * (z2 * z2 - 10 * z2 * z + 45 * z2 - 105 * z + 105) / (r7 * r2))


def _tensors(directions, normals, lame):
    """ずれ（または応力を測る向き）d と法線 n から作るテンソル λ (d·n) δ + d n + n d．directions の形は (クラック, 3, 3)．"""
    along = np.einsum('nia,na->ni', directions, normals)
    outer = directions[..., :, None] * normals[:, None, None, :]
    return lame * along[..., None, None] * np.eye(3) + outer + outer.swapaxes(-1, -2)


def traction_kernel(separation, tests, trials, kp, ks):
    """モーメント（テンソル trials）を置いた点から separation だけ離れた点での応力を，テンソル tests で測った値．

    力による変位 G の 2 階微分から，−S_kl M_ab ∂_l ∂_b G_ka．separation の形は (組, 受ける点, 出す点, 3)，tests と trials は
    (組, 3, 3, 3)（成分ごとのテンソル）．戻り値の形は (組, 3, 3, 受ける点, 出す点)．
    """
    distance = np.sqrt(np.einsum('cqra,cqra->cqr', separation, separation))
    s, p = _radial(ks, distance), _radial(kp, distance)
    d2, d3, d4 = ((s[n] - p[n]) / ks ** 2 for n in (1, 2, 3))
    a1, a3 = s[0] + 2 * d2, s[1] + 4 * d3
    pushed_s = np.einsum('cikl,cqrl->ciqrk', tests, separation)
    pushed_m = np.einsum('cikl,cqrl->ciqrk', trials, separation)
    twice_s = np.einsum('ciqrk,cqrk->ciqr', pushed_s, separation)
    twice_m = np.einsum('ciqrk,cqrk->ciqr', pushed_m, separation)
    both = np.einsum('cikl,cjkl->cij', tests, trials)
    trace_s, trace_m = np.einsum('cikk->ci', tests), np.einsum('cikk->ci', trials)
    out = np.empty((len(separation), 3, 3) + distance.shape[1:], complex)
    for i in range(3):
        for j in range(3):
            dot = np.einsum('cqrk,cqrk->cqr', pushed_s[:, i], pushed_m[:, j])
            out[:, i, j] = (both[:, i, j, None, None] * a1 + (trace_s[:, i] * trace_m[:, j])[:, None, None] * d2 + dot * a3
                            + (trace_s[:, i, None, None] * twice_m[:, j] + trace_m[:, j, None, None] * twice_s[:, i]) * d3
                            + twice_s[:, i] * twice_m[:, j] * d4)
    return -out / (4 * np.pi)


class Coupled:
    """1 つの周波数での，クラック全部の連立方程式．

    centres, normals : クラックの中心と法線．形は (クラック, 3)
    kp, ks           : 母岩の波数 × 半径（複素数でもよい）
    highest          : 展開の最高次 l．None なら ks から決める
    levels           : 相互作用の積分点の数（LEVELS と同じ形）．空にすると相互作用を入れない（1 枚ずつの散乱の和になる）
    """

    def __init__(self, centres, normals, kp, ks, highest=None, levels=LEVELS):
        self.centres = np.atleast_2d(np.asarray(centres, float))
        self.axes = frames(normals)
        self.count = len(self.centres)
        self.kp, self.ks = kp, ks
        self.lame = (ks / kp) ** 2 - 2
        self.highest = highest or max(int(np.ceil(abs(ks))) + PAD, LEAST)
        self.order, self.index = functions(self.highest)
        self.size = len(self.order)
        first, second, normal = self.axes[:, 0], self.axes[:, 1], self.axes[:, 2]
        # 応力を測る向き（法線，x + iy，x − iy）と，係数 1 のずれの向き（開口，D+，D−）
        self.tests = _tensors(np.stack([normal, first + 1j * second, first - 1j * second], 1), normal, self.lame)
        self.trials = _tensors(np.stack([normal, (first - 1j * second) / 2, (first + 1j * second) / 2], 1), normal, self.lame)
        self._single = DiscSolution(kp, ks, highest=self.highest, radial=2)
        self._made = {}
        self.gaps = np.full((self.count, self.count), np.inf)
        for i in range(self.count if levels else 0):
            for j in range(i + 1, self.count):
                if np.linalg.norm(self.centres[i] - self.centres[j]) < 2 + levels[0][0]:
                    self.gaps[i, j] = self.gaps[j, i] = gap(self.centres[i], self.axes[i], self.centres[j], self.axes[j])
        self.coupling = self._assemble(levels)

    def _nodes(self, radial):
        if radial not in self._made:
            self._made[radial] = _Nodes(self.highest, radial)
        return self._made[radial]

    def _assemble(self, levels):
        """C_ij を並べた行列．対角のブロック（自分自身）は 0．"""
        width = 3 * self.size
        out = np.zeros((self.count * width, self.count * width), complex)
        i, j = np.nonzero(~np.eye(self.count, dtype=bool))
        gaps = self.gaps[i, j]
        for which, (low, radial) in enumerate(levels):
            chosen = gaps >= low                       # 遠くて隙間を測っていない組（inf）は，最初の段に入る
            if which:
                chosen &= gaps < levels[which - 1][0]
            use = np.flatnonzero(chosen)
            if len(use) == 0:
                continue
            nodes = self._nodes(radial)
            points = nodes.points(self.centres, self.axes)
            batch = max(1, int(PAIRS / len(nodes.weight) ** 2))
            for start in range(0, len(use), batch):
                a, b = i[use[start:start + batch]], j[use[start:start + batch]]
                kernel = traction_kernel(points[a][:, :, None] - points[b][:, None], self.tests[a], self.trials[b],
                                         self.kp, self.ks)
                block = nodes.left @ kernel @ nodes.right.T                  # (組, 3, 3, 関数, 関数)
                for c, (p, q) in enumerate(zip(a, b)):
                    out[p * width:(p + 1) * width, q * width:(q + 1) * width] = block[c].transpose(0, 2, 1, 3).reshape(width, width)
        return out

    def own(self, springs=(0.0, 0.0)):
        """1 枚のクラックの行列 A（自分のずれが自分の面に作る応力と，中身のばね）．springs は (開口, すべり) のばね．"""
        size, order, l = self.size, self.order, self.index
        same = overlap(self.highest)
        opening = self._single.opening + springs[0] * same
        plane, cross = self._single.plane + springs[1] * same, self._single.cross
        out = np.zeros((3 * size, 3 * size), complex)
        for p in range(1 - self.highest, self.highest):
            at = np.flatnonzero(order == p)
            out[np.ix_(at, at)] = opening[l[at][:, None], l[at]]
            for part in (1, 2):
                out[np.ix_(part * size + at, part * size + at)] = plane[l[at][:, None], l[at]]
        for m in range(-self.highest, self.highest + 1):                    # D+ の次数 m + 1 と D- の次数 m − 1 が組になる
            up, down = np.flatnonzero(order == m + 1), np.flatnonzero(order == m - 1)
            if len(up) and len(down):
                phase = (1j ** abs(m + 1) * (-1j) ** abs(m - 1)).real
                out[np.ix_(size + up, 2 * size + down)] = phase * cross[l[up][:, None], l[down]]
                out[np.ix_(2 * size + down, size + up)] = phase * cross[l[down][:, None], l[up]]
        return out

    def load(self, sources, forces, radial=16):
        """点の力（位置 sources，力 forces．形は (力, 3)）の和が出す波の，クラックの面での応力を射影したもの（b）．"""
        nodes = self._nodes(radial)
        points = nodes.points(self.centres, self.axes)
        gradient = sum(force_gradient(points - s, np.asarray(f, float), self.kp, self.ks)
                       for s, f in zip(np.atleast_2d(sources), np.atleast_2d(forces)))
        traction = np.einsum('nikl,nqkl->niq', self.tests, gradient)
        return np.einsum('kq,niq->nik', nodes.left, traction).ravel()

    def solve(self, load, springs=(0.0, 0.0), opens=True):
        """ずれの展開の係数．load は self.load の戻り値（列を並べて，いくつかの震源を一度に解いてもよい）．

        opens が False なら開口を止める（係数は 0 のまま返す）．
        """
        width = 3 * self.size
        matrix = -self.coupling
        block = self.own(springs)
        for i in range(self.count):
            matrix[i * width:(i + 1) * width, i * width:(i + 1) * width] += block
        load = np.asarray(load, complex)
        if opens:
            return lu_solve(lu_factor(matrix, overwrite_a=True, check_finite=False), load, check_finite=False)
        keep = np.flatnonzero(np.tile(np.arange(width) >= self.size, self.count))
        out = np.zeros_like(load)
        out[keep] = lu_solve(lu_factor(matrix[np.ix_(keep, keep)], overwrite_a=True, check_finite=False), load[keep],
                             check_finite=False)
        return out

    def radiate(self, coefficients, receivers, radial=12):
        """ずれ（係数 coefficients．形は (未知数,)）が点 receivers（形は (点, 3)）に作る変位．クラックから離れた点で使う．"""
        nodes = self._nodes(radial)
        points = nodes.points(self.centres, self.axes)
        values = coefficients.reshape(self.count, 3, self.size) @ nodes.right              # (クラック, 成分, 点)．重みを含む
        moment = np.einsum('niq,nikl->nqkl', values, self.trials)
        receivers = np.atleast_2d(receivers)
        out = np.zeros((len(receivers), 3), complex)
        for n in range(self.count):
            out += moment_displacement(receivers[:, None, :] - points[n], moment[n], self.kp, self.ks).sum(1)
        return out

    def work(self, coefficients, load):
        """∫(震源からの波の応力の複素共役)·(面のずれ) dS を全部のクラックについて足したもの．

        虚部 × 角周波数 ÷ 2 が，中身にエネルギーの損失がないとき，散乱波が運び去るエネルギー（時間平均）に等しい．
        """
        a, b = (v.reshape(self.count, 3, self.size) for v in (coefficients, load))
        return 2 * np.pi * ((a[:, 0] * b[:, 0].conj()).sum() + (a[:, 1:] * b[:, 1:].conj()).sum() / 2)
