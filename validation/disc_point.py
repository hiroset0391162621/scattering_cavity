"""円盤状のクラック 1 枚に，点の力から出た波が当たるときの解．差分法の検証で，比べる相手として使う．

crackscatter.disc.single と同じ展開で，入射波が平面波でない場合を解く．面の上の応力を積分点で与えて面のずれを求め，
そのずれが出す波を，クラックの近くの点でも正しい式（表現定理）で計算する．クラック同士の相互作用は含まない．

長さの単位はクラックの半径 a，応力の単位は剛性率 μ．クラックは z = 0 の面にあり，中心は原点，面のずれ D は
（上の面の変位 − 下の面の変位）．力 F の震源に対する変位は F/(μ a) を単位とする．時間の因子は exp(-iωt)．

展開の関数は exp(ipθ) R(r) で，R(r) = c r^|p| sqrt(1 - r²) P_n(1 - 2r²)（P_n はヤコビ多項式）．∫R J_|p|(sr) r dr が
j_l(s)/s（l = |p| + 2n + 1）になるように c を決めてある．面内のずれは D± = Dx ± iDy で表す．D+ の次数が m + 1 のとき，
D- の次数 m - 1 と組になる．
"""
import numpy as np
from scipy.special import eval_jacobi, gammaln, roots_jacobi

from crackscatter.disc.single import EXTRA, moments, overlap


def disc_nodes(radial=16, angular=None):
    """半径 1 の円盤の積分点 (r, θ) と重み．重みは sqrt(1 - r²) を含む（∫f sqrt(1 - r²) dS ≈ Σ w f）．"""
    angular = angular or 2 * radial + 8
    t, w = roots_jacobi(radial, 0.5, 0.0)
    theta = 2 * np.pi * (np.arange(angular) + 0.5) / angular
    return (np.repeat(np.sqrt((t + 1) / 2), angular), np.tile(theta, radial),
            np.repeat(w * 2 ** -2.5 * 2 * np.pi / angular, angular))


def shapes(order, highest, r):
    """展開の関数の動径部分 ÷ sqrt(1 - r²)．形は (n の数, 点の数)．l = |order| + 2n + 1 が highest 以下の n を並べる．"""
    nu = abs(order)
    n = np.arange(max((highest - nu - 1) // 2 + 1, 0))
    scale = np.exp(0.5 * np.log(np.pi) - np.log(2) + gammaln(n + 1) - gammaln(n + 1.5))
    return scale[:, None] * r ** nu * eval_jacobi(n[:, None], nu, 0.5, 1 - 2 * r * r)


def _radial(k, distance):
    """D_n = ((1/R) d/dR)^n (exp(ikR)/R) の n = 0, 1, 2, 3．"""
    z = 1j * k * distance
    e = np.exp(z)
    return (e / distance, e * (z - 1) / distance ** 3, e * (z * z - 3 * z + 3) / distance ** 5,
            e * (z ** 3 - 6 * z * z + 15 * z - 15) / distance ** 7)


def _terms(x, kp, ks):
    distance = np.sqrt(np.einsum('...a,...a->...', x, x))
    s, p = _radial(ks, distance), _radial(kp, distance)
    return s, [(a - b) / ks ** 2 for a, b in zip(s, p)]


def force_displacement(x, force, kp, ks):
    """原点に置いた力 force による点 x の変位．x の形は (..., 3)．"""
    s, d = _terms(x, kp, ks)
    along = x @ force
    return ((s[0] + d[1])[..., None] * force + (along * d[2])[..., None] * x) / (4 * np.pi)


def force_gradient(x, force, kp, ks):
    """原点に置いた力 force による変位の勾配 ∂u_k/∂x_q．形は (..., 3, 3)（k, q の順）．"""
    s, d = _terms(x, kp, ks)
    along = x @ force
    out = (s[1] + d[2])[..., None, None] * (force[:, None] * x[..., None, :])
    out = out + d[2][..., None, None] * (along[..., None, None] * np.eye(3) + x[..., :, None] * force)
    out = out + (along * d[3])[..., None, None] * (x[..., :, None] * x[..., None, :])
    return out / (4 * np.pi)


def moment_displacement(x, moment, kp, ks):
    """原点に置いたモーメントテンソル（対称．形は (..., 3, 3)）による点 x の変位．"""
    s, d = _terms(x, kp, ks)
    pushed = np.einsum('...ab,...b->...a', moment, x)
    twice = np.einsum('...a,...a->...', pushed, x)
    trace = np.einsum('...aa->...', moment)
    return -((s[1] + 2 * d[2])[..., None] * pushed + (trace * d[2] + twice * d[3])[..., None] * x) / (4 * np.pi)


class DiscSolution:
    """半径 1 の円盤状クラックの，任意の入射波への応答．

    kp, ks は母岩の波数 × 半径，springs は中身のばね（開口，すべり．単位 μ/a．Dry なら 0, 0），
    opens が False なら開口を止める（KawaharaYamashita）．
    """

    def __init__(self, kp, ks, springs=(0.0, 0.0), opens=True, highest=None, radial=16):
        self.kp, self.ks, self.opens = kp, ks, opens
        self.lame = (ks / kp) ** 2 - 2                      # λ/μ
        self.highest = highest or int(np.ceil(abs(ks))) + EXTRA
        self.r, self.theta, self.weight = disc_nodes(radial)
        self.points = np.stack([self.r * np.cos(self.theta), self.r * np.sin(self.theta), np.zeros_like(self.r)], 1)
        g2 = (kp / ks) ** 2
        static = np.diag(np.pi / 2 / (2 * np.arange(self.highest + 1) + 1))
        same = overlap(self.highest)
        z1, z2, z3 = moments(kp, ks, 1.0, self.highest)[:, 0]
        self.opening = (1 - g2) * static + z1 + springs[0] * same
        self.plane = (1.5 - g2) / 2 * static + (z2 + z3) / 2 + springs[1] * same
        self.cross = (0.5 - g2) / 2 * static + (z2 - z3) / 2

    def _basis(self, order):
        """次数 order の展開の関数（÷ sqrt(1 - r²)）の積分点での値と，l の並び．"""
        shape = shapes(order, self.highest, self.r)
        return shape * np.exp(1j * order * self.theta), abs(order) + 1 + 2 * np.arange(len(shape))

    def slip(self, traction):
        """面の上の入射波の応力（積分点での N, x, y 成分．形は (点, 3)）から，面のずれ ÷ sqrt(1 - r²) を求める．

        戻り値の形は (点, 3) で，成分は (Dx, Dy, Dz)．
        """
        load = traction * (self.weight / (2 * np.pi))[:, None]
        normal, plus, minus = load[:, 0], load[:, 1] + 1j * load[:, 2], load[:, 1] - 1j * load[:, 2]
        top = self.highest - 1
        out = np.zeros((3, len(self.r)), complex)                    # 開口，D+，D-
        if self.opens:
            for order in range(-top, top + 1):
                basis, l = self._basis(order)
                out[0] += np.linalg.solve(self.opening[l[:, None], l], basis.conj() @ normal) @ basis
        for m in range(-top - 1, top + 2):
            (up, lp), (down, lm) = self._basis(m + 1), self._basis(m - 1)
            if len(lp) + len(lm) == 0:
                continue
            phase = (1j ** abs(m + 1) * (-1j) ** abs(m - 1)).real     # 展開の関数のフーリエ変換の位相の差
            matrix = np.block([[self.plane[lp[:, None], lp], phase * self.cross[lp[:, None], lm]],
                               [phase * self.cross[lm[:, None], lp], self.plane[lm[:, None], lm]]])
            found = np.linalg.solve(matrix, np.concatenate([up.conj() @ plus, down.conj() @ minus]))
            out[1] += found[:len(lp)] @ up
            out[2] += found[len(lp):] @ down
        return np.stack([(out[1] + out[2]) / 2, (out[1] - out[2]) / 2j, out[0]], 1)

    def radiate(self, slip, x):
        """面のずれ（slip の戻り値）が点 x（形は (点, 3)）に作る変位．"""
        moment = np.zeros((len(slip), 3, 3), complex)
        moment[:, [0, 1, 2], [0, 1, 2]] = self.lame * slip[:, 2:3]
        moment[:, 2, 2] += 2 * slip[:, 2]
        for a in (0, 1):
            moment[:, a, 2] = moment[:, 2, a] = slip[:, a]
        moment = moment * self.weight[:, None, None]
        return moment_displacement(x[:, None, :] - self.points, moment, self.kp, self.ks).sum(1)

    def stress_of_force(self, source, force):
        """点 source に置いた力 force が，クラックの面の積分点に作る応力の (N, x, y) 成分．"""
        gradient = force_gradient(self.points - source, np.asarray(force, float), self.kp, self.ks)
        return self._traction(gradient)

    def _traction(self, gradient):
        divergence = np.einsum('...aa->...', gradient)
        shear = gradient[..., 2] + gradient[..., 2, :]               # ∂u_k/∂z + ∂u_z/∂x_k
        return np.stack([self.lame * divergence + shear[..., 2], shear[..., 0], shear[..., 1]], -1)

    def scattered(self, sources, forces, receivers):
        """点の力（位置 sources，力 forces．どちらも形は (震源, 3)）の和が当たるときの，receivers での散乱波の変位．"""
        traction = sum(self.stress_of_force(s, f) for s, f in zip(np.atleast_2d(sources), np.atleast_2d(forces)))
        return self.radiate(self.slip(traction), np.atleast_2d(receivers))
