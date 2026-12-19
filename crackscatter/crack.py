"""1本の平らなクラック：自分のずれが自分の面に作る応力と，入射波への応答．"""
import numpy as np
from scipy.special import jv

from .basis import fourier


def _integration_path(smallest, largest, end=300.0, order=16):
    """波数積分の経路．分岐点（0 から largest までの実軸上，またはその上側）の下を通り，実軸に戻る．

    原点の近くほど細かく区切るので，長さの違うクラックを同じ経路でまとめて計算できる．
    """
    corner = 1 - 1j
    n_fine = max(int(np.ceil(np.log2(2 * abs(corner) / smallest))), 1)
    down = np.r_[0, corner * 2.0 ** np.arange(-n_fine, 1)]
    along = corner + np.linspace(0, largest, int(np.ceil(largest / 1.5)) + 1)[1:] if largest > 0 else []
    back = largest + 2.0
    real = np.linspace(back, end, int(np.ceil((end - back) / 5)) + 1)
    edges = np.concatenate([down, along, real])
    x, w = np.polynomial.legendre.leggauss(order)
    half, mid = np.diff(edges) / 2, (edges[1:] + edges[:-1]) / 2
    return (mid[:, None] + half[:, None] * x).ravel(), (half[:, None] * w).ravel()


def _half_space_impedance(s, K, P):
    """平面のずれ exp(isx) が作る応力から静的な部分 (g/2)s を除いたもの（開口，すべり）．"""
    A, k, p = s * s, K * K, P * P
    nu_p, nu_s = -1j * np.sqrt(p - A + 0j), -1j * np.sqrt(k - A + 0j)
    direct = (2 * A - k) ** 2 - 4 * A * nu_p * nu_s
    # |s| が大きいと桁落ちするので，有理化した式を使う
    sums = (2 * A - k) ** 2 + 4 * A * nu_p * nu_s
    cubic = -16 * A ** 3 * (k - p) + 8 * A ** 2 * k * (3 * k - 2 * p) - 8 * A * k ** 3 + k ** 4
    large = np.abs(s) > 2 * np.abs(K)
    R = np.where(large, cubic / np.where(large, sums, 1.0), direct)
    static = (1 - p / k) * s
    return -R / (2 * k * nu_p) - static, -R / (2 * k * nu_s) - static


def self_traction(kp, ks, half_length, n_basis):
    """クラック自身のずれによる応力の行列（単位 μ/a）．戻り値は開口とすべりで，形は (本数, m, n)．"""
    a = np.atleast_1d(np.asarray(half_length, float))
    K, P = (ks * a)[:, None], (kp * a)[:, None]
    s, w = _integration_path(np.abs(P).min() / 2, np.abs(K).max())
    order = np.arange(1, n_basis + 1)
    bessel = jv(order[:, None], s) / s
    m, n = np.nonzero((np.add.outer(order, order) % 2 == 0))
    products = (bessel[m] * bessel[n] * w).T
    factor = np.pi * order[m] * order[n] * (-1.0) ** ((m - n) // 2)
    static = np.diag(np.pi * order / 2) * (1 - (kp / ks) ** 2)
    out = []
    for impedance in _half_space_impedance(s, K, P):
        tail = impedance[:, -1:] * s[-1] / (3 * np.pi * s[-1] ** 3)   # 打ち切った範囲（平均して s^-4 で減る）
        S = np.zeros((len(a), n_basis, n_basis), complex)
        S[:, m, n] = factor * (impedance @ products + tail * (-1.0) ** ((m - n) // 2))
        out.append(S + static)
    return out


def basis_size(ks, half_length, extra=4):
    """ずれの展開に使う項数．波長に対して長いクラックほど多い．"""
    return np.ceil(np.abs(ks) * np.asarray(half_length)).astype(int) + extra


class CrackResponse:
    """同じ中身で長さの違うクラックをまとめて解く（クラック同士の相互作用は含まない）．"""

    def __init__(self, rock, omega, half_length, filling, n_basis=None):
        self.a = np.atleast_1d(np.asarray(half_length, float))
        self.kp, self.ks = rock.wavenumbers(omega)
        self.n_basis = n_basis or int(basis_size(self.ks, self.a.max(), 8))
        elastic = self_traction(self.kp, self.ks, self.a, self.n_basis)
        pairs = [filling.stiffness(rock, omega, a, self.n_basis) for a in self.a]
        self.filling = [np.array([p[c] for p in pairs]) for c in (0, 1)]
        self.inverse = [np.linalg.inv(e + f) for e, f in zip(elastic, self.filling)]

    def to_plane_wave(self, k, tangent):
        """波数 k の平面波への応答．tangent は進行方向とクラック面方向の内積（配列）．

        戻り値は開口とすべりについて，それぞれ
          compliance : 前方へのコンプライアンス（単位 a²/μ）
          removed    : 波から取り去られるエネルギー（Re[i D*・入射応力] に比例）
          absorbed   : そのうち中身の粘性で失われる分
        で，形は (長さ, 角度)．
        """
        s = np.multiply.outer(k * self.a, np.asarray(tangent))
        radiate = fourier(self.n_basis, s)
        receive = radiate * (-1.0) ** np.arange(self.n_basis)        # fourier(-s)
        out = []
        for inverse, filling in zip(self.inverse, self.filling):
            slip = receive @ inverse.swapaxes(1, 2)
            out.append(dict(
                compliance=np.sum(radiate * slip, -1),
                removed=np.sum(slip.conj() * 1j * receive, -1).real,
                absorbed=np.sum(slip.conj() * 1j * (slip @ filling.swapaxes(1, 2)), -1).real))
        return out
