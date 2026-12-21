"""1 枚の円盤状クラック（半径 a）：自分のずれが自分の面に作る応力と，平面波への応答．

長さの単位は a，応力の単位は μ/a．クラックは z = 0 の面にあり，面のずれ D（上の面の変位 − 下の面の変位）を求める．
開口（法線方向のずれ）と面内のずれ（すべり）は，別々の問題になる．

ずれを展開する関数は，面内の波数 s へのフーリエ変換が 2π exp(ipθ) j_l(s)/s になるものである（l = |p| + 2n + 1．
j_l は球ベッセル関数，p は方位角の次数，n = 0, 1, ... は動径の番号）．実空間では exp(ipθ) r^|p| sqrt(1 - r²) ×
（r² の n 次式）で，縁で平方根型に閉じる．静的な問題では行列が対角になるので，少ない項数で精度が出る
（Krenk & Schmidt 1982 と同じ考え方）．

面内のずれは D± = Dx ± iDy で表す．入射波の方位角の次数が m のとき，D+ は次数 m+1，D- は次数 m-1 を持つ．
面のずれ exp(is·x) が作る応力は，開口で -Z1 D，波数に沿うずれで -Z2 D，波数に直交するずれで -Z3 D である
（Z1, Z2 は 2 次元の crack.py と同じ式，Z3 = ν_s/2）．
"""
import numpy as np
from scipy.special import rgamma, spherical_jn

from ..crack import _half_space_impedance, _integration_path

EXTRA = 10              # 展開の最高次 l と，S波の波数 × 半径 との差


def radial(order, s):
    """j_l(s)/s．s は任意の形の配列（複素数可）で，最後に l の軸が付く．"""
    s = np.asarray(s)[..., None]
    order = np.asarray(order)
    small = np.abs(s) < 1e-6
    safe = np.where(small, 1.0, s)
    return np.where(small, (order == 1) / 3.0, spherical_jn(order, safe) / safe)


def overlap(highest):
    """∫j_l j_l' ds/s（0 から ∞）．展開の関数どうしの積の積分 ÷ 2π にあたる．l と l' の偶奇が同じ組だけを使う．"""
    l = np.arange(highest + 1)
    mean, half = np.add.outer(l, l) / 2, np.subtract.outer(l, l) / 2
    with np.errstate(divide='ignore'):
        value = np.pi / 8 / (mean * (mean + 1)) * rgamma(1.5 - half) * rgamma(1.5 + half)
    return np.where(mean > 0, value, 0.0)


def moments(kp, ks, radius, highest):
    """∫j_l j_l' (Z - 静的な部分) ds/s．形は (3, 半径の数, highest + 1, highest + 1)．

    Z は順に，開口，波数に沿うずれ，波数に直交するずれ．積分の経路は crack.py と同じ（分岐点の下を通る）．
    """
    a = np.atleast_1d(np.asarray(radius, float))
    K, P = (ks * a)[:, None], (kp * a)[:, None]
    s, w = _integration_path(np.abs(P).min() / 2, np.abs(K).max())
    bessel = spherical_jn(np.arange(highest + 1)[:, None], s)
    nu_s = -1j * np.sqrt(K * K - s * s + 0j)
    parts = (*_half_space_impedance(s, K, P), -K * K / (2 * (nu_s + s)))     # 最後は (ν_s - s)/2
    l = np.arange(highest + 1)
    sign = np.where(np.subtract.outer(l, l) % 2 == 0, (-1.0) ** (np.subtract.outer(l, l) // 2), 0.0)
    out = []
    for impedance in parts:
        inside = (bessel * (impedance * w / s)[:, None, :]) @ bessel.T
        tail = impedance[:, -1] / (6 * s[-1] ** 2)                            # 打ち切った範囲（平均して s^-4 で減る）
        out.append(inside + tail[:, None, None] * sign)
    return np.array(out)


def orders(m, highest):
    """方位角の次数 m（0 以上）での l の並び．順に，開口，D+，D-．"""
    return (np.arange(m + 1, highest + 1, 2), np.arange(m + 2, highest + 1, 2),
            np.arange(m if m >= 1 else 2, highest + 1, 2))


class DiscResponse:
    """同じ中身で半径の違う円盤状クラックをまとめて解く（クラック同士の相互作用は含まない）．

    parts は，開口（N），波数に沿うすべり（L），波数に直交するすべり（T）の順．
    """

    def __init__(self, rock, omega, radius, filling, highest=None):
        self.a = np.atleast_1d(np.asarray(radius, float))
        self.kp, self.ks = rock.wavenumbers(omega)
        self.highest = highest or int(np.ceil(np.abs(self.ks) * self.a.max())) + EXTRA
        self.opens = filling.opens
        g2 = (self.kp / self.ks) ** 2
        l = np.arange(self.highest + 1)
        static = np.diag(np.pi / 2 / (2 * l + 1))
        self.overlap = overlap(self.highest)
        self.springs = np.array([filling.springs(rock, omega, a) for a in self.a], complex)   # (半径, 2)
        z1, z2, z3 = moments(self.kp, self.ks, self.a, self.highest)
        opening = (1 - g2) * static + z1 + self.springs[:, 0, None, None] * self.overlap
        plane = (1.5 - g2) / 2 * static + (z2 + z3) / 2 + self.springs[:, 1, None, None] * self.overlap
        cross = (0.5 - g2) / 2 * static + (z2 - z3) / 2
        self.orders, self.inverse = [], []
        for m in range(self.highest + 1):
            lo, lp, lm = orders(m, self.highest)
            first = np.linalg.inv(opening[:, lo[:, None], lo]) if self.opens and len(lo) else None
            both = np.concatenate([np.concatenate([plane[:, lp[:, None], lp], cross[:, lp[:, None], lm]], 2),
                                   np.concatenate([cross[:, lm[:, None], lp], plane[:, lm[:, None], lm]], 2)], 1)
            self.orders.append((lo, lp, lm))
            self.inverse.append((first, np.linalg.inv(both)))

    def _vectors(self, k, sine):
        """面内の波数 k a sine での j_l(s)/s．形は (半径, 角度, l)．"""
        return radial(np.arange(self.highest + 1), np.multiply.outer(k * self.a, np.asarray(sine)))

    def to_plane_wave(self, k, sine):
        """波数 k の平面波への応答．sine は進行方向とクラックの法線のなす角の正弦（配列）．

        戻り値は N, L, T のそれぞれについて
          compliance : 前方へのコンプライアンス（単位 a³/μ）
          removed    : 波から取り去られるエネルギー
          absorbed   : そのうち中身の粘性で失われる分
        で，形は (半径, 角度)．removed と absorbed は，k が実数のときだけ意味を持つ．
        """
        h = self._vectors(k, sine)
        loss = -self.springs.imag[:, :, None]                       # (半径, 開口/すべり, 1)
        total = [dict(compliance=0.0, absorbed=0.0) for _ in range(3)]
        for m, ((lo, lp, lm), (first, both)) in enumerate(zip(self.orders, self.inverse)):
            twice = 1 if m == 0 else 2
            cases = [] if first is None else [(0, h[..., lo], first, lo, None, 2 * np.pi)]
            cases += [(c, np.concatenate([h[..., lp], sign * h[..., lm]], -1), both, lp, lm, np.pi)
                      for c, sign in ((1, 1.0), (2, -1.0))]
            for c, load, inverse, one, two, scale in cases:
                slip = load @ inverse.swapaxes(1, 2)
                total[c]['compliance'] = total[c]['compliance'] + scale * twice * np.sum(load * slip, -1)
                first_part = slip[..., :len(one)]
                work = np.sum(first_part.conj() * (first_part @ self.overlap[one[:, None], one]), -1).real
                if two is not None:
                    second = slip[..., len(one):]
                    work = work + np.sum(second.conj() * (second @ self.overlap[two[:, None], two]), -1).real
                total[c]['absorbed'] = total[c]['absorbed'] + scale * twice * loss[:, min(c, 1)] * work
        if not self.opens:
            zero = np.zeros(h.shape[:2])
            total[0] = dict(compliance=zero.astype(complex), absorbed=zero)
        for part in total:
            part['removed'] = np.imag(part['compliance'])
        return total

    def transfer(self, k_out, sine_out, k_in, sine_in):
        """入射波（面内の波数 k_in a sine_in）から，出ていく波（k_out a sine_out）への応答．

        戻り値は {'N', 'LL', 'TL', 'LT', 'TT'} の配列で，形は (半径, 次数 m, 出ていく角度, 入射角)．遠方での振幅は，
        これに cos mφ（N, LL, TT）か sin mφ（TL, LT）を掛けて m について足したものになる（transport.py）．
        """
        out, come = self._vectors(k_out, sine_out), self._vectors(k_in, sine_in)
        shape = (len(self.a), self.highest + 1, out.shape[1], come.shape[1])
        result = {name: np.zeros(shape, complex) for name in ('N', 'LL', 'TL', 'LT', 'TT')}
        for m, ((lo, lp, lm), (first, both)) in enumerate(zip(self.orders, self.inverse)):
            if first is not None:
                result['N'][:, m] = out[..., lo] @ first @ come[..., lo].swapaxes(1, 2)
            for name, sign_out, sign_in in (('LL', 1, 1), ('TL', -1, 1), ('LT', 1, -1), ('TT', -1, -1)):
                left = np.concatenate([out[..., lp], sign_out * out[..., lm]], -1)
                right = np.concatenate([come[..., lp], sign_in * come[..., lm]], -1)
                result[name][:, m] = left @ both @ right.swapaxes(1, 2)
        return result
