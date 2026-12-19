"""2次元弾性波の円筒波 ψ_n = H_n(kr) exp(inφ) による表現．

P波は u = ∇Φ，S波は u = (∂zΨ, -∂xΨ) と書く．∂± = ∂x ± i∂z とすると
  ∂+ ψ_n = -k ψ_(n+1)，  ∂- ψ_n = k ψ_(n-1)
なので，何回微分しても円筒波の次数をずらすだけで済む．
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import hankel1, hankel1e


@dataclass(frozen=True)
class Medium:
    """ある角周波数での母岩の性質．"""

    omega: complex
    kp: complex
    ks: complex
    mu: complex

    @classmethod
    def at(cls, rock, omega):
        return cls(omega, *rock.wavenumbers(omega), rock.shear_modulus(omega))

    @property
    def lam(self):
        """λ/μ"""
        return (self.ks / self.kp) ** 2 - 2


def _second_derivative(xx, zz, xz, k):
    """xx ∂x² + zz ∂z² + 2 xz ∂x∂z を ψ_n に作用させたときの，ψ_n, ψ_(n+2), ψ_(n-2) の係数．"""
    half, diff = (xx + zz) / 2, (xx - zz) / 4
    return -half * k ** 2, (diff - 0.5j * xz) * k ** 2, (diff + 0.5j * xz) * k ** 2


def moment_operator(xx, zz, xz, medium):
    """モーメントテンソル（μ で割った値）が出す P波と S波．

    相反性により，同じ係数が「面の上の応力を取り出す演算」にもなる．
    """
    return (_second_derivative(xx, zz, xz, medium.kp),
            _second_derivative(-xz, xz, (xx - zz) / 2, medium.ks))


def traction_operator(vx, vz, nx, nz, medium):
    """法線 n の面に働く応力の v 方向成分（μ で割った値）．"""
    trace = medium.lam * (vx * nx + vz * nz)
    return moment_operator(trace + 2 * vx * nx, trace + 2 * vz * nz, vx * nz + vz * nx, medium)


class HankelTable:
    """H_0(kr)，H_1(kr) の補間表．k が複素数でも実数と同じ速さで計算できる（相対誤差は 1e-13 程度）．"""

    def __init__(self, k, rmin, rmax, step=0.004):
        self.k, self.step = k, step
        x = np.arange(np.log(rmin) - step, np.log(rmax) + 2 * step, step)
        self.start = x[0]
        r = np.exp(x)
        z, root = k * r, np.sqrt(r)
        h0, h1 = hankel1e(0, z), hankel1e(1, z)
        columns = []
        # exp(-ikr) sqrt(r) H_n(kr) を ln r の関数として，微分も使って 3 次式でつなぐ
        for f, df in ((root * h0, root * (z * (-1j * h0 - h1) + h0 / 2)),
                      (root * h1, root * (z * (h0 - 1j * h1) - h1 / 2))):
            f0, f1, d0, d1 = f[:-1], f[1:], df[:-1] * step, df[1:] * step
            columns += [f0, d0, 3 * (f1 - f0) - 2 * d0 - d1, 2 * (f0 - f1) + d0 + d1]
        self.table = np.stack(columns, 1)

    def __call__(self, r, highest):
        """[H_0, H_1, ..., H_highest]"""
        u = (np.log(r) - self.start) / self.step
        i = u.astype(np.intp)
        u -= i
        c = self.table[i]
        carrier = np.exp(1j * self.k * r) / np.sqrt(r)
        h = [carrier * (c[..., m] + u * (c[..., m + 1] + u * (c[..., m + 2] + u * c[..., m + 3]))) for m in (0, 4)]
        z = self.k * r
        for n in range(1, highest):
            h.append(2 * n * h[n] / z - h[n - 1])
        return h


def wave(n, k, x, z):
    """ψ_n の直接計算（点の数が少ないとき用）．"""
    r = np.hypot(x, z)
    return hankel1(n, k * r) * ((x + 1j * z) / r) ** n
