"""波源：平面波，線状の力，線状のモーメント（爆発など）．

2次元の計算なので，力やモーメントは紙面に垂直な方向 1 m あたりの値である．
"""
from dataclasses import dataclass

import numpy as np

from .kernel import moment_operator, traction_operator, wave


@dataclass(frozen=True)
class PlaneWave:
    """平面波．angle は進行方向で，鉛直上向き z から x 向きに測る [度]．0 なら真下から来る．

    amplitude は変位の振幅 [m]．origin は位相（時間波形では時刻）の基準になる点．
    """

    kind: str
    angle: float = 0.0
    origin: tuple = (0.0, 0.0)
    amplitude: float = 1.0

    def __post_init__(self):
        if self.kind not in ('P', 'S'):
            raise ValueError("kind は 'P' か 'S' にしてください")

    @property
    def direction(self):
        return np.sin(np.radians(self.angle)), np.cos(np.radians(self.angle))

    @property
    def polarisation(self):
        px, pz = self.direction
        return (px, pz) if self.kind == 'P' else (pz, -px)

    def distance(self, x, z):
        px, pz = self.direction
        return px * (np.asarray(x) - self.origin[0]) + pz * (np.asarray(z) - self.origin[1])

    def displacement(self, medium, x, z):
        k = medium.kp if self.kind == 'P' else medium.ks
        phase = self.amplitude * np.exp(1j * k * self.distance(x, z))
        return self.polarisation[0] * phase, self.polarisation[1] * phase

    def traction(self, medium, x, z, vx, vz, nx, nz, sign=1):
        """面の応力/μ．sign=-1 なら，同じ変位の向きで逆に進む波の値．"""
        k = sign * (medium.kp if self.kind == 'P' else medium.ks)
        (px, pz), (ux, uz) = self.direction, self.polarisation
        pv, pn, uv, un = px * vx + pz * vz, px * nx + pz * nz, ux * vx + uz * vz, ux * nx + uz * nz
        strain = pv * un + uv * pn + medium.lam * (px * ux + pz * uz) * (vx * nx + vz * nz)
        return 1j * k * strain * self.amplitude * np.exp(1j * k * self.distance(x, z))


class _LineSource:
    """1点から出る円筒波の和．P波と S波の {次数: 係数} を _terms で与える．"""

    def displacement(self, medium, x, z):
        dx, dz = np.asarray(x) - self.x, np.asarray(z) - self.z
        plus = minus = 0
        for terms, k, turn in zip(self._terms(medium), (medium.kp, medium.ks), (1, -1j)):
            for n, c in terms.items():
                plus = plus - turn * c * k * wave(n + 1, k, dx, dz)
                minus = minus + np.conj(turn) * c * k * wave(n - 1, k, dx, dz)
        return (plus + minus) / 2, (plus - minus) / 2j

    def traction(self, medium, x, z, vx, vz, nx, nz):
        dx, dz = np.asarray(x) - self.x, np.asarray(z) - self.z
        total = 0
        operators = traction_operator(vx, vz, nx, nz, medium)
        for terms, (same, up, down), k in zip(self._terms(medium), operators, (medium.kp, medium.ks)):
            for n, c in terms.items():
                total = total + c * (same * wave(n, k, dx, dz) + up * wave(n + 2, k, dx, dz)
                                     + down * wave(n - 2, k, dx, dz))
        return total


@dataclass(frozen=True)
class LineForce(_LineSource):
    """点 (x, z) に働く力 (fx, fz) [N/m]．"""

    x: float
    z: float
    fx: float = 0.0
    fz: float = 1.0

    def _terms(self, medium):
        scale = -0.25j / (medium.mu * medium.ks ** 2)
        plus, minus = self.fx + 1j * self.fz, self.fx - 1j * self.fz
        return ({1: -scale * medium.kp * minus / 2, -1: scale * medium.kp * plus / 2},
                {1: scale * 1j * medium.ks * minus / 2, -1: scale * 1j * medium.ks * plus / 2})


@dataclass(frozen=True)
class LineMoment(_LineSource):
    """点 (x, z) のモーメントテンソル [N m/m]．既定は等方的な膨張（爆発）．"""

    x: float
    z: float
    mxx: float = 1.0
    mzz: float = 1.0
    mxz: float = 0.0

    def _terms(self, medium):
        scale = 0.25j / (medium.mu * medium.ks ** 2)
        return tuple({0: scale * c[0], 2: scale * c[1], -2: scale * c[2]}
                     for c in moment_operator(self.mxx, self.mzz, self.mxz, medium))
