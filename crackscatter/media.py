"""母岩，流体，クラックの中身．

時間依存は exp(-iωt)，単位は SI．角周波数 omega は複素数でもよい（時間波形の計算で使う）．

クラックの中身は「面のずれ D に比例して面に働く応力」として表す．行列は単位 μ/a（μ は剛性率，
a はクラックの半長）で，開口（法線方向）とすべり（接線方向）を別々に返す．
"""
from dataclasses import dataclass

import numpy as np

from .basis import cosine_projection, gram

GAS_CONSTANT = 8.314  # J/(mol K)


def _complex_velocity(v, q, omega, fref):
    """周波数によらない Q を持つ媒質の複素速度（Kjartansson 1979）．v は fref での位相速度．"""
    if np.isinf(q):
        return v
    g = np.arctan(1 / q) / np.pi
    return v * np.cos(np.pi * g / 2) * (-1j * omega / (2 * np.pi * fref)) ** g


@dataclass(frozen=True)
class Rock:
    """均質等方な母岩．qp, qs は母岩自身の吸収（無限大なら吸収なし）．"""

    vp: float = 1732.0
    vs: float = 1000.0
    rho: float = 2300.0
    qp: float = np.inf
    qs: float = np.inf
    fref: float = 1.0

    def wavenumbers(self, omega):
        """P波とS波の波数 [1/m]．吸収があれば複素数．"""
        return (omega / _complex_velocity(self.vp, self.qp, omega, self.fref),
                omega / _complex_velocity(self.vs, self.qs, omega, self.fref))

    def shear_modulus(self, omega):
        return self.rho * (omega / self.wavenumbers(omega)[1]) ** 2


@dataclass(frozen=True)
class Fluid:
    """体積弾性率 [Pa]，密度 [kg/m3]，粘性率 [Pa s]．"""

    bulk_modulus: float
    density: float
    viscosity: float = 0.0

    @classmethod
    def gas(cls, pressure, temperature, gamma=1.3, molar_mass=0.018, viscosity=2.5e-5):
        """理想気体の断熱圧縮．既定値は水蒸気，温度は K．"""
        return cls(gamma * pressure, pressure * molar_mass / (GAS_CONSTANT * temperature), viscosity)

    @classmethod
    def water(cls):
        return cls(2.2e9, 1000.0, 1.0e-3)

    @classmethod
    def magma(cls, viscosity, bulk_modulus=1.0e10, density=2400.0):
        return cls(bulk_modulus, density, viscosity)

    def with_bubbles(self, gas, fraction):
        """気泡を体積分率 fraction だけ含む液体（Wood の式．粘性率は液体の値のまま）．"""
        k = 1 / (fraction / gas.bulk_modulus + (1 - fraction) / self.bulk_modulus)
        return Fluid(k, fraction * gas.density + (1 - fraction) * self.density, self.viscosity)


@dataclass(frozen=True)
class Dry:
    """空のクラック（面に応力が働かない）．Kawahara (1992) の条件．"""

    opens = True
    absorbs = False

    def stiffness(self, rock, omega, a, n_basis):
        zero = np.zeros((n_basis, n_basis))
        return zero, zero

    def springs(self, rock, omega, a):
        """面のずれに比例する応力の係数（開口，すべり．単位 μ/a）．円盤状のクラック（disc）で使う．"""
        return 0.0, 0.0


@dataclass(frozen=True)
class KawaharaYamashita:
    """Kawahara & Yamashita (1992) の条件：開口は変化せず，すべりに粘性抵抗が働く．

    sigma = vs * 粘性率 / (剛性率 * 開口)．0 なら抵抗なし．
    """

    sigma: float = 0.0
    opens = False           # 直接計算では開口の未知数を省く
    _RIGID = 1.0e9          # 理論で開口を止めるばね（μ/a 単位）．残る開口は 1e-9 程度

    @property
    def absorbs(self):
        return self.sigma > 0

    def stiffness(self, rock, omega, a, n_basis):
        ks = rock.wavenumbers(omega)[1]
        return self._RIGID * gram(n_basis), -1j * ks * a * self.sigma * gram(n_basis)

    def springs(self, rock, omega, a):
        """すべりに働く粘性抵抗の係数（単位 μ/a）．開口は opens = False で止める．"""
        return self._RIGID, -1j * rock.wavenumbers(omega)[1] * a * self.sigma


@dataclass(frozen=True)
class FluidFilled:
    """流体で満たされたクラック．厚さは aperture [m] か aspect（開口/長さ）のどちらかで与える．

    flow=True  : クラックに沿う流れ（圧縮，慣性，粘性）まで解く．先端は閉じている．
    flow=False : その場の圧縮だけを考えるばね則 K_f/h（Kawahara 1998 と同じ形）．
    """

    fluid: Fluid
    aperture: float | None = None
    aspect: float | None = None
    flow: bool = True
    opens = True

    def __post_init__(self):
        if (self.aperture is None) == (self.aspect is None):
            raise ValueError('aperture と aspect のどちらか一方だけを指定してください')

    @property
    def absorbs(self):
        return self.fluid.viscosity > 0

    def thickness(self, a):
        return self.aperture if self.aperture is not None else 2 * a * self.aspect

    def stiffness_number(self, rock, length):
        """C = (K_f/μ)(L/h)．0.1 以下なら空に近く，10 以上なら開口がほぼ変化しない．"""
        return self.fluid.bulk_modulus / (rock.rho * rock.vs ** 2) * length / self.thickness(length / 2)

    def _film(self, omega, h):
        """厚さ h の流体膜の有効密度（流れにくさ）と，すべりに対する抵抗の係数．"""
        f = self.fluid
        if f.viscosity == 0:
            return f.density, 0.0
        kappa = np.sqrt(-1j * omega * f.density / f.viscosity + 0j)
        x = kappa * h / 2
        if abs(x) < 1e-2:
            tanh, slip = np.tanh(x), x * x / 3 - 2 * x ** 4 / 15
        else:
            tanh = np.tanh(x) if x.real < 300 else 1.0
            slip = 1 - tanh / x
        return f.density / slip, -1j * omega * f.viscosity * kappa / (2 * tanh)

    def stiffness(self, rock, omega, a, n_basis):
        h, unit = self.thickness(a), a / rock.shear_modulus(omega)
        density, drag = self._film(omega, h)
        shear = drag * unit * gram(n_basis)
        if not self.flow:
            return self.fluid.bulk_modulus / h * unit * gram(n_basis), shear
        # 圧力 p''+(ω²ρ/K)p = -(ω²ρ/h)D，先端で p'=0 を余弦級数で解く．面の法線応力は -p
        g = cosine_projection(n_basis)
        i = np.arange(g.shape[1])
        inertia = omega ** 2 * density
        response = inertia / h / (inertia / self.fluid.bulk_modulus - (i * np.pi / (2 * a)) ** 2)
        return unit * (g * response / np.where(i == 0, 2.0, 1.0)) @ g.T, shear

    def springs(self, rock, omega, a):
        """その場の圧縮（ばね則 K_f/h）とすべりへの抵抗の係数（単位 μ/a）．flow=False のときだけ使える．"""
        if self.flow:
            raise NotImplementedError('円盤状のクラックでは，クラックに沿う流れ（flow=True）は扱っていません')
        h, unit = self.thickness(a), a / rock.shear_modulus(omega)
        return self.fluid.bulk_modulus / h * unit, self._film(omega, h)[1] * unit
