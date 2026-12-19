"""多数のクラックを含む媒質の平均的な波（Kawahara & Yamashita 1992 の拡張）．

1本ずつの応答から，速度，減衰，平均自由行程を求める．クラックの足し合わせ方は 4 通り．

  'ky'           K  = k + Δ       元の理論（密度の 1 次）
  'k2'           K² = k² + 2kΔ    同じ Δ を波数の 2 乗に足す
  'compliance'   クラックによる変形しやすさ（コンプライアンス）を母岩に足してから波数を求める
  'differential' 'compliance' の足し算を少しずつ行い，そのつど周りの媒質の性質を更新する

既定は，向きがランダムなら 'differential'，向きが揃っていれば 'compliance' である（'differential' は
等方な媒質にしか使えない）．式は docs/formulation.md，直接計算との比較は README を参照．
"""
import warnings
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .crack import CrackResponse, basis_size
from .media import Rock
from .population import as_families

FORMS = ('ky', 'k2', 'compliance', 'differential')
DENSITY_STEP = 0.04         # 'differential' で一度に加える密度（積分の誤差は 1% 程度）


class ValidityWarning(UserWarning):
    """直接計算で確かめた範囲の外で理論を使っている．"""


@dataclass
class WaveProperties:
    """P波またはS波の平均的な波の性質（周波数ごとの配列）．"""

    freq: np.ndarray
    wavenumber: np.ndarray       # クラックを含む媒質の波数 [1/m]
    crack_decay: np.ndarray      # クラックによる（母岩の吸収を含まない）エネルギーの減衰率 [1/m]
    absorbed_share: np.ndarray   # crack_decay のうち，中身の粘性による割合

    @property
    def velocity(self):
        return 2 * np.pi * self.freq / self.wavenumber.real

    @property
    def qinv(self):
        """減衰 1/Q（母岩の吸収を含む）．"""
        return 2 * self.wavenumber.imag / self.wavenumber.real

    @property
    def mean_free_path(self):
        """クラックによる散乱だけで決まる平均自由行程 [m]．"""
        with np.errstate(divide='ignore'):
            return 1 / (self.crack_decay * (1 - self.absorbed_share))

    @property
    def absorption_length(self):
        """中身の粘性による吸収だけで決まる減衰距離 [m]．"""
        with np.errstate(divide='ignore'):
            return 1 / (self.crack_decay * self.absorbed_share)

    def with_arrangement(self, effect):
        """散乱の強さだけを effect 倍した波．effect は arrangement_effect で求める．"""
        absorbed = self.crack_decay * self.absorbed_share
        decay = absorbed + self.crack_decay * (1 - self.absorbed_share) * effect
        return replace(self, wavenumber=self.wavenumber + 0.5j * (decay - self.crack_decay), crack_decay=decay,
                       absorbed_share=absorbed / np.where(decay > 0, decay, 1.0))


@dataclass
class CoherentWave:
    P: WaveProperties
    S: WaveProperties


def traction_rows(angle):
    """応力 (xx, zz, xz) からクラック面の法線応力とせん断応力を作る行列．形は (角度, 2, 3)．"""
    tx, tz = np.cos(angle), np.sin(angle)
    nx, nz = -tz, tx
    return np.stack([np.stack([nx * nx, nz * nz, 2 * nx * nz], -1),
                     np.stack([tx * nx, tz * nz, tx * nz + tz * nx], -1)], -2)


def _polarisation(wave, direction):
    px, pz = direction
    return np.array([px, pz]) if wave == 'P' else np.array([pz, -px])


def _responses(rock, families, omega, direction):
    """種類と波ごとに，クラックの応答と，それを平均するための重みを順に返す．"""
    px, pz = direction
    for family in families:
        a, density = family.classes()
        angle, weight = family.orientations()
        response = CrackResponse(rock, omega, a, family.filling)
        for wave, k in zip('PS', rock.wavenumbers(omega)):
            parts = response.to_plane_wave(k, px * np.cos(angle) + pz * np.sin(angle))
            yield wave, parts, density, weight, traction_rows(angle)


def _crack_compliance(rock, families, omega, direction):
    """波の進行方向に位相を合わせて平均した，クラックによるコンプライアンス（3x3，1/Pa）．"""
    total = {w: np.zeros((3, 3), complex) for w in 'PS'}
    for wave, parts, density, weight, rows in _responses(rock, families, omega, direction):
        for c, part in enumerate(parts):
            total[wave] += np.einsum('l,j,lj,ja,jb->ab', density, weight, part['compliance'], rows[:, c], rows[:, c])
    return {w: t / rock.shear_modulus(omega) for w, t in total.items()}


def _absorbed_share(rock, families, omega, direction):
    """クラックが波から取り去るエネルギーのうち，中身の粘性で失われる割合．

    rock に損失があるとエネルギーの内訳が定まらないので，波数の実部だけを持つ媒質の中で計算する．
    """
    if not any(f.filling.absorbs for f in families):
        return dict(P=0.0, S=0.0)
    frequency, lossless = np.real(omega), without_loss(rock, omega)
    px, pz = direction
    strain = np.array([[px, 0], [0, pz], [pz, px]])                   # 変位 -> (xx, zz, 2xz)
    stress = {w: rock_stiffness(lossless, frequency) @ strain @ _polarisation(w, direction) for w in 'PS'}
    removed, absorbed = dict(P=0.0, S=0.0), dict(P=0.0, S=0.0)
    for wave, parts, density, weight, rows in _responses(lossless, families, frequency, direction):
        for c, part in enumerate(parts):
            load = weight * (rows[:, c] @ stress[wave]) ** 2
            removed[wave] += density @ part['removed'] @ load
            absorbed[wave] += density @ part['absorbed'] @ load
    return {w: absorbed[w] / removed[w] if removed[w] > 0 else 0.0 for w in 'PS'}


def rock_stiffness(rock, omega):
    kp, ks = rock.wavenumbers(omega)
    mu = rock.shear_modulus(omega)
    lam = mu * ((ks / kp) ** 2 - 2)
    return np.array([[lam + 2 * mu, lam, 0], [lam, lam + 2 * mu, 0], [0, 0, mu]])


def _wavenumber(rock, omega, direction, wave, compliance, form):
    k = rock.wavenumbers(omega)[0 if wave == 'P' else 1]
    px, pz = direction
    project = np.array([[px, 0, pz], [0, pz, px]])
    stiff, u = rock_stiffness(rock, omega), _polarisation(wave, direction)
    if form == 'compliance':
        softened = np.linalg.inv(np.linalg.inv(stiff) + compliance)
        modulus, vectors = np.linalg.eig(project @ softened @ project.T)
        pick = np.argmax(np.abs(u @ vectors))                 # 変位の向きが近い方の波
        return np.sqrt(rock.rho * omega ** 2 / modulus[pick] + 0j)
    first_order = (u @ project @ stiff @ compliance @ stiff @ project.T @ u) / (u @ project @ stiff @ project.T @ u)
    return k * np.sqrt(1 + first_order) if form == 'k2' else k * (1 + first_order / 2)


def _random_orientation(families):
    return all(f.angle is None for f in families)


def effective_wavenumbers(rock, population, omega, angle=0.0, form=None):
    """角周波数 omega（複素数可）での P波と S波の波数．"""
    return _combine(rock, population, omega, angle, form, with_share=False)[0]


def _combine(rock, population, omega, angle, form, with_share):
    """P波と S波の波数と，with_share なら吸収の割合（計算に時間がかかるので，要らないときは None）．"""
    families = as_families(population)
    form = form or ('differential' if _random_orientation(families) else 'compliance')
    if form not in FORMS:
        raise ValueError(f'form は {FORMS} のどれかにしてください')
    direction = np.sin(np.radians(angle)), np.cos(np.radians(angle))
    if form == 'differential':
        if not _random_orientation(families):
            raise ValueError("'differential' を使えるのは，向きがランダムなクラックだけです")
        return _add_gradually(rock, families, omega, direction, with_share)
    compliance = _crack_compliance(rock, families, omega, direction)
    return (tuple(_wavenumber(rock, omega, direction, w, compliance[w], form) for w in 'PS'),
            _absorbed_share(rock, families, omega, direction) if with_share else None)


@dataclass(frozen=True)
class EffectiveMedium(Rock):
    """クラックを含む平均的な媒質．1 つの周波数での波数だけを持つ．"""

    known: tuple = ()

    def wavenumbers(self, omega):
        return self.known


def without_loss(rock, omega):
    """波数の実部だけを持つ，吸収のない媒質．"""
    return EffectiveMedium(rock.vp, rock.vs, rock.rho, known=tuple(float(np.real(k)) for k in rock.wavenumbers(omega)))


def effective_medium(rock, population, omega):
    """クラックを含む平均的な媒質（真上に進む波の波数を持つ等方な母岩として扱う）．"""
    known = tuple(complex(k) for k in effective_wavenumbers(rock, population, omega))
    return EffectiveMedium(rock.vp, rock.vs, rock.rho, known=known)


def _add_gradually(rock, families, omega, direction, with_share):
    """クラックを少しずつ加え，そのつど媒質の性質を更新する（中点法）．"""
    def add(medium, surroundings, part):
        """medium にクラックの一部を加えた媒質．クラックの応答は surroundings の中で計算する．"""
        compliance = _crack_compliance(surroundings, families, omega, direction)
        known = tuple(_wavenumber(medium, omega, direction, w, part * compliance[w], 'compliance') for w in 'PS')
        return EffectiveMedium(rock.vp, rock.vs, rock.rho, known=known)

    steps = max(int(np.ceil(sum(f.density for f in families) / DENSITY_STEP)), 1)
    start = medium = EffectiveMedium(rock.vp, rock.vs, rock.rho, known=tuple(rock.wavenumbers(omega)))
    absorbed = np.zeros(2)
    for _ in range(steps):
        middle = add(medium, medium, 0.5 / steps)
        after = add(medium, middle, 1 / steps)
        if with_share:
            share = _absorbed_share(middle, families, omega, direction)
            absorbed += [share[w] * np.imag(a - b) for w, a, b in zip('PS', after.known, medium.known)]
        medium = after
    if not with_share:
        return medium.known, None
    gained = np.imag(np.subtract(medium.known, start.known))
    return medium.known, {w: a / g if g > 0 else 0.0 for w, a, g in zip('PS', absorbed, gained)}


def coherent_wave(rock, population, freq, angle=0.0, form=None):
    """平均的な波の速度，減衰，平均自由行程．

    population : Family またはその並び
    freq       : 周波数 [Hz]（配列可）
    angle      : 進行方向．鉛直上向きから x 向きに測る [度]．向きがランダムなら結果は変わらない
    form       : クラックの足し合わせ方（FORMS のどれか）．ふつうは省略してよい

    クラックが互いに無関係に散らばっている場合の値を返す．均等に近い配置や固まった配置での違いは
    arrangement_effect で求める．
    """
    freq = np.atleast_1d(np.asarray(freq, float))
    _warn_if_unverified(as_families(population))
    rows = [_at_frequency(rock, population, 2 * np.pi * f, angle, form) for f in freq]
    return CoherentWave(*(WaveProperties(freq, *map(np.array, zip(*(r[w] for r in rows)))) for w in 'PS'))


def _at_frequency(rock, population, omega, angle, form):
    """波ごとの（波数，クラックによる減衰率，そのうち吸収の割合）．"""
    lossless = without_loss(rock, omega)
    crack, share = _combine(lossless, population, omega, angle, form, with_share=True)
    total = crack
    if np.any(np.imag(rock.wavenumbers(omega)) > 0):
        # 母岩の吸収はクラックの影響で少し変わるので，クラックによる減衰は，吸収のない母岩で別に求める
        total = effective_wavenumbers(rock, population, omega, angle, form)
    return {w: (complex(total[i]), float(2 * np.imag(crack[i])), float(share[w])) for i, w in enumerate('PS')}


def _warn_if_unverified(families):
    """直接計算と比べていない密度で使われたときに知らせる．"""
    density = sum(f.density for f in families)
    limit, kind = (0.4, '') if _random_orientation(families) else (0.1, '向きの揃ったクラックを')
    if density > limit:
        warnings.warn(f'密度 {density:.2f} は，{kind}直接計算で確かめた範囲（{limit} まで）を超えています',
                      ValidityWarning, stacklevel=3)


@dataclass(frozen=True)
class FracturedRock(Rock):
    """波長よりずっと短いクラックを，平均的な速度と吸収に置き換えて含めた母岩．"""

    small: tuple = ()

    def wavenumbers(self, omega):
        return _smeared_wavenumbers(self, omega)


@lru_cache(maxsize=64)
def _smeared_wavenumbers(rock, omega):
    intact = Rock(rock.vp, rock.vs, rock.rho, rock.qp, rock.qs, rock.fref)
    return effective_wavenumbers(intact, rock.small, omega)


def smear_small_cracks(rock, population):
    """小さいクラックを母岩に含める．向きはランダムに限る（等方な母岩として扱うため）．"""
    families = as_families(population)
    if not _random_orientation(families):
        raise ValueError('母岩に含められるのは，向きがランダムなクラックだけです')
    return FracturedRock(rock.vp, rock.vs, rock.rho, rock.qp, rock.qs, rock.fref, families)
