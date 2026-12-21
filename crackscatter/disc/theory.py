"""円盤状のクラックを含む媒質の平均的な波（3 次元）．

2 次元の theory.py と同じ手順で，クラック 1 枚ずつの応答から，速度，減衰，平均自由行程を求める．違う点は次のとおり．

  クラック : 半径 a の円盤．Family の length は直径，density は 3 次元のクラック密度 ε = Σa³/体積
  向き     : ランダムに限る（法線の向きが球面上で一様）
  中身     : Dry，KawaharaYamashita，FluidFilled(flow=False)．クラックに沿う流れは扱わない

クラックの足し合わせ方（'ky'，'k2'，'compliance'，'differential'）の意味は 2 次元と同じで，既定は 'differential'
である．クラック同士の影響の入れ方は，2 次元の直接計算で確かめた方法をそのまま使っている．3 次元の直接計算とは
比べていない．
"""
import warnings

import numpy as np

from ..population import PowerLaw, as_families
from ..theory import (DENSITY_STEP, FORMS, CoherentWave, EffectiveMedium, ValidityWarning, WaveProperties,
                      without_loss)
from .single import DiscResponse

AZIMUTHS = 8                # 法線の方位角の分点．コンプライアンスの平均は，この数で厳密になる
DENSITY_LIMIT = 0.3         # これより高い密度では，円盤が互いにつながる（Saenger ほか 2004 の引用で 0.18–0.30）


def classes(family):
    """半径と，その密度（Σa³/体積）の組．直径 L の枚数が L^-exponent に比例するなら，密度は L^(3-exponent) dL ずつ．"""
    if isinstance(family.length, PowerLaw):
        law = family.length
        x, w = np.polynomial.legendre.leggauss(48)
        length = law.shortest * np.exp(np.log(law.longest / law.shortest) * (x + 1) / 2)
        share = w * length ** (4 - law.exponent)
        return length / 2, family.density * share / share.sum()
    return np.array([family.length / 2]), np.array([family.density])


def _check(families):
    if any(f.angle is not None for f in families):
        raise ValueError('円盤状のクラックでは，向きがランダムな場合だけを扱えます')


def loads(wave, cosine, lam):
    """単位のひずみの平面波がクラック面に作る応力の 2 乗（法線，波数に沿うせん断，直交するせん断．単位 μ²）．

    cosine は進行方向と法線のなす角の余弦，lam は λ/μ．S波は振動の向きについて平均する．
    """
    sine2 = 1 - cosine ** 2
    if wave == 'P':
        return (lam + 2 * cosine ** 2) ** 2, 4 * cosine ** 2 * sine2, np.zeros_like(cosine)
    return 2 * cosine ** 2 * sine2, (2 * cosine ** 2 - 1) ** 2 / 2, cosine ** 2 / 2


def _nodes(rock, family, omega):
    """法線の向き（進行方向となす角の余弦）の分点と重み．波長に対して大きいクラックほど多く取る．"""
    reach = np.abs(rock.wavenumbers(omega)[1]) * classes(family)[0].max()
    x, w = np.polynomial.legendre.leggauss(max(int(np.ceil(reach)) + 12, 16))
    return (x + 1) / 2, w / 2


def _responses(rock, families, omega):
    """種類と波ごとに，クラックの応答と，それを平均するための重みを順に返す．"""
    for family in families:
        radius, density = classes(family)
        cosine, weight = _nodes(rock, family, omega)
        response = DiscResponse(rock, omega, radius, family.filling)
        for wave, k in zip('PS', rock.wavenumbers(omega)):
            yield wave, response.to_plane_wave(k, np.sqrt(1 - cosine ** 2)), density, cosine, weight


def _pair(a, b):
    """応力 (xx, yy, zz, yz, xz, xy) から a・応力・b を作る行．同じ行が，ずれによるひずみ（工学ひずみ）にもなる．"""
    return np.stack([a[0] * b[0], a[1] * b[1], a[2] * b[2], a[1] * b[2] + a[2] * b[1], a[0] * b[2] + a[2] * b[0],
                     a[0] * b[1] + a[1] * b[0]], -1)


def traction_rows(cosine):
    """z 向きに進む波について，クラック面の法線応力，波数に沿うせん断応力，直交するせん断応力を作る行列．

    形は (角度, 方位角, 3, 6)．法線は (sinθ cosφ, sinθ sinφ, cosθ)．
    """
    phi = 2 * np.pi * (np.arange(AZIMUTHS) + 0.5) / AZIMUTHS
    c, s = np.asarray(cosine)[:, None], np.sqrt(1 - np.asarray(cosine) ** 2)[:, None]
    one, zero = np.ones_like(c * phi), np.zeros_like(c * phi)
    normal = (s * np.cos(phi), s * np.sin(phi), c * one)
    along = (-c * np.cos(phi), -c * np.sin(phi), s * one)
    across = (-np.sin(phi) * one, np.cos(phi) * one, zero)
    return np.stack([_pair(normal, normal), _pair(normal, along), _pair(normal, across)], -2)


def _crack_compliance(rock, families, omega):
    """z 向きに進む波の位相に合わせて平均した，クラックによるコンプライアンス（6x6，1/Pa）．"""
    total = {w: np.zeros((6, 6), complex) for w in 'PS'}
    for wave, parts, density, cosine, weight in _responses(rock, families, omega):
        rows = traction_rows(cosine)
        for c, part in enumerate(parts):
            total[wave] += np.einsum('l,j,lj,jpa,jpb->ab', density, weight / AZIMUTHS, part['compliance'],
                                     rows[:, :, c], rows[:, :, c])
    return {w: t / rock.shear_modulus(omega) for w, t in total.items()}


def _absorbed_share(rock, families, omega):
    """クラックが波から取り去るエネルギーのうち，中身の粘性で失われる割合（吸収のない媒質の中で計算する）．"""
    if not any(f.filling.absorbs for f in families):
        return dict(P=0.0, S=0.0)
    frequency, lossless = np.real(omega), without_loss(rock, omega)
    kp, ks = lossless.wavenumbers(frequency)
    removed, absorbed = dict(P=0.0, S=0.0), dict(P=0.0, S=0.0)
    for wave, parts, density, cosine, weight in _responses(lossless, families, frequency):
        for part, load in zip(parts, loads(wave, cosine, (ks / kp) ** 2 - 2)):
            removed[wave] += density @ part['removed'] @ (weight * load)
            absorbed[wave] += density @ part['absorbed'] @ (weight * load)
    return {w: absorbed[w] / removed[w] if removed[w] > 0 else 0.0 for w in 'PS'}


def rock_stiffness(rock, omega):
    kp, ks = rock.wavenumbers(omega)
    mu = rock.shear_modulus(omega)
    lam = mu * ((ks / kp) ** 2 - 2)
    stiff = np.zeros((6, 6), complex)
    stiff[:3, :3] = lam
    stiff[np.arange(3), np.arange(3)] = lam + 2 * mu
    stiff[np.arange(3, 6), np.arange(3, 6)] = mu
    return stiff


def _wavenumber(rock, omega, wave, compliance, form):
    """z 向きに進む波の波数．向きがランダムなので，P波は zz，S波は xz の成分だけで決まる．"""
    k = rock.wavenumbers(omega)[0 if wave == 'P' else 1]
    row = 2 if wave == 'P' else 4
    stiff = rock_stiffness(rock, omega)
    if form == 'compliance':
        softened = np.linalg.inv(np.linalg.inv(stiff) + compliance)
        return np.sqrt(rock.rho * omega ** 2 / softened[row, row] + 0j)
    first_order = (stiff @ compliance @ stiff)[row, row] / stiff[row, row]
    return k * np.sqrt(1 + first_order) if form == 'k2' else k * (1 + first_order / 2)


def effective_wavenumbers(rock, population, omega, form=None):
    """角周波数 omega（複素数可）での P波と S波の波数．"""
    return _combine(rock, population, omega, form, with_share=False)[0]


def _combine(rock, population, omega, form, with_share):
    families = as_families(population)
    _check(families)
    form = form or 'differential'
    if form not in FORMS:
        raise ValueError(f'form は {FORMS} のどれかにしてください')
    if form == 'differential':
        return _add_gradually(rock, families, omega, with_share)
    compliance = _crack_compliance(rock, families, omega)
    return (tuple(_wavenumber(rock, omega, w, compliance[w], form) for w in 'PS'),
            _absorbed_share(rock, families, omega) if with_share else None)


def effective_medium(rock, population, omega):
    """クラックを含む平均的な媒質（等方な母岩として扱う）．"""
    known = tuple(complex(k) for k in effective_wavenumbers(rock, population, omega))
    return EffectiveMedium(rock.vp, rock.vs, rock.rho, known=known)


def _add_gradually(rock, families, omega, with_share):
    """クラックを少しずつ加え，そのつど媒質の性質を更新する（中点法）．"""
    def add(medium, surroundings, part):
        compliance = _crack_compliance(surroundings, families, omega)
        known = tuple(_wavenumber(medium, omega, w, part * compliance[w], 'compliance') for w in 'PS')
        return EffectiveMedium(rock.vp, rock.vs, rock.rho, known=known)

    steps = max(int(np.ceil(sum(f.density for f in families) / DENSITY_STEP)), 1)
    start = medium = EffectiveMedium(rock.vp, rock.vs, rock.rho, known=tuple(rock.wavenumbers(omega)))
    absorbed = np.zeros(2)
    for _ in range(steps):
        middle = add(medium, medium, 0.5 / steps)
        after = add(medium, middle, 1 / steps)
        if with_share:
            share = _absorbed_share(middle, families, omega)
            absorbed += [share[w] * np.imag(a - b) for w, a, b in zip('PS', after.known, medium.known)]
        medium = after
    if not with_share:
        return medium.known, None
    gained = np.imag(np.subtract(medium.known, start.known))
    return medium.known, {w: a / g if g > 0 else 0.0 for w, a, g in zip('PS', absorbed, gained)}


def coherent_wave(rock, population, freq, form=None):
    """平均的な波の速度，減衰，平均自由行程（3 次元，円盤状のクラック）．

    population : Family またはその並び．density は Σa³/体積，length は直径，向きはランダムに限る
    freq       : 周波数 [Hz]（配列可）
    form       : クラックの足し合わせ方（FORMS のどれか）．ふつうは省略してよい

    クラックが互いに無関係に散らばっている場合の値を返す．
    """
    freq = np.atleast_1d(np.asarray(freq, float))
    families = as_families(population)
    _check(families)
    density = sum(f.density for f in families)
    if density > DENSITY_LIMIT:
        warnings.warn(f'密度 {density:.2f} は，円盤が互いにつながり始める密度（{DENSITY_LIMIT} 程度まで）を超えています',
                      ValidityWarning, stacklevel=2)
    rows = [_at_frequency(rock, families, 2 * np.pi * f, form) for f in freq]
    return CoherentWave(*(WaveProperties(freq, *map(np.array, zip(*(r[w] for r in rows)))) for w in 'PS'))


def _at_frequency(rock, families, omega, form):
    """波ごとの（波数，クラックによる減衰率，そのうち吸収の割合）．"""
    lossless = without_loss(rock, omega)
    crack, share = _combine(lossless, families, omega, form, with_share=True)
    total = crack
    if np.any(np.imag(rock.wavenumbers(omega)) > 0):
        total = effective_wavenumbers(rock, families, omega, form)
    return {w: (complex(total[i]), float(2 * np.imag(crack[i])), float(share[w])) for i, w in enumerate('PS')}
