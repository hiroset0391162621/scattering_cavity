"""円盤状クラックによる散乱波の向きの分布と，輸送平均自由行程（3 次元）．

2 次元の transport.py と同じ手順である．クラックを含む平均的な媒質の中に 1 枚ずつ置いて散乱波を計算し，散乱の強さの
合計は coherent_wave の値に合わせる．クラックの向きはランダムで，S波には偏りがないとする（入射波は SV と SH の平均，
散乱波は両方の和）．

pattern[i, q, 角度] は，波 i（0 が P，1 が S）が単位距離を進む間に，波 q として散乱角あたりに散乱される割合
[1/(m rad)] で，進行方向のまわりの方位角については積分してある．角度についての和 × 刻み が散乱の強さになる点は
2 次元と同じなので，輸送平均自由行程の式（transport_lengths）はそのまま使える．散乱角は 0 から π まで．
"""
import numpy as np

from ..population import as_families
from ..theory import without_loss
from ..transport import EnergyTransport, ModeTransport, transport_lengths
from .single import DiscResponse
from .theory import classes, coherent_wave, effective_medium

SIZES_AT_ONCE = 6           # 一度に解く半径の種類（メモリの節約）


def shape_factors(kind, cosine, lam):
    """平面波がクラック面に作る応力の向きによる変わり方（法線，波数に沿うせん断，直交するせん断）．

    kind は 'P'，'SV'，'SH'．cosine は進行方向と法線のなす角の余弦，lam は λ/μ．相反性により，同じ係数が，
    面のずれが出す遠方の波の振幅にもなる．
    """
    cosine = np.asarray(cosine, float)
    sine, zero = np.sqrt(1 - cosine ** 2), np.zeros_like(cosine)
    if kind == 'P':
        return lam + 2 * cosine ** 2, 2 * cosine * sine, zero
    if kind == 'SV':
        return -2 * cosine * sine, 2 * cosine ** 2 - 1, zero
    return zero, zero, cosine


def _nodes(reach):
    """入射角，出ていく角，方位角の分点の数．reach は S波の波数 × 半径の最大値．"""
    r = int(np.ceil(reach))
    return max(r + 12, 16), max(2 * r + 24, 32), max(4 * r + 32, 48)


def cross_sections(response, kp, ks, n_angles, nodes=None):
    """クラックの向きについて平均した，1 枚あたりの散乱断面積．

    戻り値は (散乱角, 断面積[半径, i, q, 角度])．断面積は散乱角の区間ごとの値を刻みで割ったもの [m²/rad] で，
    i，q は 0 が P波，1 が S波．kp, ks は実数．
    """
    n_in, n_out, n_phi = nodes or _nodes(ks * response.a.max())
    lam = (ks / kp) ** 2 - 2
    x_in, w_in = np.polynomial.legendre.leggauss(n_in)
    x_in, w_in = (x_in + 1) / 2, w_in / 2                       # 法線は上半球だけでよい
    x_out, w_out = np.polynomial.legendre.leggauss(n_out)
    s_in, s_out = np.sqrt(1 - x_in ** 2), np.sqrt(1 - x_out ** 2)
    phi = 2 * np.pi * (np.arange(n_phi) + 0.5) / n_phi
    m = np.arange(response.highest + 1)
    cosines = np.cos(np.outer(m, phi)) * np.where(m == 0, 1.0, 2.0)[:, None]
    sines = np.sin(np.outer(m, phi))
    # 散乱角の区間．となり合う 2 つの区間に，中心からの距離に応じて分ける
    step = np.pi / n_angles
    turn = np.arccos(np.clip(s_in[:, None, None] * s_out[:, None] * np.cos(phi) + x_in[:, None, None] * x_out[:, None],
                             -1, 1))
    place = turn / step - 0.5
    lower = np.floor(place).astype(int)
    share = place - lower
    bins = [np.clip(lower, 0, n_angles - 1).ravel(), np.clip(lower + 1, 0, n_angles - 1).ravel()]
    solid = (w_in[:, None, None] * w_out[:, None] * (2 * np.pi / n_phi)) * np.ones(n_phi)
    parts = [(solid * (1 - share)).ravel(), (solid * share).ravel()]
    wavenumber = (kp, ks)
    transfer = {(q, i): response.transfer(wavenumber[q], s_out, wavenumber[i], s_in) for q in (0, 1) for i in (0, 1)}
    kinds = (('P', 0, 1.0), ('SV', 1, 0.5), ('SH', 1, 0.5))                     # (名前, 波の番号, 入射波での重み)
    come = {name: shape_factors(name, x_in, lam) for name, _, _ in kinds}
    leave = {name: shape_factors(name, x_out, lam) for name, _, _ in kinds}
    result = np.zeros((len(response.a), 2, 2, n_angles))
    for size, a in enumerate(response.a):
        for name_in, i, weight in kinds:
            cz, cx, cy = come[name_in]
            for name_out, q, _ in kinds:
                lz, lx, ly = leave[name_out]
                g = {key: value[size] for key, value in transfer[q, i].items()}           # (m, 出る角, 入る角)
                even = (2 * np.pi * lz[:, None] * cz * g['N'] + np.pi * lx[:, None] * cx * g['LL']
                        + np.pi * ly[:, None] * cy * g['TT'])
                odd = 2 * np.pi * (ly[:, None] * cx * g['TL'] - lx[:, None] * cy * g['LT'])
                far = np.einsum('moj,mp->jop', even, cosines) + np.einsum('moj,mp->jop', odd, sines)
                k_in, k_out = wavenumber[i] * a, wavenumber[q] * a
                front = k_in / k_out * (k_out * k_in * ((kp / ks) ** 2 if q == 0 else 1.0) / (4 * np.pi)) ** 2
                power = (weight * front * a ** 2) * (np.abs(far) ** 2).ravel()
                for index, part in zip(bins, parts):
                    result[size, i, q] += np.bincount(index, part * power, n_angles)
    return (np.arange(n_angles) + 0.5) * step, result / step


def scattering_pattern(medium, population, omega, n_angles=None):
    """medium の中に 1 枚ずつ置いたクラックによる，散乱波の向きの分布．

    戻り値は (散乱角, pattern[i, q, 角度])．クラック同士の影響は含まない．
    """
    families = as_families(population)
    if any(f.angle is not None for f in families):
        raise ValueError('向きがランダムなクラックだけを扱えます')
    kp, ks = (float(np.real(k)) for k in medium.wavenumbers(omega))
    reach = ks * max(classes(f)[0].max() for f in families)
    n_angles = n_angles or max(2 * int(np.ceil(reach)) + 24, 48)
    pattern = np.zeros((2, 2, n_angles))
    for family in families:
        radius, density = classes(family)
        for start in range(0, len(radius), SIZES_AT_ONCE):
            part = slice(start, start + SIZES_AT_ONCE)
            response = DiscResponse(medium, omega, radius[part], family.filling)
            angle, section = cross_sections(response, kp, ks, n_angles)
            pattern += np.einsum('a,aiqt->iqt', density[part] / radius[part] ** 3, section)      # 体積あたりの枚数
    return angle, pattern


def energy_transport(rock, population, freq):
    """多重散乱した波の広がり方を決める量（3 次元）．

    population : Family またはその並び（向きはランダムに限る）．密度は Σa³/体積，length は直径
    freq       : 周波数 [Hz]（配列可）

    P波と S波それぞれの平均自由行程，輸送平均自由行程，もう一方の波に変わるまでの距離と，両者がつり合ったときの
    拡散係数（3 次元）を返す．
    """
    freq = np.atleast_1d(np.asarray(freq, float))
    families = as_families(population)
    wave = coherent_wave(rock, families, freq)
    modes = [wave.P, wave.S]
    media = [without_loss(effective_medium(rock, families, 2 * np.pi * f), 2 * np.pi * f) for f in freq]
    top = max(np.real(m.wavenumbers(2 * np.pi * f)[1]) for m, f in zip(media, freq))
    n_angles = max(2 * int(np.ceil(top * max(classes(f)[0].max() for f in families))) + 24, 48)
    shapes = np.array([scattering_pattern(m, families, 2 * np.pi * f, n_angles)[1] for m, f in zip(media, freq)])
    angle = (np.arange(n_angles) + 0.5) * np.pi / n_angles
    step = angle[1] - angle[0]
    # 向きの分布だけを使い，散乱の強さの合計は coherent_wave に合わせる
    strength = np.array([1 / m.mean_free_path for m in modes]).T                        # (周波数, 波)
    pattern = shapes * (strength / (shapes.sum((-2, -1)) * step))[:, :, None, None]
    lengths = transport_lengths(angle, pattern)
    convert = pattern.sum(-1) * step                                                    # (周波数, i, q)
    velocity = np.array([m.velocity for m in modes])
    s_to_p = convert[:, 0, 1] * velocity[0] / (convert[:, 1, 0] * velocity[1])
    share = np.array([1 / (1 + s_to_p), s_to_p / (1 + s_to_p)])
    diffusivity = sum(share[i] * velocity[i] * lengths[i] for i in (0, 1)) / 3
    with np.errstate(divide='ignore'):
        P, S = (ModeTransport(freq, velocity[i], modes[i].mean_free_path, lengths[i], 1 / convert[:, i, 1 - i],
                              modes[i].absorption_length) for i in (0, 1))
    return EnergyTransport(P, S, diffusivity, s_to_p, angle, pattern)
