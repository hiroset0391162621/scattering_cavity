"""多重散乱した波の広がり方：散乱波の向きの分布と，輸送平均自由行程．

coherent_wave の平均自由行程は，波が 1 回散乱されるまでの距離である．コーダ波の形から観測で求まるのは，
波が進む向きを忘れるまでの距離（輸送平均自由行程）で，前方への散乱が強いほど平均自由行程より長くなる．
ここでは，1 本ずつのクラックが出す散乱波の向きの分布から，P波と S波の間の変換も含めて求める．

散乱波の向きの分布は，クラックを含む平均的な媒質（速度は coherent_wave と同じ）の中に 1 本ずつ置いて
計算する．散乱の強さの合計は coherent_wave の値に合わせる．クラックは互いに無関係に散らばり，向きは
ランダムとする．
"""
from dataclasses import dataclass

import numpy as np

from .arrangement import far_amplitudes
from .population import CrackSet, as_families
from .theory import coherent_wave, effective_medium, without_loss

LENGTHS_AT_ONCE = 12        # 一度に解く長さの種類（メモリの節約）


@dataclass
class ModeTransport:
    """P波またはS波の，多重散乱に関わる性質（周波数ごとの配列）．"""

    freq: np.ndarray
    velocity: np.ndarray                    # 平均的な媒質での速度 [m/s]
    mean_free_path: np.ndarray              # 1 回散乱されるまでの距離 [m]（coherent_wave と同じ）
    transport_mean_free_path: np.ndarray    # 進む向きを忘れるまでの距離 [m]
    conversion_length: np.ndarray           # もう一方の波に変わるまでの距離 [m]
    absorption_length: np.ndarray           # クラックの中身に吸収されるまでの距離 [m]


@dataclass
class EnergyTransport:
    """energy_transport の結果．

    angle は散乱角 [rad]（入射波の進む向きから測る），pattern[周波数, i, q, 角度] は波 i（0 が P，1 が S）が
    単位距離を進む間に波 q として角度あたりに散乱される割合 [1/(m rad)]．
    """

    P: ModeTransport
    S: ModeTransport
    diffusivity: np.ndarray                 # 拡散係数 [m²/s]（2 次元）
    s_to_p_energy: np.ndarray               # つり合ったときの S波と P波のエネルギーの比
    angle: np.ndarray
    pattern: np.ndarray


def scattering_pattern(medium, population, omega, n_angles=None):
    """medium の中に 1 本ずつ置いたクラックによる，散乱波の向きの分布．

    戻り値は (角度, pattern[i, q, 角度])．クラック同士の影響は含まない．
    """
    families = as_families(population)
    if any(f.angle is not None for f in families):
        raise ValueError('向きがランダムなクラックだけを扱えます')
    waves = [float(np.real(k)) for k in medium.wavenumbers(omega)]
    reach = 2 * waves[1] * max(f.classes()[0].max() for f in families)     # 向きによる変化の細かさ
    n_angles = n_angles or max(2 * int(np.ceil(reach)) + 24, 48)
    n_orientations = max(int(np.ceil(reach)) + 12, 24)
    pattern = np.zeros((2, 2, n_angles))
    for family in families:
        half, density = family.classes()
        angle, weight = family.orientations(n_orientations)
        for start in range(0, len(half), LENGTHS_AT_ONCE):
            part = slice(start, start + LENGTHS_AT_ONCE)
            a, tilt = (v.ravel() for v in np.meshgrid(half[part], angle, indexing='ij'))
            per_area = np.outer(density[part] / half[part] ** 2, weight).ravel()        # 面積あたりの本数
            cracks = CrackSet(np.zeros_like(a), np.zeros_like(a), tilt, a, [family.filling], np.zeros(len(a), int))
            for i, (kind, k) in enumerate(zip('PS', waves)):
                far, _ = far_amplitudes(medium, omega, cracks, kind, n_angles)
                pattern[i] += k ** 3 / (8 * np.pi) * (np.abs(far) ** 2 @ per_area)
    return 2 * np.pi * (np.arange(n_angles) + 0.5) / n_angles, pattern


def transport_lengths(angle, pattern):
    """輸送平均自由行程（P波，S波）．

    P波と S波のエネルギーの流れが，散乱で失われる分と，もう一方の波から変換されて入る分とでつり合う条件から
    求める．変換がなければ，平均自由行程 ÷（1 − 散乱角の余弦の平均）になる．
    """
    step = angle[1] - angle[0]
    total = pattern.sum((-2, -1)) * step                    # 波ごとの散乱の強さ
    forward = (pattern * np.cos(angle)).sum(-1) * step      # 散乱角の余弦で重みを付けたもの
    keep_p, keep_s = total[..., 0] - forward[..., 0, 0], total[..., 1] - forward[..., 1, 1]
    p_to_s, s_to_p = forward[..., 0, 1], forward[..., 1, 0]
    det = keep_p * keep_s - p_to_s * s_to_p
    return (keep_s + p_to_s) / det, (keep_p + s_to_p) / det


def energy_transport(rock, population, freq, arrangement=None):
    """多重散乱した波の広がり方を決める量．

    population  : Family またはその並び（向きはランダムに限る）
    freq        : 周波数 [Hz]（配列可）
    arrangement : arrangement_effect の結果（同じ freq で求めたもの）．与えると，散乱の強さと向きの分布を
                  その倍率で直す

    P波と S波それぞれの平均自由行程，輸送平均自由行程，もう一方の波に変わるまでの距離と，両者がつり合った
    ときの拡散係数を返す．
    """
    freq = np.atleast_1d(np.asarray(freq, float))
    families = as_families(population)
    wave = coherent_wave(rock, families, freq)
    modes = [wave.P, wave.S] if arrangement is None else [wave.P.with_arrangement(arrangement['P']),
                                                         wave.S.with_arrangement(arrangement['S'])]
    media = [without_loss(effective_medium(rock, families, 2 * np.pi * f), 2 * np.pi * f) for f in freq]
    top = max(np.real(m.wavenumbers(2 * np.pi * f)[1]) for m, f in zip(media, freq))
    n_angles = max(2 * int(np.ceil(2 * top * max(f.classes()[0].max() for f in families))) + 24, 48)
    shapes = np.array([scattering_pattern(m, families, 2 * np.pi * f, n_angles)[1] for m, f in zip(media, freq)])
    angle = 2 * np.pi * (np.arange(n_angles) + 0.5) / n_angles
    step = angle[1] - angle[0]
    if arrangement is not None and 'by_angle' in arrangement:
        known = np.r_[arrangement['angle'][-1] - 2 * np.pi, arrangement['angle'], arrangement['angle'][0] + 2 * np.pi]
        for i, kind in enumerate('PS'):
            ratio = arrangement['by_angle'][kind]
            ratio = np.concatenate([ratio[..., -1:], ratio, ratio[..., :1]], -1)
            shapes[:, i] *= np.array([[np.interp(angle, known, r) for r in at_freq] for at_freq in ratio])
    # 向きの分布だけを使い，散乱の強さの合計は coherent_wave に合わせる
    strength = np.array([1 / m.mean_free_path for m in modes]).T                        # (周波数, 波)
    pattern = shapes * (strength / (shapes.sum((-2, -1)) * step))[:, :, None, None]
    lengths = transport_lengths(angle, pattern)
    convert = pattern.sum(-1) * step                                                    # (周波数, i, q)
    velocity = np.array([m.velocity for m in modes])
    s_to_p = convert[:, 0, 1] * velocity[0] / (convert[:, 1, 0] * velocity[1])
    share = np.array([1 / (1 + s_to_p), s_to_p / (1 + s_to_p)])
    diffusivity = sum(share[i] * velocity[i] * lengths[i] for i in (0, 1)) / 2
    with np.errstate(divide='ignore'):
        P, S = (ModeTransport(freq, velocity[i], modes[i].mean_free_path, lengths[i], 1 / convert[:, i, 1 - i],
                              modes[i].absorption_length) for i in (0, 1))
    return EnergyTransport(P, S, diffusivity, s_to_p, angle, pattern)
