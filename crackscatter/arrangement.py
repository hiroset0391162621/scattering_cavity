"""クラックの並び方が散乱の強さに与える効果．

coherent_wave の値は，クラックが互いに無関係に散らばっている場合のものである．実際の並びが均等に近ければ
散乱波どうしが打ち消し合って散乱は弱くなり，固まっていれば強め合って強くなる．効果は波長が長いほど大きい．

ここでは，1 本ずつの散乱波を実際の並びのとおりに足したエネルギーと，1 本ずつのエネルギーの和との比を求める．
周りのクラックの影響は，coherent_wave で求めた平均的な媒質に置き換えて扱う．

直接計算と比べると，この見積もりが合うのは S 波の波長がクラック長の 3 倍程度より長いときである．
それより短い波では弱めすぎるので（1.6 倍で 1–2 割），効果を入れない方がよい．
"""
import warnings

import numpy as np

from .basis import fourier
from .crack import CrackResponse
from .population import as_families
from .theory import ValidityWarning, effective_medium, rock_stiffness, traction_rows

N_DIRECTIONS = 48           # 散乱する方向の数
CHUNK = 400                 # 一度に解く長さの種類


def far_amplitudes(medium, omega, cracks, kind, n_directions=N_DIRECTIONS):
    """真上へ進む波 kind に対する，1 本ずつの遠方での振幅．形は (P/S, 方向, 本)．

    方向は真上から x 向きに測り，その向きの単位ベクトル (gx, gz) も返す．散乱断面積は，入射波の波数を k として
    k³/4 × |振幅|² の方向平均である．
    """
    kp, ks = medium.wavenumbers(omega)
    k, lam = kp if kind == 'P' else ks, (ks / kp) ** 2 - 2
    tx, tz = cracks.tangent
    nx, nz = -tz, tx
    # 入射波がクラック面に作る法線応力とせん断応力．真上へ進む P波のひずみは zz，S波は 2xz だけ
    strain = np.array([0, 1.0, 0]) if kind == 'P' else np.array([0, 0, 1.0])
    stress = rock_stiffness(medium, omega) @ strain / medium.shear_modulus(omega)
    traction = traction_rows(cracks.angle) @ stress

    toward = 2 * np.pi * (np.arange(n_directions) + 0.5) / n_directions
    gx, gz = np.sin(toward)[:, None], np.cos(toward)[:, None]
    out = np.zeros((2, n_directions, len(cracks)), complex)
    for number, filling in enumerate(cracks.filling):
        members = np.flatnonzero(cracks.kind == number)
        lengths, which = np.unique(cracks.half_length[members], return_inverse=True)
        for start in range(0, len(lengths), CHUNK):
            chosen = (which >= start) & (which < start + CHUNK)
            j, a = members[chosen], cracks.half_length[members[chosen]]
            response = CrackResponse(medium, omega, lengths[start:start + CHUNK], filling)
            receive = fourier(response.n_basis, -k * a * tz[j])
            opening, slide = (np.einsum('jmn,jn->jm', inverse[which[chosen] - start], receive)
                              * traction[j, c, None] for c, inverse in enumerate(response.inverse))
            for q, kq in enumerate((kp.real, ks.real)):
                radiate = fourier(response.n_basis, kq * a * (gx * tx[j] + gz * tz[j]))
                o, s = (np.einsum('gjm,jm->gj', radiate, slip) * a ** 2 for slip in (opening, slide))
                xx = o * (lam + 2 * nx[j] ** 2) + s * 2 * tx[j] * nx[j]
                zz = o * (lam + 2 * nz[j] ** 2) + s * 2 * tz[j] * nz[j]
                xz = o * 2 * nx[j] * nz[j] + s * (tx[j] * nz[j] + tz[j] * nx[j])
                out[q][:, j] = ((kp / ks) ** 2 * (gx * gx * xx + gz * gz * zz + 2 * gx * gz * xz) if q == 0
                                else gx * gz * (xx - zz) + (gz * gz - gx * gx) * xz)
    return out, (gx, gz)


def _window(u, low, high):
    """箱の端の影響を除くための重み．"""
    return np.sin(np.pi * np.clip((u - low) / (high - low), 0, 1)) ** 2


def _window_transform(q, low, high):
    """∫ 重み(u) exp(-iqu) du"""
    width, shift = high - low, 2 * np.pi / (high - low)
    plain = lambda p: width * np.exp(-0.5j * p * width) * np.sinc(p * width / (2 * np.pi))
    return np.exp(-1j * q * low) * (plain(q) / 2 - plain(q - shift) / 4 - plain(q + shift) / 4)


def arrangement_effect(rock, population, freq, layouts, box):
    """散乱の強さが，無関係に散らばった場合の何倍になるか．

    population : 理論に渡すものと同じ
    layouts    : 配置（CrackSet）の並び．random_cracks などで，population から box の中に作る
    box        : (xmin, xmax, zmin, zmax)．一辺を，波長と最長のクラックの 10 倍以上にする

    戻り値は 'P', 'S'（倍率）と 'P_error', 'S_error'（配置のばらつきによる標準誤差）の辞書で，それぞれ
    周波数ごとの配列．理論への反映は coherent_wave(...).S.with_arrangement(effect['S']) とする．
    誤差は配置の数を増やすと小さくなる．塊に分かれた配置はばらつきが大きいので，数十通り使うとよい．

    'angle'（散乱角 [rad]）と 'by_angle'（'P', 'S' ごとに，形が (周波数, 散乱後の波, 角度) の倍率）も返す．
    均等に近い配置で弱まるのは主に前方への散乱である．energy_transport はこの向きごとの倍率を使う．
    """
    freq = np.atleast_1d(np.asarray(freq, float))
    families = as_families(population)
    if any(list(c.filling) != [f.filling for f in families] for c in layouts):
        raise ValueError('layouts のクラックの中身が population と違います．同じ population から配置を作ってください')
    area = (box[1] - box[0]) * (box[3] - box[2])
    half, density = (np.concatenate(v) for v in zip(*(f.classes() for f in families)))
    typical = np.sum(half * density) / np.sum(density)
    if np.real(rock.wavenumbers(2 * np.pi * freq.max())[1]) * typical > 1.5:
        warnings.warn('S 波の波長がクラック長の 2 倍より短い周波数があります．この範囲では配置の効果を弱く見積もりすぎるので，'
                      '効果を入れない値を使ってください', ValidityWarning, stacklevel=2)
    effect = {name: np.zeros(len(freq)) for name in ('P', 'S', 'P_error', 'S_error')}
    effect['angle'] = 2 * np.pi * (np.arange(N_DIRECTIONS) + 0.5) / N_DIRECTIONS
    effect['by_angle'] = {kind: np.ones((len(freq), 2, N_DIRECTIONS)) for kind in 'PS'}
    for i, omega in enumerate(2 * np.pi * freq):
        medium = effective_medium(rock, families, omega)
        waves = [k.real for k in medium.wavenumbers(omega)]
        for kind, k in zip('PS', waves):
            amplitudes = [far_amplitudes(medium, omega, c, kind) for c in layouts]
            mean = sum(f.sum(2) for f, _ in amplitudes) / (len(layouts) * area)       # 面積あたりの平均
            together, alone = np.zeros((2, len(layouts), 2, N_DIRECTIONS))            # (配置, 散乱後の波, 角度)
            for n, (cracks, (f, (gx, gz))) in enumerate(zip(layouts, amplitudes)):
                weight = _window(cracks.x, *box[:2]) * _window(cracks.z, *box[2:])
                alone[n] = np.sum(np.abs(f * weight) ** 2, 2)
                for q, kq in enumerate(waves):
                    qx, qz = kq * gx, kq * gz - k
                    summed = np.sum(f[q] * weight * np.exp(-1j * (qx * cracks.x + qz * cracks.z)), 1)
                    smooth = mean[q] * (_window_transform(qx, *box[:2]) * _window_transform(qz, *box[2:]))[:, 0]
                    together[n, q] = np.abs(summed - smooth) ** 2
            effect[kind][i] = together.sum() / alone.sum()
            effect[kind + '_error'][i] = _jackknife(together.sum((1, 2)), alone.sum((1, 2)))
            # 向きごとの倍率．左右は同等なので平均し，散乱がほとんどない向きは 1 のままにする
            top, bottom = (v.sum(0) + v.sum(0)[:, ::-1] for v in (together, alone))
            strong = bottom > 1e-6 * bottom.max()
            effect['by_angle'][kind][i][strong] = top[strong] / bottom[strong]
    return effect


def _jackknife(top, bottom):
    """Σtop / Σbottom の標準誤差（1 つずつ除いたときの変化から見積もる）．"""
    n = len(top)
    if n < 2:
        return np.nan
    without = (top.sum() - top) / (bottom.sum() - bottom)
    return np.sqrt((n - 1) * np.var(without))
