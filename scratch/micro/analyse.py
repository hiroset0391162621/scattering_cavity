"""微小亀裂の群での，中身の変化（空 → ガス入り）の前後の波形から，見かけの速度変化と相関を測る．

1. 理論（平均的な波）の速度と平均自由行程
2. 平均した直達波（円周の平均）の着く時刻のずれ → dv/v
3. 経過時間の窓ごとのストレッチング（円周上の全観測点と 2 成分をまとめた相関）→ dv/v と相関
4. 窓ごとの波の大きさ（直達波に対する後続波の弱さ）
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

import warnings

import numpy as np
from scipy.interpolate import CubicSpline

import model
from crackscatter import Family, coherent_wave
from validation import envelope_data as data
from validation.dense_media import UNIT

HALF = 3 / model.WIDTH                       # 震源の波形の長さの半分（振幅が 1% 程度に下がるまで）
STRETCH = np.arange(-0.06, 0.1601, 0.0005)
WIDE = np.arange(-0.06, 0.3001, 0.0005)          # 変化が大きい組（空 → 液体入り）のための広い範囲
NAMES = {'none': '散乱体なし', 'dry': '空', 'gas': 'ガス入り', 'liquid': '液体入り'}
LAGS = np.arange(-12.0, 12.001, 0.02)


def theory(states=None):
    """帯域の重みで平均した，平均的な波の速度（P, S）と平均自由行程．状態ごと．"""
    omega = np.linspace(model.CENTRE - 3 * model.WIDTH, model.CENTRE + 3 * model.WIDTH, 41)[1:-1]
    w = model.weight(omega) ** 2 * omega ** 2
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for state in states or model.FIRST:
            filling = model.STATES[state]
            c = coherent_wave(UNIT, Family(data.DENSITY, data.LENGTH, filling), omega / (2 * np.pi))
            mean = lambda v: float(np.sum(w * v) / w.sum())
            out[state] = dict(P=mean(c.P.velocity), S=mean(c.S.velocity), free_P=1 / mean(1 / c.P.mean_free_path),
                              free_S=1 / mean(1 / c.S.mean_free_path))
    return out


def parts(wave, angle):
    return {'radial': wave[0] * np.cos(angle)[:, None] + wave[1] * np.sin(angle)[:, None],
            'transverse': -wave[0] * np.sin(angle)[:, None] + wave[1] * np.cos(angle)[:, None]}


def stack(time, wave, angle, on, kind):
    """平均波形．kind は 'P'（動径成分の平均）か 'S'（横成分 × 放射の形の平均）．"""
    p = parts(wave[:, on], angle[on])
    if kind == 'P':
        return p['radial'].mean(axis=0)
    shape = np.sin(2 * angle[on])
    return (p['transverse'] * shape[:, None]).sum(axis=0) / (shape ** 2).sum()


def shift(time, a, b, first, last):
    """b(t) = a(t + tau) に最もよく合う tau と，そのときの相関．"""
    spline = CubicSpline(time, a)
    keep = (time >= first) & (time <= last)
    t, cur = time[keep], b[keep]
    cc = np.array([np.sum(cur * spline(t + lag)) / np.sqrt(np.sum(cur ** 2) * np.sum(spline(t + lag) ** 2)) for lag in LAGS])
    top = int(np.argmax(cc))
    tau = LAGS[top]
    if 0 < top < len(LAGS) - 1:
        y0, y1, y2 = cc[top - 1:top + 2]
        tau += 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (LAGS[1] - LAGS[0])
    return tau, cc[top]


def stretch(time, a, b, first, last, grid=None):
    """窓 [first, last] で，b(t) と a(t (1 + e)) の相関が最大になる e．(e, 相関, e = 0 での相関)．"""
    STRETCH = globals()['STRETCH'] if grid is None else grid
    spline = CubicSpline(time, a, axis=-1)
    keep = (time >= first) & (time <= last)
    t, cur = time[keep], b[..., keep]
    power = np.sum(cur ** 2)
    found = np.empty(len(STRETCH))
    for i, e in enumerate(STRETCH):
        ref = spline(t * (1 + e))
        found[i] = np.sum(cur * ref) / np.sqrt(power * np.sum(ref ** 2))
    top = int(np.argmax(found))
    e = STRETCH[top]
    if 0 < top < len(STRETCH) - 1:
        y0, y1, y2 = found[top - 1:top + 2]
        e += 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (STRETCH[1] - STRETCH[0])
    return e, found[top], found[int(np.argmin(np.abs(STRETCH)))]


def sectors(angle, on, count=6):
    """円周を count 個の扇形に分けたときの，観測点の番号の組（ばらつきの目安に使う）．"""
    index = np.flatnonzero(on)
    which = np.floor((angle[index] % (2 * np.pi)) / (2 * np.pi / count)).astype(int)
    return [index[which != k] for k in range(count)]


def jackknife(values):
    values = np.asarray(values)
    return np.sqrt((len(values) - 1) / len(values) * np.sum((values - values.mean()) ** 2))


def main(radius, tag):
    speeds = theory()
    first, second = 'dry', 'gas'
    print(f'半径 {radius:g}．帯域の中心 ka = {model.CENTRE}（S波の波長 {2 * np.pi / model.CENTRE:.1f} = クラックの長さの {np.pi / model.CENTRE:.1f} 倍）')
    for state in (first, second):
        s = speeds[state]
        print(f'  理論 {state:4s}：速度 P {s["P"]:.4f}  S {s["S"]:.4f}   平均自由行程 P {s["free_P"]:.0f}  S {s["free_S"]:.0f}')
    predicted = {k: (speeds[second][k] / speeds[first][k] - 1) * 100 for k in 'PS'}
    print(f'  理論の dv/v（{first} → {second}）：P {predicted["P"]:+.2f}%  S {predicted["S"]:+.2f}%   P 1/4 + S 3/4 {0.25 * predicted["P"] + 0.75 * predicted["S"]:+.2f}%')

    rings = [r for r in model.RINGS if r < radius - 5]
    print('\n(2) 平均した直達波のずれ')
    for kind, source in (('P', 'explosion'), ('S', 'couple')):
        time, a, angle, where = model.record(first, radius, source, tag=tag)
        b = model.record(second, radius, source, tag=tag)[1]
        for i, r in enumerate(rings):
            on = where == i
            arrival = r / speeds[first][kind]
            window = (arrival - HALF, arrival + HALF)
            tau, cc = shift(time, stack(time, a, angle, on, kind), stack(time, b, angle, on, kind), *window)
            subsets = [np.isin(np.arange(len(where)), keep) for keep in sectors(angle, on)]
            spread = jackknife([shift(time, stack(time, a, angle, s, kind), stack(time, b, angle, s, kind), *window)[0] for s in subsets])
            print(f'  {kind} 距離 {r:g}：ずれ {tau:+.3f} ± {spread:.3f}（着く時刻 {arrival:.1f}）→ dv/v {tau / arrival * 100:+.2f} ± {spread / arrival * 100:.2f}%'
                  f'   理論 {predicted[kind]:+.2f}%   相関 {cc:.4f}')

    print('\n(3) 経過時間の窓ごとのストレッチング（窓の長さ 60）と，(4) 波の大きさ')
    for source in ('couple', 'explosion', 'force'):
        time, a, angle, where = model.record(first, radius, source, tag=tag)
        b = model.record(second, radius, source, tag=tag)[1]
        plain = model.record(first, radius, source, tag=tag, plain=True)[1]
        for i, r in enumerate(rings):
            on = where == i
            top = np.sqrt(np.mean(np.sum(plain[:, on] ** 2, axis=0)).max()) if False else np.sqrt(np.sum(plain[:, on] ** 2, axis=0).mean(axis=0).max())
            print(f'  震源 {source}，距離 {r:g}')
            for lo in np.arange(-30.0, time[-1] - 75.0, 30.0):
                hi = lo + 60.0
                keep = (time >= lo) & (time <= hi)
                level = np.sqrt(np.sum(a[:, on][..., keep] ** 2, axis=0).mean()) / top
                e, cc, zero = stretch(time, a[:, on], b[:, on], max(lo, 1.0), hi) if hi > 20 else (np.nan, np.nan, np.nan)
                subsets = sectors(angle, on)
                spread = jackknife([stretch(time, a[:, s], b[:, s], max(lo, 1.0), hi)[0] for s in subsets]) if hi > 20 else np.nan
                print(f'     窓 {lo:5.0f}–{hi:5.0f}：大きさ {level:.4f}   dv/v {e * 100:+6.2f} ± {spread * 100:.2f}%   相関 {cc:.4f}（合わせる前 {zero:.4f}）')


if __name__ == '__main__':
    main(float(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else '')
