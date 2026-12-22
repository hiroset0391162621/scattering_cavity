"""保存してある波形（同じクラックの並びで中身だけが違う 3 通り）から，見かけの速度変化と相関の低下を測る試算．

基準の状態の波形 a(t) と，変化後の状態の波形 b(t) について，b(t) と a(t (1 + e)) の相関が最大になる e を探す
（引き伸ばしの方法）．e > 0 は波が早く着く，つまり速度が上がったことを表す（e = dv/v）．相関は，円周上のすべての
観測点と 2 成分をまとめて計算する．相関の低下は 1 - 相関（引き伸ばしたあとの最大値）．

読むのは validation/results/envelopes の保存済みの応答だけで，新しい波の計算はしない．
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

import warnings

import numpy as np
from scipy.interpolate import CubicSpline

from crackscatter import Family, coherent_wave
from validation import envelope_data as data
from validation.dense_media import UNIT

STEP = 0.05
BANDS = {'low': (0.7, 1.4), 'middle': (1.4, 2.8), 'high': (2.8, 5.6)}
DELAY = {'low': 22.0, 'middle': 11.0, 'high': 6.0}            # 震源の波形の中心を置く時刻（帯域が狭いほど波形が長い）
WINDOWS = ((16.0, 32.0), (32.0, 48.0), (40.0, 56.0), (16.0, 56.0))
STRETCH = np.arange(-0.12, 0.1201, 0.0005)
PAIRS = (('dry', 'gas'), ('gas', 'liquid'), ('dry', 'liquid'))
RING = 1                                                      # 距離 12


def weight(omega, band):
    """帯域の重み．帯域の端で 0，中央で 1 になる余弦の 2 乗（1 オクターブ）．"""
    low, high = BANDS[band]
    w = np.real(omega)
    return np.where((w > low) & (w < high), np.sin(np.pi * (w - low) / (high - low)) ** 2, 0.0)


def record(case, seed, band, source):
    """(時刻, 波形（成分, 観測点, 時刻）の実部, 円の番号)．時刻 0 は震源の波形の中心．"""
    d = np.load(data.FOLDER / f'{case}_{seed}.npz')
    k = list(data.SOURCES).index(source)
    w = weight(d['omega'], band)
    used = w > 0
    when = np.arange(0.0, data.WINDOW - 8.0, STEP)
    spectra = (d['incident'] + d['scattered'])[used, k]
    wave = data.signal(spectra, d['omega'][used], w[used], when, DELAY[band])
    return when - DELAY[band], wave.real, d['ring']


def stretch(time, a, b, first, last):
    """窓 [first, last] での，(最もよく合う e, そのときの相関, e = 0 での相関, 2 番目に高い山の相関と e)．"""
    spline = CubicSpline(time, a, axis=-1)
    keep = (time >= first) & (time <= last)
    t = time[keep]
    cur = b[..., keep]
    power = np.sum(cur ** 2)
    found = np.empty(len(STRETCH))
    for i, e in enumerate(STRETCH):
        ref = spline(t * (1 + e))
        found[i] = np.sum(cur * ref) / np.sqrt(power * np.sum(ref ** 2))
    top = int(np.argmax(found))
    e = STRETCH[top]
    if 0 < top < len(STRETCH) - 1:                           # 放物線で山の位置を補う
        y0, y1, y2 = found[top - 1:top + 2]
        e += 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (STRETCH[1] - STRETCH[0])
    peaks = [i for i in range(1, len(STRETCH) - 1) if found[i] > found[i - 1] and found[i] >= found[i + 1] and i != top]
    second = max(peaks, key=lambda i: found[i]) if peaks else None
    plain = found[int(np.argmin(np.abs(STRETCH)))]
    return e, found[top], plain, (found[second], STRETCH[second]) if second is not None else (np.nan, np.nan)


def theory(band):
    """平均的な波の理論による速度（P, S）．帯域の重みの 2 乗で平均した値．中身ごと．"""
    omega = np.linspace(*BANDS[band], 41)[1:-1]
    w = weight(omega, band) ** 2 * omega ** 2
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for case, filling in data.FILLINGS.items():
            c = coherent_wave(UNIT, Family(data.DENSITY, data.LENGTH, filling), omega / (2 * np.pi))
            out[case] = (np.sum(w * c.P.velocity) / w.sum(), np.sum(w * c.S.velocity) / w.sum())
    return out


def main(source='couple', ring=RING):
    print(f'震源 {source}，円 {list(data.RINGS)[ring]:g}', flush=True)
    for band in BANDS:
        speeds = theory(band)
        waves = {(case, seed): record(case, seed, band, source) for case in ('dry', 'gas', 'liquid') for seed in data.SEEDS}
        print(f'\n== 帯域 {band}（角周波数 {BANDS[band][0]}–{BANDS[band][1]}）')
        for first, second in PAIRS:
            p = (speeds[second][0] / speeds[first][0] - 1) * 100
            s = (speeds[second][1] / speeds[first][1] - 1) * 100
            print(f'  {first} → {second}：理論（平均的な波）dv/v  P {p:+.2f}%  S {s:+.2f}%  P 1/4 + S 3/4 {0.25 * p + 0.75 * s:+.2f}%')
            for lo, hi in WINDOWS:
                rows = []
                for seed in data.SEEDS:
                    time, a, where = waves[first, seed]
                    _, b, _ = waves[second, seed]
                    on = where == ring
                    rows.append(stretch(time, a[:, on], b[:, on], lo, hi))
                e = np.array([r[0] for r in rows]) * 100
                cc = np.array([r[1] for r in rows])
                plain = np.array([r[2] for r in rows])
                other = np.array([r[3][0] for r in rows])
                where_other = np.array([r[3][1] for r in rows]) * 100
                err = lambda v: v.std(ddof=1) / np.sqrt(len(v))
                print(f'     窓 {lo:g}–{hi:g}：dv/v {e.mean():+.2f} ± {err(e):.2f}%   相関 {cc.mean():.3f} ± {err(cc):.3f}'
                      f'（引き伸ばし前 {plain.mean():.3f}）  配置ごと ' + ' '.join(f'{v:+.2f}' for v in e)
                      + f'   2 番目の山 相関 {np.nanmean(other):.3f}（e = ' + ' '.join(f'{v:+.1f}' for v in where_other) + '）', flush=True)
        # 無関係な波形どうしの相関（別の配置）．相関の下限の目安
        for lo, hi in WINDOWS:
            floor = []
            for seed in data.SEEDS:
                time, a, where = waves['dry', seed]
                other = data.SEEDS[seed % len(data.SEEDS)]
                _, b, where_b = waves['dry', other]
                n = min((where == ring).sum(), (where_b == ring).sum())
                floor.append(stretch(time, a[:, where == ring][:, :n], b[:, where_b == ring][:, :n], lo, hi)[1])
            print(f'     無関係な波形（別の配置の空）窓 {lo:g}–{hi:g}：相関の最大 {np.mean(floor):.3f}')


if __name__ == '__main__':
    main(*(sys.argv[1:2] or ['couple']))
