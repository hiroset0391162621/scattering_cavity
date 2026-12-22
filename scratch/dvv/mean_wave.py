"""平均的な波（観測点と配置について平均した直達波）の着く時刻のずれを測り，理論の速度の変化と比べる．

爆発の震源の動径成分を円周と 6 通りの配置で平均すると，平均的な P波の見積もりになる．断層型の震源の横成分に放射の形
（方位の 2 倍の正弦）を掛けて平均すると，平均的な S波の見積もりになる．2 つの状態の平均波形の時間のずれ tau（b が a より
tau だけ早い）から，dv/v = tau / (距離 / 速度) を求める．誤差は配置を 1 つずつ抜いた見積もり（ジャックナイフ）．
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

import warnings

import numpy as np
from scipy.interpolate import CubicSpline

import first_look as fl
from validation import envelope_data as data

HALF = {'low': 9.0, 'middle': 4.5, 'high': 2.5}          # 直達波のまわりに取る窓の半分の幅
LAGS = np.arange(-1.5, 1.5001, 0.005)


def stack(case, band, kind, ring, skip=None):
    """平均波形．kind は 'P'（爆発，動径）か 'S'（断層型，横成分 × 放射の形）．"""
    total, norm = 0.0, 0.0
    for seed in data.SEEDS:
        if seed == skip:
            continue
        d = np.load(data.FOLDER / f'{case}_{seed}.npz')
        angle = np.arctan2(d['z'], d['x'])
        time, wave, where = fl.record(case, seed, band, 'explosion' if kind == 'P' else 'couple')
        on = where == ring
        if kind == 'P':
            part = wave[0][on] * np.cos(angle[on])[:, None] + wave[1][on] * np.sin(angle[on])[:, None]
            shape = np.ones(on.sum())
        else:
            part = -wave[0][on] * np.sin(angle[on])[:, None] + wave[1][on] * np.cos(angle[on])[:, None]
            shape = np.sin(2 * angle[on])
        total = total + (part * shape[:, None]).sum(axis=0)
        norm += (shape ** 2).sum()
    return time, total / norm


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


for band in fl.BANDS:
    speeds = fl.theory(band)
    for kind in 'PS':
        for ring, radius in list(enumerate(data.RINGS))[:2]:
            cache = {(case, skip): stack(case, band, kind, ring, skip) for case in ('dry', 'gas', 'liquid') for skip in (None, *data.SEEDS)}
            for first, second in fl.PAIRS:
                v = speeds[first]['PS'.index(kind)]
                arrival = radius / v
                window = (arrival - HALF[band], arrival + HALF[band])
                def measure(skip):
                    time, a = cache[first, skip]
                    b = cache[second, skip][1]
                    tau, cc = shift(time, a, b, *window)
                    return tau / arrival * 100, cc
                full, cc = measure(None)
                parts = np.array([measure(s)[0] for s in data.SEEDS])
                error = np.sqrt((len(parts) - 1) / len(parts) * np.sum((parts - parts.mean()) ** 2))
                predicted = (speeds[second]['PS'.index(kind)] / v - 1) * 100
                time, a = cache[first, None]
                keep = (time >= window[0]) & (time <= window[1])
                level = np.sqrt(np.mean(a[keep] ** 2))
                print(f'{band:6s} {kind} r={radius:g} {first:>4s}→{second:6s}  測定 dv/v {full:+6.2f} ± {error:.2f}%   理論 {predicted:+6.2f}%   相関 {cc:.3f}', flush=True)
