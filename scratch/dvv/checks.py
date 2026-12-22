"""first_look.py の確認．(1) 引き伸ばしの符号，(2) 理論の平均的な波の速度の周波数依存，(3) 円と震源を変えたときの値，
(4) 相関の低下の経過時間による変化（空 → ガス入り）．"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

import warnings

import numpy as np

import first_look as fl
from crackscatter import Family, coherent_wave
from validation import envelope_data as data
from validation.dense_media import UNIT

err = lambda v: np.std(v, ddof=1) / np.sqrt(len(v))

print('(1) 符号の確認：b(t) = a(1.01 t)（1% 速い）を与える')
time, a, where = fl.record('dry', 1, 'middle', 'couple')
from scipy.interpolate import CubicSpline
b = CubicSpline(time, a, axis=-1)(np.clip(time * 1.01, time[0], time[-1]))
on = where == 1
print('    測った e =', [round(float(fl.stretch(time, a[:, on], b[:, on], lo, hi)[0]) * 100, 3) for lo, hi in fl.WINDOWS], '%（+1.000 なら正しい）')

print('(2) 理論：平均的な波の位相速度（母岩の S波 1，P波 1.732）')
omega = np.array([0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0, 1.2, 1.4, 1.7, 2.1, 2.8, 3.5, 4.2, 5.6])
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    c = {case: coherent_wave(UNIT, Family(data.DENSITY, data.LENGTH, f), omega / (2 * np.pi)) for case, f in data.FILLINGS.items()}
print('    ka     ' + ' '.join(f'{w:6.2f}' for w in omega))
for wave in 'SP':
    for case in ('dry', 'gas', 'liquid'):
        print(f'    {wave} {case:7s}' + ' '.join(f'{v:6.3f}' for v in getattr(c[case], wave).velocity))
    print(f'    {wave} gas/dry-1 %' + ' '.join(f'{(g / d - 1) * 100:+6.2f}' for g, d in zip(getattr(c["gas"], wave).velocity, getattr(c["dry"], wave).velocity)))

print('(3) 空 → ガス入り：円と震源を変える（窓 16–56 と 40–56）')
for source in ('couple', 'explosion', 'force'):
    for band in fl.BANDS:
        waves = {(case, seed): fl.record(case, seed, band, source) for case in ('dry', 'gas') for seed in data.SEEDS}
        line = f'    {source:9s} {band:6s}'
        for ring, radius in enumerate(data.RINGS):
            for lo, hi in ((16.0, 56.0),):
                found = []
                for seed in data.SEEDS:
                    time, a, where = waves['dry', seed]
                    b = waves['gas', seed][1]
                    on = where == ring
                    found.append(fl.stretch(time, a[:, on], b[:, on], lo, hi)[:2])
                e, cc = np.array(found).T
                line += f'  r={radius:g}: {e.mean() * 100:+.2f}±{err(e) * 100:.2f}% cc {cc.mean():.2f}'
        print(line, flush=True)

print('(4) 空 → ガス入り，断層型，距離 12：窓（長さ 8）ごとの dv/v と相関')
for band in fl.BANDS:
    waves = {(case, seed): fl.record(case, seed, band, 'couple') for case in ('dry', 'gas') for seed in data.SEEDS}
    for lo in np.arange(0.0, 56.0, 8.0):
        found = []
        for seed in data.SEEDS:
            time, a, where = waves['dry', seed]
            b = waves['gas', seed][1]
            on = where == 1
            found.append(fl.stretch(time, a[:, on], b[:, on], lo, lo + 8.0)[:3])
        e, cc, plain = np.array(found).T
        print(f'    {band:6s} 窓 {lo:4.0f}–{lo + 8:4.0f}  dv/v {np.median(e) * 100:+6.2f}%（中央値）  相関 {cc.mean():.3f} ± {err(cc):.3f}'
              f'  -ln(相関)/時刻 {-np.log(cc.mean()) / (lo + 4):.4f}  引き伸ばし前 {plain.mean():.3f}', flush=True)
