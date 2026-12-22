"""空 → ガス入り（断層型，距離 12）：長さ 8 の窓ごとの相関から，相関の低下の速さ（-ln 相関 ÷ 経過時間）を配置ごとに求める．
あわせて，無関係な波形（別の配置）どうしの相関の最大値（下限の目安）を，同じ窓で求める．"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

import numpy as np

import first_look as fl
from validation import envelope_data as data

err = lambda v: np.std(v, ddof=1) / np.sqrt(len(v))
starts = np.arange(16.0, 56.0, 8.0)
for band in fl.BANDS:
    waves = {(case, seed): fl.record(case, seed, band, 'couple') for case in ('dry', 'gas') for seed in data.SEEDS}
    cc = np.empty((len(data.SEEDS), len(starts)))
    floor = np.empty_like(cc)
    for i, seed in enumerate(data.SEEDS):
        time, a, where = waves['dry', seed]
        b = waves['gas', seed][1]
        other = data.SEEDS[seed % len(data.SEEDS)]
        _, c, where_c = waves['dry', other]
        n = min((where == 1).sum(), (where_c == 1).sum())
        for j, lo in enumerate(starts):
            cc[i, j] = fl.stretch(time, a[:, where == 1], b[:, where == 1], lo, lo + 8.0)[1]
            floor[i, j] = fl.stretch(time, a[:, where == 1][:, :n], c[:, where_c == 1][:, :n], lo, lo + 8.0)[1]
    centre = starts + 4.0
    rate = np.array([np.sum(centre * -np.log(row)) / np.sum(centre ** 2) for row in cc])
    print(f'{band:6s} 相関 ' + ' '.join(f'{m:.2f}±{e:.2f}' for m, e in zip(cc.mean(0), [err(c_) for c_ in cc.T]))
          + f'   低下の速さ {rate.mean():.4f} ± {err(rate):.4f}   無関係な波形 ' + ' '.join(f'{m:.2f}' for m in floor.mean(0)), flush=True)
