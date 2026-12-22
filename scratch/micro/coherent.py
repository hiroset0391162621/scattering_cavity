"""後続波の中身を見る．円周上の波を，震源の対称性に合う方位の成分（そろった部分：直達波と，領域の縁からの反射）と，
残り（ばらばらの部分：クラックの並びのむらによる散乱）に分け，それぞれの大きさ，dv/v，相関を窓ごとに測る．

そろった部分は，震源が爆発なら方位によらない成分（次数 0），力なら次数 1，断層型なら次数 2 の成分．
動径成分と横成分を別々に扱う．
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

import numpy as np

import analyse as an
import model

ORDER = {'explosion': 0, 'force': 1, 'couple': 2}


def split(wave, angle, order):
    """(そろった部分の係数（成分, 余弦と正弦, 時刻）, そろった部分の波形, 残り)．wave は (動径と横, 観測点, 時刻)．"""
    design = np.ones((len(angle), 1)) if order == 0 else np.stack([np.cos(order * angle), np.sin(order * angle)], axis=1)
    coefficient = np.array([np.linalg.lstsq(design, part, rcond=None)[0] for part in wave])
    smooth = np.array([design @ c for c in coefficient])
    return coefficient, smooth, wave - smooth


def main(radius, tag, first='dry', second='gas', rings=(20.0, 40.0, 60.0)):
    grid = None if (first, second) == ('dry', 'gas') else an.WIDE
    for source in ('explosion', 'couple', 'force'):
        time, a, angle, where = model.record(first, radius, source, tag=tag)
        b = model.record(second, radius, source, tag=tag)[1]
        plain = model.record(first, radius, source, tag=tag, plain=True)[1]
        for i, r in enumerate(model.RINGS):
            on = where == i
            if not on.any() or r not in rings:
                continue
            top = np.sqrt(np.sum(plain[:, on] ** 2, axis=0).mean(axis=0).max())
            pa = an.parts(a[:, on], angle[on])
            pb = an.parts(b[:, on], angle[on])
            wa = np.array([pa['radial'], pa['transverse']])
            wb = np.array([pb['radial'], pb['transverse']])
            ca, sa, ra = split(wa, angle[on], ORDER[source])
            cb, sb, rb = split(wb, angle[on], ORDER[source])
            print(f'震源 {source}，距離 {r:g}（そろった部分は次数 {ORDER[source]}）')
            for lo in np.arange(0.0, time[-1] - 59.0, 30.0):
                hi = lo + 60.0
                keep = (time >= lo) & (time <= hi)
                energy = lambda w: np.sum(w[..., keep] ** 2) / on.sum() / keep.sum()
                total = energy(wa)
                text = f'  窓 {lo:4.0f}–{hi:4.0f}：大きさ {np.sqrt(total) / top:.3f}  そろった部分のエネルギーの割合 動径 {energy(sa[0]) / total:.2f} 横 {energy(sa[1]) / total:.2f}'
                for name, x, y in (('そろった動径', ca[0], cb[0]), ('そろった横', ca[1], cb[1]), ('残り', ra, rb)):
                    if np.sum(x[..., keep] ** 2) < 1e-4 * total * on.sum() * keep.sum() / max(1, x.shape[0] if x.ndim == 2 else 1) and name != '残り':
                        text += f'  ｜{name}：—'
                        continue
                    e, cc, zero = an.stretch(time, x, y, max(lo, 1.0), hi, grid)
                    text += f'  ｜{name}：dv/v {e * 100:+5.2f}% 相関 {cc:.3f}'
                print(text, flush=True)


if __name__ == '__main__':
    main(float(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else '', *sys.argv[3:5])
