"""展開の項数（+1 と +3）で，窓ごとの波形，dv/v，相関がどれだけ変わるかを見る（半径 40 の並び）．
あわせて，散乱体のない場合の波形の，後ろの窓での大きさ（時間波形に戻すときの誤差の目安）を見る．"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

import numpy as np

import analyse as an
import model

radius = 40.0
for source in ('couple', 'explosion'):
    time, a1, angle, where = model.record('dry', radius, source, tag='_extra1')
    b1 = model.record('gas', radius, source, tag='_extra1')[1]
    a3 = model.record('dry', radius, source, tag='')[1]
    b3 = model.record('gas', radius, source, tag='')[1]
    plain = model.record('dry', radius, source, tag='', plain=True)[1]
    on = where == 1
    top = np.sqrt(np.sum(plain[:, on] ** 2, axis=0).mean(axis=0).max())
    print(f'震源 {source}，距離 20')
    for lo in np.arange(0.0, 211.0, 30.0):
        hi = lo + 60.0
        keep = (time >= lo) & (time <= hi)
        rms = lambda w: np.sqrt(np.sum(w[:, on][..., keep] ** 2, axis=0).mean())
        e1, c1, _ = an.stretch(time, a1[:, on], b1[:, on], max(lo, 1.0), hi)
        e3, c3, _ = an.stretch(time, a3[:, on], b3[:, on], max(lo, 1.0), hi)
        print(f'  窓 {lo:4.0f}–{hi:4.0f}：大きさ {rms(a3) / top:.4f}  項数による波形の差 ÷ 波形 {rms(a1 - a3) / rms(a3):.5f}（空） {rms(b1 - b3) / rms(b3):.5f}（ガス入り）'
              f'  dv/v {e1 * 100:+.3f} / {e3 * 100:+.3f}%  相関 {c1:.4f} / {c3:.4f}   散乱体なしの波形の大きさ {rms(plain) / top:.2e}')
