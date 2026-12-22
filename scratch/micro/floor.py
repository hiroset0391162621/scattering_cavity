"""時間波形に戻すときの誤差の目安．散乱体のない場合の波形の，後ろの窓での大きさ（最大を 1）を，クラックがある場合と並べる．

    python3 scratch/micro/floor.py 80 _extra1
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

import numpy as np

import model


def main(radius, tag, state='dry'):
    print(f'散乱体のない場合の波形の，窓ごとの大きさ（最大を 1）と，{state} の場合の大きさ')
    for source in ('couple', 'explosion', 'force'):
        time, a, angle, where = model.record(state, radius, source, tag=tag)
        plain = model.record(state, radius, source, tag=tag, plain=True)[1]
        for i, r in enumerate(model.RINGS):
            on = where == i
            if r not in (20.0, 60.0):
                continue
            top = np.sqrt(np.sum(plain[:, on] ** 2, axis=0).mean(axis=0).max())
            out = []
            for lo in (120.0, 150.0, 180.0, 210.0):
                keep = (time >= lo) & (time <= lo + 60)
                rms = lambda w: np.sqrt(np.sum(w[:, on][..., keep] ** 2, axis=0).mean()) / top
                out.append(f'{lo:.0f}–{lo + 60:.0f}: {rms(plain):.1e} / {rms(a):.3f}')
            print(f'  {source:9s} 距離 {r:g}  ' + '   '.join(out))


if __name__ == '__main__':
    main(float(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else '', *sys.argv[3:4])
