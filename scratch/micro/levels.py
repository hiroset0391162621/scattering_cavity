"""後続波のエネルギーが，中身の変化でどれだけ変わるか（窓ごとの，変化後 ÷ 変化前）．

    python3 scratch/micro/levels.py 80 _extra1 [変化前 変化後]
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

import numpy as np

import analyse as an
import model


def main(radius, tag, first='dry', second='gas'):
    print('理論', {state: values for state, values in an.theory().items() if state in (first, second)})
    for source in ('couple', 'explosion', 'force'):
        time, a, angle, where = model.record(first, radius, source, tag=tag)
        b = model.record(second, radius, source, tag=tag)[1]
        for i, r in enumerate(model.RINGS):
            on = where == i
            if r not in (20.0, 40.0, 60.0):
                continue
            out = []
            for lo in (90.0, 120.0, 150.0, 180.0, 210.0):
                keep = (time >= lo) & (time <= lo + 60)
                energy = lambda w: np.sum(w[:, on][..., keep] ** 2)
                out.append(f'{lo:.0f}–{lo + 60:.0f}: {energy(b) / energy(a):.3f}')
            print(f'  {source:9s} 距離 {r:g}  エネルギーの比（{second} ÷ {first}） ' + '  '.join(out))


if __name__ == '__main__':
    main(float(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else '', *sys.argv[3:5])
