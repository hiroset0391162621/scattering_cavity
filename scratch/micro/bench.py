"""波長がクラックよりずっと長いときの，境界積分法の未知数の数と 1 周波数の計算時間を測る．"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

import time

import numpy as np

from crackscatter import CrackSet, CrackSystem, Dry, Family, random_cracks
from validation import envelope_data as data
from validation.dense_media import UNIT


def layout(radius, seed=1, filling=None, clear=1.5):
    inside = lambda x, z: float(clear < np.hypot(x, z) < radius)
    drawn = random_cracks(Family(data.DENSITY * np.pi / 4, data.LENGTH, filling or Dry()), (-radius, radius, -radius, radius),
                          seed, weight=inside)
    keep = (np.hypot(drawn.x, drawn.z) > clear) & (np.hypot(drawn.x, drawn.z) < radius)
    return CrackSet(drawn.x[keep], drawn.z[keep], drawn.angle[keep], drawn.half_length[keep], drawn.filling, drawn.kind[keep])


if __name__ == '__main__':
    omega = float(sys.argv[1])
    for radius in map(float, sys.argv[2:]):
        start = time.time()
        cracks = layout(radius)
        made = time.time() - start
        for options in (dict(), dict(extra_basis=1), dict(extra_basis=1, refine=3)):
            start = time.time()
            system = CrackSystem(UNIT, cracks, omega=omega + 0.012j, memory_limit_gb=20.0, **options)
            took = time.time() - start
            print(f'半径 {radius:g}：クラック {len(cracks)} 本（並べるのに {made:.0f} 秒），{options}：未知数 {system.size}，'
                  f'項数 {system.n_basis.min()}–{system.n_basis.max()}（平均 {system.n_basis.mean():.1f}），'
                  f'行列 {24e-9 * system.size ** 2:.2f} GB，{took:.0f} 秒', flush=True)
            del system
