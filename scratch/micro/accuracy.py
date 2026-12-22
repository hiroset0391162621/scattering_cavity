"""小さい並び（半径 40，500 本）で，面のずれの展開の項数を変えたときの散乱波の差と，エネルギーの釣り合いを見る．"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

import time

import numpy as np

import model
from crackscatter import CrackSystem, PlaneWave
from validation.dense_media import UNIT

radius = float(sys.argv[1]) if len(sys.argv) > 1 else 40.0
for state in sys.argv[2:] or model.FIRST:            # 例：python3 scratch/micro/accuracy.py 40 liquid
    cracks = model.layout(state, radius)
    x, z, ring = model.receivers(cracks, radius)
    for omega in (model.OMEGA[2], model.OMEGA[8], model.OMEGA[14]):
        found = {}
        for extra in (1, 2, 3, 5):
            start = time.time()
            system = CrackSystem(UNIT, cracks, omega=omega, extra_basis=extra, memory_limit_gb=24.0)
            found[extra] = (system.solve(list(model.SOURCES.values())).scattered(x, z), system.size, time.time() - start)
        fine = found[5][0]
        text = '  '.join(f'項数 +{e}（未知数 {found[e][1]}，{found[e][2]:.0f} 秒）：差 {100 * np.sqrt((np.abs(found[e][0] - fine) ** 2).sum() / (np.abs(fine) ** 2).sum()):.4f}%'
                         for e in (1, 2, 3))
        print(f'{state:4s} ka = {omega.real:.3f}  {text}', flush=True)
    for omega in (0.15, 0.25, 0.35):
        for extra in (1, 3):
            field = CrackSystem(UNIT, cracks, omega=omega, extra_basis=extra, memory_limit_gb=24.0).solve([PlaneWave('P', 20.0), PlaneWave('S', -35.0)])
            e = [field.cross_sections(k) for k in (0, 1)]
            print(f'{state:4s} ka = {omega:.2f} 項数 +{extra}：エネルギーの釣り合い P {(e[0]["scattered"] + e[0]["absorbed"]) / e[0]["removed"]:.6f}  S {(e[1]["scattered"] + e[1]["absorbed"]) / e[1]["removed"]:.6f}'
                  f'   散乱断面積の合計 ÷ 面積（1 / 平均自由行程の目安）P {e[0]["scattered"] / (np.pi * radius ** 2):.5f}  S {e[1]["scattered"] / (np.pi * radius ** 2):.5f}', flush=True)
