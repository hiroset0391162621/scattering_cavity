"""観測値との比較に使う理論値の表．

クラックの半長 a と母岩の S 波速度を 1 とした単位で，密度と波数ごとに計算して保存する．中身は，大きさによらず
同じ形に書ける 3 種類（空，ばねとして働くガス，開口の変わらない液体）を使う．

    python3 -m observations.theory_grid        # 表を作り直す（約 5 分）
    python3 -m observations.theory_grid --disc # 3 次元（円盤状のクラック）の表を作り直す（約 8 分）．a は円盤の半径

3 次元の表は，密度を半径の 3 乗の和 ÷ 体積と読む．密度の並びは 2 次元と同じで，波数は 2 倍まで広げてある
（3 次元では，輸送平均自由行程が最も短くなる波数が 2 次元より高いため）．
"""
import argparse
import os
import warnings
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np

from crackscatter import (Dry, Family, Fluid, FluidFilled, KawaharaYamashita, Rock, coherent_wave, disc,
                          energy_transport)

CACHE = Path(__file__).parent / 'theory_grid.npz'
CACHE_DISC = Path(__file__).parent / 'theory_grid_disc.npz'
UNIT = Rock(3 ** 0.5, 1.0, 1.0)
FILLINGS = {
    '空': Dry(),
    'ガス（C = 1）': FluidFilled(Fluid(1.0, 1e-3), aperture=2.0, flow=False),
    '液体': KawaharaYamashita(),
}
DENSITY = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4])
KA = np.geomspace(0.1, 10.0, 29)            # 母岩の S 波の波数 × 半長
KA_DISC = np.geomspace(0.1, 20.0, 34)       # 3 次元の表での，母岩の S 波の波数 × 半径
QUANTITIES = ('transport_S', 'transport_P', 'free_S', 'free_P', 'velocity_S', 'velocity_P', 'qinv_S', 'qinv_P')


def calculate(discs=False):
    """{中身: {量: 配列 (密度, 波数)}}．長さは半長（discs なら円盤の半径），速度は母岩の値を単位とする．"""
    spread_of, wave_of = (disc.energy_transport, disc.coherent_wave) if discs else (energy_transport, coherent_wave)
    ka = KA_DISC if discs else KA
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for name, filling in FILLINGS.items():
            table = {q: np.zeros((len(DENSITY), len(ka))) for q in QUANTITIES}
            for i, density in enumerate(DENSITY):
                family, freq = Family(density, 2.0, filling), ka / (2 * np.pi)
                spread, wave = spread_of(UNIT, family, freq), wave_of(UNIT, family, freq)
                for kind, mode, mean, speed in (('S', spread.S, wave.S, UNIT.vs), ('P', spread.P, wave.P, UNIT.vp)):
                    table['transport_' + kind][i] = mode.transport_mean_free_path
                    table['free_' + kind][i] = mode.mean_free_path
                    table['velocity_' + kind][i] = mode.velocity / speed
                    table['qinv_' + kind][i] = mean.qinv
                print(name, density, flush=True)
            out[name] = table
    return out


def load(discs=False):
    cache = CACHE_DISC if discs else CACHE
    if not cache.exists():
        save(calculate(discs), discs)
    with np.load(cache) as data:
        return {name: {q: data[f'{name}/{q}'] for q in QUANTITIES} for name in FILLINGS}


def save(tables, discs=False):
    np.savez(CACHE_DISC if discs else CACHE,
             **{f'{name}/{q}': v for name, table in tables.items() for q, v in table.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--disc', action='store_true', help='3 次元（円盤状のクラック）の表を作る')
    chosen = parser.parse_args()
    save(calculate(chosen.disc), chosen.disc)
