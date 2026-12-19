"""観測値との比較に使う理論値の表．

クラックの半長 a と母岩の S 波速度を 1 とした単位で，密度と波数ごとに計算して保存する．中身は，大きさによらず
同じ形に書ける 3 種類（空，ばねとして働くガス，開口の変わらない液体）を使う．

    python3 -m observations.theory_grid        # 表を作り直す（約 5 分）
"""
import os
import warnings
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np

from crackscatter import Dry, Family, Fluid, FluidFilled, KawaharaYamashita, Rock, coherent_wave, energy_transport

CACHE = Path(__file__).parent / 'theory_grid.npz'
UNIT = Rock(3 ** 0.5, 1.0, 1.0)
FILLINGS = {
    '空': Dry(),
    'ガス（C = 1）': FluidFilled(Fluid(1.0, 1e-3), aperture=2.0, flow=False),
    '液体': KawaharaYamashita(),
}
DENSITY = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4])
KA = np.geomspace(0.1, 10.0, 29)            # 母岩の S 波の波数 × 半長
QUANTITIES = ('transport_S', 'transport_P', 'free_S', 'free_P', 'velocity_S', 'velocity_P', 'qinv_S', 'qinv_P')


def calculate():
    """{中身: {量: 配列 (密度, 波数)}}．長さは半長，速度は母岩の値を単位とする．"""
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for name, filling in FILLINGS.items():
            table = {q: np.zeros((len(DENSITY), len(KA))) for q in QUANTITIES}
            for i, density in enumerate(DENSITY):
                family, freq = Family(density, 2.0, filling), KA / (2 * np.pi)
                spread, wave = energy_transport(UNIT, family, freq), coherent_wave(UNIT, family, freq)
                for kind, mode, mean, speed in (('S', spread.S, wave.S, UNIT.vs), ('P', spread.P, wave.P, UNIT.vp)):
                    table['transport_' + kind][i] = mode.transport_mean_free_path
                    table['free_' + kind][i] = mode.mean_free_path
                    table['velocity_' + kind][i] = mode.velocity / speed
                    table['qinv_' + kind][i] = mean.qinv
                print(name, density, flush=True)
            out[name] = table
    return out


def load():
    if not CACHE.exists():
        save(calculate())
    with np.load(CACHE) as data:
        return {name: {q: data[f'{name}/{q}'] for q in QUANTITIES} for name in FILLINGS}


def save(tables):
    np.savez(CACHE, **{f'{name}/{q}': v for name, table in tables.items() for q, v in table.items()})


if __name__ == '__main__':
    save(calculate())
