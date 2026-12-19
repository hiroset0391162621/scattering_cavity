"""例 2：クラック帯を通った地震波の波形とコーダ波を直接計算する．

    python3 -m examples.coda_seismograms --workers 5

クラック帯（1500 m x 1000 m）の 300 m 下に震源を置き，帯の 50 m 上に並べた観測点での変位を求める．
地表の反射は含まない．クラックの配置は同じで，中身だけを変えて比べる．
"""
import argparse
import os
import time
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np

from crackscatter import (CrackSet, Dry, Family, Fluid, FluidFilled, LineMoment, PowerLaw, Ricker, Rock,
                          random_cracks, seismograms)
from crackscatter.plotting import INK, SERIES, figure

OUT = Path(__file__).parent / 'output'
ROCK = Rock(vp=1732.0, vs=1000.0, rho=2300.0)
BOX = (-750.0, 750.0, -1000.0, 0.0)
CRACKS = Family(0.2, PowerLaw(40.0, 200.0, 3.0))        # 長さ 40-200 m，密度 0.2
SOURCE = LineMoment(0.0, -1300.0, mxx=1.0, mzz=-1.0, mxz=1.0)       # P波と S波の両方を出す震源
RECEIVERS = np.linspace(-700.0, 700.0, 15), np.full(15, 50.0)
WAVELET = Ricker(3.0)
CASES = {
    '水入り': FluidFilled(Fluid.water(), aperture=0.01),
    '空': Dry(),
}


def envelope(t, u, width=0.3):
    """2 成分の二乗和を width 秒で移動平均し，観測点で平均した振幅．時刻と値を返す．"""
    n = int(round(width / (t[1] - t[0])))
    power = np.mean(np.sum(u ** 2, axis=1), axis=0)
    return np.convolve(t, np.ones(n) / n, mode='valid'), np.sqrt(np.convolve(power, np.ones(n) / n, mode='valid'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--duration', type=float, default=8.0, help='波形の長さ [s]')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)

    layout = random_cracks(CRACKS, BOX, seed=1)
    print(f'クラック {len(layout)} 本，密度 {layout.density(1.5e6):.3f}')
    records = {}
    for name, filling in CASES.items():
        cracks = CrackSet(layout.x, layout.z, layout.angle, layout.half_length, [filling], layout.kind)
        start = time.time()
        records[name] = seismograms(ROCK, cracks, SOURCE, RECEIVERS, WAVELET, args.duration, dt=0.01,
                                    workers=args.workers)
        print(f'{name}：{time.time() - start:.0f} 秒')
    t = records['水入り'].time
    waves = {'クラックなし': records['水入り'].incident, **{k: r.total for k, r in records.items()}}
    unit = np.abs(waves['クラックなし']).max()
    np.savez(OUT / 'coda_seismograms.npz', time=t, x=RECEIVERS[0], z=RECEIVERS[1],
             none=waves['クラックなし'] / unit, water=waves['水入り'] / unit, dry=waves['空'] / unit)

    fig, axes = figure(1, 2, (9.4, 4.0), width_ratios=(1.25, 1))
    station, colours = 10, dict(zip(waves, ('#9a9a9a', SERIES[0], SERIES[2])))
    peak = envelope(t, waves['クラックなし'])[1].max()
    for i, (name, u) in enumerate(waves.items()):
        axes[0].plot(t, u[station, 0] / unit - 1.3 * i, color=INK, lw=0.8)
        axes[0].annotate(name, (0.05, 0.28 - 1.3 * i))
        axes[1].semilogy(*envelope(t, u / peak), color=colours[name], label=name)
    for name, height in (('水入り', 6.2e-2), ('空', 2.0e-1)):
        axes[1].annotate(name, (5.0, height), color=INK)
    axes[0].set(title=f'水平成分の変位（x = {RECEIVERS[0][station]:.0f} m，縦の縮尺は共通）', xlabel='時間 [s]',
                xlim=(0, args.duration), yticks=[])
    axes[0].grid(False)
    axes[0].spines['left'].set_visible(False)
    axes[1].set(title='観測点 15 か所の平均振幅（クラックなしの最大値 = 1）', xlabel='時間 [s]',
                xlim=(0, args.duration), ylim=(2e-3, 2))
    axes[1].minorticks_off()
    axes[1].legend(loc='upper right')
    fig.savefig(OUT / 'coda_seismograms.png')
    print('書き出し先：', OUT)


if __name__ == '__main__':
    main()
