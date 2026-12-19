"""例 1：火山の浅部を想定し，クラックの中身によって減衰と平均自由行程がどう変わるかを理論で求める．

    python3 -m examples.volcano_attenuation

条件を変えるには，下の ROCK，LENGTHS，DENSITY，FILLINGS を書き換える．
"""
import csv
from pathlib import Path

import numpy as np

from crackscatter import Dry, Family, Fluid, FluidFilled, PowerLaw, Rock, coherent_wave
from crackscatter.plotting import SERIES, figure, label_ends

OUT = Path(__file__).parent / 'output'
ROCK = Rock(vp=1732.0, vs=1000.0, rho=2300.0)
LENGTHS = PowerLaw(20.0, 200.0, 3.0)            # 長さ 20-200 m，本数は L^-3 に比例
DENSITY = 0.2
FILLINGS = {
    '水': FluidFilled(Fluid.water(), aperture=0.01),
    '水蒸気': FluidFilled(Fluid.gas(pressure=2e6, temperature=520.0), aspect=1e-3),
    '空': Dry(),
}


def main():
    OUT.mkdir(exist_ok=True)
    freq = np.geomspace(1.0, 15.0, 40)
    rows, waves = [], {}
    for name, filling in FILLINGS.items():
        waves[name] = coherent_wave(ROCK, Family(DENSITY, LENGTHS, filling), freq)
        if isinstance(filling, FluidFilled):
            print(f'{name}：長さ 100 m でのスティフネス C = {filling.stiffness_number(ROCK, 100.0):.3g}')
        for kind in 'PS':
            w = getattr(waves[name], kind)
            rows += [[name, kind, *(f'{v:.5g}' for v in values)] for values in
                     zip(freq, w.velocity, w.qinv, w.mean_free_path, w.absorbed_share)]
    with open(OUT / 'volcano_attenuation.csv', 'w', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerows([['中身', '波', '周波数 Hz', '速度 m/s', '1/Q', '平均自由行程 m', '吸収の割合'], *rows])

    fig, axes = figure(1, 2, (8.6, 3.9), sharey=True)
    for ax, kind in zip(axes, 'SP'):
        for (name, w), colour in zip(waves.items(), SERIES):
            ax.loglog(freq, getattr(w, kind).mean_free_path, color=colour, label=name)
        ax.set(title=f'{kind} 波', xlabel='周波数 [Hz]', xlim=(1, 22), ylim=(30, 3e5), xticks=(1, 2, 5, 10),
               xticklabels=('1', '2', '5', '10'), yticks=(100, 1000, 10000, 100000),
               yticklabels=('100', '1,000', '10,000', '100,000'))
        ax.minorticks_off()
        label_ends(ax, freq[-1], [getattr(w, kind).mean_free_path[-1] for w in waves.values()], list(waves))
    axes[0].set_ylabel('散乱の平均自由行程 [m]')
    axes[0].legend(title='クラックの中身', loc='lower left')
    fig.savefig(OUT / 'volcano_attenuation.png')
    print('書き出し先：', OUT)


if __name__ == '__main__':
    main()
