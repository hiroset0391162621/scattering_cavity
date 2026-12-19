"""理論（coherent_wave）と多数クラックの直接計算を比べる．

    python3 -m validation.dense_media run --workers 5     # 直接計算（約 25 分．途中で止めても続きから再開する）
    python3 -m validation.dense_media arrange             # 配置の効果（約 8 分．同じく再開できる）
    python3 -m validation.dense_media table               # 理論 ÷ 直接計算の表
    python3 -m validation.dense_media figure              # docs/figures に図を作る

直接計算と配置の効果は results/ に保存してある．理論の値は表や図を作るたびに計算する．
"""
import argparse
import csv
import os
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np

from crackscatter import (Dry, Family, Fluid, FluidFilled, KawaharaYamashita, PowerLaw, Rock, arrangement_effect,
                          coherent_wave, measure_mean_wave, random_cracks)

RESULTS = Path(__file__).parent / 'results' / 'dense_media.csv'
EFFECTS = Path(__file__).parent / 'results' / 'arrangement.csv'
FORMS = ('ky', 'k2', 'compliance', 'differential')

UNIT, VOLCANO = Rock(3 ** 0.5, 1.0, 1.0), Rock(1732.0, 1000.0, 2300.0)
THICKNESS = {0.1: 24.0, 0.2: 20.0, 0.3: 16.0, 0.4: 13.0}


def gas(stiffness):
    """スティフネス C の，ばねとして働くガス（長さ 2，開口 2 のときに C = 体積弾性率）．"""
    return FluidFilled(Fluid(stiffness, 1e-3), aperture=2.0, flow=False)


FILLINGS = {
    'liquid': KawaharaYamashita(),              # 開口が変化しない（水などの液体）
    'viscous': KawaharaYamashita(1.0),          # 同じ条件で粘性抵抗 σ=1
    'gas C=3': gas(3.0),
    'dry': Dry(),
}


def clustered(population, box, seed, gap, reach=3.0, spacing=10.0):
    """塊に分かれて集まった配置．塊の広がりは標準偏差 reach，塊 1 つあたりの面積は spacing の 2 乗．"""
    rng, margin = np.random.default_rng([seed, 1]), 3 * reach
    x0, x1, z0, z1 = box[0] - margin, box[1] + margin, box[2] - margin, box[3] + margin
    n = rng.poisson((x1 - x0) * (z1 - z0) / spacing ** 2)
    cx, cz = rng.uniform(x0, x1, n), rng.uniform(z0, z1, n)
    weight = lambda x, z: min(1.0, 0.02 + np.exp(-((x - cx) ** 2 + (z - cz) ** 2) / (2 * reach ** 2)).sum())
    return random_cracks(population, box, seed, gap, weight)


@dataclass
class Condition:
    case: str
    family: Family
    x: float                # 長さの揃ったクラックでは S 波の波数 × 半長，それ以外は周波数 [Hz]
    thickness: float
    repeat: int = 12
    gap: float = 0.1        # 最短距離の下限（半長に対する比）

    @property
    def key(self):
        return self.case, self.family.density, self.x

    @property
    def layout(self):
        return clustered if self.case.endswith('clustered') else random_cracks

    @property
    def rock(self):
        return VOLCANO if self.case == 'water' else UNIT

    @property
    def freq(self):
        return self.x if self.case == 'water' else self.x / (2 * np.pi)

    @property
    def width(self):
        return 3000.0 if self.case == 'water' else 100.0


def conditions():
    """計算する条件．乱数の種は並び順で決まるので，追加するときは末尾に足す．"""
    for case, filling in FILLINGS.items():          # 長さ 2 の揃ったクラック
        for density, thickness in THICKNESS.items():
            for ka in (0.5, 1.0, 2.0):
                repeat = 16 if case in ('liquid', 'viscous') else 12
                yield Condition(case, Family(density, 2.0, filling), ka, thickness, repeat)
    water = FluidFilled(Fluid.water(), aperture=0.01)           # 長さ 40-200 m，開口 1 cm の水
    for density in (0.1, 0.3):
        for freq in (2.0, 4.0, 8.0):
            yield Condition('water', Family(density, PowerLaw(40.0, 200.0, 3.0), water), freq, 600.0)
    for c in (0.1, 0.3, 1.0):                                   # 空に近いガス
        for ka in (0.5, 1.0):
            yield Condition(f'gas C={c:g}', Family(0.3, 2.0, gas(c)), ka, THICKNESS[0.3])
    for case in ('liquid', 'dry'):                              # 間隔を広く取り，配置を均等に近づけた場合
        yield Condition(f'{case}, spaced', Family(0.2, 2.0, FILLINGS[case]), 0.5, THICKNESS[0.2], gap=0.6)
    for case in ('liquid', 'dry'):                              # 塊に分かれて集まった場合
        for ka in (0.5, 1.0):
            yield Condition(f'{case}, clustered', Family(0.1, 2.0, FILLINGS[case]), ka, THICKNESS[0.1], repeat=24)
    # 波長がクラック長より短い場合．減衰が強いので帯を薄くする
    for case, density, thickness in (('liquid', 0.1, 20.0), ('dry', 0.1, 10.0), ('liquid', 0.2, 10.0), ('dry', 0.2, 5.5)):
        yield Condition(case, Family(density, 2.0, FILLINGS[case]), 4.0, thickness, repeat=16)


def read(path):
    if not path.exists():
        return []
    with open(path, newline='') as f:
        return [{k: v if k in ('case', 'wave') else float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def fill_in(path, columns, calculate):
    """まだ結果のない条件を順に計算し，1 条件ごとに CSV へ書き足す．"""
    done = {(r['case'], r['density'], r['x']) for r in read(path)}
    todo = [(i, c) for i, c in enumerate(conditions()) if c.key not in done]
    path.parent.mkdir(exist_ok=True)
    start = time.time()
    for count, (i, c) in enumerate(todo, 1):
        rows, new = calculate(i, c), not path.exists()
        with open(path, 'a', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerows([columns] * new + [[*c.key, wave, *(f'{v:.6g}' for v in values)]
                                                for wave, values in rows.items()])
        print(f'{count}/{len(todo)} {c.case} 密度 {c.family.density} {c.x} 経過 {time.time() - start:.0f} 秒', flush=True)


def run(workers):
    def calculate(i, c):
        waves = measure_mean_wave(c.rock, c.family, c.freq, c.width, c.thickness, c.repeat, seed=1000 * (i + 1),
                                  gap=c.gap, workers=workers, layout=c.layout)
        return {w: (m.qinv, m.qinv_error, m.velocity, m.velocity_error, m.remaining) for w, m in waves.items()}
    fill_in(RESULTS, ['case', 'density', 'x', 'wave', 'qinv', 'qinv_error', 'velocity', 'velocity_error', 'remaining'],
            calculate)


def arrange():
    def calculate(i, c):
        side = 4000.0 if c.case == 'water' else 90.0
        repeat = 40 if c.layout is clustered else 10
        layouts = [c.layout(c.family, (0, side, 0, side), 500 + s, c.gap) for s in range(repeat)]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')         # 波長の短い条件も，比較のために計算する
            effect = arrangement_effect(c.rock, c.family, c.freq, layouts, (0, side, 0, side))
        return {w: (effect[w][0], effect[w + '_error'][0]) for w in 'PS'}
    fill_in(EFFECTS, ['case', 'density', 'x', 'wave', 'effect', 'effect_error'], calculate)


def compare():
    """直接計算の行に，理論の 1/Q と速度を加えて返す．

    'arranged' は既定の理論に配置の効果を掛けたもの．'recommended' は勧める使い方で，S 波の波数 × 半長
    （長さに幅があるときは密度で重みを付けた平均）が 1.5 以下なら 'arranged'，それより短い波では既定の理論．
    """
    known = {c.key: c for c in conditions()}
    effects = {(r['case'], r['density'], r['x'], r['wave']): (r['effect'], r['effect_error']) for r in read(EFFECTS)}
    rows, theory = read(RESULTS), {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for r in rows:
            key = r['case'], r['density'], r['x']
            if key not in theory:
                c = known[key]
                theory[key] = {f: coherent_wave(c.rock, c.family, c.freq, form=f) for f in FORMS}
            waves = {form: getattr(w, r['wave']) for form, w in theory[key].items()}
            r['effect'], r['effect_error'] = effects.get((*key, r['wave']), (np.nan, np.nan))
            waves['arranged'] = waves['differential'].with_arrangement(r['effect'])
            half, density = known[key].family.classes()
            r['ka'] = 2 * np.pi * known[key].freq / known[key].rock.vs * np.sum(half * density) / np.sum(density)
            waves['recommended'] = waves['arranged' if r['ka'] <= 1.5 else 'differential']
            for form, w in waves.items():
                r['qinv_' + form], r['velocity_' + form] = w.qinv[0], w.velocity[0]
    return rows


def table():
    names = (*FORMS, 'arranged', 'recommended')
    print('1/Q の理論 ÷ 直接計算．± は直接計算の誤差，速度の差は既定の理論 - 直接計算')
    print(f'{"":19s}{"波":2s}{"x":>3s} {"密度":>2s} ' + ''.join(f'{f:>13s}' for f in names) + '    誤差  速度の差')
    for r in sorted(compare(), key=lambda r: (r['case'], r['wave'] != 'S', r['x'], r['density'])):
        cells = ''.join(f"{r['qinv_' + f] / r['qinv']:13.2f}" for f in names)
        print(f"{r['case']:20s}{r['wave']:2s}{r['x']:4g} {r['density']:5.2f}{cells}   ±{r['qinv_error'] / r['qinv']:4.0%}"
              f"  {r['velocity_differential'] / r['velocity'] - 1:+6.1%}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=('run', 'arrange', 'table', 'figure'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.action == 'run':
        run(args.workers)
    elif args.action == 'arrange':
        arrange()
    elif args.action == 'table':
        table()
    else:
        from validation.figures import dense_media
        dense_media(compare())
