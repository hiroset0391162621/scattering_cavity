"""多重散乱の理論（energy_transport）を，多数クラックの直接計算と比べる．

    python3 -m validation.transport_check run --workers 4     # 直接計算（約 2 分．途中で止めても続きから再開する）
    python3 -m validation.transport_check table               # 直接計算と理論の表（理論はそのつど計算する）

厚さ H，幅 W の帯にクラックを置き，下から平面波を当てる．直接計算では，遠方の散乱波から，下向きに戻る
エネルギーと，もう一方の種類の波に変わって上へ抜けるエネルギーを求める（入射したエネルギーに対する割合）．
理論の側は，energy_transport が返す平均自由行程と散乱の向きの分布を使い，エネルギーの粒を 1 つずつ追う方法
（放射伝達のモンテカルロ計算）で同じ量を求める．合わせ込む量はない．

帯が薄いと 1 回の散乱の向きの分布を，厚いと輸送平均自由行程を確かめることになる．
"""
import argparse
import csv
import os
import warnings
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np

from crackscatter import CrackSystem, Family, PlaneWave, arrangement_effect, random_cracks
from crackscatter.meanwave import run_many
from crackscatter.transport import energy_transport
from validation.dense_media import FILLINGS, UNIT

RESULTS = Path(__file__).parent / 'results' / 'transport_check.csv'
COLUMNS = ['case', 'density', 'ka', 'thickness', 'wave', 'quantity', 'direct', 'direct_error']
QUANTITIES = ('back_same', 'back_converted', 'through_converted')
REPEAT = 10


def conditions():
    """(中身, 密度, S 波の波数 × 半長, 帯の厚さ)．クラックの長さは 2．追加するときは末尾に足す．"""
    for case in ('dry', 'liquid'):
        for ka, thicknesses in ((1.0, (6.0, 20.0)), (2.0, (5.0, 16.0)), (4.0, (4.0, 14.0))):
            for thickness in thicknesses:
                yield case, 0.2, ka, thickness


def width_of(thickness):
    return max(60.0, 6 * thickness)


def _direct(args):
    case, density, ka, thickness, seed = args
    width = width_of(thickness)
    cracks = random_cracks(Family(density, 2.0, FILLINGS[case]), (-width / 2, width / 2, 0.0, thickness), seed)
    field = CrackSystem(UNIT, cracks, ka / (2 * np.pi), extra_basis=4).solve([PlaneWave('P'), PlaneWave('S')])
    out = []
    for i in (0, 1):
        toward, pattern = field.scattering_pattern(i)
        step, back = toward[1] - toward[0], np.cos(toward) < 0
        share = lambda q, where: pattern[q, where].sum() * step / width
        out.append((share(i, back), share(1 - i, back), share(1 - i, ~back)))
    return out


def random_walk(result, kind, width, thickness, n=400_000, seed=0):
    """エネルギーの粒を追い，帯から出るときの向きと波の種類ごとに，入射したエネルギーに対する割合を求める．

    result は energy_transport の結果（周波数は 1 つ）．帯の外では散乱されず，境界での反射や屈折は考えない．
    """
    rng = np.random.default_rng(seed)
    step = result.angle[1] - result.angle[0]
    free = np.array([result.P.mean_free_path[0], result.S.mean_free_path[0]])
    # 散乱のあとの（波の種類，角度）を選ぶための累積分布
    chance = result.pattern[0].reshape(2, -1) * step
    cumulative = np.cumsum(chance / chance.sum(1, keepdims=True), axis=1)
    n_angles = len(result.angle)
    start = 'PS'.index(kind)
    mode = np.full(n, start)
    x, z, heading = rng.uniform(-width / 2, width / 2, n), np.zeros(n), np.zeros(n)     # 向きは真上から測る
    alive, scattered = np.ones(n, bool), np.zeros(n, bool)
    tally = dict.fromkeys(QUANTITIES, 0.0)
    while alive.any():
        i = np.flatnonzero(alive)
        path = rng.exponential(free[mode[i]])
        x[i] += path * np.sin(heading[i])
        z[i] += path * np.cos(heading[i])
        out = (z[i] < 0) | (z[i] > thickness) | (np.abs(x[i]) > width / 2)
        gone = i[out]
        back, same = np.cos(heading[gone]) < 0, mode[gone] == start
        tally['back_same'] += np.sum(back & same & scattered[gone])
        tally['back_converted'] += np.sum(back & ~same)
        tally['through_converted'] += np.sum(~back & ~same)
        alive[gone] = False
        i = i[~out]
        pick = np.minimum(_pick(cumulative, mode[i], rng.random(len(i))), 2 * n_angles - 1)
        turn = result.angle[pick % n_angles] + rng.uniform(-step / 2, step / 2, len(i))
        heading[i] += turn
        mode[i] = pick // n_angles
        scattered[i] = True
    return {name: value / n for name, value in tally.items()}


def _pick(cumulative, mode, u):
    out = np.empty(len(u), int)
    for m in (0, 1):
        out[mode == m] = np.searchsorted(cumulative[m], u[mode == m])
    return out


def effect_of_arrangement(case, density, ka):
    """交わらない配置での散乱の強さの倍率．"""
    family, box = Family(density, 2.0, FILLINGS[case]), (0.0, 90.0, 0.0, 90.0)
    layouts = [random_cracks(family, box, 500 + s) for s in range(10)]
    return arrangement_effect(UNIT, family, ka / (2 * np.pi), layouts, box)


def read():
    if not RESULTS.exists():
        return []
    with open(RESULTS, newline='') as f:
        return [{k: v if k in ('case', 'wave', 'quantity') else float(v) for k, v in row.items()}
                for row in csv.DictReader(f)]


def run(workers):
    done = {(r['case'], r['density'], r['ka'], r['thickness']) for r in read()}
    RESULTS.parent.mkdir(exist_ok=True)
    for number, key in enumerate(conditions()):
        if key in done:
            continue
        results = np.array(run_many(_direct, [(*key, 3000 * (number + 1) + s) for s in range(REPEAT)], workers))
        mean, error = results.mean(0), results.std(0, ddof=1) / np.sqrt(REPEAT)
        new = not RESULTS.exists()
        with open(RESULTS, 'a', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerows([COLUMNS] * new)
            writer.writerows([*key, kind, name, f'{mean[i, j]:.5g}', f'{error[i, j]:.3g}']
                             for i, kind in enumerate('PS') for j, name in enumerate(QUANTITIES))
        print('{} 密度 {} ka {} 厚さ {}'.format(*key), flush=True)


def compare():
    """直接計算の行に，理論の値を加えて返す．

    theory_plain    : クラックが無関係に散らばるとした場合
    theory_arranged : 交わらない配置の効果を，散乱の向きごとに入れた場合
    theory          : 勧める使い方．S 波の波数 × 半長が 1.5 以下なら配置の効果を入れ，それより短い波では入れない
    """
    rows, results, walks = read(), {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for number, r in enumerate(rows):
            key = r['case'], r['density'], r['ka']
            if key not in results:
                family, freq = Family(r['density'], 2.0, FILLINGS[r['case']]), r['ka'] / (2 * np.pi)
                results[key] = dict(theory_plain=energy_transport(UNIT, family, freq),
                                    theory_arranged=energy_transport(UNIT, family, freq, effect_of_arrangement(*key)))
            for name, result in results[key].items():
                walk = (*key, r['thickness'], r['wave'], name)
                if walk not in walks:
                    walks[walk] = random_walk(result, r['wave'], width_of(r['thickness']), r['thickness'], seed=1)
                r[name] = walks[walk][r['quantity']]
            r['theory'] = r['theory_arranged' if r['ka'] <= 1.5 else 'theory_plain']
    return rows


def table():
    names = {'back_same': '同じ波で戻る', 'back_converted': '変換して戻る', 'through_converted': '変換して抜ける'}
    rows = compare()
    print('入射したエネルギーに対する割合．直接計算（± 標準誤差）と，理論 ÷ 直接計算（配置の効果なし，あり，勧める使い方）')
    for r in rows:
        print(f"{r['case']:7s} ka {r['ka']:g} 厚さ {r['thickness']:4g} 入射 {r['wave']} {names[r['quantity']]:8s}"
              f"  {r['direct']:.3f} ± {r['direct_error']:.3f}   {r['theory_plain'] / r['direct']:5.2f}"
              f" {r['theory_arranged'] / r['direct']:5.2f} {r['theory'] / r['direct']:5.2f}")
    for name in ('theory_plain', 'theory_arranged', 'theory'):
        for label, chosen in (('すべて', rows), ('戻る割合の合計', None)):
            if chosen is None:
                groups = {}
                for r in rows:
                    if r['quantity'].startswith('back'):
                        total = groups.setdefault((r['case'], r['ka'], r['thickness'], r['wave']), [0.0, 0.0])
                        total[0] += r[name]
                        total[1] += r['direct']
                ratio = np.array([a / b for a, b in groups.values()])
            else:
                ratio = np.array([r[name] / r['direct'] for r in chosen])
            print(f'{name:15s} {label}：{ratio.min():.2f}–{ratio.max():.2f}，中央値 {np.median(ratio):.2f}，'
                  f'1.2 倍以内 {np.mean(np.abs(np.log(ratio)) <= np.log(1.2)):.0%}（{len(ratio)} 通り）')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=('run', 'table'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    run(args.workers) if args.action == 'run' else table()
