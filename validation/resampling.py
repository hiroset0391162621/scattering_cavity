"""配置の再標本化による確認．二段階の方法と一段階の方法の推定値の幅を同じ定義で求め，二段階の方法には直達波の減衰の比も加える．

    python3 -m validation.resampling ranges    # 両方の方法の，半長と密度の推定値の幅
    python3 -m validation.resampling ratio     # 二段階の方法に，直達波の減衰（1/Q）の比 P ÷ S を加えた場合
    python3 -m validation.resampling all       # 両方を続けて行う

新しい直接計算はしない．合成波形（validation.envelope_data）と，一段階の方法のモデルの表（results/one_stage_table.npz）を使う．
初回は，再標本ごとに第 1 段階の当てはめをやり直す（3 プロセスで約 7 分．results/resampling_stage1.npz に残る）．

再標本は，6 つの配置から重複を許して 6 つ選んだものである．462 通りをすべて数え，それぞれが出る確率で重みをつける．
選んだ配置の包絡線を平均し，その波形に，もとと同じ手順をかける．二段階の方法では第 1 段階の当てはめ（S波の多い震源，
放射伝達の式）からやり直し，一段階の方法では残差の最も小さい半長と密度を選び直す（P波の割合，吸収，領域の広がりは
分かっているものとする．validation.one_stage の invert と同じ）．

幅は，推定値の分布の 2.5% の点から 97.5% の点までとする．配置が 6 つしかないので，この幅は狭めに出る．配置を 1 つずつ
別々に解析した値（観測 1 回分にあたる）も並べる．どちらも配置による偶然のばらつきだけを表し，方法そのものの偏りは
含まない．偏りは，正しい値がこの幅から外れることとして現れる．

ratio は，第 2 段階で，帯域ごとの平均自由行程に加えて，直達波の減衰の比 P ÷ S を使う．測った比は，直達波の到着の
前後のエネルギーが距離とともに減る割合（two_stage.direct_decay）から求める．比べる相手は 2 通り試す．
  mean_wave : 理論の散乱による減衰（平均的な波の減衰）の比．測った比は，P波を動径成分，S波を接線成分で測る
  envelope  : 一段階の方法のモデルの包絡線（results/one_stage_table.npz）に，同じ測り方をして求めた比．モデルは成分を
              分けないので，測った比も全エネルギーで測る．モデルで爆発の震源が出す P波の割合は，正しい値の 1 のほかに，
              0.8 と 0.2 も試す（割合が分かっていることに，結果がどれだけ頼るかを見る）
どちらも対数の差で測り，平均自由行程の差と合わせて，最も大きい差が最小になる半長と密度を，中身の仮定ごとに探す．
最も小さい差になった中身を，選ばれた中身とする．
"""
import argparse
import csv
import itertools
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

import validation.envelope_data as data
from crackscatter.meanwave import run_many
from observations.compare import Cracks
from observations.theory_grid import load as load_table
from validation import one_stage, two_stage

RESULTS = Path(__file__).parent / 'results'
STAGE1 = RESULTS / 'resampling_stage1.npz'
RANGES = RESULTS / 'resampling_ranges.csv'
RATIO = RESULTS / 'resampling_ratio.csv'
QUANTILES = (0.025, 0.16, 0.5, 0.84, 0.975)
ASSUMED = {'dry': '空', 'gas': 'ガス（C = 1）', 'liquid': '液体'}      # 一段階の中身の名前と，理論の表の名前
SOURCES = ('couple', 'explosion+couple')        # 一段階の方法で使う震源の組
BLAST_SHARES = (1.0, 0.8, 0.2)                  # ratio で，モデルの爆発の震源に仮定する P波の割合（正しい値は 1）


def resamples(n):
    """n 個から重複を許して n 個選ぶすべての組．(選ばれた回数の並び (組, n), その組が出る確率) を返す．"""
    counts = np.array([np.bincount(chosen, minlength=n)
                       for chosen in itertools.combinations_with_replacement(range(n), n)])
    ways = np.array([math.factorial(n) / math.prod(math.factorial(c) for c in row) for row in counts])
    return counts, ways / n ** n


def shares(n):
    """包絡線を平均するときの重み．行は，全部の配置，配置 1 つずつ（n 行），再標本の順に並ぶ．"""
    return np.vstack([np.full((1, n), 1 / n), np.eye(n), resamples(n)[0] / n])


def quantile(values, weights, q):
    """重みつきの分位点．値を小さい順に並べ，重みの累積がはじめて q 以上になる値を返す．"""
    order = np.argsort(values)
    total = np.cumsum(weights[order])
    return values[order][np.minimum(np.searchsorted(total, np.asarray(q) * total[-1] - 1e-12), len(values) - 1)]


def _stage1(task):
    """1 つの帯域で，行（shares）ごとに第 1 段階の値を求める．

    戻り値の列は，平均自由行程，吸収の強さ（1 ÷ 吸収の時間），振幅，残差，直達 S波と直達 P波の見かけの平均自由行程．
    全部の配置と配置 1 つずつの行は，two_stage.estimates と同じ辞書をそのまま使う（同じ値になる）．
    """
    case, band = task
    together, each = two_stage.per_seed(case, band)
    blast, each_blast = two_stage.per_seed(case, band, 'explosion')
    expected = two_stage.theory(case, together)
    v, fast = expected['velocity_S'], expected['velocity_P']
    mix = lambda whole, parts, share: {**whole, **{key: np.tensordot(share, [d[key] for d in parts], 1)
                                                    for key in ('energy', 'radial', 'transverse')}}
    out = []
    for k, share in enumerate(shares(len(each))):
        d = together if k == 0 else each[k - 1] if k <= len(each) else mix(together, each, share)
        b = blast if k == 0 else each_blast[k - 1] if k <= len(each) else mix(blast, each_blast, share)
        path, time, size, rest = two_stage.fit(two_stage.transfer_model, d, d['energy'], v, (2.0, 6.0, 20.0))
        out.append((path, 1 / time, size, rest, two_stage.direct_decay(d, 'transverse', v),
                    two_stage.direct_decay(b, 'radial', fast)))
    return np.array(out), np.array([expected['omega'], v, fast, expected['density']])


def stage1(workers=3):
    """第 1 段階の値．{case: 配列 (行, 帯域, 6 列)} と，{case + '_theory': 配列 (帯域, 4)}．

    theory の列は，帯域の角周波数，媒質の S波速度，P波速度（正しい値での理論値），置いたクラックの密度．
    なければ計算して results/resampling_stage1.npz に残す．
    """
    if STAGE1.exists():
        return dict(np.load(STAGE1))
    tasks = [(case, band) for case in data.CASES for band in data.BANDS]
    found = run_many(_stage1, tasks, workers)
    saved = {}
    for i, case in enumerate(data.CASES):
        part = found[i * len(data.BANDS):(i + 1) * len(data.BANDS)]
        saved[case] = np.stack([values for values, _ in part], 1)
        saved[case + '_theory'] = np.array([theory for _, theory in part])
    RESULTS.mkdir(exist_ok=True)
    np.savez(STAGE1, **saved)
    return saved


class Ratio(Cracks):
    """散乱による減衰（1/Q）の比 P ÷ S の理論値．Cracks と同じ補間を，輸送平均自由行程の代わりにこの比に使う．"""

    def __init__(self, table):
        super().__init__(table)
        self.transport = table['qinv_P'] / table['qinv_S']


def on_grid(model, omega, speed, scaled=True):
    """第 2 段階の格子での理論値．形は (半長, 密度, 帯域)．表の範囲の外は nan．

    scaled が真なら，半長を掛けて長さに直す（輸送平均自由行程）．偽なら，そのままの値（減衰の比）．
    """
    out = np.full((len(two_stage.HALVES), len(two_stage.DENSITIES), len(omega)), np.nan)
    for i, half in enumerate(two_stage.HALVES):
        reach = omega * half / speed
        if reach.max() > model.reach[:, -1].min() or reach.min() < model.reach[:, 0].max():
            continue
        for j, density in enumerate(two_stage.DENSITIES):
            out[i, j] = model.at(density, reach)[0] * (half if scaled else 1.0)
    return out


def gaps(theory, measured):
    """対数の差の絶対値の，帯域についての最大．形は (行, 半長, 密度)．表の範囲の外は無限大．

    measured は (行, 帯域)．測れなかった帯域（nan）は除く．
    """
    with np.errstate(invalid='ignore', divide='ignore'):
        each = np.abs(np.log(theory[None]) - np.log(measured)[:, None, None, :])
    each = np.where(np.isnan(theory)[None], np.inf, each)
    return np.nanmax(np.where(np.isnan(measured)[:, None, None, :], -np.inf, each), -1)


def lowest(grid):
    """(行, 半長, 密度) の配列の，行ごとの最小の位置と値．"""
    flat = grid.reshape(len(grid), -1)
    place = flat.argmin(1)
    return *np.unravel_index(place, grid.shape[1:]), flat[np.arange(len(flat)), place]


def ratio_of(shear, push, theory):
    """減衰（1/Q）の比 P ÷ S．shear と push は，S波と P波の見かけの平均自由行程．求まらなかった帯域は nan．

    1/Q は 速度 ÷（角周波数 × 平均自由行程）なので，比は（P波速度 ÷ S波速度）×（S波の行程 ÷ P波の行程）．
    theory は stage1 の theory の配列で，速度は正しい値での理論値を使う．
    """
    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = theory[:, 2] / theory[:, 1] * shear / push
    return np.where((shear > 0) & (push > 0), ratio, np.nan)


def window_energy(d, energy, velocity):
    """直達波の到着の前後（震源の波形の半値幅ずつ）の全エネルギー．energy の形は (..., 円, 時刻)，戻り値は (..., 円)．

    two_stage.direct_decay と同じ窓を，成分に分けない全エネルギーに使う．
    """
    t, reach = d['time'], two_stage.duration(d)
    return np.stack([energy[..., i, abs(t - radius / velocity) <= reach].sum(-1) for i, radius in enumerate(d['radii'])], -1)


def decay_path(radii, amount):
    """幾何減衰を補正した量（距離 × エネルギー）の対数を距離の 1 次式に当てはめて求めた，見かけの平均自由行程．

    amount の形は (..., 円)．エネルギーが距離とともに減らなければ，負か無限大になる．
    """
    offset = radii - radii.mean()
    with np.errstate(divide='ignore', invalid='ignore'):
        return -(offset ** 2).sum() / (np.log(radii * amount) * offset).sum(-1)


def window_ratios(case, theory, blast_share=1.0, floor=1e-12):
    """全エネルギーで測った減衰の比．(合成波形の値 (行, 帯域), {中身: モデルの値 (半長, 密度, 帯域)}) を返す．

    モデルの値は，一段階の方法の表（半長 0.5–2，密度 0.025–0.4）の包絡線に，合成波形と同じ窓で同じ測り方をして求める．
    窓のエネルギーの対数を第 2 段階の格子へ補間してから，減り方を求める．表の範囲の外は nan．窓の位置は合成波形の
    到着時刻で決めるので，速度が大きく違うモデルでは，直達波が窓から外れる．窓のエネルギーがほぼ 0（floor の 1000 倍
    以下）になる円があれば，その組も nan にする．断層型の震源が出す P波の割合は，分かっているものとする．爆発の震源の
    割合は blast_share とする（1 より小さければ，残りを S波として出す．S波の波形は P波と同じとする）．
    """
    saved = dict(np.load(one_stage.TABLE))
    inside = (two_stage.HALVES >= one_stage.HALVES[0] * (1 - 1e-9)) & (two_stage.HALVES <= one_stage.HALVES[-1] * (1 + 1e-9))
    seen = np.zeros((len(shares(len(data.SEEDS))), len(data.BANDS)))
    model = {name: np.full((len(two_stage.HALVES), len(two_stage.DENSITIES), len(data.BANDS)), np.nan) for name in ASSUMED}
    for k, band in enumerate(data.BANDS):
        pairs = [two_stage.per_seed(case, band, source) for source in ('couple', 'explosion')]
        speeds = theory[k, 1], theory[k, 2]
        paths = []
        for (together, each), speed in zip(pairs, speeds):
            energy = np.tensordot(shares(len(each)), np.array([d['energy'] for d in each]), 1)
            energy[0] = together['energy']
            paths.append(decay_path(together['radii'], window_energy(together, energy, speed)))
        seen[:, k] = ratio_of(*paths, theory[k:k + 1])
        for name in ASSUMED:
            part = saved[f'{name}_{band}'].astype(float)
            paths, empty = [], False
            for (together, _), speed, share in zip(pairs, speeds, (None, blast_share)):
                source = together if share is None else {**together, 'p_share': share}
                amount = np.log(np.maximum(window_energy(together, one_stage.modelled(source, part), speed), floor))
                for axis, (coarse, fine) in enumerate(((one_stage.HALVES, two_stage.HALVES[inside]),
                                                       (one_stage.DENSITIES, two_stage.DENSITIES))):
                    amount = PchipInterpolator(np.log(coarse), amount, axis=axis)(np.log(fine))
                empty = empty | (amount.min(-1) < np.log(1000 * floor))
                paths.append(decay_path(together['radii'], np.exp(amount)))
            model[name][inside, :, k] = np.where(empty, np.nan, ratio_of(*paths, theory[k:k + 1]))
    return seen, model


def two_stage_rows(saved, case, envelope=False, blast_share=1.0):
    """二段階の方法の，行ごとの結果．{仮定した中身（理論の表の名前）: 辞書}．

    half, density, gap           : 平均自由行程だけを使ったときの最もよく合う組と，そのときの差
    ratio_gap                    : その組での，減衰の比の差（帯域についての最大）
    joint_half, joint_density, joint_gap : 平均自由行程と減衰の比の両方を使ったときの最もよく合う組と，そのときの差
    measured                     : 測った減衰の比 (行, 帯域)
    at_true                      : 正しい半長と密度に最も近い格子点での，比の理論値かモデルの値（帯域ごと）
    envelope が真なら，比を一段階の方法のモデルの包絡線と比べる（window_ratios．blast_share はそこへ渡す）．偽なら，
    理論の散乱による減衰の比と比べる．
    """
    values, theory = saved[case], saved[case + '_theory']
    omega, speed = theory[:, 0], theory[:, 1]
    path, rows = values[..., 0], np.arange(len(values))
    measured, modelled = (window_ratios(case, theory, blast_share) if envelope
                          else (ratio_of(values[..., 4], values[..., 5], theory), None))
    near = (np.abs(np.log(two_stage.HALVES)).argmin(), np.abs(np.log(two_stage.DENSITIES / theory[0, 3])).argmin())
    tables, out = load_table(), {}
    for short, name in ASSUMED.items():
        table = tables[name]
        expected = modelled[short] if envelope else on_grid(Ratio(table), omega, speed, scaled=False)
        by_path = gaps(on_grid(Cracks(table), omega, speed), path)
        by_ratio = gaps(expected, measured)
        i, j, gap = lowest(by_path)
        p, q, joint = lowest(np.maximum(by_path, by_ratio))
        out[name] = dict(half=two_stage.HALVES[i], density=two_stage.DENSITIES[j], gap=gap, ratio_gap=by_ratio[rows, i, j],
                         joint_half=two_stage.HALVES[p], joint_density=two_stage.DENSITIES[q], joint_gap=joint,
                         measured=measured, at_true=expected[near])
    return out


def one_stage_rows(case):
    """一段階の方法の，行ごとの結果．{(震源の組, 仮定した中身): 辞書 (half, density, misfit)}．

    残差は validation.one_stage.misfits と同じ（対数の差の 2 乗平均の平方根．振幅は震源と帯域ごとに合わせる）．
    """
    saved = dict(np.load(one_stage.TABLE))
    seen = one_stage.observations(case)
    squares = {}
    for band in data.BANDS:
        length = two_stage.duration(seen[band, two_stage.SOURCE][0])
        for source in ('explosion', 'couple'):
            together, each = seen[band, source]
            use = one_stage.fit_window(together, length)
            energy = shares(len(each)) @ np.array([d['energy'][use] for d in each])
            energy[0] = together['energy'][use]
            logs = np.log(energy)
            logs -= logs.mean(1, keepdims=True)
            for name in one_stage.FILLINGS:
                model = one_stage.Candidates(saved, name, together, use).value
                model = model - model.mean(-1, keepdims=True)
                cross = (model.reshape(-1, model.shape[-1]) @ logs.T).T.reshape(len(logs), *model.shape[:2])
                squares[band, source, name] = ((logs ** 2).mean(1)[:, None, None] + (model ** 2).mean(-1)[None]
                                               - 2 * cross / logs.shape[1])
    halves, densities = one_stage.finer(one_stage.HALVES), one_stage.finer(one_stage.DENSITIES)
    out = {}
    for label in SOURCES:
        for name in one_stage.FILLINGS:
            grid = np.sqrt(np.mean([squares[band, source, name] for band in data.BANDS
                                    for source in one_stage.COMBINATIONS[label]], 0))
            i, j, value = lowest(grid)
            out[label, name] = dict(half=halves[i], density=densities[j], misfit=value)
    return out


def _range(values, weights, n, true):
    """推定値の並び（全部の配置，配置 1 つずつ，再標本）を，表の 1 行にまとめる．"""
    each, drawn = values[1:n + 1], values[n + 1:]
    low, lower, middle, upper, high = (float(v) for v in quantile(drawn, weights, QUANTILES))
    return dict(true=true, all=float(values[0]), layout_low=float(each.min()), layout_high=float(each.max()),
                layout_mean=float(each.mean()), layout_sd=float(each.std(ddof=1)),
                low95=low, low68=lower, median=middle, high68=upper, high95=high,
                contains_true=int(low <= true <= high), **{f'layout_{k + 1}': float(v) for k, v in enumerate(each)})


def _chosen(values, weights, n):
    """差か残差の並び (中身, 行) から，中身ごとに，最も小さくなった回数と割合を求める．"""
    best = np.asarray(values).argmin(0)
    return [dict(chosen_all=int(best[0] == k), chosen_layouts=int((best[1:n + 1] == k).sum()),
                 chosen_resamples=float(weights[best[n + 1:] == k].sum())) for k in range(len(values))]


def _write(path, rows):
    RESULTS.mkdir(exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows({k: (f'{v:.4g}' if isinstance(v, float) else v) for k, v in row.items()} for row in rows)


def ranges(workers=3):
    """両方の方法の，半長と密度の推定値の幅．results/resampling_ranges.csv に書く．"""
    saved = stage1(workers)
    n = len(data.SEEDS)
    weights = resamples(n)[1]
    rows = []
    for case in data.CASES:
        true = {'half': 1.0, 'density': float(saved[case + '_theory'][0, 3])}
        found = two_stage_rows(saved, case)
        results = {('two_stage', 'couple', name): {**found[table_name], 'misfit': found[table_name]['gap']}
                   for name, table_name in ASSUMED.items()}
        results.update({('one_stage', label, name): result for (label, name), result in one_stage_rows(case).items()})
        for method, label in dict.fromkeys(key[:2] for key in results):
            group = {name: results[method, label, name] for name in ASSUMED}
            chosen = _chosen([result['misfit'] for result in group.values()], weights, n)
            for (name, result), picked in zip(group.items(), chosen):
                for quantity in ('half', 'density'):
                    rows.append(dict(method=method, case=case, sources=label, assumed=name, quantity=quantity,
                                     **_range(result[quantity], weights, n, true[quantity]), misfit=float(result['misfit'][0]),
                                     **picked))
    _write(RANGES, rows)
    show_ranges(rows)
    return rows


def show_ranges(rows):
    print('推定値の幅（中身の仮定が正しい場合）．正しい値は 半長 1，密度 0.0998．')
    print('「再標本」は，6 つの配置から重複を許して 6 つ選んで平均した波形での推定値の，2.5%–97.5% の範囲（かっこの中は 16%–84%）．')
    print('「配置ごと」は，配置を 1 つずつ別々に解析した値の最小–最大（かっこの中は平均 ± 標準偏差）．* は，再標本の幅が正しい値を含まない．')
    names = {'half': '半長', 'density': '密度'}
    for row in rows:
        if row['case'] != row['assumed']:
            continue
        digits = 2 if row['quantity'] == 'half' else 3
        show = lambda key: f'{row[key]:.{digits}f}'
        mark = ' ' if row['contains_true'] else '*'
        print(f"  {row['case']:6s} {row['method']:9s} {row['sources']:17s} {names[row['quantity']]}：全部の配置 {show('all')}，"
              f"再標本 {show('low95')}–{show('high95')}{mark}（{show('low68')}–{show('high68')}），"
              f"配置ごと {show('layout_low')}–{show('layout_high')}（{show('layout_mean')} ± {show('layout_sd')}）")
    print('差（二段階）か残差（一段階）が最も小さくなった中身．全部の配置での値と，配置ごとの回数，再標本での割合．')
    for row in rows:
        if row['quantity'] == 'half':
            print(f"  {row['case']:6s} {row['method']:9s} {row['sources']:17s} 仮定 {row['assumed']:6s}：差か残差 {row['misfit']:.3f}，"
                  f"最も小さくなった：全部の配置 {row['chosen_all']}，配置ごと {row['chosen_layouts']}/6，再標本 {row['chosen_resamples']:.3f}")


def ratio(workers=3):
    """二段階の方法に，直達波の減衰の比を加えた結果．results/resampling_ratio.csv に書く．"""
    saved = stage1(workers)
    n = len(data.SEEDS)
    weights = resamples(n)[1]
    rows = []
    for case in data.CASES:
        theory = saved[case + '_theory']
        for compared, share in (('mean_wave', None), *(('envelope', share) for share in BLAST_SHARES)):
            found = two_stage_rows(saved, case, compared == 'envelope', share)
            chosen = _chosen([r['joint_gap'] for r in found.values()], weights, n)
            for (name, r), picked in zip(found.items(), chosen):
                row = dict(case=case, compared=compared, p_share='' if share is None else share, assumed=name, true_half=1.0,
                           true_density=float(theory[0, 3]))
                for label, values in (('measured', r['measured'][0]), ('at_true', r['at_true'])):
                    row.update({f'{label}_{band}': float(x) for band, x in zip(data.BANDS, values)})
                row.update(half=float(r['half'][0]), density=float(r['density'][0]), gap=float(r['gap'][0]),
                           ratio_gap=float(r['ratio_gap'][0]), joint_half=float(r['joint_half'][0]),
                           joint_density=float(r['joint_density'][0]), joint_gap=float(r['joint_gap'][0]))
                for quantity in ('joint_half', 'joint_density'):
                    low, high = quantile(r[quantity][n + 1:], weights, (0.025, 0.975))
                    row.update({quantity + '_low95': float(low), quantity + '_high95': float(high)})
                row.update(**picked, unmeasured_resamples=float(weights[np.isnan(r['measured'][n + 1:]).any(1)].sum()))
                rows.append(row)
    _write(RATIO, rows)
    show_ratio(rows)
    return rows


def show_ratio(rows):
    print('二段階の方法に，直達波の減衰（1/Q）の比 P ÷ S を加えた結果．差は対数で，帯域についての最大．')
    print('かっこの中の幅は，再標本での 2.5%–97.5% の範囲．「選ばれた」は，差が最も小さい中身になった回数と割合．')
    texts = {'mean_wave': '理論の散乱による減衰の比と比べる（測った比は成分ごと）',
             'envelope': '一段階のモデルの包絡線で同じ測り方をした比と比べる（測った比は全エネルギー）'}
    bands = lambda row, label: ' '.join(f"{row[f'{label}_{band}']:.2f}" for band in data.BANDS)
    for row in rows:
        if row['assumed'] == next(iter(ASSUMED.values())):
            share = '' if row['p_share'] == '' else f"．モデルの爆発の P波の割合 {row['p_share']:g}"
            print(f"{row['case']}，{texts[row['compared']]}{share}：測った比（帯域の低い順）{bands(row, 'measured')}"
                  f"（再標本のうち，どれかの帯域で比が求まらなかった割合 {row['unmeasured_resamples']:.3f}）")
        print(f"  仮定 {row['assumed']}：正しい半長と密度での値 {bands(row, 'at_true')}｜平均自由行程だけ 半長 {row['half']:.2f} "
              f"密度 {row['density']:.3f}（差 {row['gap']:.2f}，その組での比の差 {row['ratio_gap']:.2f}）｜比も使う 半長 "
              f"{row['joint_half']:.2f}（{row['joint_half_low95']:.2f}–{row['joint_half_high95']:.2f}） 密度 "
              f"{row['joint_density']:.3f}（{row['joint_density_low95']:.3f}–{row['joint_density_high95']:.3f}） 差 "
              f"{row['joint_gap']:.2f}｜選ばれた：全部の配置 {row['chosen_all']}，配置ごと {row['chosen_layouts']}/6，"
              f"再標本 {row['chosen_resamples']:.2f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('ranges', 'ratio', 'all'))
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    for command in (('ranges', 'ratio') if args.command == 'all' else (args.command,)):
        dict(ranges=ranges, ratio=ratio)[command](args.workers)
