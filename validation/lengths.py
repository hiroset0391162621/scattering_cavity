"""長さに分布のあるクラックの平均的な波が，ランダム媒質の平均的な波と重なるかを調べる（理論の計算だけ）．

    python3 -m validation.lengths models --workers 3    # 分布のあるクラックのモデルの値（results/lengths_models.npz）
    python3 -m validation.lengths compare               # 保存してある波形から測った値と比べる（モデルの値がなければ先に作る）
    python3 -m validation.lengths confirm --workers 3   # 最もよく合ったモデルを，近似なしの理論で計算し直す（compare のあとに行う）
    python3 -m validation.lengths beyond --workers 3    # 補足：探した範囲より長いクラックを，近似なしの理論で調べる

ねらい：長さの揃ったクラックでは，平均的な波の減衰の比と速度はランダム媒質の値と重なったが，散乱の平均自由行程まで
比べると，どの硬さのクラックも重ならなかった（validation/stiffness.py．docs/envelope_analysis.md の 5.6 節）．残った違いは，
平均自由行程の周波数による変わり方と，速度の低下の小ささである．長さに分布のあるクラックで，この違いも消えるかどうかを
調べる．新しい波形の計算はしない．

クラックのモデル：向きがランダムで，長さ L の本数が L^-γ に比例するクラック（crackscatter.population.PowerLaw）．
  半長の下限と上限   stiffness.HALVES を 5 つおきに取った 13 通り（0.25–2.5）から選ぶ．下限 ≤ 上限の 91 組で，下限 = 上限の
                     組は，長さの揃ったクラックである
  指数 γ             1 から 5 まで，0.5 おきの 9 通り．γ = 3 のとき，長さの対数について密度が一様になる
  密度（全体）       stiffness.DENSITY の間を 2 つに分けた 33 通り（0.01–0.4）
  中身の硬さ C       stiffness.FILLINGS の 27 通り．C は長さによらず同じとする（開口が長さに比例する場合にあたる）
測る量，使える帯域の決まり，許容幅，差の定義，3 つの段階は，validation/stiffness.py と同じである．

探すときの近似：分布のあるクラックの波数の増分（媒質の波数 − 母岩の波数）を，長さの揃ったクラックの波数の増分（保存して
ある理論の表から求めた，全体の密度での値）に，密度の割合で重みをつけて足したもので近似する．密度の 1 次までは正しい．
近似なしの計算：crackscatter.theory.effective_wavenumbers に PowerLaw（代表の長さ 48 個）を渡し，合成波形と同じ複素数の
周波数で波数を求めて，rm.mean_wave で測る（表も，混ぜる近似も使わない）．

判定の基準（分布のあるクラックの値を 1 つも計算する前に，ここに書いた）．
  「重なる」    ：近似なしの計算で，差が 1 以下になるモデルが見つかること．調べるモデルは，近似で求めた差が小さい順に選ぶ．
                  近似での最小値が 1 以下なら MORE 個まで，1 を超えるなら最小のモデル 1 つだけを調べる．
  「重ならない」：差の最小値が，クラックの合成波形に取り違えた中身（stiffness.WRONG）を仮定したときの値以上．この値も，
                  長さの分布を許して求め直す（2 つの合成波形のうち小さい方）．
  その間        ：区別は弱い．
  「重なる」でないときの差の最小値には，近似で求めた値を使う（近似での最小値が 1 以下なのに，近似なしの計算で 1 以下の
  モデルが見つからなかったときは，近似なしの計算で求めた差のうち最も小さいものを使う）．近似と近似なしの計算での差の違い
  （調べたモデルでの最大）を並べて書き，判定がその範囲で変わりうるときは，そう書く．
読み方：ランダム媒質が段階 3（測れた量すべて）で「重なる」なら，平均的な波のどの量も，この許容幅では，クラックと見分ける
手がかりにならない．「重ならない」なら，平均自由行程の周波数による変わり方が，手がかりになりうる．
基準を決めずに並べるもの：配置を 1 つ抜いた 6 通りの値，指数ごと・長さの範囲の広さごとの差の最小値，最もよく合うモデルが
探した範囲の端にあるかどうか，クラックの合成波形で差が 1 以下になる C の範囲．

基準を決めた時点で知っていたこと：長さの揃ったクラックでの結果のすべて（測った値，許容幅，硬さごとの差，最もよく合う
モデル，「重ならない」の値 3.44–3.45）．分布のあるクラックについては，近似なしの計算にかかる時間を測っただけで，値は
見ていない．見通しとして，本数が L^-γ に比例するクラックでは，散乱の強さが波数の γ − 2 乗に比例する範囲があること
（ランダム媒質の平均自由行程は，帯域が 1 つ上がると約 0.3 倍になるので，γ が 3.7 前後にあたる）を，式の上で考えていた．

基準を決めたあとで加えた補足（判定には使わない）：compare の結果，ランダム媒質に段階 3 で最もよく合うモデルが，探した範囲の
上の端（半長 2.5）にあった．そこで，それより長い，長さの揃ったクラック（半長 BEYOND）を，近似なしの理論で調べる（beyond）．
硬さと密度は，半長 2.5 で段階 3 の差が最小になった値のまわりの，粗い格子から選ぶ．このため，求めるのは段階 3 の差だけである．
初めは C = 0.316–2.15 の 6 通りで調べた．最小値が格子の端（C = 0.316）にあったので，空と，C = 0.0464，0.1，0.215 を加えた．
同じく，あとで加えた集計（判定には使わない）：差が縮まらない理由を見るために，平均自由行程だけに最もよく合うモデルと，
速度を除いた量（減衰の比と平均自由行程）に最もよく合うモデル，比を除いた量（速度と平均自由行程）に最もよく合うモデルを求め，
そのモデルの量の種類ごとの差を並べる．最も広い範囲（半長 0.25–2.5）での，指数ごとの差の最小値も並べる．
"""
import argparse
import csv
import os
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np

import validation.envelope_data as data
from crackscatter import Family
from crackscatter.meanwave import run_many
from crackscatter.population import PowerLaw
from validation import random_medium as rm
from validation import stiffness as st

RESULTS = st.RESULTS
MODELS = RESULTS / 'lengths_models.npz'
EVERY = 5                                       # 半長の下限と上限は，stiffness.HALVES をこの数おきに取る
CUTS = st.HALVES[::EVERY]
PAIRS = np.array([(i, j) for i in range(len(CUTS)) for j in range(i, len(CUTS))])           # (下限の番号, 上限の番号)
EXPONENTS = np.arange(2, 11) / 2                # 指数 γ
DENSITIES = st.finer(st.DENSITY, 2)             # 探す密度
MORE = 8                                        # 近似での差が 1 以下のとき，近似なしの計算で調べるモデルの数の上限
BEYOND = (3.0, 3.6)                             # 補足で調べる半長（探した範囲の上の端 2.5 より長い）
BEYOND_FILLINGS = (0, 2, 4, 6, 7, 8, 9, 10, 11, 12)                                         # 補足で調べる硬さの番号（空と，C = 0.0464 から 2.15）
BEYOND_RATIOS = (0.045, 0.055, 0.065, 0.075, 0.09)                                          # 補足で調べる，密度 ÷ 半長
CHUNK = 128                                     # 一度に当てはめるモデルの数（× 密度）


# ---- モデルの値（近似） --------------------------------------------------------------------

def mixing_weights(pairs=None, exponents=None):
    """長さの揃ったクラックの値を混ぜるときの重み．形は (組, 指数, 半長)．半長の並びは stiffness.HALVES．

    半長 a のクラックが密度に占める割合は，長さの対数について a^(3 − γ) に比例する（本数が a^-γ，1 本あたりの密度が a² に
    比例する）．HALVES は対数について等間隔なので，下限から上限までを台形則で積分する．下限 = 上限の組は，その半長だけを
    1 とする．
    """
    pairs = PAIRS if pairs is None else np.asarray(pairs)
    exponents = EXPONENTS if exponents is None else np.asarray(exponents, float)
    out = np.zeros((len(pairs), len(exponents), len(st.HALVES)))
    for p, (i, j) in enumerate(pairs):
        first, last = EVERY * i, EVERY * j
        if first == last:
            out[p, :, first] = 1.0
            continue
        part = np.ones(last - first + 1)
        part[[0, -1]] = 0.5
        share = part * st.HALVES[first:last + 1] ** (3 - exponents[:, None])
        out[p, :, first:last + 1] = share / share.sum(1, keepdims=True)
    return out


def mixed_waves(wavenumber, weights, densities=None):
    """1 つの硬さの，分布のあるクラックに，測定と同じ測り方をした値（近似）．戻り値は (速度 ÷ 母岩の速度, γ)．

    wavenumber は，その硬さの表（形は (密度, 波数, 波)）．weights の形は (…, 半長)．戻り値の形は (波, 帯域, …, 密度)．
    """
    densities = DENSITIES if densities is None else np.asarray(densities)
    flat = weights.reshape(-1, weights.shape[-1])
    speed, rate = np.zeros((2, 2, len(data.BANDS), len(flat), len(densities)))
    for w, speed0 in enumerate(st.SPEEDS):
        for b, band in enumerate(data.BANDS):
            _, omega, share = rm.band_frequencies(band)
            single = st.increments(wavenumber[..., w], st.HALVES, densities, omega, speed0)       # (半長, 密度, 周波数)
            for first in range(0, len(flat), CHUNK):
                rows = slice(first, first + CHUNK)
                slow, rate[w, b, rows] = st.fitted(np.tensordot(flat[rows], single, 1), omega, share)
                speed[w, b, rows] = 1 / (1 + speed0 * slow)
    shape = (2, len(data.BANDS)) + weights.shape[:-1] + (len(densities),)
    return speed.reshape(shape), rate.reshape(shape)


def _mixed(filling):
    return mixed_waves(st.load_table()[filling], mixing_weights())


def models(workers=3):
    """分布のあるクラックのモデルの値を計算して保存する．戻り値は (速度, γ)．形は (硬さ, 波, 帯域, 組, 指数, 密度)．"""
    st.load_table(workers)                                                                  # 表がなければ，ここで作る
    start, found, step = time.time(), [], 3 * max(workers, 1)
    tasks = list(range(len(st.FILLINGS)))
    for first in range(0, len(tasks), step):
        found += run_many(_mixed, tasks[first:first + step], workers)
        print(f'  硬さ {len(found)} / {len(tasks)} 通りまで（{time.time() - start:.0f} 秒）', flush=True)
    speed, rate = (np.array([one[i] for one in found]) for i in range(2))
    np.savez(MODELS, speed=speed, rate=rate, cuts=CUTS, exponents=EXPONENTS, densities=DENSITIES, stiffness=st.STIFFNESS)
    return speed, rate


def load_models(workers=3):
    """保存してあるモデルの値．なければ，または格子が今のものと違えば，作り直す．"""
    if MODELS.exists():
        with np.load(MODELS) as saved:
            grids = (('cuts', CUTS), ('exponents', EXPONENTS), ('densities', DENSITIES), ('stiffness', st.STIFFNESS))
            if all(np.array_equal(saved[key], grid) for key, grid in grids):
                return saved['speed'], saved['rate']
    return models(workers)


# ---- 近似なしの計算 ------------------------------------------------------------------------

def exact_values(filling, low, high, exponent, density):
    """近似なしの理論で求めた (速度 ÷ 母岩の速度, γ, 最も内側の円での振幅)．形はどれも (波, 帯域)．

    filling は stiffness.FILLINGS の番号，low と high は半長の下限と上限．high が low 以下なら，長さの揃ったクラック．
    """
    length = 2 * float(low) if high <= low else PowerLaw(2 * float(low), 2 * float(high), float(exponent))
    return st.family_values(Family(float(density), length, st.FILLINGS[filling]))


def grid_model(index):
    """格子の番号 (硬さ, 組, 指数, 密度) から，exact_values に渡す値．"""
    c, p, e, d = index
    i, j = PAIRS[p]
    return int(c), float(CUTS[i]), float(CUTS[j]), float(EXPONENTS[e]), float(DENSITIES[d])


def _exact(index):
    return exact_values(*grid_model(index))


# ---- 差と判定 ----------------------------------------------------------------------------

def gaps_of(speed, rate, seen, limits):
    """モデルの値 speed, rate（形は (硬さ, 波, 帯域, 組, 指数, 密度)）と，測った値 seen との差．形は (硬さ, 段階, 組, 指数, 密度)．

    下限 = 上限の組は，どの指数でも同じモデルなので，初めの指数だけを残す（ほかは inf）．
    """
    found = np.array([st.gaps(seen, limits, speed[c], rate[c]) for c in range(len(speed))])
    found[:, :, PAIRS[:, 0] == PAIRS[:, 1], 1:] = np.inf
    return found


def scaled_parts(speed, rate, seen, limits):
    """量の種類ごとの，|モデルの値 − 測った値| ÷ 許容幅 の，使える帯域（と波）についての最大．{種類: 配列}．

    配列の形は (硬さ, 組, 指数, 密度)．段階 3 の差は，4 つの種類の最大にあたる．
    """
    width = st.widths(seen, limits)
    wide = lambda values: values.reshape(values.shape + (1, 1, 1))
    worst = lambda values, axes: np.nanmax(np.where(np.isnan(values), -np.inf, values), axes)
    out = {kind: [] for kind in st.KINDS}
    for c in range(len(speed)):
        found = st.parts(seen, speed[c], rate[c])
        for kind in st.KINDS:
            out[kind].append(worst(found[kind] / wide(width[kind]), (0, 1) if kind == 'speed' else 0))
    return {kind: np.array(values) for kind, values in out.items()}


def kind_gaps(seen, limits, speed, rate):
    """1 つのモデル（speed, rate の形は (波, 帯域)）の，量の種類ごとの差．{'ratio', 'speed', 'paths'}．paths は P 波と S 波の γ．"""
    found, width = st.parts(seen, speed, rate), st.widths(seen, limits)
    worst = lambda kind: float(np.nanmax(found[kind] / width[kind]))
    return dict(ratio=worst('ratio'), speed=worst('speed'), paths=max(worst('rate_P'), worst('rate_S')))


def ranked(block, count):
    """差 block（形は (硬さ, 組, 指数, 密度)）の小さい順に count 個の，(差, 格子の番号)．"""
    order = np.argsort(block, axis=None)[:count]
    return [(float(block.flat[k]), tuple(int(v) for v in np.unravel_index(k, block.shape))) for k in order]


def decided(approximate, exact, upper):
    """判定．approximate は近似での差の最小値，exact は近似なしの計算で調べたモデルの差（小さい順に選んだもの）．

    戻り値は (判定, 判定に使った差)．
    """
    if min(exact) <= 1:
        return '重なる', float(min(exact))
    value = float(min(exact)) if approximate <= 1 else float(approximate)
    return ('重ならない' if value >= upper else '区別は弱い'), value


def described(index):
    c, p, e, d = index
    i, j = PAIRS[p]
    lengths = f'半長 {CUTS[i]:.2f}（長さは 1 つ）' if i == j else f'半長 {CUTS[i]:.2f}–{CUTS[j]:.2f}，指数 {EXPONENTS[e]:.1f}'
    return f'硬さ {st.LABELS[c]}，{lengths}，密度 {DENSITIES[d]:.3f}'


def _columns(index):
    c, p, e, d = index
    i, j = PAIRS[p]
    return dict(filling=int(c), pair=int(p), exponent_index=int(e), density_index=int(d), stiffness=st.LABELS[c],
                low=float(CUTS[i]), high=float(CUTS[j]), exponent='' if i == j else float(EXPONENTS[e]),
                density=float(DENSITIES[d]))


def _index(row):
    return tuple(int(row[key]) for key in ('filling', 'pair', 'exponent_index', 'density_index'))


# ---- 全体 --------------------------------------------------------------------------------

def compare(workers=3):
    """測った値と，長さに分布のあるクラックのモデル（近似）を比べる．結果は results/lengths_*.csv に書く．"""
    start = time.time()
    speed, rate = load_models(workers)
    print(f'モデルの値：硬さ {speed.shape[0]} 通り × 半長の組 {len(PAIRS)} 通り × 指数 {len(EXPONENTS)} 通り × '
          f'密度 {len(DENSITIES)} 通り（{time.time() - start:.0f} 秒）')
    seen, _, _, limits = st.references()
    print('許容幅：' + '，'.join(f'{st.KIND_NAMES[kind]} {limits[kind]:.4f}' for kind in st.KINDS))
    span = PAIRS[:, 1] - PAIRS[:, 0]
    found = {case: gaps_of(speed, rate, seen[case], limits) for case in st.CASES}

    wrong = np.array([found[case][st.WRONG[case]].min((1, 2, 3)) for case in data.CASES])       # (合成波形, 段階)
    upper = wrong.min(0)
    candidates = []
    for i, case in enumerate(data.CASES):
        for s, stage in enumerate(st.STAGES):
            gap, index = ranked(found[case][st.WRONG[case]:st.WRONG[case] + 1, s], 1)[0]
            index = (st.WRONG[case],) + index[1:]
            candidates.append(dict(kind='wrong', case=case, stage=stage, rank=0, gap=gap, **_columns(index)))
    for s, name in enumerate(st.STAGE_NAMES):
        print(f'  段階 {s + 1}（{name}）：取り違えた中身での差 ' + '，'.join(f'{case} {wrong[i, s]:.2f}' for i, case in enumerate(data.CASES))
              + f' → 「重ならない」は {upper[s]:.2f} 以上' + ('（1 以下なので，この段階では中身の取り違えも退けられない）' if upper[s] <= 1 else ''))

    with open(RESULTS / 'stiffness_fit.csv', newline='') as f:
        earlier = {(row['case'], row['stage']): float(row['gap']) for row in csv.DictReader(f)}
    fits, shown, curves, profiles, only = [], [], [], [], []
    widest = int(np.flatnonzero(span == len(CUTS) - 1)[0])
    for case in st.CASES:
        one, all_gaps = seen[case], found[case]
        left = []
        for speeds, rates in zip(one['left_speed'], one['left_rate']):
            other = dict(one, speed=speeds, rate=rates, ratio=st.ratio_of(speeds, rates))
            left.append(gaps_of(speed, rate, other, limits).min((0, 2, 3, 4)))
        left = np.array(left)                                                               # (配置, 段階)
        print(f'=== {case}')
        # 基準を決めたあとで加えた集計：平均自由行程だけ，または速度を除いた量に最もよく合うモデルと，そのモデルの量ごとの差
        pieces = scaled_parts(speed, rate, one, limits)
        paths = np.maximum(pieces['rate_P'], pieces['rate_S'])
        paths[:, span == 0, 1:] = np.inf
        whole = np.ones(len(PAIRS), bool)
        targets = {'paths': ('平均自由行程だけ', paths), 'no_speed': ('速度を除いた量（比と平均自由行程）', np.maximum(paths, pieces['ratio'])),
                   'no_ratio': ('比を除いた量（速度と平均自由行程）', np.maximum(paths, pieces['speed']))}
        for kind, name, target, mask in [(key + tail, name, target, mask) for key, (name, target) in targets.items()
                                         for tail, mask in (('', whole), ('_single', span == 0))]:
            gap, index = ranked(np.where(mask[None, :, None, None], target, np.inf), 1)[0]
            c, p, e, d = index
            values = speed[c, :, :, p, e, d], rate[c, :, :, p, e, d]
            total = float(all_gaps[c, 2, p, e, d])
            print(f"  {name}に合わせた場合（{'長さの揃ったクラック' if kind.endswith('single') else '分布を含む全体'}）：差 {gap:.2f}｜{described(index)}"
                  f"｜そのモデルの平均自由行程の差 {paths[index]:.2f}，速度の差 {pieces['speed'][index]:.2f}，比の差 {pieces['ratio'][index]:.2f}")
            print('      モデル：比 ' + ' '.join(f'{v:.3f}' for v in st.ratio_of(*values))
                  + '｜S波の速度 ' + ' '.join(f'{v:.4f}' for v in values[0][1]) + '｜P波の速度 ' + ' '.join(f'{v:.4f}' for v in values[0][0])
                  + '｜S波の平均自由行程 ' + ' '.join(f'{v:.2f}' for v in 0.5 / values[1][1])
                  + '｜P波の平均自由行程 ' + ' '.join(f'{v:.2f}' for v in 0.5 / values[1][0]))
            only.append(dict(case=case, kind=kind, fitted_gap=gap, paths_gap=float(paths[index]), speed_gap=float(pieces['speed'][index]),
                             ratio_gap=float(pieces['ratio'][index]), gap=total,
                             **{key: value for key, value in _columns(index).items()
                                if key not in ('filling', 'pair', 'exponent_index', 'density_index')}))
            candidates.append(dict(kind=kind, case=case, stage='all', rank=0, gap=total, **_columns(index)))
            for b, band in enumerate(data.BANDS):
                shown.append(dict(case=case, stage=kind, band=band, ratio=float(st.ratio_of(*values)[b]),
                                  speed_P=float(values[0][0, b]), speed_S=float(values[0][1, b]),
                                  path_P=float(0.5 / values[1][0, b]), path_S=float(0.5 / values[1][1, b]),
                                  gap_ratio='', gap_speed_P='', gap_speed_S='', gap_rate_P='', gap_rate_S=''))
        for s, name in enumerate(st.STAGE_NAMES):
            block = all_gaps[:, s]                                                          # (硬さ, 組, 指数, 密度)
            picked = ranked(block, MORE)
            gap, index = picked[0]
            c, p, e, d = index
            values = speed[c, :, :, p, e, d], rate[c, :, :, p, e, d]
            parts, width = st.parts(one, *values), st.widths(one, limits)
            scaled = {kind: parts[kind] / width[kind] for kind in st.KINDS}
            tight = max(st.KINDS[:(1, 2, 4)[s]], key=lambda kind: np.nanmax(scaled[kind]))
            i, j = PAIRS[p]
            edge = [label for label, flag in (('半長の下限', i == 0), ('半長の上限', j == len(CUTS) - 1),
                                              ('指数', i != j and e in (0, len(EXPONENTS) - 1)),
                                              ('密度', d in (0, len(DENSITIES) - 1))) if flag]
            single = float(block[:, span == 0].min())
            by_filling = block.min((1, 2, 3))
            within = [st.LABELS[k] for k in range(len(by_filling)) if by_filling[k] <= 1]
            by_exponent = block[:, span > 0].min((0, 1, 3))
            by_span = [float(block[:, span == k].min()) for k in range(len(CUTS))]
            at_widest = block[:, widest].min((0, 2))                                        # 半長 0.25–2.5 での，指数ごとの値
            verdict = '重なる' if gap <= 1 else '重ならない' if gap >= upper[s] else '区別は弱い'
            print(f'  段階 {s + 1}（{name}）：差の最小値 {gap:.2f}（近似．このままなら「{verdict}」）｜{described(index)}'
                  + (f'（探した範囲の端：{"，".join(edge)}）' if edge else '')
                  + f'｜長さの揃ったクラックでは {single:.2f}（前回の細かい格子では {earlier[case, st.STAGES[s]]:.2f}）'
                  + f'｜差を決めた量：{st.KIND_NAMES[tight]}｜配置を 1 つ抜いたとき ' + ' '.join(f'{v:.2f}' for v in left[:, s]))
            print('      モデル：比 ' + ' '.join(f'{v:.3f}' for v in st.ratio_of(*values))
                  + '｜S波の速度 ' + ' '.join(f'{v:.4f}' for v in values[0][1]) + '｜P波の速度 ' + ' '.join(f'{v:.4f}' for v in values[0][0])
                  + '｜S波の平均自由行程 ' + ' '.join(f'{v:.2f}' for v in 0.5 / values[1][1])
                  + '｜P波の平均自由行程 ' + ' '.join(f'{v:.2f}' for v in 0.5 / values[1][0]))
            print('      指数ごとの差の最小値：' + ' '.join(f'γ={g:.1f}:{v:.2f}' for g, v in zip(EXPONENTS, by_exponent)))
            print('      上限 ÷ 下限ごとの差の最小値：' + ' '.join(f'{CUTS[k] / CUTS[0]:.2f}:{v:.2f}' for k, v in enumerate(by_span)))
            print(f'      半長 {CUTS[0]:.2f}–{CUTS[-1]:.2f} での，指数ごとの差の最小値：'
                  + ' '.join(f'γ={g:.1f}:{v:.2f}' for g, v in zip(EXPONENTS, at_widest)))
            print(f'      差が 1 以下になる硬さ：{within[0]} から {within[-1]}（{len(within)} 通り）' if within else
                  '      差が 1 以下になる硬さはない')
            fits.append(dict(case=case, stage=st.STAGES[s], gap=gap, provisional=verdict, upper=float(upper[s]),
                             **{key: value for key, value in _columns(index).items() if key not in ('filling', 'pair', 'exponent_index', 'density_index')},
                             edge='+'.join(edge), tight=tight, single=single, earlier=earlier[case, st.STAGES[s]],
                             within_first=within[0] if within else '', within_last=within[-1] if within else '',
                             within_count=len(within), left_low=float(left[:, s].min()), left_high=float(left[:, s].max()),
                             **{f'left_{seed}': float(v) for seed, v in zip(data.SEEDS, left[:, s])}))
            cell = lambda value: '' if np.isnan(value) else float(value)
            for b, band in enumerate(data.BANDS):
                shown.append(dict(case=case, stage=st.STAGES[s], band=band, ratio=float(st.ratio_of(*values)[b]),
                                  speed_P=float(values[0][0, b]), speed_S=float(values[0][1, b]),
                                  path_P=float(0.5 / values[1][0, b]), path_S=float(0.5 / values[1][1, b]),
                                  gap_ratio=cell(scaled['ratio'][b]), gap_speed_P=cell(scaled['speed'][0, b]),
                                  gap_speed_S=cell(scaled['speed'][1, b]), gap_rate_P=cell(scaled['rate_P'][b]),
                                  gap_rate_S=cell(scaled['rate_S'][b])))
            for k in range(len(by_filling)):
                _, at = ranked(block[k:k + 1], 1)[0]
                curves.append(dict(case=case, stage=st.STAGES[s], gap=float(by_filling[k]),
                                   single=float(block[k, span == 0].min()), **_columns((k,) + at[1:])))
            profiles += [dict(case=case, stage=st.STAGES[s], kind='exponent', value=float(g), gap=float(v))
                         for g, v in zip(EXPONENTS, by_exponent)]
            profiles += [dict(case=case, stage=st.STAGES[s], kind='span', value=float(CUTS[k] / CUTS[0]), gap=v)
                         for k, v in enumerate(by_span)]
            profiles += [dict(case=case, stage=st.STAGES[s], kind='exponent_widest', value=float(g), gap=float(v))
                         for g, v in zip(EXPONENTS, at_widest)]
            candidates += [dict(kind='best', case=case, stage=st.STAGES[s], rank=r, gap=g, **_columns(at))
                           for r, (g, at) in enumerate(picked)]
    rm._write(RESULTS / 'lengths_fit.csv', fits)
    rm._write(RESULTS / 'lengths_model.csv', shown)
    rm._write(RESULTS / 'lengths_curve.csv', curves)
    rm._write(RESULTS / 'lengths_profile.csv', profiles)
    rm._write(RESULTS / 'lengths_paths.csv', only)
    rm._write(RESULTS / 'lengths_candidates.csv', candidates)
    rm._write(RESULTS / 'lengths_limits.csv',
              [dict(kind=kind, tolerance=limits[kind]) for kind in st.KINDS]
              + [dict(kind=f'upper_{st.STAGES[s]}', tolerance=float(upper[s])) for s in range(len(st.STAGES))]
              + [dict(kind=f'wrong_{case}_{st.STAGES[s]}', tolerance=float(wrong[i, s]))
                 for i, case in enumerate(data.CASES) for s in range(len(st.STAGES))])
    return fits, limits, upper


def confirm(workers=3, extra=12):
    """最もよく合ったモデルを近似なしの理論で計算し直し，判定を決める．結果は results/lengths_exact.csv と lengths_verdict.csv．

    調べるのは，合成波形と段階ごとに近似で差が最小のモデル，取り違えた中身で差が最小のモデル，格子から乱数で選んだ
    extra 個（長さに分布のあるもの）．近似での最小値が 1 以下なのに，近似なしの計算で 1 を超えたときは，近似での差が
    小さい順に MORE 個まで調べる．
    """
    speed, rate = load_models(workers)
    seen, _, _, limits = st.references()
    with open(RESULTS / 'lengths_candidates.csv', newline='') as f:
        rows = list(csv.DictReader(f))
    with open(RESULTS / 'lengths_limits.csv', newline='') as f:
        upper = {row['kind'][len('upper_'):]: float(row['tolerance']) for row in csv.DictReader(f) if row['kind'].startswith('upper_')}
    rng, wide = np.random.default_rng(1), np.flatnonzero(PAIRS[:, 1] > PAIRS[:, 0])
    drawn = [(int(rng.integers(len(st.FILLINGS))), int(rng.choice(wide)), int(rng.integers(len(EXPONENTS))),
              int(rng.integers(len(DENSITIES)))) for _ in range(extra)]
    exact = {}

    def compute(indices):
        todo = sorted(set(indices) - set(exact))
        exact.update(zip(todo, run_many(_exact, todo, workers)))

    start = time.time()
    compute([_index(row) for row in rows if row['rank'] == '0'] + drawn)
    stage_of = {stage: s for s, stage in enumerate(st.STAGES)}
    gap_of = lambda case, index: st.gaps(seen[case], limits, *exact[index][:2])            # (段階,)
    groups = {}
    for row in rows:
        if row['kind'] == 'best':
            groups.setdefault((row['case'], row['stage']), []).append(row)
    chosen = {key: [_index(group[0])] for key, group in groups.items()}                    # 基準に従って調べるモデル（差の小さい順）
    for (case, stage), group in groups.items():
        if float(group[0]['gap']) <= 1 and gap_of(case, _index(group[0]))[stage_of[stage]] > 1:
            chosen[case, stage] += [_index(row) for row in group[1:]]
    compute([index for indices in chosen.values() for index in indices])
    print(f'近似なしの計算：{len(exact)} 個のモデル（{time.time() - start:.0f} 秒）')

    def differences(index):
        """近似と近似なしの計算での，モデルの値の違い（モデルの平均的な波が測れる帯域だけ）．(速度, γ の対数)．"""
        c, p, e, d = index
        measurable = exact[index][2] >= rm.SEEN
        if not measurable.any():
            return np.nan, np.nan
        return (float(np.abs(speed[c, :, :, p, e, d] - exact[index][0])[measurable].max()),
                float(np.abs(np.log(rate[c, :, :, p, e, d] / exact[index][1]))[measurable].max()))

    out, listed, worst = [], [], 0.0
    for row in rows:
        index = _index(row)
        if index not in exact or (row['kind'] == 'best' and index not in chosen[row['case'], row['stage']]):
            continue                                    # あとで加えた集計のために計算したモデルは，判定には数えない
        s = stage_of[row['stage']]
        found = float(gap_of(row['case'], index)[s])
        if row['kind'] in ('best', 'wrong'):
            worst = max(worst, abs(found - float(row['gap'])))
        if row['rank'] == '0':
            values = exact[index]
            ratio = st.ratio_of(values[0], values[1])
            listed += [dict(kind=row['kind'], case=row['case'], stage=row['stage'], band=band, ratio=float(ratio[b]),
                            speed_P=float(values[0][0, b]), speed_S=float(values[0][1, b]),
                            path_P=float(0.5 / values[1][0, b]), path_S=float(0.5 / values[1][1, b]),
                            size_P=float(values[2][0, b]), size_S=float(values[2][1, b]), **_columns(index))
                       for b, band in enumerate(data.BANDS)]
        by_speed, by_rate = differences(index)
        each = kind_gaps(seen[row['case']], limits, *exact[index][:2])
        out.append(dict(kind=row['kind'], case=row['case'], stage=row['stage'], rank=int(row['rank']), gap=float(row['gap']),
                        exact=found, exact_paths=each['paths'], exact_speed=each['speed'], exact_ratio=each['ratio'],
                        speed_difference=by_speed, rate_log_difference=by_rate, **_columns(index)))
        print(f"{row['kind']}｜{row['case']}，段階 {s + 1}，{int(row['rank']) + 1} 番目：{described(index)}｜差 近似 {float(row['gap']):.3f}，"
              f'近似なし {found:.3f}｜モデルの値の違い：速度 {by_speed:.5f}，γ の対数 {by_rate:.4f}'
              + ('' if row['kind'] in ('best', 'wrong') else
                 f"｜近似なしでの量ごとの差：平均自由行程 {each['paths']:.2f}，速度 {each['speed']:.2f}，比 {each['ratio']:.2f}"))
    for k, index in enumerate(drawn):
        by_speed, by_rate = differences(index)
        out.append(dict(kind='random', case='', stage='', rank=k, gap='', exact='', exact_paths='', exact_speed='', exact_ratio='',
                        speed_difference=by_speed, rate_log_difference=by_rate, **_columns(index)))
        print(f'random｜{described(index)}｜測れる帯域 {int((exact[index][2] >= rm.SEEN).sum())} / 6｜'
              f'モデルの値の違い：速度 {by_speed:.5f}，γ の対数 {by_rate:.4f}')
    rm._write(RESULTS / 'lengths_exact.csv', out)
    rm._write(RESULTS / 'lengths_exact_model.csv', listed)
    print(f'近似と近似なしの計算での差の違い（合成波形に合わせたモデルでの最大）：{worst:.3f}')

    verdicts = []
    for (case, stage), group in groups.items():
        s = stage_of[stage]
        checked = [float(gap_of(case, index)[s]) for index in chosen[case, stage]]
        approximate = float(group[0]['gap'])
        verdict, value = decided(approximate, checked, upper[stage])
        unsure = verdict != '重なる' and (value - worst <= 1 or (value >= upper[stage]) != (value - worst >= upper[stage])
                                          or (value >= upper[stage]) != (value + worst >= upper[stage]))
        verdicts.append(dict(case=case, stage=stage, approximate=approximate, exact_first=checked[0], exact_least=min(checked),
                             checked=len(checked), value=value, upper=upper[stage], verdict=verdict,
                             unsure=int(unsure), difference=worst))
        print(f'{case}，段階 {s + 1}：近似 {approximate:.2f}，近似なし {checked[0]:.2f}（調べた {len(checked)} 個の最小 {min(checked):.2f}）'
              f' → {verdict}（判定に使った差 {value:.2f}，「重ならない」は {upper[stage]:.2f} 以上）'
              + ('．近似の誤差の範囲で，判定が変わりうる' if unsure else ''))
    rm._write(RESULTS / 'lengths_verdict.csv', verdicts)
    for row in rows:
        if row['kind'] == 'wrong':
            s = stage_of[row['stage']]
            print(f"取り違えた中身｜{row['case']}，段階 {s + 1}：{described(_index(row))}｜差 近似 {float(row['gap']):.2f}，"
                  f"近似なし {float(gap_of(row['case'], _index(row))[s]):.2f}")
    return verdicts


def _beyond(task):
    filling, half, density = task
    return st.direct_values(st.FILLINGS[filling], half, density)


def beyond(workers=3):
    """補足：探した範囲の上の端より長い，長さの揃ったクラックの，段階 3 の差を，近似なしの理論で求める．

    硬さは BEYOND_FILLINGS，密度は 半長 × BEYOND_RATIOS から選ぶ（半長 2.5 で最もよく合った値のまわり）．格子が粗いので，
    最小値が格子の端にあるかどうかも書く（空は硬さの下の限りなので，端とは数えない）．判定には使わない．結果は
    results/lengths_beyond.csv（半長ごとの最小値）と lengths_beyond_models.csv（調べたモデルのすべて）．
    """
    tasks = [(c, half, half * ratio) for half in BEYOND for c in BEYOND_FILLINGS for ratio in BEYOND_RATIOS]
    start = time.time()
    found = run_many(_beyond, tasks, workers)
    print(f'近似なしの計算：{len(tasks)} 個のモデル（{time.time() - start:.0f} 秒）')
    seen, _, _, limits = st.references()
    last, rows, every = len(st.STAGES) - 1, [], []
    for case in rm.RANDOM:
        for half in BEYOND:
            listed = [(float(st.gaps(seen[case], limits, *values[:2])[last]), task) for task, values in zip(tasks, found) if task[1] == half]
            every += [dict(case=case, half=float(half), stiffness=st.LABELS[c], density=float(density), gap=gap)
                      for gap, (c, _, density) in listed]
            gap, (c, _, density) = min(listed, key=lambda pair: pair[0])
            edge = [label for label, flag in (('硬さ', c == BEYOND_FILLINGS[-1]),
                                              ('密度', np.isclose(density / half, (BEYOND_RATIOS[0], BEYOND_RATIOS[-1])).any())) if flag]
            by_filling = {st.LABELS[k]: min(g for g, task in listed if task[0] == k) for k in BEYOND_FILLINGS}
            rows.append(dict(case=case, stage=st.STAGES[last], half=float(half), gap=gap, stiffness=st.LABELS[c], density=float(density),
                             edge='+'.join(edge)))
            print(f'{case}，段階 {last + 1}，半長 {half:.1f}：差の最小値 {gap:.2f}｜硬さ {st.LABELS[c]}，密度 {density:.3f}'
                  + (f'（調べた格子の端：{"，".join(edge)}）' if edge else '')
                  + '｜硬さごと ' + ' '.join(f'{label}:{value:.2f}' for label, value in by_filling.items()))
    rm._write(RESULTS / 'lengths_beyond.csv', rows)
    rm._write(RESULTS / 'lengths_beyond_models.csv', every)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('models', 'compare', 'confirm', 'beyond'))
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    {'models': models, 'compare': compare, 'confirm': confirm, 'beyond': beyond}[args.command](args.workers)
