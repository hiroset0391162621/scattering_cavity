"""中身の硬さを連続に変えたクラックの平均的な波が，ランダム媒質の平均的な波と重なるかを調べる（理論の計算だけ）．

    python3 -m validation.stiffness table --workers 3     # 理論の表（中身の硬さ，密度，波数ごとの波数．約 6 分．results/stiffness_table.npz）
    python3 -m validation.stiffness compare               # 保存してある波形から測った値と比べる（約 1 分．表がなければ先に作る）
    python3 -m validation.stiffness confirm --workers 3   # 表から求めたモデルの値を，表を使わない計算で確かめる（compare のあとに行う．約 1 分）

ねらい：平均的な波（観測点と配置について平均した波）の減衰の比 P ÷ S と速度は，クラックの合成波形とランダム媒質で違って
いた（docs/envelope_analysis.md の 5.5 節）．ただし，比べたクラックは，空（C = 0）と液体入り（開口が変化しない．C = ∞）
だけである．中身がばねとして働くクラックで硬さ C を連続に変えたときに，ランダム媒質と同じ値になる組があれば，この違いは，
クラックと見分ける手がかりにならない．新しい波形の計算はしない．

測る量（validation.random_medium.mean_wave と同じ測り方）：帯域ごとに，平均的な波の速度と，振幅が減る割合 γ．爆発の震源の
動径成分から P波，断層型の震源の接線成分から S波の値を求める．散乱の平均自由行程は 1/(2γ)，減衰 1/Q の比 P ÷ S は
(P波の速度 × γ_P) ÷ (S波の速度 × γ_S) である．平均的な波の振幅が，最も内側の円で，媒質が一様なときの SEEN（0.2）倍より
小さい帯域の値は使わない（random_medium.shear_speeds と同じ決まり）．比は，P波と S波の両方が使える帯域だけで求める．
測った値の誤差は，配置を 1 つずつ抜いて求め直したときのばらつき（ジャックナイフ法の標準誤差）とする．

クラックのモデル：向きがランダムで長さの揃ったクラック．半長は HALVES，密度は DENSITY を細かくした格子，中身の硬さは，
空（C = 0），STIFFNESS の 25 通り，液体入り（C = ∞）．理論の波数（crackscatter.theory．クラックが互いに無関係に散らばって
いる場合）を，合成波形と同じ複素数の周波数で求め，同じ観測点の円での「平均的な波 ÷ 媒質が一様なときの波」を作って，
測定と同じ式を当てはめる．表は実数の周波数で作り，周波数の虚部の分は 2 次の式で延ばす．

判定の基準（硬さを変えた理論の表を計算する前に，ここに書いた．値は，クラックの合成波形だけから，実行のたびに求める．
保存してある合成波形では，許容幅は，比の対数 0.294，速度 0.0136，S波の γ の対数 0.296，P波の γ の対数 0.553 に，
「重ならない」は，どの段階でも 3.44–3.45 以上になった）．
  許容幅：クラックの合成波形 2 つに，正しい値（半長 1，置いた密度，正しい中身）を入れた理論の値と，測った値との食い違いの
      最大値．量の種類ごとに決める（比の対数，速度 ÷ 母岩の速度，S波の γ の対数，P波の γ の対数）．比べる合成波形の
      測定の誤差の 2 倍の方が大きい量では，そちらを使う．
  差：|モデルの値 − 測った値| ÷ 許容幅 の，使える帯域と量についての最大．これを，半長，密度，硬さについて最小にする．
      段階 1：減衰の比だけ
      段階 2：減衰の比と，P波と S波の速度
      段階 3：測れた量すべて（段階 2 に，S波と P波の γ を加える）
  「重なる」    ：差の最小値が 1 以下（クラックの理論が，クラックの合成波形に合うのと同じ程度に合う）
  「重ならない」：差の最小値が，クラックの合成波形に取り違えた中身を仮定したときの値以上．取り違えた中身は，空の合成波形に
                  液体入り（C = ∞），液体入りの合成波形に空（C = 0）で，半長と密度は自由に選ぶ．2 つのうち小さい方を使う．
  その間        ：区別は弱い
ランダム媒質で「重ならない」となった段階の量だけが，クラックと見分ける手がかりになりうる．配置を 1 つ抜いた 6 通りの値
には基準を決めず，並べるだけにする．

基準を決めた時点で知っていたこと：4 つの合成波形の平均的な波の測定値（速度，散乱の平均自由行程，減衰の比）と，クラックの
合成波形に正しい値を入れた理論の値．硬さが中間のクラックの理論の値と，ランダム媒質との差は，求めていなかった．

結果は docs/envelope_analysis.md の 5.6 節と，docs/synthetic_test.md の 9.4 節（図 17）にある．
"""
import argparse
import csv
import os
import time
import warnings
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np
from scipy.interpolate import CubicSpline

import validation.envelope_data as data
from crackscatter import Dry, Family, Fluid, FluidFilled, KawaharaYamashita
from crackscatter.meanwave import run_many
from crackscatter.theory import effective_wavenumbers
from validation import random_medium as rm
from validation.dense_media import UNIT

RESULTS = Path(__file__).parent / 'results'
TABLE = RESULTS / 'stiffness_table.npz'
STIFFNESS = 10 ** (np.arange(-9, 16) / 6)       # ばねとして働く中身の硬さ C．0.032 から 316 まで，1 桁を 6 等分


def spring(stiffness):
    """硬さ C のばねとして働く中身．開口を長さと同じに取るので，クラックの長さを変えても C は変わらない
    （長さ 2 では validation.dense_media.gas と同じ）．"""
    return FluidFilled(Fluid(float(stiffness), 1e-3), aspect=1.0, flow=False)


FILLINGS = (Dry(), *(spring(c) for c in STIFFNESS), KawaharaYamashita())                  # 両端は C = 0 と C = ∞
LABELS = ('dry', *(f'{c:.3g}' for c in STIFFNESS), 'liquid')
DENSITY = np.geomspace(0.01, 0.4, 17)           # 表を作る密度
KA = np.geomspace(0.15, 14.5, 46)               # 表を作る，母岩の S波の波数 × 半長
HALVES = np.geomspace(0.25, 2.5, 61)            # 探す半長
FINER = 4                                       # 探す密度は，表の密度の間をこの数に分けた格子
SPEEDS = (UNIT.vp, UNIT.vs)                     # 波の並びは，どの配列でも (P, S)
SOURCE_OF = ('explosion', 'couple')             # P波，S波の平均的な波を測る震源
CASES = (*data.CASES, *rm.RANDOM)
TRUE = {'dry': 0, 'liquid': len(FILLINGS) - 1}  # クラックの合成波形の，正しい中身の番号
WRONG = {'dry': len(FILLINGS) - 1, 'liquid': 0}                                           # 取り違えた中身の番号
STAGES = ('ratio', 'ratio+speed', 'all')
KINDS = ('ratio', 'speed', 'rate_P', 'rate_S')  # 許容幅を決める量の種類


# ---- 理論の表 ----------------------------------------------------------------------------

def _row(task):
    """硬さの番号と密度から，波数（半長 1，母岩の S波速度 1 の単位）を求める．形は (KA, 2)．"""
    filling, density = task
    family = Family(float(density), 2.0, FILLINGS[filling])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.array([effective_wavenumbers(UNIT, family, ka) for ka in KA])


def table(workers=3):
    """理論の波数の表を作って保存する．形は (硬さ, 密度, 波数, 波)．"""
    tasks = [(filling, density) for filling in range(len(FILLINGS)) for density in DENSITY]
    start, rows, step = time.time(), [], 3 * len(DENSITY)
    for first in range(0, len(tasks), step):
        rows += run_many(_row, tasks[first:first + step], workers)
        print(f'  硬さ {min(first // len(DENSITY) + 3, len(FILLINGS))} / {len(FILLINGS)} 通りまで（{time.time() - start:.0f} 秒）',
              flush=True)
    wavenumber = np.array(rows).reshape(len(FILLINGS), len(DENSITY), len(KA), 2)
    np.savez(TABLE, wavenumber=wavenumber, stiffness=STIFFNESS, density=DENSITY, ka=KA)
    return wavenumber


def load_table(workers=3):
    """保存してある表．なければ，または格子が今のものと違えば，作り直す．"""
    if TABLE.exists():
        with np.load(TABLE) as saved:
            if all(np.array_equal(saved[key], grid) for key, grid in (('stiffness', STIFFNESS), ('density', DENSITY), ('ka', KA))):
                return saved['wavenumber']
    return table(workers)


def finer(grid, parts=FINER):
    """等比の格子の間を parts 個に分けた格子．"""
    return np.geomspace(grid[0], grid[-1], parts * (len(grid) - 1) + 1)


# ---- モデルの平均的な波を，測定と同じように測る --------------------------------------------------

def increments(wavenumber, halves, densities, omega, speed0, table_density=DENSITY, ka=KA):
    """クラックの媒質の波数 − 母岩の波数．合成波形と同じ複素数の角周波数 omega での値．形は (半長, 密度, 周波数)．

    wavenumber は，1 つの硬さ，1 つの波の表（形は (table_density, ka)．半長 1 の単位）．半長 a のクラックの波数は，
    K(ω) = K1(ωa) / a である（K1 は半長 1 での波数）．K1(x) = x f(ln x) と書き，f を ln x について補間する．周波数の虚部
    ω_i の分は，実軸での微分で 2 次まで延ばす：K ≈ ω_r f + i ω_i (f + f') − ω_i² (f' + f'') / (2 ω_r)．
    密度については，(波数の差) ÷ 密度 を，密度の対数について補間する．
    """
    spline = CubicSpline(np.log(ka), wavenumber / ka, axis=-1)
    x = np.log(np.outer(halves, omega.real))                                                # (半長, 周波数)
    if x.min() < np.log(ka[0]) or x.max() > np.log(ka[-1]) or min(densities) < table_density[0] or max(densities) > table_density[-1]:
        raise ValueError('表の範囲の外です')
    f, first, second = spline(x), spline(x, 1), spline(x, 2)                                 # (表の密度, 半長, 周波数)
    extended = omega.real * f + 1j * omega.imag * (f + first) - omega.imag ** 2 / (2 * omega.real) * (first + second)
    change = (extended - omega / speed0) / np.asarray(table_density)[:, None, None]
    change = CubicSpline(np.log(table_density), change, axis=0)(np.log(densities)) * np.asarray(densities)[:, None, None]
    return np.moveaxis(change, 0, 1)


def fitted(change, omega, share):
    """波数の差 change（形は (…, 周波数)）を持つ平均的な波に，mean_wave と同じ式を当てはめる．戻り値は (遅さの増分, γ)．

    4 つの円での比 exp(i × change × (r − INNER)) と，exp((iωΔs − γ)(r − INNER)) との差の 2 乗和（重みは share）を最小に
    する．出発点は，周波数ごとに同じ形に書き直した値の重みつき平均で，ガウス・ニュートン法で進める．差が増える歩みは，
    増えなくなるまで半分にする．
    """
    reach = (np.array(list(data.RINGS)) - rm.INNER)[:, None]                                 # (円, 1)
    target = np.exp(1j * change[..., None, :] * reach)                                       # (…, 円, 周波数)
    each = change.real / omega.real
    slow = (share * omega.real ** 2 * each).sum(-1) / (share * omega.real ** 2).sum()
    rate = np.maximum((share * (change.imag - omega.imag * each)).sum(-1), 1e-6)
    wave_of = lambda slow, rate: np.exp((1j * omega * slow[..., None, None] - rate[..., None, None]) * reach)
    misfit_of = lambda wave: (share * np.abs(target - wave) ** 2).sum((-2, -1))
    total = lambda values: (share * values).sum((-2, -1))
    wave = wave_of(slow, rate)
    misfit = misfit_of(wave)
    for _ in range(30):
        rest, by_slow, by_rate = target - wave, 1j * omega * reach * wave, -reach * wave
        a, b, d = total(np.abs(by_slow) ** 2), total((np.conj(by_slow) * by_rate).real), total(np.abs(by_rate) ** 2)
        g, h = total((np.conj(by_slow) * rest).real), total((np.conj(by_rate) * rest).real)
        det = a * d - b * b
        det = np.where(det > 0, det, np.inf)
        move_slow, move_rate, scale = (d * g - b * h) / det, (a * h - b * g) / det, np.ones_like(misfit)
        for _ in range(8):
            trial_slow, trial_rate = slow + scale * move_slow, np.maximum(rate + scale * move_rate, 1e-6)
            trial_wave = wave_of(trial_slow, trial_rate)
            trial = misfit_of(trial_wave)
            worse = trial > misfit
            if not worse.any():
                break
            scale = np.where(worse, scale / 2, scale)
        moved = np.maximum(np.abs(trial_slow - slow).max() * np.abs(omega).max() * reach.max(), np.abs(trial_rate / rate - 1).max())
        keep = (trial <= misfit)[..., None, None]
        slow, rate = np.where(keep[..., 0, 0], trial_slow, slow), np.where(keep[..., 0, 0], trial_rate, rate)
        wave, misfit = np.where(keep, trial_wave, wave), np.minimum(trial, misfit)
        if moved < 1e-7:
            break
    return slow, rate


def model_waves(wavenumber, halves=HALVES, densities=None, **grids):
    """1 つの硬さのモデルに，測定と同じ測り方をした値．戻り値は (速度 ÷ 母岩の速度, γ)．形はどちらも (波, 帯域, 半長, 密度)．

    wavenumber は，その硬さの表（形は (密度, 波数, 波)）．grids は increments に渡す（表の格子を変えるとき）．
    """
    densities = finer(DENSITY) if densities is None else np.asarray(densities)
    speed, rate = np.zeros((2, 2, len(data.BANDS), len(halves), len(densities)))
    for w, speed0 in enumerate(SPEEDS):
        for b, band in enumerate(data.BANDS):
            _, omega, share = rm.band_frequencies(band)
            slow, rate[w, b] = fitted(increments(wavenumber[..., w], halves, densities, omega, speed0, **grids), omega, share)
            speed[w, b] = 1 / (1 + speed0 * slow)
    return speed, rate


# ---- 測った値 ----------------------------------------------------------------------------

def ratio_of(speed, rate):
    """減衰 1/Q の比 P ÷ S．speed は母岩の速度との比，rate は γ．どちらも，初めの軸が波 (P, S)．"""
    return (SPEEDS[0] * speed[0] * rate[0]) / (SPEEDS[1] * speed[1] * rate[1])


def _values(ratios):
    """比（P波，S波の順）から，(速度 ÷ 母岩の速度, γ, 最も内側の円での振幅)．形はどれも (波, 帯域)．"""
    waves = [rm.mean_wave(None, source, ratio) for source, ratio in zip(SOURCE_OF, ratios)]
    pick = lambda i: np.array([[wave[band][i] for band in data.BANDS] for wave in waves])
    return pick(0) / np.array(SPEEDS)[:, None], 0.5 / pick(1), pick(2)


def jackknife(left):
    """1 つずつ抜いた値 left（初めの軸が，抜いたものの番号）から求めた標準誤差．"""
    n = len(left)
    return np.sqrt((n - 1) / n * ((left - left.mean(0)) ** 2).sum(0))


def measured(case):
    """保存してある波形から測った平均的な波の値と，その誤差．配列の並びは (波, 帯域)．

    戻り値の辞書：
      speed, rate, size        速度 ÷ 母岩の速度，振幅が減る割合 γ，最も内側の円での振幅
      usable                   使える帯域（size が SEEN 以上）
      ratio                    減衰の比 P ÷ S．形は (帯域,)
      speed_error, rate_error, ratio_error      標準誤差（rate と ratio は対数の誤差）
      left_speed, left_rate    配置を 1 つずつ抜いたときの値．形は (配置, 波, 帯域)
    """
    each = [rm.layout_ratios(case, source) for source in SOURCE_OF]
    speed, rate, size = _values([ratios.mean(0) for ratios in each])
    left = [_values([np.delete(ratios, i, 0).mean(0) for ratios in each]) for i in range(len(each[0]))]
    left_speed, left_rate = (np.array([values[i] for values in left]) for i in range(2))
    left_ratio = ratio_of(np.moveaxis(left_speed, 1, 0), np.moveaxis(left_rate, 1, 0))
    return dict(speed=speed, rate=rate, size=size, usable=size >= rm.SEEN, ratio=ratio_of(speed, rate),
                speed_error=jackknife(left_speed), rate_error=jackknife(np.log(left_rate)),
                ratio_error=jackknife(np.log(left_ratio)), left_speed=left_speed, left_rate=left_rate)


def family_values(family):
    """表を使わずに求めた，クラックの集まり family の (速度 ÷ 母岩の速度, γ, 最も内側の円での振幅)．形はどれも (波, 帯域)．

    理論の波数を，合成波形と同じ複素数の周波数で直接求め，rm.mean_wave で測る．時間がかかるので，確認にだけ使う．
    """
    used = np.any([rm.band_frequencies(band)[0] for band in data.BANDS], 0)
    wavenumber = np.zeros((len(data.OMEGA), 2), complex)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        wavenumber[used] = [effective_wavenumbers(UNIT, family, omega) for omega in data.OMEGA[used]]
    reach = np.array(list(data.RINGS))[:, None] - rm.INNER
    return _values([np.exp(1j * (wavenumber[:, w] - data.OMEGA / speed0) * reach) for w, speed0 in enumerate(SPEEDS)])


def direct_values(filling, half, density):
    """表を使わずに求めた，長さの揃ったクラックのモデルの値（family_values と同じ並び）．"""
    return family_values(Family(float(density), 2 * float(half), filling))


def at_truth(case):
    """クラックの合成波形に正しい値を入れた理論の平均的な波に，測定と同じ測り方をした値．

    戻り値は (速度 ÷ 母岩の速度, γ, 置いた密度)．波数は，合成波形と同じ複素数の周波数で直接求める（表は使わない）．
    """
    density = float(np.mean([len(saved['crack_x']) / (np.pi * data.RADIUS ** 2) for saved in data.load(case)]))
    speed, rate, _ = direct_values(data.CASES[case], data.LENGTH / 2, density)
    return speed, rate, density


# ---- 差と判定 ----------------------------------------------------------------------------

def parts(seen, speed, rate):
    """量の種類ごとの，|モデルの値 − 測った値|．使えない帯域は nan．

    speed, rate はモデルの値で，形は (波, 帯域, …)．戻り値は {種類: 配列}．'ratio' の形は (帯域, …)，'speed' は (波, 帯域, …)，
    'rate_P' と 'rate_S' は (帯域, …)．比と γ は対数の差，速度は母岩の速度との比の差．
    """
    wide = lambda values: np.asarray(values, float).reshape(np.shape(values) + (1,) * (speed.ndim - 2))
    hide = lambda usable: np.where(wide(usable), 0.0, np.nan)
    usable = seen['usable']
    out = {'ratio': np.abs(np.log(ratio_of(speed, rate) / wide(seen['ratio']))) + hide(usable[0] & usable[1]),
           'speed': np.abs(speed - wide(seen['speed'])) + hide(usable)}
    logs = np.abs(np.log(rate / wide(seen['rate']))) + hide(usable)
    out['rate_P'], out['rate_S'] = logs[0], logs[1]
    return out


def tolerances(seen, at):
    """許容幅 {種類: 値}．クラックの合成波形 seen[case] と，正しい値を入れた理論の値 at[case] = (speed, rate) との食い違いの最大．"""
    found = [parts(seen[case], *at[case]) for case in at]
    return {kind: float(max(np.nanmax(one[kind]) for one in found)) for kind in KINDS}


def widths(seen, limits):
    """合成波形ごとの許容幅 {種類: 配列}．limits の値と，測定の誤差の 2 倍の，大きい方．"""
    return {'ratio': np.maximum(limits['ratio'], 2 * seen['ratio_error']),
            'speed': np.maximum(limits['speed'], 2 * seen['speed_error']),
            'rate_P': np.maximum(limits['rate_P'], 2 * seen['rate_error'][0]),
            'rate_S': np.maximum(limits['rate_S'], 2 * seen['rate_error'][1])}


def gaps(seen, limits, speed, rate):
    """差（|モデルの値 − 測った値| ÷ 許容幅 の最大）．戻り値の形は (段階, …)．段階の並びは STAGES．"""
    found, width = parts(seen, speed, rate), widths(seen, limits)
    wide = lambda values: values.reshape(values.shape + (1,) * (speed.ndim - 2))
    scaled = {kind: found[kind] / wide(width[kind]) for kind in KINDS}
    worst = lambda values, axes: np.nanmax(np.where(np.isnan(values), -np.inf, values), axes)
    first = worst(scaled['ratio'], 0)
    second = np.maximum(first, worst(scaled['speed'], (0, 1)))
    return np.array([first, second, np.maximum(second, np.maximum(worst(scaled['rate_P'], 0), worst(scaled['rate_S'], 0)))])


def search(models, seen, limits, only=None):
    """硬さごとに，半長と密度について差を最小にする．戻り値は (差, 半長の番号, 密度の番号)．形はどれも (硬さ, 段階)．

    models は，硬さごとの model_waves の戻り値の並び．only を渡すと，その番号の硬さだけを調べる（戻り値の初めの軸は長さ 1）．
    """
    best, at_half, at_density = [], [], []
    for speed, rate in (models if only is None else [models[only]]):
        found = gaps(seen, limits, speed, rate)                                             # (段階, 半長, 密度)
        flat = found.reshape(len(found), -1)
        where = flat.argmin(1)
        i, j = np.unravel_index(where, found.shape[1:])
        best.append(flat[np.arange(len(flat)), where])
        at_half.append(i)
        at_density.append(j)
    return np.array(best), np.array(at_half), np.array(at_density)


def references():
    """4 つの合成波形の測った値，クラックの合成波形に正しい値を入れた理論の値，置いた密度，許容幅．"""
    seen = {case: measured(case) for case in CASES}
    at, placed = {}, {}
    for case in data.CASES:
        *at[case], placed[case] = at_truth(case)
    return seen, at, placed, tolerances(seen, at)


def judged(value, upper):
    """1 以下なら「重なる」，upper 以上なら「重ならない」，その間は「区別は弱い」．"""
    return '重なる' if value <= 1 else '重ならない' if value >= upper else '区別は弱い'


# ---- 全体 --------------------------------------------------------------------------------

BAND_NAMES = ('低い', '中間', '高い')
STAGE_NAMES = ('比だけ', '比と速度', '測れた量すべて')
KIND_NAMES = {'ratio': '比の対数', 'speed': '速度 ÷ 母岩の速度', 'rate_P': 'P波の γ の対数', 'rate_S': 'S波の γ の対数'}


def compare(workers=3):
    """測った値と，硬さを変えたクラックのモデルを比べる．結果は results/stiffness_*.csv に書く．"""
    start = time.time()
    wavenumber = load_table(workers)
    densities = finer(DENSITY)
    models = [model_waves(one) for one in wavenumber]
    print(f'モデルの値：硬さ {len(models)} 通り × 半長 {len(HALVES)} 通り × 密度 {len(densities)} 通り（{time.time() - start:.0f} 秒）')

    seen, at, placed, limits = references()

    # 表と式の確認：正しい値での，表から求めた値と，直接求めた値
    for case in data.CASES:
        speed, rate = model_waves(wavenumber[TRUE[case]], np.array([data.LENGTH / 2]), np.array([placed[case]]))
        print(f'{case}：表から求めた値と，直接求めた値の差．速度 {np.abs(speed[..., 0, 0] - at[case][0]).max():.5f}，'
              f'γ の対数 {np.abs(np.log(rate[..., 0, 0] / at[case][1])).max():.4f}')

    rows = []
    for case in CASES:
        one = seen[case]
        print(f'=== {case}：測った値（± は標準誤差．かっこは，使わない帯域）')
        for b, band in enumerate(data.BANDS):
            cells = []
            for w, kind in enumerate('PS'):
                mark = ('', '') if one['usable'][w, b] else ('（', '）')
                cells.append(f"{mark[0]}{kind}波：速度 {one['speed'][w, b]:.4f}±{one['speed_error'][w, b]:.4f}，"
                             f"平均自由行程 {0.5 / one['rate'][w, b]:.2f}（対数の誤差 {one['rate_error'][w, b]:.3f}），"
                             f"振幅 {one['size'][w, b]:.2f}{mark[1]}")
            both = one['usable'][:, b].all()
            cells.append(f"比 P÷S {one['ratio'][b]:.3f}（対数の誤差 {one['ratio_error'][b]:.3f}）" if both else
                         f"（比 P÷S {one['ratio'][b]:.3f}）")
            print(f'  {BAND_NAMES[b]}：' + '｜'.join(cells))
            row = dict(case=case, band=band, usable_P=int(one['usable'][0, b]), usable_S=int(one['usable'][1, b]),
                       ratio=float(one['ratio'][b]), ratio_log_error=float(one['ratio_error'][b]))
            for w, kind in enumerate('PS'):
                row.update({f'speed_{kind}': float(one['speed'][w, b]), f'speed_error_{kind}': float(one['speed_error'][w, b]),
                            f'path_{kind}': float(0.5 / one['rate'][w, b]), f'rate_log_error_{kind}': float(one['rate_error'][w, b]),
                            f'size_{kind}': float(one['size'][w, b])})
            if case in at:
                row.update(theory_ratio=float(ratio_of(*at[case])[b]),
                           **{f'theory_speed_{kind}': float(at[case][0][w, b]) for w, kind in enumerate('PS')},
                           **{f'theory_path_{kind}': float(0.5 / at[case][1][w, b]) for w, kind in enumerate('PS')})
            rows.append(row)
        if case in at:
            print('  正しい値を入れた理論：比 ' + ' '.join(f'{v:.3f}' for v in ratio_of(*at[case]))
                  + '｜S波の速度 ' + ' '.join(f'{v:.4f}' for v in at[case][0][1])
                  + '｜P波の速度 ' + ' '.join(f'{v:.4f}' for v in at[case][0][0])
                  + '｜S波の平均自由行程 ' + ' '.join(f'{v:.2f}' for v in 0.5 / at[case][1][1])
                  + '｜P波の平均自由行程 ' + ' '.join(f'{v:.2f}' for v in 0.5 / at[case][1][0]))
    rm._write(RESULTS / 'stiffness_measured.csv', rows)

    print('許容幅（クラックの合成波形に正しい値を入れた理論との食い違いの最大）：'
          + '，'.join(f'{KIND_NAMES[kind]} {limits[kind]:.4f}' for kind in KINDS))
    wrong = np.array([search(models, seen[case], limits, WRONG[case])[0][0] for case in data.CASES])       # (合成波形, 段階)
    upper = wrong.min(0)
    for s, name in enumerate(STAGE_NAMES):
        print(f'  段階 {s + 1}（{name}）：取り違えた中身での差 ' + '，'.join(f'{case} {wrong[i, s]:.2f}' for i, case in enumerate(data.CASES))
              + f' → 「重ならない」は {upper[s]:.2f} 以上' + ('（1 以下なので，この段階では中身の取り違えも退けられない）' if upper[s] <= 1 else ''))

    fits, curves, shown = [], [], []
    for case in CASES:
        one = seen[case]
        best, at_half, at_density = search(models, one, limits)                             # (硬さ, 段階)
        left = []
        for speed, rate in zip(one['left_speed'], one['left_rate']):
            other = dict(one, speed=speed, rate=rate, ratio=ratio_of(speed, rate))
            left.append(search(models, other, limits)[0].min(0))
        left = np.array(left)                                                               # (配置, 段階)
        print(f'=== {case}')
        for s, name in enumerate(STAGE_NAMES):
            c = int(best[:, s].argmin())
            i, j = int(at_half[c, s]), int(at_density[c, s])
            speed, rate = (values[:, :, i, j] for values in models[c])
            found, width = parts(one, speed, rate), widths(one, limits)
            scaled = {kind: found[kind] / width[kind] for kind in KINDS}
            tight = max(KINDS[:(1, 2, 4)[s]], key=lambda kind: np.nanmax(scaled[kind]))
            edge = [label for label, flag in (('半長', i in (0, len(HALVES) - 1)), ('密度', j in (0, len(densities) - 1))) if flag]
            verdict = judged(best[c, s], upper[s])
            print(f'  段階 {s + 1}（{name}）：差の最小値 {best[c, s]:.2f} → {verdict}｜硬さ {LABELS[c]}，半長 {HALVES[i]:.2f}，'
                  f'密度 {densities[j]:.3f}' + (f'（探した範囲の端：{"，".join(edge)}）' if edge else '')
                  + f'｜差を決めた量：{KIND_NAMES[tight]}｜配置を 1 つ抜いたとき ' + ' '.join(f'{v:.2f}' for v in left[:, s]))
            print('      モデル：比 ' + ' '.join(f'{v:.3f}' for v in ratio_of(speed, rate))
                  + '｜S波の速度 ' + ' '.join(f'{v:.4f}' for v in speed[1]) + '｜P波の速度 ' + ' '.join(f'{v:.4f}' for v in speed[0])
                  + '｜S波の平均自由行程 ' + ' '.join(f'{v:.2f}' for v in 0.5 / rate[1])
                  + '｜P波の平均自由行程 ' + ' '.join(f'{v:.2f}' for v in 0.5 / rate[0]))
            ends = {label: float(best[index, s]) for label, index in (('dry', 0), ('liquid', len(FILLINGS) - 1))}
            within = [LABELS[k] for k in range(len(FILLINGS)) if best[k, s] <= 1]
            print(f'      差が 1 以下になる硬さ：{within[0]} から {within[-1]}（{len(within)} 通り）' if within else
                  '      差が 1 以下になる硬さはない' + f'（空で {ends["dry"]:.2f}，液体入りで {ends["liquid"]:.2f}）')
            fits.append(dict(case=case, stage=STAGES[s], gap=float(best[c, s]), verdict=verdict, upper=float(upper[s]),
                             stiffness=LABELS[c], half=float(HALVES[i]), density=float(densities[j]), edge='+'.join(edge),
                             tight=tight, gap_dry=ends['dry'], gap_liquid=ends['liquid'],
                             within_first=within[0] if within else '', within_last=within[-1] if within else '',
                             within_count=len(within),
                             left_low=float(left[:, s].min()), left_high=float(left[:, s].max()),
                             **{f'left_{seed}': float(v) for seed, v in zip(data.SEEDS, left[:, s])}))
            cell = lambda value: '' if np.isnan(value) else float(value)
            for b, band in enumerate(data.BANDS):
                shown.append(dict(case=case, stage=STAGES[s], band=band, ratio=float(ratio_of(speed, rate)[b]),
                                  speed_P=float(speed[0, b]), speed_S=float(speed[1, b]),
                                  path_P=float(0.5 / rate[0, b]), path_S=float(0.5 / rate[1, b]),
                                  gap_ratio=cell(scaled['ratio'][b]), gap_speed_P=cell(scaled['speed'][0, b]),
                                  gap_speed_S=cell(scaled['speed'][1, b]), gap_rate_P=cell(scaled['rate_P'][b]),
                                  gap_rate_S=cell(scaled['rate_S'][b])))
            curves += [dict(case=case, stage=STAGES[s], stiffness=LABELS[k], gap=float(best[k, s]),
                            half=float(HALVES[at_half[k, s]]), density=float(densities[at_density[k, s]]))
                       for k in range(len(FILLINGS))]
    rm._write(RESULTS / 'stiffness_fit.csv', fits)
    rm._write(RESULTS / 'stiffness_model.csv', shown)
    rm._write(RESULTS / 'stiffness_curve.csv', curves)
    rm._write(RESULTS / 'stiffness_limits.csv',
              [dict(kind=kind, tolerance=limits[kind]) for kind in KINDS]
              + [dict(kind=f'upper_{STAGES[s]}', tolerance=float(upper[s])) for s in range(len(STAGES))]
              + [dict(kind=f'wrong_{case}_{STAGES[s]}', tolerance=float(wrong[i, s]))
                 for i, case in enumerate(data.CASES) for s in range(len(STAGES))])
    return fits, limits, upper


def _direct(task):
    filling, half, density = task
    return direct_values(FILLINGS[filling], half, density)


def confirm(workers=3, extra=12):
    """表から求めたモデルの値を，表を使わない直接の計算と比べる．戻り値は (速度の差, γ の対数の差) の最大．

    調べるのは，最もよく合ったモデル（results/stiffness_fit.csv）と，硬さ，半長，密度を乱数で選んだ extra 個．比べるのは，
    モデルの平均的な波が測れる帯域（最も内側の円での振幅が SEEN 以上）だけである．それより小さくなる帯域では，測定の
    当てはめ（出発点を粗く取り直す）が，理論の値から離れた解を返すことがある．
    """
    wavenumber, rng = load_table(workers), np.random.default_rng(1)
    with open(RESULTS / 'stiffness_fit.csv', newline='') as f:
        picked = [(LABELS.index(row['stiffness']), float(row['half']), float(row['density'])) for row in csv.DictReader(f)]
    names = [f'最もよく合ったモデル {k + 1}' for k in range(len(picked))] + [f'乱数で選んだモデル {k + 1}' for k in range(extra)]
    picked += [(int(rng.integers(len(FILLINGS))), float(np.exp(rng.uniform(*np.log(HALVES[[0, -1]])))),
                float(np.exp(rng.uniform(*np.log(DENSITY[[0, -1]]))))) for _ in range(extra)]
    worst = np.zeros(2)
    for name, (filling, half, density), (speed, rate, size) in zip(names, picked, run_many(_direct, picked, workers)):
        found = model_waves(wavenumber[filling], np.array([half]), np.array([density]))
        seen = size >= rm.SEEN
        gap = np.array([np.abs(found[0][..., 0, 0] - speed)[seen].max(), np.abs(np.log(found[1][..., 0, 0] / rate))[seen].max()])
        worst = np.maximum(worst, gap)
        print(f'{name}：硬さ {LABELS[filling]}，半長 {half:.2f}，密度 {density:.3f}．測れる帯域 {int(seen.sum())} / {seen.size}．'
              f'速度の差 {gap[0]:.5f}，γ の対数の差 {gap[1]:.4f}')
    print(f'最大：速度の差 {worst[0]:.5f}，γ の対数の差 {worst[1]:.4f}')
    return worst


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('table', 'compare', 'confirm'))
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    {'table': table, 'compare': compare, 'confirm': confirm}[args.command](args.workers)
