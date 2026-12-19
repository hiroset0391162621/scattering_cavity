"""クラックのモデルを包絡線（エンベロープ）の計算に組み込む方法（1 段階の方法）の検証．

    python3 -m validation.one_stage checks      # モンテカルロ計算そのものの検算（約 2 分．多数クラックの直接計算は使わない）
    python3 -m validation.one_stage compare     # 正しい長さ，密度，中身を入れたモデルと合成波形の比較（何も合わせ込まない）
    python3 -m validation.one_stage invert      # 合成波形から長さ，密度，中身を逆に求める（初回は表を作る．約 20 分）
    python3 -m validation.one_stage shares      # 震源が出す P波と S波の割合も未知数にして，同じことをする
    python3 -m validation.one_stage wider       # 探す密度の範囲を下へ広げても中身の区別が残るかを確かめる（初回は約 6 分）
    python3 -m validation.one_stage absorbing   # 吸収も未知数にして，同じことをする（吸収を与えた包絡線でも確かめる．約 12 分）
    python3 -m validation.one_stage region      # クラックのある領域の半径も未知数にして，同じことをする（初回は表を作る．表に約 20 分，当てはめに約 43 分）
    python3 -m validation.one_stage figure      # docs/figures/one_stage_*.png を書く

1 段階の方法では，クラックの長さ，密度，中身から理論（energy_transport）で散乱の強さと向きの分布を求め，
それをそのまま放射伝達のモンテカルロ計算（crackscatter.radiative）に入れて，エネルギー密度の時間変化を求める．
P波と S波の両方と，クラックのある領域の外へ逃げるエネルギーを含むので，P波を出す震源にも，領域の端の影響が
出る遅い時刻にも使える．合成波形は validation.envelope_data が多数クラックの直接計算で作ったものを使う．

checks は，そのモンテカルロ計算が正しく作られているかを，答えのわかっている場合で確かめる．
  isotropic : 波が 1 種類で等方散乱，無限に広い場合．Paasschens (1997) の式（crackscatter.envelope）と比べる
  balance   : クラックによる散乱を入れた，無限に広い場合．エネルギーの合計，P波と S波のつり合い（割合と，
              つり合うまでの時間），遅い時刻の広がり方（拡散係数）を，energy_transport の値と比べる
  absorb    : 中身の粘性による吸収がある，無限に広い場合．P波と S波のエネルギーの減り方を，変換と吸収の割合から
              決まる式と比べる
  leak      : クラックが円の中だけにある場合．中のエネルギーが減る速さを，拡散の式の最も遅い減り方と比べる
  stepwise  : P波と S波，クラックのある円，震源のまわりのクラックのない円をすべて入れた場合．短い時間刻みで
              1 歩ずつ進める別の作りの計算と比べる

compare は，合成波形に使ったのと同じ長さ，密度，中身をモデルに入れ，包絡線の比を，時刻の範囲と円ごとにまとめる．
エネルギーが進む速さを群速度にした場合（採用）と，位相速度にした場合の両方を出す．

invert は，中身を 3 通り（空，ガス，液体入り）仮定し，半長と密度の格子でモデルの表を作って（table．結果は
results/one_stage_table.npz に残る），3 つの帯域，4 つの距離の包絡線に合わせる．振幅は震源と帯域ごとに合わせる．
震源が出す P波と S波の割合，クラックのある領域の広がり，吸収がないことは，分かっているものとする．
--speed phase を付けると，位相速度の表（別のファイル）で同じことをする．

shares は，invert で分かっているものとした「震源が出すエネルギーのうち P波の割合」を未知数に加える．表は P波だけを
出した場合と S波だけを出した場合を別々に持っているので，計算し直さずに割合を変えられる．割合の扱いは 4 通り
（分かっている，± 0.2 の範囲で分かっている，分からない，分からず帯域ごとに違ってよい）を比べる．

absorbing は，吸収の強さ（1 ÷ 吸収の時間．P波と S波に共通で，帯域ごとに 1 つ）を未知数に加える．合成波形に吸収は
ないので，見かけの吸収が出ないかを見る．また，吸収のない包絡線と震源の波形に exp(-吸収の強さ × 時刻) を掛けると，
吸収のある媒質の包絡線と厳密に同じになることを使って，吸収を与えた包絡線から，与えた値が求まるかも確かめる．
吸収の強さは 9 つの候補で計算し，その間は補間する．P波の割合は，分かっている場合と分からない場合の両方を出す．
液体入りの包絡線に空やガスを仮定する場合は，wider と同じく，密度の範囲を下へ広げた場合も出す（3 プロセスで約 12 分）．

wider は，液体入りの合成波形に空やガスを仮定する場合について，表の密度の範囲（0.025–0.4）の下に 3 点を足して
（results/one_stage_table_low.npz），最もよく合う密度が範囲の下端になる場合の結果が変わるかを確かめる．
空の合成波形に液体入りを仮定する場合は，最もよく合う密度が上端になるので，上端に向かう残差の変わり方を出す
（吸収を未知数にした場合も出す）．

region は，クラックのある領域の半径を未知数に加える．粒を最も大きい半径の円の中で動かし，それぞれの半径での応答を
同じ粒から求めた表（region_table．results/one_stage_table_regions.npz）を使う．円の外に出た粒は戻らないので，ある
半径での応答は，粒がその半径を越えるまでにリングに残した分を足せば求まる．半径の候補（28.3 から 80 までの 6 通り）
ごとに absorbing と同じ当てはめをして，残差が最も小さい半径を選ぶ．合成波形の領域の半径は 40 である．

結果は results/one_stage_*.csv に書く．単位は，クラックの半長と母岩の S波速度を 1 とする．
"""
import argparse
import csv
import os
import warnings
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import convolve1d

import validation.envelope_data as data
from crackscatter import Dry, Family, Fluid, FluidFilled, KawaharaYamashita, Rock
from crackscatter.envelope import direct, scattered_mean
from crackscatter.meanwave import run_many
from crackscatter.radiative import energy_velocity, random_walk
from crackscatter.transport import EnergyTransport, ModeTransport, energy_transport
from validation import two_stage

RESULTS = Path(__file__).parent / 'results'
CHECKS = RESULTS / 'one_stage_checks.csv'
UNIT = Rock(3 ** 0.5, 1.0, 1.0)
LENGTH, DENSITY = 2.0, 0.1
CASES = {'dry': Dry(), 'liquid': KawaharaYamashita()}
EXTRAPOLATION = 0.82        # 拡散の式で，エネルギー密度が 0 になるとみなす位置（境界の外，輸送平均自由行程を単位として）


def theory(case, ka):
    """中身 case（CASES のキーまたは中身そのもの），S波の波数 × 半長 ka（配列可）での energy_transport の結果．"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return energy_transport(UNIT, Family(DENSITY, LENGTH, CASES.get(case, case)), np.atleast_1d(ka) / (2 * np.pi))


def tiling(reach, width):
    """原点から reach までをすき間なく覆うリング．戻り値は (半径, 面積, 半径の 2 乗の平均)．"""
    inner = np.arange(0, reach, width)
    outer = inner + width
    return (inner + outer) / 2, np.pi * (outer ** 2 - inner ** 2), (inner ** 2 + outer ** 2) / 2


def one_wave(velocity, mean_free_path, n_angles=48):
    """等方散乱で，P波と S波が互いに変わらない媒質．"""
    angle = 2 * np.pi * (np.arange(n_angles) + 0.5) / n_angles
    pattern = np.zeros((1, 2, 2, n_angles))
    pattern[0, 0, 0] = pattern[0, 1, 1] = 1 / (2 * np.pi * mean_free_path)
    same = lambda: ModeTransport(np.ones(1), np.array([velocity]), np.array([mean_free_path]),
                                 np.array([mean_free_path]), np.array([np.inf]), np.array([np.inf]))
    return EnergyTransport(same(), same(), np.array([velocity * mean_free_path / 2]), np.ones(1), angle, pattern)


def check_isotropic(n=400_000):
    """波が 1 種類で等方散乱．散乱波（直達波が通り過ぎたあとの和）と，時間について積分した全体を式と比べる．"""
    rows, velocity = [], 1.3
    radii, edges = np.array([1.0, 3.0, 6.0, 12.0]), np.arange(0, 30.0001, 0.25)
    span = np.diff(edges)
    for free, tau in ((2.0, np.inf), (2.0, 7.0), (20.0, np.inf)):
        result = random_walk(one_wave(velocity, free), radii, edges, p_share=0.0, n=n, seed=1, absorption_time=tau)
        case = f'平均自由行程 {free:g}，吸収の時定数 {tau:g}'
        for j, r in enumerate(radii):
            formula = scattered_mean(r, edges[:-1], edges[1:], velocity, free, tau)
            later = edges[:-1] > (r + result.ring_width) / velocity + span[0]
            first = direct(r, velocity, free, tau)
            rows.append(('isotropic', case, f'散乱波の和 r={r:g}', result.S[j, later].sum(), formula[later].sum()))
            rows.append(('isotropic', case, f'直達波 r={r:g}', ((result.S[j] - formula)[~later] * span[~later]).sum(),
                         first))
            rows.append(('isotropic', case, f'時間積分 r={r:g}', (result.S[j] * span).sum(),
                         first + (formula * span).sum()))
    return rows


def check_balance(n=100_000):
    """クラックによる散乱，無限に広い場合．P波だけ，S波だけを出したときのそれぞれについて調べる．"""
    rows = []
    for case in CASES:
        for ka in (1.0, 2.0, 4.0):
            medium = theory(case, ka)
            speed = np.array([medium.P.velocity[0], medium.S.velocity[0]])
            rate = speed[0] / medium.P.conversion_length[0] + speed[1] / medium.S.conversion_length[0]
            settled = 1 / (1 + medium.s_to_p_energy[0])                 # つり合ったときの P波の割合
            last = 96.0 * max(1.0, np.ceil(12 / rate / 96.0))           # つり合うまでの時間の 12 倍以上
            edges, width = np.linspace(0, last, 193), last / 96.0
            radii, area, square = tiling(speed.max() * last + width, width)
            fading = (np.exp(-rate * edges[:-1]) - np.exp(-rate * edges[1:])) / (rate * np.diff(edges))
            for source, share in (('P', 1.0), ('S', 0.0)):
                result = random_walk(medium, radii, edges, p_share=share, n=n, seed=3, ring_width=width)
                when, label = result.time, f'{case} ka={ka:g} {source}波を出す'
                energy, p_energy = (result.total * area[:, None]).sum(0), (result.P * area[:, None]).sum(0)
                spread = (result.total * (area * square)[:, None]).sum(0)
                early, late = when < 3 / rate, when > last / 2
                gap = np.abs(p_energy - settled)[early]
                rows.append(('balance', label, 'エネルギーの合計（1 から最も離れた値）',
                             energy[np.abs(energy - 1).argmax()], 1.0))
                rows.append(('balance', label, 'P波の割合（遅い時刻）', p_energy[late].mean(), settled))
                rows.append(('balance', label, 'つり合うまでの時間', -1 / np.polyfit(when[early], np.log(gap), 1, w=gap)[0],
                             1 / rate))
                rows.append(('balance', label, 'P波の割合の式からの差（早い時刻，最大）',
                             np.abs(p_energy - settled - (share - settled) * fading)[early].max(), 0.0))
                rows.append(('balance', label, '拡散係数', np.polyfit(when[late], spread[late], 1)[0] / 4,
                             medium.diffusivity[0]))
    return rows


def check_absorption(n=400_000):
    """中身に粘性があるクラック，無限に広い場合．P波と S波を半分ずつ出し，それぞれのエネルギーの減り方を見る．"""
    medium = theory(FluidFilled(Fluid(1.0, 1.0, 0.01), aperture=0.2), 2.0)
    speed = np.array([medium.P.velocity[0], medium.S.velocity[0]])
    absorb = speed / np.array([medium.P.absorption_length[0], medium.S.absorption_length[0]])
    convert = speed / np.array([medium.P.conversion_length[0], medium.S.conversion_length[0]])
    change = np.array([[-absorb[0] - convert[0], convert[1]], [convert[0], -absorb[1] - convert[1]]])
    edges = np.linspace(0, 40, 21)
    radii, area, _ = tiling(speed.max() * 40 + 2, 2.0)
    result = random_walk(medium, radii, edges, p_share=0.5, n=n, seed=9, ring_width=2.0)
    measured = np.array([(result.P * area[:, None]).sum(0), (result.S * area[:, None]).sum(0)])
    # d(E_P, E_S)/dt = change (E_P, E_S) の解を，時間の区間ごとに平均する
    rates, vectors = np.linalg.eig(change)
    grow = (np.exp(np.outer(edges[1:], rates)) - np.exp(np.outer(edges[:-1], rates))) / rates
    expected = (vectors @ (grow / np.diff(edges)[:, None] * np.linalg.solve(vectors, [0.5, 0.5])).T).real
    case = f'粘性のある中身 ka=2（吸収の距離 P {medium.P.absorption_length[0]:.0f}，S {medium.S.absorption_length[0]:.0f}）'
    rows = [('absorb', case, f'{wave}波のエネルギー（時刻 {when:g}）', measured[i, k], expected[i, k])
            for k, when in ((9, 19.0), (19, 39.0)) for i, wave in enumerate('PS')]
    return rows + [('absorb', case, '式からの差（最大）', np.abs(measured - expected).max(), 0.0)]


def check_leak(n=60_000):
    """クラックが円の中だけにある場合．つり合った割合で P波と S波を出し，中に残るエネルギーの減り方を見る．"""
    rows = []
    for case, radius in (('dry', 10.0), ('dry', 20.0), ('dry', 40.0), ('liquid', 40.0), ('liquid', 160.0)):
        medium = theory(case, 2.0)
        speed = np.array([medium.P.velocity[0], medium.S.velocity[0]])
        share = np.array([1.0, medium.s_to_p_energy[0]]) / (1 + medium.s_to_p_energy[0])
        transport = 2 * medium.diffusivity[0] / (share * speed).sum()   # エネルギーで平均した輸送平均自由行程
        expected = medium.diffusivity[0] * (2.405 / (radius + EXTRAPOLATION * transport)) ** 2
        edges = np.linspace(0, 5.5 / expected, 101)
        radii, area, _ = tiling(radius, radius / 40)
        result = random_walk(medium, radii, edges, None, radius, share[0], int(n * min(1.0, 80 / radius)), 5,
                             ring_width=radius / 40)
        inside = (result.total * area[:, None]).sum(0)
        late = (inside < 0.3) & (inside > 0.01)
        rows.append(('leak', f'{case} ka=2 半径 {radius:g}（輸送平均自由行程の {radius / transport:.1f} 倍）',
                     '中のエネルギーが減る速さ', -np.polyfit(result.time[late], np.log(inside[late]), 1)[0], expected))
    return rows


def stepwise(medium, radii, width, edges, region, clear, p_share, outside, n, seed, dt=0.01):
    """random_walk と同じ量を，飛ぶ距離を選ばずに，短い時間刻み dt で 1 歩ずつ進めて求める（周波数は 1 つ）．

    1 歩ごとに，クラックのあるところにいる粒を 進む距離 ÷ 平均自由行程 の割合で散乱させる．戻り値の形は
    (波, リング, 時間の区間)．
    """
    rng = np.random.default_rng(seed)
    n_angles, step = len(medium.angle), medium.angle[1] - medium.angle[0]
    speed, outside = np.array([medium.P.velocity[0], medium.S.velocity[0]]), np.asarray(outside)
    chance = medium.pattern[0].reshape(2, -1) * step
    rate = chance.sum(1)
    cumulative = np.cumsum(chance / rate[:, None], axis=1)
    mode = (np.arange(n) >= round(n * p_share)).astype(int)
    heading = rng.uniform(0, 2 * np.pi, n)
    # 直達波の粒がそろってリングの縁を越えないように，最初の 1 歩だけ長さをばらつかせる（時刻のずれは dt 以下）
    first = rng.random(n) * (outside if clear > 0 else speed)[mode] * dt
    x, z = first * np.sin(heading), first * np.cos(heading)
    tally = np.zeros((2, len(radii), len(edges) - 1))
    for k in range(int(round(edges[-1] / dt))):
        r = np.hypot(x, z)
        cracked = (r >= clear) & (r < region)
        v = np.where(cracked, speed[mode], outside[mode])
        x += v * dt / 2 * np.sin(heading)
        z += v * dt / 2 * np.cos(heading)
        r = np.hypot(x, z)                                              # 1 歩の中ほどでの位置
        interval = np.searchsorted(edges, (k + 0.5) * dt, side='right') - 1
        for j, centre in enumerate(radii):
            tally[:, j, interval] += np.bincount(mode[np.abs(r - centre) < width / 2], minlength=2) * dt / n
        x += v * dt / 2 * np.sin(heading)
        z += v * dt / 2 * np.cos(heading)
        hit = np.flatnonzero(cracked & (rng.random(n) < -np.expm1(-rate[mode] * v * dt)))
        u, pick = rng.random(len(hit)), np.empty(len(hit), int)
        for m in (0, 1):
            pick[mode[hit] == m] = np.searchsorted(cumulative[m], u[mode[hit] == m])
        pick = np.minimum(pick, 2 * n_angles - 1)
        heading[hit] += medium.angle[pick % n_angles] + rng.uniform(-step / 2, step / 2, len(hit))
        mode[hit] = pick // n_angles
    area = np.pi * ((radii + width / 2) ** 2 - np.maximum(radii - width / 2, 0) ** 2)
    return tally / area[:, None] / np.diff(edges)


def check_stepwise(n=50_000):
    """すべてを入れた場合を，別の作りの計算（粒は 2 × n 個）と比べる．時間について足したエネルギーの比を見る．"""
    rows = []
    radii, width, edges = np.array([1.0, 3.0, 6.0, 9.0, 13.0]), 1.0, np.linspace(0, 30, 16)
    region, clear, share, outside = 10.0, 1.5, 0.4, (UNIT.vp, UNIT.vs)
    for case in CASES:
        medium = theory(case, 2.0)
        slow = np.mean([stepwise(medium, radii, width, edges, region, clear, share, outside, n, seed)
                        for seed in (1, 2)], 0)
        fast = random_walk(medium, radii, edges, None, region, share, 400_000, 11, clear_radius=clear,
                           ring_width=width, outside_velocity=outside)
        for i, (wave, values) in enumerate((('P', fast.P), ('S', fast.S))):
            for j, r in enumerate(radii):
                keep = values[j] > 0.02 * values[j].max()
                rows.append(('stepwise', f'{case} ka=2 円の半径 {region:g}，クラックのない円 {clear:g}',
                             f'{wave}波のエネルギーの和 r={r:g}', values[j, keep].sum(), slow[i, j, keep].sum()))
    return rows


def checks():
    rows = []
    for check in (check_isotropic, check_balance, check_absorption, check_leak, check_stepwise):
        rows += check()
        print(f'{rows[-1][0]} 終了', flush=True)
    CHECKS.parent.mkdir(exist_ok=True)
    with open(CHECKS, 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['check', 'case', 'quantity', 'model', 'reference', 'ratio'])
        writer.writerows([*row[:3], f'{row[3]:.6g}', f'{row[4]:.6g}', f'{row[3] / row[4]:.4f}' if row[4] else '']
                         for row in rows)
    print('モンテカルロ計算（model）と，式または別の計算（reference）')
    for check, case, quantity, model, reference in rows:
        ratio = f'比 {model / reference:.4f}' if reference else ''
        print(f'{check:9s} {case}：{quantity}  {model:.5g}  {reference:.5g}  {ratio}')
    for check in ('isotropic', 'balance', 'absorb', 'leak', 'stepwise'):
        ratio = np.array([row[3] / row[4] for row in rows if row[0] == check and row[4]])
        print(f'{check:9s} 比の範囲 {ratio.min():.4f}–{ratio.max():.4f}（{len(ratio)} 通り）')


COMPARE = RESULTS / 'one_stage_compare.csv'
INVERT = RESULTS / 'one_stage_invert.csv'
TABLE = RESULTS / 'one_stage_table.npz'
WIDTH = 0.8                 # モデルのリングの幅．観測点は円周上にあるので狭いほどよいが，狭めると乱数による誤差が増える
RADII = np.array(list(data.RINGS))
PARTS = {'conventional': '従来の当てはめと同じ範囲', 'to_end': '同じ始まりから時間軸の終わりまで',
         'whole': 'P波の到着から終わりまで', 'p_wave': 'P波の到着から S波の到着まで', 's_wave': 'S波の到着の前後',
         'coda': 'S波が通り過ぎてから時刻 56 まで', 'late': '時刻 56 から終わりまで'}
MAIN = ('conventional', 'to_end', 'whole')
# 逆に求めるときに仮定する中身．ガスは，大きさによらず同じ形になるように，開口を長さに比例させる（C = 1）
FILLINGS = {'dry': Dry(), 'gas': FluidFilled(Fluid(1.0, 1e-3), aspect=1.0, flow=False), 'liquid': KawaharaYamashita()}
HALVES, DENSITIES = np.geomspace(0.5, 2.0, 11), np.geomspace(0.025, 0.4, 11)       # 表を作る半長と密度
REFINE = 6                  # 表の格子の間を，この数に分けて補間する
TABLE_PARTICLES = 60_000
SHARES = RESULTS / 'one_stage_shares.csv'
LOW = RESULTS / 'one_stage_table_low.npz'
WIDER = RESULTS / 'one_stage_wider.csv'
SHARE_GRID = np.round(np.arange(0.0, 1.0001, 0.025), 3)     # 震源が出すエネルギーのうち P波の割合の候補
SHARE_REACH = 0.2           # 割合が「およそ分かっている」とするときの幅（正しい値からの差）
TREATMENTS = {'known': '分かっている', 'near': f'± {SHARE_REACH:g} の範囲で分かっている', 'free': '分からない',
              'free_band': '分からない（帯域ごとに別の値）'}
ABSORBING = RESULTS / 'one_stage_absorbing.csv'
RATES = np.r_[np.arange(7) * 0.02, 0.16, 0.24]              # 吸収の強さ（1 ÷ 吸収の時間）の候補．候補の間は補間する
GIVEN = 0.3                 # 吸収を与える場合の 吸収 ÷ 散乱（two_stage.absorption と同じ決め方）
REGION_TABLE = RESULTS / 'one_stage_table_regions.npz'
REGION = RESULTS / 'one_stage_region.csv'
REGIONS = data.RADIUS * 2.0 ** (np.arange(-2, 5) / 4)       # クラックのある領域の半径の候補（28.3 から 80 まで，7 通り）
FITTED = (0, 1, 2, 3, 4, 6)     # 当てはめに使う候補の番号．56.6 より大きい半径では包絡線がほとんど変わらないので，67.3 は省く
COMBINATIONS = {'couple': ('couple',), 'explosion': ('explosion',), 'explosion+couple': ('explosion', 'couple'),
                'force': ('force',)}


def band_omega(d, n=5):
    """帯域の中で，出したエネルギーを n 等分したそれぞれの中央にあたる角周波数．"""
    return np.interp((np.arange(n) + 0.5) / n, np.cumsum(d['spectrum']), d['omega'])


def time_grid(d):
    """モデルを計算する時刻と，時刻 0 を含む刻みの番号．

    d['time'] を，震源の波形の裾の長さだけ後ろへ延ばす．延ばさないと，たたみ込んだあとの終わりの部分が小さくなる．
    """
    extra = int(np.ceil(d['lag'][-1] / data.STEP)) + 1
    grid = d['time'][0] + data.STEP * np.arange(len(d['time']) + extra)
    return grid, int(np.searchsorted(grid, -data.STEP / 2))


def response(filling, half, density, omega, grid, first, n, seed, speed='group', radius=None):
    """瞬間的な震源への応答．形は (出した波, 円, 時刻) で，P波だけを出した場合と S波だけを出した場合．

    クラックは半径 radius（省くと合成波形と同じ RADIUS）の円の中（震源から CLEAR 以内を除く）にあるとし，
    そのほかでは母岩の速度で進むとする．radius に半径の並びを与えると，同じ粒からそれぞれの半径での応答を求め，
    形が (半径, 出した波, 円, 時刻) の配列を返す．
    値は，幅 WIDTH のリングと，grid のそれぞれの時刻を中心とする刻みについての平均．speed が 'group' なら
    エネルギーは群速度（crackscatter.radiative.energy_velocity）で，'phase' なら平均的な波の位相速度で進む．
    """
    family, freq = Family(density, 2 * half, filling), np.atleast_1d(omega) / (2 * np.pi)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        medium = energy_transport(data.UNIT, family, freq)
        velocity = energy_velocity(data.UNIT, family, freq) if speed == 'group' else None
    edges = np.r_[grid[first:] - data.STEP / 2, grid[-1] + data.STEP / 2]
    region = data.RADIUS if radius is None else radius
    several = np.ndim(region) > 0
    out = np.zeros((len(region) if several else 1, 2, len(RADII), len(grid)))
    for i, share in enumerate((1.0, 0.0)):
        walk = random_walk(medium, RADII, edges, None, region, share, n, seed + i, clear_radius=data.CLEAR,
                           ring_width=WIDTH, velocity=velocity, outside_velocity=(data.UNIT.vp, data.UNIT.vs))
        for k, one in enumerate(walk if several else [walk]):
            out[k, i, :, first:] = one.total
    return out if several else out[0]


def modelled(d, impulse):
    """応答に震源の波形をたたみ込み，P波と S波を出した割合で足す．

    impulse の形は (..., 出した波, 円, 時刻)．戻り値は (..., 円, d['time'] の時刻)．
    """
    total = 0.0
    for i, kind in enumerate('PS'):
        share = d['p_share'] if kind == 'P' else 1 - d['p_share']
        if share > 0:
            pulse = two_stage.centred_pulse(d, kind) * data.STEP
            total = total + share * convolve1d(impulse[..., i, :, :], pulse, axis=-1, mode='constant')
    return total[..., :len(d['time'])]


def main_pulse(d):
    """従来の当てはめに渡すための辞書．S波を出さない震源では，S波の波形の欄に P波の波形を入れる．"""
    return {**d, 'pulse_S': d['pulse_P']} if d['p_share'] == 1 else d


def parts(d, slow):
    """比較に使う (円, 時刻) の範囲．slow は，クラックのある媒質での S波の速度（理論の位相速度）．

    conventional は validation.two_stage.window と同じ（S波の到着の，震源の波形の半値幅の半分だけ前から，時刻 56 まで）．
    P波の到着は母岩の速度で決める．
    """
    t, length = d['time'][None, :], two_stage.duration(main_pulse(d))
    first, second = (RADII / data.UNIT.vp)[:, None] - 0.5 * length, (RADII / slow)[:, None] - 0.5 * length
    passed, last = (RADII / slow)[:, None] + 1.5 * length, two_stage.LATEST
    return {'conventional': (t > second) & (t < last), 'to_end': t > second, 'whole': t > first,
            'p_wave': (t > first) & (t <= second), 's_wave': (t > second) & (t <= passed),
            'coda': (t > passed) & (t < last), 'late': t >= np.maximum(last, second)}


def _forward(task):
    """正しい長さ，密度，中身でのモデル．戻り値は (円, 時刻)．"""
    case, band, source, speed, n = task
    d = data.observed(case, band, source)
    grid, first = time_grid(d)
    impulse = response(data.CASES[case], data.LENGTH / 2, d['density'], band_omega(d, 7), grid, first, n, 1, speed)
    return modelled(d, impulse)


def compare(workers=3, n=200_000):
    """何も合わせ込まないモデルと合成波形の比．自然対数で表し，正なら合成波形の方が大きい．

    speed          : エネルギーが進む速さの取り方．group（群速度，採用した方）と phase（平均的な波の位相速度）
    offset_actual, rms_actual : 震源が実際に出したエネルギーで割った合成波形（それが分かる配置だけ）との比の，
                     平均と 2 乗平均の平方根．何も合わせ込まない比較
    offset, rms    : クラックのない岩石の中で出すエネルギーで割った合成波形（全部の配置）での同じ量
    free           : 震源と帯域ごとに振幅を 1 つ合わせたあとの 2 乗平均の平方根（全部の配置）．はじめの 3 つの範囲では
                     その範囲で，残りの範囲では「P波の到着から終わりまで」で振幅を決める
    noise          : 合成波形の標準誤差 ÷ 値（配置によるばらつき）の 2 乗平均の平方根
    fitted         : 従来の当てはめ（平均自由行程，吸収，振幅を合わせる）の残差
    ring_*         : 円ごとの比の平均（全部の配置）
    """
    tasks = [(case, band, source, speed, n) for speed in ('group', 'phase') for case in data.CASES
             for band in data.BANDS for source in data.SOURCES]
    models = run_many(_forward, tasks, workers)
    rows = []
    for (case, band, source, speed, _), model in zip(tasks, models):
        d = data.observed(case, band, source)
        try:
            known = data.observed(case, band, source, actual=True)
        except FileNotFoundError:
            known = None
        slow = two_stage.theory(case, d)['velocity_S']
        ranges = parts(d, slow)
        with np.errstate(divide='ignore', invalid='ignore'):
            gap, noise = np.log(d['energy'] / model), d['error'] / d['energy']
            sure = np.log(known['energy'] / model) if known else np.full_like(gap, np.nan)
        simple = two_stage.fit(two_stage.transfer_model, main_pulse(d), d['energy'], slow, (2.0, 6.0, 20.0))
        for name, use in ranges.items():
            if not use.any():
                continue
            shift = gap[use if name in MAIN else ranges['whole']].mean()
            rows.append(dict(speed=speed, case=case, band=band, source=source, part=name, samples=int(use.sum()),
                             seeds_actual=known['seeds'] if known else 0, offset_actual=sure[use].mean(),
                             rms_actual=np.sqrt(np.mean(sure[use] ** 2)), seeds=d['seeds'], offset=gap[use].mean(),
                             rms=np.sqrt(np.mean(gap[use] ** 2)), free=np.sqrt(np.mean((gap[use] - shift) ** 2)),
                             noise=np.sqrt(np.mean(noise[use] ** 2)),
                             fitted=simple[3] if name == 'conventional' else np.nan,
                             **{f'ring_{r:g}': gap[i, use[i]].mean() if use[i].any() else np.nan
                                for i, r in enumerate(RADII)}))
    RESULTS.mkdir(exist_ok=True)
    with open(COMPARE, 'w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in row.items()} for row in rows)
    show_comparison(rows)
    return rows


def show_comparison(rows):
    number = lambda v: f'{v:+5.2f}' if np.isfinite(v) else '     '
    print('合成波形 ÷ モデルの対数．モデルには正しい長さ，密度，中身を入れ，何も合わせ込まない．エネルギーは群速度で進むとする．')
    print('各行：[実際に出したエネルギーで割った波形] 平均，2 乗平均の平方根 | [全部の配置] 平均，2 乗平均の平方根，')
    print('      振幅を 1 つ合わせたあとの同じ量，配置によるばらつき，従来の当てはめの残差 | 円ごとの平均（距離 6，12，18，24）')
    for row in rows:
        if row['speed'] != 'group':
            continue
        if row['part'] == 'conventional':
            print(f"{row['case']:6s} {row['band']:6s} {row['source']:9s} 配置 {row['seeds']}（実際のエネルギーが分かるもの "
                  f"{row['seeds_actual']}）")
        fitted = f"{row['fitted']:5.2f}" if np.isfinite(row['fitted']) else '     '
        rings = ' '.join(f"{row[f'ring_{r:g}']:+5.2f}" for r in RADII)
        print(f"    {PARTS[row['part']]:22s} {number(row['offset_actual'])} {number(abs(row['rms_actual']))[1:]} |"
              f" {row['offset']:+5.2f} {row['rms']:5.2f} {row['free']:5.2f} {row['noise']:5.2f} {fitted} | {rings}")
    print('まとめ（18 通りの最小–最大と中央値）')
    for speed, label in (('group', '群速度'), ('phase', '位相速度')):
        for name in PARTS:
            chosen = [row for row in rows if row['part'] == name and row['speed'] == speed]
            text = []
            for title, key in (('何も合わせない（実際のエネルギー）', 'rms_actual'), ('同（クラックなしのエネルギー）', 'rms'),
                               ('振幅を合わせる', 'free'), ('配置のばらつき', 'noise'), ('従来の当てはめ', 'fitted')):
                values = np.array([row[key] for row in chosen])
                if np.isfinite(values).any():
                    text.append(f'{title} {np.nanmin(values):.2f}–{np.nanmax(values):.2f}（{np.nanmedian(values):.2f}）')
            print(f'  {label} {PARTS[name]}：' + '，'.join(text))


def band_setup(band):
    """帯域ごとの (代表の角周波数, モデルの時刻, 時刻 0 を含む刻みの番号)．表はこの値で作る．"""
    d = data.observed(next(iter(data.CASES)), band, two_stage.SOURCE)
    return (band_omega(d), *time_grid(d))


def _table_point(task):
    name, half, density, omega, grid, first, speed, *rest = task
    return response(FILLINGS[name], half, density, omega, grid, first, TABLE_PARTICLES, 1, speed, *rest).astype(np.float32)


def table(workers=3, speed='group'):
    """中身，半長，密度の格子での応答の表．なければ作り，results/one_stage_table.npz に残す（3 プロセスで約 20 分）．

    キー '中身_帯域' の配列の形は (半長, 密度, 出した波, 円, 時刻)．途中で止めても，できた分は残る．
    speed を 'phase' にすると，エネルギーが位相速度で進むとした表を別のファイルに作る（速さの取り方の影響を見るため）．
    """
    path = TABLE if speed == 'group' else TABLE.with_name(f'one_stage_table_{speed}.npz')
    saved = dict(np.load(path)) if path.exists() else {}
    if saved and not (np.array_equal(saved['halves'], HALVES) and np.array_equal(saved['densities'], DENSITIES)):
        saved = {}
    for name in ('dry', 'liquid', 'gas'):
        for band in data.BANDS:
            if f'{name}_{band}' in saved:
                continue
            omega, grid, first = band_setup(band)
            tasks = [(name, half, density, omega, grid, first, speed) for half in HALVES for density in DENSITIES]
            results = np.array(run_many(_table_point, tasks, workers))
            saved[f'{name}_{band}'] = results.reshape(len(HALVES), len(DENSITIES), *results.shape[1:])
            saved.update({'halves': HALVES, 'densities': DENSITIES, f'omega_{band}': omega, f'grid_{band}': grid})
            RESULTS.mkdir(exist_ok=True)
            np.savez(path, **saved)
            print(f'表（{speed}）：{name} {band} 終了', flush=True)
    return saved


def finer(values):
    """格子の間を REFINE 個に分けた値（対数で等間隔）．"""
    return np.geomspace(values[0], values[-1], (len(values) - 1) * REFINE + 1)


def fit_window(d, length):
    """逆に求めるときに使う (円, 時刻) の範囲．母岩の速度での P波の到着の，震源の波形の半値幅の半分だけ前から終わりまで．"""
    return d['time'][None, :] > (RADII / data.UNIT.vp)[:, None] - 0.5 * length


class Candidates:
    """表から作った，半長と密度の細かい格子でのモデル（1 つの中身，帯域，震源）．範囲 use の中の値の対数を持つ．"""

    def __init__(self, saved, name, d, use):
        model = modelled(d, saved[f'{name}_{d["band"]}'].astype(float))[..., use]       # (半長, 密度, 範囲の中の点)
        value = np.log(np.maximum(model, 1e-12))
        for axis, grid in enumerate((HALVES, DENSITIES)):
            value = PchipInterpolator(np.log(grid), value, axis=axis)(np.log(finer(grid)))
        self.value, self.use = value, use

    def misfit(self, energy):
        """振幅を 1 つ合わせたあとの，対数の差の 2 乗平均．形は (半長, 密度)．"""
        gap = np.log(energy[self.use]) - self.value
        return gap.var(-1)


def observations(case):
    """{(帯域, 震源): (全部の配置の平均, 配置ごとの並び)}．辞書には帯域の名前を加えておく．"""
    out = {}
    for band in data.BANDS:
        for source in data.SOURCES:
            together, each = two_stage.per_seed(case, band, source)
            out[band, source] = ({**together, 'band': band}, [{**d, 'band': band} for d in each])
    return out


def misfits(saved, case):
    """合成波形 case に対する，対数の差の 2 乗平均の平方根（振幅は震源と帯域ごとに合わせる）．

    戻り値は {(震源の組, 仮定した中身): 配列 (1 + 配置の数, 半長, 密度)}．先頭が全部の配置の平均の波形に対する値．
    """
    seen = observations(case)
    squares = {}
    for band in data.BANDS:
        length = two_stage.duration(seen[band, two_stage.SOURCE][0])
        for source in data.SOURCES:
            together, each = seen[band, source]
            use = fit_window(together, length)
            for name in FILLINGS:
                model = Candidates(saved, name, together, use)
                squares[band, source, name] = np.array([model.misfit(d['energy']) for d in [together, *each]])
    return {(label, name): np.sqrt(np.mean([squares[band, source, name] for band in data.BANDS for source in sources], 0))
            for label, sources in COMBINATIONS.items() for name in FILLINGS}


def best(grid):
    """格子 (半長, 密度) の上で最小になる (半長, 密度, 値, 端にあるか)．"""
    i, j = np.unravel_index(grid.argmin(), grid.shape)
    halves, densities = finer(HALVES), finer(DENSITIES)
    edge = i in (0, len(halves) - 1) or j in (0, len(densities) - 1)
    return halves[i], densities[j], grid[i, j], edge


def invert(workers=3, speed='group'):
    """合成波形から，クラックの半長，密度，中身を逆に求める．結果を results/one_stage_invert.csv に書く．

    speed を 'phase' にすると，位相速度の表を使い，results/one_stage_invert_phase.csv に書く．
    """
    saved = table(workers, speed)
    rows = []
    for case in data.CASES:
        found = misfits(saved, case)
        for (label, name), grids in found.items():
            for k, grid in enumerate(grids):
                half, density, value, edge = best(grid)
                rows.append(dict(case=case, sources=label, assumed=name, layout='all' if k == 0 else str(k),
                                 half=half, density=density, misfit=value, edge=int(edge)))
    with open(INVERT if speed == 'group' else INVERT.with_name(f'one_stage_invert_{speed}.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in row.items()} for row in rows)
    show_inversion(rows)
    return rows


def show_inversion(rows):
    print('半長と密度を逆に求めた結果．正しい値は 半長 1，密度 0.1．残差は対数の差の 2 乗平均の平方根（振幅は震源と帯域ごとに合わせる）．')
    print('「配置ごと」は，配置を 1 つずつ別々に当てはめたときの平均 ± 標準偏差（最小–最大）．* は探した範囲の端．')
    for case in data.CASES:
        for label in COMBINATIONS:
            chosen = [row for row in rows if (row['case'], row['sources']) == (case, label)]
            each = {name: [row for row in chosen if row['assumed'] == name and row['layout'] != 'all'] for name in FILLINGS}
            count = len(each[case])
            wins = {name: 0 for name in FILLINGS}
            for k in range(count):
                wins[min(FILLINGS, key=lambda name: each[name][k]['misfit'])] += 1
            print(f'{case}，震源 {label}（配置 {count}）')
            for name in FILLINGS:
                whole = next(row for row in chosen if row['assumed'] == name and row['layout'] == 'all')
                half, density, value = (np.array([row[key] for row in each[name]]) for key in ('half', 'density', 'misfit'))
                extra = value - np.array([row['misfit'] for row in each[case]])
                mark = '*' if whole['edge'] or any(row['edge'] for row in each[name]) else ' '
                compare = '' if name == case else (f'，正しい中身との残差の差 {extra.mean():+.3f} ± '
                                                   f'{extra.std(ddof=1) / np.sqrt(count):.3f}')
                print(f"  仮定 {name:6s}{mark} 平均の波形：半長 {whole['half']:.2f} 密度 {whole['density']:.3f} 残差 {whole['misfit']:.3f}"
                      f' | 配置ごと：半長 {half.mean():.2f} ± {half.std(ddof=1):.2f}（{half.min():.2f}–{half.max():.2f}），'
                      f'密度 {density.mean():.3f} ± {density.std(ddof=1):.3f}（{density.min():.3f}–{density.max():.3f}），'
                      f'残差 {value.mean():.3f}，最もよく合った配置 {wins[name]}/{count}{compare}')


def _fine_logs(part, together, use, coarse=None, floor=1e-12):
    """P波だけを出した場合と S波だけを出した場合の，モデルの対数．半長と密度の細かい格子へ補間する．

    part は表の 1 つ（半長, 密度, 出した波, 円, 時刻）．戻り値は 2 つの配列で，形は (半長, 密度, 範囲 use の中の点)．
    floor より小さい値は floor に置き換える（0 の対数を避けるため．点ごとの配列でもよい）．
    """
    fine = []
    for share in (1.0, 0.0):
        value = np.log(np.maximum(modelled({**together, 'p_share': share}, part)[..., use], floor))
        for axis, grid in enumerate((HALVES, DENSITIES if coarse is None else coarse)):
            value = PchipInterpolator(np.log(grid), value, axis=axis)(np.log(finer(grid)))
        fine.append(value)
    return fine


def _centred_logs(together, each, use):
    """包絡線の対数から，範囲 use の中の平均を引いたもの．形は (1 + 配置の数, 点)．先頭は全部の配置の平均の波形．"""
    seen = np.log(np.array([d['energy'][use] for d in [together, *each]]))
    return seen - seen.mean(-1, keepdims=True)


def _mixed(fine, plain, share, out=None, scratch=None):
    """P波の割合が share のときのモデルの対数から，範囲の中の平均を引いたもの．fine は _fine_logs の値，plain はその指数．

    out と scratch に同じ形の配列を渡すと，新しい配列を作らずに out に書く（値は変わらない）．
    """
    if share in (0.0, 1.0):
        value = fine[0] if share == 1.0 else fine[1]
        return np.subtract(value, value.mean(-1, keepdims=True), out=out)
    if out is None:
        value = np.log(share * plain[0] + (1 - share) * plain[1])
        return value - value.mean(-1, keepdims=True)
    np.multiply(plain[0], share, out=out)
    out += np.multiply(plain[1], 1 - share, out=scratch)
    np.log(out, out=out)
    out -= out.mean(-1, keepdims=True)
    return out


def _square_gaps(fine, seen, portions):
    """P波の割合の候補ごとの，対数の差の 2 乗平均（振幅を 1 つ合わせたあと）．形は (割合, 1 + 配置の数, 半長, 密度)．"""
    spread, plain = np.mean(seen ** 2, -1)[:, None, None], [np.exp(value) for value in fine]
    out = np.empty((len(portions), len(seen), *fine[0].shape[:2]), np.float32)
    for k, share in enumerate(portions):
        value = _mixed(fine, plain, share)
        out[k] = spread + np.mean(value ** 2, -1)[None] - 2 * np.einsum('ijw,kw->kij', value, seen) / value.shape[-1]
    return out


def _share_unit(task):
    """1 つの中身，帯域，震源について，P波の割合の候補ごとの，対数の差の 2 乗平均（振幅を 1 つ合わせたあと）．

    戻り値の形は (割合, 1 + 配置の数, 半長, 密度)．先頭の配置は，全部の配置の平均の波形．P波だけを出した場合と
    S波だけを出した場合のモデルを別々に細かい格子へ補間し，割合に応じて足し合わせる．task の 5 番目に密度の格子を
    渡すと，DENSITIES の代わりにそれを使う（wider が使う）．
    """
    part, together, each, length, *rest = task
    use = fit_window(together, length)
    return _square_gaps(_fine_logs(part.astype(float), together, use, rest[0] if rest else None),
                        _centred_logs(together, each, use), SHARE_GRID)


def _allowed(source, treatment):
    """扱い treatment のときに，震源 source の P波の割合として試す候補の番号．"""
    truth = data.P_SHARE[source]
    if treatment == 'known':
        return np.flatnonzero(np.isclose(SHARE_GRID, truth))
    if treatment == 'near':
        return np.flatnonzero(np.abs(SHARE_GRID - truth) <= SHARE_REACH + 1e-9)
    return np.arange(len(SHARE_GRID))


def shares(workers=3, speed='group'):
    """震源が出す P波と S波の割合も未知数にして，クラックの半長，密度，中身を求める．results/one_stage_shares.csv に書く．

    割合の扱い（TREATMENTS）ごとに，割合について最小にした残差を，半長と密度の格子の上で比べる．'free_band' のほかは，
    1 つの震源の割合は 3 つの帯域に共通とする．
    """
    saved = table(workers, speed)
    halves, densities = finer(HALVES), finer(DENSITIES)
    rows = []
    for case in data.CASES:
        seen = observations(case)
        keys = [(band, source, name) for band in data.BANDS for source in data.SOURCES for name in FILLINGS]
        length = {band: two_stage.duration(seen[band, two_stage.SOURCE][0]) for band in data.BANDS}
        squares = dict(zip(keys, run_many(_share_unit, [(saved[f'{name}_{band}'], *seen[band, source], length[band])
                                                        for band, source, name in keys], workers)))
        for (label, sources), name, treatment in ((c, n, t) for c in COMBINATIONS.items() for n in FILLINGS for t in TREATMENTS):
            total, chosen = 0.0, {}
            for source in sources:
                allowed = _allowed(source, treatment)
                if treatment == 'free_band':
                    for band in data.BANDS:
                        part = squares[band, source, name][allowed]
                        total = total + part.min(0) / len(data.BANDS)
                        chosen[f'share_{source}_{band}'] = allowed[part.argmin(0)]
                else:
                    part = np.mean([squares[band, source, name][allowed] for band in data.BANDS], 0)
                    total = total + part.min(0)
                    chosen[f'share_{source}'] = allowed[part.argmin(0)]
            grids = np.sqrt(total / len(sources))
            for k, grid in enumerate(grids):
                i, j = np.unravel_index(grid.argmin(), grid.shape)
                edge = i in (0, len(halves) - 1) or j in (0, len(densities) - 1)
                rows.append(dict(case=case, sources=label, assumed=name, treatment=treatment,
                                 layout='all' if k == 0 else str(k), half=halves[i], density=densities[j],
                                 misfit=float(grid[i, j]), edge=int(edge),
                                 **{key: float(SHARE_GRID[index[k, i, j]]) for key, index in chosen.items()}))
    columns = list(rows[0])[:9] + [f'share_{source}' for source in data.SOURCES] + [
        f'share_{source}_{band}' for source in data.SOURCES for band in data.BANDS]
    with open(SHARES if speed == 'group' else SHARES.with_name(f'one_stage_shares_{speed}.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, columns, restval='', lineterminator='\n')
        writer.writeheader()
        writer.writerows({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in row.items()} for row in rows)
    show_shares(rows)
    return rows


def show_shares(rows):
    print('震源が出す P波の割合も未知数にした結果．正しい値は 半長 1，密度 0.1，割合は 爆発 1，断層型 0.1，力 0.25．')
    print('各行：平均の波形に最もよく合う値 | 配置を 1 つずつ使ったときの平均 ± 標準偏差．* は探した範囲の端．')
    for case in data.CASES:
        for label, sources in COMBINATIONS.items():
            print(f'{case}，震源 {label}')
            for treatment, title in TREATMENTS.items():
                chosen = [row for row in rows if (row['case'], row['sources'], row['treatment']) == (case, label, treatment)]
                each = {name: [row for row in chosen if row['assumed'] == name and row['layout'] != 'all'] for name in FILLINGS}
                count = len(each[case])
                wins = {name: sum(min(FILLINGS, key=lambda other: each[other][k]['misfit']) == name for k in range(count))
                        for name in FILLINGS}
                print(f'  割合：{title}')
                for name in FILLINGS:
                    whole = next(row for row in chosen if row['assumed'] == name and row['layout'] == 'all')
                    half, density, value = (np.array([row[key] for row in each[name]]) for key in ('half', 'density', 'misfit'))
                    extra = value - np.array([row['misfit'] for row in each[case]])
                    mark = '*' if whole['edge'] or any(row['edge'] for row in each[name]) else ' '
                    found = []
                    for key in whole:
                        if key.startswith('share_'):
                            values = np.array([row[key] for row in each[name]])
                            found.append(f"{key[6:]} {whole[key]:.2f}（{values.mean():.2f} ± {values.std(ddof=1):.2f}）")
                    compare = '' if name == case else f'，正しい中身との差 {extra.mean():+.3f} ± {extra.std(ddof=1) / np.sqrt(count):.3f}'
                    print(f"    仮定 {name:6s}{mark} 半長 {whole['half']:.2f}（{half.mean():.2f} ± {half.std(ddof=1):.2f}），"
                          f"密度 {whole['density']:.3f}（{density.mean():.3f} ± {density.std(ddof=1):.3f}），"
                          f"残差 {whole['misfit']:.3f}（{value.mean():.3f}），最もよく合った配置 {wins[name]}/{count}{compare}"
                          f" | 割合：{'，'.join(found)}")


def low_table(workers=3):
    """密度の範囲を，同じ比で下へ 3 点（0.011 まで）広げた分の表（空とガス）．戻り値は (足した密度, 表)．

    なければ作り，results/one_stage_table_low.npz に残す（3 プロセスで約 6 分）．キーと配列の形は table と同じ．
    """
    lower = DENSITIES[0] / (DENSITIES[1] / DENSITIES[0]) ** np.array([3, 2, 1])
    more = dict(np.load(LOW)) if LOW.exists() else {}
    if more and not (np.array_equal(more['halves'], HALVES) and np.allclose(more['densities'], lower)):
        more = {}
    for name in ('dry', 'gas'):
        for band in data.BANDS:
            if f'{name}_{band}' in more:
                continue
            omega, grid, first = band_setup(band)
            results = np.array(run_many(_table_point, [(name, half, density, omega, grid, first, 'group')
                                                       for half in HALVES for density in lower], workers))
            more[f'{name}_{band}'] = results.reshape(len(HALVES), len(lower), *results.shape[1:])
            more.update(halves=HALVES, densities=lower)
            np.savez(LOW, **more)
            print(f'下へ広げた表：{name} {band} 終了', flush=True)
    return lower, more


def region_table(workers=3):
    """クラックのある領域の半径の候補 REGIONS ごとの応答の表．なければ作り，results/one_stage_table_regions.npz に残す
    （3 プロセスで約 20 分）．

    キー '中身_帯域' の配列の形は (半長, 密度, 領域の半径, 出した波, 円, 時刻)．密度の格子は 'densities_中身' にあり，
    空とガスでは low_table と同じく下へ 3 点広げてある．表を作ったときの代表の角周波数は 'omega_中身_帯域' に残す．
    粒は最も大きい半径の円の中で動かし，それぞれの半径での応答を同じ粒から求める（crackscatter.radiative.random_walk）
    ので，半径による違いには乱数のばらつきがほとんど入らない．table とは乱数の使われ方が違うので，半径 RADIUS での
    値は，table の値と乱数による誤差の範囲で違う．途中で止めても，できた分は残る．
    """
    lower = DENSITIES[0] / (DENSITIES[1] / DENSITIES[0]) ** np.array([3, 2, 1])
    grids = {name: DENSITIES if name == 'liquid' else np.r_[lower, DENSITIES] for name in FILLINGS}
    saved = dict(np.load(REGION_TABLE)) if REGION_TABLE.exists() else {}
    if saved and not (np.array_equal(saved['halves'], HALVES) and np.array_equal(saved['regions'], REGIONS)):
        saved = {}
    for name in ('dry', 'liquid', 'gas'):
        for band in data.BANDS:
            if f'{name}_{band}' in saved and np.array_equal(saved[f'densities_{name}'], grids[name]):
                continue
            omega, grid, first = band_setup(band)
            tasks = [(name, half, density, omega, grid, first, 'group', tuple(REGIONS))
                     for half in HALVES for density in grids[name]]
            results = np.array(run_many(_table_point, tasks, workers))
            saved[f'{name}_{band}'] = results.reshape(len(HALVES), len(grids[name]), *results.shape[1:])
            saved.update({'halves': HALVES, 'regions': REGIONS, f'densities_{name}': grids[name],
                          f'omega_{name}_{band}': omega, f'grid_{band}': grid})
            RESULTS.mkdir(exist_ok=True)
            np.savez(REGION_TABLE, **saved)
            print(f'領域の半径ごとの表：{name} {band} 終了', flush=True)
    return saved


def wider(workers=3):
    """液体入りの合成波形に空やガスを仮定するとき，探す密度の範囲を下へ広げても，正しい中身との残差の差が残るかを確かめる．

    表の密度は 0.025 から始まる．爆発だけを使うと，空を仮定した場合に最もよく合う密度がこの下端になるので，
    同じ比で下に 3 点（0.011 まで）を足した表を空とガスについて作り（results/one_stage_table_low.npz），元の範囲での
    結果と比べる（check が lower の行）．

    上端については表を広げない（密度 0.4 より上は理論を確かめていない）．代わりに，空の合成波形に液体入りを仮定した
    場合の残差が，上端に向かってどう変わるかを出す（check が upper の行．全部の配置の平均の波形で，半長と割合に
    ついて最小にした値）．吸収を未知数にした場合（absorption が free の行）は，吸収のない合成波形（data が plain）と，
    吸収を与えた包絡線（lossy）の両方について出す．吸収を未知数にした場合の下端の確認は，absorbing が出す．
    結果を results/one_stage_wider.csv に書く．
    """
    saved = table(workers)
    lower, more = low_table(workers)
    case, wide = 'liquid', np.r_[lower, DENSITIES]
    seen = observations(case)
    length = {band: two_stage.duration(seen[band, two_stage.SOURCE][0]) for band in data.BANDS}
    ranges = {'original': (DENSITIES, lambda key: saved[key]),
              'wider': (wide, lambda key: np.concatenate([more[key], saved[key]], 1))}
    rows = []
    print('液体入りの合成波形に，空やガスを仮定した場合．差は，配置ごとの残差を正しい中身（液体入り）の場合と比べた平均 ± 標準誤差．')
    for label, sources in COMBINATIONS.items():
        for treatment in ('known', 'free'):
            found = {}
            for name, reach in (('liquid', 'original'), *((name, reach) for name in ('dry', 'gas') for reach in ranges)):
                coarse, part = ranges[reach]
                total = 0.0
                for source in sources:
                    units = run_many(_share_unit, [(part(f'{name}_{band}'), *seen[band, source], length[band], coarse)
                                                   for band in data.BANDS], workers)
                    total = total + np.mean(units, 0)[_allowed(source, treatment)].min(0)
                grids = np.sqrt(total / len(sources))
                best = [np.unravel_index(grid.argmin(), grid.shape) for grid in grids]
                found[name, reach] = (np.array([grid[at] for grid, at in zip(grids, best)]),
                                      finer(HALVES)[[at[0] for at in best]], finer(coarse)[[at[1] for at in best]])
            right = found['liquid', 'original'][0]
            for (name, reach), (value, half, density) in found.items():
                if name == 'liquid':
                    continue
                extra = value[1:] - right[1:]
                rows.append(dict(check='lower', data='plain', absorption='known', case=case, sources=label,
                                 treatment=treatment, assumed=name, range=reach,
                                 lowest=float(ranges[reach][0][0]), half=float(half[0]), density=float(density[0]),
                                 misfit=float(value[0]), right_misfit=float(right[0]), gap=float(extra.mean()),
                                 gap_error=float(extra.std(ddof=1) / np.sqrt(len(extra))),
                                 wins=int((extra < 0).sum()), layouts=len(extra)))
                print(f"  震源 {label:17s} 割合 {treatment:5s} 仮定 {name:3s} 密度の下端 {rows[-1]['lowest']:.3f}：半長 {half[0]:.2f}，"
                      f"密度 {density[0]:.4f}，残差 {value[0]:.3f}（正しい中身 {right[0]:.3f}），差 {rows[-1]['gap']:+.3f} ± "
                      f"{rows[-1]['gap_error']:.3f}，正しい中身より合った配置 {rows[-1]['wins']}/{len(extra)}")
    case, halves, densities = 'dry', finer(HALVES), finer(DENSITIES)
    seen = observations(case)
    length = {band: two_stage.duration(seen[band, two_stage.SOURCE][0]) for band in data.BANDS}
    print('空の合成波形に液体入りを仮定した場合の，密度ごとの残差（全部の配置の平均の波形．半長と割合について最小）．')
    for label, sources in COMBINATIONS.items():
        for treatment in ('known', 'free'):
            total = 0.0
            for source in sources:
                units = run_many(_share_unit, [(saved[f'liquid_{band}'], *seen[band, source], length[band])
                                               for band in data.BANDS], workers)
                total = total + np.mean(units, 0)[_allowed(source, treatment)].min(0)
            grid = np.sqrt(total / len(sources))[0]
            text = []
            for wanted in (0.2, 0.3, 0.35, 0.4):
                j = int(np.argmin(np.abs(densities - wanted)))
                i = int(grid[:, j].argmin())
                rows.append(dict(check='upper', data='plain', absorption='known', case=case, sources=label,
                                 treatment=treatment, assumed='liquid',
                                 half=float(halves[i]), density=float(densities[j]), misfit=float(grid[i, j])))
                text.append(f'密度 {densities[j]:.3f} で {grid[i, j]:.3f}（半長 {halves[i]:.2f}）')
            print(f'  震源 {label:17s} 割合 {treatment:5s}：' + '，'.join(text))
    for kind, title in (('plain', '吸収のない合成波形'), ('lossy', f'吸収 ÷ 散乱 = {GIVEN:g} の吸収を与えた包絡線')):
        seen, length, _, _ = _prepared(case, kind)
        units = dict(zip(seen, run_many(_rate_units, [(saved[f'liquid_{band}'], *seen[band, source], length[band])
                                                      for band, source in seen], workers)))
        print(f'同じく，吸収を未知数にした場合（{title}）．')
        for label, sources in COMBINATIONS.items():
            for treatment in ('known', 'free'):
                portions = {source: np.array([len(SHARE_GRID)]) if treatment == 'known' else np.arange(len(SHARE_GRID))
                            for source in sources}
                total = _joint(units, sources, portions, True)
                grid = np.sqrt(total.reshape(-1, *total.shape[len(sources):]).min(0))[0]
                text = []
                for wanted in (0.2, 0.3, 0.35, 0.4):
                    j = int(np.argmin(np.abs(densities - wanted)))
                    i = int(grid[:, j].argmin())
                    rows.append(dict(check='upper', data=kind, absorption='free', case=case, sources=label,
                                     treatment=treatment, assumed='liquid',
                                     half=float(halves[i]), density=float(densities[j]), misfit=float(grid[i, j])))
                    text.append(f'密度 {densities[j]:.3f} で {grid[i, j]:.3f}（半長 {halves[i]:.2f}）')
                print(f'  震源 {label:17s} 割合 {treatment:5s}：' + '，'.join(text))
    with open(WIDER, 'w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), restval='', lineterminator='\n')
        writer.writeheader()
        writer.writerows({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in row.items()} for row in rows)
    return rows


def lossy(d, rate):
    """辞書 d を，吸収のある媒質での包絡線に直す（P波と S波の吸収の時定数が同じ場合）．

    吸収のある媒質の包絡線は，吸収のない包絡線に exp(-rate × 時刻) を掛け，震源の波形のエネルギーにも同じ因子を
    掛けたものと厳密に同じになる（two_stage.absorption と同じ）．P波と S波で震源の波形の形が少し違うので，因子を
    掛けたあとの P波の割合も直しておく．
    """
    fade = np.exp(-rate * d['lag'])
    kept = {kind: (d['pulse_' + kind] * fade).sum() / d['pulse_' + kind].sum() for kind in 'PS'}
    part = d['p_share'] * kept['P']
    return {**d, 'energy': d['energy'] * np.exp(-rate * d['time']), 'pulse_P': d['pulse_P'] * fade,
            'pulse_S': d['pulse_S'] * fade, 'p_share': part / (part + (1 - d['p_share']) * kept['S'])}


def _prepared(case, kind='plain'):
    """合成波形 case の包絡線の組と，当てはめに要る量．kind が 'lossy' なら，吸収 ÷ 散乱が GIVEN になる吸収を与える．

    戻り値は (包絡線の組 {(帯域, 震源): (全部の配置の平均, 配置ごとの並び)}, 震源の波形の半値幅, 与えた吸収の強さ,
    散乱の強さ)．あとの 3 つは帯域ごと．散乱の強さには，正しい媒質の S波速度 ÷ S波の輸送平均自由行程を使う．
    """
    seen = observations(case)
    length = {band: two_stage.duration(seen[band, two_stage.SOURCE][0]) for band in data.BANDS}
    scattering, given = {}, dict.fromkeys(data.BANDS, 0.0)
    for band in data.BANDS:
        expected = two_stage.theory(case, seen[band, two_stage.SOURCE][0])
        scattering[band] = expected['velocity_S'] / expected['transport_S']
    if kind == 'lossy':
        given = {band: GIVEN * scattering[band] for band in data.BANDS}
        seen = {key: (lossy(together, given[key[0]]), [lossy(d, given[key[0]]) for d in each])
                for key, (together, each) in seen.items()}
    return seen, length, given, scattering


def _rate_unit(part, together, each, length, coarse=None):
    """1 つの中身，帯域，震源について，吸収の強さと P波の割合の候補ごとの，対数の差の 2 乗平均（振幅を 1 つ合わせたあと）．

    戻り値は 2 つの配列．1 つ目の [k] は吸収の強さ RATES[k] での 2 乗平均で，形は (割合, 1 + 配置の数, 半長, 密度)．
    2 つ目の [k] は，RATES[k] のモデルに対する残差と RATES[k + 1] のモデルに対する残差の積の平均（_between が候補の
    間を補間するのに使う）．割合の候補は，SHARE_GRID の最後に，分かっているとするときの値 together['p_share'] を
    加えたもの．吸収は，瞬間的な震源への応答に exp(-吸収の強さ × 震源を出てからの時間) を掛けて入れる．
    coarse は表の密度の格子（省くと DENSITIES）．
    """
    use = fit_window(together, length)
    since, when = np.maximum(time_grid(together)[0], 0.0), np.broadcast_to(together['time'], use.shape)[use]
    seen = _centred_logs(together, each, use)
    spread, count = np.mean(seen ** 2, -1)[:, None, None], int(use.sum())
    # 小さい値を置き換える下限にも吸収の因子を掛ける．掛けないと，吸収が強い候補の遅い時刻で，モデルが下限に張りつく
    fine = [_fine_logs(part * np.exp(-rate * since), together, use, coarse, 1e-12 * np.exp(-rate * when)) for rate in RATES]
    plain = [[np.exp(value) for value in pair] for pair in fine]
    portions = np.r_[SHARE_GRID, together['p_share']]
    cells = fine[0][0].shape[:2]
    shape = (len(portions), len(seen), *cells)
    same, beside = np.empty((len(RATES), *shape), np.float32), np.empty((len(RATES) - 1, *shape), np.float32)
    room = [np.empty((*cells, count)) for _ in range(3)]            # 計算のたびに大きな配列を作り直さないための場所
    for p, share in enumerate(portions):
        for k in range(len(RATES)):
            value = _mixed(fine[k], plain[k], share, room[k % 2], room[2]).reshape(-1, count)
            cross = (value @ seen.T).T.reshape(len(seen), *cells)
            same[k, p] = spread + (np.einsum('cw,cw->c', value, value) / count).reshape(cells) - 2 * cross / count
            if k:
                beside[k - 1, p] = (spread - (before_cross + cross) / count
                                    + (np.einsum('cw,cw->c', before, value) / count).reshape(cells))
            before, before_cross = value, cross
    return same, beside


def _rate_units(task):
    return _rate_unit(*task)


def _between(here, cross, after):
    """隣り合う吸収の候補の間で最小になる 2 乗平均と，そのときの重み（0 で手前の候補，1 で次の候補）．

    吸収の強さが 2 つの候補の間にあるモデルの対数を，両側の候補でのモデルの対数の重みつき平均とする．
    exp(-吸収の強さ × 時刻) の因子はこれで厳密に入り，震源の波形に長さがあることから来る残りの部分だけが補間になる．
    here と after は両側の候補での 2 乗平均，cross は両側の残差の積の平均．
    """
    weight = np.clip((here - cross) / np.maximum(here - 2 * cross + after, 1e-30), 0.0, 1.0)
    return (1 - weight) ** 2 * here + 2 * weight * (1 - weight) * cross + weight ** 2 * after, weight


def between_check():
    """吸収の候補の間を補間すること（_between）の誤差を確かめる．

    正しい半長，密度，中身のモデルそのものを包絡線とみなし，真の吸収の強さを隣り合う候補の中間に置く．その吸収で
    計算したモデルと，両側の候補から補間したモデルの，対数の差の 2 乗平均の平方根と，求まる吸収 ÷ 真の値を調べる．
    戻り値は，候補の区間ごとの (区間の下端, 上端, 差の最大, 比の 1 からのずれの最大)．最大は，中身（空，液体入り），
    帯域，震源（爆発，断層型）についてとる．
    """
    saved, worst = table(1), np.zeros((len(RATES) - 1, 2))
    at = int(np.argmin(np.abs(HALVES - LENGTH / 2))), int(np.argmin(np.abs(DENSITIES - DENSITY)))
    for case in data.CASES:
        seen = observations(case)
        for band in data.BANDS:
            length = two_stage.duration(seen[band, two_stage.SOURCE][0])
            part = saved[f'{case}_{band}'][at].astype(float)
            for source in ('explosion', 'couple'):
                d = seen[band, source][0]
                use, since = fit_window(d, length), np.maximum(time_grid(d)[0], 0.0)
                when = np.broadcast_to(d['time'], use.shape)[use]
                for k in range(len(RATES) - 1):
                    true = (RATES[k] + RATES[k + 1]) / 2
                    hard = lossy(d, true)
                    logs = [np.log(np.maximum(modelled(hard, part * np.exp(-rate * since))[use], 1e-12 * np.exp(-rate * when)))
                            for rate in (true, RATES[k], RATES[k + 1])]
                    exact, low, high = (value - value.mean() for value in logs)
                    square, weight = _between(np.mean((exact - low) ** 2), np.mean((exact - low) * (exact - high)),
                                              np.mean((exact - high) ** 2))
                    found = RATES[k] + weight * (RATES[k + 1] - RATES[k])
                    worst[k] = np.maximum(worst[k], (np.sqrt(max(square, 0.0)), abs(found / true - 1)))
    return [(float(RATES[k]), float(RATES[k + 1]), *map(float, worst[k])) for k in range(len(RATES) - 1)]


def _joint(units, sources, portions, free):
    """吸収の強さ（帯域ごとに 1 つ，震源に共通）について最小にした 2 乗平均を，帯域と震源について平均する．

    units[帯域, 震源] は _rate_unit の戻り値．portions[震源] は使う割合の番号．free が偽なら吸収を 0 に固定する．
    戻り値の形は (震源ごとの割合 ..., 配置, 半長, 密度)．
    """
    *lead, last = sources
    shape, out = tuple(len(portions[source]) for source in lead), None
    for index in np.ndindex(*shape):
        picked = {source: portions[source][i] for source, i in zip(lead, index)}
        total = 0.0
        for band in data.BANDS:
            def summed(which, k):
                value = units[band, last][which][k][portions[last]]
                for source, i in picked.items():
                    value = value + units[band, source][which][k][i]
                return value

            here = least = summed(0, 0)
            for k in range(len(RATES) - 1 if free else 0):
                after = summed(0, k + 1)
                least = np.minimum(least, _between(here, summed(1, k), after)[0])
                here = after
            total = total + least
        if out is None:
            out = np.empty((*shape, *total.shape), np.float32)
        out[index] = total / (len(data.BANDS) * len(sources))
    return out


def _found_rate(units, band, sources, chosen, at, free):
    """_joint が選んだ点（割合の番号 chosen[震源]，配置・半長・密度の番号 at）での，帯域 band の吸収の強さ．"""
    value = lambda which, k: sum(float(units[band, source][which][k][chosen[source]][at]) for source in sources)
    rate, least = 0.0, value(0, 0)
    for k in range(len(RATES) - 1 if free else 0):
        square, weight = _between(value(0, k), value(1, k), value(0, k + 1))
        if square < least:
            rate, least = RATES[k] + weight * (RATES[k + 1] - RATES[k]), square
    return float(rate)


def _absorbing_task(task):
    """1 つの包絡線の組（吸収なし，または吸収を与えたもの）と，仮定した 1 つの中身について，結果の行を作る．"""
    kind, case, name, coarse, parts, seen, length, given, scattering = task
    halves, densities = finer(HALVES), finer(coarse)
    units = {key: _rate_unit(parts[key[0]], *seen[key], length[key[0]], coarse) for key in seen}
    values = {key: np.r_[SHARE_GRID, seen[key][0]['p_share']] for key in seen}
    rows = []
    for label, sources in COMBINATIONS.items():
        for absorption in ('known', 'free'):
            for share in ('known', 'free'):
                portions = {source: np.array([len(SHARE_GRID)]) if share == 'known' else np.arange(len(SHARE_GRID))
                            for source in sources}
                total = _joint(units, sources, portions, absorption == 'free')
                flat = total.reshape(-1, *total.shape[len(sources):])
                for k, grid in enumerate(np.sqrt(flat.min(0))):
                    i, j = np.unravel_index(grid.argmin(), grid.shape)
                    at = np.unravel_index(flat[:, k, i, j].argmin(), total.shape[:len(sources)])
                    chosen = {source: portions[source][at[n]] for n, source in enumerate(sources)}
                    row = dict(data=kind, case=case, sources=label, assumed=name, lowest=float(coarse[0]),
                               absorption=absorption, share=share,
                               layout='all' if k == 0 else str(k), half=float(halves[i]), density=float(densities[j]),
                               misfit=float(grid[i, j]),
                               edge=int(i in (0, len(halves) - 1) or j in (0, len(densities) - 1)), top=0)
                    for source in sources:
                        row[f'share_{source}'] = float(np.mean([values[band, source][chosen[source]] for band in data.BANDS]))
                    for band in data.BANDS:
                        rate = _found_rate(units, band, sources, chosen, (k, i, j), absorption == 'free')
                        row[f'rate_{band}'], row['top'] = rate, max(row['top'], int(rate > RATES[-1] - 1e-9))
                        row[f'given_{band}'], row[f'scattering_{band}'] = float(given[band]), float(scattering[band])
                    rows.append(row)
    return rows


def absorbing(workers=3):
    """吸収も未知数にして，クラックの半長，密度，中身を求める．results/one_stage_absorbing.csv に書く．

    data が plain の行は，合成波形をそのまま使う（吸収はない）．lossy の行は，吸収 ÷ 散乱が GIVEN になる吸収を与えた
    包絡線を使う（_prepared．散乱の強さの値は scattering_* の列）．
    吸収の強さは帯域ごとに 1 つで，震源に共通とする．absorption が known の行は吸収を 0 に固定した場合，free の行は
    未知数にした場合．share は P波の割合の扱いで，known は分かっている場合，free は分からない場合（1 つの震源の
    割合は 3 つの帯域に共通）．吸収を 0 に固定した plain の行は，shares の known と free の行と同じ値になる．
    lossy の行の share_* は，吸収の因子を掛けたあとの震源の波形についての割合（帯域の平均）．

    lowest は探した密度の下端．液体入りの合成波形に空やガスを仮定する場合は，最もよく合う密度が下端になることが
    あるので，下へ広げた表（low_table）でも求める（lowest が 0.011 の行）．
    """
    saved = table(workers)
    lower, more = low_table(workers)
    print('吸収の候補の間の補間の確認．真の値を候補の中間に置いたときの，補間による対数の差と，求まる吸収 ÷ 真の値の')
    print('1 からのずれ（中身，帯域，震源の中で最も大きい値）：')
    print('  ' + '，'.join(f'{low:.2f}–{high:.2f} で {gap:.4f} と {ratio:.4f}' for low, high, gap, ratio in between_check()),
          flush=True)
    tasks = []
    for kind in ('plain', 'lossy'):
        for case in data.CASES:
            seen, length, given, scattering = _prepared(case, kind)
            tasks += [(kind, case, name, DENSITIES, {band: saved[f'{name}_{band}'] for band in data.BANDS}, seen, length,
                       given, scattering) for name in FILLINGS]
            if case == 'liquid':
                tasks += [(kind, case, name, np.r_[lower, DENSITIES],
                           {band: np.concatenate([more[f'{name}_{band}'], saved[f'{name}_{band}']], 1) for band in data.BANDS},
                           seen, length, given, scattering) for name in ('dry', 'gas')]
    rows = sum(run_many(_absorbing_task, tasks, workers), [])
    columns = (list(rows[0])[:13] + [f'share_{source}' for source in data.SOURCES]
               + [f'{key}_{band}' for key in ('rate', 'given', 'scattering') for band in data.BANDS])
    with open(ABSORBING, 'w', newline='') as f:
        writer = csv.DictWriter(f, columns, restval='', lineterminator='\n')
        writer.writeheader()
        writer.writerows({k: (f'{v:.6f}' if isinstance(v, float) else v) for k, v in row.items()} for row in rows)
    show_absorbing(rows)
    return rows


def show_absorbing(rows):
    print('吸収も未知数にした結果．正しい値は 半長 1，密度 0.1．括弧の中は，配置を 1 つずつ使ったときの平均 ± 標準偏差．')
    print('吸収の強さは帯域ごと（低い，中間，高い帯域の順）．吸収のない合成波形では散乱の強さ（正しい媒質の S波速度 ÷')
    print('S波の輸送平均自由行程）との比，吸収を与えた包絡線では与えた値との比で表す．* は半長か密度が探した範囲の端，')
    print('^ は吸収が候補の上端．')
    for kind, title, base in (('plain', '吸収のない合成波形', 'scattering'),
                              ('lossy', f'吸収 ÷ 散乱 = {GIVEN:g} の吸収を与えた包絡線', 'given')):
        for case in data.CASES:
            for label in COMBINATIONS:
                print(f'{title}：{case}，震源 {label}')
                for absorption, share in (('known', 'known'), ('free', 'known'), ('known', 'free'), ('free', 'free')):
                    chosen = [row for row in rows if (row['data'], row['case'], row['sources'], row['absorption'], row['share'])
                              == (kind, case, label, absorption, share) and row['lowest'] == DENSITIES[0]]
                    each = {name: [row for row in chosen if row['assumed'] == name and row['layout'] != 'all']
                            for name in FILLINGS}
                    count = len(each[case])
                    wins = {name: sum(min(FILLINGS, key=lambda other: each[other][k]['misfit']) == name
                                      for k in range(count)) for name in FILLINGS}
                    print(f"  吸収：{'0 に固定' if absorption == 'known' else '未知数'}，P波の割合：{TREATMENTS[share]}")
                    for name in FILLINGS:
                        whole = next(row for row in chosen if row['assumed'] == name and row['layout'] == 'all')
                        half, density, value = (np.array([row[key] for row in each[name]])
                                                for key in ('half', 'density', 'misfit'))
                        extra = value - np.array([row['misfit'] for row in each[case]])
                        mark = ('*' if whole['edge'] or any(row['edge'] for row in each[name]) else ' ') + (
                            '^' if whole['top'] or any(row['top'] for row in each[name]) else ' ')
                        text = ''
                        if absorption == 'free':
                            ratio = lambda row, band: row[f'rate_{band}'] / row[f'{base}_{band}']
                            text = f" | 吸収 ÷ {'散乱' if kind == 'plain' else '与えた値'}：" + '，'.join(
                                f"{ratio(whole, band):.3f}（{np.mean([ratio(row, band) for row in each[name]]):.3f} ± "
                                f"{np.std([ratio(row, band) for row in each[name]], ddof=1):.3f}）" for band in data.BANDS)
                        if share == 'free':
                            text += ' | 割合：' + '，'.join(
                                f"{key[6:]} {whole[key]:.2f}（{np.mean([row[key] for row in each[name]]):.2f}）"
                                for key in whole if key.startswith('share_'))
                        compare = '' if name == case else (f'，正しい中身との差 {extra.mean():+.3f} ± '
                                                           f'{extra.std(ddof=1) / np.sqrt(count):.3f}')
                        print(f"    仮定 {name:6s}{mark} 半長 {whole['half']:.2f}（{half.mean():.2f} ± {half.std(ddof=1):.2f}），"
                              f"密度 {whole['density']:.3f}（{density.mean():.3f} ± {density.std(ddof=1):.3f}），"
                              f"残差 {whole['misfit']:.3f}（{value.mean():.3f}），最もよく合った配置 {wins[name]}/{count}{compare}"
                              f"{text}")
    print('液体入りの包絡線に空やガスを仮定した場合の，探す密度の下端による違い．差は，配置ごとの残差を正しい中身（液体入り）の')
    print('場合と比べた平均 ± 標準誤差．')
    for kind, title in (('plain', '吸収なし'), ('lossy', '吸収を与えた')):
        for label in COMBINATIONS:
            for absorption, share in (('known', 'known'), ('free', 'known'), ('known', 'free'), ('free', 'free')):
                chosen = [row for row in rows if (row['data'], row['case'], row['sources'], row['absorption'], row['share'])
                          == (kind, 'liquid', label, absorption, share)]
                right = np.array([row['misfit'] for row in chosen if row['assumed'] == 'liquid' and row['layout'] != 'all'])
                for name in ('dry', 'gas'):
                    text = []
                    for lowest in sorted({row['lowest'] for row in chosen if row['assumed'] == name}, reverse=True):
                        part = [row for row in chosen if row['assumed'] == name and row['lowest'] == lowest]
                        whole = next(row for row in part if row['layout'] == 'all')
                        extra = np.array([row['misfit'] for row in part if row['layout'] != 'all']) - right
                        text.append(f"下端 {lowest:.3f}：半長 {whole['half']:.2f}，密度 {whole['density']:.4f}，残差 {whole['misfit']:.3f}，"
                                    f"差 {extra.mean():+.3f} ± {extra.std(ddof=1) / np.sqrt(len(extra)):.3f}，"
                                    f"正しい中身より合った配置 {int((extra < 0).sum())}/{len(extra)}")
                    print(f"  {title} 震源 {label:17s} 吸収 {'0 に固定' if absorption == 'known' else '未知数'} 割合 {share:5s} "
                          f"仮定 {name:3s} " + ' | '.join(text))


def _region_task(task):
    """1 つの包絡線の組，仮定した 1 つの中身，領域の 1 つの半径について，_absorbing_task と同じ行を作る．"""
    *rest, radius = task
    return [{**row, 'radius': radius} for row in _absorbing_task(tuple(rest))]


def _lowest_point(x, y):
    """3 点 (x, y) を通る放物線が最小になる x．中央の点の y が最も小さいときに使う．"""
    (a, b, c), (fa, fb, fc) = x, y
    bottom = (b - a) * (fb - fc) - (b - c) * (fb - fa)
    if bottom == 0:
        return float(b)
    return float(np.clip(b - 0.5 * ((b - a) ** 2 * (fb - fc) - (b - c) ** 2 * (fb - fa)) / bottom, a, c))


def region_jobs(saved):
    """region が計算する仕事の並び．saved は region_table の表．1 つの仕事は _region_task の引数．

    空の合成波形にガスを仮定する場合は省く（空と区別できないことが分かっているため）．液体入りの合成波形に空や
    ガスを仮定する場合は，下へ広げた密度の範囲（0.011 から）で探す．
    """
    jobs = []
    for kind in ('plain', 'lossy'):
        for case in data.CASES:
            seen, length, given, scattering = _prepared(case, kind)
            for name in FILLINGS:
                if (case, name) == ('dry', 'gas'):
                    continue
                grid = saved[f'densities_{name}']
                skip = 0 if case == 'liquid' and name != 'liquid' else len(grid) - len(DENSITIES)
                for k in FITTED:
                    parts = {band: saved[f'{name}_{band}'][:, skip:, k] for band in data.BANDS}
                    jobs.append((kind, case, name, grid[skip:], parts, seen, length, given, scattering, float(REGIONS[k])))
    return jobs


def region_rows(rows):
    """半径ごとに求めた行（_region_task）から，結果の行を作る．region の列が扱いを表す．

    known : 半径が分かっている場合（合成波形と同じ RADIUS の行そのもの）
    free  : 半径も未知数の場合．残差が最も小さい候補の行で，radius は，その候補と両隣の 3 点の残差の 2 乗を半径の
            対数の放物線で結んで最小になる半径．node はその候補の半径，end は候補の下端なら -1，上端なら 1．
            at_* は，それぞれの候補での残差
    fixed : 半径をその候補に決めた場合（全部の配置の平均の波形だけ）
    吸収のある包絡線で吸収を 0 に固定した行は，意味がないので除く．
    """
    groups = {}
    for row in rows:
        if (row['data'], row['absorption']) == ('lossy', 'known'):
            continue
        key = tuple(row[name] for name in ('data', 'case', 'sources', 'assumed', 'lowest', 'absorption', 'share', 'layout'))
        groups.setdefault(key, []).append(row)
    out = []
    for group in groups.values():
        group = sorted(group, key=lambda row: row['radius'])
        radii, squares = np.array([row['radius'] for row in group]), np.array([row['misfit'] for row in group]) ** 2
        k = int(squares.argmin())
        inside = 0 < k < len(group) - 1
        found = np.exp(_lowest_point(np.log(radii[k - 1:k + 2]), squares[k - 1:k + 2])) if inside else radii[k]
        for row in group:
            if np.isclose(row['radius'], data.RADIUS):
                out.append({**row, 'region': 'known', 'node': row['radius'], 'end': 0})
        out.append({**group[k], 'region': 'free', 'radius': float(found), 'node': float(radii[k]),
                    'end': 0 if inside else (-1 if k == 0 else 1),
                    **{f'at_{radius:.0f}': row['misfit'] for radius, row in zip(radii, group)}})
        if group[0]['layout'] == 'all':
            out += [{**row, 'region': 'fixed', 'node': row['radius'], 'end': 0} for row in group
                    if not np.isclose(row['radius'], data.RADIUS)]
    return out


def write_region(rows):
    first = ['data', 'case', 'sources', 'assumed', 'lowest', 'absorption', 'share', 'region', 'layout', 'radius', 'node', 'end',
             'half', 'density', 'misfit', 'edge', 'top']
    columns = (first + [f'share_{source}' for source in data.SOURCES]
               + [f'{key}_{band}' for key in ('rate', 'given', 'scattering') for band in data.BANDS]
               + [f'at_{REGIONS[k]:.0f}' for k in FITTED])
    with open(REGION, 'w', newline='') as f:
        writer = csv.DictWriter(f, columns, restval='', lineterminator='\n')
        writer.writeheader()
        writer.writerows({k: (f'{v:.6f}' if isinstance(v, float) else v) for k, v in row.items()} for row in rows)


def region(workers=3):
    """クラックのある領域の半径も未知数にして，クラックの半長，密度，中身を求める．results/one_stage_region.csv に書く．

    領域の半径の候補（REGIONS のうち FITTED の 6 通り）ごとに，absorbing と同じ当てはめをして，残差が最も小さい半径を
    選ぶ．表は region_table のものを使う（なければ作る）．当てはめは 3 プロセスで約 43 分．吸収のない合成波形（data が plain）と，
    吸収を与えた包絡線（lossy）の両方で行う．行の意味は region_rows と absorbing を参照．region が known の行は，
    absorbing の同じ行と，表を作ったときの乱数が違うだけの関係にある（表の乱数による誤差の目安になる）．
    """
    rows = region_rows(sum(run_many(_region_task, region_jobs(region_table(workers)), workers), []))
    write_region(rows)
    show_region(rows)
    return rows


def show_region(rows):
    ratio = lambda row, band, base: row[f'rate_{band}'] / row[f'{base}_{band}']
    print('クラックのある領域の半径も未知数にした結果．正しい値は 半径 40，半長 1，密度 0.1．半径の候補は '
          + '，'.join(f'{REGIONS[k]:.1f}' for k in FITTED) + '．')
    print('各行：全部の配置の平均の波形での値（括弧の中は，配置を 1 つずつ使ったときの平均 ± 標準偏差．半径は 6 通りの値を並べる）．')
    print('半径の後ろの < と > は，残差が最も小さい半径が候補の下端，上端であること．* は半長か密度が探した範囲の端，')
    print('^ は吸収が候補の上端．')
    for kind, title, base in (('plain', '吸収のない合成波形', 'scattering'),
                              ('lossy', f'吸収 ÷ 散乱 = {GIVEN:g} の吸収を与えた包絡線', 'given')):
        for case in data.CASES:
            for label in COMBINATIONS:
                print(f'{title}：{case}，震源 {label}')
                for absorption, share in (('known', 'known'), ('free', 'known'), ('known', 'free'), ('free', 'free')):
                    part = [row for row in rows if (row['data'], row['case'], row['sources'], row['absorption'], row['share'])
                            == (kind, case, label, absorption, share)]
                    if not part:
                        continue
                    print(f"  吸収：{'0 に固定' if absorption == 'known' else '未知数'}，P波の割合：{TREATMENTS[share]}")
                    for area in ('known', 'free'):
                        chosen = [row for row in part if row['region'] == area]
                        names = [name for name in FILLINGS if any(row['assumed'] == name for row in chosen)]
                        each = {name: [row for row in chosen if row['assumed'] == name and row['layout'] != 'all']
                                for name in names}
                        count = len(each[case])
                        wins = {name: sum(min(names, key=lambda other: each[other][k]['misfit']) == name
                                          for k in range(count)) for name in names}
                        for name in names:
                            whole = next(row for row in chosen if row['assumed'] == name and row['layout'] == 'all')
                            half, density, value = (np.array([row[key] for row in each[name]])
                                                    for key in ('half', 'density', 'misfit'))
                            extra = value - np.array([row['misfit'] for row in each[case]])
                            mark = ('*' if whole['edge'] or any(row['edge'] for row in each[name]) else ' ') + (
                                '^' if whole['top'] or any(row['top'] for row in each[name]) else ' ')
                            end = lambda row: {-1: '<', 0: '', 1: '>'}[row['end']]
                            where = '' if area == 'known' else (
                                f" 半径 {whole['radius']:.1f}{end(whole)}（"
                                + ' '.join(f"{row['radius']:.0f}{end(row)}" for row in each[name]) + '），')
                            text = ''
                            if absorption == 'free':
                                text = f" | 吸収 ÷ {'散乱' if kind == 'plain' else '与えた値'}：" + '，'.join(
                                    f"{ratio(whole, band, base):.3f}（{np.mean([ratio(row, band, base) for row in each[name]]):.3f}"
                                    f" ± {np.std([ratio(row, band, base) for row in each[name]], ddof=1):.3f}）"
                                    for band in data.BANDS)
                            if share == 'free':
                                text += ' | 割合：' + '，'.join(
                                    f"{key[6:]} {whole[key]:.2f}（{np.mean([row[key] for row in each[name]]):.2f}）"
                                    for key in whole if key.startswith('share_'))
                            compare = '' if name == case else (f'，正しい中身との差 {extra.mean():+.3f} ± '
                                                               f'{extra.std(ddof=1) / np.sqrt(count):.3f}')
                            print(f"    領域：{'既知' if area == 'known' else '未知'} 仮定 {name:6s}{mark}{where} "
                                  f"半長 {whole['half']:.2f}（{half.mean():.2f} ± {half.std(ddof=1):.2f}），"
                                  f"密度 {whole['density']:.3f}（{density.mean():.3f} ± {density.std(ddof=1):.3f}），"
                                  f"残差 {whole['misfit']:.3f}（{value.mean():.3f}），最もよく合った配置 {wins[name]}/{count}"
                                  f"{compare}{text}")
    print('領域の半径を候補の 1 つに決めた場合（全部の配置の平均の波形，正しい中身を仮定，吸収と P波の割合は未知数）．')
    print('各行：半径ごとの 残差 / 半長 / 密度 / 吸収 ÷ 散乱（plain）または 吸収 ÷ 与えた値（lossy）を 3 つの帯域について．')
    for kind, base in (('plain', 'scattering'), ('lossy', 'given')):
        for case in data.CASES:
            for label in COMBINATIONS:
                part = [row for row in rows if (row['data'], row['case'], row['sources'], row['assumed'], row['absorption'],
                                                row['share'], row['layout']) == (kind, case, label, case, 'free', 'free', 'all')
                        and row['region'] in ('known', 'fixed')]
                print(f'  {kind} {case} {label:17s} ' + ' | '.join(
                    f"{row['node']:.1f}：{row['misfit']:.3f} / {row['half']:.2f} / {row['density']:.3f} / "
                    + ' '.join(f'{ratio(row, band, base):.2f}' for band in data.BANDS)
                    for row in sorted(part, key=lambda row: row['node'])))


SOURCE_NAMES = {'explosion': '爆発', 'couple': '断層型', 'force': '力'}
FILLING_NAMES = {'dry': '空', 'gas': 'ガス（C = 1）', 'liquid': '液体入り'}
COMBINATION_NAMES = {'couple': '断層型だけ', 'explosion': '爆発だけ', 'explosion+couple': '爆発と断層型', 'force': '力だけ'}
DRAWN = ('explosion', 'couple')                 # 包絡線の図に描く震源
MAPPED = ('couple', 'explosion+couple')         # 残差の図に描く震源の組
RAMP = ('#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e')      # 青の濃淡．残差が大きいほど濃い
LEVELS = (0.0, 0.10, 0.125, 0.15, 0.20, 0.30, 0.50)         # 色の区切り．最後の値より大きい残差は，最も濃い色


def figure(workers=3):
    from crackscatter.plotting import INK, SERIES, SUBTLE, figure as new_figure, label_ends
    from validation import figures
    figures.FIGURES.mkdir(parents=True, exist_ok=True)
    envelopes(figures.FIGURES, new_figure, label_ends, INK, SUBTLE, SERIES, workers)
    misfit_map(figures.FIGURES, new_figure, INK, table(workers))


def best_known(case, band, source):
    """震源が実際に出したエネルギーで割った包絡線．それが分かる配置がなければ，全部の配置の平均．"""
    try:
        return data.observed(case, band, source, actual=True)
    except FileNotFoundError:
        return data.observed(case, band, source)


def envelopes(folder, new_figure, label_ends, ink, subtle, series, workers, n=200_000):
    """合成波形の包絡線と，正しい長さ，密度，中身を入れたモデル（何も合わせ込まない）．"""
    rows = [(case, source) for case in data.CASES for source in DRAWN]
    tasks = [(case, band, source, 'group', n) for case, source in rows for band in data.BANDS]
    models = dict(zip(tasks, run_many(_forward, tasks, workers)))
    fig, axes = new_figure(len(rows), len(data.BANDS), (10.0, 10.4), sharex='col', sharey=True, squeeze=False)
    for row, (case, source) in zip(axes, rows):
        for ax, band in zip(row, data.BANDS):
            d = best_known(case, band, source)
            t, model = d['time'], models[case, band, source, 'group', n]
            expected = two_stage.theory(case, d)
            shown = t > -2
            ends = []
            for i, colour in zip(two_stage.SHOWN, series):
                ax.fill_between(t[shown], (d['energy'][i] - d['error'][i])[shown], (d['energy'][i] + d['error'][i])[shown],
                                color=colour, alpha=0.22, lw=0)
                ax.plot(t[shown], d['energy'][i][shown], color=colour, lw=1.4,
                        label=f"合成波形，震源からの距離 {d['radii'][i]:g}"
                              + ('（帯は配置による標準誤差）' if i == two_stage.SHOWN[0] else ''))
                ax.plot(t[shown], model[i][shown], color=ink, lw=1.0, ls=(0, (4, 2)),
                        label='一段階のモデル（正しい長さ，密度，中身を入れ，何も合わせていない）' if i == two_stage.SHOWN[0] else None)
                ends.append(d['energy'][i][-1])
            ax.axvline(two_stage.LATEST, color=subtle, lw=0.8, ls=(0, (1, 2)), label='従来の式の当てはめに使える時刻の上限（56）')
            if ax is axes[0, -1]:
                label_ends(ax, t[-1], ends, [f"距離 {d['radii'][i]:g}" for i in two_stage.SHOWN])
            ax.set(yscale='log', xlim=(-2, t[-1]), ylim=(3e-5, 2e-2),
                   title=f"{two_stage.SHORT[case]}，{SOURCE_NAMES[source]}，クラック長 ÷ 波長 "
                         f"{expected['omega'] / (np.pi * expected['velocity_S']):.2f}")
            ax.minorticks_off()
        row[0].set_ylabel('エネルギー密度 ÷ 震源のエネルギー')
    for ax in axes[-1]:
        ax.set_xlabel('震源からの時刻（単位は 半長 ÷ S波速度）')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = [k for k, text in enumerate(labels) if text.startswith('合成波形')]
    order += [k for k in range(len(labels)) if k not in order]
    fig.legend([handles[k] for k in order], [labels[k] for k in order], loc='outside lower center', ncols=2)
    fig.savefig(folder / 'one_stage_envelopes.png')


def misfit_map(folder, new_figure, ink, saved):
    """クラックの半長と密度に対する残差．合成波形の中身と震源の組（行），仮定した中身（列）ごとに描く．"""
    from matplotlib import patheffects
    from matplotlib.lines import Line2D
    rows = [(label, case) for label in MAPPED for case in data.CASES]
    found = {case: misfits(saved, case) for case in data.CASES}
    halves, densities = finer(HALVES), finer(DENSITIES)
    fig, axes = new_figure(len(rows), len(FILLINGS), (9.6, 11.6), sharex=True, sharey=True, squeeze=False)
    fig.get_layout_engine().set(w_pad=0.12)
    halo = [patheffects.withStroke(linewidth=2.8, foreground='white')]
    for row, (label, case) in zip(axes, rows):
        truth = data.observed(case, 'middle', two_stage.SOURCE)['density']
        for ax, name in zip(row, FILLINGS):
            grids = found[case][label, name]
            filled = ax.contourf(halves, densities, grids[0].T, levels=LEVELS, colors=RAMP, extend='max')
            for grid in grids[1:]:
                half, density, _, _ = best(grid)
                ax.plot(half, density, 'o', ms=4.5, mfc='white', mec=ink, mew=0.9, zorder=4, clip_on=False)
            half, density, value, _ = best(grids[0])
            ax.plot(half, density, 'o', ms=7, color=ink, mec='white', mew=1.0, zorder=5, clip_on=False)
            ax.plot(1.0, truth, '+', ms=13, mew=1.8, color=ink, zorder=6, path_effects=halo)
            ax.set(xscale='log', yscale='log', xlim=(halves[0], halves[-1]), ylim=(densities[0], densities[-1]),
                   title=f'「{FILLING_NAMES[name]}」と仮定：最小 {value:.3f}')
            ax.set_xticks((0.5, 0.7, 1, 1.4, 2), ('0.5', '0.7', '1', '1.4', '2'))
            ax.set_yticks((0.025, 0.05, 0.1, 0.2, 0.4), ('0.025', '0.05', '0.1', '0.2', '0.4'))
            ax.minorticks_off()
            ax.grid(False)
        row[0].set_ylabel(f'{two_stage.SHORT[case]}の波形，{COMBINATION_NAMES[label]}\nクラックの密度')
    for ax in axes[-1]:
        ax.set_xlabel('クラックの半長')
    bar = fig.colorbar(filled, ax=axes, location='bottom', shrink=0.62, aspect=46, pad=0.015, ticks=LEVELS[1:])
    bar.set_ticklabels([f'{level:g}' for level in LEVELS[1:]])
    bar.set_label('残差（包絡線の対数の差の 2 乗平均の平方根．振幅は震源と帯域ごとに合わせる）')
    bar.outline.set_visible(False)
    marks = [Line2D([], [], marker='+', ms=11, mew=1.8, color=ink, ls='', label='合成波形に使った値'),
             Line2D([], [], marker='o', ms=7, color=ink, mec='white', ls='', label='最もよく合う組（全部の配置の平均の波形）'),
             Line2D([], [], marker='o', ms=4.5, mfc='white', mec=ink, ls='', label='最もよく合う組（配置を 1 つずつ使った場合）')]
    fig.legend(handles=marks, loc='outside lower center', ncols=3)
    fig.savefig(folder / 'one_stage_misfit.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('checks', 'compare', 'table', 'invert', 'shares', 'wider', 'absorbing',
                                            'region_table', 'region', 'figure'))
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--speed', choices=('group', 'phase'), default='group',
                        help='table，invert，shares で，エネルギーが進む速さの取り方（既定は群速度）')
    args = parser.parse_args()
    if args.command == 'checks':
        checks()
    elif args.command in ('table', 'invert', 'shares'):
        dict(table=table, invert=invert, shares=shares)[args.command](args.workers, args.speed)
    else:
        dict(compare=compare, wider=wider, absorbing=absorbing, region_table=region_table, region=region,
             figure=figure)[args.command](args.workers)
