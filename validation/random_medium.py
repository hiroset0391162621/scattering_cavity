"""クラックのない媒質の包絡線を，クラックのモデルで解く試験．媒質は速度と密度がランダムにゆらぐもので，波形は差分法で作る．

    python3 -m validation.random_medium check                # 差分法の検算（一様な媒質で解析解と比べる．約 2 分）
    python3 -m validation.random_medium run --workers 3      # ランダム媒質の合成波形（差分法）．できた分は残り，続きから再開する
    python3 -m validation.random_medium solve                # 二段階と一段階の方法で解き，クラックの合成波形での結果と比べる
    python3 -m validation.random_medium ratio                # 第 2 段階に，直達波の減衰の比 P ÷ S を加えた場合（solve のあとに行う）

ねらい：包絡線から求めたクラックの半長，密度，中身が「クラックがある証拠」になるかを確かめる．クラックが 1 本もない
媒質の包絡線にも，クラックのモデルがクラックの合成波形と同じ程度に合うなら，証拠にはならない．

媒質：母岩（P波速度 √3，S波速度 1，密度 1）に，ゆらぎ ξ(x) を与える．P波速度と S波速度は exp(ξ) 倍，密度は
exp(0.8 ξ) 倍（速度の速いところは密度も大きい）．ξ は平均 0 の正規乱数の場で，自己相関は指数関数型（exponential）か
ガウス型（gaussian）．波長 0.4–0.6 より細かい成分は落とし，標準偏差の 2.5 倍でなめらかに頭打ちにする．ゆらぎは，
クラックの合成波形と同じく半径 40 の円の中だけに与え，震源のまわり（半径 1–2 より内側）にも与えない．
震源，観測点の円，帯域，時間の枠は validation.envelope_data と同じで，結果も同じ形式で results/envelopes に残す
（名前は exponential_1.npz など）．このため，包絡線を作る処理と，二段階，一段階の解析は，クラックの合成波形と同じ
ものをそのまま使う．震源は爆発と断層型の 2 つだけを計算する（力の震源は計算しない）．

合ったとみなす基準（ランダム媒質の波形を計算する前に決めた）．クラックの合成波形での値は，
results/one_stage_invert.csv と results/two_stage_cracks.csv の，配置 6 通りの平均の波形での値である．
  一段階の方法：半長，密度，中身のすべての組の中での残差の最小値を，同じ震源の組どうしで比べる．
      「合う」      ：クラックの合成波形に正しい中身を仮定したときの残差の最大値以下
                      （断層型だけ 0.108，爆発だけ 0.095，爆発と断層型 0.102）
      「合わない」  ：クラックの合成波形で，取り違えた中身を退けられたときの残差の最小値以上
                      （断層型だけ 0.145，爆発だけ 0.134，爆発と断層型 0.202）
      その間        ：区別は弱い
  二段階の方法：第 2 段階で，3 つの帯域の平均自由行程に対数で 0.15 以内に合う半長と密度があれば「合う」
      （クラックの合成波形で使った目安と同じ．正しい中身を仮定したクラックの合成波形での差は 0.04–0.12）．

ratio は，validation.resampling の ratio と同じ方法を，ランダム媒質にも使う．新しい波形の計算はしない．第 2 段階で，帯域ごとの
平均自由行程に加えて，直達波の減衰（1/Q）の比 P ÷ S を使う．比べる相手は，一段階の方法のモデルの包絡線
（results/one_stage_table.npz）に同じ測り方をして求めた比である．窓の位置を決める速度と第 1 段階の速度には，solve と同じく，
波形から測った平均的な波の速度を使う（クラックの合成波形も，同じ手順で解き直す）．

ratio の判定の基準（ランダム媒質にこの解析を使う前に決めた．値は，クラックの合成波形だけから，実行のたびに求める．
保存してある合成波形では，「合う」が 0.328 以下，「合わない」が 0.952 以上になった）．
配置 6 通りの平均の波形で，モデルの爆発の震源が出す P波の割合を正しい値の 1 としたときの，平均自由行程と比の両方を使った差
（対数の差の絶対値の，帯域と 2 つの量についての最大）を，中身の仮定 3 通りのうち最も小さいもので比べる．
      「合う」      ：クラックの合成波形に正しい中身を仮定したときの差の最大値以下（空の合成波形に空，液体入りに液体入り）
      「合わない」  ：クラックの合成波形に取り違えた中身を仮定したときの差の最小値以上（空の合成波形に液体入り，液体入りの
                      合成波形に空かガス入り．空とガス入りは区別できないので，空の合成波形にガス入りは数えない）
      その間        ：区別は弱い
もう 1 つ，選ばれる中身の種類（空かガス入り，または液体入り）が，一段階の方法（爆発と断層型の両方を使ったときに残差が
最も小さい中身）と同じになるかを見る．クラックの合成波形で同じになることを先に確かめる．そのうえで，ランダム媒質で
食い違えば，クラックと見分ける手がかりになるとみなす．配置 1 つずつの値と，P波の割合を 0.8 としたときの値には，基準を
決めず，並べるだけにする．
"""
import argparse
import csv
import os
import time
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np
from scipy.optimize import minimize

import validation.envelope_data as data
from crackscatter.kernel import Medium
from crackscatter.meanwave import run_many
from observations.compare import Cracks
from observations.theory_grid import load as load_table
from validation import finite_difference as fd
from validation import one_stage, resampling, two_stage
from validation.dense_media import UNIT

RESULTS = Path(__file__).parent / 'results'
SOLVED = RESULTS / 'random_medium.csv'
RATIOS = RESULTS / 'random_medium_ratio.csv'
BOX = 88.0                      # 計算する正方形の 1 辺．ゆらぎの場もこの周期で作る
SPACING = 0.1                   # 格子間隔
LAYER = 2.0                     # 吸収境界の厚さ
BASE = 512                      # ゆらぎの場を決める乱数の格子の点数（格子間隔によらず同じ場になるようにする）
CUT = (0.6, 0.4)                # この波長の間で，ゆらぎのスペクトルをなめらかに 0 に落とす
CLIP = 2.5                      # ゆらぎを頭打ちにする値 ÷ 標準偏差
BIRCH = 0.8                     # 密度のゆらぎ ÷ 速度のゆらぎ
EDGE, CLEAR = (39.5, 40.5), (1.0, 2.0)       # ゆらぎを 0 に落とす範囲（領域の端と，震源のまわり）
PULSE = 0.35                    # 差分法の震源のモーメントの時間微分（ガウス関数）の幅
SOURCES = {'explosion': (1.0, 1.0), 'couple': (1.0, -1.0)}        # (Mxx, Mzz)．data.SOURCES の初めの 2 つと同じ
# 媒質の種類：スペクトルの形（フォン・カルマン型の次数 κ．0.5 が指数関数型．'gauss' はガウス型），相関距離，ゆらぎの標準偏差
MEDIA = {'exponential': dict(shape=0.5, correlation=1.0, strength=0.25),
         'gaussian': dict(shape='gauss', correlation=1.0, strength=0.25),
         'uniform': dict(shape=None, correlation=1.0, strength=0.0)}
RANDOM = ('exponential', 'gaussian')
# 判定の基準（冒頭の説明を参照）．(合うとみなす上限, 合わないとみなす下限)
CRITERIA = {'couple': (0.108, 0.145), 'explosion': (0.095, 0.134), 'explosion+couple': (0.102, 0.202)}
TOLERANCE = 0.15
BLAST_SHARES = (1.0, 0.8)       # ratio で，モデルの爆発の震源に仮定する P波の割合．判定は，正しい値の 1 で行う
# ratio の基準を決めるのに使う，クラックの合成波形での取り違えた中身（冒頭の説明を参照）
WRONG = {'dry': ('liquid',), 'liquid': ('dry', 'gas')}
INNER = 1.5                     # 震源のまわりの，散乱体のない範囲の半径（クラックでは data.CLEAR．ゆらぎでは CLEAR の中央）
SEEN = 0.2                      # 平均的な波の振幅（最も内側の円で，媒質が一様なときとの比）がこれより小さい帯域では，速度を測れないとみなす


def grid(spacing=SPACING):
    """(格子の点数, 番号 0 の vx の位置, 震源を置く sxx の点の番号)．震源は原点に来る．"""
    n = int(round(BOX / spacing))
    return n, (-(n // 2 - 0.5) * spacing, -(n // 2) * spacing), (n // 2 - 1, n // 2)


def base_spectrum(shape, correlation, seed):
    """ゆらぎの場（標準偏差 1）のフーリエ係数．形は (BASE, BASE)．乱数は seed と形で決まり，格子間隔によらない．"""
    rng = np.random.default_rng([seed, 0 if shape == 'gauss' else int(round(1000 * shape))])
    m = 2 * np.pi * np.fft.fftfreq(BASE, BOX / BASE)
    m = np.hypot(m[:, None], m[None, :])
    power = np.exp(-(correlation * m) ** 2 / 4) if shape == 'gauss' else (1 + (correlation * m) ** 2) ** -(shape + 1)
    first, last = (2 * np.pi / wavelength for wavelength in CUT)
    taper = np.cos(np.pi / 2 * np.clip((m - first) / (last - first), 0, 1))
    spectrum = np.fft.fft2(rng.standard_normal((BASE, BASE))) * np.sqrt(power) * taper
    spectrum[0, 0] = 0.0
    return spectrum / np.sqrt((np.abs(spectrum) ** 2).sum() / BASE ** 4)


def sample(spectrum, n, shift):
    """場の値を，n × n の格子（間隔 BOX / n）を shift だけずらした点で求める．

    フーリエ係数を n × n の配列に入れ直して逆変換する．n が BASE より小さいときは，同じ場所に入る係数を足し合わせる
    （粗い格子の点での値としては，これで正しい）．
    """
    k = np.fft.fftfreq(BASE, 1 / BASE).astype(int)
    padded = np.zeros((n, n), complex)
    turn = [np.exp(2j * np.pi * k * s / BOX) for s in shift]
    np.add.at(padded, ((k % n)[:, None], (k % n)[None, :]), spectrum * turn[0][:, None] * turn[1][None, :])
    return np.fft.ifft2(padded).real * (n / BASE) ** 2


def cover(x, z):
    """ゆらぎを与える範囲の重み（0 から 1）．領域の端と震源のまわりで，なめらかに 0 にする．"""
    r = np.hypot(x[:, None], z[None, :])
    rise = lambda start, end: np.sin(np.pi / 2 * np.clip((r - start) / (end - start), 0, 1)) ** 2
    return rise(*CLEAR) * (1 - rise(*EDGE))


def fluctuation(name, seed, kind, spacing=SPACING, **changed):
    """kind（'vx'，'normal'，'shear'，'vz'）の格子点でのゆらぎ ξ．changed で MEDIA の値を変えられる．"""
    setting = {**MEDIA[name], **changed}
    n, origin, _ = grid(spacing)
    x, z = fd.node_positions(n, spacing, origin, kind)
    if setting['shape'] is None or setting['strength'] == 0:
        return np.zeros((n, n))
    field = sample(base_spectrum(setting['shape'], setting['correlation'], seed), n, (x[0] + BOX / 2, z[0] + BOX / 2))
    limit = CLIP * setting['strength']
    return limit * np.tanh(setting['strength'] * field / limit) * cover(x, z)


def medium(name, seed, spacing=SPACING, **changed):
    """差分法に渡す媒質．"""
    xi = {kind: fluctuation(name, seed, kind, spacing, **changed) for kind in fd.OFFSETS}
    rigid = lambda value: UNIT.rho * UNIT.vs ** 2 * np.exp((BIRCH + 2) * value)
    ratio = (UNIT.vp / UNIT.vs) ** 2 - 2
    return fd.Model(UNIT.rho * np.exp(BIRCH * xi['vx']), UNIT.rho * np.exp(BIRCH * xi['vz']), ratio * rigid(xi['normal']),
                    rigid(xi['normal']), rigid(xi['shear']))


def stations(seed):
    """観測点の (x, z, 円の番号)．validation.envelope_data.receivers と同じ並べ方（クラックがないので，除く点はない）．"""
    rng = np.random.default_rng(1000 + seed)
    xs, zs, rings = [], [], []
    for i, (radius, count) in enumerate(data.RINGS.items()):
        angle = 2 * np.pi * (np.arange(count) + rng.uniform()) / count
        xs.append(radius * np.cos(angle))
        zs.append(radius * np.sin(angle))
        rings.append(np.full(count, i))
    return np.concatenate(xs), np.concatenate(zs), np.concatenate(rings)


def analytic(x, z):
    """一様な母岩での応答（変位）．形は (周波数, 震源, 成分, 点)．"""
    sources = [data.SOURCES[key] for key in SOURCES]
    return np.array([[s.displacement(Medium.at(UNIT, w), x, z) for s in sources] for w in data.OMEGA], complex)


def responses(name, seed, spacing=SPACING, **changed):
    """差分法で求めた，周波数ごとの応答（変位）．形は (周波数, 震源, 成分, 点)．ほかに観測点と，計算の記録を返す．

    速度の波形に exp(-虚部 × 時刻) の重みを掛けてフーリエ変換し，震源の時間関数の同じ変換で割る．
    """
    n, origin, where = grid(spacing)
    model = medium(name, seed, spacing, **changed)
    dt = fd.time_step(model, spacing)
    steps = int(np.ceil((6 * PULSE + data.WINDOW) / dt))
    when = dt * (np.arange(steps) + 0.5)
    rate = np.exp(-(when - 6 * PULSE) ** 2 / (2 * PULSE ** 2))
    x, z, ring = stations(seed)
    drive = fd.spectrum(when, rate, data.OMEGA)
    found = []
    for moment in SOURCES.values():
        t, vx, vz = fd.simulate(model, spacing, dt, steps, origin, (where, moment), rate, (x, z), layer=LAYER)
        # 速度の変換 ÷ モーメントの時間微分の変換 が，単位のモーメントに対する変位の応答になる
        found.append(np.array([fd.spectrum(t, vx, data.OMEGA), fd.spectrum(t, vz, data.OMEGA)]) / drive[None, :, None])
    xi = fluctuation(name, seed, 'vx', spacing, **changed)
    inside = cover(*fd.node_positions(n, spacing, origin, 'vx')) == 1
    notes = dict(spacing=spacing, time_step=dt, steps=steps, deviation=float(xi[inside].std()) if inside.any() else 0.0,
                 slowest=float(np.exp(xi.min())), fastest=float(np.exp(xi.max())))
    return np.array(found).transpose(2, 0, 1, 3), (x, z, ring), notes, xi[::4, ::4].astype(np.float32)


def _one_medium(task):
    name, seed = task
    start = time.time()
    total, (x, z, ring), notes, picture = responses(name, seed)
    plain = analytic(x, z)
    np.savez(data.FOLDER / f'{name}_{seed}.npz', omega=data.OMEGA, x=x, z=z, ring=ring, incident=plain,
             scattered=total - plain, crack_x=np.zeros(0), crack_z=np.zeros(0), crack_angle=np.zeros(0),
             crack_half_length=np.zeros(0), fluctuation=picture, picture_step=4 * notes['spacing'], **notes)
    return name, seed, notes, time.time() - start


def run(workers, names=RANDOM):
    data.FOLDER.mkdir(parents=True, exist_ok=True)
    tasks = [(name, seed) for seed in data.SEEDS for name in names if not (data.FOLDER / f'{name}_{seed}.npz').exists()]
    for name, seed, notes, spent in run_many(_one_medium, tasks, workers):
        print(f"{name} {seed}：ゆらぎの標準偏差 {notes['deviation']:.3f}，速度の倍率 {notes['slowest']:.2f}–{notes['fastest']:.2f}，"
              f"Δt {notes['time_step']:.4f}，{notes['steps']} 歩，{spent:.0f} 秒", flush=True)


# ---- 差分法の検算 ------------------------------------------------------------------------

def check():
    """一様な媒質で，差分法の応答と包絡線を解析解と比べる．"""
    path = data.FOLDER / 'uniform_1.npz'
    if not path.exists():
        print(f'一様な媒質の計算：{_one_medium(("uniform", 1))[3]:.0f} 秒', flush=True)
    saved = dict(np.load(path))
    plain, total = saved['incident'], saved['incident'] + saved['scattered']
    print(f"一様な媒質．格子間隔 {float(saved['spacing']):g}，Δt {float(saved['time_step']):.4f}，{int(saved['steps'])} 歩")
    print('応答の相対誤差（帯域の重みを掛けた 2 乗平均の平方根）と，振幅の比（差分法 ÷ 解析解）．円の半径ごと')
    for k, source in enumerate(SOURCES):
        for band in data.BANDS:
            weight = (data.band_weight(data.OMEGA, band) * np.abs(data.OMEGA))[:, None, None]
            line = []
            for i, radius in enumerate(data.RINGS):
                a, b = (weight * v[:, k][:, :, saved['ring'] == i] for v in (total, plain))
                line.append(f'{np.sqrt((np.abs(a - b) ** 2).sum() / (np.abs(b) ** 2).sum()):.3f}'
                            f'（{np.sqrt((np.abs(a) ** 2).sum() / (np.abs(b) ** 2).sum()):.3f}）')
            print(f'  {source:9s} {band:6s} ' + '  '.join(line))
    seeds = data.SEEDS
    try:
        data.SEEDS = (1,)
        print('包絡線（エネルギー密度）．差分法 ÷ 解析解の対数の，直達波の窓での平均と，窓のあとのエネルギーの割合')
        for source in SOURCES:
            for band in data.BANDS:
                d = data.observed('uniform', band, source)
                length = two_stage.duration(one_stage.main_pulse(d))
                arrival = d['radii'] / (UNIT.vp if source == 'explosion' else UNIT.vs)
                line = []
                for i in range(len(d['radii'])):
                    near = abs(d['time'] - arrival[i]) <= length
                    after = d['time'] > d['radii'][i] / UNIT.vs + 2 * length
                    line.append(f"{np.log(d['energy'][i][near].sum() / d['homogeneous'][i][near].sum()):+.3f}"
                                f"（{d['energy'][i][after].sum() / d['energy'][i].sum():.1e}，"
                                f"解析解 {d['homogeneous'][i][after].sum() / d['homogeneous'][i].sum():.1e}）")
                print(f'  {source:9s} {band:6s} ' + '  '.join(line))
    finally:
        data.SEEDS = seeds


# ---- 解析 -------------------------------------------------------------------------------

def layout_ratios(case, source='couple'):
    """配置ごとの，全体の波 ÷ 媒質が一様なときの波．形は (配置, 円, 周波数)．

    断層型の震源では接線成分（S波），爆発の震源では動径成分（P波）を使う．周波数と円ごとに，全体の波を，媒質が
    一様なときの波に射影した比（複素数）を求める．
    """
    k = list(data.SOURCES).index(source)
    ratios = []
    for saved in data.load(case):
        angle = np.arctan2(saved['z'], saved['x'])
        turn = (-np.sin(angle), np.cos(angle)) if source == 'couple' else (np.cos(angle), np.sin(angle))
        part = lambda field: field[:, k, 0] * turn[0] + field[:, k, 1] * turn[1]              # (周波数, 点)
        plain, total = part(saved['incident']), part(saved['incident'] + saved['scattered'])
        rings = [saved['ring'] == i for i in range(len(data.RINGS))]
        ratios.append([(np.conj(plain[:, ring]) * total[:, ring]).sum(1) / (np.abs(plain[:, ring]) ** 2).sum(1)
                       for ring in rings])
    return np.array(ratios)


def coherent(case, source='couple'):
    """平均的な波（観測点と配置について平均した波）÷ 媒質が一様なときの波．形は (円, 周波数)．"""
    return layout_ratios(case, source).mean(0)


def band_frequencies(band):
    """平均的な波の当てはめに使う周波数：(data.OMEGA の中で使うものの印, その角周波数, 重み（合計 1）)．"""
    weight = (data.band_weight(data.OMEGA, band) * data.OMEGA.real) ** 2
    used = weight > 1e-3 * weight.max()
    return used, data.OMEGA[used], weight[used] / weight[used].sum()


def mean_wave(case, source='couple', ratio=None):
    """平均的な波の速度，散乱の平均自由行程，最も内側の円での振幅（媒質が一様なときとの比）．帯域ごと．

    coherent の比に exp((i ω Δs - γ)(r - INNER)) を当てはめる（Δs は遅さの増分，γ は振幅の減る割合．帯域の中では
    一定とする）．複素数のまま差の 2 乗和を最小にするので，平均的な波が小さくなった遠くの円の位相には左右されない．
    ratio を渡すと，coherent の代わりにその比（形は同じ）を使う．配置を抜いた平均や，理論の波から作った比に使う．
    """
    ratio = coherent(case, source) if ratio is None else ratio
    reach = np.array(list(data.RINGS))[:, None] - INNER
    speed0 = UNIT.vs if source == 'couple' else UNIT.vp
    out = {}
    for band in data.BANDS:
        used, omega, share = band_frequencies(band)

        def gap(p):
            return (share * np.abs(ratio[:, used] - np.exp((1j * omega * p[0] - np.exp(p[1])) * reach)) ** 2).sum()

        tries = [minimize(gap, [slow / speed0, np.log(rate)], method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-12))
                 for slow in (0.0, 0.03, 0.08, 0.15) for rate in (0.02, 0.1, 0.4)]
        slow, rate = min(tries, key=lambda result: result.fun).x
        out[band] = (float(1 / (1 / speed0 + slow)), float(0.5 / np.exp(rate)), float(np.exp(-np.exp(rate) * reach[0, 0])))
    return out


def shear_speeds(waves, plain=UNIT.vs):
    """第 1 段階に渡す S波の速度．帯域ごとの平均的な波の速度を使う．

    平均的な波が最も内側の円に届く前に小さくなって測れない帯域（振幅が SEEN より小さい）では，一つ低い帯域の値を使う
    （最も低い帯域で測れなければ，母岩の速度 plain）．P波の速度を決めるときは，P波の平均的な波と，母岩の P波速度を渡す．
    """
    speeds, last = {}, plain
    for band in data.BANDS:
        speed, _, size = waves[band]
        last = speed if size >= SEEN else last
        speeds[band] = last
    return speeds


def born(name, deviation, omega):
    """スカラー波の 1 回散乱の近似（ボルン近似）による概算．戻り値は帯域ごとの (S波の散乱の平均自由行程, 輸送平均自由行程)．

    速度だけが exp(ξ) 倍にゆらぐスカラー波では，向き θ へ散乱される割合は，単位の長さあたり k^3 P(2k sin(θ/2)) / 2π に
    なる（k は波数，P は ξ のパワースペクトル）．密度のゆらぎ，P波との変換，スペクトルの細かい側を落としたことと
    頭打ちの影響は入れていない．差分法の結果と桁が合うかを見るための値である．
    """
    shape, a = MEDIA[name]['shape'], MEDIA[name]['correlation']
    theta = (np.arange(7200) + 0.5) * 2 * np.pi / 7200
    k = np.asarray(omega)[:, None] / UNIT.vs
    m = 2 * k * np.sin(theta / 2)
    power = np.pi * a ** 2 * np.exp(-(a * m) ** 2 / 4) if shape == 'gauss' else 2 * np.pi * a ** 2 / (1 + (a * m) ** 2) ** 1.5
    rate = deviation ** 2 * k ** 3 * power / (2 * np.pi)
    step = theta[1] - theta[0]
    return 1 / (rate.sum(1) * step), 1 / ((rate * (1 - np.cos(theta))).sum(1) * step)


def stage_one(case, speeds, each=True):
    """第 1 段階（従来の解析）．戻り値は ({帯域: 配列 (行, 4)}, 帯域の代表の角周波数)．

    配列の列は 平均自由行程，吸収の強さ，振幅，残差．行は 全部の配置の平均の波形，配置 1 つずつ（each が偽なら平均だけ）．
    """
    out, omega = {}, []
    for band in data.BANDS:
        together, parts = two_stage.per_seed(case, band)
        rows = [two_stage.fit(two_stage.transfer_model, d, d['energy'], speeds[band], (2.0, 6.0, 20.0))
                for d in [together, *(parts if each else [])]]
        out[band] = np.array([(path, 1 / lasting, size, rest) for path, lasting, size, rest in rows])
        omega.append(one_stage.band_omega(together).mean())
    return out, np.array(omega)


def stage_two(paths, omega, speeds):
    """第 2 段階．中身ごとに，最もよく合う (半長, 密度, 差)．paths の形は (行, 帯域)．値はどれも行ごとの配列．"""
    speed = np.array([speeds[band] for band in data.BANDS])
    out = {}
    for short, name in resampling.ASSUMED.items():
        table = resampling.on_grid(Cracks(load_table()[name]), omega, speed)
        i, j, gap = resampling.lowest(resampling.gaps(table, paths))
        out[short] = (two_stage.HALVES[i], two_stage.DENSITIES[j], gap)
    return out


def one_stage_misfits(saved, case):
    """一段階の方法の残差．one_stage.misfits と同じ計算を，爆発と断層型の震源だけで行う．

    戻り値は 2 つ．{(震源の組, 仮定した中身): 配列 (1 + 配置の数, 半長, 密度)} と，それを帯域と震源に分けた
    {(帯域, 震源, 仮定した中身): 同じ形の配列}（どちらも対数の差の 2 乗平均の平方根）．先頭が全部の配置の平均の波形に対する値．
    """
    squares = {}
    for band in data.BANDS:
        seen = {}
        for source in SOURCES:
            together, each = two_stage.per_seed(case, band, source)
            seen[source] = ({**together, 'band': band}, [{**d, 'band': band} for d in each])
        length = two_stage.duration(seen[two_stage.SOURCE][0])
        for source, (together, each) in seen.items():
            use = one_stage.fit_window(together, length)
            for name in one_stage.FILLINGS:
                model = one_stage.Candidates(saved, name, together, use)
                squares[band, source, name] = np.array([model.misfit(d['energy']) for d in [together, *each]])
    found = {(label, name): np.sqrt(np.mean([squares[band, source, name] for band in data.BANDS
                                             for source in one_stage.COMBINATIONS[label]], 0))
             for label in CRITERIA for name in one_stage.FILLINGS}
    return found, {key: np.sqrt(value) for key, value in squares.items()}


def judged(value, fine, poor):
    """fine 以下なら「合う」，poor 以上なら「合わない」，その間は「区別は弱い」．"""
    return '合う' if value <= fine else '合わない' if value >= poor else '区別は弱い'


def verdict(value, label):
    return judged(value, *CRITERIA[label])


def _write(path, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows({k: (f'{v:.6f}' if isinstance(v, float) else v) for k, v in row.items()} for row in rows)


def solve(cases=(*RANDOM, *data.CASES)):
    """ランダム媒質とクラックの合成波形を，同じ手順で，二段階と一段階の方法で解く．

    結果は results/random_medium.csv（第 2 段階と一段階），results/random_medium_stage1.csv（第 1 段階），
    results/random_medium_bands.csv（一段階で最もよく合うモデルの残差を，帯域と震源に分けたもの）に書く．
    """
    table = one_stage.table()
    rows, firsts, bands = [], [], []
    for case in cases:
        waves = {source: mean_wave(case, source) for source in SOURCES}
        speeds = shear_speeds(waves['couple'])
        print(f'=== {case}')
        for source, wave in (('couple', 'S波'), ('explosion', 'P波')):
            print(f'  平均的な波，{wave}：速度 ' + ' '.join(f'{waves[source][band][0]:.3f}' for band in data.BANDS)
                  + '，散乱の平均自由行程 ' + ' '.join(f'{waves[source][band][1]:.1f}' for band in data.BANDS)
                  + '，最も内側の円での振幅 ' + ' '.join(f'{waves[source][band][2]:.2f}' for band in data.BANDS))
        first, omega = stage_one(case, speeds)
        plain, _ = stage_one(case, {band: UNIT.vs for band in data.BANDS}, each=False)
        paths = np.array([first[band][:, 0] for band in data.BANDS]).T                      # (行, 帯域)
        print('  第 1 段階：使った S波の速度 ' + ' '.join(f'{speeds[band]:.3f}' for band in data.BANDS)
              + '，平均自由行程 ' + ' '.join(f'{v:.2f}' for v in paths[0])
              + '（速度を母岩の値にすると ' + ' '.join(f'{plain[band][0, 0]:.2f}' for band in data.BANDS) + '）')
        print('            配置ごとの平均自由行程 ' + ' / '.join(' '.join(f'{v:.1f}' for v in row) for row in paths[1:]))
        print('            吸収の強さ ' + ' '.join(f'{first[band][0, 1]:.4f}' for band in data.BANDS)
              + '，振幅 ' + ' '.join(f'{first[band][0, 2]:.2f}' for band in data.BANDS)
              + '，残差 ' + ' '.join(f'{first[band][0, 3]:.3f}' for band in data.BANDS)
              + '（配置ごとの平均 ' + ' '.join(f'{first[band][1:, 3].mean():.3f}' for band in data.BANDS) + '）')
        rough = None
        if case in RANDOM:
            rough = born(case, float(np.mean([saved['deviation'] for saved in data.load(case)])), omega)
            print('  スカラー波のボルン近似による概算：S波の散乱の平均自由行程 ' + ' '.join(f'{v:.1f}' for v in rough[0])
                  + '，輸送平均自由行程 ' + ' '.join(f'{v:.1f}' for v in rough[1]))
        for k, band in enumerate(data.BANDS):
            firsts.append(dict(case=case, band=band, omega=float(omega[k]), speed=speeds[band], mean_wave_speed=waves['couple'][band][0],
                               mean_wave_size=waves['couple'][band][2], path=first[band][0, 0], path_low=first[band][1:, 0].min(),
                               path_mean=first[band][1:, 0].mean(), path_high=first[band][1:, 0].max(),
                               absorption=first[band][0, 1], amplitude=first[band][0, 2], residual=first[band][0, 3],
                               residual_each=first[band][1:, 3].mean(), path_matrix_speed=plain[band][0, 0],
                               mean_wave_path=waves['couple'][band][1],
                               born_path=float(rough[0][k]) if rough else '', born_transport=float(rough[1][k]) if rough else ''))
        for short, (half, density, gap) in stage_two(paths, omega, speeds).items():
            fits = '合う' if gap[0] <= TOLERANCE else '合わない'
            print(f'  第 2 段階，仮定 {short:6s}：半長 {half[0]:.2f}，密度 {density[0]:.3f}，差 {gap[0]:.3f}（{fits}）'
                  '｜配置ごとの差 ' + ' '.join(f'{v:.2f}' for v in gap[1:]))
            rows.append(dict(case=case, method='two_stage', sources='couple', assumed=short, half=half[0], density=density[0],
                             misfit=gap[0], each_low=gap[1:].min(), each_mean=gap[1:].mean(), each_high=gap[1:].max(),
                             edge='', verdict=fits, **{f'layout_{seed}': float(v) for seed, v in zip(data.SEEDS, gap[1:])}))
        found, parts = one_stage_misfits(table, case)
        for label in CRITERIA:
            lowest = min(found[label, name][0].min() for name in one_stage.FILLINGS)
            print(f'  一段階，震源 {label}：最小の残差 {lowest:.3f} → {verdict(lowest, label)}'
                  f'（基準：{CRITERIA[label][0]} 以下で合う，{CRITERIA[label][1]} 以上で合わない）')
            for name in one_stage.FILLINGS:
                grids = found[label, name]
                half, density, value, edge = one_stage.best(grids[0])
                each = np.array([one_stage.best(grid)[2] for grid in grids[1:]])
                print(f'      仮定 {name:6s}：半長 {half:.2f}，密度 {density:.3f}，残差 {value:.3f}{"（探した範囲の端）" if edge else ""}'
                      f'｜配置ごとの残差 {each.mean():.3f}（{each.min():.3f}–{each.max():.3f}）')
                rows.append(dict(case=case, method='one_stage', sources=label, assumed=name, half=half, density=density,
                                 misfit=value, each_low=each.min(), each_mean=each.mean(), each_high=each.max(),
                                 edge='yes' if edge else '', verdict=verdict(value, label),
                                 **{f'layout_{seed}': float(v) for seed, v in zip(data.SEEDS, each)}))
        label = 'explosion+couple'
        print(f'  一段階，震源 {label}：最もよく合うモデルの残差を帯域（低い，中間，高い）に分けると')
        for name in one_stage.FILLINGS:
            i, j = np.unravel_index(np.argmin(found[label, name][0]), found[label, name][0].shape)
            print(f'      仮定 {name:6s}：' + '｜'.join(
                f'{source} ' + ' '.join(f'{parts[band, source, name][0][i, j]:.3f}' for band in data.BANDS) for source in SOURCES))
            bands += [dict(case=case, sources=label, assumed=name, source=source, band=band,
                           misfit=float(parts[band, source, name][0][i, j])) for source in SOURCES for band in data.BANDS]
    _write(SOLVED, rows)
    _write(SOLVED.with_name('random_medium_stage1.csv'), firsts)
    _write(SOLVED.with_name('random_medium_bands.csv'), bands)
    return rows, firsts


# ---- 第 2 段階に，直達波の減衰の比を加える --------------------------------------------------

def ratio_stage(case, speeds, fast, paths, omega, blast_share=1.0):
    """直達波の減衰の比 P ÷ S を加えた第 2 段階（resampling.two_stage_rows で，比をモデルの包絡線と比べる場合と同じ計算）．

    speeds と fast は，帯域ごとの S波と P波の速度（窓の位置と，比の計算に使う）．paths は第 1 段階の平均自由行程 (行, 帯域)．
    戻り値は (測った比 (行, 帯域), {仮定した中身: 辞書})．行は paths と同じ（全部の配置の平均の波形，配置 1 つずつ）．
    辞書の値は行ごとの配列で，
      half, density, gap                    : 平均自由行程だけを使ったときの最もよく合う組と，そのときの差
      ratio_gap                             : その組での，比の差（帯域についての最大）
      joint_half, joint_density, joint_gap  : 平均自由行程と比の両方を使ったときの最もよく合う組と，そのときの差
      model                                 : 両方を使って選んだ組での，モデルの比 (行, 帯域)
    """
    theory = np.array([[omega[k], speeds[band], fast[band], np.nan] for k, band in enumerate(data.BANDS)])
    measured, modelled = resampling.window_ratios(case, theory, blast_share)
    measured, rows = measured[:len(paths)], np.arange(len(paths))
    tables, out = load_table(), {}
    for short, name in resampling.ASSUMED.items():
        by_path = resampling.gaps(resampling.on_grid(Cracks(tables[name]), omega, theory[:, 1]), paths)
        by_ratio = resampling.gaps(modelled[short], measured)
        i, j, gap = resampling.lowest(by_path)
        p, q, joint = resampling.lowest(np.maximum(by_path, by_ratio))
        out[short] = dict(half=two_stage.HALVES[i], density=two_stage.DENSITIES[j], gap=gap, ratio_gap=by_ratio[rows, i, j],
                          joint_half=two_stage.HALVES[p], joint_density=two_stage.DENSITIES[q], joint_gap=joint,
                          model=modelled[short][p, q])
    return measured, out


def window_paths(case, speeds, fast):
    """直達波の窓の全エネルギーが距離とともに減る割合から求めた，見かけの平均自由行程．(S波, P波) で，それぞれ帯域ごと．

    全部の配置の平均の波形での値．S波は断層型の震源，P波は爆発の震源で測る（resampling.window_ratios と同じ測り方）．
    """
    out = []
    for source, speed in (('couple', speeds), ('explosion', fast)):
        both = [two_stage.per_seed(case, band, source)[0] for band in data.BANDS]
        out.append([float(resampling.decay_path(d['radii'], resampling.window_energy(d, d['energy'], speed[band])))
                    for d, band in zip(both, data.BANDS)])
    return out


def joint_limits(reference):
    """ratio の判定の基準 (合うとみなす上限, 合わないとみなす下限)．決め方は冒頭の説明のとおり．

    reference は {クラックの合成波形: {仮定した中身: 全部の配置の平均の波形での，両方を使った差}}．
    """
    fine = max(reference[case][case] for case in WRONG)
    poor = min(reference[case][name] for case, names in WRONG.items() for name in names)
    return fine, poor


def kind(name):
    """中身の種類．空とガス入りは区別できないので，1 つにまとめる．"""
    return 'liquid' if name == 'liquid' else 'dry or gas'


def one_stage_choice(case):
    """一段階の方法（爆発と断層型の両方）で残差が最も小さい中身．先頭が全部の配置の平均の波形，あとは配置 1 つずつ．

    solve が書いた results/random_medium.csv から読む．
    """
    with open(SOLVED, newline='') as f:
        mine = [row for row in csv.DictReader(f)
                if (row['case'], row['method'], row['sources']) == (case, 'one_stage', 'explosion+couple')]
    return [min(mine, key=lambda row: float(row[column]))['assumed']
            for column in ('misfit', *(f'layout_{seed}' for seed in data.SEEDS))]


def ratio(cases=(*data.CASES, *RANDOM)):
    """第 2 段階に直達波の減衰の比を加えて，クラックの合成波形とランダム媒質を同じ手順で解く．

    クラックの合成波形を先に解き，その値から判定の基準を求めてから，ランダム媒質を解く．結果は
    results/random_medium_ratio.csv（中身の仮定ごとの差）と results/random_medium_ratio_measured.csv（測った比）に書く．
    """
    cases = (*data.CASES, *(case for case in cases if case not in data.CASES))      # 基準を決めるので，クラックを先にする
    found, seen, limits = {}, [], None
    for case in cases:
        if limits is None and all(name in found for name in data.CASES):
            limits = joint_limits({name: {short: float(r['joint_gap'][0]) for short, r in found[name][BLAST_SHARES[0]].items()}
                                   for name in data.CASES})
            print(f'判定の基準（クラックの合成波形から）：両方を使った差が {limits[0]:.3f} 以下で合う，{limits[1]:.3f} 以上で合わない')
        waves = {source: mean_wave(case, source) for source in SOURCES}
        speeds, fast = shear_speeds(waves['couple']), shear_speeds(waves['explosion'], UNIT.vp)
        first, omega = stage_one(case, speeds)
        paths = np.array([first[band][:, 0] for band in data.BANDS]).T
        rough = [waves['explosion'][band][0] / waves['couple'][band][0] * waves['couple'][band][1] / waves['explosion'][band][1]
                 for band in data.BANDS]
        found[case] = {}
        for share in BLAST_SHARES:
            measured, found[case][share] = ratio_stage(case, speeds, fast, paths, omega, share)
        print(f'=== {case}')
        print('  窓に使った速度：S波 ' + ' '.join(f'{speeds[band]:.3f}' for band in data.BANDS)
              + '，P波 ' + ' '.join(f'{fast[band]:.3f}' for band in data.BANDS))
        print('  測った比（帯域の低い順）：' + ' '.join(f'{v:.2f}' for v in measured[0]) + '｜配置ごと '
              + ' '.join(f'{low:.2f}–{high:.2f}' for low, high in zip(np.nanmin(measured[1:], 0), np.nanmax(measured[1:], 0)))
              + '｜平均的な波の減衰の比（概算） ' + ' '.join(f'{v:.2f}' for v in rough))
        inside = window_paths(case, speeds, fast)
        plain = [[waves[source][band][1] for band in data.BANDS] for source in ('couple', 'explosion')]
        print('  直達波の窓での見かけの平均自由行程：S波 ' + ' '.join(f'{v:.1f}' for v in inside[0])
              + '，P波 ' + ' '.join(f'{v:.1f}' for v in inside[1]) + '（平均的な波の散乱の平均自由行程：S波 '
              + ' '.join(f'{v:.1f}' for v in plain[0]) + '，P波 ' + ' '.join(f'{v:.1f}' for v in plain[1]) + '）')
        labels = ['all', *(f'layout_{seed}' for seed in data.SEEDS)]
        seen += [dict(case=case, row=label, **{band: float(v) for band, v in zip(data.BANDS, values)})
                 for label, values in zip(labels, measured)]
        seen += [dict(case=case, row=label, **{band: float(v) for band, v in zip(data.BANDS, values)})
                 for label, values in (('mean_wave', rough), ('window_path_S', inside[0]), ('window_path_P', inside[1]),
                                       ('mean_wave_path_S', plain[0]), ('mean_wave_path_P', plain[1]))]
        for share in BLAST_SHARES:
            print(f'  モデルの爆発の P波の割合 {share:g}：')
            for short, r in found[case][share].items():
                print(f"      仮定 {short:6s}：平均自由行程だけ 半長 {r['half'][0]:.2f} 密度 {r['density'][0]:.3f}"
                      f"（差 {r['gap'][0]:.3f}，その組での比の差 {r['ratio_gap'][0]:.3f}）｜比も使う 半長 {r['joint_half'][0]:.2f} "
                      f"密度 {r['joint_density'][0]:.3f} 差 {r['joint_gap'][0]:.3f}（モデルの比 "
                      + ' '.join(f'{v:.2f}' for v in r['model'][0]) + '）｜配置ごとの差 '
                      + ' '.join(f'{v:.2f}' for v in r['joint_gap'][1:]))
    if limits is None:
        limits = joint_limits({name: {short: float(r['joint_gap'][0]) for short, r in found[name][BLAST_SHARES[0]].items()}
                               for name in data.CASES})
        print(f'判定の基準（クラックの合成波形から）：両方を使った差が {limits[0]:.3f} 以下で合う，{limits[1]:.3f} 以上で合わない')
    rows = []
    print('--- まとめ（配置 6 通りの平均の波形．かっこの中は配置 1 つずつ）')
    for case in cases:
        single = one_stage_choice(case)
        for share in BLAST_SHARES:
            group = found[case][share]
            joint = np.array([r['joint_gap'] for r in group.values()])                    # (中身, 行)
            chosen = [list(group)[k] for k in joint.argmin(0)]
            same = [kind(a) == kind(b) for a, b in zip(chosen, single)]
            lowest = joint.min(0)
            outcome = judged(lowest[0], *limits)
            note = '' if share == BLAST_SHARES[0] else '（参考）'
            print(f'  {case:11s} P波の割合 {share:g}{note}：差の最小値 {lowest[0]:.3f} → {outcome}（{lowest[1:].min():.2f}–{lowest[1:].max():.2f}）'
                  f'｜選ばれた中身 {chosen[0]}，一段階では {single[0]} → {"同じ種類" if same[0] else "食い違う"}'
                  f'（配置ごと：{" ".join(chosen[1:])}｜一段階 {" ".join(single[1:])}｜同じ種類 {sum(same[1:])}/{len(same) - 1}）')
            for k, (short, r) in enumerate(group.items()):
                rows.append(dict(case=case, p_share=share, assumed=short,
                                 **{f'measured_{band}': float(v) for band, v in zip(data.BANDS, measured_of(seen, case))},
                                 **{f'model_{band}': float(v) for band, v in zip(data.BANDS, r['model'][0])},
                                 half=float(r['half'][0]), density=float(r['density'][0]), gap=float(r['gap'][0]),
                                 ratio_gap=float(r['ratio_gap'][0]), joint_half=float(r['joint_half'][0]),
                                 joint_density=float(r['joint_density'][0]), joint_gap=float(r['joint_gap'][0]),
                                 each_low=float(r['joint_gap'][1:].min()), each_mean=float(r['joint_gap'][1:].mean()),
                                 each_high=float(r['joint_gap'][1:].max()), chosen_all=int(chosen[0] == short),
                                 chosen_layouts=sum(name == short for name in chosen[1:]),
                                 one_stage_chosen=int(single[0] == short), fine=limits[0], poor=limits[1],
                                 lowest=float(lowest[0]), verdict=outcome, same_kind=int(same[0]), same_kind_layouts=sum(same[1:]),
                                 **{f'layout_{seed}': float(v) for seed, v in zip(data.SEEDS, r['joint_gap'][1:])}))
    _write(RATIOS, rows)
    _write(RATIOS.with_name('random_medium_ratio_measured.csv'), seen)
    return rows, limits


def measured_of(seen, case):
    """seen の中の，全部の配置の平均の波形で測った比（帯域ごと）．"""
    row = next(row for row in seen if row['case'] == case and row['row'] == 'all')
    return [row[band] for band in data.BANDS]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('check', 'run', 'solve', 'ratio'))
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    {'check': check, 'run': lambda: run(args.workers), 'solve': solve, 'ratio': ratio}[args.command]()
