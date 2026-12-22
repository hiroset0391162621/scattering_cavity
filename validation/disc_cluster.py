"""3 次元のクラック群（円盤状のクラック数十枚）の波形と包絡線を，境界積分法と差分法で計算して比べる．
同じ震源と観測点で，速度と密度がランダムにゆらぐ媒質（クラックなし）の波形も，差分法で作る．

    python3 -m validation.disc_cluster layout                # クラックの並び（密度，隙間）と，計算の大きさ
    python3 -m validation.disc_cluster exact --workers 3     # 境界積分法．周波数ごとに解いて保存する（できた分は残る）
    python3 -m validation.disc_cluster grid --workers 3      # 差分法（クラックなし，クラック 3 種類，ランダム媒質）
    python3 -m validation.disc_cluster table                 # 2 つの方法の比較と，図に使う波形と包絡線（results/disc_cluster*.csv）
    python3 -m validation.disc_cluster accuracy              # 境界積分法の確認（エネルギーの釣り合いと，次数と積分点を増やした解との差）
    python3 -m validation.disc_cluster alone                 # クラックどうしの相互作用を入れない解との比較
    python3 -m validation.disc_cluster small                 # クラック 3 枚の小さい並びでの，2 つの方法の比較
    python3 -m validation.disc_cluster shrink                # 差分法のクラックの半径を少し変えたときの変化（粗い格子）
    python3 -m validation.disc_cluster strength              # ランダム媒質のゆらぎの強さを変えた計算（粗い格子）

モデル：半径 SPHERE の球の中に中心を持つ COUNT 枚のクラック（半径 1，向きはランダム）．互いに交わらず，隙間は GAP 以上
（差分法で，1 つの箱を 2 枚のクラックが通らないようにする）．震源は球の中心に置いた点の力（向き FORCE，波形はリッカー），
観測点は，クラックの外側の半径 DISTANCE の球面上の RECEIVERS 点．中身は 3 通り（FILLINGS）：空，ガス（開口にばねが働く．
C = 1），液体（開口が変化せず，面に沿うずれは自由）．

境界積分法（validation/disc_many.py）は，虚部 DAMPING を持つ角周波数ごとに解いて，足し合わせて波形にする．差分法
（validation/rotated_grid.py）は，半径あたりの格子の数を SIZES の 3 通りに変える．差分法は力を 27 個の格子点に分けて
加えるので，境界積分法でも同じ 27 個の力を使った解を作り，それと比べる（震源の広がりは格子ごとに違う）．
観測点の座標は SNAP の倍数にそろえてあり，どの格子でも格子点になる．

ランダム媒質（MEDIA）は，validation/random_medium.py（2 次元）と同じ作り方を 3 次元にしたもの：P波速度と S波速度が
exp(ξ) 倍，密度が exp(0.8 ξ) 倍で，ξ の自己相関は指数関数型かガウス型．ゆらぎは，クラックを置いた球と同じ範囲に与える．

単位は，クラックの半径，母岩の S波速度，密度を 1 とする．
"""
import argparse
import contextlib
import csv
import os
import time
from functools import lru_cache
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np

from crackscatter import Dry, KawaharaYamashita
from crackscatter.meanwave import run_many
from validation import disc_many as dm
from validation.disc import GAS, UNIT
from validation.disc_grid import directions
from validation.disc_point import force_displacement
from validation.rotated_grid import Model, put_crack, simulate, spectrum, spread_force, time_step

RESULTS = Path(__file__).parent / 'results'
FOLDER = RESULTS / 'disc_cluster'
COUNT, SPHERE, SEED = 40, 4.5, 1            # クラックの枚数，中心を置く球の半径，並びを決める乱数
GAP, CLEAR = 0.4, 0.75                      # クラックどうしの隙間の下限と，震源からクラックまでの距離の下限
FORCE = np.array([0.50, 0.60, -0.62]) / np.linalg.norm([0.50, 0.60, -0.62])
DISTANCE, RECEIVERS, SNAP = 6.5, 48, 0.25   # 観測点を置く球面の半径と点数，座標をそろえる刻み
HALF, LAYER = 7.0, 12                       # 差分法の，吸収境界の内側の領域の半分の幅と，吸収境界の厚さ（格子の数）
END = 36.0                                  # 計算する時間
PEAK, DELAY = 2.0, 3.2                      # 震源の波形（リッカー）の中心の角周波数と，中心の時刻
DAMPING = 3.0 / END                         # 角周波数の虚部
TOP, PERIOD = 3.5 * PEAK, 2 * END           # 足し合わせる角周波数の上限と，足し合わせで波形が繰り返す周期
FILLINGS = {'dry': Dry(), 'gas': GAS, 'liquid': KawaharaYamashita()}
SIZES = (8, 12, 16)                         # 差分法の，半径あたりの格子の数
SPREADS = (0,) + SIZES                      # 境界積分法で使う震源：0 は 1 点の力，ほかは，その格子で 27 個に分けた力
BANDS = {'low': (0.7, 1.4), 'middle': (1.4, 2.8), 'high': (2.8, 5.6)}
# 帯域の端をなめらかに落とす幅（オクターブ）．0.5 にすると，重みは帯域の中心で 1，端で 0.5，隣の帯域の中心で 0 になる．
# 端を急に落とすと，帯域に分けた直達波が時間方向に長く尾を引き，コーダに重なる
EDGE = 0.5
# ランダム媒質：スペクトルの形（フォン・カルマン型の次数 κ．0.5 が指数関数型．'gauss' はガウス型），相関距離，ゆらぎの標準偏差．
# 標準偏差は，コーダの大きさ（全帯域，時刻 CODA の平均）が空のクラック群と同じになるように，粗い格子（8 格子）で
# 0.1，0.2，0.3 を試した結果から内挿して決めた
MEDIA = {'exponential': dict(shape=0.5, correlation=1.0, strength=0.26),
         'gaussian': dict(shape='gauss', correlation=1.0, strength=0.24)}
BOX, BASE = 16.0, 96                        # ゆらぎの場の周期と，場を決める乱数の格子の点数（格子間隔によらず同じ場になる）
CUT = (0.6, 0.4)                            # この波長の間で，ゆらぎのスペクトルをなめらかに 0 に落とす
CLIP, BIRCH = 2.5, 0.8                      # ゆらぎを頭打ちにする値 ÷ 標準偏差，密度のゆらぎ ÷ 速度のゆらぎ
COVER, HOLE = (4.5, 5.5), (0.5, 1.0)        # ゆらぎを 0 に落とす範囲（領域の端と，震源のまわり）
CRACKED = tuple(FILLINGS)
SHOWN = SIZES[-1]                           # 図と，媒質どうしの比較に使う差分法の格子
PLAN = ([(cells, medium) for cells in SIZES for medium in ('none',) + CRACKED]
        + [(cells, medium) for cells in SIZES[1:] for medium in MEDIA])
SAMPLE = 0.05                               # 保存する波形と包絡線の時間の刻み
TRIAL = (0.1, 0.2, 0.3)                     # ランダム媒質のゆらぎの標準偏差を決めるために試した値
SHRUNK = (0.97, 0.94)                       # 差分法のクラックの半径を変えて感度を見るときの，半径の値
CHECKED = (1.0, 2.0, 4.0)                   # 境界積分法の確認（accuracy）に使う角周波数
FINER = ((2.0, 8), (1.0, 12), (0.3, 16), (0.0, 24))     # そのときの細かい積分点（disc_many.LEVELS と同じ形）
# クラック 3 枚の小さい並び（small）の設定
SMALL = dict(COUNT=3, SPHERE=1.8, DISTANCE=3.5, SNAP=0.5, HALF=4.0, END=12.0, DAMPING=0.25, PERIOD=24.0,
             SIZES=(6, 8, 12, 16), SPREADS=(0, 6, 8, 12, 16))
# 直達波が通り過ぎたあとの波（コーダ）の大きさを測る時間の範囲．低い帯域に分けた直達波は時刻 18 ごろまで続くので，その後にする
CODA = (20.0, 32.0)
EARLY = (12.0, 18.0)                        # 直達波が通り過ぎた直後の時間の範囲（全帯域の包絡線では，直達波は時刻 12 ごろに終わる）


@contextlib.contextmanager
def setting(**changed):
    """このモジュールの定数を一時的に変える（小さい並びでの確認に使う）．"""
    kept = {name: globals()[name] for name in changed}
    globals().update(changed)
    try:
        yield
    finally:
        globals().update(kept)


# ---------------------------------------------------------------- 配置

@lru_cache
def _placed(seed, count, sphere, gap, clear):
    rng = np.random.default_rng(seed)
    centres, normals, axes = [], [], []
    while len(centres) < count:
        way, normal = rng.normal(size=3), rng.normal(size=3)
        centre = sphere * rng.uniform() ** (1 / 3) * way / np.linalg.norm(way)
        normal /= np.linalg.norm(normal)
        frame = dm.frames(normal)[0]
        if dm.to_disc(np.zeros((1, 3)), centre, normal)[0] < clear:
            continue
        near = [k for k, c in enumerate(centres) if np.linalg.norm(c - centre) < 2 + gap]
        if any(dm.intersects(centre, normal, centres[k][None], normals[k][None])[0]
               or dm.gap(centre, frame, centres[k], axes[k]) < gap for k in near):
            continue
        centres.append(centre)
        normals.append(normal)
        axes.append(frame)
    return np.array(centres), np.array(normals)


def discs():
    """クラックの中心と法線．向きはランダムで，互いに交わらず，隙間は GAP 以上，震源（原点）から CLEAR 以上離れている．"""
    return _placed(SEED, COUNT, SPHERE, GAP, CLEAR)


def receivers():
    """観測点の位置．球面上にほぼ一様に並べ，座標を SNAP の倍数にそろえる．"""
    return np.unique(np.round(DISTANCE * directions(RECEIVERS) / SNAP) * SNAP, axis=0)


def sources(cells):
    """震源の力の位置と大きさ．cells が 0 なら原点の 1 点，そうでなければ，その格子で 27 個の格子点に分けたもの．"""
    if cells == 0:
        return np.zeros((1, 3)), FORCE[None]
    offsets, forces = spread_force(np.zeros(3, int), FORCE)
    return offsets / cells, forces


def source_series(when):
    tau = PEAK / 2 * (when - DELAY)
    return (1 - 2 * tau ** 2) * np.exp(-tau ** 2)


def layout():
    """クラックの並びと，計算の大きさを表示する．"""
    centres, normals = discs()
    axes = dm.frames(normals)
    gaps = np.array([dm.gap(centres[i], axes[i], centres[j], axes[j])
                     for i in range(COUNT) for j in range(i + 1, COUNT) if np.linalg.norm(centres[i] - centres[j]) < 4])
    nearest = np.full(COUNT, np.inf)
    for i in range(COUNT):
        for j in range(COUNT):
            if i != j and np.linalg.norm(centres[i] - centres[j]) < 4:
                nearest[i] = min(nearest[i], dm.gap(centres[i], axes[i], centres[j], axes[j]))
    reach = max(np.sqrt(c @ c + 1 + 2 * np.linalg.norm(c - (c @ n) * n)) for c, n in zip(centres, normals))
    print(f'クラック {COUNT} 枚，中心は半径 {SPHERE} の球の中．密度（枚数 × 半径³ ÷ 球の体積） {COUNT / (4 / 3 * np.pi * SPHERE ** 3):.3f}')
    print(f'原点から最も遠いクラックの縁まで {reach:.2f}，震源から最も近いクラックまで '
          f'{min(dm.to_disc(np.zeros((1, 3)), c, n)[0] for c, n in zip(centres, normals)):.2f}')
    print(f'隙間：最小 {gaps.min():.3f}．隣との隙間が 0.5 未満のクラック {np.mean(nearest < 0.5):.0%}，1 未満 {np.mean(nearest < 1):.0%}')
    points = receivers()
    print(f'観測点 {len(points)} 点，原点からの距離 {np.linalg.norm(points, axis=1).min():.2f}–{np.linalg.norm(points, axis=1).max():.2f}')
    omega, step = tones()
    print(f'境界積分法：角周波数 {len(omega)} 個（間隔 {step:.4f}，虚部 {DAMPING:.4f}）．未知数は '
          + '，'.join(f'{w.real:.1f} で {3 * COUNT * len(dm.functions(max(int(np.ceil(abs(w))) + dm.PAD, dm.LEAST))[0])}'
                      for w in omega[[0, len(omega) // 2, -1]]))
    for cells in SIZES:
        n = grid_of(cells)['n']
        print(f'差分法：半径あたり {cells} 格子で {n}³ = {n ** 3 / 1e6:.1f} 百万個の箱，'
              f'{int(np.ceil(END / (0.8 / cells / UNIT.vp)))} 歩')
    from crackscatter import Family, disc
    density, values = COUNT / (4 / 3 * np.pi * SPHERE ** 3), np.array([1.0, 2.0, 4.0])
    print('理論（crackscatter.disc）での，この密度の S波の平均自由行程（かっこ内は輸送平均自由行程）．'
          'S波の波数 × 半径が ' + '，'.join(f'{v:g}' for v in values) + ' のとき')
    for name, filling in FILLINGS.items():
        cracks = Family(density=density, length=2.0, filling=filling)
        free = disc.coherent_wave(UNIT, cracks, values / (2 * np.pi)).S.mean_free_path
        carried = disc.energy_transport(UNIT, cracks, values / (2 * np.pi)).S.transport_mean_free_path
        print(f'  {name:8s}' + '   '.join(f'{a:6.2f}（{b:.2f}）' for a, b in zip(free, carried)))


# ---------------------------------------------------------------- 周波数と波形の行き来

def tones():
    """波形を作るのに使う角周波数（虚部は DAMPING）と，その間隔．"""
    step = 2 * np.pi / PERIOD
    return step * (np.arange(int(TOP / step)) + 0.5) + 1j * DAMPING, step


def from_tones(values, when, real=True):
    """角周波数ごとの値（先頭の軸）を足し合わせて，時刻 when の波形にする．real が False なら解析信号（絶対値が包絡線）．"""
    omega, step = tones()
    out = (np.exp(-1j * np.outer(when, omega)) @ values.reshape(len(omega), -1)).reshape(len(when), *values.shape[1:])
    return (out.real if real else out) * step / np.pi


def to_tones(when, traces):
    """波形（先頭の軸が時刻）を，tones の角周波数ごとの値に直す．"""
    return spectrum(when, traces, tones()[0])


def passing(band):
    """帯域 band（BANDS の名前）を通す重み（角周波数ごと）．端の両側 EDGE オクターブの幅で，なめらかに落とす．"""
    low, high = BANDS[band]
    away = np.abs(np.log2(tones()[0].real / np.sqrt(low * high))) - np.log2(high / low) / 2
    return np.cos(np.pi / 2 * np.clip(away / (2 * EDGE) + 0.5, 0.0, 1.0)) ** 2


def envelope(values, when, band=None):
    """包絡線：速度の 3 成分の解析信号の絶対値の 2 乗の和を，観測点について平均したもの．values は角周波数ごとの値．"""
    if band is not None:
        values = values * passing(band)[:, None, None]
    return (np.abs(from_tones(values, when, real=False)) ** 2).sum(2).mean(1)


# ---------------------------------------------------------------- 境界積分法

def tone_path(index):
    return FOLDER / f'exact_{index:03d}.npz'


def solve_tone(index, quiet=False):
    """角周波数 1 つについて，観測点での変位（力の大きさ 1）を求めて保存する．

    direct は母岩だけのときの変位，FILLINGS の名前のものは散乱波の変位．形は (震源の種類 SPREADS, 観測点, 3)．
    """
    start = time.perf_counter()
    omega = tones()[0][index]
    kp, ks = UNIT.wavenumbers(omega)
    centres, normals = discs()
    points = receivers()
    system = dm.Coupled(centres, normals, kp, ks)
    pushes = [sources(cells) for cells in SPREADS]
    load = np.stack([system.load(where, force) for where, force in pushes], 1)
    out = dict(direct=np.array([sum(force_displacement(points - s, f, kp, ks) for s, f in zip(where, force))
                                for where, force in pushes]))
    for name, filling in FILLINGS.items():
        found = system.solve(load, filling.springs(UNIT, omega, 1.0), filling.opens)
        out[name] = np.array([system.radiate(found[:, k], points) for k in range(len(SPREADS))])
    FOLDER.mkdir(parents=True, exist_ok=True)
    np.savez(tone_path(index), omega=omega, unknowns=len(load), **out)
    if not quiet:
        print(f'  角周波数 {omega.real:.3f}（未知数 {len(load)}）：{time.perf_counter() - start:.0f} 秒', flush=True)
    return index


def exact(workers=3):
    waiting = [k for k in range(len(tones()[0])) if not tone_path(k).exists()]
    print(f'{len(waiting)} 個の角周波数')
    run_many(solve_tone, waiting[::-1], workers)                    # 時間のかかる高い周波数から


def exact_tones(medium, cells=0):
    """境界積分法の解：観測点での速度 ÷ 震源の波形（角周波数ごと）．medium は 'none'（母岩だけ）か FILLINGS の名前．

    cells は震源の種類（SPREADS）．形は (角周波数, 観測点, 3)．
    """
    omega, which = tones()[0], SPREADS.index(cells)
    saved = [np.load(tone_path(k)) for k in range(len(omega))]
    u = np.array([s['direct'][which] + (s[medium][which] if medium != 'none' else 0.0) for s in saved])
    return -1j * omega[:, None, None] * u


def shaped(values, when, series):
    """角周波数ごとの解（力の大きさ 1）に，震源の波形 series（時刻 n Δt での値）のスペクトルを掛ける．"""
    return values * spectrum((when[1] - when[0]) * np.arange(len(series)), series, tones()[0])[:, None, None]


# ---------------------------------------------------------------- 差分法

def grid_of(cells):
    """格子の上の配置．原点（震源）は格子点に置く．"""
    n = 2 * (int(round(HALF * cells)) + LAYER)
    origin = n // 2
    nodes, forces = spread_force(np.full(3, origin), FORCE)
    return dict(h=1.0 / cells, n=n, origin=origin, nodes=nodes, forces=forces,
                receivers=origin + np.round(receivers() * cells).astype(int))


def base_spectrum(shape, correlation, seed=SEED):
    """ゆらぎの場（標準偏差 1）のフーリエ係数．形は (BASE, BASE, BASE)．乱数は seed と形で決まり，格子間隔によらない．"""
    rng = np.random.default_rng([seed, 0 if shape == 'gauss' else int(round(1000 * shape))])
    m = 2 * np.pi * np.fft.fftfreq(BASE, BOX / BASE)
    m = np.sqrt(m[:, None, None] ** 2 + m[None, :, None] ** 2 + m[None, None, :] ** 2)
    power = np.exp(-(correlation * m) ** 2 / 4) if shape == 'gauss' else (1 + (correlation * m) ** 2) ** -(shape + 1.5)
    first, last = (2 * np.pi / wavelength for wavelength in CUT)
    taper = np.cos(np.pi / 2 * np.clip((m - first) / (last - first), 0, 1))
    found = np.fft.fftn(rng.standard_normal((BASE,) * 3)) * np.sqrt(power) * taper
    found[0, 0, 0] = 0.0
    return found / np.sqrt((np.abs(found) ** 2).sum() / BASE ** 6)


def fluctuation(name, cells, **changed):
    """箱の中心でのゆらぎ ξ．形は (n, n, n)．changed で MEDIA の値を変えられる．"""
    setting = {**MEDIA[name], **changed}
    spot = grid_of(cells)
    count = int(round(BOX * cells))                                  # 場の 1 周期に入る箱の数
    if count < BASE:
        raise ValueError('格子が粗すぎます（場の 1 周期に BASE 個以上の箱が要る）')
    k = np.fft.fftfreq(BASE, 1 / BASE).astype(int)
    turn = np.exp(2j * np.pi * k * 0.5 / count)                      # 箱の中心は，格子点から半格子ずれている
    padded = np.zeros((count,) * 3, complex)
    at = k % count
    padded[np.ix_(at, at, at)] = (base_spectrum(setting['shape'], setting['correlation'])
                                  * turn[:, None, None] * turn[None, :, None] * turn[None, None, :])
    field = np.fft.ifftn(padded).real * (count / BASE) ** 3
    index = (np.arange(spot['n']) - spot['origin']) % count
    field = field[np.ix_(index, index, index)]
    x = (np.arange(spot['n']) - spot['origin'] + 0.5) / cells
    r = np.sqrt(x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2)
    rise = lambda start, end: np.sin(np.pi / 2 * np.clip((r - start) / (end - start), 0, 1)) ** 2
    limit = CLIP * setting['strength']
    return limit * np.tanh(setting['strength'] * field / limit) * rise(*HOLE) * (1 - rise(*COVER))


def build(cells, medium, value=None):
    """差分法に渡す媒質．medium は 'none'，FILLINGS の名前（クラック群），MEDIA の名前（ランダム媒質）．

    value を与えると，クラック群では半径を，ランダム媒質ではゆらぎの標準偏差を，その値に変える（感度を見る計算に使う）．
    """
    spot = grid_of(cells)
    shape = (spot['n'],) * 3
    if medium in MEDIA:
        xi = fluctuation(medium, cells, **({} if value is None else dict(strength=value)))
        rigid = (UNIT.rho * UNIT.vs ** 2 * np.exp((BIRCH + 2) * xi)).astype(np.float32)
        return Model((UNIT.rho * np.exp(BIRCH * xi)).astype(np.float32), ((UNIT.vp / UNIT.vs) ** 2 - 2) * rigid, rigid)
    model = Model.uniform(shape, UNIT)
    if medium != 'none':
        filling = FILLINGS[medium]
        spring = filling.springs(UNIT, 1.0, 1.0)[0] if filling.opens else 0.0
        centres, normals = discs()
        for centre, normal in zip(centres, normals):
            put_crack(model, spot['h'], spot['h'] * spot['origin'] + centre, normal, 1.0 if value is None else value,
                      'dry' if filling.opens else 'liquid', spring=spring)
        if len(np.unique(model.cells)) != len(model.cells):
            raise RuntimeError('1 つの箱を 2 枚のクラックが通っています')
    return model


def grid_path(task):
    return FOLDER / ('grid_' + '_'.join(f'{v:g}' if isinstance(v, float) else str(v) for v in task) + '.npz')


def compute(task, quiet=False):
    """差分法の計算を 1 つ行い，観測点での速度を保存する．

    task は (半径あたりの格子の数, 媒質)．3 つ目に値を加えると，build の value として渡す．
    """
    cells, medium = task[:2]
    start = time.perf_counter()
    spot = grid_of(cells)
    model = build(*task)
    dt = time_step(model, spot['h'])
    steps = int(np.ceil(END / dt))
    series = source_series(dt * np.arange(steps))
    when, seen = simulate(model, spot['h'], dt, steps, spot['nodes'], spot['forces'], series, spot['receivers'],
                          layer=LAYER, shift=PEAK / 2)
    FOLDER.mkdir(parents=True, exist_ok=True)
    np.savez(grid_path(task), time=when, seen=seen, series=series)
    if not quiet:
        print('  格子 {}，{}：{:.0f} 秒'.format(cells, '，'.join(str(v) for v in task[1:]), time.perf_counter() - start),
              flush=True)
    return task


def grid(workers=3):
    waiting = [task for task in PLAN if not grid_path(task).exists()]
    print(f'{len(waiting)} 個の計算')
    run_many(compute, waiting, workers)


# ---------------------------------------------------------------- 比較

def misfit(found, known):
    return float(np.sqrt(((found - known) ** 2).sum() / (known ** 2).sum()))


def compare(cells, medium):
    """差分法と境界積分法の波形（観測点での速度）の比較．

    戻り値は (全体の波形の食い違い, 散乱波の食い違い, 散乱波のエネルギーの比 差分法 ÷ 境界積分法)．食い違いは，差の 2 乗和を
    境界積分法の 2 乗和で割ったものの平方根（全部の観測点，成分，時刻）．散乱波は，クラックのある計算とない計算の差．
    """
    base, run = np.load(grid_path((cells, 'none'))), np.load(grid_path((cells, medium)))
    when, series = base['time'], base['series']
    whole = from_tones(shaped(exact_tones(medium, cells), when, series), when)
    plain = from_tones(shaped(exact_tones('none', cells), when, series), when)
    scattered = run['seen'].astype(float) - base['seen']
    return (misfit(run['seen'].astype(float), whole), misfit(scattered, whole - plain),
            float((scattered ** 2).sum() / ((whole - plain) ** 2).sum()))


def grid_tones(cells, medium, *value):
    """差分法の波形（観測点での速度）を，角周波数ごとの値に直したもの．"""
    run = np.load(grid_path((cells, medium, *value)))
    return to_tones(run['time'], run['seen'].astype(float))


def exact_shaped(medium, cells):
    """境界積分法の解に，格子 cells の差分法と同じ震源（27 個に分けた力と，同じ時間刻みの波形）を使ったもの．"""
    base = np.load(grid_path((cells, 'none')))
    return shaped(exact_tones(medium, cells), base['time'], base['series'])


def chosen():
    """図に示す波形の選び方．戻り値は {名前: (観測点の番号, 成分の向き)}．

    axis は力の向きに最も近い観測点，side は力に垂直な向きに最も近い観測点．radial は震源から見た動径方向，across は，
    力と動径方向を含む面の中で動径方向に垂直な向き．母岩だけなら，axis_radial は P波，side_across は S波が主で，
    axis_across と side_radial の直達波は小さい（axis の観測点は力の向きから少しずれているので，axis_across には S波が少し現れる）．
    """
    way = receivers() / np.linalg.norm(receivers(), axis=1)[:, None]
    along = way @ FORCE
    out = {}
    for name, k in (('axis', int(np.argmax(along))), ('side', int(np.argmin(np.abs(along))))):
        across = FORCE - along[k] * way[k]
        out[f'{name}_radial'], out[f'{name}_across'] = (k, way[k]), (k, across / np.linalg.norm(across))
    return out


def sampled():
    return SAMPLE * np.arange(int(round(END / SAMPLE)) + 1)


def band_energy(values, band=None):
    """角周波数ごとの値を波形に戻したときの，2 乗の和（全部の観測点，成分，時刻）．band を与えると，その帯域だけ．"""
    if band is not None:
        values = values * passing(band)[:, None, None]
    return float((from_tones(values, sampled()) ** 2).sum())


def coda(values, band=None, window=None):
    """包絡線を，時間の範囲 window（省くと CODA）で平均したもの．"""
    when = sampled()
    first, last = window or CODA
    use = (when >= first) & (when <= last)
    return float(envelope(values, when[use], band).mean())


def decay(values, band=None):
    """包絡線が 1/e になる時間．CODA の範囲で，包絡線の対数に直線をあてはめて求める．"""
    when = sampled()
    use = (when >= CODA[0]) & (when <= CODA[1])
    return float(-1 / np.polyfit(when[use], np.log(envelope(values, when[use], band)), 1)[0])


def table(workers=None):
    """2 つの方法の比較と，媒質ごとの波形の要約を表示し，図に使う波形と包絡線とあわせて results/ に保存する．"""
    when = sampled()
    have = lambda cells, medium: grid_path((cells, medium)).exists() and grid_path((cells, 'none')).exists()
    rows = []
    print('差分法と境界積分法の波形の比較（観測点での速度．全部の観測点，成分，時刻）')
    print('中身      格子   全体の食い違い  散乱波の食い違い  散乱波のエネルギー 差分法 ÷ 境界積分法（全帯域，低，中，高）'
          '  コーダ 差分法 ÷ 境界積分法（全帯域，低，中，高）')
    for medium in CRACKED:
        for cells in SIZES:
            if not have(cells, medium):
                continue
            whole, scattered, energy = compare(cells, medium)
            found = grid_tones(cells, medium) - grid_tones(cells, 'none')
            known = exact_shaped(medium, cells) - exact_shaped('none', cells)
            bands = [band_energy(found, band) / band_energy(known, band) for band in BANDS]
            late = [coda(grid_tones(cells, medium), band) / coda(exact_shaped(medium, cells), band)
                    for band in [None] + list(BANDS)]
            rows.append(dict(medium=medium, cells=cells, misfit=round(whole, 4), scattered_misfit=round(scattered, 4),
                             scattered_energy_ratio=round(energy, 4),
                             **{f'scattered_energy_ratio_{band}': round(v, 4) for band, v in zip(BANDS, bands)},
                             coda_ratio=round(late[0], 4),
                             **{f'coda_ratio_{band}': round(v, 4) for band, v in zip(BANDS, late[1:])}))
            print(f'{medium:8s} {cells:4d} {whole:12.3f} {scattered:14.3f}       {energy:8.3f}'
                  + ''.join(f'{v:8.3f}' for v in bands) + '    ' + ''.join(f'{v:8.3f}' for v in late))
    for cells in SIZES:
        if grid_path((cells, 'none')).exists():
            base = np.load(grid_path((cells, 'none')))
            plain = from_tones(exact_shaped('none', cells), base['time'])
            print(f'クラックなし，格子 {cells}：直達波の食い違い {misfit(base["seen"].astype(float), plain):.3f}，'
                  f'エネルギーの比 {(base["seen"].astype(float) ** 2).sum() / (plain ** 2).sum():.3f}')
    if rows:
        _write('disc_cluster.csv', rows)

    # 媒質ごとの要約：包絡線の最大値，コーダの大きさ，散乱波のエネルギー．どれも，同じ震源（その格子で 27 個に分けた力）を
    # 使った，母岩だけの境界積分法の解を基準にする
    # 方法の名前は，exact8 が「格子 8 の差分法と同じ震源を使った境界積分法」，grid8 が「格子 8 の差分法」
    values = {}                                                         # (媒質, 方法) → 角周波数ごとの値
    for cells in SIZES:
        if not grid_path((cells, 'none')).exists():
            continue
        for medium in ('none',) + CRACKED:
            values[medium, f'exact{cells}'] = exact_shaped(medium, cells)
        for medium in ('none',) + CRACKED + tuple(MEDIA):
            if grid_path((cells, medium)).exists():
                values[medium, f'grid{cells}'] = grid_tones(cells, medium)
    if ('none', f'exact{SHOWN}') not in values:
        return
    names = [None] + list(BANDS)
    source = {f'{kind}{cells}': cells for cells in SIZES for kind in ('exact', 'grid')}        # 方法 → 震源を分けた格子
    tops = {cells: {band: envelope(values['none', f'exact{cells}'], when, band).max() for band in names}
            for cells in SIZES if ('none', f'exact{cells}') in values}
    wholes = {cells: {band: band_energy(values['none', f'exact{cells}'], band) for band in names} for cells in tops}
    print(f'\n媒質ごとの要約（同じ震源での母岩だけの解を基準にした値．帯域は 全，低，中，高．コーダは時刻 {CODA[0]:g}–{CODA[1]:g} の平均，'
          f'直達波の直後は時刻 {EARLY[0]:g}–{EARLY[1]:g} の平均）')
    print('媒質          方法     包絡線の最大値                 コーダ ÷ 母岩だけの最大値           散乱波のエネルギー ÷ 母岩だけの波'
          '   コーダが 1/e になる時間       最大になる時刻の遅れ      直達波の直後 ÷ 母岩だけの最大値')
    summary = []
    for (medium, method), found in values.items():
        if medium == 'none':
            continue
        base = values['none', method]
        top, whole = tops[source[method]], wholes[source[method]]
        peak = [envelope(found, when, band).max() / top[band] for band in names]
        late = [coda(found, band) / top[band] for band in names]
        part = [band_energy(found - base, band) / whole[band] for band in names]
        fall = [decay(found, band) for band in names]
        # 最大になる時刻の遅れは，同じ方法で計算した母岩だけの場合との差（差分法の数値分散による遅れを除くため）
        lag = [when[np.argmax(envelope(found, when, band))] - when[np.argmax(envelope(base, when, band))] for band in names]
        soon = [coda(found, band, EARLY) / top[band] for band in names]
        for band, a, b, c, d, e, f in zip(['all'] + list(BANDS), peak, late, part, fall, lag, soon):
            summary.append(dict(medium=medium, method=method, band=band, peak=round(a, 4), coda=float(f'{b:.4g}'),
                                scattered_energy=round(c, 4), decay_time=round(d, 3), peak_delay=round(float(e), 3),
                                early=float(f'{f:.4g}')))
        print(f'{medium:12s} {method:8s}' + ''.join(f'{v:7.3f}' for v in peak) + '   '
              + ''.join(f'{v:9.2e}' for v in late) + '   ' + ''.join(f'{v:7.3f}' for v in part) + '   '
              + ''.join(f'{v:6.2f}' for v in fall) + '   ' + ''.join(f'{v:6.2f}' for v in lag) + '   '
              + ''.join(f'{v:9.2e}' for v in soon))
    _write('disc_cluster_summary.csv', summary)

    # 図に使う波形と包絡線
    picks = chosen()
    traces, covers = [dict(time=round(t, 4)) for t in when], [dict(time=round(t, 4)) for t in when]
    scale = np.sqrt(tops[SHOWN][None])                                  # 母岩だけの包絡線の最大値の平方根で割る
    for (medium, method), found in values.items():
        if method not in (f'exact{SHOWN}', f'grid{SHOWN}'):
            continue
        series = from_tones(found, when)
        for name, (k, way) in picks.items():
            for row, v in zip(traces, series[:, k] @ way / scale):
                row[f'{medium}_{method}_{name}'] = float(f'{v:.5g}')
    for (medium, method), found in values.items():
        for band in names:
            for row, v in zip(covers, envelope(found, when, band) / tops[source[method]][band]):
                row[f'{medium}_{method}_{band or "all"}'] = float(f'{v:.4g}')
    _write('disc_cluster_waveform.csv', traces)
    _write('disc_cluster_envelope.csv', covers)


def _write(name, rows):
    with open(RESULTS / name, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- 補助の計算

def accuracy(workers=None):
    """境界積分法の確認を，実際の並びで行う．

    (1) エネルギーの釣り合い：震源の波がクラックの面でした仕事と，遠くへ出ていく散乱波のエネルギーの比（1 になるはず．
    相互作用の行列と，散乱波の計算が合っているかを見る．展開の打ち切りの誤差は，この比には現れない）．
    (2) 展開の最高次を 2 つ上げ，積分点を FINER に増やした解との差（観測点での散乱波の変位．最大の差 ÷ 最大の値）．

    戻り値は [(角周波数, (1) の比の並び, (2) の差の並び)]．並びは FILLINGS の順．
    """
    centres, normals = discs()
    points = receivers()
    where, force = sources(0)
    nodes, weights = np.polynomial.legendre.leggauss(40)
    phi = 2 * np.pi * (np.arange(80) + 0.5) / 80
    sine = np.sqrt(1 - nodes ** 2)
    ways = np.stack([np.outer(sine, np.cos(phi)), np.outer(sine, np.sin(phi)), np.outer(nodes, np.ones(80))], -1).reshape(-1, 3)
    solid = np.repeat(weights * 2 * np.pi / 80, 80)
    far = 5000.0
    print('角周波数   未知数（既定，細かい）   仕事に対する散乱波のエネルギー（空，ガス，液体）   細かい解との差（空，ガス，液体）')
    rows = []
    for omega in CHECKED:
        kp, ks = UNIT.wavenumbers(omega)
        rough = dm.Coupled(centres, normals, kp, ks)
        fine = dm.Coupled(centres, normals, kp, ks, highest=rough.highest + 2, levels=FINER)
        load, finer = rough.load(where, force), fine.load(where, force, radial=24)
        balance, change = [], []
        for filling in FILLINGS.values():
            springs = filling.springs(UNIT, omega, 1.0)
            found = rough.solve(load, springs, filling.opens)
            u = rough.radiate(found, far * ways)
            along = np.einsum('ia,ia->i', u, ways)
            across = u - along[:, None] * ways
            flux = omega ** 2 / 2 * far ** 2 * (solid * (UNIT.vp / UNIT.vs * np.abs(along) ** 2
                                                         + np.einsum('ia,ia->i', across, across.conj()).real)).sum()
            balance.append(flux / (omega / 2 * np.imag(rough.work(found, load))))
            seen = rough.radiate(found, points)
            known = fine.radiate(fine.solve(finer, springs, filling.opens), points, radial=20)
            change.append(np.abs(seen - known).max() / np.abs(known).max())
        rows.append((omega, balance, change))
        print(f'{omega:6.1f} {len(load):10d} {len(finer):7d}          ' + ' '.join(f'{v:.6f}' for v in balance)
              + '          ' + ' '.join(f'{v:.1e}' for v in change), flush=True)
    return rows


def separate(cells):
    """クラックどうしの相互作用を入れない解（1 枚ずつの散乱の和）．観測点での速度 ÷ 震源の波形（角周波数ごと）．

    戻り値は {中身: 値}．値の形は (角周波数, 観測点, 3) で，母岩だけの波を含む（exact_tones と同じ）．
    """
    centres, normals = discs()
    points = receivers()
    where, force = sources(cells)
    omega = tones()[0]
    out = {name: [] for name in FILLINGS}
    for w in omega:
        kp, ks = UNIT.wavenumbers(w)
        system = dm.Coupled(centres, normals, kp, ks, levels=())
        width = 3 * system.size
        load = system.load(where, force).reshape(system.count, width).T
        for name, filling in FILLINGS.items():
            keep = np.arange(width) if filling.opens else np.arange(system.size, width)
            found = np.zeros_like(load)
            found[keep] = np.linalg.solve(system.own(filling.springs(UNIT, w, 1.0))[np.ix_(keep, keep)], load[keep])
            out[name].append(system.radiate(found.T.ravel(), points))
    plain = exact_tones('none', cells)
    return {name: plain - 1j * omega[:, None, None] * np.array(found) for name, found in out.items()}


def alone(workers=None):
    """クラックどうしの相互作用を入れない解を作り，相互作用を入れた解（どちらも境界積分法）と，差分法の波形と比べる．"""
    cells = SHOWN
    path = FOLDER / f'separate_{cells}.npz'
    if not path.exists():
        np.savez(path, **separate(cells))
    base = np.load(grid_path((cells, 'none')))
    when, series = base['time'], base['series']
    plain = shaped(exact_tones('none', cells), when, series)
    top = envelope(plain, sampled()).max()
    names = [None] + list(BANDS)
    print('相互作用を入れない解（なし）と入れた解（あり）．散乱波は，母岩だけの波との差')
    print('中身      散乱波の食い違い   散乱波のエネルギー なし ÷ あり（全帯域，低，中，高）   コーダ なし ÷ あり'
          '   包絡線の最大値（なし，あり）   差分法の散乱波との食い違い（あり，なし）')
    for name in CRACKED:
        full, single = shaped(exact_tones(name, cells), when, series), shaped(np.load(path)[name], when, series)
        text = (f'{name:8s} {misfit(from_tones(single - plain, when), from_tones(full - plain, when)):10.3f}          '
                + ''.join(f'{band_energy(single - plain, band) / band_energy(full - plain, band):8.3f}' for band in names)
                + f'          {coda(single) / coda(full):8.3f}'
                + f'          {envelope(single, sampled()).max() / top:6.3f} {envelope(full, sampled()).max() / top:6.3f}')
        if grid_path((cells, name)).exists():
            seen = np.load(grid_path((cells, name)))['seen'].astype(float) - base['seen']
            text += (f'          {misfit(seen, from_tones(full - plain, when)):6.3f}'
                     f' {misfit(seen, from_tones(single - plain, when)):6.3f}')
        print(text)


def small(workers=None):
    """クラック 3 枚の小さい並びで，差分法の格子を変えて境界積分法と比べる．相互作用を入れない解とも比べる．"""
    with setting(FOLDER=FOLDER / 'small', **SMALL):
        FOLDER.mkdir(parents=True, exist_ok=True)
        for index in range(len(tones()[0])):
            if not tone_path(index).exists():
                solve_tone(index, quiet=True)
        print(f'クラック {COUNT} 枚（中心は半径 {SPHERE} の球の中），観測点は半径 {DISTANCE} の球面')
        print('格子   直達波の食い違い   中身      全体の食い違い  散乱波の食い違い  散乱波のエネルギー（差分法 ÷ 境界積分法）'
              '  相互作用を入れない解と差分法の食い違い')
        for cells in SIZES:
            for medium in ('none',) + CRACKED:
                if not grid_path((cells, medium)).exists():
                    compute((cells, medium), quiet=True)
            base = np.load(grid_path((cells, 'none')))
            when, series = base['time'], base['series']
            plain = from_tones(shaped(exact_tones('none', cells), when, series), when)
            single = separate(cells)
            for medium in CRACKED:
                whole, scattered, energy = compare(cells, medium)
                seen = np.load(grid_path((cells, medium)))['seen'].astype(float) - base['seen']
                apart = misfit(seen, from_tones(shaped(single[medium], when, series), when) - plain)
                print(f'{cells:4d} {misfit(base["seen"].astype(float), plain):12.3f}         {medium:8s} {whole:10.3f} '
                      f'{scattered:14.3f} {energy:18.3f} {apart:26.3f}')


def _need(*tasks):
    missing = [task for task in tasks if not grid_path(task).exists()]
    if missing or not all(tone_path(k).exists() for k in range(len(tones()[0]))):
        raise SystemExit('先に exact と grid を実行してください')


def shrink(workers=3):
    """差分法（最も粗い格子，空のクラック）で，クラックの半径を少し小さくしたときの，散乱波のエネルギーとコーダの変化．

    クラック 1 枚の散乱の強さの誤差が，クラック群のコーダにどれだけ効くかの目安にする．
    """
    cells = SIZES[0]
    _need((cells, 'none'), (cells, 'dry'))
    tasks = [(cells, 'dry', value) for value in SHRUNK]
    run_many(compute, [task for task in tasks if not grid_path(task).exists()], workers)
    plain, direct, known = grid_tones(cells, 'none'), exact_shaped('none', cells), exact_shaped('dry', cells)
    names = [None] + list(BANDS)
    print(f'差分法（半径あたり {cells} 格子，空のクラック）÷ 境界積分法（半径 1）．帯域は 全，低，中，高')
    print('半径     散乱波のエネルギー                  コーダ')
    for task in [(cells, 'dry')] + tasks:
        found = grid_tones(*task)
        print(f'{task[2] if len(task) > 2 else 1.0:5.2f}  '
              + ''.join(f'{band_energy(found - plain, band) / band_energy(known - direct, band):8.3f}' for band in names) + '    '
              + ''.join(f'{coda(found, band) / coda(known, band):8.3f}' for band in names))


def strength(workers=3):
    """ランダム媒質のゆらぎの標準偏差を変えた計算（最も粗い格子）．散乱波のエネルギー，コーダ，包絡線の最大値を，
    クラック群（境界積分法）と比べ，コーダの大きさが空のクラック群と同じになる標準偏差を内挿で求める．"""
    cells = SIZES[0]
    _need((cells, 'none'))
    tasks = [(cells, medium, value) for value in TRIAL for medium in MEDIA]
    run_many(compute, [task for task in tasks if not grid_path(task).exists()], workers)
    when = sampled()
    plain, direct = grid_tones(cells, 'none'), exact_shaped('none', cells)
    names = [None] + list(BANDS)
    top = {band: envelope(direct, when, band).max() for band in names}
    whole = {band: band_energy(direct, band) for band in names}

    def line(label, found, base):
        return (f'{label:18s}' + ''.join(f'{band_energy(found - base, band) / whole[band]:7.3f}' for band in names) + '   '
                + ''.join(f'{coda(found, band) / top[band]:10.2e}' for band in names) + '   '
                + ''.join(f'{envelope(found, when, band).max() / top[band]:7.3f}' for band in names))

    print(f'半径あたり {cells} 格子の差分法（ランダム媒質）と，境界積分法（クラック群）．母岩だけの場合を基準にした値．'
          '帯域は 全，低，中，高')
    print('媒質と標準偏差      散乱波のエネルギー           コーダ ÷ 最大値                            包絡線の最大値')
    late = {}
    for task in tasks:
        found = grid_tones(*task)
        late[task[1:]] = coda(found) / top[None]
        print(line(f'{task[1]} {task[2]:g}', found, plain))
    for medium in CRACKED:
        print(line(medium, exact_shaped(medium, cells), direct))
    aim = coda(exact_shaped('dry', cells)) / top[None]
    for medium in MEDIA:
        levels = np.array([late[medium, value] for value in TRIAL])
        print(f'{medium}：コーダが空のクラック群と同じになる標準偏差（対数での内挿） '
              f'{np.exp(np.interp(np.log(aim), np.log(levels), np.log(TRIAL))):.3f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('command', choices=['layout', 'exact', 'grid', 'table', 'accuracy', 'alone', 'small', 'shrink',
                                            'strength'])
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.command == 'layout':
        layout()
    else:
        {'exact': exact, 'grid': grid, 'table': table, 'accuracy': accuracy, 'alone': alone, 'small': small,
         'shrink': shrink, 'strength': strength}[args.command](args.workers)
