"""円盤状のクラック 1 枚による散乱を差分法（回転食い違い格子）で計算し，厳密な解と比べる．

    python3 -m validation.disc_grid run --workers 3      # 差分法の計算（できた分は残る）
    python3 -m validation.disc_grid run --fine           # 細かい格子（半径あたり 24，32 個）での確認の計算を加える
    python3 -m validation.disc_grid run --gas            # ガスで満たされたクラック（開口にばねが働く）の計算を加える
    python3 -m validation.disc_grid table                # 差分法と厳密な解の比較（results/disc_grid*.csv）
    python3 -m validation.disc_grid radius               # 差分法のクラックに最もよく合う半径
    python3 -m validation.disc_grid slit                 # ずれの分が厳密な解に近づかない原因の見積もり（計算は軽い）

多数のクラックを差分法で計算するときに，半径あたり何個の格子が要るかを決めるための検証である．点の力から出た波を
当て，クラックを囲む球面上の観測点で，クラックのある計算とない計算の差（散乱波）を取り出して，厳密な解
（validation/disc_point.py）と比べる．比べ方は 3 通り：虚部のある角周波数での値（compare．早く着く波に重みがある），
記録の全体を同じ重みで数えた，周波数ごとの値（whole），震源の波形を取り替えた波形そのもの（pulse_fit）．
格子を細かくしたときに厳密な解に近づくかどうかは，面が格子に重なる置き方で，開口の分とずれの分に分けて見る（parts）．

クラックの表し方（WAYS）：
    dry, liquid             : クラックの面が通る箱を，面の両側の食い違いが応力を生まない箱に置き換える
                              （rotated_grid.put_crack）．dry は開口もずれも自由，liquid は面に沿うずれだけが自由．
                              クラックにする範囲の半径を，開口とずれで別々に補正する（rotated_grid.TRIM）
    gas                     : dry と同じ箱で，開口に比例する応力（ばね）を加える．ばねは validation.disc.GAS（C = 1）と同じ
    dry_plain, liquid_plain : 同じ箱だが，範囲の補正をしない（箱の中心が半径 1 以内のものを，そのままクラックにする）
    void                    : 範囲の補正なしで，箱を空隙にする（密度も硬さも 0．Saenger et al. 2004 と同じ表し方）

当て方（LOADS）は 3 通り：どの成分も混ざる general と，クラックの軸の上から法線の向きに押す opening（開口が主），
面に沿う向きに押す slip（ずれが主）．置き方（PLACES）は，震源，観測点，クラックの位置関係を同じにしたまま，全体を
格子に対して回し，中心を格子に対してずらす．aligned，tilted，oblique は補正の値を決めるのに使い，free1 から free3 は
決めた値を確かめるためだけに使う．単位は，クラックの半径，母岩の S波速度，密度を 1 とする．
"""
import argparse
import csv
import os
import time
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np
from scipy.integrate import quad

from crackscatter import Dry, KawaharaYamashita
from crackscatter.meanwave import run_many
from validation.dense_media import UNIT
from validation.disc import GAS
from validation.disc_point import DiscSolution, force_displacement
from validation.rotated_grid import RAMP, TRIM, Model, put_crack, simulate, spectrum, spread_force, time_step

FOLDER = Path(__file__).parent / 'results' / 'disc_grid'
RESULTS = Path(__file__).parent / 'results' / 'disc_grid.csv'
RADII = Path(__file__).parent / 'results' / 'disc_grid_radius.csv'
PULSE_FITS = Path(__file__).parent / 'results' / 'disc_grid_pulse.csv'
PARTS = Path(__file__).parent / 'results' / 'disc_grid_parts.csv'
HALF, LAYER = 3.5, 12                       # 吸収境界の内側の領域の半分の幅と，吸収境界の厚さ（格子の数）
END = 16.0                                  # 計算する時間
PEAK, DELAY = 3.5, 1.8                      # 震源の波形（リッカー）の中心の角周波数と，中心の時刻
DAMPING = 3.0 / END                         # 波形を周波数ごとの値に直すときの，角周波数の虚部（打ち切りの影響を抑える）
FADE = 3.0                                  # 記録の全体を同じ重みで比べるときに，記録の終わりをなめらかに絞る時間
PULSES = (1.4, 2.0, 2.8, PEAK)              # 波形のまま比べるときの，震源の波形の中心の角周波数
REACH = 0.5 * 2 ** (np.arange(15) / 4)      # 比べる周波数（S波の波数 × 半径）．0.5 から 5.7 まで
BANDS = {'low': (0.7, 1.4), 'middle': (1.4, 2.8), 'high': (2.8, 5.6)}
DISTANCE, COUNT = 2.5, 48                   # 観測点を置く球面の半径と点数


def _turn(axis, degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    i, j = [a for a in range(3) if a != axis]
    out = np.eye(3)
    out[i, i], out[i, j], out[j, i], out[j, j] = c, -s, s, c
    return out


def _any_place(seed):
    """乱数で決めた回転と，中心のずれ（格子の幅を単位とする）．"""
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    q[:, 2] *= np.linalg.det(q)
    return q, rng.uniform(0.0, 1.0, 3)


def _on_sphere(polar, around):
    polar, around = np.radians(polar), np.radians(around)
    return np.array([np.sin(polar) * np.cos(around), np.sin(polar) * np.sin(around), np.cos(polar)])


# 当て方：クラックの面を z = 0 としたときの (震源の位置, 力の向き)
LOADS = {'general': (3.0 * _on_sphere(50, 20), np.array([0.50, 0.60, -0.62]) / np.linalg.norm([0.50, 0.60, -0.62])),
         'opening': (np.array([0.0, 0.0, 3.0]), np.array([0.0, 0.0, 1.0])),
         'slip': (np.array([0.0, 0.0, 3.0]), np.array([1.0, 0.0, 0.0]))}
# 置き方：(全体を格子に対して回す回転, クラックの中心の，箱の中心からのずれ)．法線は回転の行列の 3 列目になる
PLACES = {'aligned': (np.eye(3), np.zeros(3)),                              # クラックの面が格子の面に重なる
          'tilted': (_turn(1, -45.0), np.zeros(3)),                         # 1 つの軸のまわりに 45 度
          'oblique': (_turn(2, 25.0) @ _turn(1, -55.0) @ _turn(0, 35.0), np.zeros(3)),      # どの軸にも揃わない
          'free1': _any_place(11), 'free2': _any_place(12), 'free3': _any_place(13)}
STANDARD, FREE = ('aligned', 'tilted', 'oblique'), ('free1', 'free2', 'free3')
# 表し方：(箱の種類, 範囲の補正, 縁の幅)
WAYS = {'dry': ('dry', TRIM, RAMP), 'liquid': ('liquid', TRIM, RAMP),
        'dry_plain': ('dry', (0.0, 0.0), 0.0), 'liquid_plain': ('liquid', (0.0, 0.0), 0.0), 'void': ('void', (0.0, 0.0), 0.0),
        'gas': ('dry', TRIM, RAMP)}
BASIC = ('dry', 'liquid', 'dry_plain', 'liquid_plain', 'void')
# 行う計算：(当て方, 置き方, 表し方, 半径あたりの格子の数)
PLAN = [(('general',), STANDARD, BASIC, (8, 10, 12, 16)),
        (('opening', 'slip'), STANDARD, BASIC, (8, 12)),
        (('general',), FREE, ('dry', 'liquid', 'void'), (8, 10, 12)),
        (('general',), FREE, ('dry_plain', 'liquid_plain'), (8,))]              # 波形の図に使う
# 細かい格子での確認（格子を細かくすると厳密な解に近づくかを見る）．1 つの計算にメモリ 2–4 GB を使う
FINE_PLAN = [(('general',), ('aligned',), ('dry', 'liquid'), (24, 32)),
             (('opening',), ('aligned',), ('liquid',), (24, 32))]
# ガスで満たされたクラック（補正の値は，空と液体入りで決めたものをそのまま使う）
GAS_PLAN = [(('general',), STANDARD + FREE, ('gas',), (8, 12)), (('general',), STANDARD, ('gas',), (16,))]
EXTRA = {'fine': FINE_PLAN, 'gas': GAS_PLAN}
COARSE = 16                                 # 置き方を変えて調べた，最も細かい格子


def directions(count=COUNT):
    """球面上にほぼ一様に並べた向き．"""
    i = np.arange(count) + 0.5
    polar, around = np.arccos(1 - 2 * i / count), np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(polar) * np.cos(around), np.sin(polar) * np.sin(around), np.cos(polar)], 1)


def layout(cells, place, load='general'):
    """格子の上の配置．cells は半径あたりの格子の数．"""
    h = 1.0 / cells
    n = 2 * (int(round(HALF * cells)) + LAYER)
    turn, shift = PLACES[place]
    centre = h * (n // 2 + 0.5 + shift)
    source, force = LOADS[load]
    snap = lambda x: np.round((centre + x @ turn.T) / h).astype(int)
    nodes, forces = spread_force(snap(source), turn @ force)
    return dict(h=h, n=n, centre=centre, turn=turn, nodes=nodes, forces=forces,
                receivers=np.unique(snap(DISTANCE * directions()), axis=0))


def source_series(time):
    tau = PEAK / 2 * (time - DELAY)
    return (1 - 2 * tau ** 2) * np.exp(-tau ** 2)


def build(cells, place, way):
    """媒質と格子間隔．way が 'none' ならクラックを置かない．"""
    spot = layout(cells, place)
    model = Model.uniform((spot['n'],) * 3, UNIT)
    if way != 'none':
        kind, trim, ramp = WAYS[way]
        spring = filling_of(way).springs(UNIT, 1.0, 1.0)[0] if way == 'gas' else 0.0
        put_crack(model, spot['h'], spot['centre'], spot['turn'][:, 2], 1.0, kind, trim, ramp, spring)
    return model, spot['h']


def compute(task):
    """差分法の計算を 1 つ行い，観測点での速度を保存する．task は (格子, 置き方, 表し方, 当て方)．"""
    cells, place, way, load = task
    start = time.perf_counter()
    spot = layout(cells, place, load)
    model, h = build(cells, place, way)
    dt = time_step(model, h)
    steps = int(np.ceil(END / dt))
    series = source_series(dt * np.arange(steps))
    times, seen = simulate(model, h, dt, steps, spot['nodes'], spot['forces'], series, spot['receivers'], layer=LAYER,
                           shift=PEAK / 2)
    FOLDER.mkdir(parents=True, exist_ok=True)
    np.savez(path_of(task), time=times, seen=seen, series=series)
    return task, time.perf_counter() - start


def path_of(task):
    return FOLDER / '{}_{}_{}_{}.npz'.format(*task)


def planned(extra=()):
    """行う計算の並び．extra に 'fine' や 'gas' を入れると，その分（EXTRA）を加える．"""
    tasks = []
    for loads, places, ways, sizes in PLAN + [row for name in extra for row in EXTRA[name]]:
        tasks += [(c, place, way, load) for c in sizes for place in places for load in loads for way in ('none',) + ways]
    return sorted(set(tasks), key=lambda t: (t[0], t[1], t[3], t[2]))


def run(workers, extra=()):
    tasks = [t for t in planned(extra) if not path_of(t).exists()]
    print(f'{len(tasks)} 個の計算')
    for task, spent in run_many(compute, tasks, workers):
        print('  格子 {}，{}，{}，{}：{:.0f} 秒'.format(*task, spent), flush=True)


def transfer(task, omega):
    """観測点での速度 ÷ 震源の波形（周波数ごと）．形は (周波数, 観測点, 3)．"""
    data = np.load(path_of(task))
    dt = data['time'][1] - data['time'][0]
    shape = spectrum(dt * np.arange(len(data['series'])), data['series'], omega)
    return spectrum(data['time'], data['seen'].astype(float), omega) / shape[:, None, None]


def filling_of(way):
    """差分法のクラックと同じ働きをする中身．"""
    return KawaharaYamashita() if way.startswith('liquid') else GAS if way == 'gas' else Dry()


def exact(spot, omega, filling=None, radius=1.0, radial=16):
    """厳密な解の速度（力の大きさ 1）．filling が None なら直達波，そうでなければ散乱波．形は (観測点, 3)．"""
    kp, ks = UNIT.wavenumbers(omega)
    h, turn = spot['h'], spot['turn']
    if filling is None:
        u = sum(force_displacement(h * (spot['receivers'] - node), force, kp, ks)
                for node, force in zip(spot['nodes'], spot['forces']))
        return -1j * omega * u
    solution = DiscSolution(kp * radius, ks * radius, filling.springs(UNIT, omega, radius), filling.opens, radial=radial)
    to_crack = lambda nodes: (h * nodes - spot['centre']) @ turn / radius
    u = solution.scattered(to_crack(spot['nodes']), spot['forces'] @ turn, to_crack(spot['receivers'])) / radius
    return -1j * omega * (u @ turn.T)


def _tones(top, period):
    """波形を作るのに使う角周波数（虚部は DAMPING）と，その間隔．"""
    step = 2 * np.pi / period
    return step * (np.arange(int(top / step)) + 0.5) + 1j * DAMPING, step


def _from_tones(values, omega, step, when):
    """周波数ごとの値（先頭の軸）を足し合わせて，時刻 when の波形にする．"""
    kernel = np.exp(-1j * np.outer(when, omega))
    return (kernel @ values.reshape(len(omega), -1)).real.reshape(len(when), *values.shape[1:]) * step / np.pi


def other_pulse(peak):
    """震源の波形を，中心の角周波数が peak のリッカー波形に取り替えるための重み（角周波数の関数を返す）．

    計算に使った波形（中心 PEAK）のスペクトルで割り，新しい波形のスペクトルを掛ける．中心の時刻は変えない．
    peak を PEAK より低くすると，なめらかに高い周波数を落とすことになる．
    """
    return lambda omega: (PEAK / peak) ** 3 * np.exp(omega ** 2 * (1 / PEAK ** 2 - 1 / peak ** 2))


def exact_tones(spot, filling=None, top=12.5, period=2 * END):
    """波形を作るのに使う角周波数での厳密な解（力の大きさ 1）と，その角周波数，間隔．

    top は足し合わせる角周波数の上限で，震源の波形のスペクトルがそこで十分小さいこと．period は足し合わせで波形が
    繰り返す周期で，計算する時間より長く取る．
    """
    omega, step = _tones(top, period)
    return np.array([exact(spot, w, filling, radial=24) for w in omega]), omega, step


def _shaped(values, omega, step, when, series, passed=None):
    """角周波数ごとの厳密な解（力の大きさ 1）に震源の波形を掛けて，時刻 when の波形にする．"""
    values = values * spectrum((when[1] - when[0]) * np.arange(len(series)), series, omega)[:, None, None]
    if passed is not None:
        values = values * passed(omega)[:, None, None]
    return _from_tones(values, omega, step, when)


def exact_waveform(spot, when, series, filling=None, passed=None):
    """厳密な解の波形（観測点での速度）．周波数ごとの値を足し合わせて作る．形は (時刻, 観測点, 3)．

    when は波形の時刻，series は震源の波形（時刻 n Δt での値）．passed は，角周波数ごとの重みを返す関数（震源の
    波形を取り替えるとき．other_pulse）．
    """
    return _shaped(*exact_tones(spot, filling), when, series, passed)


def reshaped(when, traces, passed, top=12.5, period=2 * END):
    """波形（先頭の軸が時刻）を，exact_waveform と同じ角周波数の値に直し，重み passed を掛けて波形に戻す．"""
    omega, step = _tones(top, period)
    values = spectrum(when, traces, omega)
    return _from_tones(values * passed(omega).reshape(-1, *[1] * (values.ndim - 1)), omega, step, when)


class Case:
    """1 つの計算についての，差分法の波形と厳密な解の波形．どれも観測点での速度で，形は (時刻, 観測点, 3)．"""

    def __init__(self, cells, place, way, load):
        spot = layout(cells, place, load)
        base, data = np.load(path_of((cells, place, 'none', load))), np.load(path_of((cells, place, way, load)))
        self.when, self.series = base['time'], base['series']
        self.direct = base['seen'].astype(float)
        self.scattered = data['seen'] - self.direct
        self._direct, self.omega, self.step = exact_tones(spot)
        self._scattered = exact_tones(spot, filling_of(way))[0]

    def waveforms(self, peak=None):
        """(差分法の直達波, 差分法の散乱波, 厳密な解の直達波, 厳密な解の散乱波)．

        peak を与えると，震源の波形を，中心の角周波数が peak のものに取り替える．
        """
        passed = None if peak is None else other_pulse(peak)
        known = [_shaped(v, self.omega, self.step, self.when, self.series, passed) for v in (self._direct, self._scattered)]
        if passed is None:
            return self.direct, self.scattered, *known
        return reshaped(self.when, self.direct, passed), reshaped(self.when, self.scattered, passed), *known


def _misfit(a, b):
    return float(np.sqrt((np.abs(a - b) ** 2).sum() / (np.abs(b) ** 2).sum()))


def compare(cells, place, way, load, radius=1.0, reach=REACH):
    """周波数ごとの (球面上の散乱波のエネルギーの比 差分法 ÷ 厳密な解, 散乱波の食い違い, 直達波の食い違い)．

    角周波数に虚部 DAMPING を付けて比べる（時刻 t の振幅に exp(-DAMPING t) が掛かる）．記録を打ち切る影響は小さく
    なるが，遅い時刻の重みが小さいので，数値分散で遅れて着く波は，その分だけ小さく数えられる．遅い波も同じ重みで
    数える比較は whole．
    """
    spot = layout(cells, place, load)
    omega = reach + 1j * DAMPING
    direct = transfer((cells, place, 'none', load), omega)
    scattered = transfer((cells, place, way, load), omega) - direct
    filling = filling_of(way)
    rows = []
    for i, w in enumerate(omega):
        known = exact(spot, w, filling, radius)
        rows.append(((np.abs(scattered[i]) ** 2).sum() / (np.abs(known) ** 2).sum(), _misfit(scattered[i], known),
                     _misfit(direct[i], exact(spot, w))))
    return np.array(rows)


def done():
    """比べられる計算（クラックのある計算と，同じ条件のクラックのない計算がそろっているもの）．"""
    return [t for t in planned(tuple(EXTRA))
            if t[2] != 'none' and path_of(t).exists() and path_of((t[0], t[1], 'none', t[3])).exists()]


def in_band(reach, band):
    low, high = BANDS[band]
    return (reach >= low * 0.99) & (reach < high * 0.99)


def whole(case, reach=REACH, fade=FADE):
    """記録の全体を同じ重みで数えた比較．周波数ごとの (散乱波のエネルギーの比 差分法 ÷ 厳密な解, 散乱波の食い違い,
    直達波のエネルギーの比)．

    差分法の波形と厳密な解の波形を，同じ手順（記録の終わりの fade の間をなめらかに絞る）で，実数の角周波数での値に
    直して比べる．直達波の比は，観測点ごとの比の平均（震源に近い観測点だけで決まらないようにする）．
    """
    when = case.when
    taper = np.where(when > END - fade, 0.5 * (1 + np.cos(np.pi * (when - END + fade) / fade)), 1.0)[:, None, None]
    direct, scattered, known_direct, known = (spectrum(when, v * taper, reach) for v in case.waveforms())
    energy = lambda v: (np.abs(v) ** 2).sum((1, 2))
    each = lambda v: (np.abs(v) ** 2).sum(2)
    return np.column_stack([energy(scattered) / energy(known), np.sqrt(energy(scattered - known) / energy(known)),
                            (each(direct) / each(known_direct)).mean(1)])


def pulse_fit(case, peak):
    """震源の波形の中心の角周波数を peak にしたときの，波形のままの比較（記録の全体，全部の観測点と成分）．

    (散乱波の食い違い, 散乱波のエネルギーの比 差分法 ÷ 厳密な解, 直達波の食い違い)．食い違いは，差の 2 乗和を厳密な解の
    2 乗和で割ったものの平方根．
    """
    direct, scattered, known_direct, known = case.waveforms(None if peak == PEAK else peak)
    return (float(np.sqrt(((scattered - known) ** 2).sum() / (known ** 2).sum())),
            float((scattered ** 2).sum() / (known ** 2).sum()),
            float(np.sqrt(((direct - known_direct) ** 2).sum() / (known_direct ** 2).sum())))


def parts(cells, reach=REACH):
    """面が格子に重なる置き方（aligned）で，空のクラックの散乱波を，開口の分とずれの分に分けて厳密な解と比べる．

    この置き方では，格子もクラックも面について対称なので，開口とずれは互いに影響しない．液体入りのクラックの散乱波が
    ずれの分，空のクラックの散乱波からそれを引いたものが開口の分になる．厳密な解でも同じ．周波数ごとの
    (開口の分のエネルギーの比 差分法 ÷ 厳密な解, ずれの分の比, 厳密な解でずれの分が占める割合)．比べ方は compare と同じ
    （角周波数に虚部 DAMPING を付ける）．
    """
    spot = layout(cells, 'aligned')
    omega = reach + 1j * DAMPING
    direct = transfer((cells, 'aligned', 'none', 'general'), omega)
    dry, liquid = (transfer((cells, 'aligned', way, 'general'), omega) - direct for way in ('dry', 'liquid'))
    known = np.array([[exact(spot, w, filling) for filling in (Dry(), KawaharaYamashita())] for w in omega])
    energy = lambda v: (np.abs(v) ** 2).sum((1, 2))
    return np.column_stack([energy(dry - liquid) / energy(known[:, 0] - known[:, 1]), energy(liquid) / energy(known[:, 1]),
                            energy(known[:, 1]) / energy(known[:, 0])])


def _table_task(task):
    case = Case(*task)
    return compare(*task), whole(case), np.array([pulse_fit(case, peak) for peak in PULSES])


def _ranges(rows, key, split):
    """rows を split の値ごとに分け，key の最小と最大を文字にして並べる．"""
    text = []
    for value in split:
        found = [r[key] for r in rows if r[split.name] == value]
        text.append(f'{min(found):4.2f}-{max(found):4.2f}' if found else '    -    ')
    return ' '.join(text)


class _Split(list):
    """分ける列の名前を持つリスト．"""

    def __init__(self, name, values):
        super().__init__(values)
        self.name = name


def table(workers=3):
    """差分法と厳密な解の比較を表にして，results/disc_grid.csv，disc_grid_pulse.csv，disc_grid_parts.csv に保存する．"""
    tasks = done()
    found = run_many(_table_task, tasks, workers)
    rows, fits = [], []
    for (cells, place, way, load), (damped, record, pulses) in zip(tasks, found):
        for reach, (energy, scattered, direct), (energy_whole, scattered_whole, direct_whole) in zip(REACH, damped, record):
            rows.append(dict(load=load, way=way, place=place, cells=cells, reach=round(float(reach), 4),
                             energy_ratio=round(float(energy), 4), misfit=round(float(scattered), 4),
                             direct_misfit=round(float(direct), 4), energy_ratio_whole=round(float(energy_whole), 4),
                             misfit_whole=round(float(scattered_whole), 4), direct_ratio_whole=round(float(direct_whole), 4)))
        for peak, (misfit, energy, direct) in zip(PULSES, pulses):
            fits.append(dict(load=load, way=way, place=place, cells=cells, pulse=peak, misfit=round(float(misfit), 4),
                             energy_ratio=round(float(energy), 4), direct_misfit=round(float(direct), 4)))
    order = lambda r: (list(LOADS).index(r['load']), list(WAYS).index(r['way']), list(PLACES).index(r['place']), r['cells'])
    rows.sort(key=lambda r: (*order(r), r['reach']))
    fits.sort(key=lambda r: (*order(r), r['pulse']))
    for path, lines in ((RESULTS, rows), (PULSE_FITS, fits)):
        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(lines[0]))
            writer.writeheader()
            writer.writerows(lines)
    finest = sorted({r['cells'] for r in rows})
    sizes = [cells for cells in finest if cells <= COARSE]
    print('虚部のある角周波数での比較．散乱波のエネルギー（差分法 ÷ 厳密な解）と，散乱波の食い違い．帯域ごとの平均．'
          'かっこ内は直達波の食い違い')
    print('当て方    表し方        置き方    格子   ' + '   '.join(f'{band:^24s}' for band in BANDS))
    for load in LOADS:
        for way in WAYS:
            for place in PLACES:
                for cells in finest:
                    part = [r for r in rows if (r['load'], r['way'], r['place'], r['cells']) == (load, way, place, cells)]
                    if not part:
                        continue
                    reach = np.array([r['reach'] for r in part])
                    text = []
                    for band in BANDS:
                        use = in_band(reach, band)
                        mean = lambda key: np.mean([r[key] for r, u in zip(part, use) if u])
                        text.append(f"{mean('energy_ratio'):5.2f} {mean('misfit'):5.2f} ({mean('direct_misfit'):4.2f})")
                    print(f'{load:8s} {way:12s} {place:8s} {cells:4d}     ' + '        '.join(text))
    reaches = _Split('reach', [round(float(reach), 4) for reach in REACH])
    for load in LOADS:
        for key, name in (('energy_ratio_whole', '散乱波のエネルギーの比'), ('misfit_whole', '散乱波の食い違い'),
                          ('direct_ratio_whole', '直達波のエネルギーの比（観測点ごとの比の平均）')):
            print()
            print(f'記録の全体を同じ重みで数えた比較．当て方 {load}．{name}．置き方についての最小と最大')
            print('表し方        格子   ' + ' '.join(f'{reach:9.2f}' for reach in REACH))
            for way in WAYS if key != 'direct_ratio_whole' else ('dry',):
                for cells in sizes:
                    part = [r for r in rows if (r['load'], r['way'], r['cells']) == (load, way, cells)]
                    if part:
                        print(f'{way:12s} {cells:4d}   ' + _ranges(part, key, reaches))
    pulses = _Split('pulse', PULSES)
    for key, name in (('misfit', '散乱波の食い違い'), ('energy_ratio', '散乱波のエネルギーの比'), ('direct_misfit', '直達波の食い違い')):
        print()
        print(f'波形のままの比較．当て方 general．{name}．置き方についての最小と最大．列は震源の波形の中心の角周波数')
        print('表し方        格子   ' + ' '.join(f'{peak:9.2f}' for peak in PULSES))
        for way in WAYS if key != 'direct_misfit' else ('dry',):
            for cells in sizes:
                part = [r for r in fits if (r['load'], r['way'], r['cells']) == ('general', way, cells)]
                if part:
                    print(f'{way:12s} {cells:4d}   ' + _ranges(part, key, pulses))
    if finest[-1] > COARSE:
        print()
        print('格子の細かさによる変化．面が格子に重なる置き方（aligned）での，散乱波のエネルギーの比．上の行が，記録の全体を'
              '同じ重みで数えた比，下の行が，虚部のある角周波数での比')
        print('当て方    表し方    格子   ' + ' '.join(f'{reach:5.2f}' for reach in REACH))
        for load, way in sorted({(r['load'], r['way']) for r in rows if r['cells'] > COARSE}):
            for cells in finest:
                part = [r for r in rows if (r['load'], r['way'], r['place'], r['cells']) == (load, way, 'aligned', cells)]
                for key in ('energy_ratio_whole', 'energy_ratio') if part else ():
                    print(f'{load:8s} {way:8s} {cells:4d}   ' + ' '.join(f'{r[key]:5.2f}' for r in part))
    split = {cells: parts(cells) for cells in finest
             if all(path_of((cells, 'aligned', way, 'general')).exists() for way in ('none', 'dry', 'liquid'))}
    with open(PARTS, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['cells', 'reach', 'opening_ratio', 'slip_ratio', 'slip_share'])
        for cells, values in split.items():
            writer.writerows([cells, round(float(reach), 4), *np.round(row, 4)] for reach, row in zip(REACH, values))
    print()
    print('開口の分とずれの分．面が格子に重なる置き方（aligned），当て方 general．散乱波のエネルギーの比（虚部のある角周波数）．'
          '最後の行は，厳密な解でずれの分が占める割合')
    print('             格子   ' + ' '.join(f'{reach:5.2f}' for reach in REACH))
    for name, column in (('開口の分', 0), ('ずれの分', 1)):
        for cells, values in split.items():
            print(f'{name}     {cells:4d}   ' + ' '.join(f'{v:5.2f}' for v in values[:, column]))
    print('ずれの割合          ' + ' '.join(f'{v:5.2f}' for v in split[max(split)][:, 2]))


def best_radius(cells, place, way, load, band, radii=np.linspace(0.86, 1.3, 23)):
    """帯域の中で，差分法の散乱波に最もよく合う厳密な解の半径と，そのときの食い違い，半径 1 のときの食い違い．"""
    reach = REACH[in_band(REACH, band)]
    misfit = np.array([np.sqrt(np.mean(compare(cells, place, way, load, radius, reach)[:, 1] ** 2)) for radius in radii])
    i = int(np.clip(misfit.argmin(), 1, len(radii) - 2))
    a, b, c = np.polyfit(radii[i - 1:i + 2], misfit[i - 1:i + 2], 2)
    best = -b / (2 * a)
    return float(best), float(np.polyval([a, b, c], best)), float(misfit[np.abs(radii - 1).argmin()])


def _radius_task(task):
    return best_radius(*task)


def radius(workers=3, bands=('low', 'middle')):
    """差分法のクラックに最もよく合う半径を求めて，results/disc_grid_radius.csv に保存する．"""
    tasks = [(*key, band) for key in done() for band in bands]
    found = run_many(_radius_task, tasks, workers)
    order = lambda t: (list(LOADS).index(t[3]), list(WAYS).index(t[2]), list(PLACES).index(t[1]), t[0])
    with open(RADII, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['load', 'way', 'place', 'cells', 'band', 'radius', 'shift_in_cells', 'misfit', 'misfit_at_one'])
        for (cells, place, way, load, band), values in sorted(zip(tasks, found), key=lambda pair: order(pair[0])):
            writer.writerow([load, way, place, cells, band, round(values[0], 4), round((values[0] - 1) * cells, 3),
                             round(values[1], 4), round(values[2], 4)])
    print('最もよく合う半径の，1 からのずれ（格子の幅を単位とする）と，そのときの食い違い（かっこ内は半径 1 のとき）')
    print('当て方    表し方        置き方    格子   ' + '   '.join(f'{band:^22s}' for band in bands))
    for key in sorted(done(), key=order):
        part = [v for t, v in zip(tasks, found) if t[:4] == key]
        print('{3:8s} {2:12s} {1:8s} {0:4d}     '.format(*key) + '      '.join(
            f'{(v[0] - 1) * key[0]:+5.2f}  {v[1]:5.2f} ({v[2]:4.2f})' for v in part))


def slit_shift(cells, mode='uniform', edge=1.0, nu=0.25):
    """ずれに対してクラックが厚さ 1 格子のすき間として働くとしたときの，有効な半径の増え方の見積もり（格子の数で測る）．

    クラックの箱は，箱の中で平均したひずみに応える．ずれが場所によって変わると，面に沿う向きのひずみが面の両側で
    逆符号になり，箱の中の平均は 0 になるので，箱は応えない．そこで，面の両側の厚さ h/2 ずつの母岩がこのひずみに
    応えないとして，失われるひずみエネルギー h ∫W dS を，静的なクラックのひずみエネルギーで割る．W は，応力のない面の
    すぐ内側での，面に沿うひずみ（上の面の変位はずれの半分）のエネルギー密度．この比がコンプライアンスの増える割合で，
    応答が半径の p 乗に比例するとき，半径の増える割合はその 1/p になる．ずれの勾配は縁で発散するので，縁から格子
    edge 個分より内側だけを数える．

    mode : 'uniform'（一様な応力でのずれ．p = 3），'radial'（半径に比例する応力での，半径の向きのずれ．p = 5）
    nu   : 母岩のポアソン比
    格子が十分に細かいと，値は ln(cells) に比例して増え，係数は (3 - nu)/(2π(2 - nu)) と 1/π になる．
    """
    h = 1.0 / cells
    if mode == 'uniform':
        b, power = 8 * (1 - nu) / (np.pi * (2 - nu)), 3                 # ずれは b sqrt(1 - r²)
        density = lambda r: b * b * r * r / (1 - r * r) * (1 / (8 * (1 - nu)) + 1 / 16)      # 向きについて平均した W
        stored = b * np.pi / 3
    else:
        b, power = 8 * (1 - nu) / (3 * np.pi), 5                        # ずれは b r sqrt(1 - r²)
        along = lambda r: 0.5 * b * (1 - 2 * r * r) / np.sqrt(1 - r * r)
        around = lambda r: 0.5 * b * np.sqrt(1 - r * r)
        density = lambda r: along(r) ** 2 + around(r) ** 2 + nu / (1 - nu) * (along(r) + around(r)) ** 2
        stored = b * 2 * np.pi / 15
    lost = h * quad(lambda r: 2 * np.pi * r * density(r), 0.0, 1 - edge * h, limit=200)[0]
    return lost / stored / power * cells


def slit(workers=None, sizes=(8, 16, 32, 64, 128), edges=(0.5, 1.0, 2.0)):
    """slit_shift の表と，測った値（results/disc_grid_radius.csv の，面が格子に重なる置き方の液体入りのクラック）．"""
    print('見積もり：有効な半径の増え方（格子の数）．縁から格子 edge 個分より内側を数えた場合')
    print('ずれの形   edge   ' + ' '.join(f'{cells:6d}' for cells in sizes) + '   格子')
    for mode in ('uniform', 'radial'):
        for edge in edges:
            print(f'{mode:9s} {edge:5.1f}   ' + ' '.join(f'{slit_shift(cells, mode, edge):6.2f}' for cells in sizes))
    print(f'格子が十分に細かいときの，ln(格子の数) に対する係数：uniform {(3 - 0.25) / (2 * np.pi * (2 - 0.25)):.3f}，'
          f'radial {1 / np.pi:.3f}')
    if RADII.exists():
        with open(RADII) as f:
            rows = [r for r in csv.DictReader(f) if (r['way'], r['place']) == ('liquid', 'aligned')]
        print('測った値：最もよく合う半径の，1 からのずれ（格子の数．補正のあと）')
        for load in ('general', 'opening'):
            for band in ('low', 'middle'):
                part = [r for r in rows if (r['load'], r['band']) == (load, band)]
                print(f'{load:8s} {band:7s}  ' + '  '.join(f"{r['cells']}: {float(r['shift_in_cells']):+.2f}" for r in part))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('command', choices=['run', 'table', 'radius', 'slit'])
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--fine', action='store_true', help='run で，細かい格子での確認の計算も行う')
    parser.add_argument('--gas', action='store_true', help='run で，ガスで満たされたクラックの計算も行う')
    args = parser.parse_args()
    if args.command == 'run':
        run(args.workers, tuple(name for name in EXTRA if getattr(args, name)))
    else:
        {'table': table, 'radius': radius, 'slit': slit}[args.command](args.workers)
