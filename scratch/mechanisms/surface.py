"""地表のある鉛直断面で，浅い所に波長と同程度のクラックが現れたときのレイリー波の変化（境界積分法）．

    python3 scratch/mechanisms/surface.py check1          # 地表だけの状態の確かめ（1 周波数．展開の項数，速度，振幅）
    python3 scratch/mechanisms/surface.py check2          # 地表の近くのクラック 1 本での，展開の項数と離れ方への収束
    python3 scratch/mechanisms/surface.py layout          # 配置の確認（本数，密度の深さ分布，最短距離）
    python3 scratch/mechanisms/surface.py timing          # 1 周波数の時間とメモリ（いちばん高い周波数）
    python3 scratch/mechanisms/surface.py run 1 plain base added base_free added_free   # 1 プロセスで，指定した状態を計算する
    python3 scratch/mechanisms/surface.py late            # 地表だけの状態の時間波形での確かめ（振幅と距離，遅れて着く波）
    python3 scratch/mechanisms/surface.py measure         # base → added の測定と見積もり（surface.csv）とまとめ
    python3 scratch/mechanisms/surface.py show            # surface.csv からまとめだけを出す

結果は surface_out/ に置く：状態ごとの応答 <状態>.npz（角周波数，震源，成分，観測点ごとの入射波と散乱波．
時間波形は record で作れる），surface.csv，check.log（確かめ），surface.log（計算と測定の出力）．

地表は，z = 0 に置いた長い空のクラック（半長 SURFACE_HALF）で代える（validation/free_surface.py と同じ考え）．
空のクラックの面には力がかからないので，z < 0 の側だけを見れば地表と同じ条件になる．z < 0 が地下で，深さは -z である．
クラックの端で回り込む波と端で反射して戻る波は，角周波数の虚部（validation.envelope_data.DAMPING）で弱める．

状態
  plain   地表だけ
  base    地表 + 波長と同程度の空のクラック（半長 1，向きはランダム，密度 0.1）を |x| ≤ 50，深さ 20 までに COUNT 本
  added   base + 同じ種類のクラック ADDED 本（base の 1 割）を，中心の深さ LAYER までの浅い所だけに加える．base のクラックは動かさない
  base_free，added_free   base，added から地表を除いたもの（地表の働きを分けるための対照．震源と観測点は同じ）
母岩は measure.matrix_of('base')（model.py の基準と同じ．微小亀裂を平均として含めたもの）で，どの状態でも同じである．
震源は深さ DEPTH の鉛直な力（SOURCE_X の 9 か所），観測点は同じ深さに RECEIVER_X の間隔で並べる．
地表の 2 点の間のグリーン関数（雑微動の鉛直成分どうしの相互相関が近似するもの）にあたる．

crackscatter.CrackSystem との違い（SurfaceSystem）
  (1) 長いクラック自身の応力の行列は，crackscatter.crack.self_traction と同じ式を行列の積で計算し，波数積分の上限を
      展開の項数に合わせて広げる．self_traction は上限が 300 に固定で，項数が数百になると高次の項が正しくない
      （上限 300 のときは self_traction と 1e-15 で一致する）．
  (2) 震源の応力を長いクラックの展開関数に射影するときの積分点を，震源との距離に応じて増やす．

測り方（measure.py に合わせる．距離 12，18，24 の組は 9 か所の震源の左右で 18 組ずつ）
  最初の波   地表があればレイリー波（なければ S波）．窓は位相の到着（travel_time）+ 震源の波形の遅れ（offset）± HALF．
             波形の相関が最大になるずれ（± 半周期の中で探す）を位相の走時で割って dv/v にする．組ごとの値と，組をまとめた
             1 つの相関の値（joint），震源を 1 つずつ抜いた joint のばらつき（jackknife）．振幅の比は包絡線の最大の比
  後の波     measure.WINDOWS の 8 ずつの窓と，距離ごとの「位相の到着 + CODA_LAG から 56 まで」（coda）で引き伸ばし（an.stretch，
             探索 ±5 %）．joint の e，jackknife，joint の e で合わせたときの組ごとの 1 - 相関．組ごとに引き伸ばした値も残すが，
             1 本の波形の短い窓では不安定である
  見積もり   最初の波だけ．深さごとの密度で平均的な波の P波，S波の速度変化を求め，レイリー波の深さの感度で重み付けする（predict）．
             全体の深さ分布から求めた値と，組ごとに震源と観測点の間のクラックだけで数えた値（predicted_rayleigh_path）
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'dvv'), str(HERE.parents[1])]

import csv
import os
import resource
import time
import warnings
from functools import lru_cache
from multiprocessing import get_context

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import jv

import first_look as fl         # scratch/dvv/first_look.py（帯域の重み，震源の波形の中心の時刻）
import model                    # このフォルダの model.py（母岩）
import measure                  # このフォルダの measure.py（帯域の平均，引き伸ばし）
import rayleigh as ray          # このフォルダの rayleigh.py（レイリー波の速度，深さ方向の感度）
from crackscatter import CrackSet, CrackSystem, Dry, Family, LineForce, coherent_wave
from crackscatter.basis import quadrature
from crackscatter.crack import _half_space_impedance, _integration_path, self_traction
from crackscatter.direct import _grouped
from crackscatter.population import point_segment_distance, segment_gap
from validation import envelope_data as data

an = measure.an                 # scratch/mixed/analyse.py（引き伸ばし，ずれ）

OUT = HERE / 'surface_out'
SURFACE_HALF = 65.0                           # 地表の代わりの長いクラックの半長
EXTRA_LONG = 320                              # 長いクラックの展開に，波長で決まる分（ks × 半長）に足す項数（check1，check2 で決めた）
LONG = 5.0                                    # これより長いクラックを長いクラック（地表）として扱う
DEPTH = 0.3                                   # 震源と観測点の深さ
SOURCE_X = tuple(np.arange(-16.0, 16.001, 4.0))   # 9 か所
RECEIVER_X = np.arange(-40.0, 40.0001, 0.5)
WIDTH, BOTTOM, LAYER = 50.0, 20.0, 5.0        # クラックを置く範囲（|x| ≤ 50，深さ 20 まで）と，加える層の下限（中心の深さ）
CLEARANCE = 0.5                               # クラックのいちばん浅い点の深さの下限（check2 で決めた．観測点とは 0.2 以上離れる）
COUNT, ADDED = 200, 20                        # 密度 0.1 = 200 × 1² ÷ (100 × 20)．加えるのはその 1 割
GAP = 0.1                                     # クラック同士の最短距離の下限（半長に対する比．envelope_data の配置と同じ）
SEED_BASE, SEED_ADDED = 3001, 3002
OMEGA = data.OMEGA[np.array([any(fl.weight(w, b) > 0 for b in fl.BANDS) for w in data.OMEGA])]   # 重みが 0 でない 75 個
LIMIT_GB = 14.0
STATES = {'plain': '地表だけ', 'base': '地表 + クラック 200 本', 'added': '地表 + クラック 220 本（浅い所に 20 本を加える）',
          'base_free': '地表なし，クラック 200 本', 'added_free': '地表なし，クラック 220 本'}


# ---- 地表を含む連立方程式 ---------------------------------------------------------------------------------------------------

def bessel_table(n_max, s):
    """J_1(s)，…，J_n_max(s) を並べた (n_max, 点) の配列（s は複素数の配列）．scipy の jv を項数 × 点の数だけ呼ぶと
    数百万回になり遅いので，漸化式で求める（jv との差は 1e-12 程度．check1 で確かめる）．
      |s| ≥ n_max + 20   J_0，J_1 から次数を上げる（n < |s| では安定）
      |s| < 2           jv をそのまま使う
      それ以外          十分高い次数から下げ，J_0 か J_1（大きい方）で規格化する（Miller の方法）
    """
    s = np.asarray(s, complex)
    out = np.zeros((n_max + 1, len(s)), complex)
    size = np.abs(s)
    up, small = size >= n_max + 20, size < 2.0
    down = ~up & ~small
    if up.any():
        x = s[up]
        out[0, up], out[1, up] = jv(0, x), jv(1, x)
        for k in range(1, n_max):
            out[k + 1, up] = 2 * k / x * out[k, up] - out[k - 1, up]
    if small.any():
        out[:, small] = jv(np.arange(n_max + 1)[:, None], s[small])
    if down.any():
        x = s[down]
        part = np.zeros((n_max + 1, len(x)), complex)
        after, current = np.zeros(len(x), complex), np.full(len(x), 1e-30 + 0j)
        for k in range(int(n_max + 60 + 3 * np.sqrt(n_max)), 0, -1):
            after, current = current, 2 * k / x * current - after
            if k - 1 <= n_max:
                part[k - 1] = current
            big = np.abs(current) > 1e150
            if big.any():
                current[big] *= 1e-150
                after[big] *= 1e-150
                part[:, big] *= 1e-150
        j0, j1 = jv(0, x), jv(1, x)
        use0 = np.abs(j0) >= np.abs(j1)
        out[:, down] = part * np.where(use0, j0 / np.where(use0, part[0], 1), j1 / np.where(use0, 1, part[1]))
    return out[1:]


@lru_cache(maxsize=4)
def long_traction(kp, ks, a, n, end):
    """1 本のクラック自身のずれによる応力の行列（開口，すべり．形は (n, n)）．self_traction と同じ式を行列の積で計算する．

    self_traction は (m, n) の組ごとに積分点の数だけの配列を作るので，項数が数百を超えると数十 GB 必要になる．
    ここでは J_m(s)/s を並べた行列 B から B diag(インピーダンス × 重み) B^T として計算する．end は波数積分の上限．
    """
    K, P = ks * a, kp * a
    s, w = _integration_path(abs(P) / 2, abs(K), end=end)
    order = np.arange(1, n + 1)
    bessel = bessel_table(n, s) / s
    even = np.add.outer(order, order) % 2 == 0
    sign = np.where(even, (-1.0) ** (np.abs(np.subtract.outer(order, order)) // 2), 0.0)
    static = np.diag(np.pi * order / 2) * (1 - (kp / ks) ** 2)
    out = []
    for impedance in _half_space_impedance(s, np.array([[K]]), np.array([[P]])):
        impedance = impedance[0]
        core = (bessel * (impedance * w)) @ bessel.T
        tail = impedance[-1] * s[-1] / (3 * np.pi * s[-1] ** 3)          # 打ち切った範囲（self_traction と同じ見積もり）
        out.append(np.pi * np.outer(order, order) * (sign * core + np.where(even, tail, 0.0)) + static)
    return tuple(out)


def integration_end(n):
    """波数積分の上限．J_n(s) は s < n でほぼ 0 なので，項数の数倍まで取る（check1 で確かめる）．"""
    return max(300.0, END_FACTOR * n + 300.0)


END_FACTOR = 8.0


class SurfaceSystem(CrackSystem):
    """長いクラック（地表）を含む連立方程式．extra_long は長いクラックの展開に足す項数（短いクラックは extra_basis = 3）．"""

    def __init__(self, rock, cracks, *, omega, extra_long=EXTRA_LONG, **options):
        extra = np.where(cracks.half_length > LONG, extra_long, options.pop('extra_basis', 3))
        super().__init__(rock, cracks, omega=omega, extra_basis=extra, memory_limit_gb=LIMIT_GB, **options)

    def _add_own(self, matrix):
        c, m = self.cracks, self.medium
        for (n,), index in _grouped(self.n_basis):
            short = index[c.half_length[index] <= LONG]
            elastic = self_traction(m.kp, m.ks, c.half_length[short], n) if len(short) else None
            for i in index:
                if c.half_length[i] > LONG:
                    own = long_traction(complex(m.kp), complex(m.ks), float(c.half_length[i]), int(n), integration_end(n))
                else:
                    row = int(np.flatnonzero(short == i)[0])
                    own = [e[row] for e in elastic]
                filling = c.filling[c.kind[i]].stiffness(self.rock, m.omega, c.half_length[i], n)
                self.fillings[i] = filling
                for part in (0, 1) if self._opens[i] else (1,):
                    start = self._row[self.offset[i] + part * n]
                    matrix[start:start + n, start:start + n] = own[part] + filling[part]

    def load(self, source, **options):
        """CrackSystem.load と同じ．長いクラックだけ，震源との距離に応じて積分点を増やして計算し直す．"""
        b = super().load(source, **options)
        c, (tx, tz) = self.cracks, self.tangent
        for i in np.flatnonzero(c.half_length > LONG):
            n, a = int(self.n_basis[i]), float(c.half_length[i])
            gap = max(float(point_segment_distance(source.x, source.z, c.x[i], c.z[i], tx[i], tz[i], a)), 0.01)
            t, w = quadrature(n, n + 24 + int(np.ceil(8 * a / gap)))
            x, z = c.x[i] + t * a * tx[i], c.z[i] + t * a * tz[i]
            for part, v in enumerate((self.normal, self.tangent)):
                traction = source.traction(self.medium, x, z, v[0][i], v[1][i], self.normal[0][i], self.normal[1][i], **options)
                b[self.offset[i] + part * n + np.arange(n)] = w @ traction * a
        return b


def surface_crack(half=SURFACE_HALF):
    return (np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([half]))


def crack_set(parts):
    x, z, th, a = (np.concatenate(v) for v in zip(*parts)) if parts else (np.zeros(0),) * 4
    return CrackSet(x, z, th, a, [Dry()], np.zeros(len(x), int))


def sources(depth=DEPTH, where=SOURCE_X):
    return [LineForce(float(x), -depth, 0.0, 1.0) for x in where]


def receivers(depth=DEPTH):
    return RECEIVER_X, np.full(len(RECEIVER_X), -depth)


def solve(cracks, omega, rock, *, depth=DEPTH, extra_long=EXTRA_LONG, where=SOURCE_X, points=None):
    """(入射波, 散乱波．形は (震源, 成分, 観測点)，未知数の数，秒)．"""
    start = time.time()
    x, z = receivers(depth) if points is None else points
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        system = SurfaceSystem(rock, cracks, omega=omega, extra_long=extra_long)
        field = system.solve(sources(depth, where))
        return field.incident(x, z), field.scattered(x, z), system.size, time.time() - start


def matrix_speeds(omega):
    """母岩の (P波速度, S波速度, レイリー波の速度)．実部の角周波数で決める．"""
    rock = measure.matrix_of('base')
    kp, ks = rock.wavenumbers(omega)
    vp, vs = omega.real / kp.real, omega.real / ks.real
    return vp, vs, ray.rayleigh_speed(vp, vs)


# ---- check1：地表だけ（1 周波数）-----------------------------------------------------------------------------------------

def fit_wave(x, u):
    """u ≈ A exp(i k x) の (k の実部，振幅の対数の傾き)．"""
    return np.polyfit(x, np.unwrap(np.angle(u)), 1)[0], np.polyfit(x, np.log(abs(u)), 1)[0]


def check_traction():
    """bessel_table と jv，long_traction と self_traction（上限 300 で同じ式）の一致．"""
    s, _ = _integration_path(1.0, 410.0, end=2007.0)
    table, exact = bessel_table(569, s), jv(np.arange(1, 570)[:, None], s)
    print(f'bessel_table と jv の差（点ごとの最大値に対する比の最大）：{(np.abs(table - exact) / np.abs(exact).max(0)).max():.1e}')
    kp, ks = (2.0 + 0.06j) / 1.7, (2.0 + 0.06j) / 0.95
    for a, n in ((10.0, 40), (60.0, 200)):
        mine, lib = long_traction(kp, ks, a, n, 300.0), self_traction(kp, ks, a, n)
        print(f'long_traction と self_traction の差（半長 {a:g}，項数 {n}，上限 300）：'
              + '，'.join(f'{np.abs(m - l[0]).max() / np.abs(l[0]).max():.1e}' for m, l in zip(mine, lib)))
        wide = long_traction(kp, ks, a, n, integration_end(n))
        print(f'  上限を {integration_end(n):g} に広げたときの変化：' + '，'.join(f'{np.abs(m - w).max() / np.abs(w).max():.1e}' for m, w in zip(mine, wide)))
    long_traction.cache_clear()


def check1():
    global END_FACTOR
    check_traction()
    rock = measure.matrix_of('base')
    print(f'地表の代わりの長いクラック：半長 {SURFACE_HALF:g}．震源と観測点の深さ {DEPTH:g}．波数積分の上限 = {END_FACTOR:g} × 項数 + 300')
    plain = crack_set([surface_crack()])
    x = np.arange(8.0, 40.0001, 0.1)              # 震源 x = 0 の右側．高い周波数でも位相が追えるように細かく並べる
    side = np.ones(len(x), bool)
    line = lambda depth: (x, np.full(len(x), -depth))
    for omega in (OMEGA[0], OMEGA[-1], data.OMEGA[-1]):
        vp, vs, vr = matrix_speeds(omega)
        k = omega / vr
        print(f'\n角周波数 {omega.real:.3f}（虚部 {omega.imag:.4f}）：母岩 P {vp:.4f} S {vs:.4f}，レイリー波 {vr:.4f}（S の {vr / vs:.4f} 倍），'
              f'ks × 半長 = {abs(rock.wavenumbers(omega)[1]) * SURFACE_HALF:.0f}')
        fields = {}
        for extra in (40, 80, 160, 320, 640):
            inc, sca, size, sec = solve(plain, omega, rock, extra_long=extra, where=(0.0,), points=line(DEPTH))
            fields[extra] = (inc + sca)[0]
            print(f'  足す項数 {extra:3d}：未知数 {size}，{sec:.0f} 秒，' + measure_line(x, fields[extra], side, k))
        best = fields[640]
        for extra in (40, 80, 160, 320):
            diff = np.abs(fields[extra] - best).max(axis=1) / np.abs(best).max(axis=1)
            ratio = fields[extra][1] / best[1]
            print(f'  足す項数 {extra} と 640 の差（観測点での最大 ÷ 最大の振幅）：鉛直 {diff[1]:.2e}，水平 {diff[0]:.2e}．'
                  f'鉛直の比の大きさ {abs(ratio).min():.4f}–{abs(ratio).max():.4f}，位相の差の最大 {abs(np.angle(ratio)).max():.1e}')
        saved, END_FACTOR = END_FACTOR, 3.0
        long_traction.cache_clear()
        inc, sca, _, sec = solve(plain, omega, rock, extra_long=160, where=(0.0,), points=line(DEPTH))
        END_FACTOR = saved
        long_traction.cache_clear()
        diff = np.abs((inc + sca)[0] - fields[160]).max(axis=1) / np.abs(fields[160]).max(axis=1)
        print(f'  波数積分の上限を 3 × 項数 + 300 にしたときの差（足す項数 160）：鉛直 {diff[1]:.2e}，水平 {diff[0]:.2e}（{sec:.0f} 秒）')
        for depth in (0.2, 0.5):
            inc, sca, _, _ = solve(plain, omega, rock, extra_long=160, where=(0.0,), depth=depth, points=line(depth))
            print(f'  震源と観測点の深さ {depth:g}：' + measure_line(x, (inc + sca)[0], side, k))
    reciprocity(rock)


def measure_line(x, field, side, k):
    phase, decay = fit_wave(x[side], field[1, side])
    return (f'位相の傾き {phase:.4f}（レイリー波 {k.real:.4f}，比 {phase / k.real:.4f}），振幅の対数の傾き {decay:.4f}'
            f'（減衰だけなら {-k.imag:.4f}），鉛直 ÷ 水平の振幅 {np.median(abs(field[1, side]) / abs(field[0, side])):.3f}')


def reciprocity(rock):
    """相反性：x = 0 の鉛直な力による x = 12 の鉛直変位と，その逆．"""
    plain = crack_set([surface_crack()])
    for omega in (OMEGA[0], OMEGA[-1]):
        inc, sca, _, _ = solve(plain, omega, rock, where=(0.0, 12.0), points=(np.array([0.0, 12.0]), np.full(2, -DEPTH)))
        u = inc + sca
        print(f'相反性（角周波数 {omega.real:.3f}）：G(12 ← 0) = {u[0, 1, 1]:.5e}，G(0 ← 12) = {u[1, 1, 0]:.5e}，'
              f'差 {abs(u[0, 1, 1] - u[1, 1, 0]) / abs(u[0, 1, 1]):.1e}')


# ---- check2：地表の近くのクラック 1 本 ------------------------------------------------------------------------------------

def one_crack(top, angle, x0=6.0):
    """いちばん浅い点の深さが top になる半長 1 のクラック（中心 x0）と地表．"""
    depth = top + np.sin(np.radians(angle)) * 1.0
    return crack_set([surface_crack(), (np.array([x0]), np.array([-depth]), np.array([np.radians(angle)]), np.array([1.0]))])


def check2():
    """クラックによる散乱波（地表とクラック − 地表だけ）の，長いクラックの展開の項数と，短いクラックの項数への収束．"""
    rock = measure.matrix_of('base')
    x = np.r_[np.arange(-8.0, -0.999, 0.25), np.arange(1.0, 40.0001, 0.25)]     # 震源 x = 0 の真上の点は除く
    points = (x, np.full(len(x), -DEPTH))
    print(f'クラック 1 本（半長 1，中心 x = 6）．震源 x = 0，深さ {DEPTH:g}．観測点は x = -8 から 40（|x| < 1 を除く），深さ {DEPTH:g}．')
    print('差は，散乱波（地表とクラック − 地表だけ）の観測点での最大値に対する，最も項数の多い計算との差の最大値')
    for omega in (OMEGA[0], OMEGA[len(OMEGA) // 2], OMEGA[-1]):
        plain = {e: sum(solve(crack_set([surface_crack()]), omega, rock, extra_long=e, where=(0.0,), points=points)[:2])[0]
                 for e in (160, 320, 640)}
        print(f'\n角周波数 {omega.real:.3f}')
        for top, angle in ((0.5, 0.0), (0.5, 45.0), (1.0, 0.0), (1.0, 45.0), (1.5, 0.0)):
            cracks = one_crack(top, angle)
            found = {}
            for e in (160, 320, 640):
                inc, sca, size, sec = solve(cracks, omega, rock, extra_long=e, where=(0.0,), points=points)
                found[e] = (inc + sca)[0] - plain[e]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                system = SurfaceSystem(rock, cracks, omega=omega, extra_long=320, extra_basis=8)
                field = system.solve(sources(DEPTH, (0.0,)))
                more = (field.incident(*points) + field.scattered(*points))[0] - plain[320]
            best = found[640]
            scale = np.abs(best).max(axis=1)
            text = '，'.join(f'{e}：鉛直 {np.abs(found[e][1] - best[1]).max() / scale[1]:.1e} 水平 {np.abs(found[e][0] - best[0]).max() / scale[0]:.1e}'
                            for e in (160, 320))
            print(f'  上端の深さ {top:g}，傾き {angle:2.0f} 度：散乱波の最大 {scale[1] / np.abs(plain[640][1]).max():.3f}（地表だけの波の最大に対して）．'
                  f'長いクラックに足す項数 {text}．短いクラックの項数 +5：鉛直 {np.abs(more[1] - found[320][1]).max() / scale[1]:.1e}')


# ---- 配置 ------------------------------------------------------------------------------------------------------------------

def place(count, seed, deepest, existing=None):
    """半長 1 の空のクラック count 本を，中心が |x| ≤ WIDTH，深さ deepest までの範囲に，向きをランダムに置く．

    いちばん浅い点の深さが CLEARANCE 以上，ほかのクラック（existing を含む）との最短距離が GAP 以上のものだけを残す．
    戻り値は新しく置いた分の (x, z, 角度, 半長)．
    """
    rng = np.random.default_rng(seed)
    x, z, th, a = ([] if existing is None else list(v) for v in (existing or (None,) * 4))
    start, half = len(x), data.LENGTH / 2
    while len(x) < start + count:
        px, pz, angle = rng.uniform(-WIDTH, WIDTH), -rng.uniform(0.0, deepest), rng.uniform(0, np.pi)
        tx, tz = np.cos(angle), np.sin(angle)
        if -(pz + abs(tz) * half) < CLEARANCE:
            continue
        if x:
            ox, oz, oa, oh = (np.array(v) for v in (x, z, th, a))
            close = np.hypot(ox - px, oz - pz) < oh + (1 + GAP) * half
            if close.any() and np.any(segment_gap((px, pz, tx, tz, half),
                                                  (ox[close], oz[close], np.cos(oa[close]), np.sin(oa[close]), oh[close])) < GAP * half):
                continue
        x.append(px), z.append(pz), th.append(angle), a.append(half)
    return tuple(np.array(v[start:]) for v in (x, z, th, a))


@lru_cache(maxsize=1)
def layouts():
    """(base のクラック，added で加えるクラック)．どちらも (x, z, 角度, 半長)．"""
    base = place(COUNT, SEED_BASE, BOTTOM)
    return base, place(ADDED, SEED_ADDED, LAYER, base)


def cracks_of(state):
    base, more = layouts()
    parts = {'plain': [surface_crack()], 'base': [surface_crack(), base], 'added': [surface_crack(), base, more],
             'base_free': [base], 'added_free': [base, more]}[state]
    return crack_set(parts)


def density_profile(parts, step=0.25, deepest=BOTTOM + 1.0, samples=400, span=(-WIDTH, WIDTH)):
    """深さごとの密度（半長の 2 乗の和 ÷ 面積）．各クラックの 半長² を，クラックに沿って等分に深さの区間へ配る．
    span を与えると，その x の範囲に入る部分だけを数え，その範囲の面積で割る．"""
    edges = np.arange(0.0, deepest + step / 2, step)
    total = np.zeros(len(edges) - 1)
    t = (np.arange(samples) + 0.5) / samples * 2 - 1
    for x, z, th, a in parts:
        depth = -(z[:, None] + t * a[:, None] * np.sin(th)[:, None])
        along = x[:, None] + t * a[:, None] * np.cos(th)[:, None]
        inside = (along >= span[0]) & (along <= span[1])
        total += np.histogram(depth[inside], edges, weights=np.repeat(a ** 2 / samples, samples).reshape(depth.shape)[inside])[0]
    return (edges[:-1] + edges[1:]) / 2, total / ((span[1] - span[0]) * step)


def check_layout():
    base, more = layouts()
    for name, parts in (('base', [base]), ('added', [base, more])):
        c = crack_set(parts)
        tx, tz = c.tangent
        gaps = [segment_gap((c.x[i], c.z[i], tx[i], tz[i], c.half_length[i]),
                            tuple(np.delete(v, i) for v in (c.x, c.z, tx, tz, c.half_length))).min() for i in range(len(c))]
        top = -(c.z + np.abs(tz) * c.half_length)
        rx, rz = receivers()
        near = min(point_segment_distance(px, pz, c.x, c.z, tx, tz, c.half_length).min() for px, pz in zip(rx, rz))
        print(f'{name}：クラック {len(c)} 本，密度（|x| ≤ {WIDTH:g}，深さ {BOTTOM:g} まで）{c.density(2 * WIDTH * BOTTOM):.4f}，'
              f'クラック同士の最短距離 {min(gaps):.3f}，いちばん浅い点の深さ {top.min():.3f}，観測点との最短距離 {near:.3f}，'
              f'中心の深さ {-c.z.max():.2f}–{-c.z.min():.2f}')
    print(f'加えたクラック：{len(more[0])} 本，中心の深さ {-more[1].max():.2f}–{-more[1].min():.2f}，x {more[0].min():.1f}–{more[0].max():.1f}')
    depth, before = density_profile([base])
    after = density_profile([base, more])[1]
    print('深さごとの密度（深さ 1 ごとの平均）：深さ   base   added')
    for lo in range(0, 8):
        pick = (depth >= lo) & (depth < lo + 1)
        print(f'   {lo:2d}–{lo + 1:2d}   {before[pick].mean():.4f}  {after[pick].mean():.4f}')
    for lo, hi in ((0.5, 5.0), (5.0, 20.0), (0.0, 20.0)):
        pick = (depth >= lo) & (depth < hi)
        print(f'  深さ {lo:g}–{hi:g} の平均：base {before[pick].mean():.4f}，added {after[pick].mean():.4f}（増え方 {after[pick].mean() - before[pick].mean():+.4f}）')


# ---- 計算 ------------------------------------------------------------------------------------------------------------------

def path_of(state):
    return OUT / f'{state}.npz'


def one_frequency(task):
    """1 つの角周波数で，指定した状態を順に解く．長いクラック自身の行列は同じプロセスの中で使い回す．"""
    states, omega = task
    rock = measure.matrix_of('base')
    out = {}
    for state in states:
        inc, sca, size, sec = solve(cracks_of(state), omega, rock)
        out[state] = (inc, sca, size, sec, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)
    return out


def run(workers, states):
    OUT.mkdir(exist_ok=True)
    states = [s for s in states if not path_of(s).exists()]
    if not states:
        print('どの状態もすでにある')
        return
    start = time.time()
    with get_context('spawn').Pool(workers, maxtasksperchild=8) as pool:
        results = pool.map(one_frequency, [(states, w) for w in OMEGA], chunksize=1)
    x, z = receivers()
    for state in states:
        c = cracks_of(state)
        part = [r[state] for r in results]
        np.savez(path_of(state), omega=OMEGA, x=x, z=z, source_x=np.array(SOURCE_X), depth=DEPTH,
                 incident=np.array([r[0] for r in part]), scattered=np.array([r[1] for r in part]),
                 crack_x=c.x, crack_z=c.z, crack_angle=c.angle, crack_half_length=c.half_length,
                 size=np.array([r[2] for r in part]), seconds=np.array([r[3] for r in part]))
        print(f'{state}：クラック {len(c)} 本，未知数 {min(r[2] for r in part)}–{max(r[2] for r in part)}，'
              f'1 周波数 {np.mean([r[3] for r in part]):.0f} 秒（最大 {max(r[3] for r in part):.0f} 秒），'
              f'プロセスの最大メモリ {max(r[4] for r in part):.1f} GB', flush=True)
    print(f'全体 {time.time() - start:.0f} 秒（{workers} プロセス）', flush=True)


def timing():
    """いちばん高い周波数と中ほどの周波数で，各状態を 1 回ずつ解いた時間とメモリ．"""
    for omega in (OMEGA[-1], OMEGA[len(OMEGA) // 2]):
        long_traction.cache_clear()
        for state, (inc, sca, size, sec, memory) in one_frequency((list(STATES), omega)).items():
            print(f'角周波数 {omega.real:.3f}，{state:10s}：未知数 {size}，{sec:.0f} 秒，プロセスの最大メモリ {memory:.1f} GB', flush=True)


# ---- 時間波形 ---------------------------------------------------------------------------------------------------------------

COMPONENTS = {'vertical': 1, 'horizontal': 0}
DISTANCES = (12.0, 18.0, 24.0)                          # 表に出す距離
LOSS_DISTANCES = (4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0)   # レイリー波の振幅の距離による変化を見る距離
GRID = measure.GRID                                     # 引き伸ばしの探索範囲（±5 %．measure.py と同じ）
CODA_LAG = {'low': 20.0, 'middle': 10.0, 'high': 6.0}   # 位相の到着からこれだけ後で，震源の波形の包絡線が最大の約 7，4，2 % まで下がる
SHORTEST = 8.0                                          # coda の窓の最短の長さ
WINDOWS = measure.WINDOWS[:-1]                          # 8–16，…，48–56（measure.py と同じ）
END = 56.0                                              # 後から着く波を測る窓の終わり


@lru_cache(maxsize=None)
def record(state, band, component, incident=False):
    """(時刻, 速度の解析信号．形は (震源, 観測点, 時刻))．時刻 0 は震源の波形の中心（measure.record と同じ作り方）．
    incident なら，クラックも地表もない全空間の波（入射波）だけ．

    角周波数の虚部で弱めた応答を帯域で時間波形に直してから exp(虚部 × 時刻) を掛けて戻すので，実際の震源の波形は
    帯域の波形に exp(虚部 × 時刻) を掛けたものになる（validation.envelope_data.signal．これまでの計算と同じ）．
    その包絡線の最大は，時刻 0 ではなく，低い帯域で 3.65，中間で 0.9，高い帯域で 0.25 だけ後にある（check.log）．
    """
    d = np.load(path_of(state))
    w = fl.weight(d['omega'], band)
    used = w > 0
    when = np.arange(0.0, data.WINDOW - 2.0, fl.STEP)
    spectra = (d['incident'] if incident else d['incident'] + d['scattered'])[used][:, :, COMPONENTS[component]]
    return when - fl.DELAY[band], data.signal(spectra, d['omega'][used], w[used], when, fl.DELAY[band])


def wavelet(band, delay=20.0):
    """(時刻, 震源の波形の包絡線 ÷ 最大値)．時刻 delay に届く，ずれだけの応答 exp(i ω delay) を同じ方法で時間波形に直したもの．"""
    used = fl.weight(data.OMEGA, band) > 0
    when = np.arange(0.0, data.WINDOW - 2.0, fl.STEP)
    s = np.abs(data.signal(np.exp(1j * data.OMEGA[used] * delay), data.OMEGA[used], fl.weight(data.OMEGA, band)[used], when, fl.DELAY[band]))
    return when - fl.DELAY[band] - delay, s / s.max()


def pairs(distance):
    """距離 distance の (震源の番号, 観測点の番号) の並び（震源の左右）．"""
    out = []
    for i, xs in enumerate(SOURCE_X):
        for sign in (-1.0, 1.0):
            j = np.flatnonzero(np.isclose(RECEIVER_X, xs + sign * distance))
            if len(j):
                out.append((i, int(j[0])))
    return out


@lru_cache(maxsize=None)
def rayleigh_band(band):
    """帯域で平均した，母岩のレイリー波の速度．"""
    omega, mean = measure.band_mean(band)
    return mean(np.array([matrix_speeds(complex(w))[2] for w in omega]))


@lru_cache(maxsize=None)
def s_band(band):
    """帯域で平均した，母岩の S波速度．"""
    omega, mean = measure.band_mean(band)
    return mean(np.array([matrix_speeds(complex(w))[1] for w in omega]))


def free(state):
    return state.endswith('_free')


def arrival(state, band, component, i, j, distance, incident=False):
    """最初に着く大きな波（地表があればレイリー波，なければ S波）の包絡線が最大になる時刻．
    母岩でのその波の到着（距離 ÷ 速度）の HALF 前から 2 × HALF 後までの間で探す．"""
    time, wave = record(state, band, component, incident)
    guess = distance / (s_band(band) if free(state) else rayleigh_band(band))
    keep = (time > guess - an.HALF[band]) & (time < guess + 2 * an.HALF[band])
    return float(time[keep][np.argmax(np.abs(wave[i, j, keep]))])


def period(band):
    """帯域の中央の角周波数での周期．"""
    return 2 * np.pi / np.mean(fl.BANDS[band])


def joint_shift(time, a, b, lo, hi, guess=0.0, reach=np.inf):
    """b(t) = a(t + τ) に最もよく合う τ と相関．a，b は (組, 時刻) か (時刻)．組はまとめて 1 つの相関にする（an.shift の形を広げたもの）．
    τ は |τ - guess| ≤ reach の中で探す（周期を取り違えないように，ふつうは reach を半周期にする）．"""
    lags = an.LAGS[np.abs(an.LAGS - guess) <= reach]
    spline = CubicSpline(time, a, axis=-1)
    keep = (time >= lo) & (time <= hi)
    t, cur = time[keep], b[..., keep]
    power = np.sum(cur ** 2)
    found = np.empty(len(lags))
    for k, lag in enumerate(lags):
        ref = spline(t + lag)
        found[k] = np.sum(cur * ref) / np.sqrt(power * np.sum(ref ** 2))
    top = int(np.argmax(found))
    tau = lags[top]
    if 0 < top < len(lags) - 1:
        y0, y1, y2 = found[top - 1:top + 2]
        tau += 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (lags[1] - lags[0])
    return tau, found[top]


@lru_cache(maxsize=None)
def offset(band):
    """震源の波形の包絡線が最大になる時刻（位相の到着からの遅れ）．"""
    lag, shape = wavelet(band)
    return float(lag[np.argmax(shape)])


def reference(state):
    """(基準の状態, 入射波だけか, 最初の波の速度の帯域ごとの関数)．地表があれば plain のレイリー波，なければクラックのない全空間の S波．"""
    return (state, True, s_band) if free(state) else ('plain', False, rayleigh_band)


def index_arrays(distance, leave=None):
    """距離 distance の組の (震源の番号, 観測点の番号) の配列．leave の震源を除く．"""
    pick = [(i, j) for i, j in pairs(distance) if i != leave]
    return tuple(np.array(v) for v in zip(*pick))


@lru_cache(maxsize=None)
def travel_times(state, band):
    """{距離: state で最初に着く波（地表があればレイリー波）の位相の走時}（同じ距離の組で共通）．dv/v = ずれ ÷ 走時 の換算に使う．

    基準の 距離 ÷ 速度 から，基準 → state の共通のずれ（鉛直成分，窓は基準の到着 ± HALF）を引く．ずれは距離にほぼ比例するので，
    近い距離から順に測り，前の距離の ずれ ÷ 距離 から見込んだ値の ± 半周期の中で探す（周期の取り違えを防ぐ）．"""
    ref, incident, speed = reference(state)
    out, slope = {}, 0.0
    for distance in sorted(set(LOSS_DISTANCES) | set(DISTANCES)):
        t_ref = distance / speed(band)
        if ref == state and not incident:
            out[distance] = t_ref
            continue
        time, a = record(ref, band, 'vertical', incident)
        b = record(state, band, 'vertical')[1]
        ii, jj = index_arrays(distance)
        centre = t_ref + offset(band)
        tau = joint_shift(time, a[ii, jj].real, b[ii, jj].real, centre - an.HALF[band], centre + an.HALF[band],
                          guess=slope * distance, reach=period(band) / 2)[0]
        slope = tau / distance
        out[distance] = t_ref - tau
    return out


def travel_time(state, band, distance):
    return travel_times(state, band)[distance]


def traces(state, band, component, distance, leave=None):
    """(時刻, 波形の実部．形は (組, 時刻))．component が 'both' なら鉛直と水平を並べる（measure.py の 2 成分をまとめた相関にあたる）．"""
    ii, jj = index_arrays(distance, leave)
    parts = list(COMPONENTS) if component == 'both' else [component]
    time = record(state, band, parts[0])[0]
    return time, np.concatenate([record(state, band, c)[1][ii, jj].real for c in parts])


def matrix_attenuation(band):
    """母岩（微小亀裂をならしたもの）の吸収による，レイリー波の振幅の距離あたりの減り方（帯域の平均）．
    1/Q はレイリー波の P波，S波への感度で重み付けする．"""
    omega, mean = measure.band_mean(band)
    rock, out = measure.matrix_of('base'), []
    for w in omega:
        kp, ks = rock.wavenumbers(w)
        vp, vs = w / kp.real, w / ks.real
        to_p, to_s = ray.rayleigh_sensitivity(vp, vs)
        out.append(w / ray.rayleigh_speed(vp, vs) * (to_p * kp.imag / kp.real + to_s * ks.imag / ks.real))
    return mean(np.array(out))


def late():
    """地表だけの状態（plain）の時間波形での確かめ．"""
    print('地表だけの状態（plain）の時間波形．時刻 0 は震源の波形の中心')
    for band in fl.BANDS:
        speed = rayleigh_band(band)
        alpha = matrix_attenuation(band)
        time, wave = record('plain', band, 'vertical')
        lag, shape = wavelet(band)
        offset = lag[np.argmax(shape)]
        print(f'\n帯域 {band}：母岩のレイリー波の速度 {speed:.4f}，母岩の吸収による振幅の減り方 {alpha:.2e} / 距離，窓の半幅 {an.HALF[band]:g}．'
              f'震源の波形の包絡線の最大は時刻 {offset:+.2f}')
        peaks = {}
        for distance in LOSS_DISTANCES:
            values = []
            for i, j in pairs(distance):
                t0 = arrival('plain', band, 'vertical', i, j, distance)
                values.append((np.abs(wave[i, j, np.abs(time - t0) <= an.HALF[band]]).max(), t0))
            peaks[distance] = np.array(values)
        ref = peaks[12.0][:, 0].mean()
        print('  鉛直成分．距離   組の数   レイリー波の振幅（距離 12 の平均を 1）  吸収だけなら   包絡線の最大の時刻 − 距離 ÷ 速度 − 震源の波形の分')
        for distance, v in peaks.items():
            print(f'            {distance:4.0f}   {len(v):4d}     {v[:, 0].mean() / ref:.4f} ± {v[:, 0].std() / ref:.4f}              '
                  f'{np.exp(-alpha * (distance - 12.0)):.4f}        {np.mean(v[:, 1] - distance / speed) - offset:+.3f}')
        print('  鉛直成分の包絡線の最大 ÷ レイリー波の最大（組の最大）．（ ）の中は，震源の波形そのものの裾（同じ時間差での最大）')
        last = data.WINDOW - 2.0 - fl.DELAY[band]
        for distance in DISTANCES:
            values = {}
            for i, j in pairs(distance):
                t0 = arrival('plain', band, 'vertical', i, j, distance)
                peak = np.abs(wave[i, j, np.abs(time - t0) <= an.HALF[band]]).max()
                for lo, hi in ((t0 + an.HALF[band], END), (24.0, 40.0), (40.0, 56.0), (END, last - 8.0), (last - 8.0, last)):
                    keep = (time >= max(lo, t0 + an.HALF[band])) & (time <= hi)
                    own = (lag >= max(lo, t0 + an.HALF[band]) - t0 + offset) & (lag <= hi - t0 + offset)
                    if keep.any():
                        name = 'HALF 後–56' if lo == t0 + an.HALF[band] else f'{lo:.0f}–{hi:.0f}'
                        old = values.get(name, (0.0, 0.0))
                        values[name] = (max(old[0], np.abs(wave[i, j, keep]).max() / peak), max(old[1], shape[own].max()))
            print(f'    距離 {distance:3.0f}：' + '，'.join(f'{k} {v[0]:.1e}（{v[1]:.1e}）' for k, v in values.items()))
        if not path_of('base').exists():
            continue
        print('  後から着く波の窓での 2 乗平均の平方根：plain ÷ base（組についてエネルギーで平均）．最後の窓は coda（base の位相の到着 + CODA_LAG から 56 まで）')
        for component in COMPONENTS:
            time, wave = record('plain', band, component)
            base = record('base', band, component)[1]
            for distance in DISTANCES:
                index = pairs(distance)
                start = travel_time('base', band, distance) + CODA_LAG[band]
                text = []
                for lo, hi in list(WINDOWS) + ([(start, END)] if END - start >= SHORTEST else []):
                    keep = (time >= lo) & (time <= hi)
                    energy = lambda w: np.mean([np.mean(w[i, j, keep].real ** 2) for i, j in index])
                    text.append(f'{lo:.0f}–{hi:.0f} {np.sqrt(energy(wave) / energy(base)):.3f}')
                print(f'    {component:10s} 距離 {distance:3.0f}：' + '，'.join(text))


# ---- 測定 ------------------------------------------------------------------------------------------------------------------

COLUMNS = ('kind', 'first', 'second', 'band', 'component', 'distance', 'start', 'end', 'pairs', 'dvv_mean', 'dvv_std', 'dvv_joint', 'dvv_jack',
           'loss_mean', 'loss_std', 'loss_joint', 'loss_unstretched_joint', 'loss_band_only', 'ratio_mean', 'ratio_std', 'value', 'note')


def fine_stretch(time, a, b, lo, hi):
    """measure.one と同じ引き伸ばし（刻み 0.0005 で探したあと，山のまわりを 0.00002 で測り直す）．(e, 相関, e = 0 での相関)．"""
    e, cc, zero, _, _ = an.stretch(time, a, b, lo, hi, GRID)
    fine = an.stretch(time, a, b, lo, hi, np.arange(e - 0.0006, e + 0.0006001, 0.00002))
    return (fine[0], fine[1], zero) if fine[1] >= cc else (e, cc, zero)


def band_only(state, band, component, distance, e, lo, hi):
    """帯域のずれだけによる相関（measure.band_only と同じ）．同じ状態の波形を，帯域を (1 + e) 倍ずらして作り直して比べる．"""
    d = np.load(path_of(state))
    ii, jj = index_arrays(distance)
    parts = list(COMPONENTS) if component == 'both' else [component]
    time = np.arange(lo, hi + 1e-9, fl.STEP)
    out = []
    for moved in (fl.weight(d['omega'], band), fl.weight(d['omega'] * (1 + e), band)):
        out.append(np.concatenate([data.signal((d['incident'] + d['scattered'])[:, ii, COMPONENTS[c], jj][moved > 0], d['omega'][moved > 0],
                                               moved[moved > 0], time + fl.DELAY[band], fl.DELAY[band]).real for c in parts]))
    return float(np.sum(out[0] * out[1]) / np.sqrt(np.sum(out[0] ** 2) * np.sum(out[1] ** 2)))


def row(**values):
    return {k: values.get(k, np.nan if k not in ('kind', 'first', 'second', 'band', 'component', 'note') else '') for k in COLUMNS}


def ballistic_rows(first, second, band, component):
    """最初に着く波（地表があればレイリー波，なければ S波）の走時の変化（dv/v）と振幅の比．
    窓は first の到着（位相の走時 + 震源の波形の遅れ）± HALF．組ごとの値と，同じ距離の組をまとめた値（joint）．"""
    rows = []
    for distance in LOSS_DISTANCES:
        travel = travel_time(first, band, distance)
        centre = travel + offset(band)
        lo, hi = centre - an.HALF[band], centre + an.HALF[band]
        time, a = traces(first, band, component, distance)
        b = traces(second, band, component, distance)[1]
        keep = (time >= lo) & (time <= hi)
        env_a, env_b = (np.abs(record(s, band, component)[1][index_arrays(distance)][:, keep]).max(axis=-1) for s in (first, second))
        per = []
        reach = period(band) / 2                    # first と second の差は半周期より小さいとして探す
        for k in range(len(a)):
            tau, cc = joint_shift(time, a[k], b[k], lo, hi, reach=reach)
            per.append((tau / (travel - tau), 1 - cc, env_b[k] / env_a[k]))
        per = np.array(per)
        tau, cc = joint_shift(time, a, b, lo, hi, reach=reach)
        jack = []
        for s in range(len(SOURCE_X)):
            ta, aa = traces(first, band, component, distance, leave=s)
            jt = joint_shift(ta, aa, traces(second, band, component, distance, leave=s)[1], lo, hi, reach=reach)[0]
            jack.append(jt / (travel - jt))
        rows.append(row(kind='ballistic', first=first, second=second, band=band, component=component, distance=distance,
                        start=lo, end=hi, pairs=len(a), dvv_mean=per[:, 0].mean(), dvv_std=per[:, 0].std(), dvv_joint=tau / (travel - tau),
                        dvv_jack=an.jackknife(jack), loss_mean=per[:, 1].mean(), loss_std=per[:, 1].std(), loss_joint=1 - cc,
                        ratio_mean=per[:, 2].mean(), ratio_std=per[:, 2].std(), value=travel,
                        note='dvv_mean，dvv_std は組ごとの値，dvv_joint は組をまとめた 1 つの相関から，dvv_jack は震源を 1 つずつ抜いた joint の'
                             'ばらつき．ratio は包絡線の最大の比．value は first の位相の走時'))
    return rows


def late_rows(first, second, band, component):
    """後から着く波の引き伸ばし．窓は WINDOWS と，距離ごとの「位相の到着 + CODA_LAG から 56 まで」（coda．8 より短ければ測らない）．
    joint は組をまとめた 1 つの相関（measure.py の円周上の観測点をまとめた値にあたる）．loss_mean，loss_std は joint の e で
    合わせたときの組ごとの 1 - 相関．dvv_mean，dvv_std は組ごとに引き伸ばしたときの値（窓が短いと不安定）．"""
    rows = []
    for distance in DISTANCES:
        start = travel_time(first, band, distance) + CODA_LAG[band]
        time, a = traces(first, band, component, distance)
        b = traces(second, band, component, distance)[1]
        windows = [('window', w) for w in WINDOWS] + ([('coda', (round(start, 2), END))] if END - start >= SHORTEST else [])
        for kind, (lo, hi) in windows:
            e, cc, zero = fine_stretch(time, a, b, lo, hi)
            own = np.array([fine_stretch(time, a[k], b[k], lo, hi)[:2] for k in range(len(a))])
            common = np.array([an.stretch(time, a[k], b[k], lo, hi, np.array([e]))[1] for k in range(len(a))])
            jack = [fine_stretch(*traces(first, band, component, distance, leave=s), traces(second, band, component, distance, leave=s)[1],
                                 lo, hi)[0] for s in range(len(SOURCE_X))]
            rows.append(row(kind=kind, first=first, second=second, band=band, component=component, distance=distance, start=lo, end=hi,
                            pairs=len(a), dvv_mean=own[:, 0].mean(), dvv_std=own[:, 0].std(), dvv_joint=e, dvv_jack=an.jackknife(jack),
                            loss_mean=1 - common.mean(), loss_std=common.std(), loss_joint=1 - cc, loss_unstretched_joint=1 - zero,
                            loss_band_only=1 - band_only(first, band, component, distance, e, lo, hi) if kind == 'coda' else np.nan,
                            note=('直達波を含む' if lo < start - 0.01 else '') + ('，探索範囲の端' if abs(e) > 0.0495 else '')))
    return rows


def loss_rows(band, component='vertical'):
    """base，added でのレイリー波の振幅 ÷ 地表だけの状態の振幅（散乱による減衰）．包絡線の最大を，それぞれの到着 ± HALF の窓で取る．
    距離について ln(比) = c - 距離 / (2 l) を当てはめる．"""
    rows = []
    for state in ('base', 'added'):
        points = []
        for distance in LOSS_DISTANCES:
            ratios = []
            for name in ('plain', state):
                time, wave = record(name, band, component)
                centre = travel_time(name, band, distance) + offset(band)
                ratios.append(np.abs(wave[index_arrays(distance)][:, np.abs(time - centre) <= an.HALF[band]]).max(axis=-1))
            ratios = np.log(ratios[1] / ratios[0])
            points.append((distance, ratios.mean()))
            rows.append(row(kind='amplitude', first='plain', second=state, band=band, component=component, distance=distance,
                            pairs=len(ratios), ratio_mean=np.exp(ratios.mean()), ratio_std=ratios.std(),
                            note='ratio_mean は ln(振幅の比) の平均の exp，ratio_std は ln(比) の標準偏差'))
        d, y = np.array(points).T
        slope = np.polyfit(d, y, 1)[0]
        rows.append(row(kind='attenuation_length', first='plain', second=state, band=band, component=component,
                        value=-1 / (2 * slope) if slope < 0 else np.inf, note='ln(振幅の比) の距離への傾きから求めた l（エネルギーの減衰の長さ）'))
    return rows


# ---- 見積もり --------------------------------------------------------------------------------------------------------------

DENSITY_GRID = np.round(np.arange(0.0, 0.3601, 0.01), 4)    # 深さ 0.25 ごとの密度は最大 0.31


@lru_cache(maxsize=None)
def speeds_on_grid(band):
    """(帯域の角周波数, 密度の格子での平均的な波の P波速度，S波速度．形は (密度, 角周波数))．母岩は base．
    計算に数分かかるので，surface_out/speeds_<帯域>.npz に残して使い回す．"""
    path = OUT / f'speeds_{band}.npz'
    if path.exists():
        d = np.load(path)
        if np.array_equal(d['density'], DENSITY_GRID):
            return d['omega'], d['vp'], d['vs']
    omega, _ = measure.band_mean(band, 21)
    rock = measure.matrix_of('base')
    vp, vs = [], []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for e in DENSITY_GRID:
            c = coherent_wave(rock, Family(max(e, 1e-6), data.LENGTH, Dry()), omega / (2 * np.pi))
            vp.append(c.P.velocity), vs.append(c.S.velocity)
    np.savez(path, omega=omega, density=DENSITY_GRID, vp=np.array(vp), vs=np.array(vs))
    return omega, np.array(vp), np.array(vs)


def predict(band, before, after, reference=0.1):
    """レイリー波の位相速度の変化の見積もり（帯域の平均）．before，after は深さの格子での密度．

    深さごとに平均的な波の P波，S波の速度（crackscatter.coherent_wave．その深さの密度のクラックが一様に散らばった場合）を求め，
    変化の対数を，一様な半無限体（P波，S波の速度は密度 reference の平均的な波）のレイリー波の深さ方向の感度で重み付けして足す．
    戻り値：(dc/c，層（深さ 0.5–5）の平均の P波の変化，S波の変化)．
    """
    depth = density_profile([layouts()[0]])[0]
    omega, vp, vs = speeds_on_grid(band)
    _, mean = measure.band_mean(band, 21)
    at = lambda table, density, k: np.interp(density, DENSITY_GRID, table[:, k])
    k_ref = int(np.argmin(abs(DENSITY_GRID - reference)))
    total, layer_p, layer_s = [], [], []
    layer = (depth >= CLEARANCE) & (depth <= LAYER)
    for k, w in enumerate(omega):
        p0, s0 = vp[k_ref, k], vs[k_ref, k]
        z, kernel_p, kernel_s, _ = ray.depth_kernels(p0, s0, count=24001)
        wavelength = 2 * np.pi * ray.rayleigh_speed(p0, s0) / w
        dp = np.log(at(vp, after, k) / at(vp, before, k))
        ds = np.log(at(vs, after, k) / at(vs, before, k))
        total.append(np.trapezoid(kernel_p * np.interp(z * wavelength, depth, dp, right=0.0)
                                  + kernel_s * np.interp(z * wavelength, depth, ds, right=0.0), z))
        layer_p.append(dp[layer].mean()), layer_s.append(ds[layer].mean())
    return mean(np.array(total)), mean(np.array(layer_p)), mean(np.array(layer_s))


def prediction_rows(band):
    base, more = layouts()
    depth, before = density_profile([base])
    after = density_profile([base, more])[1]
    rows = []
    for first, second, b, a, text in (('base', 'added', before, after, '加えたクラック'),
                                      ('plain', 'base', np.zeros_like(before), before, 'base のクラック（地表だけとの比較）')):
        value, layer_p, layer_s = predict(band, b, a)
        rows.append(row(kind='predicted_rayleigh', first=first, second=second, band=band, value=value,
                        note=f'{text}．深さごとの平均的な波の速度変化 × 一様な半無限体のレイリー波の感度'))
        rows.append(row(kind='predicted_layer_P', first=first, second=second, band=band, value=layer_p, note='深さ 0.5–5 の平均'))
        rows.append(row(kind='predicted_layer_S', first=first, second=second, band=band, value=layer_s, note='深さ 0.5–5 の平均'))
    for distance in DISTANCES:
        values = []
        for first, second, sets in (('base', 'added', ([base], [base, more])), ('plain', 'base', ([], [base]))):
            per = []
            for i, j in pairs(distance):
                span = tuple(sorted((SOURCE_X[i], RECEIVER_X[j])))
                b = density_profile(sets[0], span=span)[1] if sets[0] else np.zeros_like(before)
                per.append(predict(band, b, density_profile(sets[1], span=span)[1])[0])
            rows.append(row(kind='predicted_rayleigh_path', first=first, second=second, band=band, distance=distance, pairs=len(per),
                            value=np.mean(per), dvv_std=np.std(per),
                            note='組ごとに，震源と観測点の間（x の範囲）にあるクラックだけで密度を数えた見積もりの平均と標準偏差（dvv_std）'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        omega, mean = measure.band_mean(band, 21)
        c = coherent_wave(measure.matrix_of('base'), Family(0.1, data.LENGTH, Dry()), omega / (2 * np.pi))
    for wave, w in (('P', c.P), ('S', c.S)):
        rows.append(row(kind=f'mean_free_path_{wave}', band=band, value=1 / mean(1 / w.mean_free_path),
                        note='全空間で密度 0.1 のときの平均自由行程（coherent_wave）．レイリー波の減衰の長さと同じものではない'))
    return rows


def full_space_rows():
    """全空間の add10（一様に 1 割）の，鉛直な力の震源（force）での値（table.csv から）．距離 12，18．"""
    rows = []
    with open(HERE / 'table.csv', newline='') as f:
        for r in csv.DictReader(f):
            if (r['first'], r['second'], r['source'], r['place']) == ('base', 'add10', 'force', 'all'):
                rows.append(row(kind='full_space', first='base', second='add10', band=r['band'], component='both',
                                distance=float(r['distance']), start=float(r['start']), end=float(r['end']),
                                dvv_joint=float(r['dvv']), loss_joint=1 - float(r['correlation']),
                                loss_unstretched_joint=1 - float(r['unstretched']), loss_band_only=1 - float(r['band_only']),
                                note='全空間（地表なし），円周上の全観測点と 2 成分をまとめた相関．scratch/mechanisms/table.csv'))
    return rows


def measure_all():
    rows = []
    for band in fl.BANDS:
        for component in COMPONENTS:
            for first, second in (('plain', 'base'), ('base', 'added')):
                rows += ballistic_rows(first, second, band, component)
            if path_of('added_free').exists() and component == 'vertical':
                rows += ballistic_rows('base_free', 'added_free', band, component)   # 水平に進む S波は鉛直に揺れる．水平成分には直達波がほとんどない
        for component in (*COMPONENTS, 'both'):
            rows += late_rows('base', 'added', band, component)
            if path_of('added_free').exists():
                rows += late_rows('base_free', 'added_free', band, component)
        rows += loss_rows(band)
        rows += prediction_rows(band)
        print(f'帯域 {band} を測った', flush=True)
    rows += full_space_rows()
    with open(OUT / 'surface.csv', 'w', newline='') as f:
        out = csv.DictWriter(f, COLUMNS)
        out.writeheader()
        out.writerows({k: (f'{v:.6g}' if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in rows)
    print(f'surface.csv：{len(rows)} 行', flush=True)


def show():
    """surface.csv から，帯域ごとのまとめを出す．"""
    with open(OUT / 'surface.csv', newline='') as f:
        rows = [{k: (v if k in ('kind', 'first', 'second', 'band', 'component', 'note') else float(v)) for k, v in r.items()}
                for r in csv.DictReader(f)]
    pick = lambda **keys: [r for r in rows if all(r[k] == v for k, v in keys.items())]
    one = lambda **keys: pick(**keys)[0]
    pct = lambda v: f'{v * 100:+.2f}'
    base, more = layouts()
    depth, before = density_profile([base])
    after = density_profile([base, more])[1]
    layer, whole = (depth >= CLEARANCE) & (depth <= LAYER), depth <= BOTTOM
    area = np.pi * data.RADIUS ** 2
    print(f'base → added：中心の深さ {LAYER:g} までに {ADDED} 本を加える．深さ {CLEARANCE:g}–{LAYER:g} の密度 {before[layer].mean():.4f} → {after[layer].mean():.4f}'
          f'（+{after[layer].mean() - before[layer].mean():.4f}），深さ 0–{BOTTOM:g} の平均では {before[whole].mean():.4f} → {after[whole].mean():.4f}．'
          f'全空間の add10 は一様に {500 / area:.4f} → {550 / area:.4f}（+{50 / area:.4f}）')
    print('dv/v > 0 は added（後）のほうが速いこと．± は組（震源と観測点）についての標準偏差．joint は同じ距離の組をまとめた 1 つの相関での値')
    for band in fl.BANDS:
        print(f'\n======== 帯域 {band}（角周波数 {fl.BANDS[band][0]}–{fl.BANDS[band][1]}）')
        pr = one(kind='predicted_rayleigh', first='base', second='added', band=band)['value']
        pp = one(kind='predicted_layer_P', first='base', second='added', band=band)['value']
        ps = one(kind='predicted_layer_S', first='base', second='added', band=band)['value']
        qr = one(kind='predicted_rayleigh', first='plain', second='base', band=band)['value']
        print(f'  見積もり（平均的な波 × レイリー波の深さの感度）：base → added のレイリー波 {pct(pr)} %（層の P {pct(pp)} %，S {pct(ps)} %），'
              f'plain → base のレイリー波 {pct(qr)} %')
        print('    震源と観測点の間のクラックだけで数えた見積もり（組の平均 ± 標準偏差）：' + '  '.join(
            f'{r["first"]} → {r["second"]} 距離 {r["distance"]:.0f} {pct(r["value"])} ± {r["dvv_std"] * 100:.2f}'
            for r in pick(kind='predicted_rayleigh_path', band=band)))
        print(f'    全空間で密度 0.1 の平均自由行程：P {one(kind="mean_free_path_P", band=band)["value"]:.1f}，S {one(kind="mean_free_path_S", band=band)["value"]:.1f}')
        print(f'  最初の波（窓は到着 ± {an.HALF[band]:g}）：dv/v は joint ± 震源を抜いたばらつき（組ごと：平均 ± 標準偏差），1-相関は joint，振幅比は組の平均')
        for component in COMPONENTS:
            for first, second in (('plain', 'base'), ('base', 'added'), ('base_free', 'added_free')):
                found = [r for r in pick(kind='ballistic', first=first, second=second, band=band, component=component) if r['distance'] in DISTANCES]
                if found:
                    print(f'    {component:10s} {first} → {second}：' + '  '.join(
                        f'距離 {r["distance"]:.0f} {pct(r["dvv_joint"])} ± {r["dvv_jack"] * 100:.2f}（{pct(r["dvv_mean"])} ± {r["dvv_std"] * 100:.2f}），'
                        f'{r["loss_joint"]:.3f}，{r["ratio_mean"]:.3f}' for r in found))
        print('  後の波：dv/v [%] は joint ± 震源を抜いたばらつき，1-相関は joint（joint の e で合わせた組ごとの平均 ± 標準偏差）．* は直達波を含む窓')
        for component in (*COMPONENTS, 'both'):
            for first, second in (('base', 'added'), ('base_free', 'added_free')):
                for distance in DISTANCES:
                    found = [r for r in pick(first=first, second=second, band=band, component=component, distance=distance)
                             if r['kind'] in ('window', 'coda')]
                    if not found:
                        continue
                    text = '  '.join(f'{r["start"]:.0f}–{r["end"]:.0f}{"*" if "直達波" in r["note"] else ""} {pct(r["dvv_joint"])} ± {r["dvv_jack"] * 100:.2f}，'
                                     f'{r["loss_joint"]:.3f}（{r["loss_mean"]:.3f} ± {r["loss_std"]:.3f}）' for r in found if r['kind'] == 'window')
                    print(f'    {component:10s} {first} → {second} 距離 {distance:.0f}：{text}')
                    for r in found:
                        if r['kind'] == 'coda':
                            print(f'      coda {r["start"]:.1f}–{r["end"]:.0f}：dv/v {pct(r["dvv_joint"])} ± {r["dvv_jack"] * 100:.2f} %（組ごと {pct(r["dvv_mean"])} ± {r["dvv_std"] * 100:.2f}），'
                                  f'1-相関 {r["loss_joint"]:.3f}（{r["loss_mean"]:.3f} ± {r["loss_std"]:.3f}），合わせる前 {r["loss_unstretched_joint"]:.3f}，'
                                  f'帯域のずれだけ {r["loss_band_only"]:.4f}{"，" + r["note"] if r["note"] else ""}')
        for state in ('base', 'added'):
            r = one(kind='attenuation_length', second=state, band=band)
            amp = pick(kind='amplitude', second=state, band=band)
            print(f'  レイリー波の振幅 {state} ÷ plain（鉛直）：' + '，'.join(f'{a["distance"]:.0f} {a["ratio_mean"]:.3f}' for a in amp)
                  + f'．ln(比) の傾きから l = {r["value"]:.1f}')
        full = pick(kind='full_space', band=band)
        if full:
            print('  全空間 add10（鉛直な力，円周上の全観測点と 2 成分をまとめた相関）：' + '  '.join(
                f'距離 {r["distance"]:.0f} 窓 {r["start"]:.0f}–{r["end"]:.0f} dv/v {pct(r["dvv_joint"])}，1-相関 {r["loss_joint"]:.3f}'
                for r in full if (r['start'], r['end']) in ((16.0, 56.0), (48.0, 56.0))))


if __name__ == '__main__':
    command = sys.argv[1]
    if command == 'check1':
        check1()
    elif command == 'check2':
        check2()
    elif command == 'layout':
        check_layout()
    elif command == 'timing':
        timing()
    elif command == 'run':
        run(int(sys.argv[2]), sys.argv[3:])
    elif command == 'late':
        late()
    elif command == 'measure':
        measure_all()
        show()
    elif command == 'show':
        show()
