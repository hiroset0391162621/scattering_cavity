"""円盤状のクラック（3 次元．crackscatter.disc）の計算を確かめ，2 次元の値と比べる．

    python3 -m validation.disc single     # クラック 1 枚の解（約 30 秒）
    python3 -m validation.disc medium     # 平均的な波の，波長が長い極限での弾性率（数秒）
    python3 -m validation.disc walk       # 放射伝達のモンテカルロ計算（約 2 分）
    python3 -m validation.disc compare    # 2 次元と 3 次元の比較（observations/theory_grid.py の 2 つの表を使う）
    python3 -m validation.disc published  # 公表された 3 次元の差分計算（Saenger ほか 2004）との比較（約 2 分半）

結果は results/disc_*.csv に書く．model が計算値，reference が式または別の計算の値である．

確かめていること
  single   静的な厳密解（一様な応力を受ける円盤状クラックの食い違い），波長が長い極限（Hudson 1981 の式を向きについて
           平均した値．validation.limits），波長が短い極限（平面の反射と透過から求めた値．validation.limits），散乱波の
           エネルギーの和と中身に吸収された分の和が波から失われた分に等しいこと，P波と S波の変換の相反性，面内のずれを
           x と y の成分のまま組み立てた別の計算との一致，展開の項数を増やしたときの変化，因果律から導かれる総和則
           （減衰を周波数について積分した値が，静的な弾性率の低下で決まる．2 つの極限のあいだの周波数の確認になる）
  medium   'compliance' が，クラック同士の影響を無視した弾性率の式に一致すること．'differential' が，その式を密度に
           ついて積分した解に一致すること
  walk     波が 1 種類で等方散乱の場合の，距離の 2 乗の平均（厳密な式），吸収があるときの時間積分（厳密な式を数値積分），
           時間変化（Paasschens 1997 の近似式．誤差は数%とされる）．クラックの散乱では，P波と S波のエネルギーの比，
           距離の 2 乗の平均の増え方（拡散係数），中身の粘性による吸収，クラックのある球からエネルギーが抜ける速さ
  published 公表された 3 次元の差分計算の，平均的な波の速度（密度 0.01–0.16 の交わらないクラック，空と水．
           密度 0.04–0.98 の交わるクラック，空），P波の減衰（密度 0.05，空），平均した波形（同じ密度の模型の 1 つ）．
           速度は，理論の平均的な波で同じ測り方（波形の山の遅れ）をして比べる．差分計算の値は，論文の図の座標から
           読み取ったもので，この中の定数と saenger2004_fig3.csv（波形）に置いてある
  compare  2 次元と 3 次元の表から，同じ決め方で取り出した値を並べる（輸送平均自由行程の下限，それが伸び始める
           波長，P波と S波の減衰の比，減衰が最大になる位置と高さ，同じ密度どうしの 3 次元 ÷ 2 次元）．
           比べる相手のない値なので，reference は 0 と書く

確かめていないこと
  多数のクラックを置いた 3 次元の直接計算は，自分では行っていない．公表された差分計算で比べられるのは，上の速度と，
  密度 0.05 での P波の減衰だけである．密度が高いときの減衰（平均自由行程）と，クラックを含む平均的な媒質の中で
  散乱の向きの分布を求めるやり方は，2 次元の直接計算で確かめたものをそのまま使っている．
"""
import argparse
import csv
import os
import warnings
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np
from scipy.integrate import quad, solve_ivp

from crackscatter import Dry, Family, Fluid, FluidFilled, KawaharaYamashita, Rock, disc
from crackscatter.disc.single import DiscResponse, moments, overlap, radial
from crackscatter.disc.theory import loads
from crackscatter.disc.transport import cross_sections
from crackscatter.transport import EnergyTransport, ModeTransport
from validation.limits import long_wave, short_wave

RESULTS = Path(__file__).parent / 'results'
UNIT = Rock(3 ** 0.5, 1.0, 1.0)             # ポアソン比 0.25．半径と S波速度を 1 とする
GAS = FluidFilled(Fluid(1.0, 1e-3), aperture=2.0, flow=False)       # 直径 2 の円盤で C = 1
FILLINGS = {'dry': Dry(), 'gas': GAS, 'liquid': KawaharaYamashita(), 'viscous': KawaharaYamashita(1.0)}
NAMES = {'dry': '空', 'gas': 'ガス（C = 1）', 'liquid': '液体', 'viscous': '粘性のある液体（σ = 1）'}
MILNE = 0.7104              # 等方散乱の媒質の端で，エネルギー密度が 0 になる位置までの距離 ÷ 輸送平均自由行程（3 次元）


def write(name, rows):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f'disc_{name}.csv', 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['check', 'case', 'quantity', 'model', 'reference', 'ratio'])
        writer.writerows([*row[:3], f'{row[3]:.6g}', f'{row[4]:.6g}', f'{row[3] / row[4]:.5f}' if row[4] else '']
                         for row in rows)


def show(rows):
    for check, case, quantity, model, reference in rows:
        ratio = f'比 {model / reference:.5f}' if reference else ''
        print(f'{check:11s} {case}：{quantity}  {model:.6g}  {reference:.6g}  {ratio}')
    for check in dict.fromkeys(row[0] for row in rows):
        ratio = np.array([row[3] / row[4] for row in rows if row[0] == check and row[4]])
        if len(ratio):
            print(f'{check:11s} 比の範囲 {ratio.min():.5f}–{ratio.max():.5f}（{len(ratio)} 通り）')


# ---------------------------------------------------------------- クラック 1 枚

def removed_energy(response, kp, ks, n=96):
    """向きについて平均した，波から失われるエネルギーと，そのうち中身に吸収される分（断面積 ÷ 半径の 2 乗．P波，S波）．"""
    lam = (ks / kp) ** 2 - 2
    x, w = np.polynomial.legendre.leggauss(n)
    x, w = (x + 1) / 2, w / 2
    out = []
    for wave, k, modulus in (('P', kp, lam + 2), ('S', ks, 1.0)):
        parts = response.to_plane_wave(k, np.sqrt(1 - x * x))
        total = [sum((part[key] * (w * load)).sum(-1) for part, load in zip(parts, loads(wave, x, lam)))
                 for key in ('removed', 'absorbed')]
        out.append([k * response.a * value / modulus for value in total])
    return np.array(out)[..., 0]                             # (波, 失われた分と吸収された分)


def cartesian_slip(rock, omega, filling, reach, azimuth, highest):
    """面内のずれを x と y の成分のまま展開して解いた，前方へのコンプライアンス（波数に沿う向き，直交する向き）．

    single.py は D± = Dx ± iDy を使って方位角の次数ごとに解く．ここでは次数をまとめて 1 つの連立方程式にする．
    動径方向の積分は single.py と同じものを使うので，確かめているのは，向きの扱いと方程式の組み立てである．
    reach は面内の波数 × 半径，azimuth は波数の向き．
    """
    kp, ks = rock.wavenumbers(omega)
    g2 = (kp / ks) ** 2
    _, along, across = moments(kp, ks, 1.0, highest)
    order = np.arange(highest + 1)
    static = np.diag(np.pi / 2 / (2 * order + 1))
    mean = (1.5 - g2) / 2 * static + (along[0] + across[0]) / 2
    half = (0.5 - g2) / 2 * static + (along[0] - across[0]) / 2
    spring, product = filling.springs(rock, omega, 1.0)[1], overlap(highest)
    index = [(p, abs(p) + 2 * n + 1, c) for p in range(-highest, highest + 1)
             for n in range((highest - abs(p) - 1) // 2 + 1) for c in (0, 1)]
    matrix = np.zeros((len(index), len(index)), complex)
    for i, (p, l, c) in enumerate(index):
        for j, (q, m, d) in enumerate(index):
            value = 0.0
            if p == q and c == d:
                value = 2 * np.pi * (mean[l, m] + spring * product[l, m])
            elif abs(p - q) == 2:                           # cos 2θ と sin 2θ の項
                value = np.pi * half[l, m] * ((1, -1)[c] if c == d else -1j * (p - q) / 2)
            matrix[i, j] = 1j ** abs(p) * (-1j) ** abs(q) * value
    project = radial(order, np.array([reach]))[0]
    out = []
    for push in ((np.cos(azimuth), np.sin(azimuth)), (-np.sin(azimuth), np.cos(azimuth))):
        load = np.array([push[c] * 2 * np.pi * 1j ** abs(p) * np.exp(-1j * p * azimuth) * project[l]
                         for p, l, c in index])
        out.append(np.sum(load.conj() * np.linalg.solve(matrix, load)))
    return np.array(out)


def sum_rule():
    """因果律から導かれる総和則．波長が長い極限と短い極限のあいだの周波数の値を，まとめて確かめる．

    入射波より先に届く波がなければ，平均的な波の屈折率（母岩の速度 ÷ 位相速度 + i Q⁻¹/2）は周波数の上半平面で
    正則で，∫ Q⁻¹ d ln ω = π ×（波長が長い極限での屈折率 - 1）が成り立つ．クラック 1 枚では，前方への
    コンプライアンス C について ∫ Im C d ln ω = (π/2) × 静的な C となる．P波より速い波はないので，P波で入射する
    ときはいつも成り立つ．S波で入射するときは，クラックの面に沿って波面が進む速さ vs / sinθ が vp より遅い向き
    （sinθ > vs/vp = 0.577）で，面を伝わる P波が波面を追い越すので成り立たない（'beyond' の行）．
    積分は ks a = 0.02–40 の台形公式で，その外側は 3 乗と -1 乗で延ばす．
    """
    rows, reach, density = [], np.geomspace(0.02, 40.0, 140), 1e-5
    step = np.diff(np.log(reach))
    for case in ('dry', 'gas', 'liquid'):
        family = Family(density, 2.0, FILLINGS[case])
        wave = disc.coherent_wave(UNIT, family, reach / (2 * np.pi), form='ky').P
        still = disc.coherent_wave(UNIT, family, 1e-4, form='ky').P
        total = (0.5 * (wave.qinv[1:] + wave.qinv[:-1]) * step).sum() + wave.qinv[0] / 3 + wave.qinv[-1]
        rows.append(('sum', f'平均的な P波，{NAMES[case]}', '∫ Q⁻¹ d ln ω ÷ 密度 と π ×（屈折率 - 1）÷ 密度',
                     total / density, np.pi * (UNIT.vp / still.velocity[0] - 1) / density))
    sine = np.array([0.0, 0.3, 0.5, 0.7])
    for wave, speed in (('P', UNIT.vp), ('S', UNIT.vs)):
        values = np.array([[part['compliance'][0].imag for part in
                            DiscResponse(UNIT, w, 1.0, Dry()).to_plane_wave(w / speed, sine)] for w in reach])
        still = [part['compliance'][0].real for part in DiscResponse(UNIT, 1e-4, 1.0, Dry()).to_plane_wave(1e-4 / speed, sine)]
        total = (0.5 * (values[1:] + values[:-1]) * step[:, None, None]).sum(0) + values[0] / 3 + values[-1]
        for i, part in enumerate(('開口', '波数に沿うすべり', '波数に直交するすべり')):
            for j, value in enumerate(sine):
                inside = wave == 'P' or value < UNIT.vs / UNIT.vp
                rows.append(('sum' if inside else 'beyond', f'クラック 1 枚（空），{wave}波で入射，sinθ = {value:g}',
                             f'{part}：∫ Im C d ln ω と (π/2) × 静的な C', total[i, j], np.pi / 2 * still[i][j]))
    return rows


def single():
    rows = []
    for ratio in (3 ** 0.5, 1.5, 2.2):
        nu = (ratio ** 2 - 2) / (2 * (ratio ** 2 - 1))
        parts = DiscResponse(Rock(ratio, 1.0, 1.0), 1e-4, 1.0, Dry()).to_plane_wave(1e-4, np.array([0.6]))
        case = f'静的な解，ポアソン比 {nu:.3f}'
        rows.append(('static', case, '開口', parts[0]['compliance'][0, 0].real, 8 * (1 - nu) / 3))
        for part, name in zip(parts[1:], ('波数に沿うすべり', '波数に直交するすべり')):
            rows.append(('static', case, name, part['compliance'][0, 0].real, 16 * (1 - nu) / (3 * (2 - nu))))
    worst = 0.0
    for filling in (Dry(), KawaharaYamashita(0.7)):
        for reach in (0.8, 2.0, 6.0):
            response = DiscResponse(UNIT, reach, 1.0, filling)
            for k in (response.kp, response.ks):
                for sine in (0.3, 0.8, 1.0):
                    parts = response.to_plane_wave(k, np.array([sine]))
                    other = cartesian_slip(UNIT, reach, filling, k * sine, 0.7, response.highest)
                    mine = np.array([parts[1]['compliance'][0, 0], parts[2]['compliance'][0, 0]])
                    worst = max(worst, np.abs(mine - other).max() / np.abs(other).max())
    rows.append(('cartesian', '成分のまま組み立てた計算との差（36 通りの最大）', '前方へのコンプライアンス', worst, 0.0))
    for case in ('dry', 'liquid'):
        limit, reach, density = long_wave(3, case), 0.05, 1e-4
        wave = disc.coherent_wave(UNIT, Family(density, 2.0, FILLINGS[case]), reach / (2 * np.pi), form='ky')
        name = f'波長が長い極限（ks a = {reach}），{NAMES[case]}'
        rows.append(('long', name, 'Qs⁻¹ ÷ (密度 × (ks a)³)', wave.S.qinv[0] / density / reach ** 3, limit['qs']))
        rows.append(('long', name, 'Qp⁻¹/Qs⁻¹', wave.P.qinv[0] / wave.S.qinv[0], limit['ratio']))
        angle, section = cross_sections(DiscResponse(UNIT, reach, 1.0, FILLINGS[case]), reach / 3 ** 0.5, reach, 48)
        g = section[0].sum(-1)
        rows.append(('long', name, 'g_PS/g_PP', g[0, 1] / g[0, 0], limit['g'][0, 1] / limit['g'][0, 0]))
        rows.append(('long', name, 'g_SS/g_PP', g[1, 1] / g[0, 0], limit['g'][1, 1] / limit['g'][0, 0]))
    for case, filling in FILLINGS.items():
        for reach in (0.5, 2.0, 5.0, 10.0, 20.0):
            response = DiscResponse(UNIT, reach, 1.0, filling)
            kp, ks = (float(np.real(k)) for k in UNIT.wavenumbers(reach))
            angle, section = cross_sections(response, kp, ks, 96)
            scattered = section[0].sum((-2, -1)) * (angle[1] - angle[0])
            lost = removed_energy(response, kp, ks)
            for i, wave in enumerate('PS'):
                rows.append(('energy', f'{NAMES[case]}，ks a = {reach:g}', f'{wave}波：散乱 + 吸収 と，波から失われた分',
                             scattered[i] + lost[i, 1], lost[i, 0]))
    for ratio in (3 ** 0.5, 1.5, 2.2):
        rock = Rock(ratio, 1.0, 1.0)
        angle, section = cross_sections(DiscResponse(rock, 3.0, 1.0, Dry()), 3.0 / ratio, 3.0, 96)
        g = section[0].sum(-1)
        rows.append(('reciprocity', f'空，ks a = 3，vp/vs = {ratio:.3f}', 'g_PS/g_SP と 2(vp/vs)²', g[0, 1] / g[1, 0],
                     2 * ratio ** 2))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for case in ('dry', 'liquid'):
            limit, density = short_wave(3, case), 1e-3
            spread = disc.energy_transport(UNIT, Family(density, 2.0, FILLINGS[case]), np.array([20.0, 40.0]) / (2 * np.pi))
            for k, reach in enumerate((20, 40)):
                for i, mode in enumerate((spread.P, spread.S)):
                    name = f'波長が短い極限に近づく（ks a = {reach}），{NAMES[case]}'
                    rows.append(('short', name, f"{'PS'[i]}波：平均自由行程 × 密度 ÷ 半径",
                                 mode.mean_free_path[k] * density, limit['free'][i]))
                    rows.append(('short', name, f"{'PS'[i]}波：輸送平均自由行程 × 密度 ÷ 半径",
                                 mode.transport_mean_free_path[k] * density, limit['transport'][i]))
    sine = np.array([0.0, 0.3, 0.7, 0.95, 1.0])
    for reach in (3.0, 20.0, 40.0):
        values = []
        for extra in (0, 10):
            response = DiscResponse(UNIT, reach, 1.0, Dry())
            if extra:
                response = DiscResponse(UNIT, reach, 1.0, Dry(), response.highest + extra)
            values.append(np.array([part['compliance'][0] for k in (response.kp, response.ks)
                                    for part in response.to_plane_wave(k, sine)]))
        rows.append(('terms', f'空，ks a = {reach:g}', '展開の項を 10 増やしたときの変化（最大値に対する割合）',
                     np.abs(values[1] - values[0]).max() / np.abs(values[0]).max(), 0.0))
    rows += sum_rule()
    write('single', rows)
    show(rows)
    return rows


# ---------------------------------------------------------------- 平均的な波

def medium():
    rows, bulk0 = [], 3 - 4 / 3
    nu, freq = 0.25, 1e-4
    shear, bulk = 32 / 45 * (1 - nu) * (5 - nu) / (2 - nu), 16 / 9 * (1 - nu ** 2) / (1 - 2 * nu)
    slip_only = 32 * (1 - nu) / (15 * (2 - nu))

    def moduli(wave):
        mu = wave.S.velocity[0] ** 2
        return mu, wave.P.velocity[0] ** 2 - 4 * mu / 3

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mu, k = moduli(disc.coherent_wave(UNIT, Family(0.1, 2.0, Dry()), freq, form='compliance'))
        rows.append(('compliance', '空，密度 0.1', '剛性率', mu, 1 / (1 + shear * 0.1)))
        rows.append(('compliance', '空，密度 0.1', '体積弾性率 ÷ 母岩の値', k / bulk0, 1 / (1 + bulk * 0.1)))
        mu, k = moduli(disc.coherent_wave(UNIT, Family(0.1, 2.0, KawaharaYamashita()), freq, form='compliance'))
        rows.append(('compliance', '液体，密度 0.1', '剛性率', mu, 1 / (1 + slip_only * 0.1)))
        rows.append(('compliance', '液体，密度 0.1', '体積弾性率 ÷ 母岩の値', k / bulk0, 1.0))

        def change(density, y):
            v = (3 * y[1] - 2 * y[0]) / (2 * (3 * y[1] + y[0]))
            return [-y[0] * 32 / 45 * (1 - v) * (5 - v) / (2 - v), -y[1] * 16 / 9 * (1 - v ** 2) / (1 - 2 * v)]

        for density in (0.1, 0.2, 0.3):
            exact = solve_ivp(change, (0, density), [1.0, bulk0], rtol=1e-10, atol=1e-12).y[:, -1]
            wave = disc.coherent_wave(UNIT, Family(density, 2.0, Dry()), freq)
            case = f'空，密度 {density}，少しずつ加える方法'
            rows.append(('differential', case, 'S波速度', wave.S.velocity[0], np.sqrt(exact[0])))
            rows.append(('differential', case, 'P波速度', wave.P.velocity[0], np.sqrt(exact[1] + 4 * exact[0] / 3)))
    write('medium', rows)
    show(rows)
    return rows


# ---------------------------------------------------------------- モンテカルロ計算

def one_wave(velocity, free, forward=0.0, n_angles=90):
    """波が 1 種類の媒質．立体角あたりの散乱の強さが 1 + 3 forward cos θ に比例する（forward は余弦の平均）．"""
    angle = np.pi * (np.arange(n_angles) + 0.5) / n_angles
    shape = np.sin(angle) * (1 + 3 * forward * np.cos(angle))
    pattern = np.zeros((1, 2, 2, n_angles))
    pattern[0, 0, 0] = pattern[0, 1, 1] = shape / (shape.sum() * (angle[1] - angle[0]) * free)
    same = lambda: ModeTransport(np.ones(1), np.array([velocity]), np.array([free]), np.array([free / (1 - forward)]),
                                 np.array([np.inf]), np.array([np.inf]))
    return EnergyTransport(same(), same(), np.array([velocity * free / (3 * (1 - forward))]), np.ones(1), angle, pattern)


def tiling(reach, width):
    """原点から reach までをすき間なく覆う球殻．戻り値は (半径, 体積, 半径の 2 乗の平均)．"""
    inner = np.arange(0, reach, width)
    outer = inner + width
    return ((inner + outer) / 2, 4 * np.pi / 3 * (outer ** 3 - inner ** 3),
            0.6 * (outer ** 5 - inner ** 5) / (outer ** 3 - inner ** 3))


def steady(r, velocity, free, tau):
    """等方散乱で，散乱された波のエネルギー密度を時間について積分した値（距離 r．厳密な式を数値で積分する）．"""
    decay = 1 / free + 1 / (velocity * tau)

    def spectrum(k):
        if k < 1e-12:
            return 0.0
        direct = np.arctan(k / decay) / (velocity * k)
        return k * (velocity / free) * direct ** 2 / (1 - velocity / free * direct)

    return quad(spectrum, 0, np.inf, weight='sin', wvar=r, limit=400)[0] / (2 * np.pi ** 2 * r)


def paasschens(r, t, velocity, free):
    """等方散乱の散乱波のエネルギー密度の近似式（Paasschens 1997 の式 (26)）．"""
    x, inside = velocity * t / free, 1 - (r / (velocity * t)) ** 2
    reach = x * inside ** 0.75
    return (inside ** 0.125 / (4 * np.pi * free * velocity * t / 3) ** 1.5 * np.exp(reach - x)
            * np.sqrt(1 + 2.026 / reach))


def check_isotropic(n=200_000):
    rows, velocity = [], 1.3
    for free, forward in ((2.0, 0.0), (2.0, 0.3), (5.0, -0.2)):
        edges = np.arange(0, 20.0001, 1.0)
        radii, volume, square = tiling(velocity * 20 + 0.25, 0.25)
        result = disc.random_walk(one_wave(velocity, free, forward), radii, edges, p_share=0.0, n=n // 2, seed=3,
                                  ring_width=0.25)
        spread = (result.S * (volume * square)[:, None]).sum(0)
        reach = free / (1 - forward)
        exact = lambda t: 2 * reach ** 2 * (velocity * t / reach - 1 + np.exp(-velocity * t / reach))
        case = f'波が 1 種類，平均自由行程 {free:g}，余弦の平均 {forward:g}'
        for k in (4, 9, 19):
            rows.append(('isotropic', case, f'距離の 2 乗の平均（時刻 {edges[k]:g}–{edges[k + 1]:g}）', spread[k],
                         quad(exact, edges[k], edges[k + 1])[0] / (edges[k + 1] - edges[k])))
    radii, width = np.array([1.0, 3.0, 6.0, 12.0]), 0.2
    node, weight = np.polynomial.legendre.leggauss(4)
    for free, tau in ((2.0, 7.0), (2.0, 30.0), (20.0, 7.0)):
        edges = np.linspace(0, 8 * tau, 161)
        result = disc.random_walk(one_wave(velocity, free), radii, edges, p_share=0.0, n=n, seed=1,
                                  absorption_time=tau, ring_width=width)
        decay = 1 / free + 1 / (velocity * tau)
        for j, r in enumerate(radii):
            low, high = r - width / 2, r + width / 2
            volume = 4 * np.pi / 3 * (high ** 3 - low ** 3)
            scattered = sum(w * width / 2 * 4 * np.pi * x ** 2 * steady(x, velocity, free, tau)
                            for w, x in zip(weight, r + width / 2 * node)) / volume
            direct = (np.exp(-decay * low) - np.exp(-decay * high)) / (decay * velocity) / volume
            rows.append(('isotropic', f'波が 1 種類，平均自由行程 {free:g}，吸収の時定数 {tau:g}', f'時間積分 r={r:g}',
                         (result.S[j] * np.diff(edges)).sum(), scattered + direct))
    free, edges = 2.0, np.arange(0, 30.0001, 0.25)
    result = disc.random_walk(one_wave(velocity, free), radii, edges, p_share=0.0, n=n, seed=1, ring_width=width)
    for j, r in enumerate(radii):
        later = edges[:-1] > (r + width) / velocity + 0.25
        formula = np.array([quad(lambda t: paasschens(r, t, velocity, free), a, b)[0] / (b - a)
                            for a, b in zip(edges[:-1][later], edges[1:][later])])
        rows.append(('paasschens', f'波が 1 種類，平均自由行程 {free:g}（近似式との比較）', f'散乱波の和 r={r:g}',
                     result.S[j, later].sum(), formula.sum()))
    return rows


def theory(case, reach, density=0.1):
    """中身 case，母岩の S波の波数 × 半径 reach での disc.energy_transport の結果．"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return disc.energy_transport(UNIT, Family(density, 2.0, FILLINGS.get(case, case)),
                                     np.atleast_1d(reach) / (2 * np.pi))


def check_balance(n=60_000):
    """クラックによる散乱，無限に広い場合．P波だけ，S波だけを出したときのそれぞれについて調べる．"""
    rows = []
    for case in ('dry', 'liquid'):
        for reach in (1.5, 3.0, 6.0):
            m = theory(case, reach)
            speed = np.array([m.P.velocity[0], m.S.velocity[0]])
            mixing = 1 / (speed / np.array([m.P.conversion_length[0], m.S.conversion_length[0]])).sum()
            slowest = max(m.P.transport_mean_free_path[0], m.S.transport_mean_free_path[0]) / speed.min()
            edges = np.linspace(0, 30 * max(mixing, slowest), 31)
            width = speed.max() * edges[-1] / 400
            radii, volume, square = tiling(speed.max() * edges[-1] + width, width)
            for share, source in ((1.0, 'P'), (0.0, 'S')):
                result = disc.random_walk(m, radii, edges, p_share=share, n=n, seed=2, ring_width=width)
                energy = [(part * volume[:, None]).sum(0) for part in (result.P, result.S)]
                spread = (result.total * (volume * square)[:, None]).sum(0)
                late = slice(20, 30)
                name = f'{NAMES[case]}，ks a = {reach:g}，密度 0.1，{source}波を出す'
                rows.append(('balance', name, 'S波と P波のエネルギーの比（後半）',
                             energy[1][late].sum() / energy[0][late].sum(), m.s_to_p_energy[0]))
                rows.append(('balance', name, '距離の 2 乗の平均が増える速さ ÷ 6',
                             np.polyfit(result.time[late], spread[late], 1)[0] / 6, m.diffusivity[0]))
    return rows


def check_absorption(n=200_000):
    """中身に粘性があるクラック，無限に広い場合．P波と S波を半分ずつ出し，それぞれのエネルギーの減り方を見る．"""
    m = theory(KawaharaYamashita(0.02), 3.0)
    speed = np.array([m.P.velocity[0], m.S.velocity[0]])
    absorb = speed / np.array([m.P.absorption_length[0], m.S.absorption_length[0]])
    convert = speed / np.array([m.P.conversion_length[0], m.S.conversion_length[0]])
    change = np.array([[-absorb[0] - convert[0], convert[1]], [convert[0], -absorb[1] - convert[1]]])
    edges = np.linspace(0, 2 / absorb[1], 21)
    width = speed.max() * edges[-1] / 300
    radii, volume, _ = tiling(speed.max() * edges[-1] + width, width)
    result = disc.random_walk(m, radii, edges, p_share=0.5, n=n, seed=9, ring_width=width)
    measured = np.array([(part * volume[:, None]).sum(0) for part in (result.P, result.S)])
    rates, vectors = np.linalg.eig(change)
    grow = (np.exp(np.outer(edges[1:], rates)) - np.exp(np.outer(edges[:-1], rates))) / rates
    expected = (vectors @ (grow / np.diff(edges)[:, None] * np.linalg.solve(vectors, [0.5, 0.5])).T).real
    case = (f'粘性のある液体（σ = 0.02），ks a = 3，密度 0.1（吸収の距離 P {m.P.absorption_length[0]:.0f}，'
            f'S {m.S.absorption_length[0]:.0f}）')
    return [('absorb', case, f'{wave}波のエネルギー（時刻 {result.time[k]:.0f}）', measured[i, k], expected[i, k])
            for k in (9, 19) for i, wave in enumerate('PS')]


def check_leak(n=60_000):
    """クラックが球の中だけにある場合．つり合った割合で P波と S波を出し，中に残るエネルギーの減り方を見る．"""
    rows = []
    for case, radius in (('dry', 20.0), ('dry', 40.0), ('liquid', 80.0)):
        m = theory(case, 3.0)
        speed = np.array([m.P.velocity[0], m.S.velocity[0]])
        share = np.array([1.0, m.s_to_p_energy[0]]) / (1 + m.s_to_p_energy[0])
        transport = 3 * m.diffusivity[0] / (share * speed).sum()        # エネルギーで平均した輸送平均自由行程
        expected = m.diffusivity[0] * (np.pi / (radius + MILNE * transport)) ** 2
        edges = np.linspace(0, 5.5 / expected, 101)
        radii, volume, _ = tiling(radius, radius / 40)
        result = disc.random_walk(m, radii, edges, None, radius, share[0], n, 5, ring_width=radius / 40)
        inside = (result.total * volume[:, None]).sum(0)
        late = (inside < 0.3) & (inside > 0.01)
        rows.append(('leak', f'{NAMES[case]}，ks a = 3，球の半径 {radius:g}（輸送平均自由行程の {radius / transport:.1f} 倍）',
                     '中のエネルギーが減る速さ（拡散の近似との比較）',
                     -np.polyfit(result.time[late], np.log(inside[late]), 1)[0], expected))
    return rows


def walk():
    rows = []
    for check in (check_isotropic, check_balance, check_absorption, check_leak):
        rows += check()
        print(f'{check.__name__} 終了', flush=True)
    write('walk', rows)
    show(rows)
    return rows


# ---------------------------------------------------------------- 公表された 3 次元の差分計算

# Saenger, Krüger & Shapiro (2004, Geophys. Prospect., 52, 183-195)．向きがランダムな円盤状のクラック（厚さ 1 格子）を
# 置いた 3 次元の差分計算で，平面波を通し，受信点の面で平均した波形から速度と減衰を求めている．
# 格子間隔 0.2 mm，vp = 5100 m/s，vs = 2944 m/s，密度 2540 kg/m3．クラックの半径は 31.5 格子（模型 8 だけ 41.5 格子），
# クラックのある層の厚さは 400 格子（模型 8 だけ 500 格子）．中身は真空か水（vp = 1485 m/s，密度 1000 kg/m3）．
# PDF の図は線や点の座標がそのまま入っているので，座標と軸の目盛りから直した値である（読み取りの誤差は 0.001 以下）．
GRID = 0.0002
SAENGER_ROCK = Rock(5100.0, 2944.0, 2540.0)
SAENGER_SIGMA = 71.6e3      # 入射波の振幅スペクトルは exp(-f²/(2σ²))．図 4(a) の点線と，図 3 の波形の半値幅 5.24 μs から
# 水の入ったクラックの厚さは，表 1 の空隙率と枚数から求めた体積 ÷ 面積（1.155 格子）とする
SAENGER_WATER = FluidFilled(Fluid(1000.0 * 1485.0 ** 2, 1000.0), aperture=1.155 * GRID, flow=False)

# 図 4(a)：平均的な P波の振幅の透過率（模型 7.1–7.3，空のクラック）．周波数 [kHz] と透過率．
# 密度は，図の説明では 0.045，表 1 の枚数と大きさからは 0.052 になる（速度の図 5 は 0.052 の位置に点がある）
SAENGER_PATH = 400 * GRID
SAENGER = (
    (58.1, 1.011), (61.0, 0.988), (63.9, 0.960), (66.9, 0.933), (69.8, 0.913), (72.7, 0.902), (75.6, 0.901),
    (78.5, 0.907), (81.4, 0.915), (84.3, 0.917), (87.2, 0.909), (90.1, 0.886), (93.0, 0.848), (95.9, 0.797),
    (98.8, 0.739), (101.7, 0.681), (104.6, 0.635), (107.5, 0.609), (110.5, 0.604), (113.4, 0.613), (116.3, 0.623),
    (119.2, 0.626), (122.1, 0.614), (125.0, 0.584), (127.9, 0.537), (130.8, 0.479), (133.7, 0.420), (136.6, 0.375),
    (139.5, 0.355), (142.4, 0.363), (145.3, 0.386), (148.2, 0.408), (151.1, 0.417), (154.1, 0.407), (157.0, 0.380),
    (159.9, 0.343), (162.8, 0.311), (165.7, 0.299), (168.6, 0.310), (171.5, 0.331), (174.4, 0.349), (177.3, 0.354),
    (180.2, 0.338), (183.1, 0.305), (186.0, 0.266), (188.9, 0.245), (191.8, 0.258), (194.7, 0.308))
SAENGER_BANDS = ((70, 100), (100, 130), (130, 160), (160, 190), (70, 190))      # 平均をとる帯域 [kHz]

# 図 5, 6, 8, 9, 7：平均した波形の山の遅れから求めた速度 ÷ 母岩の速度．
# (図, 波, 中身, 交わるか, ((クラックの枚数, 半径 [格子], 層の大きさ [格子], 差分の値, 誤差の棒の半分), ...))
CUBE, LONG, WIDE = (400, 400, 400), (300, 300, 400), (250, 250, 500)
SAENGER_VELOCITY = (
    ('図 5', 'P', 'dry', False, ((20, 31.5, CUBE, 0.98605, 0.0), (40, 31.5, CUBE, 0.96858, 0.0004),
                                 (80, 31.5, CUBE, 0.94370, 0.0), (60, 31.5, LONG, 0.92730, 0.0046),
                                 (30, 41.5, WIDE, 0.90175, 0.0070), (160, 31.5, CUBE, 0.89295, 0.0033),
                                 (320, 31.5, CUBE, 0.78256, 0.0026))),
    ('図 6', 'S', 'dry', False, ((80, 31.5, CUBE, 0.97070, 0.0), (160, 31.5, CUBE, 0.94587, 0.0),
                                 (240, 31.5, CUBE, 0.91445, 0.0), (320, 31.5, CUBE, 0.88566, 0.0012))),
    ('図 8', 'P', 'water', False, ((80, 31.5, CUBE, 0.97638, 0.0013), (160, 31.5, CUBE, 0.95332, 0.0),
                                   (320, 31.5, CUBE, 0.90868, 0.0028))),
    ('図 9', 'S', 'water', False, ((80, 31.5, CUBE, 0.97436, 0.0), (160, 31.5, CUBE, 0.95143, 0.0),
                                   (240, 31.5, CUBE, 0.92623, 0.0), (320, 31.5, CUBE, 0.90108, 0.0019))),
    ('図 7', 'P', 'dry', True, ((80, 31.5, CUBE, 0.9386, 0.0), (160, 31.5, CUBE, 0.8926, 0.0),
                                (320, 31.5, CUBE, 0.7924, 0.0), (700, 31.5, CUBE, 0.6325, 0.0),
                                (1000, 31.5, CUBE, 0.5535, 0.0), (1200, 31.5, CUBE, 0.4894, 0.0),
                                (2000, 31.5, CUBE, 0.3407, 0.0))),
)
# 図 3：模型 7.1 の平均した波形（クラックのない模型と，ある模型）．saenger2004_fig3.csv に，0.1 μs ごとの値を置いた
SAENGER_TRACES = Path(__file__).parent / 'saenger2004_fig3.csv'


def attenuation_published():
    """図 4 の差分計算（空のクラック）と，平均的な P波の減衰係数を比べる．

    差分計算の曲線は 25–30 kHz の周期で波打っている（層の中の往復などによる）ので，30 kHz の幅で平均して比べる．
    波長が長い極限の式（Hudson 1981．周波数の 4 乗に比例）の値も並べる．70 kHz より下は，透過率が 1 に近く，
    波打ちのほうが大きいので使わない．
    """
    rock, radius = SAENGER_ROCK, 31.5 * GRID
    freq = np.array([f for f, _ in SAENGER]) * 1e3
    seen = -np.log([a for _, a in SAENGER]) / SAENGER_PATH
    low = 0.05 * rock.vs / (2 * np.pi * radius)                  # ks a = 0.05．ここから 4 乗で延ばす
    rows, curves = [], [freq / 1e3, 2 * np.pi * freq * radius / rock.vp, seen]
    for density in (0.045, 0.052):
        family = Family(density, 2 * radius, Dry())
        decay = disc.coherent_wave(rock, family, freq).P.wavenumber.imag
        long = disc.coherent_wave(rock, family, low, form='ky').P.wavenumber.imag[0] * (freq / low) ** 4
        curves += [decay, long]
        for start, stop in SAENGER_BANDS:
            use = (freq >= start * 1e3) & (freq <= stop * 1e3)
            reach = 2 * np.pi * np.array([start, stop]) * 1e3 * radius / rock.vp
            case = f'図 4，空，密度 {density}，{start}–{stop} kHz（kp a = {reach[0]:.2f}–{reach[1]:.2f}）'
            rows.append(('attenuation', case, 'P波の振幅の減衰係数の平均 [1/m]．reference は差分計算',
                         decay[use].mean(), seen[use].mean()))
            rows.append(('long-wave', case, '波長が長い極限の式での値 [1/m]．reference は差分計算',
                         long[use].mean(), seen[use].mean()))
    with open(RESULTS / 'disc_published_attenuation.csv', 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['frequency_khz', 'kp_a', 'finite_difference', 'theory_0.045', 'long_wave_0.045',
                         'theory_0.052', 'long_wave_0.052'])
        writer.writerows([f'{v:.5g}' for v in row] for row in zip(*curves))
    return rows


def pulse_through(rock, family, wave, thickness):
    """理論の平均的な波で，Saenger ほか (2004) と同じ測り方をする．

    入射波（ガウス型の波形）に exp(i (K - k) × 厚さ) を掛けて層を通ったあとの波形を作り，山の遅れと高さを読む．
    戻り値は (山の遅れから求めた層の中の速度 ÷ 母岩の速度，山の高さ ÷ 入射波の山の高さ，山の遅れ [s])．
    """
    freq = np.arange(1.0, 321.0, 4.0) * 1e3
    time = np.arange(-6.0, 60.0, 0.004) * 1e-6
    speed = rock.vp if wave == 'P' else rock.vs
    spectrum = np.exp(-freq ** 2 / (2 * SAENGER_SIGMA ** 2))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')                         # 交わるクラックの密度は，理論の目安を超える
        mean = getattr(disc.coherent_wave(rock, family, freq), wave)
    passed = spectrum * np.exp(1j * (mean.wavenumber - 2 * np.pi * freq / speed) * thickness)
    pulse = (np.exp(-2j * np.pi * np.outer(time, freq)) * passed).real.sum(1)
    i = int(pulse.argmax())
    a, b, c = pulse[i - 1:i + 2]
    delay = time[i] + 0.5 * (a - c) / (a - 2 * b + c) * (time[1] - time[0])
    return 1 / (1 + delay * speed / thickness), pulse[i] / spectrum.sum(), delay


def velocity_published():
    """図 5–9 の差分計算の速度を，理論で同じ測り方をした値と比べる．波長が長い極限の速度も並べる．

    S波の入射波は P波と同じ波形とした．水の入ったクラックは，その場の圧縮だけのばね（流れなし）で表す．
    図 7 のクラックは互いに交わっている（理論は交わりを考えていない）．
    """
    rock, rows, points = SAENGER_ROCK, [], []
    for figure, wave, filling, crossing, models in SAENGER_VELOCITY:
        speed = rock.vp if wave == 'P' else rock.vs
        for count, radius, size, seen, bar in models:
            density = count * radius ** 3 / np.prod(size)
            family = Family(density, 2 * radius * GRID, Dry() if filling == 'dry' else SAENGER_WATER)
            found, height, _ = pulse_through(rock, family, wave, size[2] * GRID)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                still = getattr(disc.coherent_wave(rock, family, 100.0), wave).velocity[0] / speed
            name = {'dry': '空', 'water': '水'}[filling] + ('（交わる）' if crossing else '')
            case = f'{figure}，{name}，{wave}波，密度 {density:.3f}'
            label = 'crossing' if crossing else 'velocity'
            rows.append((label, case, '山の遅れから求めた速度 ÷ 母岩の速度．reference は差分計算', found, seen))
            rows.append((label + '-drop', case, '速度の低下（1 - 速度の比）．reference は差分計算', 1 - found, 1 - seen))
            rows.append((label + '-static', case, '波長が長い極限の速度 ÷ 母岩の速度．reference は差分計算', still, seen))
            points.append((figure[2:], wave, filling, int(crossing), f'{density:.5f}', seen, bar, f'{found:.5f}',
                           f'{still:.5f}', f'{height:.4f}'))
    with open(RESULTS / 'disc_published_velocity.csv', 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['figure', 'wave', 'filling', 'crossing', 'density', 'finite_difference', 'half_bar', 'theory',
                         'long_wave', 'peak_height'])
        writer.writerows(points)
    return rows


def waveform_published():
    """図 3 の平均した波形（模型 7.1，空のクラック，P波）と，理論で作った波形を比べる．

    理論の波形は，クラックのない模型の波形のスペクトルに exp(i (K - k) × 層の厚さ) を掛けて作る．差分計算の波形には，
    山のあとに層の中の往復などによる波が続くが，理論の波形にはそれがない．
    """
    time, plain, cracked = np.loadtxt(SAENGER_TRACES, delimiter=',', skiprows=1).T
    rock, n = SAENGER_ROCK, 4096
    freq = np.fft.rfftfreq(n, (time[1] - time[0]) * 1e-6)
    use = (freq > 0) & (freq < 400e3)
    mean = disc.coherent_wave(rock, Family(60 * 31.5 ** 3 / np.prod(LONG), 2 * 31.5 * GRID, Dry()), freq[use]).P
    passed = np.zeros(len(freq), complex)
    passed[0] = 1.0
    passed[use] = np.exp(1j * (mean.wavenumber - 2 * np.pi * freq[use] / rock.vp) * LONG[2] * GRID)
    model = np.fft.irfft(np.fft.rfft(plain, n) * np.conj(passed), n)[:len(time)]     # numpy の FFT は exp(-iωt) と逆の符号

    def peak(trace):
        i = int(trace.argmax())
        a, b, c = trace[i - 1:i + 2]
        shift = 0.5 * (a - c) / (a - 2 * b + c)
        return time[i] + shift * (time[1] - time[0]), b - 0.25 * (a - c) * shift

    start = peak(plain)
    found, seen = peak(model), peak(cracked)
    main = time <= 40.0
    case = '図 3，空，P波，模型 7.1（密度 0.052）の平均した波形'
    rows = [('waveform', case, '山の高さ ÷ クラックなしの山の高さ．reference は差分計算', found[1] / start[1], seen[1] / start[1]),
            ('waveform', case, '山の遅れ [μs]．reference は差分計算', found[0] - start[0], seen[0] - start[0]),
            ('waveform-gap', case, '波形の差の RMS ÷ 山の高さ（40 μs まで）',
             np.sqrt(np.mean((model - cracked)[main] ** 2)) / seen[1], 0.0)]
    with open(RESULTS / 'disc_published_waveform.csv', 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['time_us', 'without_cracks', 'with_cracks', 'theory'])
        writer.writerows((f'{t:.1f}', f'{a:.4f}', f'{b:.4f}', f'{m:.4f}') for t, a, b, m in zip(time, plain, cracked, model))
    return rows


def published():
    rows = attenuation_published() + velocity_published() + waveform_published()
    write('published', rows)
    show(rows)
    return rows


# ---------------------------------------------------------------- 2 次元との比較

def rise(length_per_wavelength, transport, factor):
    """波長を長くしていったとき，輸送平均自由行程が最小値の factor 倍になる クラック長 ÷ 波長（対数で補間）．"""
    lowest = int(np.argmin(transport))
    x, y = np.log(length_per_wavelength[:lowest + 1]), np.log(transport[:lowest + 1])
    level = y[-1] + np.log(factor)
    for j in range(len(x) - 1, 0, -1):
        if y[j - 1] >= level >= y[j]:
            return float(np.exp(x[j] + (level - y[j]) / (y[j - 1] - y[j]) * (x[j - 1] - x[j])))
    return np.nan


def compare():
    """2 次元と 3 次元の理論値を，同じ決め方で並べる．表は observations/theory_grid.py が作る．"""
    from observations.compare import CONNECTED, Cracks
    from observations.theory_grid import DENSITY, FILLINGS as TABLED, KA, KA_DISC, load

    rows, curves, kept = [], [], {}
    labels = dict(zip(TABLED, ('dry', 'gas', 'liquid')))
    shared = DENSITY <= CONNECTED + 1e-9                   # 2 次元と 3 次元を同じ密度で比べる範囲
    for dimension, (tables, ka) in ((2, (load(), KA)), (3, (load(True), KA_DISC))):
        for name, table in tables.items():
            cracks = Cracks(table, ka=ka)
            use = DENSITY <= (CONNECTED if dimension == 3 else DENSITY.max()) + 1e-9
            product = (cracks.shortest * DENSITY)[use]
            case = f'{dimension} 次元，{name}'
            rows.append(('bound', case, '輸送平均自由行程 ÷ 波長 の下限 × 密度（最小）', product.min(), 0.0))
            rows.append(('bound', case, '輸送平均自由行程 ÷ 波長 の下限 × 密度（最大）', product.max(), 0.0))
            rows.append(('bound', case, 'そのときの クラック長 ÷ 波長（最小）', cracks.best_length[use].min(), 0.0))
            rows.append(('bound', case, 'そのときの クラック長 ÷ 波長（最大）', cracks.best_length[use].max(), 0.0))
            ratio = (table['qinv_P'] / table['qinv_S'])[use]
            rows.append(('ratio', case, 'P波と S波の減衰の比（最小）', ratio.min(), 0.0))
            rows.append(('ratio', case, 'P波と S波の減衰の比（最大）', ratio.max(), 0.0))
            kept[dimension, name, 'bound'] = cracks.shortest[shared]
            for factor in (2, 10):
                found = [rise(cracks.reach[i] / np.pi, table['transport_S'][i], factor) for i in np.flatnonzero(use)]
                for end, value in (('最小', min(found)), ('最大', max(found))):
                    rows.append(('rise', case, f'S波の輸送平均自由行程が最小値の {factor} 倍になる クラック長 ÷ 波長（{end}）',
                                 value, 0.0))
                kept[dimension, name, factor] = np.array([rise(cracks.reach[i] / np.pi, table['transport_S'][i], factor)
                                                          for i in np.flatnonzero(shared)])
            for kind, wavenumber in (('S', ka), ('P', ka / UNIT.vp)):
                height = table['qinv_' + kind][0] / DENSITY[0]
                top = height.argmax()
                rows.append(('peak', case, f'{kind}波の減衰 ÷ 密度 の最大（密度 {DENSITY[0]}）', height[top], 0.0))
                rows.append(('peak', case, f'そのときの k{kind.lower()} a', wavenumber[top], 0.0))
            for i in (0, int(np.argmin(np.abs(DENSITY - 0.1)))):         # 図に使う曲線（最も低い密度と，密度 0.1）
                for j, reach in enumerate(ka):
                    curves.append((dimension, labels[name], f'{DENSITY[i]:g}', f'{reach:.5g}',
                                   f'{cracks.reach[i, j] / np.pi:.5g}',
                                   f"{table['qinv_P'][i, j] / DENSITY[i]:.5g}", f"{table['qinv_S'][i, j] / DENSITY[i]:.5g}",
                                   f"{table['free_S'][i, j] * DENSITY[i]:.5g}",
                                   f"{table['transport_S'][i, j] * DENSITY[i]:.5g}",
                                   f"{table['transport_P'][i, j] * DENSITY[i]:.5g}",
                                   f"{table['transport_S'][i, j] * cracks.reach[i, j] / (2 * np.pi) * DENSITY[i]:.5g}",
                                   f"{table['velocity_S'][i, j]:.5g}", f"{table['velocity_P'][i, j]:.5g}"))
    for name in TABLED:                                    # 同じ密度どうしで，3 次元 ÷ 2 次元
        case = f'3 次元 ÷ 2 次元，{name}'
        for key, label in (('bound', '輸送平均自由行程 ÷ 波長 の下限'), (2, '輸送平均自由行程が最小値の 2 倍になる クラック長 ÷ 波長'),
                           (10, '輸送平均自由行程が最小値の 10 倍になる クラック長 ÷ 波長')):
            ratio = kept[3, name, key] / kept[2, name, key]
            rows.append(('same-density', case, f'{label}（密度 {DENSITY[shared][0]:g}–{DENSITY[shared][-1]:g}．最小）',
                         ratio.min(), 0.0))
            rows.append(('same-density', case, f'{label}（密度 {DENSITY[shared][0]:g}–{DENSITY[shared][-1]:g}．最大）',
                         ratio.max(), 0.0))
    write('compare', rows)
    with open(RESULTS / 'disc_curves.csv', 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['dimension', 'filling', 'density', 'ks_a', 'length_per_wavelength', 'qinv_p_per_density',
                         'qinv_s_per_density', 'free_s_density_per_a', 'transport_s_density_per_a',
                         'transport_p_density_per_a', 'transport_s_per_wavelength_density', 'velocity_s', 'velocity_p'])
        writer.writerows(curves)
    show(rows)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('single', 'medium', 'walk', 'compare', 'published'))
    {'single': single, 'medium': medium, 'walk': walk, 'compare': compare,
     'published': published}[parser.parse_args().command]()
