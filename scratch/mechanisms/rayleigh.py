"""レイリー波の速度変化への換算と，クラックの向きによる P波，SV波，SH波の違い（理論だけ）．

    python3 scratch/mechanisms/rayleigh.py        # rayleigh.log と同じ表を画面に出す

雑微動の相互相関ではレイリー波が卓越する．クラックの状態の変化が P波と S波の速度をどう変えるかはこれまでの計算で求まるので，
それをレイリー波の位相速度の変化に直す係数を出す．波の計算（境界積分法）には地表がなく，レイリー波そのものは入っていない．
  (1) 一様な半無限体でのレイリー波の速度と，P波速度，S波速度への感度（レイリーの式を数値的に微分）
  (2) クラックの密度あたりのレイリー波の速度変化（sensitivity.csv の密度 0.1 での値を使う）と，
      密度が 0.10 から 0.11 に増えたときの速度変化（レイリーの式を前後の状態で解く）
  (3) 深さ方向の感度（一様な半無限体の固有関数から変分で求める．合計が (1) と合うことを確かめる）
  (4) 向きのそろった円盤状のクラック（3 次元，まばらで波長より十分短い極限）での，P波，SV波，SH波の速度変化．
      クラックによるコンプライアンスの式（Sayers & Kachanov 1995 の形．記憶から書いたもので，原論文とは照合していない）を使い，
      向きがランダムな場合を crackscatter.disc の値と比べる
  (5) 2 次元の線状のクラックでの，断面内の S波（SV）と面外の S波（SH）の違い（まばらな極限の式．断面内は crackscatter と比べる）
どれも速度（平均的な波）だけの計算で，散乱による相関の低下は扱わない．
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import csv
import warnings

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.optimize import brentq

from crackscatter import Dry, Family, KawaharaYamashita, coherent_wave, disc
from validation.dense_media import UNIT

NU = 0.25                                     # クラックのない岩石のポアソン比（P波速度 √3，S波速度 1）
SHARE = {2: 0.27, 3: 0.10}                    # コーダの中で P波として進む時間の割合（2 次元は測った値，3 次元は等分配の見積もり）
NAMES = {'dry': '空', 'gas': 'ガス入り（C = 1）', 'liquid': '液体入り（開口しない）'}


# ---- (1) レイリーの式 --------------------------------------------------------------------------------------------------

def rayleigh_speed(vp, vs):
    """一様な半無限体のレイリー波の速度（レイリーの式の根）．"""
    ratio = (vs / vp) ** 2
    equation = lambda c: (2 - c ** 2) ** 2 - 4 * np.sqrt(1 - ratio * c ** 2) * np.sqrt(1 - c ** 2)
    return vs * brentq(equation, 0.3, 0.9999, xtol=1e-15)


def rayleigh_sensitivity(vp, vs, step=1e-5):
    """(d ln c / d ln vp, d ln c / d ln vs)．一様な半無限体では和が 1 になる．"""
    speed = lambda p, s: np.log(rayleigh_speed(p, s))
    to_p = (speed(vp * (1 + step), vs) - speed(vp * (1 - step), vs)) / (2 * step)
    to_s = (speed(vp, vs * (1 + step)) - speed(vp, vs * (1 - step))) / (2 * step)
    return to_p, to_s


# ---- (3) 深さ方向の感度 ------------------------------------------------------------------------------------------------

def depth_kernels(vp, vs, deepest=12.0, count=240001):
    """深さ z（レイリー波の波長を 1 とする）ごとの感度 (z, K_P, K_S)．dc/c = ∫ (K_P dvp/vp + K_S dvs/vs) dz．密度は変えない．

    変位を u_x = r1(z) exp(i(kx - ωt))，u_z = i r2(z) exp(i(kx - ωt)) と書く（z は下向き）．エネルギーの積分
        I1 = 1/2 ∫ ρ (r1² + r2²)，I2 = 1/2 ∫ [(λ+2μ) r1² + μ r2²]，I3 = ∫ [λ r1 r2' - μ r2 r1']，I4 = 1/2 ∫ [(λ+2μ) r2'² + μ r1'²]
    は ω² I1 = k² I2 + k I3 + I4 を満たし，群速度は U = (2k I2 + I3) / (2ω I1)．弾性定数を変えたときの位相速度の変化は
        dc/c = ∫ [dλ2μ (k r1 + r2')² / 2 + dμ ((k r2 - r1')² - 4 k r1 r2') / 2] dz / (2 k² c U I1)
    """
    c = rayleigh_speed(vp, vs)
    k = 2 * np.pi
    qa, qb = np.sqrt(1 - (c / vp) ** 2), np.sqrt(1 - (c / vs) ** 2)
    b = (1 + qb ** 2) / 2
    z = np.linspace(0.0, deepest, count)
    ea, eb = np.exp(-k * qa * z), np.exp(-k * qb * z)
    r1, r2 = ea - b * eb, qa * (ea - eb / b)
    d1, d2 = -k * qa * ea + b * k * qb * eb, qa * (-k * qa * ea + k * qb * eb / b)
    rho, hard, mu = 1.0, vp ** 2, vs ** 2
    lam = hard - 2 * mu
    i1 = 0.5 * trapezoid(rho * (r1 ** 2 + r2 ** 2), z)
    i2 = 0.5 * trapezoid(hard * r1 ** 2 + mu * r2 ** 2, z)
    i3 = trapezoid(lam * r1 * d2 - mu * r2 * d1, z)
    i4 = 0.5 * trapezoid(hard * d2 ** 2 + mu * d1 ** 2, z)
    omega = c * k
    group = (2 * k * i2 + i3) / (2 * omega * i1)
    scale = 2 * k ** 2 * c * group * i1
    to_p = hard * (k * r1 + d2) ** 2 / scale
    to_s = mu * ((k * r2 - d1) ** 2 - 4 * k * r1 * d2) / scale
    checks = dict(balance=(k ** 2 * i2 + k * i3 + i4) / (omega ** 2 * i1), group=group / c, surface=(r1[0], r2[0]))
    return z, to_p, to_s, checks


# ---- (4) 円盤状のクラックの向き ----------------------------------------------------------------------------------------

def sphere(count=16):
    """球面上で一様な法線の分点と重み（4 次までの積が厳密に平均できる数）．"""
    x, w = np.polynomial.legendre.leggauss(count)
    phi = 2 * np.pi * (np.arange(count) + 0.5) / count
    sine = np.sqrt(1 - x ** 2)
    normals = np.stack([np.outer(sine, np.cos(phi)), np.outer(sine, np.sin(phi)), np.outer(x, np.ones(count))], -1).reshape(-1, 3)
    return normals, np.repeat(w / 2, count) / count


def ring(count=16):
    """鉛直なクラック（法線が水平）で，走向がランダムな場合の法線と重み．"""
    phi = np.pi * (np.arange(count) + 0.5) / count
    return np.stack([np.cos(phi), np.sin(phi), np.zeros(count)], -1), np.full(count, 1 / count)


ORIENTATIONS = {'向きがランダム': sphere(), '水平なクラック（法線が鉛直）': (np.array([[0.0, 0.0, 1.0]]), np.ones(1)),
                '鉛直なクラック，走向はランダム': ring()}
WAVES = {'水平に進む P波': ((1, 0, 0), (1, 0, 0)), '水平に進む SV波': ((1, 0, 0), (0, 0, 1)), '水平に進む SH波': ((1, 0, 0), (0, 1, 0)),
         '鉛直に進む P波': ((0, 0, 1), (0, 0, 1)), '鉛直に進む S波': ((0, 0, 1), (1, 0, 0))}


def crack_compliance(normals, weights, opening):
    """密度 1 あたりの，クラックによるコンプライアンス（剛性率を 1 とする．4 階のテンソル）．

    円盤状のクラック 1 枚の，面に沿う向きのコンプライアンスを B_T，面に垂直な向きを B_N とすると（Sayers & Kachanov 1995 の形），
        ΔS_ijkl = 1/4 (δ_ik α_jl + δ_il α_jk + δ_jk α_il + δ_jl α_ik) + β_ijkl，
        α_ij = h <n_i n_j>，β_ijkl = h (B_N / B_T - 1) <n_i n_j n_k n_l>，h = 32 (1 - ν²) / (3 E (2 - ν)) × 密度．
    空のクラックは B_N / B_T = 1 - ν/2，開口しない（液体入りの）クラックは B_N = 0．opening は B_N / B_T．
    """
    young = 2 * (1 + NU)
    h = 32 * (1 - NU ** 2) / (3 * young * (2 - NU))
    alpha = h * np.einsum('n,ni,nj->ij', weights, normals, normals)
    beta = h * (opening - 1) * np.einsum('n,ni,nj,nk,nl->ijkl', weights, normals, normals, normals, normals)
    eye = np.eye(3)
    return 0.25 * (np.einsum('ik,jl->ijkl', eye, alpha) + np.einsum('il,jk->ijkl', eye, alpha) + np.einsum('jk,il->ijkl', eye, alpha)
                   + np.einsum('jl,ik->ijkl', eye, alpha)) + beta


def speed_change(compliance, direction, motion):
    """密度あたりの速度変化 d ln v / dε（1 次）．進行方向 direction，振動の向き motion の平面波．"""
    p, u = np.array(direction, float), np.array(motion, float)
    lam = 2 * NU / (1 - 2 * NU)                                   # 剛性率を 1 とした λ
    strain = 0.5 * (np.outer(p, u) + np.outer(u, p))
    stress = lam * np.trace(strain) * np.eye(3) + 2 * strain
    modulus = np.einsum('ij,ij->', stress, strain)               # ρ v²
    return -np.einsum('ij,ijkl,kl->', stress, compliance, stress) / (2 * modulus)


def package_slope(dimension, filling, density=1e-3, half=0.01, omega=1.0):
    """crackscatter の理論での，密度が低く波長が長いときの (d ln vp / dε, d ln vs / dε)．向きはランダム．"""
    theory = coherent_wave if dimension == 2 else disc.coherent_wave
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        wave = theory(UNIT, Family(density, 2 * half, filling), [omega / (2 * np.pi)])
    return (wave.P.velocity[0] / UNIT.vp - 1) / density, (wave.S.velocity[0] / UNIT.vs - 1) / density


def main():
    print('(1) 一様な半無限体のレイリー波の速度 c と，P波速度，S波速度への感度（d ln c / d ln v）')
    states = [('クラックのない岩石', 3 ** 0.5, 1.0)]
    slopes, steps = {}, {}
    with open(HERE / 'sensitivity.csv', newline='') as f:
        rows = list(csv.DictReader(f))
    for dimension in (2, 3):
        for name in NAMES:
            pick = sorted((r for r in rows if int(r['dimension']) == dimension and r['filling'] == name), key=lambda r: float(r['density']))
            e = np.array([float(r['density']) for r in pick])
            vp, vs = (np.array([float(r[key]) for r in pick]) for key in ('vp', 'vs'))
            at = int(np.argmin(abs(e - 0.1)))
            slope = [float(np.gradient(np.log(v), e)[at]) for v in (vp, vs)]
            slopes[dimension, name] = (vp[at], vs[at], *slope)
            after = int(np.argmin(abs(e - 0.11)))
            steps[dimension, name] = (vp[at], vs[at], vp[after], vs[after])
            states.append((f'{dimension} 次元，{NAMES[name]}，密度 0.1', vp[at], vs[at]))
    for text, vp, vs in states:
        to_p, to_s = rayleigh_sensitivity(vp, vs)
        print(f'  {text}：vp/vs = {vp / vs:.3f}，c = S波の {rayleigh_speed(vp, vs) / vs:.4f} 倍，P波へ {to_p:.3f}，S波へ {to_s:.3f}（和 {to_p + to_s:.4f}）')

    print('\n(2) クラックの密度あたりの速度変化 d ln v / dε（密度 0.1，向きはランダム，変化は一様）．レイリー波 = P波への感度 × P + S波への感度 × S')
    print('    コーダの見積もりは f × P + (1 - f) × S（f は P波として進む時間の割合．2 次元 0.27，3 次元 0.10）')
    out = []
    for (dimension, name), (vp, vs, slope_p, slope_s) in slopes.items():
        to_p, to_s = rayleigh_sensitivity(vp, vs)
        surface = to_p * slope_p + to_s * slope_s
        coda = SHARE[dimension] * slope_p + (1 - SHARE[dimension]) * slope_s
        vp0, vs0, vp1, vs1 = steps[dimension, name]
        f = SHARE[dimension]
        step = dict(P=vp1 / vp0 - 1, S=vs1 / vs0 - 1, rayleigh=rayleigh_speed(vp1, vs1) / rayleigh_speed(vp0, vs0) - 1,
                    coda=1 / (f * vp0 / vp1 + (1 - f) * vs0 / vs1) - 1)
        out.append(dict(dimension=dimension, filling=name, P=slope_p, S=slope_s, rayleigh=surface, coda=coda,
                        **{f'step_{key}': 100 * value for key, value in step.items()}))
        print(f'  {dimension} 次元，{NAMES[name]}：P {slope_p:+.2f}，S {slope_s:+.2f}，レイリー波 {surface:+.2f}（S の {surface / slope_s:.2f} 倍），'
              f'コーダ {coda:+.2f}（S の {coda / slope_s:.2f} 倍）')
        print(f'      密度 0.10 → 0.11 での変化 [%]：P {100 * step["P"]:+.3f}，S {100 * step["S"]:+.3f}，レイリー波 {100 * step["rayleigh"]:+.3f}'
              f'（S の {step["rayleigh"] / step["S"]:.3f} 倍），コーダ {100 * step["coda"]:+.3f}（レイリー波 ÷ コーダ = {step["rayleigh"] / step["coda"]:.3f}）')
    with open(HERE / 'rayleigh.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in row.items()} for row in out)

    print('\n(3) 深さ方向の感度（一様な半無限体．深さはレイリー波の波長を 1 とする）')
    for text, vp, vs in (states[0], states[1]):
        z, to_p, to_s, checks = depth_kernels(vp, vs)
        total_p, total_s = trapezoid(to_p, z), trapezoid(to_s, z)
        exact = rayleigh_sensitivity(vp, vs)
        print(f'  {text}：感度の合計 P波へ {total_p:.4f}（レイリーの式から {exact[0]:.4f}），S波へ {total_s:.4f}（{exact[1]:.4f}）．'
              f'確かめ：エネルギーのつり合い {checks["balance"]:.6f}，群速度 ÷ 位相速度 {checks["group"]:.6f}')
        run_p, run_s = cumulative_trapezoid(to_p, z, initial=0), cumulative_trapezoid(to_s, z, initial=0)
        print('    地表からその深さまでが一様に変わったときの dc/c ÷ (dv/v)：')
        for depth in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0):
            i = int(np.searchsorted(z, depth))
            print(f'      深さ {depth:4.2f}：S波速度だけ {run_s[i]:+.3f}（全体の {run_s[i] / total_s * 100:5.1f} %），P波速度だけ {run_p[i]:+.3f}（{run_p[i] / total_p * 100:5.1f} %），'
                  f'両方が同じ割合 {run_s[i] + run_p[i]:+.3f}')
        half, most = (z[int(np.searchsorted(run_s, share * total_s))] for share in (0.5, 0.9))
        signs = '，'.join(f'{name}波への感度は' + ('どの深さでも正' if kernel.min() > -1e-9 else f'深さ {z[int(np.argmax(kernel < -1e-9))]:.2f} から負になる')
                          for name, kernel in (('S', to_s), ('P', to_p)))
        print(f'    S波への感度の半分は深さ {half:.2f} まで，9 割は深さ {most:.2f} までにある．S波への感度が最大の深さは {z[int(np.argmax(to_s))]:.2f}．{signs}'
              f'（最小値 S {to_s.min():+.4f}，P {to_p.min():+.4f}．地表での値 S {to_s[0]:+.3f}，P {to_p[0]:+.3f}）')

    print('\n(4) 円盤状のクラック（3 次元）の向きによる違い．まばらで波長より十分短い極限での d ln v / dε（ポアソン比 0.25）')
    for name, opening in (('dry', 1 - NU / 2), ('liquid', 0.0)):
        print(f'  {NAMES[name]}')
        for text, (normals, weights) in ORIENTATIONS.items():
            compliance = crack_compliance(normals, weights, opening)
            values = {wave: speed_change(compliance, *vectors) for wave, vectors in WAVES.items()}
            print(f'    {text}：' + '，'.join(f'{wave} {value:+.3f}' for wave, value in values.items()))
        slope_p, slope_s = package_slope(3, Dry() if name == 'dry' else KawaharaYamashita())
        print(f'    crackscatter.disc（向きがランダム，密度 0.001，角周波数 1，半径 0.01）：P {slope_p:+.3f}，S {slope_s:+.3f}')

    print('\n(5) 線状のクラック（2 次元，向きはランダム）．まばらで波長より十分短い極限での d ln v / dε')
    print('    断面内の S波（SV）は，空で -(π/2)(1 - ν)，開口しないクラックで -(π/4)(1 - ν)．面外の S波（SH）は，どちらも -π/4')
    for name, opening in (('dry', 1.0), ('liquid', 0.0)):
        inplane = -np.pi / 4 * (1 - NU) * (1 + opening)
        slope_p, slope_s = package_slope(2, Dry() if name == 'dry' else KawaharaYamashita())
        print(f'  {NAMES[name]}：SV {inplane:+.3f}（crackscatter の密度 0.001 での値 {slope_s:+.3f}，P波は {slope_p:+.3f}），SH {-np.pi / 4:+.3f}，SH ÷ SV = {-np.pi / 4 / inplane:.2f}')


if __name__ == '__main__':
    main()
