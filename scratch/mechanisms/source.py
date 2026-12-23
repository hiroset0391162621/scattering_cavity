"""圧力源（半無限弾性体の中の膨張の点源．茂木モデル）がつくるひずみと応力，クラックの開閉による速度変化の分布．

    python3 scratch/mechanisms/source.py check     # 変位の式の確認（つりあい，地表で応力が 0，地表の変位が茂木の式に一致）
    python3 scratch/mechanisms/source.py           # 表を出し，source_surface.csv，source_section.npz を書く

座標は，r が源の真上からの水平距離，z が深さ（下向きが正），源の深さは c．長さは c で割って表す．
変位は Mindlin & Cheng (1950) の半無限体の膨張の中心の形（下の displacement）．式は記憶から書いたので，check で
つりあいの式と地表の条件を数値的に確かめてから使う．強さは A = ΔV / (4π)（ΔV は源の体積変化．球なら ΔV = π ΔP a³ / μ）．

速度変化への直し方（sensitivity.py の閉じる応力の法則を使う）
    開いているクラックの密度 ε の変化      Δε / ε = -Δσ_n / σ^        （σ_n はクラックの面に垂直な応力．圧縮を正）
    (a) 向きがランダムな 3 次元のクラック   平均は平均応力で決まる：dv/v = -S θ，S = |d ln v/dε| ε K / σ^ （θ は体積ひずみ）
    (b) r–z 断面の中の 2 次元のクラック     面の法線が断面の中にあるクラックだけを考える．法線の向き φ ごとに σ_n が違うので，
                                            閉じ方が向きによって違う．向きの平均は (σ_rr + σ_zz) / 2 で決まる
(b) は，源を通る鉛直な断面の中を進む P波，SV波に対応する．法線が周方向を向くクラック（放射状の割れ目）は (b) に入らない．
どちらも，変化が小さく，閉じる応力の法則を 1 次で使える範囲の話である．
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import csv

import numpy as np

NU = 0.25
LAM, MU = 2 * NU / (1 - 2 * NU), 1.0          # λ（μ を単位として）


def displacement(r, z, nu=NU, signs=(-1.0, 1.0, -1.0, -1.0)):
    """(u_r, u_z)．源の深さ 1，強さ A = 1．z は下向きが正．signs は，鏡像の項の符号（check で確かめる組が既定）．"""
    s1, s2, s3, s4 = signs
    r1, r2 = np.sqrt(r ** 2 + (z - 1) ** 2), np.sqrt(r ** 2 + (z + 1) ** 2)
    ur = r * (1 / r1 ** 3 + (3 - 4 * nu) / r2 ** 3 + s4 * 6 * z * (z + 1) / r2 ** 5)
    uz = (z - 1) / r1 ** 3 + s1 * (3 - 4 * nu) * (z + 1) / r2 ** 3 + s2 * 2 * z / r2 ** 3 + s3 * 6 * z * (z + 1) ** 2 / r2 ** 5
    return ur, uz


def strain(r, z, nu=NU, signs=(-1.0, 1.0, -1.0, -1.0), h=1e-5):
    """(ε_rr, ε_θθ, ε_zz, ε_rz)．変位の中心差分．"""
    r = np.maximum(np.asarray(r, float), 1e-6)
    z = np.asarray(z, float)
    u = lambda a, b: displacement(a, b, nu, signs)
    dur_dr = (u(r + h, z)[0] - u(r - h, z)[0]) / (2 * h)
    duz_dr = (u(r + h, z)[1] - u(r - h, z)[1]) / (2 * h)
    dur_dz = (u(r, z + h)[0] - u(r, z - h)[0]) / (2 * h)
    duz_dz = (u(r, z + h)[1] - u(r, z - h)[1]) / (2 * h)
    return dur_dr, u(r, z)[0] / r, duz_dz, (dur_dz + duz_dr) / 2


def stress(r, z, nu=NU, signs=(-1.0, 1.0, -1.0, -1.0), h=1e-5):
    """(σ_rr, σ_θθ, σ_zz, σ_rz)．引っ張りが正．μ を単位として．"""
    lam = 2 * nu / (1 - 2 * nu)
    err, ett, ezz, erz = strain(r, z, nu, signs, h)
    theta = err + ett + ezz
    return lam * theta + 2 * err, lam * theta + 2 * ett, lam * theta + 2 * ezz, 2 * erz


def residual(signs, nu=NU):
    """つりあいの式の残差と地表の応力（いずれも応力の代表的な大きさに対する比）．"""
    rng = np.random.default_rng(0)
    r, z = rng.uniform(0.2, 3.0, 400), rng.uniform(0.05, 3.0, 400)
    keep = np.hypot(r, z - 1) > 0.4
    r, z = r[keep], z[keep]
    h = 1e-3
    s = lambda a, b: stress(a, b, nu, signs, 1e-5)
    d = lambda i, axis: ((s(r + h, z)[i] - s(r - h, z)[i]) if axis == 'r' else (s(r, z + h)[i] - s(r, z - h)[i])) / (2 * h)
    srr, stt, szz, srz = s(r, z)
    scale = np.sqrt(srr ** 2 + stt ** 2 + szz ** 2 + 2 * srz ** 2) / np.minimum(np.hypot(r, z - 1), np.hypot(r, z + 1))
    balance_r = d(0, 'r') + d(3, 'z') + (srr - stt) / r
    balance_z = d(3, 'r') + d(2, 'z') + srz / r
    rs = np.linspace(0.05, 4.0, 80)
    top = s(rs, np.zeros_like(rs))
    top_scale = np.abs(top[0]) + np.abs(top[1]) + 1e-12
    return (float(np.max(np.abs(balance_r) / scale)), float(np.max(np.abs(balance_z) / scale)),
            float(np.max(np.abs(top[2]) / top_scale.max())), float(np.max(np.abs(top[3]) / top_scale.max())))


def check():
    """鏡像の項の符号の 16 通りを試し，つりあいと地表の条件を満たす組を探す．地表の変位を茂木の式と比べる．"""
    print('鏡像の項の符号（u_z の (3 - 4ν) の項，2z/R2³ の項，6z(z+c)²/R2⁵ の項，u_r の 6z(z+c)/R2⁵ の項）と残差')
    good = []
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            for s3 in (-1.0, 1.0):
                for s4 in (-1.0, 1.0):
                    worst = max(max(residual((s1, s2, s3, s4), nu)) for nu in (0.25, 0.1, 0.4))
                    if worst < 1e-3:
                        good.append((s1, s2, s3, s4))
                    print(f'  {s1:+.0f} {s2:+.0f} {s3:+.0f} {s4:+.0f}：ポアソン比 0.25 での残差 つりあい r {residual((s1, s2, s3, s4))[0]:.1e} z {residual((s1, s2, s3, s4))[1]:.1e}，'
                          f'地表 σ_zz {residual((s1, s2, s3, s4))[2]:.1e} σ_rz {residual((s1, s2, s3, s4))[3]:.1e}   3 つのポアソン比での最大 {worst:.1e}')
    print(f'条件を満たす組：{good}．既定の組 {(-1.0, 1.0, -1.0, -1.0)} が含まれる：{(-1.0, 1.0, -1.0, -1.0) in good}')
    r = np.linspace(0.0, 5.0, 11)
    ur, uz = displacement(r, np.zeros_like(r))
    mogi_r, mogi_z = 4 * (1 - NU) * r / (r ** 2 + 1) ** 1.5, -4 * (1 - NU) / (r ** 2 + 1) ** 1.5
    print(f'地表の変位と茂木の式（4 (1 - ν) A r / R³，隆起 4 (1 - ν) A c / R³）の差：{np.max(np.abs(ur - mogi_r)):.1e}，{np.max(np.abs(uz - mogi_z)):.1e}')
    err, ett, ezz, erz = strain(np.array([0.5, 1.0, 2.0]), np.array([3.0, 0.2, 1.0]))
    near = strain(np.array([0.05]), np.array([1.05]))
    print(f'源のすぐ近く（距離 0.07）の体積ひずみ ÷ 最大のひずみ成分：{abs(sum(near[:3])[0]) / np.max(np.abs(near)):.1e}（全無限体の膨張の中心は体積ひずみが 0）')


def theta_exact(r, z, nu=NU):
    """体積ひずみの閉じた形（main で数値微分と比べる）：4 (1 - 2ν) [2 (z + c)² - r²] / R2⁵．R2 は鏡像の点からの距離．"""
    r2 = np.sqrt(r ** 2 + (z + 1) ** 2)
    return 4 * (1 - 2 * nu) * (2 * (z + 1) ** 2 - r ** 2) / r2 ** 5


def in_plane(r, z):
    """r–z 断面の中の応力：(平均 (σ_rr + σ_zz)/2，差の大きさ，最大の引っ張りの向き [rad．r 軸から z 軸の向きに測る])．"""
    srr, stt, szz, srz = stress(r, z)
    mean = (srr + szz) / 2
    return mean, np.hypot((srr - szz) / 2, srz), 0.5 * np.arctan2(2 * srz, srr - szz)


def main():
    r = np.linspace(0.0, 6.0, 121)
    rows = []
    for depth in (0.0, 0.1, 0.25, 0.5):
        z = np.full_like(r, depth)
        err, ett, ezz, erz = strain(r, z)
        srr, stt, szz, srz = stress(r, z)
        for i in range(len(r)):
            rows.append(dict(depth=depth, r=r[i], err=err[i], ett=ett[i], ezz=ezz[i], erz=erz[i], volumetric=err[i] + ett[i] + ezz[i],
                             areal=err[i] + ett[i], mean_stress=(srr[i] + stt[i] + szz[i]) / 3, in_plane_mean=(srr[i] + szz[i]) / 2,
                             hoop_stress=stt[i]))
    with open(HERE / 'source_surface.csv', 'w', newline='') as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows({k: f'{v:.6g}' for k, v in row.items()} for row in rows)

    rr, zz = np.meshgrid(np.linspace(0.0, 5.0, 201), np.linspace(0.0, 3.0, 121))
    err, ett, ezz, erz = strain(rr, zz)
    mean, shear, axis = in_plane(rr, zz)
    np.savez(HERE / 'source_section.npz', r=rr[0], z=zz[:, 0], volumetric=err + ett + ezz, err=err, ett=ett, ezz=ezz, erz=erz,
             in_plane_mean=mean, in_plane_shear=shear, in_plane_axis=axis, hoop=stress(rr, zz)[1])
    far = np.hypot(rr, zz - 1) > 0.3
    print(f'体積ひずみの閉じた形 4 (1 - 2ν) [2 (z + c)² - r²] / R2⁵ と数値微分の差（源から 0.3 以上）：'
          f'{np.max(np.abs((err + ett + ezz - theta_exact(rr, zz))[far])):.1e}（最大値 {np.max(np.abs(theta_exact(rr, zz)[far])):.2f}）')

    print('\n単位：長さは源の深さ c，ひずみは A / c³（A = ΔV / (4π)）．膨張（ΔV > 0）のとき．ポアソン比 0.25')
    print('地表（z = 0）  r/c   体積ひずみ  面積ひずみ  鉛直ひずみ  周方向の応力  断面内の平均応力（引っ張りが正，μ A / c³ 単位）')
    top = [row for row in rows if row['depth'] == 0.0]
    for row in top[::10]:
        print(f'             {row["r"]:4.1f}  {row["volumetric"]:+8.3f}   {row["areal"]:+8.3f}   {row["ezz"]:+8.3f}   {row["hoop_stress"]:+8.3f}     {row["in_plane_mean"]:+8.3f}')
    change = lambda key, depth: [f'{a["r"] + (b["r"] - a["r"]) * a[key] / (a[key] - b[key]):.3f}' for a, b in zip(rows, rows[1:])
                                 if a['depth'] == depth == b['depth'] and a[key] * b[key] < 0]
    for depth in (0.0, 0.1, 0.25, 0.5):
        print(f'深さ z/c = {depth:g}：体積ひずみの符号が変わる距離 r/c = {change("volumetric", depth)}（√2 (z/c + 1) = {2 ** 0.5 * (depth + 1):.3f}），'
              f'断面内の平均応力の符号が変わる距離 {change("in_plane_mean", depth)}')

    print('\n例：体積変化 ΔV，深さ c のときの地表の体積ひずみ θ（真上では 8 (1 - 2ν) A / c³）と，dv/v = 0.1 % に必要な感度')
    for name, volume, depth in (('浅い源（深さ 1 km，ΔV = 1e5 m³）', 1e5, 1e3), ('浅い源（深さ 1 km，ΔV = 1e6 m³）', 1e6, 1e3),
                                ('深さ 2 km，ΔV = 1e6 m³', 1e6, 2e3), ('深さ 4 km，ΔV = 1e6 m³', 1e6, 4e3), ('深さ 4 km，ΔV = 1e7 m³', 1e7, 4e3)):
        unit = volume / (4 * np.pi) / depth ** 3
        t0, t3 = (theta_exact(np.array([x]), np.array([0.0]))[0] * unit for x in (0.0, 3.0))
        print(f'  {name}：真上の地表 θ = {t0:+.2e}，距離 3c の地表 θ = {t3:+.2e}．dv/v = 0.1 % に必要な感度 |dv/v| ÷ θ = {1e-3 / abs(t0):.0f}（真上），{1e-3 / abs(t3):.0f}（3c）')


if __name__ == '__main__':
    check() if sys.argv[1:] == ['check'] else main()
