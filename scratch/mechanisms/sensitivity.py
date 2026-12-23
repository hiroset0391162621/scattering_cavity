"""クラックの密度に対する速度の感度と，クラックが閉じる応力．理論だけで，波の計算はしない．

    python3 scratch/mechanisms/sensitivity.py            # 表を出し，sensitivity.csv，closure.csv を書く

(1) 波長よりずっと短いクラック（微小亀裂）の密度 ε と速度．中身は 空，ガス入り（C = 1），液体入り（開口しない）．
    2 次元（線状のクラック．crackscatter.smear_small_cracks）と 3 次元（円盤状のクラック．crackscatter.disc）の両方．
    密度の定義は，2 次元が 半長の 2 乗の和 ÷ 面積，3 次元が 半径の 3 乗の和 ÷ 体積．
(2) 観測された速度低下（S波）を，新しく開いたクラックの密度に直す．P波の変化も添える．
(3) クラックが閉じる応力と，応力，ひずみに対する速度の感度．
    薄い楕円形のクラック（縦横比 α = 厚さ ÷ 長さ）は，面に垂直な圧縮の応力が
        2 次元（平面ひずみ）  σ_c = α μ / (1 - ν)
        3 次元（円盤）        σ_c = π α μ / (2 (1 - ν))          （Walsh 1965 と同じ形）
    に達すると閉じる．縦横比がばらついていて，開いているクラックの密度が ε(σ) = ε0 exp(-σ / σ^)（σ^ は代表の縦横比 α^ の
    クラックが閉じる応力）のように減るとすると，
        (1/v) dv/dσ = -(d ln v / dε) ε / σ^     （圧縮を正とする応力に対して．正なら圧縮で速くなる）
        (1/v) dv/dθ = +(d ln v / dε) ε K / σ^   （θ は体積ひずみ．膨張が正．K は応力とひずみを結ぶ係数）
    K は，向きがランダムなクラックの面に垂直な応力の平均（平均応力）と体積ひずみの比．2 次元（平面ひずみ）では λ + μ，
    3 次元では体積弾性率 λ + 2μ/3．α^ を変えて，観測された感度と比べる．
(4) 観測された感度から逆に σ^ を求め，その応力が上載圧（有効応力）と等しくなる深さを出す．閉じる応力が上載圧と同じ程度の
    クラックが，その深さで開閉の境目にあるクラックである．σ^ がその場の上載圧よりずっと小さいなら，このモデルだけでは
    感度を説明できない（ごく浅い部分だけを見ている，間隙圧が高い，接触面の非線形など，別の仮定が要る）．
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import csv
import warnings

import numpy as np

from crackscatter import Dry, Family, Fluid, FluidFilled, KawaharaYamashita, disc, smear_small_cracks
from validation.dense_media import UNIT

OMEGA, HALF = 2.1, 0.01                       # 角周波数とクラックの半長（半径）．波長の 300 分の 1 ほどで，静的な極限に近い
FILLINGS = {'dry': Dry(), 'gas': FluidFilled(Fluid(1.0, 1e-3), aspect=1.0, flow=False), 'liquid': KawaharaYamashita()}
NAMES = {'dry': '空', 'gas': 'ガス入り（C = 1）', 'liquid': '液体入り（開口しない）'}
DENSITIES = np.round(np.arange(0.0, 0.3001, 0.01), 3)
NU = (UNIT.vp ** 2 - 2 * UNIT.vs ** 2) / (2 * (UNIT.vp ** 2 - UNIT.vs ** 2))      # 母岩のポアソン比（0.25）
# 観測された S波の速度低下（文献の値．literature.md を参照）
DROPS = (('2000 年鳥取県西部，地表から 11 m（Sawazaki ほか 2009）', 0.30),
         ('2011 年東北地方太平洋沖，地表から 100 m，FKSH18（Nakata & Snieder 2011）', 0.10),
         ('同，KiK-net の半数以上の点での上限（Sawazaki & Snieder 2013）', 0.06),
         ('2008 年岩手・宮城内陸，地表から数百 m（Takagi ほか 2012）', 0.05),
         ('2011 年東北地方太平洋沖，地表から 150 m の平均（Sawazaki ほか 2015）', 0.01))
# 観測された感度（文献の値）．(名前, 種類, 値)．種類は 'strain'（体積または面積ひずみあたり）か 'stress'（Pa あたり）
OBSERVED = (('地球潮汐，1–2 Hz（Takano ほか 2014）', 'strain', 6.9e4),
            ('地球潮汐，2–8 Hz（Hillers ほか 2015）', 'strain', 5e3),
            ('岩手山，断層と圧力源のひずみ，3–6 Hz（Nishimura ほか 2005）の下限', 'strain', 1.4e3),
            ('同，上限', 'strain', 1.1e4),
            ('超音波，距離 12 m（Yamamura ほか 2003．Nishimura ほか 2005 の引用による 0.5 / MPa）', 'stress', 5e-7),
            ('伊豆大島の地殻変動，0.5–1 Hz（Takano ほか 2017）', 'stress', 7.1e-8),
            ('同，1–2 Hz', 'stress', 1.4e-7),
            ('ピトン・ド・ラ・フルネーズの長期変化（Rivet ほか 2014．変形の約 100 倍）', 'strain', 1e2))


def speeds(dimension, filling, density):
    """(P波速度, S波速度)．母岩は UNIT（vS = 1，vP = √3，密度 1）．"""
    if density == 0:
        return UNIT.vp, UNIT.vs
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if dimension == 2:
            kp, ks = smear_small_cracks(UNIT, [Family(density, 2 * HALF, filling)]).wavenumbers(OMEGA)
            return OMEGA / kp.real, OMEGA / ks.real
        wave = disc.coherent_wave(UNIT, Family(density, 2 * HALF, filling), [OMEGA / (2 * np.pi)])
        return float(wave.P.velocity[0]), float(wave.S.velocity[0])


def table():
    """密度ごとの速度．{(次元, 中身): 配列（密度, 2）}．"""
    return {(dim, name): np.array([speeds(dim, filling, e) for e in DENSITIES]) for dim in (2, 3) for name, filling in FILLINGS.items()}


def slope(values, at):
    """d ln v / dε（中心差分）．"""
    i = int(np.argmin(np.abs(DENSITIES - at)))
    return (np.log(values[i + 1]) - np.log(values[i - 1])) / (DENSITIES[i + 1] - DENSITIES[i - 1])


def closure_stress(alpha, dimension):
    """縦横比 alpha のクラックが閉じる応力（剛性率 μ を単位として）．"""
    return alpha / (1 - NU) if dimension == 2 else np.pi * alpha / (2 * (1 - NU))


def strain_modulus(dimension):
    """向きがランダムなクラックの面に垂直な応力の平均 ÷ 体積ひずみ（μ を単位として）．"""
    lam = UNIT.vp ** 2 - 2 * UNIT.vs ** 2
    return lam + 1 if dimension == 2 else lam + 2 / 3


def main():
    found = table()
    rows = [dict(dimension=dim, filling=name, density=e, vp=v[0], vs=v[1]) for (dim, name), values in found.items()
            for e, v in zip(DENSITIES, values)]
    with open(HERE / 'sensitivity.csv', 'w', newline='') as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in row.items()} for row in rows)

    print(f'(1) 微小亀裂の密度 ε と速度（クラックのない岩石に対する比）．ポアソン比 {NU:.2f}')
    for dim in (2, 3):
        print(f'  {dim} 次元')
        for name in FILLINGS:
            v = found[dim, name]
            at = lambda e: v[int(np.argmin(np.abs(DENSITIES - e)))] / np.array([UNIT.vp, UNIT.vs])
            print(f'    {NAMES[name]:<14} ε = 0.05：P {at(0.05)[0]:.4f} S {at(0.05)[1]:.4f}   ε = 0.1：P {at(0.1)[0]:.4f} S {at(0.1)[1]:.4f}   '
                  f'ε = 0.2：P {at(0.2)[0]:.4f} S {at(0.2)[1]:.4f}')
            print(f'    {"":<14} d ln v / dε  ε = 0.01：P {slope(v[:, 0], 0.01):+.2f} S {slope(v[:, 1], 0.01):+.2f}   '
                  f'ε = 0.1：P {slope(v[:, 0], 0.1):+.2f} S {slope(v[:, 1], 0.1):+.2f}   ε = 0.2：P {slope(v[:, 0], 0.2):+.2f} S {slope(v[:, 1], 0.2):+.2f}')

    print('\n(2) 観測された S波の速度低下を，クラックのない岩石に新しく開いたクラックの密度に直す．かっこ内はそのときの P波の変化')
    for text, drop in DROPS:
        print(f'  {text}：S {-drop * 100:.0f} %')
        for dim in (2, 3):
            parts = []
            for name in FILLINGS:
                v = found[dim, name] / np.array([UNIT.vp, UNIT.vs])
                if v[-1, 1] > 1 - drop:
                    parts.append(f'{NAMES[name]} ε > {DENSITIES[-1]:g}')
                    continue
                e = float(np.interp(1 - drop, v[::-1, 1], DENSITIES[::-1]))
                parts.append(f'{NAMES[name]} ε = {e:.3f}（P {(np.interp(e, DENSITIES, v[:, 0]) - 1) * 100:+.1f} %）')
            print(f'    {dim} 次元：' + '，'.join(parts))

    print('\n(3) 閉じる応力と感度．開いているクラックの密度 ε = 0.1，空のクラック．S波')
    rows = []
    for dim in (2, 3):
        d = slope(found[dim, 'dry'][:, 1], 0.1)
        dp = slope(found[dim, 'dry'][:, 0], 0.1)
        print(f'  {dim} 次元：d ln vS / dε = {d:+.2f}，d ln vP / dε = {dp:+.2f}，閉じる応力 σ_c = {closure_stress(1.0, dim):.3f} α μ，'
              f'平均応力 ÷ 体積ひずみ = {strain_modulus(dim):.3f} μ')
        for alpha in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
            per_strain = -d * 0.1 * strain_modulus(dim) / closure_stress(alpha, dim)        # 体積ひずみ（膨張が正）あたりの速度低下
            rows.append(dict(dimension=dim, aspect=alpha, closure_over_mu=closure_stress(alpha, dim), per_strain=per_strain,
                             per_stress_times_mu=-d * 0.1 / closure_stress(alpha, dim)))
            print(f'    代表の縦横比 α^ = {alpha:.0e}：閉じる応力 {closure_stress(alpha, dim):.2e} μ，|dv/v| ÷ 体積ひずみ = {per_strain:.3g}，'
                  f'|dv/v| ÷ 応力 = {-d * 0.1 / closure_stress(alpha, dim):.3g} / μ')
    with open(HERE / 'closure.csv', 'w', newline='') as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in row.items()} for row in rows)

    print('\n  観測された感度を説明する ε ÷ α^（開いているクラックの密度 ÷ 代表の縦横比）と，ε = 0.1 のときの α^．S波，空のクラック')
    for text, kind, value in OBSERVED:
        for dim in (2, 3):
            d = slope(found[dim, 'dry'][:, 1], 0.1)
            for mu in ((None,) if kind == 'strain' else (1e9, 1e10)):
                unit = strain_modulus(dim) if kind == 'strain' else 1 / mu
                ratio = value * closure_stress(1.0, dim) / (-d * unit)                     # = ε / α^
                note = '' if mu is None else f'（μ = {mu / 1e9:g} GPa）'
                print(f'    {text} {value:.2g} {"/ ひずみ" if kind == "strain" else "/ Pa"}，{dim} 次元{note}：ε/α^ = {ratio:.3g}，α^ = {0.1 / ratio:.1e}')


def depth_table():
    """観測された感度に合う σ^ と，それが有効な上載圧と等しくなる深さ．3 次元，空のクラック，S波．"""
    found = table()
    d = -slope(found[3, 'dry'][:, 1], 0.1)
    rho, water, g = 2300.0, 1000.0, 9.8
    print('\n(4) 観測された感度に合う閉じる応力の目安 σ^ = |d ln vS/dε| ε ÷ 感度 と，上載圧がそれに等しくなる深さ（3 次元，空のクラック）')
    print(f'    d ln vS/dε = {-d:+.2f}．岩石の密度 {rho:g}，水の密度 {water:g} kg/m³．深さは，乾いた場合 / 間隙圧が静水圧の場合')
    rows = []
    for text, kind, value in OBSERVED:
        for mu in (1e9, 1e10):
            for density in (0.1, 0.3):
                per_stress = value if kind == 'stress' else value / (strain_modulus(3) * mu)     # Pa あたりに直す
                scale = d * density / per_stress
                dry, wet = scale / (rho * g), scale / ((rho - water) * g)
                rows.append(dict(observation=text, kind=kind, value=value, mu=mu, density=density, per_stress=per_stress,
                                 closure_stress=scale, aspect=scale / (closure_stress(1.0, 3) * mu), depth_dry=dry, depth_wet=wet))
                print(f'    {text}，μ = {mu / 1e9:g} GPa，ε = {density}：応力感度 {per_stress:.1e} / Pa，σ^ = {scale:.2e} Pa'
                      f'（α^ = {scale / (closure_stress(1.0, 3) * mu):.1e}），深さ {dry:.3g} m / {wet:.3g} m')
    with open(HERE / 'closure_depth.csv', 'w', newline='') as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in row.items()} for row in rows)


if __name__ == '__main__':
    main()
    depth_table()
