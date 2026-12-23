"""応力の変化でクラックが向きによって違う割合で開閉したときの，進む向きごとの速度変化（2 次元）．理論だけ．

    python3 scratch/mechanisms/directional.py        # 表を出し，directional.csv を書く

クラックの面に垂直な圧縮の応力の変化を，面の向き t（面に沿う向き．x 軸から測る）ごとに
    p_n(t) = p_m + q cos 2(t - t_c)
と書く（p_m は断面内の平均の圧縮，q は差の半分，t_c は最も強く押されるクラックの面の向き）．開いているクラックの密度は
向きごとに Δε / ε = -p_n(t) / σ^ だけ変わる（sensitivity.py の閉じる応力の法則）．
向きごとの密度を 24 個の組（Family．angle を指定）に分けて crackscatter.coherent_wave に渡し，進む向きごとの P波，S波の
速度を求める（足し合わせ方は，向きの揃ったクラックに使える 'compliance'）．
出すのは，p_m / σ^ と q / σ^ あたりの速度変化の係数：
    dv/v(ψ) = [c0 × p_m + (c2 cos 2(ψ - ψ_c) + c4 cos 4(ψ - ψ_c)) × q] / σ^        （ψ は波の進む向き）
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import csv
import warnings

import numpy as np

from crackscatter import Dry, Family, KawaharaYamashita, coherent_wave
from validation.dense_media import UNIT

OMEGA, HALF, DENSITY, COUNT = 2.1, 0.01, 0.1, 24
STEP = 0.02                                    # 計算で与える p / σ^ の大きさ（1 次の範囲に入る小ささ）
TANGENT = (np.arange(COUNT) + 0.5) * 180 / COUNT          # クラックの面の向き [度]
DIRECTIONS = np.arange(0.0, 180.0, 7.5)                   # 波の進む向き [度]．coherent_wave の決め方（鉛直上向きから x 向き）


def velocities(filling, share):
    """向きごとの密度の割合 share（平均 1）での，進む向きごとの (P波速度, S波速度)．"""
    families = [Family(DENSITY / COUNT * s, 2 * HALF, filling, angle=float(t)) for t, s in zip(TANGENT, share)]
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for psi in DIRECTIONS:
            wave = coherent_wave(UNIT, families, [OMEGA / (2 * np.pi)], angle=float(psi), form='compliance')
            out.append((wave.P.velocity[0], wave.S.velocity[0]))
    return np.array(out)


def harmonics(change):
    """進む向きに対する変化を，定数，cos 2ψ，sin 2ψ，cos 4ψ，sin 4ψ に分ける．"""
    psi = np.radians(DIRECTIONS)
    basis = np.array([np.ones_like(psi), np.cos(2 * psi), np.sin(2 * psi), np.cos(4 * psi), np.sin(4 * psi)]).T
    return np.linalg.lstsq(basis, change, rcond=None)[0]


def main():
    rows = []
    for name, filling in (('dry', Dry()), ('liquid', KawaharaYamashita())):
        base = velocities(filling, np.ones(COUNT))
        print(f'{"空" if name == "dry" else "液体入り（開口しない）"}のクラック，密度 {DENSITY}．向きがランダムなときの速度：P {base[:, 0].mean():.4f}（向きによる差 {np.ptp(base[:, 0]):.1e}），'
              f'S {base[:, 1].mean():.4f}（{np.ptp(base[:, 1]):.1e}）')
        # (1) 平均の圧縮だけ：どの向きのクラックも同じ割合で閉じる
        mean = velocities(filling, np.full(COUNT, 1 - STEP)) / base - 1
        c0 = mean.mean(axis=0) / STEP
        print(f'  平均の圧縮 p_m：dv/v = c0 × p_m / σ^，c0 = P {c0[0]:+.4f}，S {c0[1]:+.4f}（向きによる差 P {np.ptp(mean[:, 0]) / STEP:.1e}，S {np.ptp(mean[:, 1]) / STEP:.1e}）')
        # (2) 差だけ：面が x 軸に沿うクラック（法線が z 軸．t_c = 0）が最も強く押される
        dev = velocities(filling, 1 - STEP * np.cos(2 * np.radians(TANGENT))) / base - 1
        for i, wave in enumerate('PS'):
            h = harmonics(dev[:, i]) / STEP
            psi = DIRECTIONS[int(np.argmax(dev[:, i]))]
            print(f'  差 q（面が x 軸に沿うクラックが最も閉じる）：{wave}波 dv/v ÷ (q / σ^) = {h[0]:+.4f} {h[1]:+.4f} cos 2ψ {h[2]:+.4f} sin 2ψ {h[3]:+.4f} cos 4ψ {h[4]:+.4f} sin 4ψ'
                  f'   最も速くなる向き ψ = {psi:g} 度（{dev[:, i].max() / STEP:+.4f}），最も遅くなる向き {DIRECTIONS[int(np.argmin(dev[:, i]))]:g} 度（{dev[:, i].min() / STEP:+.4f}）')
            for psi, value, plain in zip(DIRECTIONS, dev[:, i] / STEP, mean[:, i] / STEP):
                rows.append(dict(filling=name, wave=wave, direction=psi, per_mean=plain, per_difference=value))
        # (3) 1 次の範囲であることの確認：与える大きさを半分にして比べる
        half = velocities(filling, 1 - STEP / 2 * np.cos(2 * np.radians(TANGENT))) / base - 1
        print(f'  大きさを半分にしたときの係数との差（最大）：{np.max(np.abs(half / (STEP / 2) - dev / STEP)):.1e}')
    with open(HERE / 'directional.csv', 'w', newline='') as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in row.items()} for row in rows)
    print('向きの決め方：ψ = 0 は z 軸の向き（面が x 軸に沿うクラックの法線の向き）に進む波，ψ = 90 度は x 軸の向きに進む波')


if __name__ == '__main__':
    main()
