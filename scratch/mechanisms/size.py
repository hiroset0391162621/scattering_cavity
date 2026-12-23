"""現れるクラックの大きさによる違い（理論だけ）．

    python3 scratch/mechanisms/size.py          # size.log に出した表と同じものを画面に出し，size.csv を書く

基準の状態（母岩に空の微小亀裂，密度 0.10．波長と同程度の空のクラック 500 本，半長 1）に，空のクラックを密度 0.00995
（半長 1 の 50 本と同じ密度）だけ加える．加えるクラックの半長 a を変えて，
    平均的な波の速度変化（P，S）と，P で進む時間の割合で重みを付けたコーダの dv/v の見積もり
    加えたクラックによる散乱係数の変化と，そこから決まる相関の低下の見積もり（一様な場合の式．経過時間 52）
を出す．相関の低下は 2 つの項の和とする．
    散乱の項      (t / 2) [f vP gP + (1 - f) vS gS]．gP，gS は加えたクラックだけの散乱係数（母岩の中に単独で置いたときの値）
    走時の差の項  K ω² Δ² t．Δ は P と S の走時の変化の差（加えたクラックを母岩にならしたときの値），K は measure.exchange の係数
measure.py の theory_row は散乱係数の変化に「後 − 前」の全体の差を使うが，小さいクラックを加えると，もとのクラックの散乱係数も
背景の速度を通じて変わり，その分まで相関の低下に数えてしまう（微小亀裂 1 割の測定 0.003 から 0.02 に対して 0.07 になる）．
ここでは加えたクラックだけの散乱係数を使う．半長 1 では両者はほぼ同じである．
波の計算で確かめたのは，半長 1 の場合（add10：dv/v は見積もりの 0.85 から 1.07 倍，-ln(相関) は 1.2 倍）と，母岩にならした
微小亀裂の場合（open10：dv/v は 1.03 から 1.12 倍，相関の低下の速さは走時の差の項の 0.74 から 0.87 倍）だけで，その間の大きさは理論の外挿である．

あわせて，母岩にならす微小亀裂の半長を変えても，同じ密度なら母岩の速度が変わらないことを確かめる．
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'dvv'), str(HERE.parents[1])]

import csv
import warnings

import numpy as np

import first_look as fl
import measure
import model
from crackscatter import Dry, Family, coherent_wave, smear_small_cracks
from validation import envelope_data as data
from validation.dense_media import UNIT

HALVES = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5)
ADDED = model.EXTRA * (data.LENGTH / 2) ** 2 / (np.pi * data.RADIUS ** 2)        # 半長 1 の 50 本と同じ密度
LAPSE = 52.0                                                                      # 相関を測る窓 48–56 の中央


def waves(families, band, rock):
    """帯域で平均した (P波速度, S波速度, P の散乱係数, S の散乱係数)．"""
    omega, mean = measure.band_mean(band, 21)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        c = coherent_wave(rock, families, omega / (2 * np.pi))
    return np.array([mean(c.P.velocity), mean(c.S.velocity), mean(1 / c.P.mean_free_path), mean(1 / c.S.mean_free_path)])


def smeared_speeds(extra, band):
    """帯域で平均した母岩の (P波速度, S波速度)．extra は，もとの微小亀裂に加えてならすクラックの並び．"""
    omega, mean = measure.band_mean(band, 21)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rock = smear_small_cracks(UNIT, [Family(model.SMALL_DENSITY, 2 * model.SMALL_HALF, Dry()), *extra])
        k = np.array([rock.wavenumbers(x) for x in omega])
    return np.array([mean(omega / k[:, 0].real), mean(omega / k[:, 1].real)])


def main():
    density, filling = measure.large_of('base')
    rock = measure.matrix_of('base')
    area = np.pi * data.RADIUS ** 2
    rows = []
    print(f'加える密度 {ADDED:.5f}（半長 1 の {model.EXTRA} 本と同じ）．基準：波長と同程度のクラックの密度 {density:.4f}，母岩は微小亀裂 0.10 入り')
    print(f'1 - 相関 は経過時間 {LAPSE:g} での見積もり．散乱の項と走時の差の項を分けて出し，合計は 1 - exp(-(2 つの -ln(相関) の和))\n')
    for band in fl.BANDS:
        f, _, coefficient = measure.exchange('base', band)
        omega, mean = measure.band_mean(band, 21)
        omega2 = measure.band_mean(band)[1](measure.band_mean(band)[0] ** 2)
        ks = mean(np.array([rock.wavenumbers(x)[1].real for x in omega]))
        before = waves(Family(density, data.LENGTH, filling), band, rock)
        plain = smeared_speeds([], band)
        print(f'{band} の帯域（P で進む時間の割合 {f:.3f}，母岩の S波の波長 {2 * np.pi / ks:.2f}）')
        print('  半長    長さ ÷ S波の波長   本数      dv/v P [%]  S [%]  コーダ [%]   1 - 相関：散乱の項  走時の差の項   合計')
        for half in HALVES:
            added = Family(ADDED, 2 * half, Dry())
            after = waves([Family(density, data.LENGTH, filling), added], band, rock)
            alone = waves(added, band, rock)
            dp, ds = after[0] / before[0] - 1, after[1] / before[1] - 1
            coda = 1 / (f * before[0] / after[0] + (1 - f) * before[1] / after[1]) - 1
            rate = 0.5 * (f * before[0] * alone[2] + (1 - f) * before[1] * alone[3])
            moved = smeared_speeds([added], band)
            gap = plain[0] / moved[0] - plain[1] / moved[1]
            drift = coefficient * omega2 * gap ** 2
            loss = 1 - np.exp(-(rate + drift) * LAPSE)
            count = ADDED * area / half ** 2
            rows.append(dict(band=band, half_length=half, length_over_wavelength=2 * half * ks / (2 * np.pi), count=count,
                             change_P=dp, change_S=ds, coda=coda, scatter_P=alone[2], scatter_S=alone[3], rate_scatter=rate,
                             rate_drift=drift, loss_scatter=1 - np.exp(-rate * LAPSE), loss_drift=1 - np.exp(-drift * LAPSE), loss=loss))
            print(f'  {half:5.2f}   {2 * half * ks / (2 * np.pi):10.4f}       {count:9.0f}   {dp * 100:+8.3f}  {ds * 100:+7.3f}  {coda * 100:+8.3f}'
                  f'        {1 - np.exp(-rate * LAPSE):10.5f}      {1 - np.exp(-drift * LAPSE):8.5f}   {loss:8.5f}')
        print()
    with open(HERE / 'size.csv', 'w', newline='') as out:
        w = csv.DictWriter(out, list(rows[0]))
        w.writeheader()
        w.writerows({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in row.items()} for row in rows)

    print('母岩にならす微小亀裂の半長を変えたときの母岩の速度（亀裂のない岩石を 1．密度 0.10 と 0.11，角周波数 2.0）')
    print('  半長     ks a（母岩）   P（0.10）  S（0.10）   0.10 → 0.11 の変化 P [%]  S [%]')
    for half in (0.001, 0.01, 0.03, 0.1, 0.2, 0.3):
        speeds = []
        for share in (1.0, 1.1):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                smeared = smear_small_cracks(UNIT, [Family(model.SMALL_DENSITY * share, 2 * half, Dry())])
            kp, ks = smeared.wavenumbers(2.0)
            speeds.append((2.0 / kp.real / UNIT.vp, 2.0 / ks.real / UNIT.vs, ks.real * half))
        (p1, s1, ka), (p2, s2, _) = speeds
        print(f'  {half:5.3f}   {ka:8.4f}      {p1:.4f}    {s1:.4f}        {(p2 / p1 - 1) * 100:+7.3f}            {(s2 / s1 - 1) * 100:+7.3f}')


if __name__ == '__main__':
    main()
