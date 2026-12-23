"""強震動のあとの回復：損傷（新しく開いた亀裂）が対数時間で減ると仮定して，速度変化と相関の低下の時間変化に直す．

    python3 scratch/mechanisms/healing.py        # 表を出し，healing.csv を書く（measure.py の表が要る）

回復の形は仮定である．Snieder ほか (2017) の緩和関数（緩和時間 τ が τ_min から τ_max まで 1/τ の重みで分布する指数関数の
重ね合わせ）を使う：
    R(t) = ∫ exp(-t/τ) dτ/τ = E1(t/τ_max) - E1(t/τ_min)      （E1 は指数積分．長時間で 0）
式の形は記憶によるもので，原論文の式とは照合していない（要旨は，最小と最大の緩和時間で決まる指数関数の重ね合わせと述べている）．
τ_max は，2000 年鳥取県西部地震のあとの剛性率の回復（Sawazaki ほか 2009 の要旨の値）に合わせて決める．最初の観測（数分後）より
前の値がないので τ_min は決まらない（試すと，いくらでも小さい値に寄る）．そこで，t が τ_min より十分長い範囲の形 E1(t/τ_max) を
使い，損傷の残りを，最初の観測の時刻 T0（5 分とした）での値に対する比で表す：
    N(t) = E1(t/τ_max) / E1(T0/τ_max)      （N(T0) = 1）
期間の代表の時刻（各期間の両端の対数の中央）は，こちらで選んだ値である．

損傷の大きさが N(t) に比例して減るとき，クラックのモデルで測った関係（measure.py）から，
    速度変化                             dv/v ∝ N(t)            （微小亀裂でも，波長と同程度のクラックでも）
    相関の低下（微小亀裂）               -ln(相関) ∝ N(t)²      （P と S の変化の差の 2 乗に比例する．grid_check.log で確かめた）
    相関の低下（波長と同程度のクラック） -ln(相関) ∝ N(t)       （増えた散乱体の数に比例する．kernel.log の見積もりと同じ形）
となる．地震の直前の波形と比べた値である．直後（T0）の値は，measure.py の 1 割の変化の値をそのまま置いた（大きさは例である）．
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import csv

import numpy as np
from scipy.optimize import least_squares
from scipy.special import exp1

DAY, YEAR = 86400.0, 365.25 * 86400.0
# Sawazaki ほか (2009)：本震前に対する剛性率．数分後 52 %，0–1 週 69 %，1 週–1 か月 83 %，1 か月–1 年 87 %，1–4 年 97 %
# 時刻は各期間の代表として選んだ値（期間の両端の対数の中央．最初の期間は 10 分から 1 週とした）
OBSERVED = ((300.0, 0.52), (np.sqrt(600.0 * 7 * DAY), 0.69), (np.sqrt(7 * DAY * 30 * DAY), 0.83),
            (np.sqrt(30 * DAY * YEAR), 0.87), (np.sqrt(YEAR * 4 * YEAR), 0.97))
TIMES = (('5 分', 300.0), ('1 時間', 3600.0), ('1 日', DAY), ('1 週', 7 * DAY), ('1 か月', 30 * DAY), ('100 日', 100 * DAY),
         ('1 年', YEAR), ('3 年', 3 * YEAR), ('10 年', 10 * YEAR))


T0 = 300.0                                    # 最初の観測の時刻（本震の数分後）


def relaxation(t, longest):
    """N(t)．T0 で 1，t が longest より十分長いと 0．"""
    return exp1(np.asarray(t, float) / longest) / exp1(T0 / longest)


def fit():
    """剛性率の不足 1 - μ/μ0 が N(t) に比例するとして，T0 での大きさと τ_max を合わせる．"""
    t = np.array([p[0] for p in OBSERVED])
    lack = 1 - np.array([p[1] for p in OBSERVED])
    model = lambda q: q[0] * relaxation(t, np.exp(q[1]))
    found = least_squares(lambda q: model(q) - lack, [0.5, np.log(1e8)])
    return found.x[0], np.exp(found.x[1]), model(found.x), lack


def main():
    size, longest, fitted, lack = fit()
    print(f'鳥取県西部地震のあとの剛性率の回復に合わせた緩和関数：τ_max = {longest:.3g} 秒（{longest / YEAR:.2g} 年），'
          f'本震の 5 分後の不足 {size:.2f}')
    print('  代表の時刻 [日]  剛性率の不足（観測） （当てはめ）')
    for (t, _), a, b in zip(OBSERVED, lack, fitted):
        print(f'  {t / DAY:12.3g}   {a:.2f}   {b:.2f}')

    from measure import PAIRS, THEORY, TABLE, WINDOWS, read
    table, theory = read(TABLE), read(THEORY)
    def start(pair, band='middle'):
        """直後の値：(コーダの dv/v，経過時間 48–56 の窓での相関の低下)．窓 16–56，3 つの震源，距離 12 と 18 の平均．"""
        pick = [r for r in table if (r['first'], r['second'], r['band'], r['place']) == (*pair, band, 'all')]
        dvv = np.mean([r['dvv'] for r in pick if (r['start'], r['end']) == WINDOWS[-1]])
        loss = np.mean([1 - r['correlation'] - (1 - r['band_only']) for r in pick if (r['start'], r['end']) == WINDOWS[5]])
        return dvv, loss
    rows = []
    for pair, kind, power in ((('base', 'open10'), '微小亀裂が 1 割増える損傷', 2), (('base', 'add10'), '波長と同程度のクラックが 1 割現れる損傷', 1)):
        if not any((r['first'], r['second']) == pair for r in table):
            continue
        dvv, loss = start(pair)
        print(f'\n{kind}（中間の帯域．直後：コーダの dv/v {dvv * 100:+.2f} %，経過時間 48–56 での相関の低下 {loss:.4f}）が回復する場合')
        print('  経過     残る損傷 N   dv/v [%]   相関の低下')
        for name, t in TIMES:
            n = float(relaxation(t, longest))
            lost = 1 - (1 - loss) ** (n ** power)
            rows.append(dict(pair='-'.join(pair), time=t, name=name, remaining=n, dvv=dvv * n, loss=lost))
            print(f'  {name:<7} {n:8.3f}   {dvv * n * 100:+8.3f}   {lost:.5f}')
    if rows:
        with open(HERE / 'healing.csv', 'w', newline='') as f:
            out = csv.DictWriter(f, list(rows[0]))
            out.writeheader()
            out.writerows({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in row.items()} for row in rows)


if __name__ == '__main__':
    main()
