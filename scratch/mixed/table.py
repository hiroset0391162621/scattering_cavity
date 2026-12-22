"""混合モデルの窓ごとのストレッチングと理論の値を，図に使う精度で表にする．

    python3 scratch/mixed/table.py 3          # 3 プロセス．table.csv と table_theory.csv を書く（約 3 分）
    python3 scratch/mixed/table.py rates      # 表から，相関の低下の速さと係数を求めて書く（table_rates.csv）
    python3 scratch/mixed/table.py band       # 引き伸ばす幅が大きいときに，帯域のずれだけで下がる相関の確認

analyse.py と同じ計算を，ばらつきの評価（±）を省いて行う．相関は丸めずに残す．
table.csv        : 組，帯域，震源，距離，窓ごとの dv/v，合わせた後の相関，合わせる前の相関，窓の中の波形の平均の角周波数の 2 乗，
                   帯域のずれだけによる相関（band_only）
table_theory.csv : 組，帯域ごとの，母岩の速度変化（P，S），平均的な波の速度変化，P と S が混ざった場合の予測，
                   P を通る時間の割合，P と S が入れ替わる時間，相関の低下の係数の予測
table_rates.csv  : 組，帯域，震源ごとの，-ln(相関) を経過時間に対して直線で合わせた傾きと切片，傾きから求めた係数．
                   帯域のずれだけによる分（band_only）は，先に引く

相関の低下の見積もり（P と S の速度変化が違うことによる分）：
    波束が P で進む時間の割合は，経路ごとにばらつく．P と S の間の入れ替わりを 2 状態の確率過程とすると，経過時間 t のうち
    P で進んだ時間の分散は，t が入れ替わりの時間 τ より十分長いとき 2 f (1 - f) τ t（f は P で進む時間の割合）．
    経路の走時は，P の部分が 1 / (1 + eP) 倍，S の部分が 1 / (1 + eS) 倍になるので，平均のずれを引き伸ばしで除いたあとに
    残る位相のばらつきの分散は ω^2 Δ^2 × 2 f (1 - f) τ t（Δ = 1 / (1 + eP) - 1 / (1 + eS)）．相関は exp(-分散 / 2) なので
        -ln(相関) = K ω^2 Δ^2 t，  K = f (1 - f) τ
    τ = 1 / (P から S に変わる速さ + S から P に変わる速さ) は，crackscatter.energy_transport の「もう一方の波に変わるまでの
    距離」から求める．
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'dvv'), str(HERE.parents[1])]

import csv
import os
import warnings
from multiprocessing import get_context

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np

import analyse as an
import first_look as fl
import model
from crackscatter import Dry, Family, energy_transport
from validation import envelope_data as data

PAIRS = (('dry', 'gas20'), ('dry', 'liquid20'), ('dry', 'gas'), ('dry', 'liquid'), ('dry', 'dry11'), ('liquid20', 'gas20'))
SOURCES = ('couple', 'explosion', 'force')
RINGS = (1, 2)                                # 距離 12 と 18
LATE = an.WINDOWS[1:6]                        # 相関の低下の速さを求める窓（16–24 から 48–56）
TABLE, THEORY, RATES = HERE / 'table.csv', HERE / 'table_theory.csv', HERE / 'table_rates.csv'


def one(task):
    """1 つの組，帯域，震源について，距離と窓ごとの行を返す．"""
    (first, second), band, source = task
    time, a, angle, where = an.record(first, band, source)
    b = an.record(second, band, source)[1]
    step = time[1] - time[0]
    d = np.load(model.OUT / f'{first}_{model.SEED}.npz')
    spectra = (d['incident'] + d['scattered'])[:, list(data.SOURCES).index(source)]
    rows = []
    for ring in RINGS:
        on = where == ring
        for lo, hi in an.WINDOWS:
            keep = (time >= lo) & (time <= hi)
            e, cc, zero, _, _ = an.stretch(time, a[:, on], b[:, on], lo, hi)
            cur = b[:, on][..., keep]
            omega2 = np.sum(np.gradient(cur, step, axis=-1) ** 2) / np.sum(cur ** 2)
            rows.append(dict(first=first, second=second, band=band, source=source, distance=an.RINGS[ring], start=lo, end=hi,
                             dvv=e, correlation=cc, unstretched=zero, omega2=omega2,
                             band_only=band_only(d['omega'], spectra[:, :, on], a[:, on][..., keep], band, e, time[keep])))
    return rows


def band_only(omega, spectra, base, band, e, time):
    """帯域のずれだけによる相関．同じ状態の波形を，帯域の重みを (1 + e) 倍ずらして作り直し，もとの波形と比べる．

    引き伸ばした波形は，帯域も (1 + e) 倍にずれる．速度だけが一様に変わった場合でも，その分だけ相関が下がる．
    """
    moved = fl.weight(omega * (1 + e), band)
    other = data.signal(spectra[moved > 0], omega[moved > 0], moved[moved > 0], time + fl.DELAY[band], fl.DELAY[band]).real
    return float(np.sum(base * other) / np.sqrt(np.sum(base ** 2) * np.sum(other ** 2)))


def band_mean(band, count=41):
    """帯域の中の角周波数の並びと，その上での平均（速度波形のパワーで重みを付ける）．"""
    omega = np.linspace(*fl.BANDS[band], count)[1:-1]
    w = fl.weight(omega, band) ** 2 * omega ** 2
    return omega, lambda v: float(np.sum(w * v) / w.sum())


def exchange(state, band):
    """(P を通る時間の割合 f, P と S が入れ替わる時間 τ, 係数 K = f (1 - f) τ)．母岩は state の微小亀裂入り．"""
    omega, mean = band_mean(band, 21)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        t = energy_transport(model.matrix(state), Family(data.DENSITY, data.LENGTH, Dry()), omega / (2 * np.pi))
    to_s, to_p = t.P.velocity / t.P.conversion_length, t.S.velocity / t.S.conversion_length
    share, tau = to_p / (to_s + to_p), 1 / (to_s + to_p)
    return mean(share), mean(tau), mean(share * (1 - share) * tau)


def theory_rows():
    rows = []
    for first, second in PAIRS:
        for band in fl.BANDS:
            speeds = an.theory(band, (first, second))
            change = lambda key, i: speeds[second][key][i] / speeds[first][key][i] - 1
            both, share = an.mixed(speeds[first]['matrix'], speeds[second]['matrix'])
            f, tau, k = exchange(first, band)
            omega, mean = band_mean(band)
            rows.append(dict(first=first, second=second, band=band, matrix_P=change('matrix', 0), matrix_S=change('matrix', 1),
                             mean_P=change('mean', 0), mean_S=change('mean', 1), mixed=both, share_equal=share,
                             gap=1 / (1 + change('matrix', 0)) - 1 / (1 + change('matrix', 1)),
                             share=f, exchange_time=tau, coefficient=k, omega2=mean(omega ** 2),
                             speed_P=speeds[first]['matrix'][0], speed_S=speeds[first]['matrix'][1],
                             free_P=speeds[first]['free'][0], free_S=speeds[first]['free'][1]))
    return rows


def write(path, rows):
    with open(path, 'w', newline='') as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows({k: (f'{v:.6g}' if isinstance(v, (float, np.floating)) else v) for k, v in row.items()} for row in rows)
    print(f'{path.name}：{len(rows)} 行', flush=True)


def read(path):
    with open(path, newline='') as f:
        return [{k: (v if k in ('first', 'second', 'band', 'source') else float(v)) for k, v in row.items()} for row in csv.DictReader(f)]


def rates():
    """-ln(相関)（距離 12 と 18 の平均）を，窓の中心の時刻に対して直線で合わせる．傾き ÷ (ω^2 Δ^2) が係数．"""
    table, theory = read(TABLE), {(r['first'], r['second'], r['band']): r for r in read(THEORY)}
    rows = []
    for first, second in PAIRS:
        for band in fl.BANDS:
            th = theory[first, second, band]
            for source in SOURCES:
                pick = [r for r in table if (r['first'], r['second'], r['band'], r['source']) == (first, second, band, source)]
                t = np.array([(lo + hi) / 2 for lo, hi in LATE])
                mean = lambda key: np.array([np.mean([-np.log(r[key]) for r in pick if (r['start'], r['end']) == w]) for w in LATE])
                plain, shifted = mean('correlation'), mean('band_only')
                loss = plain - shifted                                   # 帯域のずれによる分を除いた，相関の低下
                omega2 = float(np.mean([r['omega2'] for r in pick if (r['start'], r['end']) in LATE]))
                slope, cut = np.polyfit(t, loss, 1)
                rows.append(dict(first=first, second=second, band=band, source=source, slope=slope, intercept=cut,
                                 omega2=omega2, gap=th['gap'], measured=slope / (omega2 * th['gap'] ** 2),
                                 uncorrected=np.polyfit(t, plain, 1)[0] / (omega2 * th['gap'] ** 2),
                                 predicted=th['coefficient'], last=float(np.exp(-plain[-1])), band_last=float(np.exp(-shifted[-1]))))
    write(RATES, rows)
    for first, second in PAIRS:
        print(f'{first} → {second}')
        for band in fl.BANDS:
            found = [r for r in rows if (r['first'], r['second'], r['band']) == (first, second, band)]
            print(f'  {band:6s} 予測 K {found[0]["predicted"]:.2f}   傾きからの K ' + ' '.join(f'{r["source"]} {r["measured"]:.2f}' for r in found)
                  + '（帯域のずれを除く前 ' + ' '.join(f'{r["uncorrected"]:.2f}' for r in found) + '）'
                  + '   切片 ' + ' '.join(f'{r["intercept"]:+.4f}' for r in found)
                  + f'   最後の窓の相関 {found[0]["last"]:.4f}（帯域のずれだけなら {found[0]["band_last"]:.4f}）')


def band_effect():
    """同じ状態の波形を，帯域の重みを (1 + e) 倍ずらして作り直し，もとの波形との相関を見る（引き伸ばしで帯域がずれる分）．"""
    d = np.load(model.OUT / f'dry_{model.SEED}.npz')
    k = list(data.SOURCES).index('couple')
    for band in fl.BANDS:
        w = fl.weight(d['omega'], band)
        when = np.arange(0.0, data.WINDOW - 2.0, fl.STEP)
        time = when - fl.DELAY[band]
        spectra = (d['incident'] + d['scattered'])[:, k]
        base = data.signal(spectra[w > 0], d['omega'][w > 0], w[w > 0], when, fl.DELAY[band]).real
        on = d['ring'] == 1
        for e in (0.0075, 0.0135, 0.018, 0.038):
            moved = fl.weight(d['omega'] * (1 + e), band)
            other = data.signal(spectra[moved > 0], d['omega'][moved > 0], moved[moved > 0], when, fl.DELAY[band]).real
            found = []
            for lo, hi in LATE:
                keep = (time >= lo) & (time <= hi)
                x, y = base[:, on][..., keep], other[:, on][..., keep]
                found.append(np.sum(x * y) / np.sqrt(np.sum(x * x) * np.sum(y * y)))
            print(f'  {band:6s} e = {e * 100:.2f} %：1 - 相関 ' + ' '.join(f'{1 - c:.5f}' for c in found) + f'   15.3 e² = {15.3 * e * e:.5f}')


if __name__ == '__main__':
    if sys.argv[1:2] == ['rates']:
        rates()
    elif sys.argv[1:2] == ['band']:
        band_effect()
    else:
        tasks = [(pair, band, source) for pair in PAIRS for band in fl.BANDS for source in SOURCES]
        with get_context('spawn').Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as pool:
            found = pool.map(one, tasks, chunksize=1)
        write(TABLE, [row for rows in found for row in rows])
        write(THEORY, theory_rows())
        rates()
