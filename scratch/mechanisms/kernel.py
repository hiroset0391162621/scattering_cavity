"""波長と同程度のクラックが現れた（閉じた）ときの相関の低下を，クラックの位置から見積もり，測った値と比べる．

    python3 scratch/mechanisms/kernel.py        # 表を出し，kernel.csv を書く（measure.py の表が要る）

measure.py の見積もり (b) は，増えたクラックが一様に散らばっているとして -ln(相関) = (率) × t とした．ここでは，1 本ごとの寄与を
拡散近似の感度の核で重み付けする（Rossetto ほか 2011，Planès ほか 2014 の考え方．核の式は 2 次元の拡散の解から自分で書いた）：
    -ln(相関) = q Σ_i K(x_i, t)，   K(x, t) = ∫0^t p(|x - s|, u) p(|x - r|, t - u) du / p(|r - s|, t)
    p(d, u) = exp(-d² / (4 D u)) / (4 π D u)
s は震源，r は観測点，x_i は増えた（減った）クラックの中心．K は，時刻 t に着く波が場所 x のまわりで過ごす時間（面積あたり）で，
面全体で積分すると t になる．q は 1 本あたりの強さで，一様な場合の率に 面積 ÷ 本数 を掛けて決める（新しい係数は入れない）．
D は crackscatter の energy_transport の拡散係数（帯域で平均）．領域の外に亀裂がないことと，経過時間が短いうちは拡散に
なっていないことは無視している（概算）．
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
from crackscatter import Family, energy_transport
from validation import envelope_data as data

PAIRS = (('base', 'add10'), ('base', 'add2'), ('base', 'remove10'), ('base', 'addlocal'))
AREA = np.pi * data.RADIUS ** 2


def changed(pair):
    """(x, z)：2 つの状態の一方にしかないクラックの中心．"""
    a, b = (np.load(model.path_of(s)) for s in pair)
    first, second = (np.c_[d['crack_x'], d['crack_z']] for d in (a, b))
    more, less = (second, first) if len(second) > len(first) else (first, second)
    alone = np.array([not np.any(np.all(np.abs(less - p) < 1e-12, axis=1)) for p in more])
    return more[alone]


def diffusivity(band):
    omega, mean = measure.band_mean(band, 21)
    density, filling = measure.large_of('base')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        t = energy_transport(measure.matrix_of('base'), Family(density, data.LENGTH, filling), omega / (2 * np.pi))
    return mean(t.diffusivity)


def kernel(points, receivers, t, d, count=1200):
    """K[観測点, クラック]．震源は原点．u の積分は，両端に細かい点を置いた台形則．"""
    s = 0.5 * (1 - np.cos(np.pi * (np.arange(count) + 0.5) / count))         # 0–1．両端で細かい
    u = t * s
    weight = t * 0.5 * np.pi * np.sin(np.pi * (np.arange(count) + 0.5) / count) / count
    p = lambda dist2, time: np.exp(-dist2 / (4 * d * time)) / (4 * np.pi * d * time)
    from_source = np.sum(points ** 2, axis=1)                                     # (クラック)
    to_receiver = np.sum((receivers[:, None, :] - points[None, :, :]) ** 2, axis=2)  # (観測点, クラック)
    direct = np.sum(receivers ** 2, axis=1)                                       # (観測点)
    out = np.zeros(to_receiver.shape)
    for ui, wi in zip(u, weight):
        out += wi * p(from_source, ui)[None, :] * p(to_receiver, t - ui)
    return out / p(direct, t)[:, None]


def main():
    table, theory = measure.read(measure.TABLE), measure.read(measure.THEORY)
    base = np.load(model.path_of('base'))
    place_of = np.c_[base['x'], base['z']]
    angle = np.arctan2(base['z'], base['x'])
    rows = []
    for band in fl.BANDS:
        d = diffusivity(band)
        print(f'\n帯域 {band}：拡散係数 {d:.2f}（半長² × S波速度 / 半長）')
        for pair in PAIRS:
            points = changed(pair)
            th = next(r for r in theory if (r['first'], r['second'], r['band']) == (*pair, band))
            q = th['rate_scatter'] * AREA / len(points)
            sets = {}
            for ring in measure.RINGS:
                for place, on in measure.places(pair, angle, base['ring'], ring).items():
                    sets.setdefault(place, []).append(on)
            for place, parts in sets.items():
                text = []
                for lo, hi in measure.WINDOWS[1:6]:
                    t = (lo + hi) / 2
                    found = [r['correlation'] for r in table if (r['first'], r['second'], r['band'], r['place']) == (*pair, band, place)
                             and (r['start'], r['end']) == (lo, hi)]
                    measured = -np.log(np.mean(found))
                    weighted = -np.log(np.mean([np.mean(np.exp(-q * kernel(points, place_of[on], t, d).sum(axis=1))) for on in parts]))
                    rows.append(dict(first=pair[0], second=pair[1], band=band, place=place, time=t, count=len(points),
                                     measured=measured, uniform=th['rate_scatter'] * t, weighted=weighted))
                    if (lo, hi) in (measure.WINDOWS[1], measure.WINDOWS[5]):
                        text.append(f'経過時間 {t:g}：測定 {measured:.3f}，一様 {th["rate_scatter"] * t:.3f}，位置で重み付け {weighted:.3f}')
                print(f'  {pair[0]} → {pair[1]}（{len(points)} 本，{place}） -ln(相関)  ' + '   '.join(text))
    with open(HERE / 'kernel.csv', 'w', newline='') as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in row.items()} for row in rows)
    print('\n測定 ÷ 見積もり（3 つの帯域，5 つの窓の中央値）')
    for pair in PAIRS:
        for place in sorted({r['place'] for r in rows if (r['first'], r['second']) == pair}):
            pick = [r for r in rows if (r['first'], r['second'], r['place']) == (*pair, place)]
            print(f'  {pair[0]} → {pair[1]}（{place}）：一様 {np.median([r["measured"] / r["uniform"] for r in pick]):.2f}，'
                  f'位置で重み付け {np.median([r["measured"] / r["weighted"] for r in pick]):.2f}')


if __name__ == '__main__':
    main()
