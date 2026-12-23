"""メカニズムごとの状態の組について，直達波とコーダの速度変化（dv/v），波形の相関の低下を測り，理論の見積もりと並べる．

    python3 scratch/mechanisms/measure.py 3                  # 3 プロセス．結果のそろった組だけを計算し，表を書く
    python3 scratch/mechanisms/measure.py show               # 書いた表から，まとめを出す
    python3 scratch/mechanisms/measure.py test base open10   # 1 組を中間の帯域，断層型の震源だけで試す

測り方は scratch/mixed/analyse.py と同じ（同じ関数を使う）．
  直達波   円の上で平均した波形の，着く時刻のずれ（P は爆発の動径成分，S は断層型の横成分）．距離 6 と 12
  コーダ   経過時間の窓ごとの引き伸ばし（b(t) と a(t (1 + e)) の相関が最大になる e．a が前，b が後）．距離 12 と 18
           e は刻み 0.0005 で探したあと，山のまわりを刻み 0.00002 で測り直す（相関の値が刻みで下がらないようにする）
           e > 0 は，後の状態のほうが波が早く着く（速くなる）ことを表す
書く表
  table.csv   組，帯域，震源，距離，窓，場所（all．addlocal では near，far も）ごとの dv/v，相関（合わせた後，合わせる前），
              帯域のずれだけによる相関，窓 16–56 での dv/v のばらつき（円周を 6 つに分けて 1 つずつ抜く）
  direct.csv  組，帯域，波，距離ごとの直達波の dv/v と相関
  theory.csv  組，帯域ごとの理論の見積もり（下の theory_row）
相関の低下の見積もり
  (a) 母岩の速度変化（微小亀裂の開閉）  -ln(相関) = K ω² Δ² t，K = f (1 - f) τ           （scratch/mixed/table.py と同じ）
  (b) 散乱体の増減（クラックの出現，閉鎖） 1 - 相関 = (t / 2) × [f vP Δg_P + (1 - f) vS Δg_S]
      Δg は，増えた（減った）クラックによる散乱係数（平均自由行程の逆数）の変化．新しいクラックで一度でも散乱された波は
      もとの波形と無関係になり，それ以外の波は振幅が exp(-Δg × 経路長 / 2) 倍になるとして導いた（1 次の近似）．
      散乱体が 1 個の場合の Rossetto ほか (2011)，Planès ほか (2014) の式 (c σ / 2) × 感度の核 を，一様に散らばった場合に積分した形
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'dvv'), str(HERE.parents[1])]

import csv
import importlib.util
import os
import warnings
from multiprocessing import get_context

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np

import first_look as fl         # scratch/dvv/first_look.py（帯域の重み）
import model                    # このフォルダの model.py
from crackscatter import Dry, Family, coherent_wave, energy_transport, smear_small_cracks
from validation import envelope_data as data
from validation.dense_media import UNIT

# scratch/mixed/analyse.py の測り方（引き伸ばし，直達波のずれ，扇形のばらつき）をそのまま使う．同じ名前の model.py が 2 つあるので，
# ファイルを指定して読む（向こうの model を使う関数 record，theory，main は呼ばない）
_spec = importlib.util.spec_from_file_location('mixed_analyse', HERE.parent / 'mixed' / 'analyse.py')
an = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(an)

# (前, 後)．前は保存済みの基準，後はこのフォルダで計算した状態（open10 だけは保存済み）
PAIRS = (('base', 'close10'), ('base', 'open10'), ('base', 'open2'), ('wet', 'wet11'),
         ('base', 'add10'), ('base', 'add2'), ('base', 'remove10'), ('base', 'addlocal'), ('gasC10', 'gasC08'))
TEXT = {('base', 'close10'): '空の微小亀裂の 1 割が閉じる', ('base', 'open10'): '空の微小亀裂が 1 割増える（開く，現れる）',
        ('base', 'open2'): '空の微小亀裂が 2 % 増える', ('wet', 'wet11'): '液体入りの微小亀裂が 1 割増える',
        ('base', 'add10'): '波長と同程度の空のクラックが 1 割（50 本）現れる', ('base', 'add2'): '同，2 %（10 本）現れる',
        ('base', 'remove10'): '波長と同程度のクラックの 1 割（50 本）が閉じてなくなる',
        ('base', 'addlocal'): '空のクラック 50 本が，面積の 1 割の場所だけに現れる',
        ('gasC10', 'gasC08'): 'ガス入りのクラックのばねが 2 割弱まる（C = 1 → 0.8）'}
SOURCES = ('couple', 'explosion', 'force')
RINGS = (1, 2)                                             # 距離 12 と 18
WINDOWS = an.WINDOWS                                       # 8–16，…，48–56 と 16–56
GRID = np.arange(-0.05, 0.05001, 0.0005)
# 状態ごとの (微小亀裂の (割合, 中身) の並び，クラックの中身)．理論の見積もりに使う
MATRIX = {'base': ((1.0, Dry()),), 'open10': ((1.1, Dry()),), 'wet': ((1.0, model.LIQUID),), 'gasC10': None}
TABLE, DIRECT, THEORY = HERE / 'table.csv', HERE / 'direct.csv', HERE / 'theory.csv'


def matrix_of(state):
    parts = model.STATES[state]['matrix'] if state in model.STATES else MATRIX[state]
    if parts is None:
        return UNIT
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return smear_small_cracks(UNIT, [Family(model.SMALL_DENSITY * share, 2 * model.SMALL_HALF, f) for share, f in parts])


def large_of(state):
    """(密度, 中身)．密度は 半長の 2 乗の和 ÷ 領域の面積．"""
    d = np.load(model.path_of(state))
    density = float(np.sum(d['crack_half_length'] ** 2) / (np.pi * data.RADIUS ** 2))
    spring = {'gasC10': 1.0}.get(state, model.STATES.get(state, {}).get('spring'))
    return density, (model.gas(spring) if spring else Dry())


def record(state, band, source, plain=False):
    """(時刻, 波形（成分, 観測点, 時刻）, 観測点の方位, 円の番号)．時刻 0 は震源の波形の中心．plain は散乱体なし．"""
    d = np.load(model.path_of(state))
    k = list(data.SOURCES).index(source)
    w = fl.weight(d['omega'], band)
    used = w > 0
    when = np.arange(0.0, data.WINDOW - 2.0, fl.STEP)
    spectra = d['incident'][used, k] if plain else (d['incident'] + d['scattered'])[used, k]
    wave = data.signal(spectra, d['omega'][used], w[used], when, fl.DELAY[band])
    return when - fl.DELAY[band], wave.real, np.arctan2(d['z'], d['x']), d['ring']


def band_only(state, band, source, on, e, time):
    """帯域のずれだけによる相関（scratch/mixed/table.py と同じ）．同じ状態の波形を，帯域を (1 + e) 倍ずらして作り直して比べる．"""
    d = np.load(model.path_of(state))
    spectra = (d['incident'] + d['scattered'])[:, list(data.SOURCES).index(source)][:, :, on]
    out = []
    for moved in (fl.weight(d['omega'], band), fl.weight(d['omega'] * (1 + e), band)):
        out.append(data.signal(spectra[moved > 0], d['omega'][moved > 0], moved[moved > 0], time + fl.DELAY[band], fl.DELAY[band]).real)
    return float(np.sum(out[0] * out[1]) / np.sqrt(np.sum(out[0] ** 2) * np.sum(out[1] ** 2)))


def places(pair, angle, where, ring):
    """測る観測点の組．addlocal では，現れた場所の側（方位 ±45 度）と反対側も分けて測る．"""
    on = where == ring
    out = {'all': on}
    if pair[1] == 'addlocal':
        toward = np.arctan2(model.PATCH[1], model.PATCH[0])
        gap = np.abs((angle - toward + np.pi) % (2 * np.pi) - np.pi)
        out.update(near=on & (gap < np.pi / 4), far=on & (gap > 3 * np.pi / 4))
    return out


def one(task):
    """1 つの組，帯域，震源について，表の行を返す．"""
    pair, band, source = task
    time, a, angle, where = record(pair[0], band, source)
    b = record(pair[1], band, source)[1]
    step = time[1] - time[0]
    rows = []
    for ring in RINGS:
        for place, on in places(pair, angle, where, ring).items():
            for lo, hi in WINDOWS:
                keep = (time >= lo) & (time <= hi)
                e, cc, zero, _, _ = an.stretch(time, a[:, on], b[:, on], lo, hi, GRID)
                # 刻み 0.0005 のままだと，小さい変化で相関が刻みの分だけ低く出る（grid_check.log）．山のまわりを細かく測り直す
                fine = an.stretch(time, a[:, on], b[:, on], lo, hi, np.arange(e - 0.0006, e + 0.0006001, 0.00002))
                if fine[1] >= cc:
                    e, cc = fine[0], fine[1]
                cur = b[:, on][..., keep]
                spread = np.nan
                if (lo, hi) == WINDOWS[-1]:
                    spread = an.jackknife([an.stretch(time, a[:, s], b[:, s], lo, hi, GRID)[0] for s in an.sectors(angle, on)])
                rows.append(dict(first=pair[0], second=pair[1], band=band, source=source, distance=an.RINGS[ring], place=place,
                                 start=lo, end=hi, dvv=e, correlation=cc, unstretched=zero,
                                 band_only=band_only(pair[0], band, source, on, e, time[keep]),
                                 omega2=np.sum(np.gradient(cur, step, axis=-1) ** 2) / np.sum(cur ** 2), spread=spread,
                                 rms_first=np.sqrt(np.mean(a[:, on][..., keep] ** 2)), rms_second=np.sqrt(np.mean(cur ** 2))))
    return rows


def direct_rows(pair, band):
    """平均した直達波の着く時刻のずれ．"""
    speeds = mean_wave(pair[0], band)
    rows = []
    for kind, source in (('P', 'explosion'), ('S', 'couple')):
        time, a, angle, where = record(pair[0], band, source)
        b = record(pair[1], band, source)[1]
        for ring in (0, 1):
            index = np.flatnonzero(where == ring)
            arrival = an.RINGS[ring] / speeds['PS'.index(kind)]
            window = (arrival - an.HALF[band], arrival + an.HALF[band])
            tau, cc = an.shift(time, an.stack(a, angle, index, kind), an.stack(b, angle, index, kind), *window)
            spread = an.jackknife([an.shift(time, an.stack(a, angle, s, kind), an.stack(b, angle, s, kind), *window)[0]
                                   for s in an.sectors(angle, where == ring)])
            rows.append(dict(first=pair[0], second=pair[1], band=band, wave=kind, distance=an.RINGS[ring],
                             dvv=tau / (arrival - tau), spread=spread * arrival / (arrival - tau) ** 2, correlation=cc))
    return rows


def band_mean(band, count=41):
    omega = np.linspace(*fl.BANDS[band], count)[1:-1]
    w = fl.weight(omega, band) ** 2 * omega ** 2
    return omega, lambda v: float(np.sum(w * v) / w.sum())


def mean_wave(state, band, full=False):
    """帯域で平均した，平均的な波の (P波速度, S波速度)．full なら (速度, 散乱係数 = 1 / 平均自由行程, 母岩の速度) も．"""
    omega, mean = band_mean(band, 21)
    density, filling = large_of(state)
    rock = matrix_of(state)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        c = coherent_wave(rock, Family(density, data.LENGTH, filling), omega / (2 * np.pi))
        k = np.array([rock.wavenumbers(x) for x in omega])
    speed = (mean(c.P.velocity), mean(c.S.velocity))
    if not full:
        return speed
    return speed, (mean(1 / c.P.mean_free_path), mean(1 / c.S.mean_free_path)), (mean(omega / k[:, 0].real), mean(omega / k[:, 1].real))


def exchange(state, band):
    """(P で進む時間の割合 f, P と S が入れ替わる時間 τ, 係数 K = f (1 - f) τ)．"""
    omega, mean = band_mean(band, 21)
    density, filling = large_of(state)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        t = energy_transport(matrix_of(state), Family(density, data.LENGTH, filling), omega / (2 * np.pi))
    to_s, to_p = t.P.velocity / t.P.conversion_length, t.S.velocity / t.S.conversion_length
    share, tau = to_p / (to_s + to_p), 1 / (to_s + to_p)
    return mean(share), mean(tau), mean(share * (1 - share) * tau)


def theory_row(pair, band):
    """理論の見積もり．
    matrix_P, matrix_S : 母岩（微小亀裂入り）の速度変化
    mean_P, mean_S     : 平均的な波（波長と同程度のクラックも入れた）の速度変化
    mixed_matrix, mixed_mean : P と S が混ざったコーダの dv/v の見積もり（P で進む時間の割合 share で重みを付けた走時の変化）
    rate_matrix        : -ln(相関) の増える速さ K ω² Δ²（母岩の変化．Δ は P と S の走時の変化の差）
    rate_scatter       : 1 - 相関 の増える速さ（散乱体の増減．上の (b)）
    """
    (v1, g1, m1), (v2, g2, m2) = (mean_wave(s, band, full=True) for s in pair)
    f, tau, k = exchange(pair[0], band)
    omega, mean = band_mean(band)
    mix = lambda a, b: 1 / (f * a[0] / b[0] + (1 - f) * a[1] / b[1]) - 1
    gap = m1[0] / m2[0] - m1[1] / m2[1]
    return dict(first=pair[0], second=pair[1], band=band, matrix_P=m2[0] / m1[0] - 1, matrix_S=m2[1] / m1[1] - 1,
                mean_P=v2[0] / v1[0] - 1, mean_S=v2[1] / v1[1] - 1, mixed_matrix=mix(m1, m2), mixed_mean=mix(v1, v2),
                share=f, exchange_time=tau, coefficient=k, omega2=mean(omega ** 2), gap=gap, rate_matrix=k * mean(omega ** 2) * gap ** 2,
                scatter_P=g1[0], scatter_S=g1[1], change_P=g2[0] - g1[0], change_S=g2[1] - g1[1],
                rate_scatter=0.5 * (f * v1[0] * abs(g2[0] - g1[0]) + (1 - f) * v1[1] * abs(g2[1] - g1[1])),
                speed_P=v1[0], speed_S=v1[1])


def write(path, rows):
    with open(path, 'w', newline='') as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows({k: (f'{v:.6g}' if isinstance(v, (float, np.floating)) else v) for k, v in row.items()} for row in rows)
    print(f'{path.name}：{len(rows)} 行', flush=True)


def read(path):
    text = ('first', 'second', 'band', 'source', 'place', 'wave')
    with open(path, newline='') as f:
        return [{k: (v if k in text else float(v)) for k, v in row.items()} for row in csv.DictReader(f)]


def ready():
    return [p for p in PAIRS if model.path_of(p[0]).exists() and model.path_of(p[1]).exists()]


def run(workers):
    pairs = ready()
    print('計算する組：' + '，'.join(f'{a} → {b}' for a, b in pairs), flush=True)
    tasks = [(pair, band, source) for pair in pairs for band in fl.BANDS for source in SOURCES]
    with get_context('spawn').Pool(workers) as pool:
        rows = [row for part in pool.map(one, tasks, chunksize=1) for row in part]
        write(TABLE, rows)
        write(DIRECT, [row for part in pool.starmap(direct_rows, [(p, b) for p in pairs for b in fl.BANDS]) for row in part])
        write(THEORY, pool.starmap(theory_row, [(p, b) for p in pairs for b in fl.BANDS]))


def show():
    table, direct, theory = read(TABLE), read(DIRECT), read(THEORY)
    late = WINDOWS[1:6]
    for pair in PAIRS:
        if not any((r['first'], r['second']) == pair for r in table):
            continue
        print(f'\n== {pair[0]} → {pair[1]}：{TEXT[pair]}')
        for band in fl.BANDS:
            th = next(r for r in theory if (r['first'], r['second'], r['band']) == (*pair, band))
            print(f'  帯域 {band}：理論 母岩 P {th["matrix_P"] * 100:+.3f} S {th["matrix_S"] * 100:+.3f} %，平均的な波 P {th["mean_P"] * 100:+.3f} S {th["mean_S"] * 100:+.3f} %，'
                  f'混ざったコーダ {th["mixed_mean"] * 100:+.3f} %（母岩だけなら {th["mixed_matrix"] * 100:+.3f} %，P の割合 {th["share"]:.2f}）')
            found = [r for r in direct if (r['first'], r['second'], r['band']) == (*pair, band)]
            print('    直達波 ' + '  '.join(f'{r["wave"]} 距離 {r["distance"]:g}：{r["dvv"] * 100:+.3f} ± {r["spread"] * 100:.3f} %（相関 {r["correlation"]:.4f}）' for r in found))
            for place in sorted({r['place'] for r in table if (r['first'], r['second']) == pair}):
                pick = [r for r in table if (r['first'], r['second'], r['band'], r['place']) == (*pair, band, place)]
                whole = [r for r in pick if (r['start'], r['end']) == WINDOWS[-1]]
                text = '  '.join(f'{s} {np.mean([r["dvv"] for r in whole if r["source"] == s]) * 100:+.3f} ± {np.mean([r["spread"] for r in whole if r["source"] == s]) * 100:.3f}' for s in SOURCES)
                t = np.array([(lo + hi) / 2 for lo, hi in late])
                loss = np.array([np.mean([1 - r['correlation'] for r in pick if (r['start'], r['end']) == w]) for w in late])
                plain = np.array([np.mean([1 - r['unstretched'] for r in pick if (r['start'], r['end']) == w]) for w in late])
                shift = np.array([np.mean([1 - r['band_only'] for r in pick if (r['start'], r['end']) == w]) for w in late])
                slope = np.polyfit(t, loss - shift, 1)[0]
                print(f'    コーダ（{place}，窓 16–56）dv/v [%]：{text}   1 - 相関（窓 16–24 → 48–56）：{loss[0]:.4f} → {loss[-1]:.4f}'
                      f'（合わせる前 {plain[0]:.4f} → {plain[-1]:.4f}，帯域のずれだけ {shift[-1]:.4f}）  増える速さ {slope:.2e} / 時間'
                      f'（見積もり：母岩 {th["rate_matrix"]:.2e}，散乱体 {th["rate_scatter"]:.2e}）')


def test(first, second):
    for row in one(((first, second), 'middle', 'couple')):
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items() if k not in ('first', 'second', 'band', 'source')})
    for row in direct_rows((first, second), 'middle'):
        print(row)
    print(theory_row((first, second), 'middle'))


if __name__ == '__main__':
    if sys.argv[1] == 'show':
        show()
    elif sys.argv[1] == 'test':
        test(*sys.argv[2:4])
    else:
        run(int(sys.argv[1]))
        show()
