"""短いクラック（半長 0.3）が現れる場合（addsmall）を波で計算し，size.py の見積もり（理論の外挿）を確かめる．

    python3 scratch/mechanisms/size_check.py converge 2      # 展開の項数を増やした解との比較，未知数，メモリ，計算時間の見積もり
    python3 scratch/mechanisms/size_check.py measure 3       # base → addsmall を measure.py と同じ測り方で測り，表を書いてまとめを出す
    python3 scratch/mechanisms/size_check.py show            # 書いた表から，まとめと見積もりとの比を出す

addsmall は，基準の状態（base）に半長 0.3 の空のクラック 556 本を加えたもの（加わる密度 0.00995 は add10 の 50 本と同じ．
配置は model.short_cracks）．波の計算そのものは model.py（python3 scratch/mechanisms/model.py run 3 addsmall）で行う．
converge  低い周波数と高い周波数で，ずれの展開の項数を 2 つ増やした解（extra_basis 5．validation.envelope_compare の確認と同じ）と，
          観測点での散乱波を比べる．base も同じように解き，変化（addsmall − base）の誤差も出す．1 つの計算ごとに別のプロセスで解き，
          時間と最大のメモリを測る．全周波数の未知数から，本計算のメモリと時間を見積もる．書くもの：size_converge.log（画面の出力を写す）
measure   measure.py の one，direct_rows をそのまま使う（引き伸ばしの刻み，窓，帯域のずれだけによる相関も同じ）．
          あわせて，引き伸ばしの相関の 2 番目の山（周期を 1 つずらして合う山）を記録し，dv/v が信用できるかの目安にする．
          書くもの：size_check.csv（table.csv と同じ列 + 2 番目の山 peak2，その e peak2_dvv），size_check_direct.csv（direct.csv と同じ列）
show      size.csv の半長 0.3 の行（見積もり）と比べる．同じ比べ方で，半長 1（add10．table.csv の値）の比も出す．
          窓ごとに，偶然の相関の目安（chance）も出す．画面の出力を size_check.log に写す
配置の確認（python3 scratch/mechanisms/model.py check）の出力は size_check_layout.log に写した．
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'dvv'), str(HERE.parents[1])]

import csv
import os
import resource
import time
import warnings
from multiprocessing import get_context

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np

import first_look as fl
import measure
import model
from crackscatter import CrackSystem
from crackscatter.crack import basis_size
from crackscatter.kernel import Medium
from validation import envelope_data as data

PAIR = ('base', 'addsmall')
HALF = model.SHORT_HALF
CHECKED = (7, 77)                  # 確かめる周波数の番号（角周波数 0.98：低い帯域の中央，5.56：高い帯域で使う最も高い周波数）
TOP = len(data.OMEGA) - 1          # 未知数が最も多い周波数（角周波数 6.28．時間とメモリを測るだけ）
FINER = dict(extra_basis=5)        # 項数を増やした解（本計算は extra_basis 3）
LIMIT_GB = 24.0
TABLE, DIRECT, SIZE = HERE / 'size_check.csv', HERE / 'size_check_direct.csv', HERE / 'size.csv'


# ---- 未知数とメモリ ------------------------------------------------------------------------

def cracks(state):
    return model.base_cracks() if state == 'base' else model.cracks_of(state)


def unknowns(state, omega, extra=3, refine=12):
    """解かずに，CrackSystem と同じ決め方で数えた未知数．(全体, 長いクラックの分, 短いクラックの分, 短いクラック 1 本の項数の並び)．"""
    c = cracks(state)
    probe = object.__new__(CrackSystem)            # 最短距離を測る部分だけを使う
    probe.cracks, probe.tangent = c, c.tangent
    i, j, gap, _ = probe._measure_gaps()
    a = c.half_length
    nearest = np.full(len(a), np.inf)
    for index in (i, j):
        np.minimum.at(nearest, index, gap)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ks = Medium.at(model.matrix('addsmall'), omega).ks
    n = 2 * (basis_size(ks, a, extra) + np.minimum(np.ceil(a / nearest), refine).astype(int))
    short = a < 0.5
    return int(n.sum()), int(n[~short].sum()), int(n[short].sum()), n[short] // 2


# ---- 項数を増やした解との比較 ---------------------------------------------------------------

def solve(task):
    """(状態, 周波数の番号, 設定) を 1 つ解く．母岩は base と addsmall で同じ（微小亀裂は空で密度 0.1）．"""
    state, index, options = task
    start = time.time()
    c = cracks(state)
    x, z, _ = data.receivers(model.base_cracks(), model.SEED)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        system = CrackSystem(model.matrix('addsmall'), c, omega=data.OMEGA[index], memory_limit_gb=LIMIT_GB, **options)
        field = system.solve(list(data.SOURCES.values()))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9        # macOS ではバイト
    return field.scattered(x, z), system.size, time.time() - start, peak


def difference(a, b, on):
    """観測点 on での相対的な差 |a - b| / |b|（3 つの震源，2 成分をまとめる）．"""
    return float(np.sqrt(np.sum(np.abs(a[..., on] - b[..., on]) ** 2) / np.sum(np.abs(b[..., on]) ** 2)))


def converge(workers):
    counts = [unknowns('addsmall', w) for w in data.OMEGA]
    sizes = np.array([c[0] for c in counts])
    print(f'addsmall：クラック {len(model.cracks_of("addsmall"))} 本（長い 500，短い {model.SHORT_COUNT}），未知数 {sizes.min()}–{sizes.max()}'
          f'（短いクラックの分 {min(c[2] for c in counts)}–{max(c[2] for c in counts)}）')
    for index in (0, *CHECKED, TOP):
        total, long, short, terms = counts[index]
        values, number = np.unique(terms, return_counts=True)
        print(f'  角周波数 {data.OMEGA[index].real:.2f}：未知数 {total}（長い {long}，短い {short}），短いクラック 1 本の項数（開口，すべりそれぞれ）'
              + '，'.join(f'{v}：{k} 本' for v, k in zip(values, number)) + f'．行列 {1e-9 * 24 * total ** 2:.1f} GB')
    base = [unknowns('base', data.OMEGA[i])[0] for i in (0, TOP)]
    print(f'  参考：base の未知数 {base[0]}–{base[1]}．長いクラックの未知数が増えるのは，近くに短いクラックが来て，近い相手の分の項が増えるため')

    tasks = [('addsmall', i, FINER) for i in CHECKED] + [('addsmall', TOP, {})] + [('addsmall', i, {}) for i in CHECKED] \
        + [('base', i, o) for i in CHECKED for o in ({}, FINER)]
    with get_context('spawn').Pool(workers, maxtasksperchild=1) as pool:
        found = dict(zip([(s, i, bool(o)) for s, i, o in tasks], pool.map(solve, tasks, chunksize=1)))
    saved = np.load(model.path_of('base'))
    rings = saved['ring']
    print('\n1 つの計算（別のプロセス．同時に動くのは最大 {} つ）'.format(workers))
    for (state, index, finer), (_, size, spent, peak) in sorted(found.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
        print(f'  {state:8s} 角周波数 {data.OMEGA[index].real:.2f} {"項数 +2" if finer else "本計算  "}：未知数 {size}，{spent:.0f} 秒，最大のメモリ {peak:.1f} GB')
    print('\n散乱波の相対的な差（全観測点 / 距離 12 と 18 の観測点）')
    for index in CHECKED:
        print(f'  角周波数 {data.OMEGA[index].real:.2f}（帯域の重み 低 {fl.weight(data.OMEGA[index], "low"):.2f}，中 {fl.weight(data.OMEGA[index], "middle"):.2f}，'
              f'高 {fl.weight(data.OMEGA[index], "high"):.2f}）')
        a3, a5, b3, b5 = (found[(s, index, f)][0] for s in PAIR[::-1] for f in (False, True))
        kept = saved['scattered'][index]
        for name, on in (('全観測点', np.ones(len(rings), bool)), ('距離 12，18', (rings == 1) | (rings == 2))):
            print(f'    {name}：base を解き直した値 ÷ 保存した値の差 {difference(b3, kept, on):.1e}，'
                  f'項数 +2 との差 base {difference(b3, b5, on):.2e}，addsmall {difference(a3, a5, on):.2e}．'
                  f'変化 (addsmall − base) の大きさ ÷ base {difference(a5, b5, on):.3f}，変化の誤差 {difference(a3 - b3, a5 - b5, on):.2e}')
    estimate(sizes, found, workers)


def estimate(sizes, found, workers):
    """本計算の時間とメモリの見積もり．本計算の項数の 3 つの計算から 時間 = c × 未知数^p を当てはめ，全周波数で足す．"""
    pick = [v for (s, _, finer), v in found.items() if s == 'addsmall' and not finer]
    n, t, peak = (np.array([v[k] for v in pick], float) for k in (1, 2, 3))
    p, c = np.polyfit(np.log(n), np.log(t), 1)
    each = np.exp(c) * sizes.astype(float) ** p
    print(f'\n見積もり：1 周波数の時間 ∝ 未知数^{p:.2f}．全 {len(sizes)} 周波数の合計 {each.sum() / 60:.0f} 分（1 プロセス）．'
          + '，'.join(f'{w} プロセスで約 {each.sum() / w / 60:.0f} 分' for w in (2, 3)))
    worst = np.sort(peak)[-1]
    print(f'最大のメモリ（未知数 {int(n[np.argmax(peak)])} の計算で {worst:.1f} GB）× プロセス数：2 で {2 * worst:.0f} GB，3 で {3 * worst:.0f} GB'
          f'（{workers} プロセスで動かしたときの値）')


# ---- 測定 ---------------------------------------------------------------------------------

def one(task):
    """measure.one の行に，窓ごとの引き伸ばしの相関の 2 番目の山（相関と，その e）を加える．"""
    pair, band, source = task
    rows = measure.one(task)
    time_, a, _, where = measure.record(pair[0], band, source)
    b = measure.record(pair[1], band, source)[1]
    for row in rows:
        on = where == [k for k, v in measure.an.RINGS.items() if v == row['distance']][0]
        found = measure.an.stretch(time_, a[:, on], b[:, on], row['start'], row['end'], measure.GRID)
        row.update(peak2=found[3], peak2_dvv=found[4])
    return rows


def chance(band, source, lag=8.0):
    """偶然の相関の目安．base の窓と，addsmall の lag だけ後の波形（無関係なコーダ）を同じ引き伸ばしで比べた相関の最大．
    窓ごと（16–56 を除く）に，距離 12 と 18 で平均する．相関がこの値に近い窓では，-ln(相関) も dv/v も決まらない．"""
    time_, a, _, where = measure.record(PAIR[0], band, source)
    b = measure.record(PAIR[1], band, source)[1]
    k = int(round(lag / (time_[1] - time_[0])))
    later = np.concatenate([b[..., k:], np.zeros(b.shape[:-1] + (k,))], axis=-1)
    return [np.mean([measure.an.stretch(time_, a[:, where == ring], later[:, where == ring], lo, hi, measure.GRID)[1] for ring in measure.RINGS])
            for lo, hi in measure.WINDOWS[:-1]]


def run(workers):
    for state in PAIR:
        if not model.path_of(state).exists():
            sys.exit(f'{model.path_of(state).name} がない．先に python3 scratch/mechanisms/model.py run 3 addsmall')
    tasks = [(PAIR, band, source) for band in fl.BANDS for source in measure.SOURCES]
    with get_context('spawn').Pool(workers) as pool:
        measure.write(TABLE, [row for part in pool.map(one, tasks, chunksize=1) for row in part])
        measure.write(DIRECT, [row for part in pool.starmap(measure.direct_rows, [(PAIR, b) for b in fl.BANDS]) for row in part])


# ---- まとめ -------------------------------------------------------------------------------

def estimates(half):
    with open(SIZE, newline='') as f:
        return {r['band']: {k: float(v) for k, v in r.items() if k != 'band'} for r in csv.DictReader(f) if float(r['half_length']) == half}


def lapse(rows, pair, band):
    """窓ごとの (経過時間の中央, 平均の相関, 平均の帯域のずれだけによる相関, 平均の 1 - 相関)．3 つの震源，距離 12 と 18 の平均．"""
    out = []
    for lo, hi in measure.WINDOWS[:-1]:
        pick = [r for r in rows if (r['first'], r['second'], r['band'], r['place'], r['start'], r['end']) == (*pair, band, 'all', lo, hi)]
        out.append(((lo + hi) / 2, np.mean([r['correlation'] for r in pick]), np.mean([r['band_only'] for r in pick]),
                    np.mean([1 - r['correlation'] for r in pick])))
    return np.array(out)


def growth(t, y):
    """-ln(相関) の経過時間による増え方．(直線の傾き, 切片, べき t^q の q)．窓 16–24 から 48–56 で当てはめる．"""
    keep = t > 16
    slope, cut = np.polyfit(t[keep], y[keep], 1)
    power = np.polyfit(np.log(t[keep]), np.log(np.maximum(y[keep], 1e-12)), 1)[0]
    return slope, cut, power


def coda(rows, pair, band):
    """窓 16–56 の dv/v．(平均, 震源ごとの平均の辞書, 震源ごとの扇形のばらつきの辞書, 2 番目の山の相関の最大)．"""
    pick = [r for r in rows if (r['first'], r['second'], r['band'], r['place'], r['start'], r['end']) == (*pair, band, 'all', *measure.WINDOWS[-1])]
    each = {s: np.mean([r['dvv'] for r in pick if r['source'] == s]) for s in measure.SOURCES}
    spread = {s: np.mean([r['spread'] for r in pick if r['source'] == s]) for s in measure.SOURCES}
    peaks = [r.get('peak2', np.nan) for r in pick]
    second = np.nanmax(peaks) if np.any(np.isfinite(peaks)) else np.nan
    return np.mean([r['dvv'] for r in pick]), each, spread, second


def show():
    table, direct = measure.read(TABLE), measure.read(DIRECT)
    old = measure.read(measure.TABLE)
    th, ref = estimates(HALF), estimates(1.0)
    print(f'base → addsmall：半長 {HALF} の空のクラック {model.SHORT_COUNT} 本が現れる（加わる密度 0.00995．add10 の 50 本と同じ）．'
          'コーダは 3 つの震源と距離 12，18 の平均（場所 all）')
    for band in fl.BANDS:
        e = th[band]
        print(f'\n== 帯域 {band}（長さ ÷ 母岩の S波の波長 {e["length_over_wavelength"]:.3f}）')
        mean, each, spread, second = coda(table, PAIR, band)
        print(f'  コーダの dv/v（窓 16–56）：測定 {mean * 100:+.3f} %（' + '，'.join(f'{s} {each[s] * 100:+.3f} ± {spread[s] * 100:.3f}' for s in measure.SOURCES)
              + f'），見積もり {e["coda"] * 100:+.3f} %，比 {mean / e["coda"]:.2f}．引き伸ばしの相関の 2 番目の山（最大）{second:.3f}')
        for r in (r for r in direct if r['band'] == band):
            guess = e['change_' + r['wave']]
            print(f'  直達 {r["wave"]} 距離 {r["distance"]:g}：{r["dvv"] * 100:+.3f} ± {r["spread"] * 100:.3f} %（相関 {r["correlation"]:.4f}），'
                  f'平均的な波の見積もり {guess * 100:+.3f} %，比 {r["dvv"] / guess:.2f}')
        rate = e['rate_scatter'] + e['rate_drift']
        rows = lapse(table, PAIR, band)
        level = np.mean([chance(band, s) for s in measure.SOURCES], axis=0)
        print('  窓     1 - 相関  帯域のずれだけ   -ln(相関)  見積もり  比     帯域のずれを除いた -ln  比     相関  偶然の相関')
        for (t, cc, only, loss), (lo, hi), floor in zip(rows, measure.WINDOWS[:-1], level):
            minus, clean = -np.log(cc), -np.log(cc / only)
            print(f'  {lo:2.0f}–{hi:2.0f}  {loss:8.4f}  {1 - only:10.4f}     {minus:9.4f}  {rate * t:8.4f}  {minus / (rate * t):5.2f}   {clean:9.4f}       {clean / (rate * t):5.2f}'
                  f'   {cc:.3f}  {floor:.3f}')
        t, minus = rows[:, 0], -np.log(rows[:, 1])
        slope, cut, power = growth(t, minus)
        late = (t > 16)
        print(f'  窓 48–56 の 1 - 相関：測定 {rows[-1, 3]:.3f}，見積もり {e["loss"]:.3f}（散乱の項 {e["loss_scatter"]:.3f}，走時の差の項 {e["loss_drift"]:.4f}）')
        print(f'  -ln(相関) の増え方（窓 16–24 から 48–56）：傾き {slope:.4f} / 時間（見積もりの率 {rate:.4f} の {slope / rate:.2f} 倍），切片 {cut:+.3f}，'
              f't^{power:.2f}．比の中央値 {np.median(minus[late] / (rate * t[late])):.2f}')
        r1 = lapse(old, ('base', 'add10'), band)
        rate1 = ref[band]['rate_scatter'] + ref[band]['rate_drift']
        m1 = -np.log(r1[:, 1])
        s1, c1, q1 = growth(r1[:, 0], m1)
        d1 = coda(old, ('base', 'add10'), band)[0]
        print(f'  参考 半長 1（add10）：dv/v 比 {d1 / ref[band]["coda"]:.2f}，-ln(相関) 比の中央値 {np.median(m1[late] / (rate1 * r1[late, 0])):.2f}，'
              f'傾き ÷ 率 {s1 / rate1:.2f}，切片 {c1:+.3f}，t^{q1:.2f}')


if __name__ == '__main__':
    if sys.argv[1] == 'converge':
        converge(int(sys.argv[2]))
    elif sys.argv[1] == 'measure':
        run(int(sys.argv[2]))
        show()
    else:
        show()
