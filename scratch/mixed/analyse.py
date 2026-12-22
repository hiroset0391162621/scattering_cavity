"""混合モデル（微小亀裂をならした母岩 + 波長と同程度のクラック）で，微小亀裂の中身を変えた前後の波形を比べる．

    python3 scratch/mixed/analyse.py dry gas          # 微小亀裂が 空 → ガス入り
    python3 scratch/mixed/analyse.py dry liquid       # 微小亀裂が 空 → 液体入り

帯域ごとに，次を出す．時間の単位は，波長と同程度のクラックの半長 ÷ クラックのない岩石の S波速度．
(1) 理論：母岩（微小亀裂入り）の速度と，その中に波長と同程度のクラックを置いたときの平均的な波の速度
(2) 円の上で平均した直達波の着く時刻のずれ → 直達波の dv/v
(3) 経過時間の窓ごとのストレッチング（円周上の全観測点と 2 成分をまとめた相関）→ コーダの dv/v と，合わせた後の相関
(4) 時間波形に戻すときの誤差の目安（散乱体のない場合の波形の，同じ窓での大きさ）
dv/v > 0 は，変化後のほうが波が早く着く（速くなる）ことを表す．± は，円周を 6 つの扇形に分けて 1 つずつ抜いたばらつき
（並びは 1 通りだけ）．
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'dvv'), str(HERE.parents[1])]

import warnings

import numpy as np
from scipy.interpolate import CubicSpline

import first_look as fl
import model
from crackscatter import Dry, Family, coherent_wave
from validation import envelope_data as data

NAMES = {'none': 'なし', 'dry': '空', 'gas': 'ガス入り', 'liquid': '液体入り', 'gas20': '2 割がガス入り', 'liquid20': '2 割が液体入り',
         'dry11': '空のまま 1 割増'}
GRID = np.arange(-0.04, 0.2201, 0.0005)                       # 引き伸ばしの探索範囲
LAGS = np.arange(-4.0, 4.0001, 0.005)
HALF = {'low': 9.0, 'middle': 4.5, 'high': 2.5}               # 直達波のまわりに取る窓の半分の幅
WINDOWS = ((8.0, 16.0), (16.0, 24.0), (24.0, 32.0), (32.0, 40.0), (40.0, 48.0), (48.0, 56.0), (16.0, 56.0))
RINGS = dict(enumerate(data.RINGS))


def record(state, band, source, plain=False):
    """(時刻, 波形（成分, 観測点, 時刻）, 観測点の方位, 円の番号)．時刻 0 は震源の波形の中心．plain は散乱体なし．"""
    d = np.load(model.OUT / f'{state}_{model.SEED}.npz')
    k = list(data.SOURCES).index(source)
    w = fl.weight(d['omega'], band)
    used = w > 0
    when = np.arange(0.0, data.WINDOW - 2.0, fl.STEP)
    spectra = d['incident'][used, k] if plain else (d['incident'] + d['scattered'])[used, k]
    wave = data.signal(spectra, d['omega'][used], w[used], when, fl.DELAY[band])
    return when - fl.DELAY[band], wave.real, np.arctan2(d['z'], d['x']), d['ring']


def stretch(time, a, b, first, last, grid=GRID):
    """窓 [first, last] で，b(t) と a(t (1 + e)) の相関が最大になる e．(e, 相関, e = 0 での相関, 2 番目の山の相関, その e)．"""
    spline = CubicSpline(time, a, axis=-1)
    keep = (time >= first) & (time <= last)
    t, cur = time[keep], b[..., keep]
    power = np.sum(cur ** 2)
    found = np.empty(len(grid))
    for i, e in enumerate(grid):
        ref = spline(t * (1 + e))
        found[i] = np.sum(cur * ref) / np.sqrt(power * np.sum(ref ** 2))
    top = int(np.argmax(found))
    e = grid[top]
    if 0 < top < len(grid) - 1:
        y0, y1, y2 = found[top - 1:top + 2]
        e += 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (grid[1] - grid[0])
    peaks = [i for i in range(1, len(grid) - 1) if found[i] > found[i - 1] and found[i] >= found[i + 1] and i != top]
    second = max(peaks, key=lambda i: found[i]) if peaks else None
    return (e, found[top], found[int(np.argmin(np.abs(grid)))],
            found[second] if second is not None else np.nan, grid[second] if second is not None else np.nan)


def sectors(angle, on, count=6):
    """円周を count 個の扇形に分け，1 つずつ抜いた観測点の組．"""
    index = np.flatnonzero(on)
    which = np.floor((angle[index] % (2 * np.pi)) / (2 * np.pi / count)).astype(int)
    return [index[which != k] for k in range(count)]


def jackknife(values):
    values = np.asarray(values)
    return np.sqrt((len(values) - 1) / len(values) * np.sum((values - values.mean()) ** 2))


def stack(wave, angle, index, kind):
    """平均波形．kind は 'P'（爆発の動径成分の平均）か 'S'（断層型の横成分 × 放射の形の平均）．"""
    c, s = np.cos(angle[index])[:, None], np.sin(angle[index])[:, None]
    if kind == 'P':
        return (wave[0][index] * c + wave[1][index] * s).mean(axis=0)
    shape = np.sin(2 * angle[index])
    return ((-wave[0][index] * s + wave[1][index] * c) * shape[:, None]).sum(axis=0) / (shape ** 2).sum()


def shift(time, a, b, first, last):
    """b(t) = a(t + tau) に最もよく合う tau と，そのときの相関．"""
    spline = CubicSpline(time, a)
    keep = (time >= first) & (time <= last)
    t, cur = time[keep], b[keep]
    cc = np.array([np.sum(cur * spline(t + lag)) / np.sqrt(np.sum(cur ** 2) * np.sum(spline(t + lag) ** 2)) for lag in LAGS])
    top = int(np.argmax(cc))
    tau = LAGS[top]
    if 0 < top < len(LAGS) - 1:
        y0, y1, y2 = cc[top - 1:top + 2]
        tau += 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (LAGS[1] - LAGS[0])
    return tau, cc[top]


def theory(band, states):
    """帯域の重みで平均した速度．状態ごとに {'matrix': (P, S), 'mean': (P, S)}．mean は波長と同程度のクラックも入れた平均的な波．"""
    omega = np.linspace(*fl.BANDS[band], 41)[1:-1]
    w = fl.weight(omega, band) ** 2 * omega ** 2
    mean = lambda v: float(np.sum(w * v) / w.sum())
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for state in states:
            rock = model.matrix(state)
            k = np.array([rock.wavenumbers(x) for x in omega])
            c = coherent_wave(rock, Family(data.DENSITY, data.LENGTH, Dry()), omega / (2 * np.pi))
            out[state] = {'matrix': (mean(omega / k[:, 0].real), mean(omega / k[:, 1].real)), 'mean': (mean(c.P.velocity), mean(c.S.velocity)),
                          'free': (1 / mean(1 / c.P.mean_free_path), 1 / mean(1 / c.S.mean_free_path))}
    return out


def mixed(first, second):
    """P と S が，2 次元で十分に混ざったとき（エネルギーの割合が P 1 : S (vP/vS)^2）の，経過時間の変化から決まる dv/v．"""
    share_p = 1 / (1 + (first[0] / first[1]) ** 2)
    return 1 / (share_p * first[0] / second[0] + (1 - share_p) * first[1] / second[1]) - 1, share_p


def main(first, second, sources=('couple', 'explosion', 'force'), rings=(1, 2)):
    one, two = NAMES[first], NAMES[second]
    print(f'微小亀裂（半長 {model.SMALL_HALF}，密度 {model.SMALL_DENSITY}）：{one} → {two}．波長と同程度のクラックは {NAMES[model.LARGE]} のまま．並び {model.SEED}')
    for band in fl.BANDS:
        speeds = theory(band, (first, second))
        change = lambda key, i: (speeds[second][key][i] / speeds[first][key][i] - 1) * 100
        both, share = mixed(speeds[first]['matrix'], speeds[second]['matrix'])
        print(f'\n== 帯域 {band}（角周波数 {fl.BANDS[band][0]}–{fl.BANDS[band][1]}）')
        for state in (first, second):
            s = speeds[state]
            print(f'  理論 {NAMES[state]}：母岩 P {s["matrix"][0]:.4f} S {s["matrix"][1]:.4f}   平均的な波（クラック入り）P {s["mean"][0]:.4f} S {s["mean"][1]:.4f}'
                  f'   平均自由行程 P {s["free"][0]:.1f} S {s["free"][1]:.1f}')
        print(f'  理論の dv/v：母岩 P {change("matrix", 0):+.2f}% S {change("matrix", 1):+.2f}%   平均的な波 P {change("mean", 0):+.2f}% S {change("mean", 1):+.2f}%'
              f'   P と S が混ざった場合（P の割合 {share:.3f}）{both * 100:+.2f}%')

        print('  (2) 平均した直達波')
        for kind, source in (('P', 'explosion'), ('S', 'couple')):
            time, a, angle, where = record(first, band, source)
            b = record(second, band, source)[1]
            for ring in (0, 1):
                on = where == ring
                arrival = RINGS[ring] / speeds[first]['mean']['PS'.index(kind)]
                window = (arrival - HALF[band], arrival + HALF[band])
                index = np.flatnonzero(on)
                tau, cc = shift(time, stack(a, angle, index, kind), stack(b, angle, index, kind), *window)
                spread = jackknife([shift(time, stack(a, angle, s, kind), stack(b, angle, s, kind), *window)[0] for s in sectors(angle, on)])
                # 着く時刻が arrival から arrival - tau になるので，速度の比 - 1 は tau / (arrival - tau)
                print(f'     {kind} 距離 {RINGS[ring]:g}：dv/v {tau / (arrival - tau) * 100:+6.2f} ± {spread * arrival / (arrival - tau) ** 2 * 100:.2f}%（理論 {change("mean", "PS".index(kind)):+.2f}%）  相関 {cc:.4f}')

        print('  (3) 経過時間の窓ごとのストレッチング')
        for source in sources:
            time, a, angle, where = record(first, band, source)
            b = record(second, band, source)[1]
            plain = record(first, band, source, plain=True)[1]
            for ring in rings:
                on = where == ring
                top = np.sqrt(np.sum(plain[:, on] ** 2, axis=0).mean(axis=0).max())
                print(f'     震源 {source}，距離 {RINGS[ring]:g}')
                for lo, hi in WINDOWS:
                    keep = (time >= lo) & (time <= hi)
                    rms = lambda w: np.sqrt(np.sum(w[:, on][..., keep] ** 2, axis=0).mean()) / top
                    e, cc, zero, other, where_other = stretch(time, a[:, on], b[:, on], lo, hi)
                    spread = jackknife([stretch(time, a[:, s], b[:, s], lo, hi)[0] for s in sectors(angle, on)])
                    print(f'       窓 {lo:2.0f}–{hi:2.0f}：dv/v {e * 100:+6.2f} ± {spread * 100:.2f}%  相関 {cc:.3f}（合わせる前 {zero:+.3f}，2 番目の山 {other:.3f} @ {where_other * 100:+.1f}%）'
                          f'  大きさ {rms(a):.4f} → {rms(b):.4f}  散乱体なし {rms(plain):.1e}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
