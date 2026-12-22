"""微小亀裂の群（半径 80，約 2000 本）での，中身の変化（既定は空 → ガス入り）の前後の波形の解析．

    python3 scratch/micro/analyse2.py 80 _extra1                 # 空 → ガス入り
    python3 scratch/micro/analyse2.py 80 _extra1 dry liquid      # 空 → 液体入り

(1) 理論（平均的な波）の速度と平均自由行程
(2) 平均した直達波：円ごとの着く時刻のずれを距離に対して直線で合わせ，速度を求める（散乱体なし → 空，→ ガス入り，空 → ガス入り）
(3) 同じことを周波数ごとの位相で確かめる
(4) 経過時間の窓ごとのストレッチング（円周上の全観測点と 2 成分をまとめた相関）と，波の大きさ
ばらつきの目安（±）は，円周を 6 つの扇形に分け，1 つずつ抜いて求めた（配置は 1 つだけ）．
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

import numpy as np

import analyse as an
import model
from validation.dense_media import UNIT

MATRIX = {'P': float(UNIT.vp), 'S': float(UNIT.vs)}
SOURCE = {'P': 'explosion', 'S': 'couple'}


def load(state, radius, source, tag):
    """state が 'none' なら散乱体のない場合の波形．"""
    if state == 'none':
        return model.record('dry', radius, source, tag=tag, plain=True)
    return model.record(state, radius, source, tag=tag)


def ring_shifts(first, second, kind, radius, tag, speed, keep=None):
    """円ごとの (距離, ずれ, 相関)．ずれ tau は，second の平均波形が first より tau だけ早いことを表す．"""
    time, a, angle, where = load(first, radius, SOURCE[kind], tag)
    b = load(second, radius, SOURCE[kind], tag)[1]
    out = []
    for i, r in enumerate(model.RINGS):
        on = where == i
        if not on.any():
            continue
        if keep is not None:
            on &= keep(angle)
        arrival = r / speed
        tau, cc = an.shift(time, an.stack(time, a, angle, on, kind), an.stack(time, b, angle, on, kind),
                           arrival - an.HALF, arrival + an.HALF)
        out.append((r, tau, cc))
    return np.array(out)


def slope(found, least=20.0):
    """ずれ ÷ 距離（距離 least 以上の円で，原点を通らない直線を合わせた傾き）．"""
    used = found[found[:, 0] >= least - 1e-9]
    return np.polyfit(used[:, 0], used[:, 1], 1)[0]


def sector(k, count=6):
    return lambda angle: np.floor((angle % (2 * np.pi)) / (2 * np.pi / count)).astype(int) != k


def speed_after(before, s):
    """ずれの傾き s = 1 / before - 1 / after から，変化後の速度．"""
    return 1 / (1 / before - s)


def spectra_slope(first, second, kind, radius, tag):
    """周波数ごとに，円周で平均したスペクトルの位相の差を距離に対して直線で合わせ，速度の比 - 1 を求める．"""
    def mean_spectrum(state):
        d = np.load(model.OUT / f'{"dry" if state == "none" else state}_{radius:g}{tag}.npz')
        k = list(model.SOURCES).index(SOURCE[kind])
        u = d['incident'][:, k] if state == 'none' else (d['incident'] + d['scattered'])[:, k]
        angle = np.arctan2(d['z'], d['x'])
        out = []
        for i, r in enumerate(model.RINGS):
            on = d['ring'] == i
            if not on.any() or r < 20:
                continue
            if kind == 'P':
                out.append((u[:, 0, on] * np.cos(angle[on]) + u[:, 1, on] * np.sin(angle[on])).mean(axis=1))
            else:
                shape = np.sin(2 * angle[on])
                out.append(((-u[:, 0, on] * np.sin(angle[on]) + u[:, 1, on] * np.cos(angle[on])) * shape).sum(axis=1) / (shape ** 2).sum())
        return d['omega'], np.array([r for r in model.RINGS if 20 <= r < radius - 5]), np.array(out)
    omega, r, a = mean_spectrum(first)
    b = mean_spectrum(second)[2]
    phase = np.unwrap(np.angle(b / a), axis=0)               # (円, 周波数)．外向きの波の位相は波数 × 距離
    return omega.real, np.array([np.polyfit(r, phase[:, j], 1)[0] for j in range(len(omega))])


def main(radius, tag, first='dry', second='gas'):
    speeds = an.theory((first, second))
    one, two = an.NAMES[first], an.NAMES[second]
    grid = None if (first, second) == ('dry', 'gas') else an.WIDE
    print(f'半径 {radius:g}．帯域の中心 ka = {model.CENTRE}（S波の波長はクラックの長さの {np.pi / model.CENTRE:.1f} 倍，P波は {np.pi / model.CENTRE * MATRIX["P"]:.1f} 倍）')
    for state in (first, second):
        s = speeds[state]
        print(f'  理論 {state:4s}：速度 P {s["P"]:.4f}  S {s["S"]:.4f}   平均自由行程 P {s["free_P"]:.0f}  S {s["free_S"]:.0f}')
    predicted = {k: (speeds[second][k] / speeds[first][k] - 1) * 100 for k in 'PS'}
    print(f'  理論の dv/v（{one} → {two}）：P {predicted["P"]:+.2f}%  S {predicted["S"]:+.2f}%')

    print('\n(2) 平均した直達波：円ごとのずれと，距離に対する傾きから求めた速度')
    for kind in 'PS':
        base = MATRIX[kind]
        found = {}
        for before, after, speed in (('none', first, base), ('none', second, base), (first, second, speeds[first][kind])):
            rows = ring_shifts(before, after, kind, radius, tag, speed)
            parts = [slope(ring_shifts(before, after, kind, radius, tag, speed, keep=sector(k))) for k in range(6)]
            found[before, after] = (slope(rows), an.jackknife(parts), rows)
            print(f'  {kind} {before:>4s} → {after:4s}：ずれ ' + ' '.join(f'{t:+.2f}' for t in rows[:, 1]) + f'（距離 {" ".join(f"{r:g}" for r in rows[:, 0])}）'
                  f'  相関 {rows[:, 2].min():.4f}–{rows[:, 2].max():.4f}')
        dry = speed_after(base, found['none', first][0])
        gas = speed_after(base, found['none', second][0])
        d_dry = abs(dry ** 2 * found['none', first][1])
        d_gas = abs(gas ** 2 * found['none', second][1])
        s, ds, _ = found[first, second]
        change = (speed_after(dry, s) / dry - 1) * 100
        d_change = dry * ds * 100
        print(f'     測った速度：{one} {dry:.4f} ± {d_dry:.4f}（理論 {speeds[first][kind]:.4f}），{two} {gas:.4f} ± {d_gas:.4f}（理論 {speeds[second][kind]:.4f}）')
        print(f'     測った dv/v（{one} → {two}）：{change:+.2f} ± {d_change:.2f}%（2 つの速度の比からは {(gas / dry - 1) * 100:+.2f}%）   理論 {predicted[kind]:+.2f}%')

    print('\n(3) 周波数ごとの位相から（距離 20 以上の円）．dv/v [%]')
    for kind in 'PS':
        omega, s = spectra_slope(first, second, kind, radius, tag)
        base = MATRIX[kind]
        _, s_dry = spectra_slope('none', first, kind, radius, tag)
        # 位相の傾き = 波数の差 = 角周波数 × (1 / 変化後の速度 - 1 / 変化前の速度)
        dry = 1 / (1 / base + s_dry / omega)
        gas = 1 / (1 / dry + s / omega)
        import warnings
        from crackscatter import Family, coherent_wave
        from validation import envelope_data as data
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            c = {state: getattr(coherent_wave(UNIT, Family(data.DENSITY, data.LENGTH, f), omega / (2 * np.pi)), kind).velocity
                 for state, f in ((first, model.STATES[first]), (second, model.STATES[second]))}
        print(f'  {kind} ka        ' + ' '.join(f'{w:6.3f}' for w in omega))
        print(f'  {kind} 測定 {one}    ' + ' '.join(f'{v:6.3f}' for v in dry))
        print(f'  {kind} 理論 {one}    ' + ' '.join(f'{v:6.3f}' for v in c[first]))
        print(f'  {kind} 測定 dv/v  ' + ' '.join(f'{(g / d - 1) * 100:+6.2f}' for g, d in zip(gas, dry)))
        print(f'  {kind} 理論 dv/v  ' + ' '.join(f'{(g / d - 1) * 100:+6.2f}' for g, d in zip(c[second], c[first])))
        w = model.weight(omega) ** 2 * omega ** 2
        print(f'  {kind} 帯域の重みで平均した dv/v：測定 {np.sum(w * (gas / dry - 1)) / w.sum() * 100:+.2f}%   理論 {np.sum(w * (c[second] / c[first] - 1)) / w.sum() * 100:+.2f}%')

    print('\n(4) 経過時間の窓（長さ 60）ごとのストレッチングと，波の大きさ（散乱体のない場合の最大を 1）')
    for source in ('couple', 'explosion', 'force'):
        time, a, angle, where = model.record(first, radius, source, tag=tag)
        b = model.record(second, radius, source, tag=tag)[1]
        plain = model.record(first, radius, source, tag=tag, plain=True)[1]
        for i, r in enumerate(model.RINGS):
            on = where == i
            if not on.any() or r not in (20.0, 40.0, 60.0):
                continue
            top = np.sqrt(np.sum(plain[:, on] ** 2, axis=0).mean(axis=0).max())
            print(f'  震源 {source}，距離 {r:g}')
            for lo in np.arange(0.0, time[-1] - 59.0, 30.0):
                hi = lo + 60.0
                keep = (time >= lo) & (time <= hi)
                level = np.sqrt(np.sum(a[:, on][..., keep] ** 2, axis=0).mean()) / top
                e, cc, zero = an.stretch(time, a[:, on], b[:, on], max(lo, 1.0), hi, grid)
                spread = an.jackknife([an.stretch(time, a[:, s], b[:, s], max(lo, 1.0), hi, grid)[0] for s in an.sectors(angle, on)])
                print(f'     窓 {lo:5.0f}–{hi:5.0f}：大きさ {level:.4f}   dv/v {e * 100:+6.2f} ± {spread * 100:.2f}%   相関 {cc:.4f}（合わせる前 {zero:.4f}）')


if __name__ == '__main__':
    main(float(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else '', *sys.argv[3:5])
