"""微小亀裂（S波の波長がクラックの長さの 10 倍以上）の群での，中身の変化の前後の波形．境界積分法の設定と計算．

長さの単位はクラックの半長 a，時間の単位は a ÷ 母岩の S波速度．クラックの密度（本数 × a^2 ÷ 面積）は 0.1 で，
これまでの計算（validation.envelope_data）と同じ．違うのは周波数で，ka = 0.13–0.38（中心 0.25）を使う．
結果は，このフォルダの out/ に置く．

    python3 scratch/micro/model.py 80 3 1                # 半径 80，3 プロセス，展開の項数 +1．空とガス入り
    python3 scratch/micro/model.py 80 3 1 liquid         # 液体入り（開口しない．すべりは自由）を加える
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

import time
from multiprocessing import get_context

import numpy as np

from crackscatter import CrackSet, CrackSystem, Dry, Family, random_cracks
from crackscatter.population import point_segment_distance
from validation import envelope_data as data
from validation.dense_media import UNIT

HERE = Path(__file__).parent
OUT = HERE / 'out'
CLEAR = 1.5                                   # 震源のまわりに，クラックを置かない半径
SEED = 1
# 変化の前（空）と後（ガス入り．ばねの強さ C = 1）．液体入り（開口しない）は，あとから加えた
STATES = {'dry': Dry(), 'gas': data.FILLINGS['gas'], 'liquid': data.FILLINGS['liquid']}
FIRST = ('dry', 'gas')                        # 最初の計算と解析で使った 2 状態
WINDOW = 400.0                                # 計算する時間の枠
DAMPING = np.log(300.0) / WINDOW              # 枠の外から回り込む波を抑えるための，角周波数の虚部
INDEX = np.arange(8, 25)
OMEGA = 2 * np.pi * INDEX / WINDOW + 1j * DAMPING              # 実部は 0.126–0.377
CENTRE, WIDTH = 0.25, 0.05                    # 帯域の中心と幅（角周波数 = ka）
DELAY = 5 / WIDTH                             # 計算の枠の中で，震源の波形の中心を置く時刻
RINGS = {10.0: 24, 20.0: 36, 30.0: 48, 40.0: 60, 50.0: 72, 60.0: 84, 70.0: 96}        # 観測点を並べる円の半径と点数
SOURCES = data.SOURCES                        # 爆発，断層型，力


def layout(state, radius, seed=SEED):
    """クラックの配置．中身が違っても，同じ seed なら同じ並びになる．"""
    inside = lambda x, z: float(CLEAR < np.hypot(x, z) < radius)
    drawn = random_cracks(Family(data.DENSITY * np.pi / 4, data.LENGTH, STATES[state]), (-radius, radius, -radius, radius),
                          seed, weight=inside)
    keep = (np.hypot(drawn.x, drawn.z) > CLEAR) & (np.hypot(drawn.x, drawn.z) < radius)
    return CrackSet(drawn.x[keep], drawn.z[keep], drawn.angle[keep], drawn.half_length[keep], drawn.filling, drawn.kind[keep])


def receivers(cracks, radius, seed=SEED):
    """観測点の (x, z, 円の番号)．クラックのごく近く（半長の 5% 以内）の点は除く．クラックのある範囲の中の円だけを使う．"""
    rng = np.random.default_rng(1000 + seed)
    tx, tz = cracks.tangent
    xs, zs, rings = [], [], []
    for i, (r, count) in enumerate(RINGS.items()):
        if r >= radius - 5:
            continue
        angle = 2 * np.pi * (np.arange(count) + rng.uniform()) / count
        x, z = r * np.cos(angle), r * np.sin(angle)
        gap = np.array([point_segment_distance(px, pz, cracks.x, cracks.z, tx, tz, cracks.half_length).min()
                        for px, pz in zip(x, z)])
        xs.append(x[gap > 0.05])
        zs.append(z[gap > 0.05])
        rings.append(np.full((gap > 0.05).sum(), i))
    return np.concatenate(xs), np.concatenate(zs), np.concatenate(rings)


def one_frequency(task):
    state, radius, omega, options = task
    start = time.time()
    cracks = layout(state, radius)
    x, z, _ = receivers(cracks, radius)
    system = CrackSystem(UNIT, cracks, omega=omega, memory_limit_gb=24.0, **options)
    field = system.solve(list(SOURCES.values()))
    return field.incident(x, z), field.scattered(x, z), system.size, time.time() - start


def run(radius, workers, options, tag='', states=FIRST):
    OUT.mkdir(exist_ok=True)
    for state in states:
        path = OUT / f'{state}_{radius:g}{tag}.npz'
        if path.exists():
            print(f'{path.name} はすでにある', flush=True)
            continue
        start = time.time()
        cracks = layout(state, radius)
        x, z, ring = receivers(cracks, radius)
        tasks = [(state, radius, w, options) for w in OMEGA]
        with get_context('spawn').Pool(workers, maxtasksperchild=1) as pool:
            results = pool.map(one_frequency, tasks, chunksize=1)
        np.savez(path, omega=OMEGA, x=x, z=z, ring=ring, incident=np.array([r[0] for r in results]),
                 scattered=np.array([r[1] for r in results]), crack_x=cracks.x, crack_z=cracks.z, crack_angle=cracks.angle,
                 crack_half_length=cracks.half_length, radius=radius)
        print(f'{state} 半径 {radius:g}：クラック {len(cracks)} 本，未知数 {results[0][2]}，観測点 {len(x)}，'
              f'1 周波数 {np.mean([r[3] for r in results]):.0f} 秒，全体 {time.time() - start:.0f} 秒', flush=True)


# ---- 時間波形 ------------------------------------------------------------------------------------------------------

def weight(omega):
    """帯域の重み．ガウス関数に，幅の 3 倍のところで 0 になる余弦の 2 乗を掛けた形（validation.envelope_data と同じ形）．"""
    offset = np.clip(np.abs(np.real(omega) - CENTRE) / WIDTH, 0, 3)
    return np.exp(-offset ** 2 / 2) * np.cos(np.pi * offset / 6) ** 2


def signal(spectra, omega, when):
    """帯域を通した速度の解析信号．spectra の先頭の軸が周波数で，戻り値の末尾の軸が時刻（計算の枠の中の時刻）．"""
    factor = -1j * omega * weight(omega) * np.exp(1j * omega * DELAY) * 2 / WINDOW
    back = np.exp(-1j * np.outer(omega.real, when)) * np.exp(DAMPING * when)
    return np.tensordot(spectra * factor.reshape(-1, *[1] * (spectra.ndim - 1)), back, axes=(0, 0))


def record(state, radius, source, step=0.5, tag='', scattered_only=False, plain=False):
    """(時刻, 速度の波形（成分, 観測点, 時刻）, 観測点の方位, 円の番号)．時刻 0 は震源の波形の中心．"""
    d = np.load(OUT / f'{state}_{radius:g}{tag}.npz')
    k = list(SOURCES).index(source)
    when = np.arange(0.0, WINDOW - 20.0, step)
    spectra = d['scattered'][:, k] if scattered_only else d['incident'][:, k] if plain else (d['incident'] + d['scattered'])[:, k]
    wave = signal(spectra, d['omega'], when).real
    return when - DELAY, wave, np.arctan2(d['z'], d['x']), d['ring']


if __name__ == '__main__':
    radius, workers = float(sys.argv[1]), int(sys.argv[2])
    extra = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    run(radius, workers, dict(extra_basis=extra), tag='' if extra == 3 else f'_extra{extra}', states=tuple(sys.argv[4:]) or FIRST)
