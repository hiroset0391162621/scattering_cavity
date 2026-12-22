"""混合モデル：波長と同程度のクラックの群を，微小亀裂を平均として含めた母岩の中に置く．設定と計算．

    python3 scratch/mixed/model.py check                      # 微小亀裂を入れない場合が，既存の結果と一致することの確認
    python3 scratch/mixed/model.py run 3 dry gas liquid       # 3 プロセスで，微小亀裂が空，ガス入り，液体入りの 3 状態
    python3 scratch/mixed/model.py run 3 gas20 liquid20 dry11 # 小さい変化：2 割だけガス入り，2 割だけ液体入り，空のまま 1 割増

波長と同程度のクラック（半長 1，密度 0.1，空）の並び，震源，観測点，周波数は validation.envelope_data の配置 1 と同じ．
違うのは母岩で，クラックのない岩石の代わりに，微小亀裂（半長 SMALL_HALF，密度 SMALL_DENSITY，向きはランダム）を
平均的な速度に置き換えた岩石（crackscatter.smear_small_cracks）を使う．微小亀裂は領域の外も含めて一様にある．
微小亀裂が出す散乱波は計算に入らない（平均的な波の減衰としてだけ入る．この大きさでは無視できる）．
結果は，このフォルダの out/ に，validation/results/envelopes と同じ形式で置く．
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

import os
import time
import warnings
from multiprocessing import get_context

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np

from crackscatter import CrackSystem, Dry, Family, smear_small_cracks
from validation import envelope_data as data
from validation.dense_media import UNIT

OUT = Path(__file__).resolve().parent / 'out'
SEED = 1                                      # 波長と同程度のクラックの並び（validation.envelope_data の配置 1）
LARGE = 'dry'                                 # 波長と同程度のクラックの中身．どの状態でも変えない
SMALL_HALF, SMALL_DENSITY = 0.01, 0.1         # 微小亀裂の半長（波長と同程度のクラックの 100 分の 1）と密度
GAS, LIQUID = data.FILLINGS['gas'], data.FILLINGS['liquid']
# 微小亀裂の状態．(密度のうちの割合, 中身) の並び．'none' は微小亀裂なし（確認用）
STATES = {'none': (),
          'dry': ((1.0, Dry()),),
          'gas': ((1.0, GAS),),
          'liquid': ((1.0, LIQUID),),
          'gas20': ((0.8, Dry()), (0.2, GAS)),            # 微小亀裂の 2 割だけがガス入り
          'liquid20': ((0.8, Dry()), (0.2, LIQUID)),      # 微小亀裂の 2 割だけが液体入り
          'dry11': ((1.1, Dry()),)}                       # 空の微小亀裂が 1 割増える（密度 0.11）


def small_cracks(state):
    return [Family(SMALL_DENSITY * share, 2 * SMALL_HALF, filling) for share, filling in STATES[state]]


def matrix(state):
    """微小亀裂を平均として含めた母岩．"""
    if not STATES[state]:
        return UNIT
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return smear_small_cracks(UNIT, small_cracks(state))


def one_frequency(task):
    state, omega, options = task
    start = time.time()
    cracks = data.layout(LARGE, SEED)
    x, z, _ = data.receivers(cracks, SEED)
    rock = matrix(state)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        system = CrackSystem(rock, cracks, omega=omega, **options)
        field = system.solve(list(data.SOURCES.values()))
        kp, ks = rock.wavenumbers(omega)
    return field.incident(x, z), field.scattered(x, z), system.size, time.time() - start, kp, ks, rock.shear_modulus(omega)


def run(workers, states, options=None, tag=''):
    OUT.mkdir(exist_ok=True)
    for state in states:
        path = OUT / f'{state}_{SEED}{tag}.npz'
        if path.exists():
            print(f'{path.name} はすでにある', flush=True)
            continue
        start = time.time()
        cracks = data.layout(LARGE, SEED)
        x, z, ring = data.receivers(cracks, SEED)
        tasks = [(state, w, options or {}) for w in data.OMEGA]
        with get_context('spawn').Pool(workers, maxtasksperchild=4) as pool:
            results = pool.map(one_frequency, tasks, chunksize=1)
        np.savez(path, omega=data.OMEGA, x=x, z=z, ring=ring, incident=np.array([r[0] for r in results]),
                 scattered=np.array([r[1] for r in results]), crack_x=cracks.x, crack_z=cracks.z, crack_angle=cracks.angle,
                 crack_half_length=cracks.half_length, kp=np.array([r[4] for r in results]), ks=np.array([r[5] for r in results]),
                 mu=np.array([r[6] for r in results]))
        sizes = [r[2] for r in results]
        print(f'{state}：クラック {len(cracks)} 本，未知数 {min(sizes)}–{max(sizes)}，観測点 {len(x)}，'
              f'1 周波数 {np.mean([r[3] for r in results]):.0f} 秒（最大 {max(r[3] for r in results):.0f} 秒），全体 {time.time() - start:.0f} 秒', flush=True)


def check():
    """微小亀裂を入れない場合（'none'）が，既存の結果（validation/results/envelopes/dry_1.npz）と一致することを確かめる．
    あわせて，微小亀裂を入れた場合の 1 周波数の計算時間と未知数の数を見る．"""
    saved = np.load(data.FOLDER / f'{LARGE}_{SEED}.npz')
    for j in (0, 44, 88):
        incident, scattered, size, took, *_ = one_frequency(('none', data.OMEGA[j], {}))
        diff = lambda a, b: np.sqrt(np.sum(np.abs(a - b) ** 2) / np.sum(np.abs(b) ** 2))
        print(f'角周波数 {data.OMEGA[j].real:.3f}：既存の結果との差 入射波 {diff(incident, saved["incident"][j]):.1e}，散乱波 {diff(scattered, saved["scattered"][j]):.1e}'
              f'（未知数 {size}，{took:.0f} 秒）', flush=True)
    for state in ('dry', 'liquid'):
        for j in (0, 88):
            _, _, size, took, kp, ks, mu = one_frequency((state, data.OMEGA[j], {}))
            w = data.OMEGA[j]
            print(f'{state:6s} 角周波数 {w.real:.3f}：母岩の速度 P {(w / kp).real:.4f} S {(w / ks).real:.4f}，剛性率 {mu:.4f}，未知数 {size}，{took:.0f} 秒', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check()
    else:
        run(int(sys.argv[2]), sys.argv[3:])
