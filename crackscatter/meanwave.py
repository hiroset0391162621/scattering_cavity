"""多数のクラックを直接計算し，平均的な波の速度と減衰を測る（理論の検証用）．

厚さ H，幅 W の帯にクラックをランダムに置き，上向きと下向きの平面波を当てる．各クラックが前方に出す波を
幅で平均して深さごとに足すと，平均的な波の振幅 A(z) が得られる．ln A(z) の傾きから波数を求め，
配置を変えて繰り返したときのばらつきから誤差を見積もる．
"""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from .direct import CrackSystem
from .population import random_cracks
from .sources import PlaneWave

WAVES = [PlaneWave(kind, angle) for kind in 'PS' for angle in (0.0, 180.0)]


@dataclass
class MeasuredWave:
    wavenumber: complex
    velocity: float
    velocity_error: float
    qinv: float
    qinv_error: float
    remaining: float        # 帯を抜けたときに残っている平均的な波の振幅


def _one_realisation(args):
    rock, population, freq, width, thickness, gap, seed, layout, options = args
    cracks = layout(population, (-width / 2, width / 2, 0.0, thickness), seed, gap)
    field = CrackSystem(rock, cracks, freq, **options).solve(WAVES)
    return cracks.x, cracks.z, np.array([field.forward_amplitude(i) for i in range(len(WAVES))])


def _profiles(results, waves, half_width, thickness, depth):
    """1 + (深さごとに足した前方への波)．上向きと下向きの入射を並べて返す．"""
    rows = []
    for i in waves:
        for x, z, forward in results:
            inside = np.abs(x) < half_width
            along = z[inside] if WAVES[i].angle == 0 else thickness - z[inside]
            order = np.argsort(along)
            summed = np.r_[0, np.cumsum(forward[i][inside][order])] / (2 * half_width)
            rows.append(1 + summed[np.searchsorted(along[order], depth, side='right')])
    return np.array(rows)


def _slope(profiles, depth, thickness):
    """ln A(z) の傾き．平均的な波が弱くなり，ばらつきに埋もれた深さより先は使わない．"""
    mean = profiles.mean(0)
    noise = profiles.std(0, ddof=1) / np.sqrt(len(profiles)) / np.abs(mean)
    lost = np.flatnonzero((noise > 0.2) | (np.abs(mean) < 0.12))
    lost = lost[lost > 3]
    end = depth[lost[0]] if len(lost) else thickness
    use = (depth > 0.04 * thickness) & (depth < min(0.96 * thickness, end))
    if use.sum() < 8:
        return np.nan
    weight = 1 / (noise[use] + 0.01)
    return (np.polyfit(depth[use], np.log(np.abs(mean[use])), 1, w=weight)[0]
            + 1j * np.polyfit(depth[use], np.unwrap(np.angle(mean[use])), 1, w=weight)[0])


def run_many(function, tasks, workers):
    """workers 個のプロセスで並べて計算する（1 なら並べない）．"""
    if workers <= 1:
        return list(map(function, tasks))
    with ProcessPoolExecutor(workers, multiprocessing.get_context('spawn')) as pool:
        return list(pool.map(function, tasks))


def measure_mean_wave(rock, population, freq, width, thickness, realisations=12, seed=0, gap=0.1,
                      workers=1, layout=random_cracks, **options):
    """P波と S波の MeasuredWave を {'P': ..., 'S': ...} で返す．

    幅はクラック長の 50 倍程度，厚さは平均的な波の振幅が 0.1 から 0.7 に減る程度に取る．
    母岩に吸収があるときは使えない．配置の作り方は layout(population, box, seed, gap) で変えられる．
    options は CrackSystem に渡す．
    """
    options = {'extra_basis': 4, 'refine': 3, **options}
    tasks = [(rock, population, freq, width, thickness, gap, seed + i, layout, options)
             for i in range(realisations)]
    results = run_many(_one_realisation, tasks, workers)
    omega, depth, out = 2 * np.pi * freq, np.linspace(0, thickness, 161), {}
    for kind, waves, k in zip('PS', ((0, 1), (2, 3)), rock.wavenumbers(omega)):
        # 側面から回り込む波の影響を避けて，中央だけを使う
        half_width = np.clip(width / 2 - 1.1 * np.sqrt(2 * np.pi / k * thickness), 0.18 * width, 0.4 * width)
        profiles = _profiles(results, waves, half_width, thickness, depth)
        rng, K = np.random.default_rng(0), []
        for trial in range(201):
            pick = np.arange(realisations) if trial == 0 else rng.integers(0, realisations, realisations)
            K.append(k - 1j * _slope(profiles[np.r_[pick, pick + realisations]], depth, thickness))
        K = np.array(K)
        velocity, qinv = omega / K.real, 2 * K.imag / K.real
        out[kind] = MeasuredWave(K[0], velocity[0], np.nanstd(velocity[1:]), qinv[0], np.nanstd(qinv[1:]),
                                 float(np.abs(profiles.mean(0)[-1])))
    return out
