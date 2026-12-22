"""平均的な波の波数を，周波数ごとに，円周の方位の成分から求める（近くの項も入れた式を合わせる）．

断層型の震源の波は，方位の 2 倍の余弦・正弦の形を持つ．一様で等方な媒質では，その形の波は 2 つのポテンシャル
  φ = a H2(kp r) cos 2θ，ψ = b H2(ks r) sin 2θ
で書け，動径成分は [a kp H2'(kp r) + (2 / r) b H2(ks r)] cos 2θ，横成分は [-(2 / r) a H2(kp r) - b ks H2'(ks r)] sin 2θ になる．
7 つの円での動径成分と横成分の係数に，この式を合わせて kp, ks（複素数）を求める．爆発の震源では，方位によらない動径成分に
-a kp H1(kp r) を合わせて kp を求める．領域の縁からの反射（内向きの波）は入れていない．
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

import warnings

import numpy as np
from scipy.optimize import least_squares
from scipy.special import h1vp, hankel1

import model
from crackscatter import Family, coherent_wave
from validation import envelope_data as data
from validation.dense_media import UNIT

LEAST = 10.0
an_names = {'dry': '空', 'gas': 'ガス入り', 'liquid': '液体入り'}
short = {'dry': '空', 'gas': 'ガス', 'liquid': '液体'}


def harmonics(state, radius, tag, source, order):
    """(角周波数, 円の半径, 動径成分の余弦の係数, 横成分の正弦の係数)．係数の形は (円, 周波数)．"""
    d = np.load(model.OUT / f'{"dry" if state == "none" else state}_{radius:g}{tag}.npz')
    k = list(model.SOURCES).index(source)
    u = d['incident'][:, k] if state == 'none' else (d['incident'] + d['scattered'])[:, k]
    angle = np.arctan2(d['z'], d['x'])
    radii, radial, transverse, leak = [], [], [], []
    for i, r in enumerate(model.RINGS):
        on = d['ring'] == i
        if not on.any() or r < LEAST:
            continue
        t = angle[on]
        ur = u[:, 0, on] * np.cos(t) + u[:, 1, on] * np.sin(t)
        ut = -u[:, 0, on] * np.sin(t) + u[:, 1, on] * np.cos(t)
        design = np.ones((on.sum(), 1)) if order == 0 else np.stack([np.cos(order * t), np.sin(order * t)], axis=1)
        cr = np.linalg.lstsq(design, ur.T, rcond=None)[0]
        ct = np.linalg.lstsq(design, ut.T, rcond=None)[0]
        radii.append(r)
        radial.append(cr[0])
        transverse.append(ct[-1])
        leak.append(0.0 if order == 0 else np.abs(cr[1]).mean() / np.abs(cr[0]).mean())
    return d['omega'], np.array(radii), np.array(radial), np.array(transverse), max(leak)


def fit_couple(omega, r, radial, transverse, start):
    def matrix(kp, ks):
        top = np.stack([kp * h1vp(2, kp * r), 2 / r * hankel1(2, ks * r)], axis=1)
        bottom = np.stack([-2 / r * hankel1(2, kp * r), -ks * h1vp(2, ks * r)], axis=1)
        return np.concatenate([top, bottom])
    target = np.concatenate([radial, transverse])
    def misfit(p):
        g = matrix(p[0] + 1j * p[1], p[2] + 1j * p[3])
        rest = target - g @ np.linalg.lstsq(g, target, rcond=None)[0]
        return np.concatenate([rest.real, rest.imag]) / np.linalg.norm(target)
    found = least_squares(misfit, [start[0].real, start[0].imag, start[1].real, start[1].imag], xtol=1e-12, ftol=1e-12)
    return found.x[0] + 1j * found.x[1], found.x[2] + 1j * found.x[3], np.linalg.norm(found.fun)


def fit_explosion(omega, r, radial, start):
    def misfit(p):
        g = (-(p[0] + 1j * p[1]) * hankel1(1, (p[0] + 1j * p[1]) * r))[:, None]
        rest = radial - g @ np.linalg.lstsq(g, radial, rcond=None)[0]
        return np.concatenate([rest.real, rest.imag]) / np.linalg.norm(radial)
    found = least_squares(misfit, [start.real, start.imag], xtol=1e-12, ftol=1e-12)
    return found.x[0] + 1j * found.x[1], np.linalg.norm(found.fun)


def main(radius, tag, first='dry', second='gas'):
    speed, misfits = {}, {}
    one, two = an_names[first], an_names[second]
    for state in ('none', first, second):
        omega, r, radial, transverse, leak = harmonics(state, radius, tag, 'couple', 2)
        guess = {'none': (1.732, 1.0), 'dry': (1.42, 0.88), 'gas': (1.53, 0.91), 'liquid': (1.70, 0.94)}[state]
        found = [fit_couple(w, r, radial[:, j], transverse[:, j], (w / guess[0], w / guess[1])) for j, w in enumerate(omega)]
        speed[state, 'P2'] = omega.real / np.array([f[0].real for f in found])
        speed[state, 'S'] = omega.real / np.array([f[1].real for f in found])
        misfits[state, 'couple'] = np.array([f[2] for f in found])
        omega, r, radial, _, _ = harmonics(state, radius, tag, 'explosion', 0)
        found = [fit_explosion(w, r, radial[:, j], w / guess[0]) for j, w in enumerate(omega)]
        speed[state, 'P'] = omega.real / np.array([f[0].real for f in found])
        misfits[state, 'explosion'] = np.array([f[1] for f in found])
        print(f'{state:4s}：合わせた式との差（相対）断層型 {misfits[state, "couple"].min():.4f}–{misfits[state, "couple"].max():.4f}，'
              f'爆発 {misfits[state, "explosion"].min():.4f}–{misfits[state, "explosion"].max():.4f}，別の方位の成分への漏れ {leak:.3f}')
    ka = omega.real
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        c = {state: coherent_wave(UNIT, Family(data.DENSITY, data.LENGTH, model.STATES[state]), ka / (2 * np.pi)) for state in (first, second)}
    w = model.weight(ka) ** 2 * ka ** 2
    mean = lambda v: float(np.sum(w * v) / w.sum())
    line = lambda name, v, fmt='{:6.3f}': print(f'  {name:16s}' + ' '.join(fmt.format(x) for x in v))
    line('ka', ka)
    line('none S', speed['none', 'S']); line('none P（爆発）', speed['none', 'P']); line('none P（断層型）', speed['none', 'P2'])
    for kind, key in (('S', 'S'), ('P', 'P'), ('P', 'P2')):
        name = {'S': 'S', 'P': 'P（爆発）', 'P2': 'P（断層型）'}[key]
        theory = {state: getattr(c[state], kind).velocity for state in (first, second)}
        line(f'{name} {short[first]} 測定', speed[first, key]); line(f'{name} {short[first]} 理論', theory[first])
        line(f'{name} {short[second]} 測定', speed[second, key]); line(f'{name} {short[second]} 理論', theory[second])
        line(f'{name} dv/v 測定', (speed[second, key] / speed[first, key] - 1) * 100, '{:+6.2f}')
        line(f'{name} dv/v 理論', (theory[second] / theory[first] - 1) * 100, '{:+6.2f}')
        print(f'  → {name}：帯域の重みで平均：{one} {mean(speed[first, key]):.4f}（理論 {mean(theory[first]):.4f}），{two} {mean(speed[second, key]):.4f}（理論 {mean(theory[second]):.4f}），'
              f'dv/v {mean(speed[second, key] / speed[first, key] - 1) * 100:+.2f}%（理論 {mean(theory[second] / theory[first] - 1) * 100:+.2f}%）')


if __name__ == '__main__':
    main(float(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else '', *sys.argv[3:5])
