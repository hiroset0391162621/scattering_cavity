"""母岩（微小亀裂を平均として含めた岩石）の速度を，微小亀裂の状態ごとに並べる．理論だけで，波の計算はしない．

    python3 scratch/mixed/states.py

変化の向きを整理するための表．どの状態から，どの状態へ移るかで，速度変化の符号が決まる．
(1) 中身ごとの速度（密度 0.1 と 0.11），(2) 状態の間の変化，(3) ガス入りのばねの強さ C による違い．
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

import warnings

import numpy as np

from crackscatter import Dry, Family, Fluid, FluidFilled, smear_small_cracks
from validation.dense_media import UNIT

import model

OMEGA = 2.1                                  # 中間の帯域の中心．この大きさの微小亀裂では，速度は周波数にほとんどよらない
FILLINGS = {'dry': Dry(), 'gas': model.GAS, 'liquid': model.LIQUID}
NAMES = {'none': 'クラックなし', 'dry': '空', 'gas': 'ガス入り（C = 1）', 'liquid': '液体入り'}


def speeds(parts):
    """微小亀裂の並び [(密度, 中身), ...] を平均として含めた母岩の (P波速度, S波速度)．"""
    if not parts:
        return UNIT.vp, UNIT.vs
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rock = smear_small_cracks(UNIT, [Family(density, 2 * model.SMALL_HALF, filling) for density, filling in parts])
        kp, ks = rock.wavenumbers(OMEGA)
    return OMEGA / kp.real, OMEGA / ks.real


def change(first, second):
    return tuple(100 * (b / a - 1) for a, b in zip(first, second))


def main():
    d = model.SMALL_DENSITY
    level = {'none': speeds([])}
    for name, filling in FILLINGS.items():
        level[name] = speeds([(d, filling)])
    print(f'(1) 母岩の速度（微小亀裂の密度 {d:g}，半長 {model.SMALL_HALF:g}，ω = {OMEGA:g}）．クラックのない岩石との差を % で添える')
    for name in ('none', 'liquid', 'gas', 'dry'):
        p, s = level[name]
        dp, ds = change(level['none'], level[name])
        print(f'    {NAMES[name]:<14} P {p:.4f} ({dp:+6.2f} %)   S {s:.4f} ({ds:+6.2f} %)   P/S {p / s:.3f}')
    print('(2) 状態の間の変化（前 → 後）．P，S の順に %')
    pairs = [('空 → ガス入り', 'dry', 'gas'), ('空 → 液体入り', 'dry', 'liquid'), ('ガス入り → 液体入り', 'gas', 'liquid'),
             ('ガス入り → 空', 'gas', 'dry'), ('液体入り → ガス入り', 'liquid', 'gas'), ('液体入り → 空', 'liquid', 'dry'),
             ('クラックなし → 空のクラックが現れる', 'none', 'dry'), ('クラックなし → ガス入りのクラックが現れる', 'none', 'gas'),
             ('クラックなし → 液体入りのクラックが現れる', 'none', 'liquid')]
    for text, first, second in pairs:
        dp, ds = change(level[first], level[second])
        print(f'    {text:<28} P {dp:+6.2f}   S {ds:+6.2f}')
    for name, filling in FILLINGS.items():
        dp, ds = change(level[name], speeds([(1.1 * d, filling)]))
        print(f'    {NAMES[name]}のクラックが 1 割増える        P {dp:+6.2f}   S {ds:+6.2f}')
    print('    一部だけが変わる場合（残りは空のまま）')
    part = {'gas20': [(0.8 * d, Dry()), (0.2 * d, model.GAS)], 'liquid20': [(0.8 * d, Dry()), (0.2 * d, model.LIQUID)]}
    for text, first, second in (('空 → 2 割がガス入り', None, 'gas20'), ('空 → 2 割が液体入り', None, 'liquid20'),
                                ('2 割が液体入り → 2 割がガス入り', 'liquid20', 'gas20'),
                                ('2 割がガス入り → 2 割が液体入り', 'gas20', 'liquid20')):
        a = level['dry'] if first is None else speeds(part[first])
        dp, ds = change(a, speeds(part[second]))
        print(f'    {text:<28} P {dp:+6.2f}   S {ds:+6.2f}')
    print('(3) 空 → ガス入りの変化と，ばねの強さ C = (K_f/μ)(長さ/厚さ)．P，S の順に %')
    for c in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0):
        filling = FluidFilled(Fluid(c, 1e-3), aspect=1.0, flow=False)
        dp, ds = change(level['dry'], speeds([(d, filling)]))
        print(f'    C = {c:<6g} P {dp:+6.2f}   S {ds:+6.2f}')
    dp, ds = change(level['dry'], level['liquid'])
    print(f'    液体入り（開口しない） P {dp:+6.2f}   S {ds:+6.2f}')


if __name__ == '__main__':
    main()
