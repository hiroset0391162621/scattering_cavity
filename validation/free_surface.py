"""長い空のクラックを地表の代わりに使えるかの下見．

    python3 -m validation.free_surface

空のクラックの面には力がかからないので，面の片側だけを見れば地表と同じ条件になる．クラックの少し下に鉛直な力の
震源を置き，同じ深さの点で波を求めて，面に沿って進む波がレイリー波になっているかを確かめる．

角周波数に虚部を与えて，クラックの端で反射して戻る波を弱めてある．そのときレイリー波は exp(i k x)，
k = 角周波数 ÷ レイリー波の速度 の形で進むので，位相の傾きは k の実部，振幅の対数の傾きは k の虚部の符号を
変えたものになる．確かめたのは鉛直成分の進み方だけで，振幅の大きさは確かめていない．
"""
import numpy as np
from scipy.optimize import brentq

from crackscatter import CrackSet, CrackSystem, Dry, LineForce
from validation.dense_media import UNIT

CASES = ((30.0, 2.0 + 0.15j, 1.0, 60), (30.0, 2.0 + 0.15j, 0.4, 90), (60.0, 2.0 + 0.10j, 1.5, 80),
         (60.0, 1.0 + 0.10j, 1.5, 60))         # クラックの半長，角周波数，震源と観測点の深さ，展開に足す項数


def rayleigh_speed(rock):
    """レイリー波の速度．レイリーの式の根．"""
    ratio = (rock.vs / rock.vp) ** 2
    equation = lambda c: (2 - c ** 2) ** 2 - 4 * np.sqrt(1 - ratio * c ** 2) * np.sqrt(1 - c ** 2)
    return rock.vs * brentq(equation, 0.5, 0.999)


def run():
    speed = rayleigh_speed(UNIT)
    print(f'レイリー波の速度は S波の {speed / UNIT.vs:.4f} 倍')
    for half, omega, depth, extra in CASES:
        surface = CrackSet(np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([half]), [Dry()], np.array([0]))
        field = CrackSystem(UNIT, surface, omega=omega, extra_basis=extra).solve([LineForce(0.0, -depth, 0.0, 1.0)])
        x = np.arange(8.0, half - 12.0, 0.25)
        z = np.full(len(x), -depth)
        vertical = (field.incident(x, z) + field.scattered(x, z))[0, 1]
        wavenumber = omega / speed
        phase = np.polyfit(x, np.unwrap(np.angle(vertical)), 1)[0]
        decay = np.polyfit(x, np.log(abs(vertical)), 1)[0]
        print(f'半長 {half:g}，角周波数 {omega.real:g}，深さ {depth:g}：位相の傾き {phase:.4f}（レイリー波 {wavenumber.real:.4f}，'
              f'S波 {omega.real / UNIT.vs:.4f}），振幅の対数の傾き {decay:.4f}（レイリー波 {-wavenumber.imag:.4f}）')


if __name__ == '__main__':
    run()
