"""共有ページに加えた，計算の条件ごとの概念図．PyGMT で描く．

    .venv/bin/python scratch/concepts/figures.py                    # 全部の図を scratch/concepts/figures/*.png に書く
    .venv/bin/python scratch/concepts/figures.py micro_states      # 名前を挙げた図だけ

図の名前の頭は，載せる共有ページを表す（micro：微小亀裂の変化，twod：2 次元の比較，threed：3 次元のクラック群，
first：合成波形による試験のまとめ）．様式（文字，色）は validation/synthetic_figures.py に合わせ，模式図の部品は
scratch/mechanisms/figures.py のものを使う．図の中の文字は英語（GMT の標準のフォントに日本語の字形がないため）．
材料は保存済みの配置と表だけで，新しい波の計算はしない．
色は，載せるページのほかの図に合わせる（空は青，ガス入りは緑，液体入りは橙）．
"""
import csv
import importlib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT)]

import numpy as np

from validation import synthetic_figures as sf
from validation.synthetic_figures import ACCENT, FONT, GREY, INK, PAPER, Canvas


def _load(name, path):
    """別のフォルダの figures.py を，名前を変えて読む（このファイルと同じ名前なので）．"""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mf = _load('mechanism_figures', HERE.parent / 'mechanisms' / 'figures.py')
Sketch, lens, spring, DARK, FAINT = mf.Sketch, mf.lens, mf.spring, mf.DARK, mf.FAINT

OUT = HERE / 'figures'
DRY, GAS, LIQUID = sf.COLOUR['dry'], sf.COLOUR['gas'], sf.COLOUR['liquid']
GAS_PALE, LIQUID_PALE, DRY_PALE = '#9fe3d3', '#f9bd9c', '#a9cbf3'      # クラックの中身を表す，線の下に敷く色
ARROW = '@~\\256@~'
TIMES = '@~\\264@~'
MINUS = '@~\\055@~'
STAR = dict(style='a0.3c', fill=ACCENT, pen=f'0.4p,{INK}')


def save(c, name):
    OUT.mkdir(exist_ok=True)
    c.fig.savefig(OUT / f'{name}.png', dpi=300)
    print(f'scratch/concepts/figures/{name}.png', flush=True)


def table(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def signed(value, digits=2):
    return f'{value:+.{digits}f}'.replace('-', MINUS)


def notes(c, x, y, texts, size=7.5, step=0.34, justify='ML', colour=INK):
    for k, text in enumerate(texts):
        if text:
            c.write(x, y - step * k, text, size, justify, colour=colour)


def bar(c, x, y, length, text, size=7.5, pen=f'1.2p,{INK}'):
    """長さの見本（両端に短い縦線）と，その右の説明．"""
    page = c.page()
    c.fig.plot(x=[x, x + length], y=[y, y], pen=pen, **page)
    for end in (x, x + length):
        c.fig.plot(x=[end, end], y=[y - 0.07, y + 0.07], pen=f'0.6p,{INK}', **page)
    c.write(x + length + 0.15, y, text, size)


def sticks(x, z, angle, half):
    """クラックを線分の並びにする（切れ目に nan を入れる）．"""
    reach_x, reach_z = half * np.cos(angle), half * np.sin(angle)
    blank = np.full(len(x), np.nan)
    return np.column_stack([x - reach_x, x + reach_x, blank]).ravel(), np.column_stack([z - reach_z, z + reach_z, blank]).ravel()


class Window:
    """計算に使った配置のうち，震源のまわりの正方形（1 辺 2 × half）を，同じ縮尺の箱に描く．

    箱は GMT のパネルなので，箱の外に出るクラックは縁で切れる．丸の中は，微小亀裂を拡大した模式図（縮尺は合っていない）．
    """

    def __init__(self, c, layout, half=11.2, size=2.5, seed=11):
        self.c, self.fig, self.half, self.size = c, c.fig, half, size
        d = np.load(layout)
        near = (np.abs(d['crack_x']) < half + 1.5) & (np.abs(d['crack_z']) < half + 1.5)
        self.cracks = tuple(d[key][near] for key in ('crack_x', 'crack_z', 'crack_angle', 'crack_half_length'))
        self.inside = int(((np.abs(d['crack_x']) < half) & (np.abs(d['crack_z']) < half)).sum())
        self.total = len(d['crack_x'])
        self.receivers = (d['x'], d['z'])
        self.unit = size / (2 * half)                       # 長さ 1（半長）が紙の上で何 cm か
        self.view = dict(region=[-half, half, -half, half], projection=f'X{size}c')
        k = self.k = Sketch(c, seed)
        self.centre, self.radius = np.array([size - 0.6, 0.6]), 0.5
        within = lambda q: np.hypot(*(q - self.centre)) < self.radius - 0.09
        low, high = self.centre - self.radius, self.centre + self.radius
        self.tiny = k.place(26, 0.062, low, high, gap=0.03, keep=within)
        self.fresh = k.place(3, 0.062, low, high, [self.tiny], gap=0.03, keep=within)
        self.fifth = k.rng.choice(26, 5, replace=False)

    def box(self, x0, y0, title, lines=(), fill='white', halo=None, ring=None, source=True, pen=None):
        """箱を左下 (x0, y0) に描く．halo はクラックの線の下に敷く色（中身），ring は描く観測点の円の半径の並び．"""
        c, fig, view, size = self.c, self.fig, self.view, self.size
        c.move(x0, y0)
        fig.plot(x=[-self.half, self.half, self.half, -self.half], y=[-self.half, -self.half, self.half, self.half], fill=fill, **view)
        xs, zs = sticks(*self.cracks)
        if halo:
            fig.plot(x=xs, y=zs, pen=f'3p,{halo}', **view)
        fig.plot(x=xs, y=zs, pen=pen or f'0.9p,{DARK}', **view)
        turn = np.linspace(0, 2 * np.pi, 241)
        for radius in ring or ():
            fig.plot(x=radius * np.cos(turn), y=radius * np.sin(turn), pen=f'0.5p,{GREY},1_1.5:0', **view)
        if source:
            fig.plot(x=[0], y=[0], **STAR, **view)
        fig.basemap(frame='0', **view)
        c.write(x0, y0 + size + 0.2, title, 7.5)
        notes(c, x0, y0 - 0.25, lines, size=7)

    def inset(self, x0, y0, halo=None, part=False, more=0, colour=FAINT):
        """丸の中の，拡大した微小亀裂．halo は中身の色，part なら 5 本だけ中身が変わる．more は新しく現れる本数．"""
        k, at = self.k, (x0, y0)
        k.circle(x0 + self.centre[0], y0 + self.centre[1], self.radius, fill='white')
        if halo:
            k.draw(self.tiny, f'2.6p,{halo}', at, self.fifth if part else None)
        k.draw(self.tiny, f'0.7p,{DARK if halo and not part else colour}', at)
        if halo and part:
            k.draw(self.tiny, f'0.7p,{DARK}', at, self.fifth)
        if more:
            k.draw(self.fresh, f'1.3p,{DRY}', at, np.arange(more))


MICRO_LAYOUT = HERE.parent / 'micro' / 'out' / 'dry_80_extra1.npz'
MIXED_LAYOUT = HERE.parent / 'mixed' / 'out' / 'dry_1.npz'
THEORY = HERE.parent / 'mixed' / 'table_theory.csv'


def mixed_modules():
    """scratch/mixed の model と states を読む．model という名前がほかのフォルダのものと重なるので，読んだあと登録を消す．"""
    folder = str(HERE.parent / 'mixed')
    kept = {name: sys.modules.pop(name, None) for name in ('model', 'states')}
    sys.path.insert(0, folder)
    try:
        found = importlib.import_module('model'), importlib.import_module('states')
    finally:
        sys.path.remove(folder)
        for name, module in kept.items():
            sys.modules.pop(name, None)
            if module is not None:
                sys.modules[name] = module
    return found


# ---- 微小亀裂のページ ---------------------------------------------------------------------------------------------------

def micro_states():
    """微小亀裂だけを解いた計算（モデル 1）の条件．同じ 2004 本のクラックで，中身だけを 3 通りに変える．

    箱の中は，計算に使った配置の，震源から 11.2 a 以内の部分（縮尺どおり）．点線の円は，いちばん内側の観測点の円．
    """
    c = Canvas(17.0, 9.35)
    w = Window(c, MICRO_LAYOUT, size=3.6)
    left, step, y0 = 0.3, 4.15, 4.55
    w.box(left, y0, '(a) All dry (empty): before', ('opening of the faces: free',), ring=(10.0,))
    w.box(left + step, y0, '(b) All gas-filled (C = 1): after', ('opening: resisted by a spring',), halo=GAS_PALE, ring=(10.0,))
    w.box(left + 2 * step, y0, '(c) All liquid-filled: after', ('opening: none',), halo=LIQUID_PALE, ring=(10.0,))
    k = w.k
    # 比べた組：(a) の下から (b)，(c) の下へ向かう矢印
    for row, (col, text) in enumerate(((1, 'faster (theory: P +7.5 %, S +3.1 %)'), (2, 'faster still (theory: P +19.6 %, S +7.2 %)'))):
        y = y0 - 0.75 - 0.4 * row
        k.mark(left + 1.8, y, 'c0.14c', fill=INK)
        k.arrow(left + 1.8, y, left + col * step + 1.8, y, pen=f'1.1p,{INK}')
        c.write(left + col * step + 1.95, y, text, 7.5)
    c.write(left, y0 - 0.95, 'compared', 7.5)
    c.write(left, y0 - 1.25, 'pairs:', 7.5)
    x = left + 3 * step + 0.05
    c.write(x, y0 + 3.8, 'Conditions', 7.5, bold=True)
    notes(c, x, y0 + 3.38, ('every crack is solved;', 'all act on each other', '(boundary integral method)', '',
                            'source at the centre:', 'explosion, shear source', 'or single force', '',
                            'receivers: 415 on 7 circles,', 'r = 10 a to 70 a', '',
                            'read: speeds of the direct', 'P and S waves; dv/v and', 'correlation of later arrivals'), size=7, step=0.3)
    c.write(left, 8.98, 'Microcracks alone (model 1): the same cracks with three fillings', 9, bold=True)
    # 縮尺：クラックの長さと，帯域の中心の波長（クラックのない岩石での値）
    y = 2.35
    c.write(left, y, 'Scale of the boxes:', 7.5)
    bar(c, left + 2.7, y, 2 * w.unit, 'crack length, 2 a')
    bar(c, left + 6.2, y, 25.1 * w.unit, 'S wavelength, 25 a (12.6 crack lengths)')
    bar(c, left + 2.7, y - 0.42, 43.5 * w.unit, 'P wavelength, 44 a')
    c.key(left, 1.3, 'crack', pen=f'0.9p,{DARK}', length=0.6, size=7.5)
    c.key(left + 2.0, 1.3, 'gas inside', pen=f'3p,{GAS_PALE}', length=0.6, size=7.5)
    c.key(left + 4.7, 1.3, 'liquid inside', pen=f'3p,{LIQUID_PALE}', length=0.6, size=7.5)
    c.key(left + 7.7, 1.3, 'source', style='a0.3c', fill=ACCENT, pen=f'0.4p,{INK}', length=0.3, size=7.5)
    c.key(left + 9.5, 1.3, 'innermost circle of receivers, r = 10 a', pen=f'0.5p,{GREY},1_1.5:0', length=0.6, size=7.5)
    c.write(left, 0.86, 'Positions, lengths and directions of the cracks are the same in the three states; only the filling differs.  Slip along the faces is free in all three.', 7.5)
    c.write(left, 0.5, f'Drawn to scale from the layout used: the area within 11.2 a of the source, {w.inside} of the {w.total} cracks (region radius 80 a).', 7.5)
    c.write(left, 0.14, 'The cracks are far shorter than the wavelengths (0.08 S wavelength): the microcrack class.', 7.5)
    save(c, 'micro_states')


def micro_pairs():
    """混合モデルの条件．波長と同程度の空のクラック 500 本は変えず，母岩の微小亀裂の状態を 6 通りにして，6 つの組を比べる．

    箱の中は，計算に使った配置 1 の，震源から 11.2 a 以内の部分（縮尺どおり）．微小亀裂は 1 本ずつ描けないので，母岩の色で表し，
    丸の中に拡大した模式図を置く．母岩の速度の変化は，平均的な波の理論の値（中間の帯域の中心）．
    """
    c = Canvas(17.0, 9.75)
    w = Window(c, MIXED_LAYOUT, size=2.5)
    model, states = mixed_modules()
    level = {name: states.speeds([(model.SMALL_DENSITY * share, filling) for share, filling in model.STATES[name]]) for name in model.STATES}
    change = lambda pair: states.change(level[pair[0]], level[pair[1]])[::-1]           # (S, P) の順．ページの表と同じ値
    left, step, y0 = 0.3, 2.77, 6.1
    boxes = (('dry', '(a) All dry: base', dict(), ('microcracks: empty,', 'density 0.10')),
             ('gas20', '(b) A fifth gas-filled', dict(halo=GAS_PALE, part=True), None),
             ('liquid20', '(c) A fifth liquid-filled', dict(halo=LIQUID_PALE, part=True), None),
             ('gas', '(d) All gas-filled', dict(halo=GAS_PALE), None),
             ('liquid', '(e) All liquid-filled', dict(halo=LIQUID_PALE), None),
             ('dry11', '(f) 10 % more, dry', dict(more=3), None))
    for col, (state, title, how, lines) in enumerate(boxes):
        if lines is None:
            s, p = change(('dry', state))
            lines = ('matrix against (a):', f'S {signed(s)} %, P {signed(p)} %', 'faster' if s > 0 else 'slower')
        w.box(left + col * step, y0, title, lines, fill=PAPER)
        w.inset(left + col * step, y0, **how)
    c.write(left, 9.38, 'Mixed model (model 2): the microcracks of the matrix in six states; the 500 wavelength-scale cracks stay dry', 9, bold=True)
    # 比べた組
    y = 4.55
    c.write(left, y, 'Compared pairs (before ' + ARROW + ' after): matrix speed change by theory', 7.5, bold=True)
    pairs = ((('dry', 'gas20'), 'a', 'b', ''), (('dry', 'liquid20'), 'a', 'c', ''), (('dry', 'gas'), 'a', 'd', ''), (('dry', 'liquid'), 'a', 'e', ''),
             (('dry', 'dry11'), 'a', 'f', ': more cracks'), (('liquid20', 'gas20'), 'c', 'b', ': liquid replaced by gas'))
    for row, (pair, first, second, why) in enumerate(pairs):
        s, p = change(pair)
        yy = y - 0.42 - 0.34 * row
        c.write(left, yy, f'({first}) {ARROW} ({second})', 7.5)
        c.write(left + 1.75, yy, f'S {signed(s)} %', 7.5)
        c.write(left + 3.55, yy, f'P {signed(p)} %', 7.5)
        c.write(left + 5.5, yy, ('faster' if s > 0 else 'slower') + why, 7.5)
    # 縮尺と，微小亀裂の説明
    x = 9.6
    c.write(x, y, 'Scale of the boxes', 7.5, bold=True)
    bar(c, x, y - 0.42, 2 * w.unit, 'crack length, 2 a')
    c.write(x, y - 0.8, 'S wavelength in the matrix of (a):', 7.5)
    for j, (length, text) in enumerate(((5.3, 'low band, 5.3 a'), (2.6, 'middle, 2.6 a'), (1.3, 'high, 1.3 a'))):
        bar(c, x + (0.0, 2.75, 5.0)[j], y - 1.18, length * w.unit, text)
    notes(c, x, y - 1.6, ('microcracks: length 0.02 a, a hundredth of the dark cracks;', 'uniform inside and outside the circle of the 500 cracks;',
                           'not solved one by one: they set the P and S speeds', 'of the matrix (mean-wave theory)'), size=7.5, step=0.32)
    c.key(left, 1.4, 'wavelength-scale cracks (dry, solved one by one)', pen=f'0.9p,{DARK}', length=0.6, size=7.5)
    c.key(left + 7.6, 1.4, 'matrix with microcracks', band=PAPER, length=0.6, size=7.5)
    c.key(left + 11.9, 1.4, 'source', style='a0.3c', fill=ACCENT, pen=f'0.4p,{INK}', length=0.3, size=7.5)
    c.key(left, 1.0, 'gas inside', pen=f'2.6p,{GAS_PALE}', length=0.6, size=7.5)
    c.key(left + 2.6, 1.0, 'liquid inside', pen=f'2.6p,{LIQUID_PALE}', length=0.6, size=7.5)
    c.key(left + 5.5, 1.0, 'new microcracks', pen=f'1.3p,{DRY}', length=0.6, size=7.5)
    c.write(left + 9.0, 1.0, 'circle: microcracks, enlarged (not to scale; 26 drawn)', 7.5)
    c.write(left, 0.58, f'Boxes drawn to scale from the layout used (layout 1): the area within 11.2 a of the source, {w.inside} of the {w.total} cracks (region radius 40 a).', 7.5)
    c.write(left, 0.2, 'Source at the centre: explosion, shear source or single force.  Receivers: 328 on circles of r = 6 a, 12 a, 18 a and 24 a.', 7.5)
    save(c, 'micro_pairs')


def switching(rng, stay_p, stay_s, share, end, count):
    """P と S の間を行き来する 2 状態の過程を count 本つくる．それぞれ，切り替わる時刻の並びと，最初の状態（True が P）を返す．"""
    paths = []
    for _ in range(count):
        state = rng.random() < share
        first, t, turns = state, 0.0, [0.0]
        while t < end:
            t += rng.exponential(stay_p if state else stay_s)
            turns.append(min(t, end))
            state = not state
        paths.append((np.array(turns), first))
    return paths


def time_as_p(path, time):
    """経過時間 time までに P として進んだ時間．"""
    turns, first = path
    spent = np.zeros_like(time)
    for j in range(len(turns) - 1):
        if (j % 2 == 0) == first:
            spent += np.clip(time, turns[j], turns[j + 1]) - turns[j]
    return spent


def micro_decorrelation(band='middle', end=56.0):
    """相関の低下の見積もりと測り方．(a) 経路ごとの P と S の入れ替わり，(b) P として進んだ時間のばらつき，(c) 式，(d) 測り方．

    (a) と (b) は，見積もりで仮定した 2 状態の過程を，この媒質の入れ替わりの時間（中間の帯域）で乱数からつくったもの．波の計算ではない．
    """
    row = next(r for r in table(THEORY) if r['band'] == band and r['first'] == 'dry' and r['second'] == 'gas20')
    share, tau = float(row['share']), float(row['exchange_time'])
    stay_p, stay_s = tau / (1 - share), tau / share
    rng = np.random.default_rng(3)
    paths = switching(rng, stay_p, stay_s, share, end, 400)
    time = np.linspace(0.0, end, 281)
    spent = np.array([time_as_p(path, time) for path in paths])
    c = Canvas(17.0, 11.8)
    fig = c.fig
    dark, pale = '#5b6068', '#d3d1cb'
    # (a) 経路ごとの入れ替わり．P の割合が小さいものから大きいものまで 5 本
    order = np.argsort(spent[:, -1])
    shown = [paths[order[int(q * (len(paths) - 1))]] for q in (0.1, 0.3, 0.5, 0.7, 0.9)]
    c.move(1.2, 7.55)
    view = dict(region=[0, end, 0.2, 5.8], projection='X7.2c/2.9c')
    fig.basemap(frame=['S', 'xa8f4+lLapse time (a / S-wave speed)'], **view)
    for i, (turns, first) in enumerate(shown):
        y = 5.0 - i
        for j in range(len(turns) - 1):
            is_p = (j % 2 == 0) == first
            fig.plot(x=[turns[j], turns[j + 1], turns[j + 1], turns[j]], y=[y - 0.3, y - 0.3, y + 0.3, y + 0.3], fill=dark if is_p else pale,
                     pen='0.4p,white', **view)
        fig.text(x=-1.2, y=y, text=f'path {i + 1}', font=f'7.5p,{FONT},{INK}', justify='MR', no_clip=True, **view)
        fig.text(x=end + 1.0, y=y, text=f'P for {100 * time_as_p((turns, first), np.array([end]))[0] / end:.0f} %', font=f'7.5p,{FONT},{INK}',
                 justify='ML', no_clip=True, **view)
    c.write(0.3, 10.82, '(a) Each scattered path switches between P and S at the cracks', 8.5)
    c.key(1.2, 6.45, 'travelling as P', band=dark, length=0.6, size=7.5)
    c.key(4.0, 6.45, 'travelling as S', band=pale, length=0.6, size=7.5)
    # (b) P として進んだ時間のばらつき
    c.move(11.3, 7.55)
    view = dict(region=[0, end, 0, 40], projection='X5.2c/2.9c')
    fig.basemap(frame=['WS', 'xa8f4+lLapse time t', 'ya10f5+lTime spent as P'], **view)
    for line in spent[:60]:
        fig.plot(x=time, y=line, pen=f'0.3p,{GREY}', **view)
    spread = np.sqrt(2 * share * (1 - share) * tau * (time - tau * (1 - np.exp(-time / tau))))
    for sign in (-1, 1):
        fig.plot(x=time, y=share * time + sign * spread, pen=f'0.9p,{INK},4_2:0', **view)
    fig.plot(x=time, y=share * time, pen=f'1.5p,{INK}', **view)
    c.write(10.4, 10.82, '(b) Time spent as P: spread among the paths', 8.5)
    c.key(10.4, 6.45, 'mean, f t', pen=f'1.5p,{INK}', length=0.6, size=7.5)
    c.key(12.5, 6.45, 'mean @~\\261@~ standard deviation', pen=f'0.9p,{INK},4_2:0', length=0.6, size=7.5)
    c.key(10.4, 6.07, '60 of the random paths', pen=f'0.3p,{GREY}', length=0.6, size=7.5)
    c.write(0.3, 5.62, f'(a) and (b): random paths with the switching times of this medium ({band} band: mean stay {stay_p:.1f} as P, {stay_s:.1f} as S); not a wave calculation.', 7.5)
    # (c) 式
    c.write(0.3, 4.95, '(c) From the spread to the loss of correlation', 8.5)
    notes(c, 0.5, 4.5, ('travel time of a path after the change  =  t / (1 + e@-S@-)  +  @~D@~ ' + TIMES + ' (its time as P)',
                        '@~D@~  =  1 / (1 + e@-P@-)  ' + MINUS + '  1 / (1 + e@-S@-);      e@-P@-, e@-S@-: speed changes of the matrix',
                        'mean over the paths: removed by one stretch factor; this is dv/v of the coda',
                        'spread among the paths:  |@~D@~| ' + TIMES + ' spread of the time as P;  it stays after stretching',
                        'variance of the time as P  =  2 f (1 ' + MINUS + ' f) @~t@~ t   (t much longer than @~t@~)',
                        MINUS + 'ln(correlation)  =  K @~w@~@+2@+ @~D@~@+2@+ t,      K  =  f (1 ' + MINUS + ' f) @~t@~'), step=0.38)
    notes(c, 0.5, 2.12, ('f: share of time as P, 0.27;   @~t@~: time to switch between P and S, 4.0 to 5.1',
                         '@~w@~: angular frequency;   K = 0.78 to 1.01 in the three bands',
                         'No fitted parameter.'), step=0.36)
    # (d) 測り方
    x = 10.4
    c.write(x, 4.95, '(d) What is measured', 8.5)
    c.move(x + 0.15, 3.95)
    view = dict(region=[0, end, 0, 1], projection='X6.1c/0.55c')
    for lo in (16, 24, 32, 40, 48):
        fig.plot(x=[lo + 0.4, lo + 7.6, lo + 7.6, lo + 0.4], y=[0, 0, 1, 1], fill='#e3e1da', **view)
    fig.basemap(frame=['S', 'xa8f4+lLapse time'], **view)
    notes(c, x, 2.86, ('five windows (shaded), each 8 long:', 'stretch the record before the change to', 'fit the record after; read the correlation left',
                       'slope of ' + MINUS + 'ln(correlation) against lapse time,', 'divided by @~w@~@+2@+ @~D@~@+2@+  =  measured K',
                       'receivers at r = 12 a and 18 a; 3 sources;', '3 bands; the 6 pairs of the mixed model'), step=0.34)
    c.write(0.3, 0.22, 'The apparent loss caused by the band shift of stretching (about 15 e@+2@+ for a uniform speed change e) is subtracted before K is read.', 7.5)
    c.write(0.3, 11.42, 'Loss of correlation in the mixed model: why one stretch factor cannot align all paths', 9, bold=True)
    save(c, 'micro_decorrelation')


def micro_contrast():
    """微小亀裂が変わる場合（混合モデル）と，波長と同程度のクラックの中身が変わる場合（以前の試算）の条件を並べる．"""
    c = Canvas(17.0, 8.3)
    w = Window(c, MIXED_LAYOUT, size=2.9)
    k = w.k
    y0, size = 3.6, 2.9
    xs = (0.3, 4.2, 9.0, 12.9)
    w.box(xs[0], y0, '(a) Before: microcracks dry', fill=PAPER)
    w.inset(xs[0], y0)
    w.box(xs[1], y0, '(b) After: a fifth liquid-filled', fill=PAPER)
    w.inset(xs[1], y0, halo=LIQUID_PALE, part=True)
    w.box(xs[2], y0, '(c) Before: all 500 cracks dry')
    w.box(xs[3], y0, '(d) After: all gas-filled (C = 1)', halo=GAS_PALE)
    for first in (xs[0], xs[2]):
        k.arrow(first + size + 0.12, y0 + size / 2, first + 3.9 - 0.12, y0 + size / 2, pen=f'1.2p,{INK}')
    for x, text in ((xs[0], 'This note (mixed model): the microcracks of the matrix change'),
                    (xs[2], 'Earlier trial: the filling of the wavelength-scale cracks changes')):
        k.line([x, x + 3.9 + size], [y0 + size + 0.55, y0 + size + 0.55], f'0.5p,{GREY}')
        c.write(x, y0 + size + 0.76, text, 8)
    notes(c, xs[0], y0 - 0.28, ('the 500 dry cracks and the scattering paths stay the same;', 'the travel time along each path changes',
                                '(matrix faster: S +1.34 %, P +3.09 %, theory)', 'layout 1; three sources; receivers r = 6 a to 24 a'), step=0.33)
    notes(c, xs[2], y0 - 0.28, ('no microcracks in the matrix (white); the cracks stay in place;', 'each crack scatters with another strength and pattern,',
                                'so the weights of the paths change', 'six layouts (layout 1 drawn); shear source; receivers r = 12 a'), step=0.33)
    c.write(0.3, 7.92, 'Two changes compared: microcracks of the matrix, or the filling of the wavelength-scale cracks', 9, bold=True)
    y = 1.42
    c.write(0.3, y, 'Scale of the boxes:', 7.5)
    bar(c, 3.0, y, 2 * w.unit, 'crack length, 2 a')
    c.write(6.3, y, 'S wavelength:', 7.5)
    for j, (length, text) in enumerate(((5.3, 'low band'), (2.6, 'middle'), (1.3, 'high'))):
        bar(c, 8.3 + (0.0, 2.6, 4.6)[j], y, length * w.unit, text)
    c.key(0.3, 0.98, 'wavelength-scale cracks', pen=f'0.9p,{DARK}', length=0.6, size=7.5)
    c.key(4.3, 0.98, 'matrix with microcracks', band=PAPER, length=0.6, size=7.5)
    c.key(8.3, 0.98, 'liquid inside', pen=f'2.6p,{LIQUID_PALE}', length=0.6, size=7.5)
    c.key(10.9, 0.98, 'gas inside', pen=f'3p,{GAS_PALE}', length=0.6, size=7.5)
    c.key(13.3, 0.98, 'source', style='a0.3c', fill=ACCENT, pen=f'0.4p,{INK}', length=0.3, size=7.5)
    c.write(0.3, 0.56, 'Boxes drawn to scale from layout 1 (the area within 11.2 a of the source).  Circle: microcracks, enlarged (not to scale).', 7.5)
    c.write(0.3, 0.2, 'Wavelengths: 5.3 a, 2.6 a, 1.3 a in the matrix of (a); 6.0 a, 3.0 a, 1.5 a in rock without cracks, as in (c) and (d).', 7.5)
    save(c, 'micro_contrast')


# ---- 3 次元のクラック群のページ -----------------------------------------------------------------------------------------

DISC_FILL = '#dfe5ee'                       # 円盤状のクラックの面の色（ページの図 1 と同じ）
MEDIA_COLOUR = sf.MEDIA_COLOUR              # 空は青，指数関数型は紫，ガウス型は緑（ページの図 4 と同じ）


def disc(k, x, y, width, height, tilt=0.0, fill=DISC_FILL, pen=f'0.8p,{DARK}'):
    """円盤状のクラックを，斜めから見た楕円で描く．"""
    k.fig.plot(data=np.array([[x, y, tilt, width, height]]), style='e', fill=fill, pen=pen, **k.c.page())


def receivers_ring(k, x, y, radius, count=8, start=20.0, size='i0.17c'):
    angles = np.radians(start + 360.0 / count * np.arange(count))
    k.mark(x + radius * np.cos(angles), y + radius * np.sin(angles), size, fill=INK, pen='0.3p,white')


def grid_patch(c, x0, y0, side, cells, span=2.5, tilt=28.0):
    """1 辺が span × 半径 の正方形に，半径あたり cells 個の格子と，クラック（長さ 2 × 半径の線分）が通る箱を描く．縮尺どおり．"""
    fig, page = c.fig, c.page()
    n = int(round(span * cells))
    h = side / n
    reach = cells * np.array([np.cos(np.radians(tilt)), np.sin(np.radians(tilt))])
    t = np.linspace(-1.0, 1.0, 4001)
    hit = {(int(i), int(j)) for i, j in zip(np.floor(n / 2 + t * reach[0]), np.floor(n / 2 + t * reach[1]))}
    for i, j in hit:
        fig.plot(x=x0 + h * np.array([i, i + 1, i + 1, i]), y=y0 + h * np.array([j, j, j + 1, j + 1]), fill=DARK, **page)
    lines = np.arange(n + 1) * h
    blank = np.full(n + 1, np.nan)
    fig.plot(x=np.column_stack([x0 + lines, x0 + lines, blank]).ravel(), y=np.column_stack([y0 + 0 * lines, y0 + side + 0 * lines, blank]).ravel(),
             pen='0.15p,#b9b7b0', **page)
    fig.plot(x=np.column_stack([x0 + 0 * lines, x0 + side + 0 * lines, blank]).ravel(), y=np.column_stack([y0 + lines, y0 + lines, blank]).ravel(),
             pen='0.15p,#b9b7b0', **page)
    mid = np.array([x0 + side / 2, y0 + side / 2])
    fig.plot(x=[mid[0] - h * reach[0], mid[0] + h * reach[0]], y=[mid[1] - h * reach[1], mid[1] + h * reach[1]], pen=f'0.7p,{ACCENT}', **page)
    fig.plot(x=x0 + side * np.array([0, 1, 1, 0, 0]), y=y0 + side * np.array([0, 0, 1, 1, 0]), pen=f'0.5p,{INK}', **page)


def threed_compare():
    """3 次元のクラック群で，差分法と境界積分法を比べるときの条件（4.1 節）．そろえたもの，変えたもの，追加の試算．"""
    c = Canvas(17.0, 13.3)
    k = Sketch(c, 4)
    fig, page = c.fig, c.page()
    small = dict(step=0.31, size=7)
    c.write(0.3, 12.92, 'Comparing the two methods on the same crack cluster: what is matched, what is varied', 9, bold=True)
    top = 12.3
    # (a) 震源をそろえる．差分法は力を 27 個の格子点に分ける
    c.write(0.3, top, '(a) The same source in both methods', 8.5)
    gx, gy, step = 0.95, 10.0, 0.62
    for j in range(3):
        k.line([gx - step / 2, gx + 2.5 * step], [gy + j * step] * 2, '0.3p,#b9b7b0')
        k.line([gx + j * step] * 2, [gy - step / 2, gy + 2.5 * step], '0.3p,#b9b7b0')
    weight = np.array([0.25, 0.5, 0.25])
    for i in range(3):
        for j in range(3):
            k.mark(gx + i * step, gy + j * step, f'c{0.42 * np.sqrt(weight[i] * weight[j] / 0.25):.3f}c', fill=ACCENT, pen=f'0.3p,{INK}')
    k.arrow(gx + step, gy + step, gx + step + 0.62, gy + step + 0.5, pen=f'1.1p,{INK}')
    notes(c, 3.0, 11.75, ('finite differences: the force', 'is spread over 27 grid nodes', '(3 ' + TIMES + ' 3 ' + TIMES + ' 3; one plane drawn;',
                          'area of a dot = its share)', '', 'boundary integral method:', 'solved with the same 27 forces', 'and the same time function'), **small)
    # (b) 散乱波は，クラックのある計算とない計算の差
    x = 7.0
    c.write(x, top, '(b) Scattered wave = with ' + MINUS + ' without', 8.5)
    for col, cracked in enumerate((True, False)):
        cx, cy = x + 1.05 + col * 2.75, 10.75
        k.circle(cx, cy, 0.95, pen=f'0.5p,{GREY},1_1.5:0')
        if cracked:
            for dx, dy, w, hgt, tilt in ((-0.28, 0.36, 0.48, 0.2, 30), (0.28, 0.36, 0.48, 0.36, -20), (0.4, -0.24, 0.48, 0.13, 70),
                                         (-0.36, -0.42, 0.48, 0.3, 10), (-0.68, 0.0, 0.48, 0.1, 95), (0.12, -0.66, 0.48, 0.24, -50)):
                disc(k, cx + dx, cy + dy, w, hgt, tilt)
        k.mark(cx, cy, 'a0.3c', fill=ACCENT, pen=f'0.4p,{INK}')
        receivers_ring(k, cx, cy, 0.95)
        c.write(cx, 9.5, 'with cracks' if cracked else 'without cracks', 7, 'MC')
    c.write(x + 2.42, 10.75, MINUS, 14, 'MC')
    notes(c, x, 9.1, ('each method and each grid: two runs with', 'the same source and receivers'), **small)
    # (c) 格子の細かさ
    x = 12.9
    c.write(x, top, '(c) Three grids', 8.5)
    side = 1.22
    for col, cells in enumerate((8, 12, 16)):
        grid_patch(c, x + col * (side + 0.1), 10.45, side, cells)
        c.write(x + col * (side + 0.1) + side / 2, 10.23, f'{cells}', 7, 'MC')
    notes(c, x, 9.85, ('cells per crack radius (to scale; a', 'plane through one crack; red line =', 'crack, length 2 a); dark = cells the',
                       'crack face passes through'), **small)
    # (d) 比べる量
    mid = 8.05
    k.line([0.3, 16.7], [mid + 0.4, mid + 0.4], f'0.4p,{GREY}')
    c.write(0.3, mid, '(d) What is compared', 8.5)
    notes(c, 0.5, mid - 0.45, ('mismatch of the scattered waves  =  rms of (finite differences ' + MINUS + ' boundary integral) / rms of boundary integral,',
                               '     over all 48 receivers, 3 components and all times',
                               'energy of the scattered waves and level of the coda (mean envelope at times 20 to 32): finite differences / boundary integral'), step=0.34)
    # (e) 追加の試算
    low = 6.15
    k.line([0.3, 16.7], [low + 0.4, low + 0.4], f'0.4p,{GREY}')
    c.write(0.3, low, '(e) Side calculations', 8.5)
    head, cy, text = 5.65, 4.15, 2.45
    # 差分法のクラックの半径を変える（クラックの一部を，面の正面から見た図）
    c.write(0.3, head, 'Smaller cracks on the grid', 7.5, bold=True)
    ox, reach, spread = 0.55, 3.0, np.radians(24)
    arc = np.linspace(-spread, spread, 61)
    fig.plot(x=np.r_[ox, ox + reach * np.cos(arc)], y=np.r_[cy, cy + reach * np.sin(arc)], fill=DISC_FILL, **page)
    for sign in (-1, 1):
        k.line([ox, ox + reach * np.cos(spread)], [cy, cy + sign * reach * np.sin(spread)], f'0.4p,{GREY}')
    for scale, pen in ((1.0, f'0.9p,{DARK}'), (0.97, f'0.6p,{DARK},3_1.5:0'), (0.94, f'0.6p,{DARK},1_1.5:0')):
        k.line(ox + scale * reach * np.cos(arc), cy + scale * reach * np.sin(arc), pen)
    k.line([ox, ox + reach], [cy, cy], f'0.6p,{INK}')
    c.write(ox + 1.5, cy + 0.17, 'a', 7.5, 'MC')
    notes(c, 0.3, 3.15, ('part of one crack,', 'seen face on'), step=0.3, size=7, colour=GREY)
    notes(c, 0.3, text, ('crack radius on the grid: 1.00 a', '(solid), 0.97 a (dashed), 0.94 a', '(dotted); 8 cells per radius, dry.',
                         'How much does the coda follow the', 'scattering strength of one crack?'), **small)
    # クラック 3 枚
    c.write(4.7, head, 'A small cluster', 7.5, bold=True)
    cx = 6.3
    k.circle(cx, cy, 1.3, pen=f'0.5p,{GREY},1_1.5:0')
    k.circle(cx, cy, 1.3 * 1.8 / 3.5, pen=f'0.5p,{GREY},3_2:0')
    for dx, dy, w, hgt, tilt in ((-0.38, 0.3, 0.74, 0.3, 35), (0.42, 0.2, 0.74, 0.4, -30), (0.0, -0.45, 0.74, 0.16, 5)):
        disc(k, cx + dx, cy + dy, w, hgt, tilt)
    k.mark(cx, cy, 'a0.3c', fill=ACCENT, pen=f'0.4p,{INK}')
    receivers_ring(k, cx, cy, 1.3)
    notes(c, 4.7, text, ('3 cracks, centres within 1.8 a', '(dashed); receivers at 3.5 a;', 'grids of 6, 8, 12 and 16 cells', 'per radius: does the mismatch',
                         'keep falling on finer grids?'), **small)
    # 相互作用を入れない解と入れた解
    c.write(9.0, head, 'Interaction between cracks off and on', 7.5, bold=True)
    words = (('off: each crack meets only', 'the wave from the source;', 'the scattered waves are added'),
             ('on: each crack also meets', 'the waves from the others', '(the solution used elsewhere)'))
    for col, on in enumerate((False, True)):
        cx = 10.5 + col * 3.9
        spots = np.array([[-0.75, 0.55], [0.35, 0.75], [0.1, -0.55]]) + [cx, cy]
        src, rec = np.array([cx - 1.25, cy - 0.75]), np.array([cx + 1.35, cy - 0.1])
        for px, py in spots:
            k.line([src[0], px], [src[1], py], f'0.5p,{GREY}')
            k.line([px, rec[0]], [py, rec[1]], f'0.7p,{ACCENT}')
        for (px, py), (w, hgt, tilt) in zip(spots, ((0.62, 0.26, 30), (0.62, 0.42, -25), (0.62, 0.14, 80))):
            disc(k, px, py, w, hgt, tilt)
        if on:
            for i, j in ((0, 1), (1, 2), (0, 2)):
                way = (spots[j] - spots[i]) / np.linalg.norm(spots[j] - spots[i])
                a, b = spots[i] + 0.3 * way, spots[j] - 0.3 * way
                k.arrow(a[0], a[1], b[0], b[1], pen=f'0.9p,{INK}', both=True)
        k.mark(src[0], src[1], 'a0.3c', fill=ACCENT, pen=f'0.4p,{INK}')
        k.mark(rec[0], rec[1], 'i0.2c', fill=INK, pen='0.3p,white')
        notes(c, 9.0 + col * 3.9, text, words[col], **small)
    notes(c, 9.0, text - 3 * 0.31 - 0.1, ('both solved by the boundary integral method;', 'compared in the coda and with finite differences'), **small)
    c.key(0.3, 0.62, 'source (point force)', style='a0.3c', fill=ACCENT, pen=f'0.4p,{INK}', length=0.3, size=7.5)
    c.key(3.9, 0.62, 'receivers', style='i0.2c', fill=INK, length=0.3, size=7.5)
    c.key(6.0, 0.62, 'wave from the source', pen=f'0.5p,{GREY}', length=0.6, size=7.5)
    c.key(9.9, 0.62, 'scattered wave', pen=f'0.7p,{ACCENT}', length=0.6, size=7.5)
    c.key(12.9, 0.62, 'wave between cracks', pen=f'0.9p,{INK}', length=0.6, size=7.5)
    c.write(0.3, 0.22, 'Sketches: cracks are discs of radius a seen at an angle; numbers and positions are not those of the calculation.  Only (c) is to scale.', 7.5)
    save(c, 'threed_compare')


def threed_media():
    """3 次元のランダム媒質の作り方（5 節）．(a) 自己相関の形，(b) ゆらぎを与える範囲と，震源を通る線の上のゆらぎ，(c)(d) 強さの選び方．

    (b) のゆらぎと (c)(d) の点は，保存済みの計算（validation/results/disc_cluster）から読む．新しい波の計算はしない．
    """
    from validation import disc_cluster as dc
    cells = dc.SIZES[0]
    when = dc.sampled()
    plain, direct = dc.grid_tones(cells, 'none'), dc.exact_shaped('none', cells)
    top, whole = dc.envelope(direct, when).max(), dc.band_energy(direct)
    trial = {medium: np.array([[dc.coda(found) / top, dc.band_energy(found - plain) / whole]
                               for found in (dc.grid_tones(cells, medium, value) for value in dc.TRIAL)]) for medium in dc.MEDIA}
    dry = dc.exact_shaped('dry', cells)
    aim = (dc.coda(dry) / top, dc.band_energy(dry - direct) / whole)
    match = {medium: [float(np.exp(np.interp(np.log(aim[j]), np.log(trial[medium][:, j]), np.log(dc.TRIAL)))) for j in (0, 1)] for medium in dc.MEDIA}
    print('  コーダをそろえる標準偏差', {m: round(v[0], 3) for m, v in match.items()}, ' 散乱波のエネルギーをそろえる標準偏差', {m: round(v[1], 3) for m, v in match.items()})
    c = Canvas(17.0, 12.9)
    fig = c.fig
    small = dict(step=0.31, size=7)
    c.write(0.3, 12.52, 'Random media without cracks (finite differences): how they are made', 9, bold=True)
    # (a) 自己相関の形
    c.write(0.3, 11.85, '(a) Shape of the autocorrelation of @~x@~', 8.5)
    c.move(1.75, 8.25)
    view = dict(region=[0, 4, 0, 1.05], projection='X4.3c/3.0c')
    fig.basemap(frame=['WSrt', 'xa1f0.5+lDistance r / a', 'ya0.5f0.1+lCorrelation'], **view)
    r = np.linspace(0, 4, 201)
    fig.plot(x=r, y=np.exp(-r), pen=f'1.4p,{MEDIA_COLOUR["exponential"]}', **view)
    fig.plot(x=r, y=np.exp(-r ** 2), pen=f'1.4p,{MEDIA_COLOUR["gaussian"]}', **view)
    for x0, y0, lines in ((1.15, 0.86, ('Gaussian type,', 'exp(' + MINUS + 'r@+2@+ / a@+2@+)')), (2.0, 0.5, ('exponential type,', 'exp(' + MINUS + 'r / a)'))):
        for row, line in enumerate(lines):
            fig.text(x=x0, y=y0 - 0.125 * row, text=line, font=f'7.5p,{FONT},{INK}', justify='ML', **view)
    fig.plot(x=[1.1, 0.72], y=[0.8, 0.62], pen=f'0.4p,{GREY}', **view)
    fig.plot(x=[1.95, 1.6], y=[0.44, 0.23], pen=f'0.4p,{GREY}', **view)
    # (b) ゆらぎを与える範囲（重み）と，震源を通る線の上のゆらぎ
    left, width = 7.7, 8.9
    edge = dc.HALF
    c.write(6.75, 11.85, '(b) Where the fluctuation is applied, and @~x@~ of the two media on one line', 8.5)
    c.write(left, 11.5, 'weight: 0 within 0.5 a of the source, 1 from 1 a to 4.5 a, 0 beyond 5.5 a', 7)
    x = np.linspace(-edge, edge, 1401)
    rise = lambda q, start, end: np.sin(np.pi / 2 * np.clip((np.abs(q) - start) / (end - start), 0, 1)) ** 2
    c.move(left, 10.45)
    view = dict(region=[-edge, edge, 0, 1.15], projection=f'X{width}c/0.85c')
    fig.basemap(frame=['Wsrt', 'xa2f1', 'ya1f0.5+lWeight'], **view)
    fig.plot(x=x, y=rise(x, *dc.HOLE) * (1 - rise(x, *dc.COVER)), pen=f'1.2p,{INK}', **view)
    c.move(left, 8.25)
    view = dict(region=[-edge, edge, -0.75, 0.75], projection=f'X{width}c/2.05c')
    fig.basemap(frame=['WSrt', 'xa2f1+lPosition on the x axis through the source (a)', 'ya0.5f0.25+l@~x@~'], **view)
    fig.plot(x=[-edge, edge], y=[0, 0], pen=f'0.4p,{GREY}', **view)
    origin = dc.grid_of(cells)['origin']
    for medium in dc.MEDIA:
        field = dc.fluctuation(medium, cells)
        along = (np.arange(field.shape[0]) - origin + 0.5) / cells
        keep = np.abs(along) <= edge
        fig.plot(x=along[keep], y=field[keep, origin, origin], pen=f'1p,{MEDIA_COLOUR[medium]}', **view)
    fig.plot(x=[0], y=[0], style='a0.3c', fill=ACCENT, pen=f'0.4p,{INK}', **view)
    fig.plot(x=[-dc.DISTANCE, dc.DISTANCE], y=[-0.75, -0.75], style='i0.22c', fill=INK, pen='0.3p,white', no_clip=True, **view)
    c.key(left, 7.0, 'source', style='a0.3c', fill=ACCENT, pen=f'0.4p,{INK}', length=0.3, size=7.5)
    c.key(left + 2.0, 7.0, 'distance of the receivers (6.5 a)', style='i0.22c', fill=INK, length=0.3, size=7.5)
    notes(c, 0.3, 6.5, ('P and S speeds ' + TIMES + ' exp(@~x@~), density ' + TIMES + ' exp(0.8 @~x@~).  @~x@~: random field with mean 0 and correlation distance a, limited smoothly at 2.5 standard',
                        'deviations; wavelengths below 0.4 a to 0.6 a removed.  One random seed for each type; the same field on every grid.'), step=0.31, size=7.5)
    # (c)(d) 強さの選び方：コーダの大きさをそろえる．散乱波のエネルギーをそろえる選び方は取らなかった
    marks = {'exponential': 'c0.2c', 'gaussian': 's0.2c'}
    for j, (x0, title, label, low, high, shown) in enumerate((
            (1.75, '(c) Chosen: equal coda level', 'Coda level', 5e-5, 2e-2, (1e-4, 1e-3, 1e-2)),
            (8.15, '(d) Not chosen: equal scattered energy', 'Scattered energy', 0.2, 2.5, (0.2, 0.5, 1, 2)))):
        c.write(x0 - 1.45, 5.55, title, 8.5)
        c.move(x0, 2.15)
        view = dict(region=[0.08, 0.4, low, high], projection='X4.3cl/3.0cl')
        fig.basemap(frame=['WSrt', f'x{sf.ticks((0.1, 0.2, 0.3, 0.4), (0.15, 0.25, 0.35))}+lStandard deviation of @~x@~',
                           f'y{sf.ticks(shown)}+l{label}'], **view)
        fig.plot(x=[0.08, 0.4], y=[aim[j], aim[j]], pen=f'1.2p,{MEDIA_COLOUR["dry"]}', **view)
        for medium in dc.MEDIA:
            colour = MEDIA_COLOUR[medium]
            fig.plot(x=[match[medium][j]] * 2, y=[low, aim[j]], pen=f'0.6p,{colour},3_1.5:0', **view)
            fig.plot(x=dc.TRIAL, y=trial[medium][:, j], pen=f'0.9p,{colour}', **view)
            fig.plot(x=dc.TRIAL, y=trial[medium][:, j], style=marks[medium], fill=colour, pen='0.4p,white', **view)
        fig.text(x=0.085, y=aim[j] * (1.4 if j == 0 else 1.13), text='dry cracks', font=f'7.5p,{FONT},{INK}', justify='ML', **view)
    c.write(1.75, 0.95, f'equal coda: {match["exponential"][0]:.2f} (exponential), {match["gaussian"][0]:.2f} (Gaussian)', 7.5)
    c.write(8.15, 0.95, f'equal energy: about {np.mean([match[m][1] for m in dc.MEDIA]):.2f} for both', 7.5)
    c.key(1.75, 0.5, 'exponential type', style='c0.2c', fill=MEDIA_COLOUR['exponential'], length=0.3, size=7.5)
    c.key(4.8, 0.5, 'Gaussian type', style='s0.2c', fill=MEDIA_COLOUR['gaussian'], length=0.3, size=7.5)
    c.key(8.15, 0.5, 'dry crack cluster (boundary integral method)', pen=f'1.2p,{MEDIA_COLOUR["dry"]}', length=0.6, size=7.5)
    notes(c, 13.35, 5.0, ('coda level: mean envelope at', 'times 20 to 32; peak of the', 'wave without scatterers = 1', '',
                          'scattered energy: energy of', '(run with the medium ' + MINUS + ' run', 'without); energy of the wave', 'without scatterers = 1', '',
                          'trial runs at 0.1, 0.2, 0.3 on', 'the coarsest grid (8 cells per', 'radius); dashed: interpolated', 'strength'), **small)
    save(c, 'threed_media')


def threed_checks():
    """3 次元の境界積分法を確かめた計算の条件（6 節）．"""
    c = Canvas(17.0, 7.0)
    k = Sketch(c, 8)
    c.write(0.3, 6.62, 'Checks of the boundary integral method: what was computed in each', 9, bold=True)
    width, y0 = 4.1, 3.15
    titles = ('(a) One crack: exact solution', '(b) Reciprocity', '(c) Energy balance', '(d) More terms and points')
    words = (('one crack at any position and', 'direction; three fillings;', 'compared with the exact', 'solution of a single disc'),
             ('5 cracks, with near and far', 'pairs; the record must stay', 'the same when source and', 'receiver change places'),
             ('work done by the source wave', 'on the crack faces = energy', 'carried away by the scattered', 'waves (no absorption);',
              '5 cracks, and the 40 cracks', 'at ka = 1, 2, 4'),
             ('order of the expansion and', 'number of integration points', 'raised; scattered waves at the', 'receivers compared;',
              'the 40 cracks at ka = 1, 2, 4'))
    five = ((-0.95, 0.35, 0.6, 0.26, 30), (-0.5, 0.0, 0.6, 0.4, -35), (0.75, 0.55, 0.6, 0.16, 75), (0.6, -0.5, 0.6, 0.34, 10), (-0.3, -0.75, 0.6, 0.12, -10))
    for col in range(4):
        x0 = 0.3 + col * (width + 0.07)
        cx, cy = x0 + 1.75, y0 + 1.1
        c.write(x0, y0 + 2.75, titles[col], 7.5, bold=True)
        notes(c, x0, y0 - 0.45, words[col], step=0.31, size=7)
        if col == 0:
            k.line([cx - 1.2, cx + 0.3], [cy - 0.6, cy + 0.15], f'0.5p,{GREY}')
            k.line([cx + 0.3, cx + 1.3], [cy + 0.15, cy - 0.7], f'0.7p,{ACCENT}')
            disc(k, cx + 0.3, cy + 0.15, 1.1, 0.5, 35)
            k.mark(cx - 1.2, cy - 0.6, 'a0.3c', fill=ACCENT, pen=f'0.4p,{INK}')
            k.mark(cx + 1.3, cy - 0.7, 'i0.2c', fill=INK, pen='0.3p,white')
        elif col == 1:
            for dx, dy, w, hgt, tilt in five:
                disc(k, cx + dx, cy + dy, w, hgt, tilt)
            a, b = np.array([cx - 1.45, cy - 0.55]), np.array([cx + 1.45, cy + 0.05])
            k.mark(a[0], a[1], 'a0.3c', fill=ACCENT, pen=f'0.4p,{INK}')
            k.mark(b[0], b[1], 'i0.2c', fill=INK, pen='0.3p,white')
            k.arrow(cx - 1.3, cy - 1.12, cx + 0.75, cy - 1.12, pen=f'0.8p,{INK}', both=True)
            c.write(cx + 0.9, cy - 1.12, 'swap', 7, 'ML')
        elif col == 2:
            src = np.array([cx - 1.45, cy - 0.55])
            for dx, dy, w, hgt, tilt in five:
                k.line([src[0], cx + dx], [src[1], cy + dy], f'0.5p,{GREY}')
            for dx, dy, w, hgt, tilt in five:
                disc(k, cx + dx, cy + dy, w, hgt, tilt)
            k.mark(src[0], src[1], 'a0.3c', fill=ACCENT, pen=f'0.4p,{INK}')
            k.circle(cx + 0.1, cy, 1.2, pen=f'0.5p,{GREY},3_2:0')
            for angle in (15, 70, 125, 255, 310):
                q = np.radians(angle)
                k.arrow(cx + 0.1 + 1.0 * np.cos(q), cy + 1.0 * np.sin(q), cx + 0.1 + 1.45 * np.cos(q), cy + 1.45 * np.sin(q), pen=f'0.8p,{ACCENT}')
        else:
            disc(k, cx - 0.75, cy + 0.1, 1.2, 0.55, 20)
            disc(k, cx + 0.8, cy + 0.1, 1.2, 0.55, 20)
            rng = np.random.default_rng(2)
            for centre, count in ((cx - 0.75, 7), (cx + 0.8, 19)):
                spots = []
                while len(spots) < count:
                    q = rng.uniform(-1, 1, 2)
                    if np.hypot(*q) < 0.9 and all(np.hypot(*(q - o)) > (0.5 if count < 10 else 0.3) for o in spots):
                        spots.append(q)
                spots = np.array(spots)
                turn = np.radians(20)
                px = centre + 0.55 * spots[:, 0] * np.cos(turn) - 0.25 * spots[:, 1] * np.sin(turn)
                py = cy + 0.1 + 0.55 * spots[:, 0] * np.sin(turn) + 0.25 * spots[:, 1] * np.cos(turn)
                k.mark(px, py, 'c0.09c', fill='white', pen=f'0.4p,{INK}')
            k.arrow(cx - 0.1, cy + 0.1, cx + 0.16, cy + 0.1, pen=f'0.8p,{INK}')
            c.write(cx - 0.75, cy - 0.62, 'as computed', 7, 'MC')
            c.write(cx + 0.8, cy - 0.62, 'finer', 7, 'MC')
    c.key(0.3, 0.62, 'source', style='a0.3c', fill=ACCENT, pen=f'0.4p,{INK}', length=0.3, size=7.5)
    c.key(2.0, 0.62, 'receiver', style='i0.2c', fill=INK, length=0.3, size=7.5)
    c.key(4.0, 0.62, 'wave from the source', pen=f'0.5p,{GREY}', length=0.6, size=7.5)
    c.key(7.9, 0.62, 'scattered wave', pen=f'0.7p,{ACCENT}', length=0.6, size=7.5)
    c.key(10.9, 0.62, 'unknowns on a crack face', style='c0.09c', fill='white', pen=f'0.4p,{INK}', length=0.3, size=7.5)
    c.write(0.3, 0.22, 'Sketches, not to scale; the cracks are discs seen at an angle.  The comparison with finite differences has its own figure.', 7.5)
    save(c, 'threed_checks')


# ---- 2 次元の比較のページ ---------------------------------------------------------------------------------------------

ENVELOPES = ROOT / 'validation' / 'results' / 'envelopes'      # 保存してある配置と波形（Git の管理の外）
RIM = '#c9c7c0'                                                # 差分法の吸収境界


def layout_disc(c, x0, y0, radius, seed, pen=f'0.35p,{DARK}'):
    """計算に使った配置（クラック約 500 本，半径 40a）を，中心 (x0, y0)，紙の上の半径 radius の円に縮尺どおりに描く．"""
    d = np.load(ENVELOPES / f'dry_{seed}.npz')
    xs, zs = sticks(d['crack_x'], d['crack_z'], d['crack_angle'], d['crack_half_length'])
    unit = radius / 40.0
    turn = np.linspace(0, 2 * np.pi, 181)
    c.fig.plot(x=x0 + unit * xs, y=y0 + unit * zs, pen=pen, **c.page())
    c.fig.plot(x=x0 + radius * np.cos(turn), y=y0 + radius * np.sin(turn), pen=f'0.5p,{GREY},3_2:0', **c.page())


def grid_region(c, k, x0, y0, side, rings=True, disc=None):
    """差分法の計算範囲（1 辺 88a の正方形，外側 2a が吸収境界）を，左下 (x0, y0)，紙の上の 1 辺 side で縮尺どおりに描く．"""
    unit = side / 88.0
    edge = 2.0 * unit
    k.box(x0, y0, x0 + side, y0 + side, fill=RIM, pen=f'0.5p,{INK}')
    k.box(x0 + edge, y0 + edge, x0 + side - edge, y0 + side - edge, fill='white', pen=None)
    cx, cy = x0 + side / 2, y0 + side / 2
    if disc:
        k.circle(cx, cy, 40.0 * unit, fill=disc, pen=f'0.5p,{GREY},3_2:0')
    if rings:
        for radius in (6.0, 12.0, 18.0, 24.0):
            k.circle(cx, cy, radius * unit, pen=f'0.4p,{INK},1_1.5:0')
    k.mark(cx, cy, 'a0.24c', fill=ACCENT, pen=f'0.3p,{INK}')


def twod_checks():
    """2 次元の計算を確かめた計算の条件（4.1 節と 8 節）．(a)(b)(d)(g) は縮尺どおり，ほかは模式図．"""
    c = Canvas(17.0, 11.5)
    k = Sketch(c, 21)
    fig, page = c.fig, c.page()
    small = dict(step=0.31, size=7)
    c.write(0.3, 11.12, 'Checks of the two-dimensional calculations: what was computed in each', 9, bold=True)
    width = 4.17
    titles = ('(a) Finite differences alone', '(b) Energy balance, layout 1', '(c) More terms on each crack', '(d) Spread between layouts',
              '(e) Conditions on the faces', '(f) Reciprocity, energy balance', '(g) Two cracks, static exact', '(h) Aligned cracks, published')
    words = (('uniform medium: waveforms against', 'the analytic solution, out to 24 a', '(the boundary integral method uses', 'it as the incident wave); grid 0.1 a,',
              'and 0.125 a for the random media'),
             ('plane wave on the 500 cracks of', 'layout 1: energy of the outgoing', 'scattered waves / energy lost from', 'the incident wave = 1; ka = 1.05,',
              '2.09, 4.25; three fillings'),
             ('opening and slip of each crack are', 'sums of functions that close at the', 'tips; two more terms each: scattered', 'waves at the receivers against the',
              'saved ones (layout 1; three ka)'),
             ('six layouts of about 500 cracks,', 'same density, new random numbers:', 'one layout / mean of the six, for', 'the envelope and the coda'),
             ('small layout (25 cracks): stress on', 'the faces from the wavefield beside', 'them; gas: normal stress = spring ' + TIMES, 'opening; very soft spring = dry,',
              'very stiff = liquid-filled solution'),
             ('small layouts: source and receiver', 'swapped, the record must stay the', 'same; scattered energy = energy', 'lost from the incident wave, for',
              'the three fillings'),
             ('two cracks on one line, lengths 2 : 1,', 'gap = 1/10 of the shorter half-', 'length: opening summed along each', 'face against the exact static',
              'solution (interaction included)'),
             ('aligned dry cracks, density 0.1:', 'attenuation of the mean wave,', 'incidence normal or parallel to the', 'cracks, against published finite',
              'differences (Suzuki et al. 2013)'))
    for n in range(8):
        row, col = divmod(n, 4)
        x0 = 0.3 + col * width
        head, cy, text = (10.45, 9.0, 7.5) if row == 0 else (5.35, 3.9, 2.4)
        cx = x0 + 2.0
        c.write(x0, head, titles[n], 7.5, bold=True)
        notes(c, x0, text, words[n], **small)
        if n == 0:                      # 差分法の計算範囲（縮尺どおり）
            grid_region(c, k, x0 + 0.05, cy - 1.1, 2.2)
            notes(c, x0 + 2.4, cy + 0.85, ('side 88 a', 'grey: absorbing', 'boundary', 'rings: receivers', 'at 6 to 24 a'), step=0.3, size=7, colour=GREY)
        elif n == 1:                    # 配置 1 に平面波を入れる（縮尺どおり）
            layout_disc(c, cx + 0.25, cy, 0.9, 1)
            for dy in (-0.5, 0.0, 0.5):
                k.arrow(x0 + 0.05, cy + dy, x0 + 1.0, cy + dy, pen=f'0.8p,{INK}')
            for dx in (0.25, 0.45):
                k.line([x0 + dx, x0 + dx], [cy - 0.8, cy + 0.8], f'0.4p,{GREY}')
            for angle in (0, 35, 75, 285, 325):
                q = np.radians(angle)
                k.arrow(cx + 0.25 + 0.97 * np.cos(q), cy + 0.97 * np.sin(q), cx + 0.25 + 1.27 * np.cos(q), cy + 1.27 * np.sin(q), pen=f'0.8p,{ACCENT}')
        elif n == 2:                    # 面のずれの展開の項を増やす（模式図）
            half = 1.5
            sgrid = np.linspace(-1, 1, 201)
            root = np.sqrt(1 - sgrid ** 2)
            shapes = (root, root * 2 * sgrid, root * (4 * sgrid ** 2 - 1), root * (8 * sgrid ** 3 - 4 * sgrid), root * (16 * sgrid ** 4 - 12 * sgrid ** 2 + 1))
            for order, shape in enumerate(shapes):
                pen = f'0.7p,{DARK}' if order < 3 else f'0.7p,{ACCENT},3_1.5:0'
                k.line(cx + half * sgrid, cy - 0.1 + 0.45 * shape / np.abs(shape).max(), pen)
            k.line([cx - half, cx + half], [cy - 0.1, cy - 0.1], f'1.6p,{INK}')
            c.write(x0, cy + 0.95, 'solid: in use', 7, colour=GREY)
            c.write(x0 + width - 0.3, cy + 0.95, 'dashed: two more', 7, 'MR', colour=GREY)
            c.write(cx, cy - 0.95, 'one crack (schematic)', 7, 'MC', colour=GREY)
        elif n == 3:                    # 6 通りの配置（縮尺どおり）
            for seed in range(1, 7):
                i, j = (seed - 1) % 3, (seed - 1) // 3
                layout_disc(c, x0 + 0.62 + 1.3 * i, cy + 0.56 - 1.12 * j, 0.5, seed, pen=f'0.3p,{DARK}')
        elif n == 4:                    # 面の条件：ばね（ガス）と，その両極限（模式図）
            lens(k, x0 + 0.7, cy + 0.2, 1.1, 0.3, fill=DRY_PALE)
            lens(k, cx + 0.05, cy + 0.2, 1.25, 0.4, fill=GAS_PALE)
            spring(k, cx + 0.05, cy + 0.02, cy + 0.38, width=0.07, turns=3)
            k.line([x0 + 2.95, x0 + 4.0], [cy + 0.2, cy + 0.2], f'3p,{LIQUID_PALE}')
            k.line([x0 + 2.95, x0 + 4.0], [cy + 0.2, cy + 0.2], f'1p,{DARK}')
            k.arrow(cx - 0.62, cy + 0.2, cx - 0.82, cy + 0.2, pen=f'0.7p,{INK}')
            k.arrow(cx + 0.72, cy + 0.2, cx + 0.92, cy + 0.2, pen=f'0.7p,{INK}')
            for x, label in ((x0 + 0.7, 'dry'), (cx + 0.05, 'gas (spring)'), (x0 + 3.47, 'liquid-filled')):
                c.write(x, cy - 0.3, label, 7, 'MC')
            c.write(cx - 0.72, cy + 0.62, 'softer', 7, 'MC', colour=GREY)
            c.write(cx + 0.82, cy + 0.62, 'stiffer', 7, 'MC', colour=GREY)
            c.write(cx, cy - 0.75, 'one crack, opening exaggerated', 7, 'MC', colour=GREY)
        elif n == 5:                    # 震源と観測点の入れ替え（模式図）
            low, high = np.array([x0 + 0.9, cy - 0.55]), np.array([x0 + 3.2, cy + 1.0])
            k.draw(k.place(7, 0.26, low, high, gap=0.08), f'1p,{DARK}')
            k.mark(x0 + 0.45, cy - 0.3, 'a0.3c', fill=ACCENT, pen=f'0.4p,{INK}')
            k.mark(x0 + 3.65, cy + 0.35, 'i0.2c', fill=INK, pen='0.3p,white')
            k.arrow(x0 + 0.6, cy - 0.95, x0 + 2.9, cy - 0.95, pen=f'0.8p,{INK}', both=True)
            c.write(x0 + 3.05, cy - 0.95, 'swap', 7, 'ML')
        elif n == 6:                    # 一直線に並ぶ 2 本（縮尺どおり．長さ 2 と 1，隙間 0.05）
            unit, left = 0.95, x0 + 0.55
            for first, last in ((-2.0, 0.0), (0.05, 1.05)):
                along = np.linspace(first, last, 81)
                bulge = 0.28 * np.sqrt(np.clip((along - first) * (last - along), 0, None)) / ((last - first) / 2)
                fig.plot(x=np.r_[left + unit * (along + 2), left + unit * (along[::-1] + 2)], y=np.r_[cy + 0.1 + bulge, cy + 0.1 - bulge[::-1]], fill=DRY_PALE, **page)
                k.line([left + unit * (first + 2), left + unit * (last + 2)], [cy + 0.1, cy + 0.1], f'1.4p,{DARK}')
            gap = left + unit * 2.025
            k.line([gap, gap + 0.25], [cy + 0.22, cy + 0.75], f'0.4p,{GREY}')
            c.write(gap + 0.3, cy + 0.85, 'gap 0.05', 7, 'ML')
            c.write(left + unit * 1.0, cy - 0.45, 'length 2', 7, 'MC')
            c.write(left + unit * 2.55, cy - 0.45, 'length 1', 7, 'MC')
            c.write(cx, cy - 0.9, 'to scale; opening schematic', 7, 'MC', colour=GREY)
        else:                           # 向きの揃ったクラック（模式図）
            rng = np.random.default_rng(4)
            spots = []
            while len(spots) < 13:
                q = rng.uniform([x0 + 1.25, cy - 0.75], [x0 + 3.75, cy + 0.95])
                if all(abs(q[1] - o[1]) > 0.16 or abs(q[0] - o[0]) > 0.75 for o in spots):
                    spots.append(q)
            spots = np.array(spots)
            xs, ys = sticks(spots[:, 0], spots[:, 1], np.zeros(len(spots)), np.full(len(spots), 0.3))
            k.line(xs, ys, f'1p,{DARK}')
            k.arrow(x0 + 0.1, cy + 0.1, x0 + 0.95, cy + 0.1, pen=f'0.8p,{INK}')
            k.arrow(x0 + 2.5, cy - 1.25, x0 + 2.5, cy - 0.85, pen=f'0.8p,{INK}')
    k.line([0.3, 16.7], [6.0, 6.0], f'0.4p,{GREY}')
    c.key(0.3, 0.62, 'source', style='a0.3c', fill=ACCENT, pen=f'0.4p,{INK}', length=0.3, size=7.5)
    c.key(2.0, 0.62, 'receiver', style='i0.2c', fill=INK, length=0.3, size=7.5)
    c.key(4.0, 0.62, 'crack', pen=f'1p,{DARK}', length=0.5, size=7.5)
    c.key(6.0, 0.62, 'incident wave', pen=f'0.8p,{INK}', length=0.6, size=7.5)
    c.key(9.0, 0.62, 'scattered wave', pen=f'0.8p,{ACCENT}', length=0.6, size=7.5)
    c.write(0.3, 0.22, '(a), (b), (d) and the cracks of (g) are to scale (layouts and region as computed); the others are sketches.', 7.5)
    save(c, 'twod_checks')


def twod_media():
    """2 次元のランダム媒質の作り方（5 節）．(a) 自己相関の形，(b) ゆらぎを与える範囲の重み，(c) 計算に使った媒質のゆらぎ，(d) 差分法の計算範囲．

    (c) のゆらぎは，計算と同じ乱数（配置 1）で作り直す．新しい波の計算はしない．
    """
    from validation import finite_difference as fd
    from validation import random_medium as rm
    c = Canvas(17.0, 12.6)
    k = Sketch(c, 5)
    fig = c.fig
    c.write(0.3, 12.22, 'Random media without cracks (finite differences): how they are made', 9, bold=True)
    # (a) 自己相関の形
    c.write(0.3, 11.55, '(a) Shape of the autocorrelation of @~x@~', 8.5)
    c.move(1.75, 8.0)
    view = dict(region=[0, 4, 0, 1.05], projection='X4.3c/3.0c')
    fig.basemap(frame=['WSrt', 'xa1f0.5+lDistance r / a', 'ya0.5f0.1+lCorrelation'], **view)
    r = np.linspace(0, 4, 201)
    fig.plot(x=r, y=np.exp(-r), pen=f'1.4p,{MEDIA_COLOUR["exponential"]}', **view)
    fig.plot(x=r, y=np.exp(-r ** 2), pen=f'1.4p,{MEDIA_COLOUR["gaussian"]}', **view)
    for x0, y0, lines in ((1.15, 0.86, ('Gaussian type,', 'exp(' + MINUS + 'r@+2@+ / a@+2@+)')), (2.0, 0.5, ('exponential type,', 'exp(' + MINUS + 'r / a)'))):
        for row, line in enumerate(lines):
            fig.text(x=x0, y=y0 - 0.125 * row, text=line, font=f'7.5p,{FONT},{INK}', justify='ML', **view)
    fig.plot(x=[1.1, 0.72], y=[0.8, 0.62], pen=f'0.4p,{GREY}', **view)
    fig.plot(x=[1.95, 1.6], y=[0.44, 0.23], pen=f'0.4p,{GREY}', **view)
    # (b) ゆらぎを与える範囲の重み（軸を途中で切って，震源のまわりと領域の端だけを描く）
    c.write(6.9, 11.55, '(b) Where the fluctuation is applied: weight against distance', 8.5)
    rise = lambda q, start, end: np.sin(np.pi / 2 * np.clip((q - start) / (end - start), 0, 1)) ** 2
    for x0, (first, last), frame in ((8.0, (0.0, 4.0), 'WSrt'), (11.2, (38.0, 42.0), 'wSrt')):
        c.move(x0, 9.9)
        view = dict(region=[first, last, 0, 1.15], projection='X2.8c/1.1c')
        fig.basemap(frame=[frame, 'xa1f0.5', 'ya1f0.5+lWeight' if frame[0] == 'W' else 'ya1f0.5'], **view)
        q = np.linspace(first, last, 401)
        fig.plot(x=q, y=rise(q, *rm.CLEAR) * (1 - rise(q, *rm.EDGE)), pen=f'1.2p,{INK}', **view)
    for dx in (-0.06, 0.06):
        k.line([11.0 + dx - 0.07, 11.0 + dx + 0.07], [9.75, 10.05], f'0.6p,{INK}')
    c.write(11.0, 9.1, 'Distance from the source (a)', 9, 'MC')
    notes(c, 14.25, 11.0, ('none within a, full', 'from 2 a to 39.5 a,', 'none beyond 40.5 a;', 'the crack groups fill', 'the same disc (centres', '1.5 a to 40 a)'), step=0.3, size=7)
    # (c) 計算に使った媒質（配置 1）の，震源を通る x 軸の上のゆらぎ
    c.write(6.9, 8.45, '(c) @~x@~ of the two computed media along the x axis (random numbers 1)', 8.5)
    reach = 14.0
    c.move(8.0, 4.9)
    view = dict(region=[-reach, reach, -0.75, 0.75], projection='X8.6c/3.0c')
    fig.basemap(frame=['WSrt', 'xa4f2+lPosition (a)', 'ya0.5f0.25+l@~x@~'], **view)
    fig.plot(x=[-reach, reach], y=[0, 0], pen=f'0.4p,{GREY}', **view)
    n, origin, _ = rm.grid()
    x, z = fd.node_positions(n, rm.SPACING, origin, 'normal')
    row = int(np.argmin(np.abs(z)))
    keep = np.abs(x) <= reach
    for name in rm.RANDOM:
        fig.plot(x=x[keep], y=rm.fluctuation(name, 1, 'normal')[keep, row], pen=f'0.9p,{MEDIA_COLOUR[name]}', **view)
    fig.plot(x=[0], y=[0], style='a0.3c', fill=ACCENT, pen=f'0.4p,{INK}', **view)
    fig.plot(x=[-12, -6, 6, 12], y=[-0.75] * 4, style='i0.22c', fill=INK, pen='0.3p,white', no_clip=True, **view)
    c.key(8.0, 3.6, 'exponential type', pen=f'1.2p,{MEDIA_COLOUR["exponential"]}', length=0.6, size=7.5)
    c.key(11.2, 3.6, 'Gaussian type', pen=f'1.2p,{MEDIA_COLOUR["gaussian"]}', length=0.6, size=7.5)
    c.key(8.0, 3.2, 'source', style='a0.3c', fill=ACCENT, pen=f'0.4p,{INK}', length=0.3, size=7.5)
    c.key(11.2, 3.2, 'distances of the receivers (6 a, 12 a)', style='i0.22c', fill=INK, length=0.3, size=7.5)
    # (d) 差分法の計算範囲（縮尺どおり）
    c.write(0.3, 6.45, '(d) Region of the calculation (to scale)', 8.5)
    grid_region(c, k, 0.5, 2.3, 3.6, disc='#ecebe6')
    notes(c, 4.3, 5.7, ('square of side 88 a', 'grey rim: absorbing', 'boundary, 2 a thick', 'pale disc: fluctuation', '(radius 40 a)', 'rings: receivers at',
                        '6, 12, 18 and 24 a', 'star: source'), step=0.31, size=7)
    notes(c, 0.3, 1.75, ('P and S speeds ' + TIMES + ' exp(@~x@~), density ' + TIMES + ' exp(0.8 @~x@~).  @~x@~: random field with mean 0 and correlation distance a; wavelengths below 0.4 a to 0.6 a',
                         'removed; limited smoothly at 2.5 standard deviations.  Strength: standard deviation 0.22 for both types (set to 0.25; measured after',
                         'the limit).  It is the first value tried and was not matched to the crack groups.  Six sets of random numbers for each type.',
                         'Finite differences only: grid 0.1 a, and 0.125 a as a check.'), step=0.34, size=7.5)
    save(c, 'twod_media')


def twod_sources():
    """震源の 3 種類（6 節）．P 波と S 波の放射の向きによる違いと，出すエネルギーのうち P 波の割合，波形を示した観測点の方位．

    曲線は，遠方の解の，向きごとのエネルギーの平方根（P 波と S 波で同じ縮尺）．計算の結果ではなく，震源の定義から描く．
    """
    c = Canvas(17.0, 9.6)
    k = Sketch(c, 3)
    fig, page = c.fig, c.page()
    c.write(0.3, 9.22, 'Three kinds of source (lines perpendicular to the page): what each radiates', 9, bold=True)
    ratio = 3.0                                                          # (P 波の速度 ÷ S 波の速度) の 2 乗
    turn = np.radians(np.arange(0.0, 360.5, 0.5))
    kinds = (('(a) Explosion', 1.0, np.ones_like(turn), np.zeros_like(turn), ((230, 'radial, 230@.', (-0.2, -0.08), 'MR'),), ('crack groups', 'and random media')),
             ('(b) Single force', 1 / (1 + ratio), 2 * np.sin(turn) ** 2, 2 * np.cos(turn) ** 2, ((25, 'transverse, 25@.', (0.1, 0.3), 'ML'),), ('crack groups only', '(random media: no run)')),
             ('(c) Shear source (fault type)', 1 / (1 + ratio ** 2), 2 * np.cos(2 * turn) ** 2, 2 * np.sin(2 * turn) ** 2,
              ((85, 'A, 85@.', (0.0, 0.28), 'MC'), (130, 'B, 130@.', (-0.15, 0.3), 'MC')), ('crack groups', 'and random media')))
    scale, ring = 1.2, 2.0
    for col, (title, share, p_shape, s_shape, shown, runs) in enumerate(kinds):
        x0 = 0.3 + col * 5.55
        cx, cy = x0 + 2.95, 5.75
        c.write(x0, 8.55, title, 8.5)
        k.circle(cx, cy, ring, pen=f'0.4p,{GREY},1_1.5:0')
        for label, part, shape, pen, fill in (('P', share, p_shape, f'1.1p,{INK}', '#dcdad3'), ('S', 1 - share, s_shape, f'1.1p,{DARK},4_2:0', None)):
            radius = scale * np.sqrt(part * shape)
            if radius.max() > 0:
                fig.plot(x=cx + radius * np.cos(turn), y=cy + radius * np.sin(turn), pen=pen, fill=fill, **page)
        for azimuth, label, (dx, dy), justify in shown:
            q = np.radians(azimuth)
            k.mark(cx + ring * np.cos(q), cy + ring * np.sin(q), 'i0.24c', fill=ACCENT, pen=f'0.4p,{INK}')
            c.write(cx + ring * np.cos(q) + dx, cy + ring * np.sin(q) + dy, label, 7, justify)
        k.mark(cx, cy, 'c0.09c', fill=INK, pen=None)
        ix, iy = x0 + 0.5, 7.7                                           # 震源の力の向きを表す小さい図（左上）
        if col == 0:
            for angle in (0, 90, 180, 270):
                q = np.radians(angle)
                k.arrow(ix + 0.08 * np.cos(q), iy + 0.08 * np.sin(q), ix + 0.42 * np.cos(q), iy + 0.42 * np.sin(q), pen=f'1p,{ACCENT}')
            c.write(cx + 1.0, cy + 1.0, 'P', 8, 'MC')
        elif col == 1:
            k.arrow(ix, iy - 0.4, ix, iy + 0.42, pen=f'1.3p,{ACCENT}')
            c.write(cx, cy + 1.08, 'P', 8, 'MC')
            c.write(cx + 1.7, cy + 0.2, 'S', 8, 'MC')
        else:
            for angle, sign in ((0, 1), (180, 1), (90, -1), (270, -1)):
                q = np.radians(angle)
                near, far = (0.08, 0.42) if sign > 0 else (0.42, 0.08)
                k.arrow(ix + near * np.cos(q), iy + near * np.sin(q), ix + far * np.cos(q), iy + far * np.sin(q), pen=f'1p,{ACCENT}')
            c.write(cx, cy + 0.95, 'P', 8, 'MC')
            c.write(cx + 1.3, cy + 1.3, 'S', 8, 'MC')
        notes(c, x0, 3.05, (f'P share of the radiated energy: {("1", "1/4", "1/10")[col]}', f'(measured {(1.00, 0.25, 0.10)[col]:.2f})', 'computed for: ' + runs[0], '      ' + runs[1]),
              step=0.31, size=7.5)
    k.line([0.3, 16.7], [1.75, 1.75], f'0.4p,{GREY}')
    c.key(0.3, 1.4, 'P wave', pen=f'1.1p,{INK}', length=0.6, size=7.5)
    c.key(2.6, 1.4, 'S wave', pen=f'1.1p,{DARK},4_2:0', length=0.6, size=7.5)
    c.key(4.9, 1.4, 'forces of the source (top left)', pen=f'1.2p,{ACCENT}', length=0.6, size=7.5)
    c.key(9.6, 1.4, 'receiver whose waveform is shown (ring at 12 a)', style='i0.24c', fill=ACCENT, pen=f'0.4p,{INK}', length=0.3, size=7.5)
    notes(c, 0.3, 0.95, ('Curves: square root of the energy radiated in each direction (far field, P and S speeds in the ratio @~\326@~3); P and S on the same scale.',
                         'The ring is not to scale with the curves.  Envelopes use all receivers on the rings at 6, 12, 18 and 24 a.',
                         'Random media with the single force: estimated as 1/6 explosion + 5/6 shear source.'), step=0.32, size=7.5)
    save(c, 'twod_sources')


# ---------- 合成波形による試験のまとめ（最初の共有ページ）----------

S_PEN, P_PEN = f'0.8p,{DARK}', f'0.8p,{DARK},3_2:0'                      # このページの図 1 と同じく，実線が S 波，破線が P 波


def walk(k, x0, y0, reach, steps, seed, mean=0.7, kinds=None, pen=S_PEN, leave=False, first=None):
    """震源 (x0, y0) から出たエネルギーの粒の道筋（模式図）．散乱のたびに向きを選び直す．kinds は区間ごとの波の種類（'P' か 'S'）．

    leave なら，最後の区間を半径 reach の外まで延ばす．
    """
    rng = np.random.default_rng(seed)
    points = [np.array([x0, y0])]
    for step in range(steps):
        for _ in range(200):
            angle, length = rng.uniform(0, 2 * np.pi), mean * rng.uniform(0.6, 1.5)
            if step == 0 and first is not None:
                angle = np.radians(first + rng.uniform(-15, 15))
            q = points[-1] + length * np.array([np.cos(angle), np.sin(angle)])
            far = np.hypot(*(q - [x0, y0]))
            if (far < reach - 0.12) or (leave and step == steps - 1 and far < reach + 0.5):
                break
        if leave and step == steps - 1:
            away = (points[-1] - [x0, y0]) / max(np.hypot(*(points[-1] - [x0, y0])), 1e-6)
            q = points[-1] + (reach + 0.45 - np.hypot(*(points[-1] - [x0, y0]))) * away
        points.append(q)
    points = np.array(points)
    for j in range(steps):
        style = pen if kinds is None else (P_PEN if kinds[j] == 'P' else S_PEN)
        if j == steps - 1:
            k.arrow(*points[j], *points[j + 1], pen=style)
        else:
            k.line(points[j:j + 2, 0], points[j:j + 2, 1], style)
    k.mark(points[1:-1, 0], points[1:-1, 1], 'c0.1c', fill=INK, pen=None)
    return points


def first_two_stage():
    """二段階の方法（6 節）．(a) 第 1 段階のモデル，(b) 当てはめる包絡線と時刻の範囲，(c) 第 2 段階の比べ方．

    (b) と (c) は保存してある結果（空のクラックの合成波形，断層型の震源）から描く．新しい波の計算はしない．
    """
    import validation.envelope_data as data
    from observations.compare import Cracks
    from observations.theory_grid import load as load_table
    from validation import two_stage
    c = Canvas(17.0, 9.35)
    k = Sketch(c, 3)
    fig = c.fig
    c.write(0.3, 8.97, 'Two-stage method: what each stage assumes and compares', 9, bold=True)
    # (a) 第 1 段階のモデル：S 波だけ，等方散乱，端のない媒質
    c.write(0.3, 8.15, '(a) Stage 1: the model', 8.5)
    cx, cy, unit = 2.55, 5.95, 0.073
    turn = np.linspace(0, 2 * np.pi, 241)
    for radius in data.RINGS:
        k.line(cx + unit * radius * np.cos(turn), cy + unit * radius * np.sin(turn), f'0.5p,{GREY},1_1.5:0')
    for seed, steps, first in ((5, 4, 75), (12, 5, 200), (21, 4, 320)):
        walk(k, cx, cy, 2.0, steps, seed, mean=0.6, first=first)
    k.mark(cx, cy, **STAR)
    for angle in np.radians(np.arange(0, 360, 45)):                      # 等方散乱を表す小さい図
        k.arrow(4.75 + 0.07 * np.cos(angle), 7.35 + 0.07 * np.sin(angle), 4.75 + 0.33 * np.cos(angle), 7.35 + 0.33 * np.sin(angle), pen=f'0.6p,{INK}')
    k.mark(4.75, 7.35, 'c0.1c', fill=INK, pen=None)
    c.write(4.75, 6.82, 'isotropic', 7, 'MC', colour=GREY)
    c.write(0.35, 4.05, 'dotted: receivers at 6 to 24', 7, colour=GREY)
    notes(c, 0.3, 3.45, ('S waves only; each scattering sends the', 'energy in any direction with the same', 'chance (isotropic); the medium has no',
                         'edge (two-dimensional radiative transfer,', 'convolved with the source pulse)'))
    # (b) 当てはめる包絡線と，使う時刻の範囲（空のクラック，中間の帯域，断層型の震源）
    c.write(5.9, 8.15, '(b) Stage 1: the envelopes fitted', 8.5)
    d = data.observed('dry', 'middle', SOURCE := 'couple')
    speed, width = two_stage.theory('dry', d)['velocity_S'], two_stage.duration(d)
    t, top = d['time'], d['energy'].max()
    c.move(7.05, 4.45)
    view = dict(region=[-8, 74, 2e-4, 2.5], projection='X3.9c/3.3cl')
    fig.basemap(frame=['WSrt', 'xa20f10+lTime (a / V@-S@-)', 'ya1pf3+lEnergy density / largest'], **view)
    fig.plot(x=[two_stage.LATEST] * 2, y=[2e-4, 2.5], pen=f'0.5p,{GREY},3_2:0', **view)
    fig.text(x=two_stage.LATEST + 1.5, y=1.0, text='56', font=f'7p,{FONT},{GREY}', justify='ML', **view)
    for radius, energy in zip(d['radii'], d['energy']):
        y = np.maximum(energy / top, 1e-12)
        used = (t > radius / speed - 0.5 * width) & (t < two_stage.LATEST)
        fig.plot(x=t, y=y, pen=f'0.5p,{GREY}', **view)
        fig.plot(x=t[used], y=y[used], pen=f'1.3p,{DRY}', **view)
    fig.text(x=13, y=1.45, text='distance 6', font=f'7p,{FONT},{INK}', justify='ML', **view)
    fig.text(x=27, y=0.0105, text='24', font=f'7p,{FONT},{INK}', justify='ML', **view)
    notes(c, 5.9, 3.45, ('envelopes of the shear source at distances', '6, 12, 18 and 24 (top to bottom), layouts', 'averaged; fitted from just before the S',
                         'arrival to time 56 (thick); unknowns in', 'each band: mean free path, absorption', 'time and amplitude'))
    # (c) 第 2 段階：第 1 段階の平均自由行程と，クラックの理論の輸送平均自由行程
    c.write(11.75, 8.15, '(c) Stage 2: the crack theory', 8.5)
    fitted = [r for r in table(two_stage.RESULTS / 'two_stage_fit.csv') if r['case'] == 'dry']
    omega = np.array([float(r['omega']) for r in fitted])
    slow = np.array([float(r['theory_velocity_S']) for r in fitted])
    path = np.array([float(r['path']) for r in fitted])
    model = Cracks(load_table()['空'])
    c.move(12.85, 4.45)
    view = dict(region=[0.85, 5.3, 2, 22], projection='X3.6cl/3.3cl')
    fig.basemap(frame=['WSrt', 'x' + sf.ticks((1, 2, 4), (1.5, 3, 5)) + '+lAngular frequency (V@-S@- / a)',
                       'y' + sf.ticks((2, 5, 10, 20), (3, 4, 6, 7, 8, 9)) + '+lMean free path (a)'], **view)
    w = np.exp(np.linspace(np.log(0.9), np.log(4.9), 80))
    speeds = np.interp(np.log(w), np.log(omega), slow)
    for half, density, pen in ((0.5, 0.1, f'0.8p,{GREY},4_2:0'), (2.0, 0.1, f'0.8p,{GREY},4_2:0'), (1.0, 0.1, f'0.8p,{INK}'), (0.933, 0.0812, f'1.4p,{DRY}')):
        fig.plot(x=w, y=model.at(density, w * half / speeds)[0] * half, pen=pen, **view)
    for x, y in zip(omega, path):
        fig.plot(x=[x, x], y=[y * np.exp(-0.15), y * np.exp(0.15)], pen=f'2.2p,{INK}', **view)
    fig.plot(x=omega, y=path, style='c0.2c', fill='white', pen=f'0.9p,{INK}', **view)
    fig.text(x=1.22, y=16.0, text='a = 0.5', font=f'7p,{FONT},{GREY}', justify='ML', **view)
    fig.text(x=3.3, y=13.5, text='a = 2', font=f'7p,{FONT},{GREY}', justify='ML', **view)
    c.key(11.75, 3.45, 'stage 1, bar: tolerance of 0.15 (log)', style='c0.2c', fill='white', pen=f'0.9p,{INK}', length=0.3, size=7.5)
    c.key(11.75, 3.11, 'kept: a 0.93, density 0.081', pen=f'1.4p,{DRY}', length=0.5, size=7.5)
    c.key(11.75, 2.77, 'true values: a 1, density 0.10', pen=f'0.8p,{INK}', length=0.5, size=7.5)
    c.key(11.75, 2.43, 'a 0.5 and a 2, density 0.10', pen=f'0.8p,{GREY},4_2:0', length=0.5, size=7.5)
    notes(c, 11.75, 2.09, ('curves: transport mean free path of S', 'waves, dry cracks assumed'))
    k.line([0.3, 16.7], [1.45, 1.45], f'0.4p,{GREY}')
    c.key(0.3, 1.08, 'path of S-wave energy', pen=S_PEN, length=0.6, size=7.5)
    c.key(4.3, 1.08, 'scattering', style='c0.1c', fill=INK, length=0.3, size=7.5)
    c.key(6.5, 1.08, 'source', length=0.3, size=7.5, **STAR)
    notes(c, 0.3, 0.68, ('(a) is a sketch.  (b) and (c) are drawn from the saved results for the dry cracks ((b): middle band).',
                         'Kept: within the tolerance in all three bands.'), step=0.32)
    save(c, 'first_two_stage')


def first_one_stage():
    """一段階の方法（7 節）．(a) モデル，(b) 使う包絡線と時刻の範囲，(c) 基本の場合の未知数，(d) 加えた未知数と領域の半径の候補．

    (b) は保存してある包絡線（空のクラック，中間の帯域，距離 12）から描く．新しい波の計算はしない．
    """
    import validation.envelope_data as data
    from validation import one_stage, two_stage
    c = Canvas(17.0, 12.9)
    k = Sketch(c, 3)
    fig = c.fig
    turn = np.linspace(0, 2 * np.pi, 241)
    c.write(0.3, 12.52, 'One-stage method: the model, the data and the unknowns', 9, bold=True)
    # (a) モデル：P 波と S 波のエネルギーの粒．クラックのある円の外へ出た粒は戻らない
    c.write(0.3, 11.85, '(a) The model', 8.5)
    cx, cy, unit = 2.45, 9.75, 0.041
    k.circle(cx, cy, unit * data.RADIUS, fill='#ecebe6', pen=f'0.7p,{GREY},4_2:0')
    for radius in data.RINGS:
        k.line(cx + unit * radius * np.cos(turn), cy + unit * radius * np.sin(turn), f'0.5p,{GREY},1_1.5:0')
    walk(k, cx, cy, unit * data.RADIUS, 5, 8, mean=0.55, kinds='PSSPS', first=40)
    walk(k, cx, cy, unit * data.RADIUS, 4, 30, mean=0.6, kinds='SSPS', first=170)
    walk(k, cx, cy, unit * data.RADIUS, 4, 17, mean=0.6, kinds='PPSS', first=285, leave=True)
    k.mark(cx, cy, **STAR)
    c.write(4.4, 11.45, 'cracks within', 7, colour=GREY)
    c.write(4.4, 11.15, 'radius 40', 7, colour=GREY)
    notes(c, 0.3, 7.15, ('energy particles of P and S waves; at each', 'scattering the wave type and the direction', 'are drawn from the crack theory; a particle',
                         'that leaves the cracked region does not', 'return; energy moves at the group speed', 'of the mean wave'))
    # (b) データ：P 波の到着から記録の終わりまでの包絡線（空のクラック，中間の帯域，距離 12）
    c.write(5.9, 11.85, '(b) The data', 8.5)
    both = {source: data.observed('dry', 'middle', source) for source in ('explosion', 'couple')}
    top = max(d['energy'][1].max() for d in both.values())
    c.move(7.05, 8.15)
    view = dict(region=[-8, 74, 0.02, 4.5], projection='X3.9c/3.3cl')
    fig.basemap(frame=['WSrt', 'xa20f10+lTime (a / V@-S@-)', 'y' + sf.ticks((0.03, 0.1, 0.3, 1), (0.02, 0.05, 0.2, 0.5, 2, 3, 4)) + '+lEnergy density / largest'], **view)
    for source, dash in (('explosion', ''), ('couple', ',5_2:0')):
        d = both[source]
        t, y = d['time'], np.maximum(d['energy'][1] / top, 1e-12)
        used = t > 12.0 / data.UNIT.vp - 0.5 * two_stage.duration(one_stage.main_pulse(d))
        fig.plot(x=t, y=y, pen=f'0.5p,{GREY}', **view)
        fig.plot(x=t[used], y=y[used], pen=f'1.3p,{DRY}{dash}', **view)
    for when, name in ((12.0 / data.UNIT.vp, 'P'), (12.0 / float(two_stage.theory('dry', both['couple'])['velocity_S']), 'S')):
        fig.plot(x=[when, when], y=[3.2, 4.5], pen=f'0.8p,{INK}', **view)
        fig.text(x=when, y=2.45, text=name, font=f'7p,{FONT},{INK}', justify='MC', **view)
    c.key(5.9, 7.15, 'explosion', pen=f'1.3p,{DRY}', length=0.6, size=7.5)
    c.key(8.3, 7.15, 'shear source', pen=f'1.3p,{DRY},5_2:0', length=0.6, size=7.5)
    notes(c, 5.9, 6.81, ('envelopes at four distances in three', 'bands, layouts averaged (shown: distance', '12, middle band, dry cracks); used from',
                         'the P arrival to the end of the record', '(thick); one amplitude is fitted for each', 'source and band'))
    # (c) 基本の場合（7.2 節）の未知数：半長と密度の格子，中身
    c.write(11.75, 11.85, '(c) Unknowns of the basic case', 8.5)
    c.move(12.85, 8.15)
    view = dict(region=[0.44, 2.28, 0.0215, 0.465], projection='X3.6cl/3.3cl')
    fig.basemap(frame=['WSrt', 'x' + sf.ticks((0.5, 1, 2), (0.7, 1.4)) + '+lHalf-length a', 'y' + sf.ticks((0.025, 0.05, 0.1, 0.2, 0.4)) + '+lCrack density'], **view)
    halves, densities = np.meshgrid(0.5 * 4 ** (np.arange(11) / 10), 0.025 * 16 ** (np.arange(11) / 10))
    fig.plot(x=halves.ravel(), y=densities.ravel(), style='c0.1c', fill=GREY, **view)
    fig.plot(x=[1.0], y=[0.1], style='x0.3c', pen=f'1.4p,{ACCENT}', **view)
    c.key(11.75, 7.15, 'model computed (11 @~\264@~ 11, interpolated)', style='c0.1c', fill=GREY, length=0.3, size=7.5)
    c.key(11.75, 6.81, 'values of the synthetic waveforms', style='x0.26c', pen=f'1.4p,{ACCENT}', length=0.3, size=7.5)
    notes(c, 11.75, 6.47, ('repeated for three assumed fillings:', 'dry, gas (C = 1) and liquid; the P share', 'of each source, no absorption and the',
                           'region radius 40 are taken as known'))
    # (d) 加えた未知数（7.3 節）と，領域の半径の候補（7.4 節．縮尺どおり）
    k.line([0.3, 16.7], [4.82, 4.82], f'0.4p,{GREY}')
    c.write(0.3, 4.4, '(d) Unknowns added one after another, and the candidates for the radius of the cracked region', 8.5)
    notes(c, 0.3, 3.72, ('+ P share of the energy radiated by each source: one value for each source, between 0 and 1',
                        '+ absorption: one strength in each band, the same for P and S waves and everywhere',
                        '+ radius of the cracked region: one value for all bands and sources, chosen from the',
                        '   candidates 28.3, 33.6, 40, 47.6, 56.6 and 80 (the synthetic waveforms have 40)'), step=0.4)
    cx, cy, unit = 14.45, 2.2, 0.0218
    for radius in one_stage.REGIONS[list(one_stage.FITTED)]:
        true = abs(radius - data.RADIUS) < 1e-6
        k.line(cx + unit * radius * np.cos(turn), cy + unit * radius * np.sin(turn), f'1.3p,{DARK}' if true else f'0.6p,{GREY},4_2:0')
    for radius in data.RINGS:
        k.line(cx + unit * radius * np.cos(turn), cy + unit * radius * np.sin(turn), f'0.4p,{GREY},1_1.5:0')
    k.mark(cx, cy, style='a0.22c', fill=ACCENT, pen=f'0.3p,{INK}')
    for radius, name, angle in ((28.3, '28.3', 180.0), (40.0, '40 (true)', 139.0), (80.0, '80', 144.0)):
        q = np.radians(angle)
        k.line([cx + unit * radius * np.cos(q), 12.35], [cy + unit * radius * np.sin(q)] * 2, f'0.4p,{GREY}')
        c.write(12.28, cy + unit * radius * np.sin(q), name, 7, 'MR')
    k.line([0.3, 10.2], [1.45, 1.45], f'0.4p,{GREY}')
    c.key(0.3, 1.08, 'S-wave energy', pen=S_PEN, length=0.6, size=7.5)
    c.key(3.1, 1.08, 'P-wave energy', pen=P_PEN, length=0.6, size=7.5)
    c.key(5.9, 1.08, 'scattering', style='c0.1c', fill=INK, length=0.3, size=7.5)
    c.key(7.9, 1.08, 'source', length=0.3, size=7.5, **STAR)
    notes(c, 0.3, 0.68, ('(a) is a sketch (region and receiver circles to scale).  (b) is drawn from the saved', 'waveforms.  (d) is to scale; dotted circles: receivers at 6 to 24.'), step=0.32)
    save(c, 'first_one_stage')


def first_resampling():
    """配置の選び直しで求める推定値の幅（8.1 節）．(a) 6 通りの配置，(b) 重複を許した選び直し，(c) 選び直すたびに推定をやり直して幅を求める．

    (a) は計算に使った配置（縮尺どおり）．(c) の分布は模式図．新しい計算はしない．
    """
    from math import factorial
    c = Canvas(17.0, 8.6)
    k = Sketch(c, 3)
    c.write(0.3, 8.22, 'Ranges of the estimates: the six layouts are selected again', 9, bold=True)
    # (a) 6 通りの配置
    c.write(0.3, 7.55, '(a) The six layouts', 8.5)
    for seed in range(1, 7):
        x0, y0 = 1.05 + 1.5 * ((seed - 1) % 3), 6.2 - 1.6 * ((seed - 1) // 3)
        layout_disc(c, x0, y0, 0.66, seed)
        c.write(x0 - 0.68, y0 + 0.62, str(seed), 7.5, 'MC', bold=True)
    notes(c, 0.3, 3.45, ('about 500 cracks in each, the same', 'density, different random numbers'))
    # (b) 重複を許して 6 つを選び直す．462 通りをすべて数え，起こる確率を重みにする
    c.write(5.6, 7.55, '(b) Selected again, repeats allowed', 8.5)
    sets = ((1, 2, 3, 4, 5, 6), (1, 1, 2, 4, 5, 6), (2, 2, 2, 5, 5, 6), (3, 3, 3, 3, 3, 3))
    for row, chosen in enumerate(sets):
        y0 = 6.55 - 0.72 * row
        for col, seed in enumerate(chosen):
            x0 = 5.85 + 0.5 * col
            repeated = chosen.count(seed) > 1
            k.box(x0 - 0.21, y0 - 0.21, x0 + 0.21, y0 + 0.21, fill='#d9d7cf' if repeated else 'white', pen=f'0.5p,{INK}')
            c.write(x0, y0, str(seed), 7.5, 'MC')
        counts = [chosen.count(seed) for seed in set(chosen)]
        chance = factorial(6) / np.prod([factorial(n) for n in counts]) / 6 ** 6
        c.write(8.95, y0, f'probability {chance:.4f}' if chance > 1e-4 else f'probability {chance:.5f}', 7.5)
    c.write(7.1, 3.92, '. . .', 9, 'MC')
    notes(c, 5.6, 3.45, ('462 different sets (which layout is used', 'how many times); all are counted, each', 'weighted by its probability'))
    # (c) 選び直すたびに，平均の包絡線から推定をやり直す
    c.write(11.6, 7.55, '(c) For every set', 8.5)
    for y0, lines in ((6.35, ('mean envelope of the six selected',)), (5.0, ('estimated again from the start:', 'half-length and density'))):
        k.box(11.6, y0 - 0.38, 16.6, y0 + 0.38, fill='white', pen=f'0.6p,{INK}')
        for j, line in enumerate(lines):
            c.write(14.1, y0 + 0.17 * (len(lines) - 1) - 0.34 * j, line, 7.5, 'MC')
    k.arrow(14.1, 5.93, 14.1, 5.42)
    k.arrow(14.1, 4.58, 14.1, 4.07)
    heights = np.array([0.04, 0.1, 0.3, 0.62, 1.0, 0.86, 0.5, 0.22, 0.09, 0.03])
    left, base, wide, tall = 12.1, 2.45, 0.4, 1.45
    share = np.cumsum(heights) / heights.sum()
    for j, height in enumerate(heights):
        inside = share[j] > 0.035 and (share[j - 1] if j else 0.0) < 0.965
        k.box(left + wide * j, base, left + wide * (j + 1) - 0.04, base + tall * height, fill='#8f8d86' if inside else '#d9d7cf', pen=None)
    k.line([left - 0.15, left + wide * len(heights) + 0.15], [base, base], f'0.6p,{INK}')
    low, high = left + wide * 1.0, left + wide * 9.0
    for x in (low, high):
        k.line([x, x], [base - 0.08, base - 0.3], f'0.8p,{ACCENT}')
    k.line([low, high], [base - 0.3, base - 0.3], f'0.8p,{ACCENT}')
    c.write((low + high) / 2, base - 0.55, '95 % range (2.5 % to 97.5 %)', 7.5, 'MC')
    c.write(left - 0.25, base + tall - 0.35, 'weighted', 7, colour=GREY)
    c.write(left - 0.25, base + tall - 0.65, 'estimates', 7, colour=GREY)
    k.arrow(4.95, 5.4, 5.45, 5.4)
    k.arrow(10.9, 5.4, 11.4, 5.4)
    k.line([0.3, 16.7], [1.45, 1.45], f'0.4p,{GREY}')
    notes(c, 0.3, 1.08, ('The same procedure is used for both methods: the two-stage method starts again from the fit of stage 1, the one-stage',
                        'method looks again for the smallest misfit.  (a) shows the layouts used, to scale; the distribution in (c) is schematic.',
                        'No new wave calculation.'), step=0.32)
    save(c, 'first_resampling')


def first_ratio():
    """P 波と S 波の直達波の減衰の比（8.2 節，9.3 節）．(a) 到着の前後の窓，(b) 窓のエネルギーの距離による減り方，(c) 比と，比べる相手．

    (a) と (b) は保存してある波形（空のクラック，中間の帯域）から描く．(c) の数値は共有ページの表の値．新しい波の計算はしない．
    """
    import validation.envelope_data as data
    from validation import two_stage
    c = Canvas(17.0, 9.6)
    k = Sketch(c, 3)
    fig = c.fig
    c.write(0.3, 9.22, 'Ratio of the attenuation of the direct P and S waves: how it is measured and compared', 9, bold=True)
    records = {'P': (data.observed('dry', 'middle', 'explosion'), 'radial'), 'S': (data.observed('dry', 'middle', 'couple'), 'transverse')}
    expected = two_stage.theory('dry', records['S'][0])
    speeds = {'P': float(expected['velocity_P']), 'S': float(expected['velocity_S'])}
    dash = {'P': ',5_2:0', 'S': ''}
    # (a) 到着の前後の窓（震源の波形の半値幅ずつ）
    c.write(0.3, 8.55, '(a) Windows around the arrivals', 8.5)
    amounts = {}
    for name, y0, title in (('P', 6.6, 'explosion, radial'), ('S', 4.45, 'shear source, transverse')):
        d, part = records[name]
        t, reach, top = d['time'], two_stage.duration(d), d[part].max()
        c.move(1.45, y0)
        view = dict(region=[-8, 74, 2e-3, 6.0], projection='X4.0c/1.6cl')
        fig.basemap(frame=['WSrt', 'xa20f10' + ('+lTime (a / V@-S@-)' if name == 'S' else ''), 'ya1pf3'], **view)
        amounts[name] = []
        for radius, energy in zip(d['radii'], d[part]):
            y = np.maximum(energy / top, 1e-12)
            used = abs(t - radius / speeds[name]) <= reach
            fig.plot(x=t, y=y, pen=f'0.5p,{GREY}', **view)
            fig.plot(x=t[used], y=y[used], pen=f'1.3p,{DRY}{dash[name]}', **view)
            amounts[name].append(energy[used].sum())
        fig.text(x=72, y=2.6, text=title, font=f'7p,{FONT},{INK}', justify='MR', **view)
    c.write(0.42, 6.3, 'Energy / largest', 7.5, 'MC', angle=90)
    notes(c, 0.3, 3.45, ('energy within one pulse width before and', 'after the arrival (thick), at the distances', '6, 12, 18 and 24: P waves from the',
                         'explosion, S waves from the shear source'))
    # (b) 窓のエネルギー × 距離 の対数を，距離の 1 次式に当てはめる
    c.write(5.9, 8.55, '(b) Decay with distance', 8.5)
    c.move(7.05, 4.45)
    view = dict(region=[3, 27, 0.03, 1.6], projection='X3.9c/3.75cl')
    fig.basemap(frame=['WSrt', 'xa6f3+lDistance (a)', 'y' + sf.ticks((0.03, 0.1, 0.3, 1), (0.05, 0.2, 0.5)) + '+lDistance @~\264@~ window energy'], **view)
    paths = {}
    for name in ('S', 'P'):
        d = records[name][0]
        radii, amount = d['radii'], d['radii'] * np.array(amounts[name])
        slope, level = np.polyfit(radii, np.log(amount), 1)
        paths[name] = -1 / slope
        scale = np.exp(level + slope * radii[0])
        line = np.array([4.5, 25.5])
        fig.plot(x=line, y=np.exp(level + slope * line) / scale, pen=f'1.3p,{DRY}{dash[name]}', **view)
        fig.plot(x=radii, y=amount / scale, style='c0.2c', fill='white', pen=f'0.9p,{INK}', **view)
    fig.text(x=12.2, y=1.12, text=f'S: mean free path {paths["S"]:.1f}', font=f'7p,{FONT},{INK}', justify='ML', **view)
    fig.text(x=4.2, y=0.075, text=f'P: mean free path {paths["P"]:.1f}', font=f'7p,{FONT},{INK}', justify='ML', **view)
    notes(c, 5.9, 3.45, ('the slope of the straight line fitted to the', 'logarithm gives an apparent mean free', 'path L for each wave type (values at', 'distance 6 set to 1)'))
    # (c) 比と，比べる相手
    c.write(11.75, 8.55, '(c) The ratio and its two partners', 8.5)
    notes(c, 11.75, 7.95, ('ratio of 1/Q, P @~\270@~ S', '= (V@-P@- / L@-P@-) @~\270@~ (V@-S@- / L@-S@-)'), step=0.4)
    for y0, head, lines in ((6.35, '1  the theory', ('attenuation of the mean wave by', 'scattering; P measured on the radial,', 'S on the transverse component',
                                                     'measured 2.6, theory 1.6')),
                            (4.0, '2  the one-stage model', ('its envelopes measured in the same', 'windows in the same way; total', 'energy on both sides',
                                                               'measured 2.8, model 2.9'))):
        k.box(11.75, y0 - 1.05, 16.6, y0 + 0.95, fill='white', pen=f'0.6p,{INK}')
        c.write(11.95, y0 + 0.62, head, 7.5, bold=True)
        notes(c, 11.95, y0 + 0.24, lines)
    k.line([0.3, 16.7], [2.0, 2.0], f'0.4p,{GREY}')
    c.key(0.3, 1.63, 'P wave', pen=f'1.3p,{DRY},5_2:0', length=0.6, size=7.5)
    c.key(2.6, 1.63, 'S wave', pen=f'1.3p,{DRY}', length=0.6, size=7.5)
    c.key(4.9, 1.63, 'energy in the window', style='c0.2c', fill='white', pen=f'0.9p,{INK}', length=0.3, size=7.5)
    notes(c, 0.3, 1.23, ('Stage 2 with the ratio: for each assumed filling, the largest of the differences (logarithms) of the three mean free paths and of the',
                        'ratios is made smallest over half-length and density.  (a) and (b) are drawn from the saved waveforms of the dry cracks, middle band;',
                        'the values in (c) are for the same case, at the true half-length and density.'), step=0.32)
    save(c, 'first_ratio')


def first_random_test():
    """クラックのない媒質の試験（9 節）．(a) 試験の流れ，(b) 計算の前に決めた判定の基準．

    (b) の横軸は，それぞれの値を「合う」の上限で割ったもの（対数）．数値は共有ページの本文と表の値．計算はしない．
    """
    c = Canvas(17.0, 11.6)
    k = Sketch(c, 3)
    fig = c.fig
    c.write(0.3, 11.22, 'Media without cracks solved with the crack model: the test and its criteria', 9, bold=True)
    # (a) 試験の流れ
    c.write(0.3, 10.55, '(a) The test', 8.5)
    boxes = ((0.3, 'synthetic waveforms', ('random media without cracks:', 'exponential and Gaussian types', '(finite differences); reference:',
                                           'dry and liquid-filled crack groups')),
             (6.0, 'solved with the crack model', ('same envelopes, bands, time ranges', 'and programs as for the crack', 'synthetics; S speed of stage 1',
                                                   'measured from the mean wave')),
             (11.7, 'judged by criteria fixed beforehand', ('each fixed before its calculation,', 'from the values of the crack', 'synthetics with the correct and',
                                                            'with a wrong filling')))
    for x0, head, lines in boxes:
        k.box(x0, 8.05, x0 + 4.9, 10.1, fill='white', pen=f'0.6p,{INK}')
        c.write(x0 + 0.2, 9.77, head, 7.5, bold=True)
        notes(c, x0 + 0.2, 9.38, lines)
    k.arrow(5.3, 9.07, 5.9, 9.07)
    k.arrow(11.0, 9.07, 11.6, 9.07)
    # (b) 判定の基準．値 ÷ 「合う」の上限
    c.write(0.3, 7.5, '(b) The criteria, each divided by the largest value counted as a fit', 8.5)
    rows = (('two-stage method, stage-2 difference', '0.15', 1.0, None),
            ('one-stage method, shear source', '0.108', 0.145 / 0.108, '0.145'),
            ('one-stage method, explosion', '0.095', 0.134 / 0.095, '0.134'),
            ('one-stage method, both sources', '0.102', 0.202 / 0.102, '0.202'),
            ('two-stage method with the ratio', '0.328', 0.952 / 0.328, '0.952'),
            ('mean wave, cracks of stiffness C', '1', 3.45, '3.44, 3.45'),
            ('mean wave, cracks with a length distribution', '1', 3.48, '3.46 to 3.50'))
    left, right, base, step = 0.4, 6.0, 3.1, 0.58
    c.move(7.6, base)
    view = dict(region=[left, right, 0, len(rows)], projection=f'X9.0cl/{step * len(rows)}c')
    for j, (name, fit, reject, text) in enumerate(rows):
        y = len(rows) - 1 - j
        fig.plot(x=[left, 1, 1, left, left], y=[y + 0.2, y + 0.2, y + 0.62, y + 0.62, y + 0.2], fill='#d9d7cf', **view)
        fig.plot(x=[reject, right, right, reject, reject], y=[y + 0.2, y + 0.2, y + 0.62, y + 0.62, y + 0.2], fill='#8f8d86', **view)
        fig.plot(x=[left, right, right, left, left], y=[y + 0.2, y + 0.2, y + 0.62, y + 0.62, y + 0.2], pen=f'0.4p,{INK}', **view)
        fig.text(x=0.97, y=y + 0.41, text=fit, font=f'7p,{FONT},{INK}', justify='MR', **view)
        if text:
            fig.text(x=reject * 0.97, y=y + 0.41, text=text, font=f'7p,{FONT},{INK}', justify='MR', **view)
    fig.basemap(frame=['S', 'x' + sf.ticks((0.5, 1, 2, 4), (0.4, 0.6, 0.7, 0.8, 0.9, 1.5, 3, 5, 6)) + '+lValue @~\270@~ largest value counted as a fit'], **view)
    for j, row in enumerate(rows):
        c.write(7.4, base + step * (len(rows) - 1 - j + 0.41), row[0], 7.5, 'MR')
    k.line([0.3, 16.7], [1.95, 1.95], f'0.4p,{GREY}')
    for x0, fill, name in ((0.3, '#d9d7cf', 'fits (mean wave: overlaps)'), (5.2, 'white', 'weak distinction'), (8.7, '#8f8d86', 'does not fit (does not overlap)')):
        k.box(x0, 1.48, x0 + 0.45, 1.72, fill=fill, pen=f'0.4p,{INK}')
        c.write(x0 + 0.6, 1.6, name, 7.5)
    notes(c, 0.3, 1.14, ('Fits: up to the value reached with the correct filling for the crack synthetics (two-stage method: the tolerance of stage 2).',
                        'Does not fit: from the value reached with a wrong filling.  Mean wave: the value is the gap in units of the tolerance.',
                        'Numbers in the bars: the criteria themselves.'), step=0.32)
    save(c, 'first_random_test')


def power_law_halves(rng, exponent, low, high, total):
    """本数が長さの −exponent 乗に比例する分布から，半長の 2 乗の和が total を超えるまで半長を取り出す．"""
    halves = []
    while sum(h * h for h in halves) < total:
        u = rng.uniform()
        if abs(exponent - 1) < 1e-9:
            halves.append(low * (high / low) ** u)
        else:
            q = 1 - exponent
            halves.append((low ** q + u * (high ** q - low ** q)) ** (1 / q))
    return np.array(halves)


def first_mean_wave():
    """平均的な波とクラックの理論の比較（9.4 節，9.5 節）．(a) 平均的な波の測り方，(b) 中身の硬さ C を変えたクラック，
    (c) 長さに分布のあるクラック，(d) 3 つの段階と許容幅．

    (a) は保存してある波形（空のクラック，断層型の震源）から描く．(b)，(c) は模式図（(c) の長さは縮尺どおり）．新しい波の計算はしない．
    """
    import validation.envelope_data as data
    from validation import random_medium as rm
    c = Canvas(17.0, 12.6)
    k = Sketch(c, 3)
    fig = c.fig
    c.write(0.3, 12.22, 'Mean wave compared with the crack theory: what is measured and which cracks are searched', 9, bold=True)
    # (a) 平均的な波：観測点の円と配置について平均した波．振幅の減り方から平均自由行程，位相の遅れから速度
    c.write(0.3, 11.55, '(a) The mean wave', 8.5)
    ratio = rm.coherent('dry', 'couple')
    waves = rm.mean_wave('dry', 'couple', ratio)
    radii = np.array(list(data.RINGS), dtype=float)
    c.move(1.45, 7.75)
    view = dict(region=[0, 34, 0.02, 1.4], projection='X3.9c/3.3cl')
    fig.basemap(frame=['WSrt', 'x' + sf.ticks((0, 6, 12, 18, 24), (3, 9, 15, 21)) + '+lDistance (a)',
                       'y' + sf.ticks((0.03, 0.1, 0.3, 1), (0.02, 0.05, 0.2, 0.5)) + '+lMean wave / homogeneous'], **view)
    fig.plot(x=[4.6, 7.4], y=[rm.SEEN, rm.SEEN], pen=f'0.9p,{INK}', **view)
    fig.text(x=1.0, y=rm.SEEN, text='0.2', font=f'7p,{FONT},{INK}', justify='ML', **view)
    for band, dash in zip(data.BANDS, ('', ',5_2:0', ',1_1.5:0')):
        used, omega, share = rm.band_frequencies(band)
        size = np.sqrt((share * np.abs(ratio[:, used]) ** 2).sum(1))
        path = waves[band][1]
        line = np.array([rm.INNER, 24.8])
        fig.plot(x=line, y=np.exp(-(line - rm.INNER) / (2 * path)), pen=f'1.1p,{DRY}{dash}', **view)
        fig.plot(x=radii, y=size, style='c0.17c', fill='white', pen=f'0.8p,{INK}', **view)
        fig.text(x=25.6, y=max(size[-1], 0.024), text=band, font=f'7p,{FONT},{INK}', justify='ML', **view)
    notes(c, 0.3, 6.75, ('waveforms averaged over the receivers of', 'each circle and over the six layouts,', 'divided by the wave in the homogeneous',
                         'medium (S waves of the dry cracks, three', 'bands); the decay gives the mean free', 'path, the phase delay the speed; a band',
                         'below 0.2 at distance 6 is not used'))
    # (b) 中身の硬さ C を変えたクラック（模式図）
    c.write(5.9, 11.55, '(b) Cracks searched: stiffness C', 8.5)
    for x0, fill, thick, label, sub in ((6.75, DRY_PALE, 0.42, 'C = 0', 'dry'), (8.6, 'white', 0.42, '0.03 to 316', '25 values'), (10.45, LIQUID_PALE, 0.07, 'C = @~\245@~', 'liquid')):
        lens(k, x0, 10.3, 1.35, thick, fill=fill)
        c.write(x0, 9.72, label, 7.5, 'MC')
        c.write(x0, 9.4, sub, 7, 'MC', colour=GREY)
    for dx in (-0.3, 0.0, 0.3):
        spring(k, 8.6 + dx, 10.3 - 0.17 + 0.03 * abs(dx) / 0.3, 10.3 + 0.17 - 0.03 * abs(dx) / 0.3, width=0.06, turns=3)
    k.arrow(6.2, 8.95, 11.0, 8.95)
    c.write(8.6, 8.67, 'stiffer filling', 7, 'MC', colour=GREY)
    notes(c, 5.9, 8.1, ('the filling acts as a spring between the', 'faces (C = 0: free faces; C infinite: no', 'opening, free slip); 27 values of C, the',
                        'same for every length; equal lengths,', 'random orientation; half-length 0.25', 'to 2.5, density 0.01 to 0.4'))
    # (c) 長さに分布のあるクラック（長さは縮尺どおり．密度は 2 つとも同じ）
    c.write(11.75, 11.55, '(c) Cracks searched: lengths', 8.5)
    side, unit = 2.25, 2.25 / 14.0
    for x0, exponent, seed in ((11.75, 1.0, 4), (14.3, 5.0, 9)):
        rng = np.random.default_rng(seed)
        halves = power_law_halves(rng, exponent, 0.25, 2.5, 0.1 * 14.0 ** 2)
        k.box(x0, 8.5, x0 + side, 8.5 + side, fill='white', pen=f'0.5p,{GREY}')
        for half in halves:
            angle = rng.uniform(0, np.pi)
            reach = half * max(abs(np.cos(angle)), abs(np.sin(angle)))
            px, pz = rng.uniform(reach, 14.0 - reach, 2)
            k.line(x0 + unit * (px + half * np.cos(angle) * np.array([-1, 1])), 8.5 + unit * (pz + half * np.sin(angle) * np.array([-1, 1])), f'0.7p,{DARK}')
        c.write(x0 + side / 2, 11.0, f'exponent {exponent:g}', 7.5, 'MC')
    notes(c, 11.75, 8.1, ('number of cracks proportional to', '(length) to the power of minus the', 'exponent, 1 to 5; limits of the half-', 'length within 0.25 to 2.5; C as in (b);',
                          'both sketches: half-length 0.25 to', '2.5, density 0.1, lengths to scale'))
    # (d) 比べる量と 3 つの段階
    k.line([0.3, 16.7], [4.45, 4.45], f'0.4p,{GREY}')
    c.write(0.3, 4.03, '(d) The comparison in three steps', 8.5)
    columns = (0.3, 6.3, 11.6, 13.4, 15.2)
    for x0, head in zip(columns, ('quantity, in each usable band', 'tolerance', 'step 1', 'step 2', 'step 3')):
        c.write(x0, 3.45, head, 7.5, bold=True)
    table_rows = (('ratio of the attenuation 1/Q, P @~\270@~ S', 'factor 1.34', (1, 1, 1)),
                  ('speeds of the P and S mean waves', '0.0136 of the matrix speed', (0, 1, 1)),
                  ('mean free paths of the S and P mean waves', 'factors 1.34 (S) and 1.74 (P)', (0, 0, 1)))
    for j, (name, width, steps) in enumerate(table_rows):
        y0 = 3.02 - 0.4 * j
        c.write(columns[0], y0, name, 7.5)
        c.write(columns[1], y0, width, 7.5)
        for x0, on in zip(columns[2:], steps):
            if on:
                k.mark(x0 + 0.42, y0, 'c0.2c', fill=INK, pen=None)
            else:
                k.line([x0 + 0.3, x0 + 0.54], [y0, y0], f'0.6p,{GREY}')
    k.line([0.3, 16.7], [3.24, 3.24], f'0.4p,{GREY}')
    notes(c, 0.3, 1.72, ('Gap = difference between model and measurement divided by the tolerance, the largest over the bands and the quantities of the step;',
                        'it is made smallest over half-length, density and C (with a length distribution: also over its limits and exponent).  Tolerance: the',
                        'largest discrepancy between the theory with the correct values and the measurement for the two crack synthetics.',
                        '(a) is drawn from the saved waveforms (circles: amplitude at the four distances; lines: decay fitted to amplitude and phase together);',
                        '(b) and (c) are sketches.  The crack values are theory only: no new wave calculation.'), step=0.32)
    save(c, 'first_mean_wave')


def fronts(k, x, y, width, spacing, count, pen=f'0.6p,{INK}'):
    """平面波の波面（横線の並び）を，(x, y) を上端の中央として下へ count 本描く．"""
    for j in range(count):
        k.line([x - width / 2, x + width / 2], [y - spacing * j] * 2, pen)


def first_disc_checks():
    """3 次元の円盤状のクラックの理論を確かめた相手（12.1 節）．(a) クラック 1 枚で答えの分かっている場合，(b) 因果律の総和則，
    (c) 放射伝達の厳密な結果，(d) 公表された 3 次元の差分計算（Saenger ほか 2004）の模型．

    (b) の曲線は保存してある理論の表（空の円盤，密度 0.02）．(d) は模型の寸法と円盤の数を縮尺どおりに描いた模式図（円盤の位置と
    向きは，こちらで選んだ乱数）．新しい計算はしない．
    """
    c = Canvas(17.0, 12.5)
    k = Sketch(c, 3)
    fig = c.fig
    c.write(0.3, 12.12, 'Disc-shaped cracks in three dimensions: what the theory was checked against', 9, bold=True)
    # (a) クラック 1 枚：答えの分かっている場合
    c.write(0.3, 11.45, '(a) One disc: known answers', 8.5)
    for x0, spacing, count, name in ((1.55, 0.95, 2, 'long wavelength'), (4.05, 0.16, 7, 'short wavelength')):
        fronts(k, x0, 10.75, 1.7, spacing, count)
        k.arrow(x0 + 1.05, 10.75, x0 + 1.05, 10.1)
        disc(k, x0, 9.25, 1.3, 0.42, tilt=12.0)
        c.write(x0, 8.6, name, 7, 'MC', colour=GREY)
    notes(c, 0.3, 8.0, ('static solution and long-wavelength limit;', 'short-wavelength limit (wavenumber ' + TIMES + ' radius', '= 20, 40); scattered + absorbed energy',
                        '= energy lost from the wave; reciprocity', 'of the P-to-S and S-to-P conversions'))
    # (b) 因果律の総和則：減衰を周波数について積分した値が，波長が長い極限の値で決まる
    c.write(5.9, 11.45, '(b) Causality sum rule', 8.5)
    rows = [r for r in table(sf.RESULTS / 'disc_curves.csv') if r['dimension'] == '3' and r['filling'] == 'dry' and r['density'] == '0.02']
    reach = np.array([float(r['ks_a']) for r in rows])
    loss = np.array([float(r['qinv_p_per_density']) for r in rows])
    c.move(7.05, 8.75)
    view = dict(region=[0.1, 20, 0, 3.1], projection='X3.9cl/2.2c')
    fig.plot(x=np.r_[reach, reach[-1], reach[0]], y=np.r_[loss, 0, 0], fill=DRY_PALE, **view)
    fig.plot(x=reach, y=loss, pen=f'1.2p,{DRY}', **view)
    fig.basemap(frame=['WSrt', 'x' + sf.ticks((0.1, 1, 10), (0.2, 0.5, 2, 5, 20)) + '+lS wavenumber ' + TIMES + ' radius', 'ya1f0.5+l1/Q of P / density'], **view)
    notes(c, 5.9, 7.65, ('area under the curve over all frequencies', '= @~p@~ ' + TIMES + ' (matrix speed / speed at long', 'wavelengths ' + MINUS + ' 1): checks the frequencies',
                         'between the two limits together (24', 'cases; shown: mean P wave, dry discs)'))
    # (c) 放射伝達：厳密な結果
    c.write(11.75, 11.45, '(c) Radiative transfer: exact results', 8.5)
    for seed, steps, first in ((5, 4, 75), (12, 4, 200), (21, 4, 320)):
        walk(k, 14.2, 9.8, 1.45, steps, seed, mean=0.55, first=first)
    k.mark(14.2, 9.8, **STAR)
    notes(c, 11.75, 8.0, ('energy particles of one wave type;', 'scattering isotropic or peaked forward or', 'backward, with and without absorption;',
                          'mean squared distance and time integral', 'against the exact formulas (21 cases)'))
    # (d) 公表された 3 次元の差分計算の模型（横から見た図．寸法と円盤の数は縮尺どおり）
    k.line([0.3, 16.7], [5.95, 5.95], f'0.4p,{GREY}')
    c.write(0.3, 5.53, '(d) Published finite-difference model in three dimensions (Saenger et al. 2004), seen from the side', 8.5)
    unit = 0.045                                                          # 紙の上の cm ÷ mm
    x0, y0, wide, tall, radius = 1.2, 0.95, 60.0 * unit, 80.0 * unit, 6.3 * unit
    k.box(x0, y0, x0 + wide, y0 + tall, fill='white', pen=f'0.6p,{INK}')
    rng = np.random.default_rng(12)
    for _ in range(13):                                                   # 60 枚のうち，中心が円盤の直径 1 つ分の厚さ（12.6 mm ÷ 60 mm）に入る数
        normal = rng.normal(size=3)
        normal /= np.linalg.norm(normal)
        px, pz = rng.uniform(radius, wide - radius), rng.uniform(radius, tall - radius)
        tilt = np.degrees(np.arctan2(normal[2], normal[0])) + 90.0
        disc(k, x0 + px, y0 + pz, 2 * radius, 2 * radius * abs(normal[1]) + 0.012, tilt=tilt, pen=f'0.6p,{DARK}')
    fronts(k, x0 + wide / 2, y0 + tall + 0.42, wide, 0.12, 3)
    k.arrow(x0 + wide + 0.25, y0 + tall + 0.45, x0 + wide + 0.25, y0 + tall - 0.25)
    k.line([x0, x0 + wide], [y0 - 0.12, y0 - 0.12], f'1.4p,{ACCENT}')
    c.write(x0 + wide + 0.45, y0 + tall + 0.3, 'plane-wave pulse', 7, colour=GREY)
    c.write(x0 + wide + 0.45, y0 - 0.12, 'waveform averaged here', 7, colour=GREY)
    c.write(x0 - 0.2, y0 + tall / 2, 'periodic', 7, 'MC', colour=GREY, angle=90)
    notes(c, 7.3, 4.75, ('cracked layer of 300 ' + TIMES + ' 300 ' + TIMES + ' 400 cells (60 ' + TIMES + ' 60 ' + TIMES + ' 80 mm; grid 0.2 mm,',
                         'rotated staggered grid), periodic at the sides',
                         'discs: radius 31.5 cells (6.3 mm), one cell thick, random position and',
                         'orientation; 60 discs give the density 0.052',
                         'inside the discs: vacuum or water;  matrix: P 5100 m/s, S 2944 m/s',
                         'speed read from the delay of the peak of the pulse; the theory is read',
                         'in the same way (the same pulse carried through the layer)',
                         'compared: speeds for densities 0.01 to 0.16, vacuum and water (18 cases);',
                         'attenuation of P waves for empty discs at the density of about 0.05'), step=0.36)
    notes(c, 7.3, 1.3, ('(a) and (c) are sketches.  (b) is drawn from the saved table of the theory.',
                        '(d): size to scale; of the 60 discs, the 13 of a slab one diameter thick are shown,',
                        'with positions and orientations drawn at random here.'), step=0.32)
    save(c, 'first_disc_checks')


def first_disc_compare():
    """2 次元と 3 次元の比べ方（12.2 節）と，3 次元の包絡線の例の条件（12.3 節）．(a) 2 次元の線状のクラックと 3 次元の円盤状のクラック，
    (b) 包絡線の例：震源，球殻，クラックの大きさ（縮尺どおり）．

    (a) は模式図．(b) は距離と円盤の大きさ，数を縮尺どおりに描く（位置と向きは，こちらで選んだ乱数）．新しい計算はしない．
    """
    c = Canvas(17.0, 9.9)
    k = Sketch(c, 3)
    fig = c.fig
    c.write(0.3, 9.52, 'Two and three dimensions: the cracks compared, and the setting of the envelope example', 9, bold=True)
    # (a) 2 次元の線状のクラック（奥行きに無限に続く帯）と，3 次元の円盤状のクラック
    c.write(0.3, 8.85, '(a) The cracks compared', 8.5)
    ox, oy = 0.75, 6.85                                                   # 2 次元：計算の面を貫く帯
    depth = np.array([0.5, 0.78])                                         # 奥行きの向き（紙の上）
    half = np.array([0.6, 0.0])                                           # クラックの半長の向き（紙の上）
    centre = np.array([ox + 1.0, oy + 0.75])
    strip = np.array([centre - half - 0.75 * depth, centre + half - 0.75 * depth, centre + half + 0.75 * depth, centre - half + 0.75 * depth, centre - half - 0.75 * depth])
    fig.plot(x=strip[:, 0], y=strip[:, 1], fill=DISC_FILL, pen=f'0.5p,{DARK},3_2:0', **c.page())
    k.line([centre[0] - half[0], centre[0] + half[0]], [centre[1] - half[1], centre[1] + half[1]], f'1.6p,{DARK}')
    for sign in (-1, 1):
        k.arrow(*(centre + sign * 0.82 * depth), *(centre + sign * 1.18 * depth), pen=f'0.6p,{GREY}')
    c.write(centre[0], centre[1] - 0.22, '2a', 7.5, 'MC')
    c.write(ox + 1.0, oy - 0.75, 'two dimensions', 7.5, 'MC', bold=True)
    c.write(ox + 1.0, oy - 1.1, 'line of length 2a,', 7, 'MC', colour=GREY)
    c.write(ox + 1.0, oy - 1.4, 'endless across the plane', 7, 'MC', colour=GREY)
    disc(k, 4.35, oy + 0.75, 1.3, 0.62, tilt=18.0)
    k.line([4.35, 4.35 + 0.65 * np.cos(np.radians(18))], [oy + 0.75, oy + 0.75 + 0.65 * np.sin(np.radians(18))], f'0.6p,{INK}')
    c.write(4.62, oy + 0.66, 'a', 7.5, 'MC')
    c.write(4.35, oy - 0.75, 'three dimensions', 7.5, 'MC', bold=True)
    c.write(4.35, oy - 1.1, 'disc of radius a', 7, 'MC', colour=GREY)
    c.write(4.35, oy - 1.4, '(diameter 2a)', 7, 'MC', colour=GREY)
    notes(c, 0.3, 4.8, ('density: number ' + TIMES + ' a@+2@+ / area in two,', 'number ' + TIMES + ' a@+3@+ / volume in three dimensions;', 'compared at the same density and the same',
                         'crack length / S wavelength (length 2a in', 'both), for dry, gas-filled (C = 1) and', 'liquid-filled cracks of random orientation',
                         'density needed at a volcano: the smallest', 'one at which the theory gives a transport', 'mean free path as short as observed'))
    # (b) 包絡線の例の条件（縮尺どおり）
    c.write(5.9, 8.85, '(b) Setting of the envelope example (to scale)', 8.5)
    reach, size = 4.6, 5.6                                                # 図の半分の幅 [km] と，紙の上の 1 辺 [cm]
    unit = size / (2 * reach)
    cx, cy = 5.95 + size / 2, 2.6 + size / 2
    k.box(cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2, fill='white', pen=f'0.5p,{GREY}')
    rng = np.random.default_rng(7)
    count = int(round(100 * 0.2 * (2 * reach) ** 2))                      # 1 km³ あたり 100 枚．厚さ 0.2 km（直径 1 つ分）の板に入る数
    normal = rng.normal(size=(count, 3))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    px, pz = rng.uniform(-reach + 0.1, reach - 0.1, (2, count))
    tilt = np.degrees(np.arctan2(normal[:, 2], normal[:, 0])) + 90.0
    shapes = np.column_stack([cx + unit * px, cy + unit * pz, tilt, np.full(count, 0.2 * unit), 0.2 * unit * np.abs(normal[:, 1]) + 0.004])
    fig.plot(data=shapes, style='e', fill='#8a93a3', **c.page())
    turn = np.linspace(0, 2 * np.pi, 361)
    for radius in (1.0, 2.0, 4.0):
        k.line(cx + unit * radius * np.cos(turn), cy + unit * radius * np.sin(turn), f'1.0p,{INK}')
        fig.text(x=cx + unit * radius * np.cos(np.radians(52)) + 0.06, y=cy + unit * radius * np.sin(np.radians(52)) + 0.06, text=f'{radius:g} km',
                 font=f'7p,Helvetica-Bold,{INK}', justify='BL', fill='white', clearance='1.5p/1.5p', **c.page())
    k.mark(cx, cy, **STAR)
    notes(c, 11.9, 8.1, ('source: explosion (P waves only)', 'energy density averaged in spherical', 'shells at 1, 2 and 4 km (100 m thick)',
                         'discs: diameter 200 m, density 0.1,', 'random orientation; dry, gas-filled', '(C = 1) or liquid-filled; the cracked',
                         'medium has no outer edge', 'band 4 to 8 Hz; matrix P 1.73 km/s,', 'S 1.0 km/s (S wavelength 125 to 250 m)',
                         '200 000 energy particles followed in', 'three dimensions, with P-to-S and', 'S-to-P conversions; no absorption'), step=0.36)
    notes(c, 11.9, 3.45, ('grey marks: discs to scale, those of', 'a slab one diameter thick (about', '1700 of them), placed at random here'), size=7, step=0.3, colour=GREY)
    k.line([0.3, 16.7], [1.5, 1.5], f'0.4p,{GREY}')
    c.key(0.3, 1.13, 'source', length=0.3, size=7.5, **STAR)
    c.key(2.4, 1.13, 'shell where the energy density is averaged', pen=f'1.0p,{INK}', length=0.6, size=7.5)
    notes(c, 0.3, 0.73, ('(a) is a sketch.  Both panels show the conditions of theoretical calculations; no wave calculation with many discs is involved.',), step=0.32)
    save(c, 'first_disc_compare')


DRAWINGS = {'micro_states': micro_states, 'micro_pairs': micro_pairs, 'micro_decorrelation': micro_decorrelation,
            'micro_contrast': micro_contrast, 'threed_compare': threed_compare, 'threed_media': threed_media,
            'threed_checks': threed_checks, 'twod_checks': twod_checks, 'twod_media': twod_media, 'twod_sources': twod_sources,
            'first_two_stage': first_two_stage, 'first_one_stage': first_one_stage, 'first_resampling': first_resampling, 'first_ratio': first_ratio, 'first_random_test': first_random_test,
            'first_mean_wave': first_mean_wave, 'first_disc_checks': first_disc_checks,
            'first_disc_compare': first_disc_compare}

if __name__ == '__main__':
    for name in sys.argv[1:] or DRAWINGS:
        DRAWINGS[name]()
