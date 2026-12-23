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


DRAWINGS = {'micro_states': micro_states, 'micro_pairs': micro_pairs, 'micro_decorrelation': micro_decorrelation,
            'micro_contrast': micro_contrast, 'threed_compare': threed_compare, 'threed_media': threed_media,
            'threed_checks': threed_checks, 'twod_checks': twod_checks, 'twod_media': twod_media, 'twod_sources': twod_sources}

if __name__ == '__main__':
    for name in sys.argv[1:] or DRAWINGS:
        DRAWINGS[name]()
