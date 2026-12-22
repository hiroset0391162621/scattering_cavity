"""微小亀裂の試算（scratch/micro と scratch/mixed）のまとめの図．PyGMT で描く．

    .venv/bin/python scratch/figures.py                  # 全部の図を scratch/figures/*.png に書く
    .venv/bin/python scratch/figures.py states waves     # 名前を挙げた図だけ

図の様式（紙の大きさ，文字，色）は validation/synthetic_figures.py に合わせ，その Canvas などを読み込んで使う．
図の中の文字は英語にした（GMT の標準のフォントに日本語の字形がないため）．
材料は，scratch/micro/out と scratch/mixed/out の応答，scratch/mixed/table*.csv（table.py が書く），
scratch/mixed/analyse_*.log（直達波の値は summary.py で読む）である．新しい波の計算はしない．
"""
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]

import numpy as np

from validation import envelope_data as data
from validation import synthetic_figures as sf
from validation.dense_media import UNIT
from validation.synthetic_figures import ACCENT, FONT, GREY, INK, PAPER, Canvas, heading

OUT = HERE / 'figures'


def load(folder, *names):
    """scratch の中のフォルダからモジュールを読む．micro と mixed に同じ名前（model，analyse）があるので，フォルダごとに読み分ける．"""
    for name in ('model', 'analyse'):
        sys.modules.pop(name, None)
    sys.path.insert(0, str(HERE / folder))
    found = [importlib.import_module(name) for name in names]
    sys.path.remove(str(HERE / folder))
    for name in ('model', 'analyse'):
        sys.modules.pop(name, None)
    return found


micro, micro_an = load('micro', 'model', 'analyse')
mixed, mixed_an, summary, table, states = load('mixed', 'model', 'analyse', 'summary', 'table', 'states')
import first_look as fl                                   # scratch/dvv．mixed の analyse が場所を登録している

RADIUS, TAG = 80.0, '_extra1'                             # 微小亀裂の直接計算の，領域の半径とファイル名の末尾
# 色は，これまでの図と同じ割り当て（空は青，ガス入りは緑，液体入りは橙）．組の色は，変わる中身の色
STATE_COLOUR = {'none': '#55585c', 'dry': sf.COLOUR['dry'], 'gas': sf.COLOUR['gas'], 'liquid': sf.COLOUR['liquid']}
STATE_NAME = {'none': 'no cracks', 'dry': 'dry', 'gas': 'gas-filled (C = 1)', 'liquid': 'liquid-filled'}
PAIRS = (('dry', 'gas20'), ('dry', 'liquid20'), ('dry', 'gas'), ('dry', 'liquid'), ('dry', 'dry11'), ('liquid20', 'gas20'))
PAIR_NAME = {('dry', 'gas20'): 'dry @~\\256@~ a fifth gas-filled', ('dry', 'liquid20'): 'dry @~\\256@~ a fifth liquid-filled',
             ('dry', 'gas'): 'dry @~\\256@~ all gas-filled', ('dry', 'liquid'): 'dry @~\\256@~ all liquid-filled',
             ('dry', 'dry11'): 'dry @~\\256@~ 10 % more dry cracks',
             ('liquid20', 'gas20'): 'a fifth liquid-filled @~\\256@~ a fifth gas-filled'}
PAIR_SHORT = {('dry', 'gas20'): '1/5 gas', ('dry', 'liquid20'): '1/5 liquid', ('dry', 'gas'): 'all gas',
              ('dry', 'liquid'): 'all liquid', ('dry', 'dry11'): '10 % more cracks', ('liquid20', 'gas20'): '1/5 liquid @~\\256@~ gas'}
PAIR_COLOUR = {('dry', 'gas20'): sf.COLOUR['gas'], ('dry', 'gas'): '#00735e', ('dry', 'liquid20'): sf.COLOUR['liquid'],
               ('dry', 'liquid'): '#b5440e', ('dry', 'dry11'): sf.COLOUR['dry'], ('liquid20', 'gas20'): '#6d50e6'}
PAIR_MARK = {('dry', 'gas20'): 'c', ('dry', 'gas'): 'c', ('dry', 'liquid20'): 's', ('dry', 'liquid'): 's', ('dry', 'dry11'): 't',
             ('liquid20', 'gas20'): 'd'}
WHOLE = {('dry', 'gas'), ('dry', 'liquid')}               # 微小亀裂の全部が変わる組．線は破線，印は白抜きで描く
BAND_NAME = {'low': 'low band', 'middle': 'middle band', 'high': 'high band'}
ARROW = 'v0.15c+e+h0.25+s'


def signed(value, digits=2):
    """符号付きの数．負の符号は，ハイフンではなく負号の字形にする．"""
    return f'{value:+.{digits}f}'.replace('-', '@~\\055@~')


def spread_labels(centres, widths, pad=0.18):
    """横に並ぶ名前の中心の位置を，幅に応じて重ならないように離す．順序は保つ．"""
    order = np.argsort(centres)
    x, w = np.array(centres, float)[order], np.array(widths, float)[order]
    for _ in range(400):
        need = (w[:-1] + w[1:]) / 2 + pad - np.diff(x)
        if (need <= 1e-9).all():
            break
        move = np.maximum(need, 0) / 2
        x[1:] += move
        x[:-1] -= move
    out = np.empty(len(x))
    out[order] = x
    return out


def save(c, name):
    OUT.mkdir(exist_ok=True)
    c.fig.savefig(OUT / f'{name}.png', dpi=300)
    print(f'scratch/figures/{name}.png', flush=True)


def parts_of(state):
    """混合モデルの状態の名前から，微小亀裂の並び [(密度, 中身), ...]．"""
    return [(mixed.SMALL_DENSITY * share, filling) for share, filling in mixed.STATES[state]]


# ---- 状態ごとの母岩の速度と，変化の向き ---------------------------------------------------------------------------------

def states_figure():
    """母岩（微小亀裂を平均として含めた岩石）の速度を，微小亀裂の状態ごとに数直線の上に並べ，比べた組を矢印で示す．

    上は S波，下は P波．横軸は，クラックのない岩石の速度に対する比．右へ行くほど速い．矢印は変化の前から後へ向く．
    """
    level = {name: states.speeds(parts_of(name)) for name in mixed.STATES}
    c = Canvas(17.0, 13.0)
    fig = c.fig
    left, width, low, high = 6.6, 8.6, 0.80, 1.01
    place = lambda v: left + (v - low) / (high - low) * width
    lanes = [(pair, PAIR_NAME[pair], PAIR_COLOUR[pair], True) for pair in PAIRS]
    lanes += [(('none', kind), f'no cracks @~\\256@~ {text} cracks appear', GREY, False)
              for kind, text in (('liquid', 'liquid-filled'), ('gas', 'gas-filled'), ('dry', 'dry'))]
    step, block = 0.38, 5.9
    for row, (wave, title) in enumerate((('S', 'S-wave speed of the matrix'), ('P', 'P-wave speed of the matrix'))):
        k = 'PS'.index(wave)
        ratio = {name: level[name][k] / level['none'][k] for name in level}
        base = 13.0 - 0.4 - row * block                      # この段の見出しの高さ
        line = base - 1.05                                   # 状態の印を並べる高さ
        page = c.page()
        c.write(0.3, base, f'({"ab"[row]}) {title}', 8.5)
        fig.plot(x=[place(low), place(high)], y=[line, line], pen=f'0.6p,{INK}', **page)
        for v in np.arange(0.80, 1.0001, 0.01):
            major = abs(v * 20 - round(v * 20)) < 1e-6
            fig.plot(x=[place(v)] * 2, y=[line, line - (0.12 if major else 0.07)], pen=f'0.5p,{INK}', **page)
            if major:
                c.write(place(v), line - 0.3, f'{v:.2f}', 7.5, 'CM')
        shown = ('none', 'liquid', 'gas', 'dry')
        words = [STATE_NAME[name].replace(' (C = 1)', '') for name in shown]
        marks = [place(ratio[name]) for name in shown]
        at = spread_labels(marks, [0.135 * len(word) for word in words])       # 名前は，重ならないように左右へ寄せる
        for name, word, x, label in zip(shown, words, marks, at):
            fig.plot(x=[x, label], y=[line + 0.1, line + 0.3], pen=f'0.3p,{GREY}', **c.page())
            fig.plot(x=[x], y=[line], style='c0.24c', fill=STATE_COLOUR[name], pen='0.5p,white', **c.page())
            c.write(label, line + 0.72, word, 7.5, 'CM')
            c.write(label, line + 0.44, f'{ratio[name]:.3f}', 7, 'CM', colour='#555555')
        c.write(place(high) + 0.12, line + 0.02, 'faster', 7.5, 'ML', colour='#555555')
        fig.plot(data=[[place(high) + 0.12, line - 0.28, place(high) + 0.95, line - 0.28]], style=ARROW, pen=f'0.7p,{GREY}',
                 fill=GREY, **c.page())
        for i, ((first, second), text, colour, computed) in enumerate(lanes):
            y = line - 0.78 - step * i - (0.16 if not computed else 0.0)
            x0, x1 = place(ratio[first]), place(ratio[second])
            fig.plot(x=[place(low), place(high)], y=[y, y], pen='0.25p,#e4e4e4', **c.page())
            fig.plot(data=[[x0, y, x1, y]], style=ARROW, pen=f'1.1p,{colour}', fill=colour, **c.page())
            fig.plot(x=[x0], y=[y], style='c0.09c', fill=colour, **c.page())
            c.write(left - 0.25, y, text, 7.5, 'MR', colour=INK if computed else '#555555')
            change = (ratio[second] / ratio[first] - 1) * 100
            c.write(max(x0, x1) + 0.14, y, f'{signed(change)} %', 7.5, 'ML', colour=INK if computed else '#555555')
    c.write(0.3, 0.72, 'Horizontal axis: speed / speed in rock without cracks.  Arrows point from the state before to the state after.', 7.5)
    c.write(0.3, 0.36, 'Coloured arrows: pairs whose waveforms were computed.  Grey arrows: theory only (not computed as waveforms).', 7.5)
    save(c, 'states')


# ---- 計算で仮定した構造 -------------------------------------------------------------------------------------------------

def segments(d):
    """クラックを線分の並びにする（切れ目に nan を入れる）．"""
    reach_x, reach_z = d['crack_half_length'] * np.cos(d['crack_angle']), d['crack_half_length'] * np.sin(d['crack_angle'])
    blank = np.full(len(reach_x), np.nan)
    return (np.column_stack([d['crack_x'] - reach_x, d['crack_x'] + reach_x, blank]).ravel(),
            np.column_stack([d['crack_z'] - reach_z, d['crack_z'] + reach_z, blank]).ravel())


def receiver_b(d, ring=1):
    """波形を示す観測点（距離 12 の円の上で，S波が強く出る方位にいちばん近い点）の番号．"""
    azimuth = np.radians(sf.shown_receivers()['B'])
    on = np.flatnonzero(d['ring'] == ring)
    return on[np.argmin(np.abs(np.angle(np.exp(1j * (np.arctan2(d['z'][on], d['x'][on]) - azimuth)))))]


def model_figure(zoom=14.0):
    """2 つの計算で仮定した構造．上：微小亀裂の直接計算，下：混合モデル．左は全体，右は震源のまわり（同じ縮尺）．"""
    small = np.load(micro.OUT / f'dry_{RADIUS:g}{TAG}.npz')
    large = np.load(mixed.OUT / f'dry_{mixed.SEED}.npz')
    turn = np.linspace(0, 2 * np.pi, 361)
    size, left, right, low = 6.6, 1.3, 9.4, 2.55
    high = low + size + 2.75
    c = Canvas(17.0, high + size + 0.6)
    fig = c.fig
    dark = '#2f3b4a'
    per_a = size / (2 * zoom)                                           # 拡大図で，長さ a が紙の上で何 cm か
    omega = {band: summary.CENTRE[band] for band in fl.BANDS}
    matrix_s = states.speeds(parts_of('dry'))[1]

    def scale(x, y, length, text):
        """拡大図と同じ縮尺の，長さの見本．"""
        page = c.page()
        fig.plot(x=[x, x + length * per_a], y=[y, y], pen=f'1.2p,{INK}', **page)
        for end in (x, x + length * per_a):
            fig.plot(x=[end, end], y=[y - 0.07, y + 0.07], pen=f'0.6p,{INK}', **page)
        c.write(x + length * per_a + 0.15, y, text, 7.5)

    # (a) 微小亀裂の並びの全体
    edge = RADIUS + 6.0
    c.move(left, high)
    view = dict(region=[-edge, edge, -edge, edge], projection=f'X{size}c')
    fig.basemap(frame=['WSrt', 'xa40f10+lx / a', 'ya40f10+lz / a'], **view)
    fig.plot(x=RADIUS * np.cos(turn), y=RADIUS * np.sin(turn), pen=f'0.5p,{GREY},3_2:0', **view)
    fig.plot(x=segments(small)[0], y=segments(small)[1], pen=f'0.3p,{dark}', **view)
    fig.plot(x=small['x'], y=small['z'], style='c0.045c', fill=ACCENT, **view)
    fig.plot(x=[-zoom, zoom, zoom, -zoom, -zoom], y=[-zoom, -zoom, zoom, zoom, -zoom], pen=f'0.6p,{INK},3_2:0', **view)
    fig.plot(x=[0], y=[0], style='a0.3c', fill=ACCENT, pen=f'0.4p,{INK}', **view)
    heading(fig, f'(a) Microcracks alone: {len(small["crack_x"])} cracks')
    # (b) その震源のまわり
    c.move(right, high)
    view = dict(region=[-zoom, zoom, -zoom, zoom], projection=f'X{size}c')
    fig.basemap(frame=['WSrt', 'xa4f1+lx / a', 'ya4f1+lz / a'], **view)
    fig.plot(x=10 * np.cos(turn), y=10 * np.sin(turn), pen=f'0.5p,{GREY},1_1.5:0', **view)
    fig.plot(x=segments(small)[0], y=segments(small)[1], pen=f'1.1p,{dark}', **view)
    near = small['ring'] == 0
    fig.plot(x=small['x'][near], y=small['z'][near], style='i0.17c', fill=INK, pen='0.3p,white', **view)
    fig.plot(x=[0], y=[0], style='a0.38c', fill=ACCENT, pen=f'0.4p,{INK}', **view)
    heading(fig, '(b) Around the source')
    # (c) 混合モデルの全体．母岩（微小亀裂入り）は一様なので，全面に薄い色を敷く
    edge = data.RADIUS + 4.0
    c.move(left, low)
    view = dict(region=[-edge, edge, -edge, edge], projection=f'X{size}c')
    fig.plot(x=[-edge, edge, edge, -edge], y=[-edge, -edge, edge, edge], fill=PAPER, **view)
    fig.plot(x=data.RADIUS * np.cos(turn), y=data.RADIUS * np.sin(turn), pen=f'0.5p,{GREY},3_2:0', **view)
    fig.plot(x=segments(large)[0], y=segments(large)[1], pen=f'0.4p,{dark}', **view)
    placed = large['ring'] >= 0
    fig.plot(x=large['x'][placed], y=large['z'][placed], style='c0.045c', fill=ACCENT, **view)
    fig.plot(x=[-zoom, zoom, zoom, -zoom, -zoom], y=[-zoom, -zoom, zoom, zoom, -zoom], pen=f'0.6p,{INK},3_2:0', **view)
    fig.plot(x=[0], y=[0], style='a0.3c', fill=ACCENT, pen=f'0.4p,{INK}', **view)
    fig.basemap(frame=['WSrt', 'xa20f10+lx / a', 'ya20f10+lz / a'], **view)
    heading(fig, f'(c) Mixed model: {len(large["crack_x"])} dry cracks in the matrix')
    # (d) その震源のまわり
    c.move(right, low)
    view = dict(region=[-zoom, zoom, -zoom, zoom], projection=f'X{size}c')
    fig.plot(x=[-zoom, zoom, zoom, -zoom], y=[-zoom, -zoom, zoom, zoom], fill=PAPER, **view)
    for radius in list(data.RINGS)[:2]:
        fig.plot(x=radius * np.cos(turn), y=radius * np.sin(turn), pen=f'0.5p,{GREY},1_1.5:0', **view)
    fig.plot(x=segments(large)[0], y=segments(large)[1], pen=f'1.1p,{dark}', **view)
    near = (large['ring'] >= 0) & (large['ring'] < 2)
    fig.plot(x=large['x'][near], y=large['z'][near], style='i0.17c', fill=INK, pen='0.3p,white', **view)
    b = receiver_b(large)
    away = np.array([large['x'][b], large['z'][b]]) / np.hypot(large['x'][b], large['z'][b])
    fig.plot(x=[large['x'][b]], y=[large['z'][b]], style='i0.27c', fill=ACCENT, pen=f'0.4p,{INK}', **view)
    fig.text(x=large['x'][b], y=large['z'][b], text='B', font=f'8p,{FONT}-Bold,{INK}', justify='CM', fill='white@15',
             offset='{:.2f}c/{:.2f}c'.format(*(0.36 * away)), clearance='0.03c/0.03c', **view)
    fig.plot(x=[0], y=[0], style='a0.38c', fill=ACCENT, pen=f'0.4p,{INK}', **view)
    fig.basemap(frame=['WSrt', 'xa4f1+lx / a', 'ya4f1+lz / a'], **view)
    heading(fig, '(d) Around the source')
    # 上の段の説明と，長さの見本
    row = high - 1.2
    c.key(left, row, 'source', style='a0.32c', fill=ACCENT, pen=f'0.4p,{INK}', length=0.3, size=7.5)
    c.key(left + 1.55, row, f"receivers (r = {', '.join(f'{r:g}' for r in micro.RINGS)} a)", style='c0.07c', fill=ACCENT,
          length=0.3, size=7.5)
    c.key(left, row - 0.4, f'edge of the cracked region (r = {RADIUS:g} a); crack length 2 a', pen=f'0.5p,{GREY},3_2:0', length=0.6, size=7.5)
    c.key(left, row - 0.8, 'area shown in (b)', pen=f'0.6p,{INK},3_2:0', length=0.6, size=7.5)
    wavelength = 2 * np.pi * UNIT.vs / micro.CENTRE
    scale(right, row, wavelength, f'S wavelength, {wavelength:.0f} a')
    scale(right, row - 0.4, 2.0, 'crack length, 2 a')
    c.write(right + 3.1, row - 0.4, 'Circle: r = 10 a', 7.5)
    c.write(right, row - 0.8, f'Wavelengths at the band centre in rock without cracks; P, {wavelength * UNIT.vp / UNIT.vs:.0f} a.', 7.5)
    # 下の段の説明と，長さの見本
    row = low - 1.2
    c.key(left, row, 'matrix: rock with microcracks of length 0.02 a,', band=PAPER, length=0.6, size=7.5)
    c.write(left + 0.75, row - 0.36, 'not drawn; they set its P and S speeds only', 7.5)
    c.key(left, row - 0.76, f"receivers (r = {', '.join(f'{r:g}' for r in data.RINGS)} a);  cracks within r = {data.RADIUS:g} a",
          style='c0.07c', fill=ACCENT, length=0.3, size=7.5)
    c.key(left, row - 1.14, 'B: receiver whose waveforms are shown', style='i0.27c', fill=ACCENT, pen=f'0.4p,{INK}', length=0.3, size=7.5)
    c.write(right, row, 'S wavelength in the matrix (microcracks dry):', 7.5)
    x = right
    for band in fl.BANDS:
        length = 2 * np.pi * matrix_s / omega[band]
        scale(x, row - 0.4, length, f'{BAND_NAME[band].split()[0]}, {length:.1f} a')
        x += length * per_a + 1.95
    scale(right, row - 0.8, 2.0, 'crack length, 2 a')
    c.write(right + 3.1, row - 0.8, 'Circles: r = 6 a and 12 a', 7.5)
    c.write(right, row - 1.18, 'Cracks, source and receivers: layout 1 of the earlier 2-D runs.', 7.5)
    save(c, 'model')


# ---- 微小亀裂の直接計算の波形 -------------------------------------------------------------------------------------------

MICRO_STATES = ('none', 'liquid', 'gas', 'dry')            # 描く順（あとのものが上に重なる）


def micro_waves(state, source):
    """(時刻, 解析信号（成分, 観測点, 時刻）, 方位, 円の番号)．state が 'none' なら散乱体のない場合．"""
    d = np.load(micro.OUT / f'{"dry" if state == "none" else state}_{RADIUS:g}{TAG}.npz')
    k = list(micro.SOURCES).index(source)
    when = np.arange(0.0, micro.WINDOW - 20.0, 0.5)
    spectra = d['incident'][:, k] if state == 'none' else (d['incident'] + d['scattered'])[:, k]
    return when - micro.DELAY, micro.signal(spectra, d['omega'], when), np.arctan2(d['z'], d['x']), d['ring']


def micro_figure():
    """微小亀裂だけの群の波形．(a) 円周で平均した P波，(b) 同じく S波，(c) 円周で平均した包絡線（距離 40）．"""
    c = Canvas(17.0, 13.2)
    fig = c.fig
    rings = list(micro.RINGS)
    shown = (20.0, 40.0, 60.0)
    width, tall, left, gap, top = 7.0, 5.2, 1.3, 1.25, 7.25
    swing = 0.42
    labels = []
    for column, (kind, source, title, span) in enumerate((('P', 'explosion', 'P wave (explosion, radial)', (-60.0, 120.0)),
                                                          ('S', 'couple', 'S wave (shear source, transverse)', (-60.0, 150.0)))):
        c.move(left + column * (width + gap), top)
        view = dict(region=[*span, -0.65, len(shown) - 0.35], projection=f'X{width}c/{tall}c')
        fig.basemap(frame=['wSrt', 'xa40f10+lTime (a / S-wave speed)'], **view)
        heading(fig, f'({"ab"[column]}) {title}, mean over each circle')
        found = {state: micro_waves(state, source) for state in MICRO_STATES}
        time = found['none'][0]
        keep = (time >= span[0]) & (time <= span[1])
        for row, r in enumerate(shown):
            on = found['none'][3] == rings.index(r)
            mean = {state: micro_an.stack(time, w.real, angle, on, kind) for state, (_, w, angle, _) in found.items()}
            top_value = np.abs(mean['none']).max()
            for state in MICRO_STATES:
                fig.plot(x=time[keep], y=row + swing * mean[state][keep] / top_value,
                         pen=f"{0.7 if state == 'none' else 0.8}p,{STATE_COLOUR[state]}", **view)
            labels.append((left + column * (width + gap) - 0.12, top + tall * (row + 0.65) / len(shown), f'r = {r:g} a'))
    for x, y, text in labels:
        c.write(x, y, text, 7.5, 'MR')
    # (c) 包絡線
    c.move(left, 1.85)
    span, floor = (-60.0, 285.0), 1e-5
    wide = 2 * width + gap
    view = dict(region=[*span, floor, 3.0], projection=f'X{wide}c/3.4cl')
    found = {state: micro_waves(state, 'couple') for state in MICRO_STATES}
    time = found['none'][0]
    keep = (time >= span[0]) & (time <= span[1])
    on = found['none'][3] == rings.index(40.0)
    power = {state: np.sum(np.abs(w[:, on]) ** 2, axis=0).mean(axis=0) for state, (_, w, _, _) in found.items()}
    fig.plot(x=[120, span[1], span[1], 120], y=[floor, floor, 3.0, 3.0], fill=PAPER, **view)
    for state in MICRO_STATES:
        sf.curve(fig, view, time[keep], power[state][keep] / power['none'].max(), f"{0.7 if state == 'none' else 0.9}p,{STATE_COLOUR[state]}", floor / 100)
    fig.basemap(frame=['WSrt', 'xa40f10+lTime (a / S-wave speed)', 'ya1p+lMean-square velocity'], **view)
    heading(fig, '(c) Envelope: shear source, mean over the circle r = 40 a (two components), divided by its peak without cracks')
    fig.text(x=202, y=0.6, text='later arrivals: windows used for the stretching', font=f'7.5p,{FONT},{INK}', justify='CM', **view)
    x = left
    for state in ('none', 'dry', 'gas', 'liquid'):
        c.key(x, 0.62, STATE_NAME[state] + ('' if state == 'none' else ' cracks'), pen=f'1p,{STATE_COLOUR[state]}', length=0.6, size=7.5)
        x += 3.9 if state != 'none' else 2.6
    c.write(left, 0.24, f'Time 0: centre of the source pulse.  Band: ka = 0.13@~\\055@~0.38; S wavelength {np.pi / micro.CENTRE:.1f} times the crack length.  One layout.', 7.5)
    save(c, 'micro')


# ---- 混合モデルの波形 ---------------------------------------------------------------------------------------------------

def mixed_waves(state, band, source, plain=False):
    """(時刻, 解析信号（成分, 観測点, 時刻）, 方位, 円の番号)．plain は，波長と同程度のクラックのない場合（母岩だけ）．"""
    d = np.load(mixed.OUT / f'{state}_{mixed.SEED}.npz')
    k = list(data.SOURCES).index(source)
    w = fl.weight(d['omega'], band)
    used = w > 0
    when = np.arange(0.0, data.WINDOW - 2.0, fl.STEP)
    spectra = d['incident'][used, k] if plain else (d['incident'] + d['scattered'])[used, k]
    return when - fl.DELAY[band], data.signal(spectra, d['omega'][used], w[used], when, fl.DELAY[band]), np.arctan2(d['z'], d['x']), d['ring']


WAVE_STATES = (('dry', 'before: microcracks dry', INK), ('liquid20', 'after: a fifth liquid-filled (faster)', sf.COLOUR['liquid']),
               ('dry11', 'after: 10 % more dry microcracks (slower)', sf.COLOUR['dry']))
ZOOMS = ((10.5, 18.5), (26.0, 34.0), (46.0, 54.0))


def waves_figure(band='middle', source='couple'):
    """混合モデルの波形と包絡線．(a) 観測点 B の横成分の全体，(b–d) 時間を拡大して，変化の前後を重ねる，(e) 円周で平均した包絡線．"""
    c = Canvas(17.0, 14.1)
    fig = c.fig
    left, wide = 1.3, 14.9
    found = {state: mixed_waves(state, band, source) for state in ('dry', 'liquid20', 'dry11', 'gas', 'liquid')}
    plain = mixed_waves('dry', band, source, plain=True)
    time, _, angle, where = found['dry']
    b = receiver_b(np.load(mixed.OUT / f'dry_{mixed.SEED}.npz'))
    across = lambda w: (-w[0, b] * np.sin(angle[b]) + w[1, b] * np.cos(angle[b])).real
    trace = {state: across(w) for state, (_, w, _, _) in found.items()}
    top_value = np.abs(trace['dry']).max()
    # (a) 全体
    span = (-4.0, 58.0)
    c.move(left, 10.95)
    view = dict(region=[*span, -1.15, 1.15], projection=f'X{wide}c/2.3c')
    for lo, hi in ZOOMS:
        fig.plot(x=[lo, hi, hi, lo], y=[-1.15, -1.15, 1.15, 1.15], fill=PAPER, **view)
    keep = (time >= span[0]) & (time <= span[1])
    fig.plot(x=time[keep], y=trace['dry'][keep] / top_value, pen=f'0.7p,{INK}', **view)
    fig.basemap(frame=['wSrt', 'xa10f2+lTime (a / S-wave speed)'], **view)
    heading(fig, f'(a) Receiver B (r = 12 a), transverse component, {BAND_NAME[band]}, shear source: before the change')
    for k, (lo, hi) in enumerate(ZOOMS):
        fig.text(x=(lo + hi) / 2, y=0.93, text=f'({"bcd"[k]})', font=f'7.5p,{FONT},{INK}', justify='CM', **view)
    # (b–d) 拡大
    width, gap = 4.55, 0.625
    for k, (lo, hi) in enumerate(ZOOMS):
        c.move(left + k * (width + gap), 6.75)
        inside = (time >= lo) & (time <= hi)
        peak = np.abs(trace['dry'][inside]).max()
        view = dict(region=[lo, hi, -1.45, 1.45], projection=f'X{width}c/2.9c')
        fig.basemap(frame=['wSrt', 'xa2f1' + ('+lTime (a / S-wave speed)' if k == 1 else '')], **view)
        for state, _, colour in WAVE_STATES[::-1]:
            fig.plot(x=time[inside], y=trace[state][inside] / peak, pen=f"{0.9 if state == 'dry' else 0.8}p,{colour}", **view)
        heading(fig, f'({"bcd"[k]}) ' + ('Direct S wave' if k == 0 else f'Lapse time {lo:g}@~\\055@~{hi:g}'))
    # (e) 包絡線
    c.move(left, 1.85)
    floor = 3e-3
    view = dict(region=[*span, floor, 3.0], projection=f'X{wide}c/2.5cl')
    on = where == 1
    power = {state: np.sum(np.abs(w[:, on]) ** 2, axis=0).mean(axis=0) for state, (_, w, _, _) in found.items()}
    bare = np.sum(np.abs(plain[1][:, on]) ** 2, axis=0).mean(axis=0)
    sf.curve(fig, view, time[keep], bare[keep] / bare.max(), f'0.7p,{GREY}', floor / 100)
    for state, colour, pen in (('liquid', PAIR_COLOUR['dry', 'liquid'], '0.9p'), ('gas', PAIR_COLOUR['dry', 'gas'], '0.9p'), ('dry', INK, '0.8p')):
        sf.curve(fig, view, time[keep], power[state][keep] / bare.max(), f'{pen},{colour}', floor / 100)
    fig.basemap(frame=['WSrt', 'xa10f2+lTime (a / S-wave speed)', 'ya1p+lMean-square velocity'], **view)
    heading(fig, '(e) Envelope: mean over the circle r = 12 a (two components)')
    # 説明
    x = left
    for state, text, colour in WAVE_STATES:
        c.key(x, 5.75, text, pen=f'0.9p,{colour}', length=0.5, size=7.5)
        x += 0.8 + 0.132 * len(text)
    c.write(left, 5.37, '(b) to (d): each panel is scaled to the peak of the trace before the change within the panel.', 7.5)
    x = left
    for text, colour in (('microcracks dry', INK), ('all gas-filled', PAIR_COLOUR['dry', 'gas']), ('all liquid-filled', PAIR_COLOUR['dry', 'liquid']),
                         ('matrix only (no wavelength-scale cracks)', GREY)):
        c.key(x, 0.72, text, pen=f'0.9p,{colour}', length=0.5, size=7.5)
        x += 0.95 + 0.132 * len(text)
    c.write(left, 0.34, '(e): divided by the peak of the matrix-only curve.  Time 0: centre of the source pulse.  Wavelength-scale cracks: dry in every state.', 7.5)
    save(c, 'waves')


# ---- 混合モデルの速度変化 -----------------------------------------------------------------------------------------------

CODA_WINDOWS = ((32.0, 40.0), (40.0, 48.0), (48.0, 56.0))
SOURCE_NAME = {'explosion': 'explosion', 'force': 'single force', 'couple': 'shear source'}
MEASURED = {('dry', 'liquid'): ('low',)}                  # 相関が低すぎて測れない帯域を除く組．ほかは 3 帯域とも使う


def results():
    """表を読む．(窓ごとの行, {(前, 後, 帯域): 理論の行}, 傾きの行)．"""
    return table.read(table.TABLE), {(r['first'], r['second'], r['band']): r for r in table.read(table.THEORY)}, table.read(table.RATES)


def dvv_figure():
    """混合モデルの dv/v．(a) 6 つの組の，直達波とコーダの dv/v を，母岩の S波の速度変化で割って並べる，(b, c) 経過時間による違い．"""
    import pygmt
    rows, theory, _ = results()
    c = Canvas(17.0, 15.1)
    fig = c.fig
    left, width, low, high = 5.6, 8.9, 0.8, 3.2
    step, first_row = 0.95, 13.35
    place = lambda v: left + (v - low) / (high - low) * width
    page = c.page()
    c.write(0.3, 14.75, '(a) Velocity change divided by the S-speed change of the matrix: direct waves and coda', 8.5)
    foot = first_row - step * (len(PAIRS) - 0.5)
    level = {name: states.speeds(parts_of(name)) for name in mixed.STATES}
    for k, pair in enumerate(PAIRS):
        y = first_row - step * k
        th = theory[(*pair, 'middle')]
        unit = th['matrix_S']
        colour = PAIR_COLOUR[pair]
        page = c.page()
        if k % 2 == 0:
            fig.plot(x=[0.25, 16.75, 16.75, 0.25], y=[y - step / 2, y - step / 2, y + step / 2, y + step / 2], fill='#f7f6f3', **page)
        fig.plot(x=[place(1.0)] * 2, y=[y - step / 2, y + step / 2], pen=f'0.6p,{GREY}', **page)
        fig.plot(x=[place(th['matrix_P'] / unit)] * 2, y=[y - 0.38, y + 0.38], pen=f'0.6p,{GREY}', **page)
        fig.plot(x=[place(th['mixed'] / unit)] * 2, y=[y - 0.38, y + 0.02], pen=f'1.4p,{INK}', **page)
        if k == 0:
            for value, text in ((1.0, 'S'), (th['mixed'] / unit, 'mixed'), (th['matrix_P'] / unit, 'P')):
                c.write(place(value), y + step / 2 + 0.17, text, 7.5, 'CM')
        direct = summary.read(*pair)
        for kind, mark in (('S', 'c0.15c'), ('P', 's0.16c')):
            values = [direct[band]['direct'][kind, r][0] / 100 / unit for band in ('middle', 'high') for r in (6.0, 12.0)]
            fig.plot(x=[place(v) for v in values], y=[y + 0.24] * len(values), style=mark, pen=f'0.8p,{colour}', fill='white', **c.page())
        for i, source in enumerate(('explosion', 'force', 'couple')):
            values = [r['dvv'] / unit for r in rows if (r['first'], r['second']) == pair and r['source'] == source
                      and r['band'] in MEASURED.get(pair, tuple(fl.BANDS)) and (r['start'], r['end']) in CODA_WINDOWS]
            height = y - 0.05 - 0.13 * i
            fig.plot(x=[place(min(values)), place(max(values))], y=[height, height], pen=f'2.4p,{colour}', **c.page())
        change = [100 * (level[pair[1]][i] / level[pair[0]][i] - 1) for i in (0, 1)]
        c.write(left - 0.3, y + 0.16, PAIR_NAME[pair], 7.5, 'MR')
        c.write(left - 0.3, y - 0.2, f'matrix: S {signed(change[1])} %, P {signed(change[0])} %', 7, 'MR', colour='#555555')
    page = c.page()
    axis = foot
    fig.plot(x=[place(low), place(high)], y=[axis, axis], pen=f'0.6p,{INK}', **page)
    for v in np.arange(0.8, 3.2001, 0.1):
        major = abs(v * 5 - round(v * 5)) < 1e-6
        fig.plot(x=[place(v)] * 2, y=[axis, axis - (0.12 if major else 0.07)], pen=f'0.5p,{INK}', **page)
        if major:
            c.write(place(v), axis - 0.3, f'{v:.1f}', 7.5, 'CM')
    c.write(place((low + high) / 2), axis - 0.68, 'dv/v divided by the S-speed change of the matrix', 8, 'CM')
    key = axis - 1.25
    c.key(0.5, key, 'S: S-speed change of the matrix (= 1)', pen=f'0.6p,{GREY}', length=0.4, size=7.5)
    c.key(6.2, key, 'P: P-speed change of the matrix', pen=f'0.6p,{GREY}', length=0.4, size=7.5)
    c.key(11.3, key, 'mixed: time-weighted mean of P and S', pen=f'1.4p,{INK}', length=0.4, size=7.5)
    c.key(0.5, key - 0.4, 'measured, direct S wave', style='c0.15c', pen=f'0.8p,{INK}', fill='white', length=0.3, size=7.5)
    c.key(4.4, key - 0.4, 'measured, direct P wave  (both: middle and high bands, r = 6 a and 12 a)', style='s0.16c', pen=f'0.8p,{INK}',
          fill='white', length=0.3, size=7.5)
    c.key(0.5, key - 0.8, 'measured, coda: range over the bands, lapse times 32@~\\055@~56 and r = 12 a, 18 a.  Bars from the top: explosion, single force, shear source',
          pen=f'2.4p,{INK}', length=0.4, size=7.5)
    c.write(0.5, key - 1.18, 'Dry @~\\256@~ all liquid-filled: coda from the low band only (correlation too low in the other bands).', 7.5)
    # (b, c) 経過時間による違い
    shades = {('dry', 'liquid20'): sf.SHADES['liquid'], ('dry', 'dry11'): sf.SHADES['dry']}
    panel_w, panel_h, base = 6.0, 3.3, 1.55
    labels = []
    for column, (pair, span, ticks) in enumerate(((('dry', 'liquid20'), (1.0, 3.7), 'a0.5f0.1'), (('dry', 'dry11'), (-2.0, -1.0), 'a0.2f0.1'))):
        x0 = 1.45 + column * (panel_w + 2.5)
        c.move(x0, base)
        view = dict(region=[0, 58, *span], projection=f'X{panel_w}c/{panel_h}c')
        with pygmt.config(MAP_LABEL_OFFSET='7p'):
            fig.basemap(frame=['WSrt', 'xa10f2+lLapse time (a / S-wave speed)', f'y{ticks}+ldv/v (%)'], **view)
        th = theory[(*pair, 'middle')]
        for value, pen in ((th['matrix_S'], f'0.6p,{GREY}'), (th['matrix_P'], f'0.6p,{GREY}'), (th['mixed'], f'1.4p,{INK}')):
            fig.plot(x=[0, 58], y=[100 * value] * 2, pen=pen, **view)
        direct = summary.read(*pair)['middle']['direct']
        for kind, mark, speed in (('S', 'c0.17c', th['speed_S']), ('P', 's0.18c', th['speed_P'])):
            for r in (6.0, 12.0):
                value, error, _ = direct[kind, r]
                when = r / speed
                fig.plot(x=[when, when], y=[value - error, value + error], pen=f'0.7p,{INK}', **view)
                fig.plot(x=[when], y=[value], style=mark, pen=f'0.8p,{INK}', fill='white', **view)
        def series(band, source):
            found = {}
            for r in rows:
                if (r['first'], r['second'], r['band'], r['source']) == (*pair, band, source) and r['end'] - r['start'] < 9:
                    found.setdefault((r['start'] + r['end']) / 2, []).append(100 * r['dvv'])
            when = np.array(sorted(found))
            return when, np.array([np.mean(found[w]) for w in when])
        for band, shade in zip(fl.BANDS, shades[pair][:3]):
            when, value = series(band, 'couple')
            fig.plot(x=when, y=value, pen=f'1p,{shade}', **view)
            fig.plot(x=when, y=value, style='c0.13c', fill=shade, pen='0.3p,white', **view)
        for source, dash in (('explosion', '4_2:0'), ('force', '1_1.5:0')):
            when, value = series('middle', source)
            fig.plot(x=when, y=value, pen=f'0.9p,{shades[pair][1]},{dash}', **view)
        heading(fig, f'({"bc"[column]}) {PAIR_NAME[pair][0].upper() + PAIR_NAME[pair][1:]}: by lapse time')
        for value, text in ((th['matrix_S'], 'S'), (th['matrix_P'], 'P'), (th['mixed'], 'mixed')):
            labels.append((x0 + panel_w + 0.1, base + panel_h * (100 * value - span[0]) / (span[1] - span[0]), text))
    for x, y, text in labels:
        c.write(x, y, text, 7.5)
    c.key(1.45, 0.42, 'shear source: low, middle, high band (dark to light)', pen=f'1p,{INK}', length=0.45, size=7.5)
    # 説明は黒で書き，線の種類だけを示す
    c.key(8.75, 0.42, 'explosion, middle band', pen=f'0.9p,{INK},4_2:0', length=0.5, size=7.5)
    c.key(12.6, 0.42, 'single force, middle band', pen=f'0.9p,{INK},1_1.5:0', length=0.5, size=7.5)
    c.write(1.45, 0.08, 'Open symbols: direct S (circles) and P (squares) at their arrival times, middle band.  Windows 8 long; mean of r = 12 a and 18 a.', 7.5)
    save(c, 'dvv')


# ---- 混合モデルの相関の低下 ---------------------------------------------------------------------------------------------

def decorrelation_figure(source='couple'):
    """相関の低下．(a–c) 帯域ごとの，経過時間に対する -ln(相関) と見積もり，(d) 低下の速さと，角周波数の 2 乗 × 変化の差の 2 乗．"""
    rows, theory, rates = results()
    c = Canvas(17.0, 15.2)
    fig = c.fig
    width, tall, left, gap_x = 6.5, 4.6, 1.5, 1.75
    spots = {'low': (left, 9.6), 'middle': (left + width + gap_x, 9.6), 'high': (left, 3.45)}
    late = table.LATE
    centre = np.array([(lo + hi) / 2 for lo, hi in late])
    smooth = np.linspace(16.0, 56.0, 81)
    floor, ceiling = 1e-4, 4.0
    for k, band in enumerate(fl.BANDS):
        c.move(*spots[band])
        view = dict(region=[14, 58, floor, ceiling], projection=f'X{width}c/{tall}cl')
        fig.basemap(frame=['WSrt', 'xa10f2+lLapse time (a / S-wave speed)', 'ya1p+l@~\\055@~ln (correlation after stretching)'], **view)
        fig.plot(x=[14, 58, 58, 14], y=[-np.log(0.3), -np.log(0.3), ceiling, ceiling], fill=PAPER, **view)
        ends = []
        for pair in PAIRS:
            th = theory[(*pair, band)]
            pick = [r for r in rows if (r['first'], r['second'], r['band'], r['source']) == (*pair, band, source)]
            mean = lambda key: np.array([np.mean([-np.log(r[key]) for r in pick if (r['start'], r['end']) == w]) for w in late])
            loss, shifted = mean('correlation'), mean('band_only')
            tau = th['exchange_time']
            physics = th['coefficient'] * th['omega2'] * th['gap'] ** 2 * (smooth - tau * (1 - np.exp(-smooth / tau)))
            dash = ',4_2:0' if pair in WHOLE else ''
            model = physics + np.interp(smooth, centre, shifted)
            inside = (model > floor) & (model < ceiling)
            fig.plot(x=smooth[inside], y=model[inside], pen=f'0.9p,{PAIR_COLOUR[pair]}{dash}', **view)
            seen = (loss > floor) & (loss < ceiling)
            fig.plot(x=centre[seen], y=loss[seen], style=f'{PAIR_MARK[pair]}0.19c', fill='white' if pair in WHOLE else PAIR_COLOUR[pair],
                     pen=f'0.8p,{PAIR_COLOUR[pair]}', **view)
            ends.append(loss[-1])
        fig.basemap(frame=['wsrt'], **view)
        heading(fig, f'({"abc"[k]}) {BAND_NAME[band].capitalize()}')
        if band != 'high':
            fig.text(x=57, y=2.3, text='correlation below 0.3', font=f'7p,{FONT},#555555', justify='MR', **view)
    # (d) 低下の速さ
    c.move(left + width + gap_x, 3.45)
    view = dict(region=[1e-5, 0.3, 1e-5, 0.3], projection=f'X{width}cl/{tall}cl')
    fig.basemap(frame=['WSrt', 'xa1p+l@~w@~@+2@+ @~D@~@+2@+   (1 / time@+2@+)', 'ya1p+lRate of decorrelation  (1 / time)'], **view)
    line = np.array([1e-5, 0.3])
    fig.plot(x=np.r_[line, line[::-1]], y=np.r_[0.78 * line, 1.01 * line[::-1]], fill='#c9c8c4', **view)
    fig.plot(x=line, y=0.89 * line, pen=f'0.5p,{INK}', **view)
    marks = {'low': 'c', 'middle': 's', 'high': 't'}
    for r in rates:
        pair = (r['first'], r['second'])
        if r['last'] < 0.3 or r['slope'] <= 0:
            continue
        fig.plot(x=[r['omega2'] * r['gap'] ** 2], y=[r['slope']], style=f"{marks[r['band']]}0.17c", pen=f'0.7p,{PAIR_COLOUR[pair]}',
                 fill='white' if pair in WHOLE else PAIR_COLOUR[pair], **view)
    fig.basemap(frame=['wsrt'], **view)
    heading(fig, '(d) Rate of decorrelation against @~w@~@+2@+ @~D@~@+2@+')
    fig.text(x=2.2e-5, y=0.1, text='grey band: estimate K @~w@~@+2@+ @~D@~@+2@+,', font=f'7p,{FONT},{INK}', justify='ML', **view)
    fig.text(x=2.2e-5, y=0.045, text='K = 0.78 to 1.01 (no free parameter)', font=f'7p,{FONT},{INK}', justify='ML', **view)
    # 説明
    y = 2.05
    for k, pair in enumerate(PAIRS):
        c.key(left + (k % 3) * 5.2, y - 0.4 * (k // 3), PAIR_NAME[pair], style=f'{PAIR_MARK[pair]}0.19c', pen=f'0.8p,{PAIR_COLOUR[pair]}',
              fill='white' if pair in WHOLE else PAIR_COLOUR[pair], length=0.3, size=7.5)
    c.write(left, y - 0.86, '(a) to (c): symbols, measured (shear source, mean of r = 12 a and 18 a); lines, estimate from the P-S exchange time plus the part', 7.5)
    c.write(left, y - 1.2, 'caused only by the shift of the frequency band under stretching.  Dashed, open: all microcracks change.  Shaded: correlation below 0.3.', 7.5)
    c.write(left, y - 1.54, '(d): slope of @~\\055@~ln(correlation) against lapse time, band-shift part removed; circles low, squares middle, triangles high band;', 7.5)
    c.write(left, y - 1.88, 'three sources each.  @~D@~: difference between the relative travel-time changes of P and S.  Left out: correlation below 0.3; one negative slope.', 7.5)
    save(c, 'decorrelation')


# ---- 考え方 -------------------------------------------------------------------------------------------------------------

def concept_figure(band='high', source='couple', pair=('dry', 'liquid20'), window=(48.0, 56.0), shown=(40.0, 56.0)):
    """計算の考え方．(a) 微小亀裂だけを 1 つずつ解く計算，(b) 混合モデル，(c) 変えるもの，(d) 経路ごとに変化が違う理由，(e) 記録から読む量．

    (a) から (d) は模式的で，クラックは計算したものより長く，少ない．(e) は計算した波形である．
    """
    from scipy.interpolate import CubicSpline
    rng = np.random.default_rng(5)
    c = Canvas(17.0, 15.4)
    fig = c.fig
    turn = np.linspace(0, 2 * np.pi, 361)
    dark, faint = '#2f3b4a', '#a9a7a0'

    def scatter(count, centre, radius, apart, hole=0.25, square=False):
        """重ならない位置を count 個選ぶ．square なら正方形の中，そうでなければ円の中．"""
        spots = []
        while len(spots) < count:
            spot = centre + rng.uniform(-radius, radius, 2)
            away = np.hypot(*(spot - centre))
            if away > hole and (square or away < radius - 0.08) and all(np.hypot(*(spot - other)) > apart for other in spots):
                spots.append(spot)
        return np.array(spots)

    def sticks(spots, half, pen):
        tilt = rng.uniform(0, np.pi, len(spots))
        reach = half * np.column_stack([np.cos(tilt), np.sin(tilt)])
        blank = np.full(len(spots), np.nan)
        fig.plot(x=np.column_stack([spots[:, 0] - reach[:, 0], spots[:, 0] + reach[:, 0], blank]).ravel(),
                 y=np.column_stack([spots[:, 1] - reach[:, 1], spots[:, 1] + reach[:, 1], blank]).ravel(), pen=pen, **c.page())

    def lines(x, y, texts, size=7.5, step=0.36, colour=INK):
        for k, text in enumerate(texts):
            if text:
                c.write(x, y - step * k, text, size, colour=colour)

    # (a) 微小亀裂だけ．クラックを全部解く
    c.write(0.3, 15.05, '(a) Model 1: microcracks alone, every crack solved', 8.5)
    centre, radius = np.array([2.4, 12.7]), 2.05
    fig.plot(x=centre[0] + radius * np.cos(turn), y=centre[1] + radius * np.sin(turn), fill='white', pen=f'0.5p,{GREY},3_2:0', **c.page())
    sticks(scatter(260, centre, radius, 0.16, 0.2), 0.05, f'0.7p,{dark}')
    for share in (0.25, 0.5, 0.75):
        fig.plot(x=centre[0] + share * radius * np.cos(turn), y=centre[1] + share * radius * np.sin(turn), pen=f'0.5p,{GREY},1_1.5:0',
                 **c.page())
    fig.plot(x=[centre[0]], y=[centre[1]], style='a0.38c', fill=ACCENT, pen=f'0.4p,{INK}', **c.page())
    wavelength = 2 * np.pi / 0.25 * radius / RADIUS                     # 帯域の中心（k a = 0.25）の S波の波長を，図の縮尺で
    lines(4.8, 14.35, ('2004 cracks of length 2 a', 'within r = 80 a'))
    page = c.page()
    fig.plot(x=[4.8, 4.8 + wavelength], y=[13.4, 13.4], pen=f'1.2p,{INK}', **page)
    for x in (4.8, 4.8 + wavelength):
        fig.plot(x=[x, x], y=[13.32, 13.48], pen=f'0.8p,{INK}', **page)
    c.write(4.8 + wavelength + 0.15, 13.4, 'S wavelength, 25 a', 7.5)
    c.write(4.8, 13.0, '= 12.6 crack lengths', 7.5)
    lines(4.8, 12.5, ('boundary integral method:', 'all cracks act on each other'))
    lines(4.8, 11.65, ('read: P and S speeds,', 'later arrivals'))
    lines(4.8, 10.95, ('sketch: cracks drawn longer', 'and fewer than computed'), colour='#555555')
    # (b) 混合モデル．波長と同程度のクラックだけを解き，微小亀裂は母岩の速度に入れる
    c.write(8.4, 15.05, '(b) Model 2: wavelength-scale cracks in a microcracked matrix', 8.5)
    mid, side, region = np.array([10.45, 12.7]), 2.05, 1.85
    fig.plot(x=mid[0] + side * np.array([-1, 1, 1, -1]), y=mid[1] + side * np.array([-1, -1, 1, 1]), fill=PAPER, **c.page())
    sticks(scatter(520, mid, side - 0.04, 0.1, 0.0, square=True), 0.028, f'0.45p,{faint}')
    fig.plot(x=mid[0] + region * np.cos(turn), y=mid[1] + region * np.sin(turn), pen=f'0.5p,{GREY},3_2:0', **c.page())
    spots = scatter(30, mid, region, 0.44, 0.3)
    sticks(spots, 0.19, f'1.1p,{dark}')
    outer = 1.1
    for share in (0.5, 1.0):
        fig.plot(x=mid[0] + share * outer * np.cos(turn), y=mid[1] + share * outer * np.sin(turn), pen=f'0.5p,{GREY},1_1.5:0', **c.page())
    angles = np.radians(np.arange(12) * 30.0 + 8.0)
    stations = mid + outer * np.column_stack([np.cos(angles), np.sin(angles)])

    def near(x, y):
        return spots[np.argmin(np.hypot(*(spots - mid - [x, y]).T))]

    def clearance(station):
        way = station - mid
        share = np.clip((spots - mid) @ way / (way @ way), 0, 1)
        return np.hypot(*(spots - mid - share[:, None] * way).T).min()

    clear = stations[np.argmax([clearance(station) for station in stations])]
    fig.plot(x=[mid[0], clear[0]], y=[mid[1], clear[1]], pen=f'0.9p,{INK},3_2:0', **c.page())
    last = stations[np.argmin(np.hypot(*(stations - (2 * mid - clear)).T))]
    across = np.array([-(last - mid)[1], (last - mid)[0]]) / outer
    path = np.array([mid, near(*(0.9 * across)), near(*(0.7 * (last - mid) + 1.3 * across)), near(*(1.4 * (last - mid) + 0.4 * across)), last])
    fig.plot(x=path[:, 0], y=path[:, 1], pen=f'0.9p,{ACCENT}', **c.page())
    fig.plot(x=stations[:, 0], y=stations[:, 1], style='i0.2c', fill=INK, pen='0.3p,white', **c.page())
    fig.plot(x=[mid[0]], y=[mid[1]], style='a0.38c', fill=ACCENT, pen=f'0.4p,{INK}', **c.page())
    lines(12.8, 14.35, ('dark: 500 cracks, length 2 a,', 'about a wavelength long;', 'dry, solved one by one,', 'the same before and after', '',
                        'grey: microcracks, 0.02 a;', 'too many to solve: replaced', 'by a matrix with lower', 'P and S speeds',
                        '(mean-wave theory)', '', 'only the matrix changes'), step=0.33)
    c.key(0.3, 10.25, 'source', style='a0.32c', fill=ACCENT, pen=f'0.4p,{INK}', length=0.3, size=7.5)
    c.key(1.75, 10.25, 'circles of receivers', pen=f'0.5p,{GREY},1_1.5:0', length=0.55, size=7.5)
    c.key(8.4, 10.25, 'receivers', style='i0.2c', fill=INK, length=0.3, size=7.5)
    c.key(10.2, 10.25, 'direct wave', pen=f'0.9p,{INK},3_2:0', length=0.55, size=7.5)
    c.key(12.6, 10.25, 'wave scattered several times', pen=f'0.9p,{ACCENT}', length=0.55, size=7.5)
    # (c) 変えるもの．微小亀裂の中身と数
    c.write(0.3, 9.6, '(c) What is changed in the microcracks', 8.5)
    inside = {'dry': 'white', 'gas': '#d6f2ec', 'liquid': '#fbdcc9'}
    words = {'dry': ('dry (empty)', 'opening: free'), 'gas': ('gas-filled (C = 1)', 'opening: resisted'), 'liquid': ('liquid-filled', 'opening: none')}
    long, gap, far, aside = 1.7, 0.4, 0.3, 0.38
    edge = 0.5 * gap * np.sqrt(1 - (aside / (long / 2)) ** 2)
    for k, kind in enumerate(('dry', 'gas', 'liquid')):
        spot = np.array([1.45 + 2.65 * k, 8.3])
        fig.plot(data=[[*spot, 0.0, long, gap]], style='e', fill=inside[kind], pen=f'0.9p,{INK}', **c.page())
        if kind != 'liquid':
            for sign in (1, -1):
                base = spot + [-aside, sign * (edge + 0.05)]
                fig.plot(data=[[*base, base[0], base[1] + sign * far]], style='v0.14c+e+h0.3+s', pen=f'0.9p,{INK}', fill=INK, **c.page())
        if kind == 'gas':
            zigzag = 0.06 * np.array([0, 1, -1, 1, -1, 1, -1, 1, 0])
            fig.plot(x=spot[0] - aside + zigzag, y=spot[1] + np.linspace(-edge, edge, len(zigzag)), pen=f"0.8p,{sf.MEDIA_SHADES['gas'][1]}",
                     **c.page())
        for sign in (1, -1):
            base = spot + [aside - sign * 0.25, sign * (edge + 0.12)]
            fig.plot(data=[[*base, base[0] + sign * 0.5, base[1]]], style='v0.14c+e+h0.3+s', pen=f'0.9p,{INK}', fill=INK, **c.page())
        c.write(spot[0], 7.5, words[kind][0], 7.5, 'CM', bold=True)
        c.write(spot[0], 7.15, words[kind][1], 7.5, 'CM')
    fig.plot(data=[[0.5, 6.6, 1.5, 6.6]], style='v0.16c+e+h0.3+s', pen=f'1p,{INK}', fill=INK, **c.page())
    c.write(1.7, 6.6, 'to the right: the matrix gets faster, P more than S', 7.5)
    fig.plot(data=[[1.5, 6.2, 0.5, 6.2]], style='v0.16c+e+h0.3+s', pen=f'1p,{INK}', fill=INK, **c.page())
    c.write(1.7, 6.2, 'to the left: slower', 7.5)
    c.write(0.5, 5.8, 'more cracks with the same filling: slower;  fewer: faster', 7.5)
    # (d) 経路ごとに，P波として進む時間の割合が違う
    c.write(8.4, 9.6, '(d) Each scattered path has its own share of P and S', 8.5)
    shade = {'P': '#6b6f76', 'S': '#d5d4cf'}
    paths = ((('S', 0.30), ('P', 0.07), ('S', 0.33), ('P', 0.06), ('S', 0.24)),
             (('P', 0.14), ('S', 0.20), ('P', 0.15), ('S', 0.22), ('P', 0.12), ('S', 0.17)))
    start, length = 9.55, 5.2
    for k, parts in enumerate(paths):
        y, x = 8.75 - 0.7 * k, start
        for kind, share in parts:
            fig.plot(x=[x, x + share * length - 0.03, x + share * length - 0.03, x], y=[y - 0.15, y - 0.15, y + 0.15, y + 0.15],
                     fill=shade[kind], **c.page())
            x += share * length
        c.write(8.4, y, f'path {k + 1}', 7.5)
        c.write(start + length + 0.15, y, ('little time as P', 'much time as P')[k], 7.5)
    fig.plot(data=[[start, 7.55, start + length, 7.55]], style='v0.16c+e+h0.3+s', pen=f'0.8p,{INK}', fill=INK, **c.page())
    c.write(start + length + 0.15, 7.55, 'travel time', 7.5)
    c.key(8.4, 7.05, 'travelling as P', band=shade['P'], length=0.55, size=7.5)
    c.key(11.3, 7.05, 'travelling as S', band=shade['S'], length=0.55, size=7.5)
    lines(8.4, 6.6, ('time change of a path = P change @~\\264@~ time as P + S change @~\\264@~ time as S',
                     'mean over the paths: dv/v of the coda',
                     'spread among the paths: loss of correlation, which grows',
                     'with lapse time and with frequency'), step=0.36)
    # (e) 記録から読む量．計算した波形（観測点 B，横成分）で，引き伸ばしの前と後を並べる
    time, before, angle, _ = mixed_waves(pair[0], band, source)
    _, after, _, _ = mixed_waves(pair[1], band, source)
    b = receiver_b(np.load(mixed.OUT / f'{pair[0]}_{mixed.SEED}.npz'))
    one = lambda w: (-w[0, b] * np.sin(angle[b]) + w[1, b] * np.cos(angle[b])).real
    first, second = one(before), one(after)
    row = next(r for r in table.read(table.TABLE) if (r['first'], r['second'], r['band'], r['source']) == (*pair, band, source)
               and r['distance'] == 12.0 and (r['start'], r['end']) == window)
    fitted = CubicSpline(time, first)(time * (1 + row['dvv']))
    keep = (time >= shown[0]) & (time <= shown[1])
    top = np.abs(first[keep]).max()
    c.write(0.3, 5.0, f'(e) What is read from the records before and after the change (computed: receiver B, {BAND_NAME[band]}, shear source)', 8.5)
    width = 7.35
    for column, (reference, title) in enumerate(((first, 'Before and after'), (fitted, 'Before, with its time axis compressed by 1 + dv/v, and after'))):
        c.move(0.9 + column * (width + 0.9), 2.2)
        view = dict(region=[*shown, -1.5, 1.5], projection=f'X{width}c/2.1c')
        fig.plot(x=[window[0], window[1], window[1], window[0]], y=[-1.5, -1.5, 1.5, 1.5], fill=PAPER, **view)
        fig.plot(x=time[keep], y=second[keep] / top, pen=f"0.9p,{sf.COLOUR['liquid']}", **view)
        fig.plot(x=time[keep], y=reference[keep] / top, pen=f'0.9p,{INK}', **view)
        fig.basemap(frame=['wSrt', 'xa4f1+lLapse time (a / S-wave speed)'], **view)
        heading(fig, title, 8)
    c.key(0.9, 0.95, 'before: microcracks dry', pen=f'0.9p,{INK}', length=0.5, size=7.5)
    c.key(4.6, 0.95, 'after: a fifth liquid-filled', pen=f"0.9p,{sf.COLOUR['liquid']}", length=0.5, size=7.5)
    c.key(8.9, 0.95, f'window of the values below ({window[0]:g}@~\\055@~{window[1]:g}; all receivers at r = 12 a)', band=PAPER, length=0.5, size=7.5)
    c.write(0.9, 0.55, f"Left: the shift grows with lapse time; the factor that aligns the two records gives dv/v ({signed(100 * row['dvv'], 1)} % here).", 7.5)
    c.write(0.9, 0.2, f"Right: what is left after this stretching is the loss of correlation (correlation {row['correlation']:.2f} here).", 7.5)
    save(c, 'concept')


DRAWINGS = {'concept': concept_figure, 'states': states_figure, 'model': model_figure, 'micro': micro_figure, 'waves': waves_figure, 'dvv': dvv_figure,
            'decorrelation': decorrelation_figure}

if __name__ == '__main__':
    for name in sys.argv[1:] or DRAWINGS:
        DRAWINGS[name]()
