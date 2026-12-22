"""円盤状のクラック（3 次元）のまとめ（docs/disc_cracks.md）の図．PyGMT で描く．

    .venv/bin/python -m validation.disc_figures                 # 全部の図を docs/figures/disc_*.png に書く
    .venv/bin/python -m validation.disc_figures concept envelope  # 名前を挙げた図だけ

図は concept（モデルの概念図），attenuation（減衰．2 次元と 3 次元），transport（輸送平均自由行程と，観測を説明する
のに必要な密度），published（公表された差分計算との比較），waveform（その波形），envelope（3 次元の包絡線），
grid_cells（差分法の格子の上のクラックと，クラック 1 枚の散乱波の波形），grid_accuracy（その精度），
cluster_concept（クラック群の計算の考え方），cluster_model（クラック群とランダム媒質の計算で仮定した構造），
cluster_fillings（クラック群の波形と包絡線．中身 3 通りを並べ，境界積分法と差分法を重ねる），
cluster_media（クラック群とランダム媒質の波形と包絡線）の 12 枚．

図の材料は，validation.disc の結果（results/disc_*.csv．compare と published を先に実行しておく）と，
observations/theory_grid.py の 2 つの表，observations/mean_free_path.csv である．
3 次元の包絡線（envelope）だけはここで計算し（約 1 分），results/disc_envelope.csv に残す．
grid_cells と grid_accuracy には，validation.disc_grid の run と table の結果が要る．
cluster_concept，cluster_fillings，cluster_media には，validation.disc_cluster の exact，grid，table の結果が要る．
図の中の文字は英語にした（validation.synthetic_figures と同じ理由）．
"""
import argparse
import csv
import warnings
from pathlib import Path

import numpy as np

from crackscatter import Dry, Family, Fluid, FluidFilled, KawaharaYamashita, Rock, disc
from validation.synthetic_figures import (ACCENT, COLOUR, EVEN, FAST, FIGURES, FONT, GREY, INK, PAPER, RANDOM_NAMES,
                                          RANDOM_SHADES, RESULTS, SCRATCH, SHADES, SLOW, Canvas, named_ticks, read, ticks)

PALE = {'dry': '#a9cbf3', 'liquid': '#f9bd9c', 'gas': '#9fe3d3'}
NAMES = {'dry': 'dry', 'gas': 'gas-filled (C = 1)', 'liquid': 'liquid-filled'}
ENVELOPE = RESULTS / 'disc_envelope.csv'
SITES = {'メラピ': 'Merapi', 'ベスビオ': 'Vesuvius', '浅間': 'Asama', '霧島・雲仙・磐梯・岩手': 'Kirishima and 3 others',
         'ガレラス': 'Galeras', 'デセプション島': 'Deception Island', 'テネリフェ': 'Tenerife', 'エトナ': 'Etna'}


class Sheet(Canvas):
    def save(self, name, pdf=False):
        FIGURES.mkdir(parents=True, exist_ok=True)
        for kind in ('png', 'pdf') if pdf else ('png',):
            self.fig.savefig(FIGURES / f'disc_{name}.{kind}', dpi=300)
        print(f'docs/figures/disc_{name}.png', flush=True)


def title(fig, text, shift=0.0, lift=0.12):
    fig.text(position='TL', text=text, font=f'8.5p,{FONT},{INK}', justify='BL', offset=f'{shift}c/{lift}c', no_clip=True)


# ---------------------------------------------------------------- 概念図

def concept(pdf=False):
    """(a) 向きがランダムな円盤状のクラックのある領域，(b) クラック 1 枚，(c) 計算の流れ．"""
    rng = np.random.default_rng(11)
    c = Sheet(17.0, 10.6)
    fig, page = c.fig, c.page()
    centre, radius, size = np.array([4.3, 6.35]), 3.3, 0.52
    receivers = centre + np.array([[1.9, 0.75], [-1.55, 2.0], [0.9, -2.45]])
    spots = []                                  # 模式的なクラックの中心（計算に使った配置ではない）
    while len(spots) < 60:
        spot = centre + rng.uniform(-radius, radius, 2)
        if (0.55 < np.hypot(*(spot - centre)) < radius - 0.2 and all(np.hypot(*(spot - other)) > 0.62 for other in spots)
                and all(np.hypot(*(spot - other)) > 0.45 for other in receivers)):
            spots.append(spot)
    spots = np.array(spots)
    turn = np.linspace(0, 2 * np.pi, 361)
    fig.plot(x=centre[0] + radius * np.cos(turn), y=centre[1] + radius * np.sin(turn), fill=PAPER, pen=f'0.5p,{GREY}', **page)
    # 円盤を紙面に映すと，長軸が直径，短軸が 直径 × |cos(法線と視線の角)| の楕円になる
    squash = np.maximum(rng.uniform(0, 1, len(spots)), 0.06)
    fig.plot(data=np.column_stack([spots, rng.uniform(0, 180, len(spots)), np.full(len(spots), size), size * squash]),
             style='e', fill='white', pen=f'0.7p,{INK}', **page)

    def near(x, y):
        return spots[np.argmin(np.hypot(*(spots - centre - [x, y]).T))]

    fig.plot(x=[centre[0], receivers[0][0]], y=[centre[1], receivers[0][1]], pen=f'0.8p,{INK},3_2:0', **page)
    path = np.array([centre, near(-0.9, 0.5), near(-1.6, -0.9), near(0.1, -1.5), receivers[2]])
    fig.plot(x=path[:, 0], y=path[:, 1], pen=f'0.8p,{ACCENT}', **page)
    fig.plot(x=[centre[0]], y=[centre[1]], style='a0.42c', fill=ACCENT, pen=f'0.4p,{INK}', **page)
    fig.plot(x=receivers[:, 0], y=receivers[:, 1], style='i0.3c', fill=INK, pen=f'0.4p,{INK}', **page)
    c.write(0.3, 10.25, '(a) Disc-shaped cracks with random orientations', 8.5)
    c.key(0.5, 2.55, 'source', style='a0.36c', fill=ACCENT, pen=f'0.4p,{INK}', length=0.3)
    c.key(2.3, 2.55, 'station', style='i0.26c', fill=INK, length=0.3)
    c.key(4.3, 2.55, 'direct wave', pen=f'0.8p,{INK},3_2:0', length=0.6)
    c.key(0.5, 2.1, 'wave scattered several times; P and S convert at each crack', pen=f'0.8p,{ACCENT}', length=0.6)

    # (b) クラック 1 枚．斜めから見た円盤
    page = c.page()
    mid, tilt, major, minor = np.array([12.9, 6.55]), 12.0, 4.6, 1.5
    along = np.array([np.cos(np.radians(tilt)), np.sin(np.radians(tilt))])
    across = np.array([-along[1], along[0]])
    fig.plot(data=[[*mid, tilt, major, minor]], style='e', fill=PAPER, pen=f'1p,{INK}', **page)
    rim = mid - along * major / 2
    fig.plot(x=[mid[0], rim[0]], y=[mid[1], rim[1]], pen=f'0.6p,{INK}', **page)
    c.write(*(mid - along * major / 4 - across * 0.12), 'radius @%Helvetica-Oblique%a@%%', 8, 'CT', angle=tilt)
    top = mid + across * 2.3
    fig.plot(data=[[*mid, *top]], style='v0.22c+e+h0.3+s', pen=f'0.9p,{INK}', fill=INK, **c.page())
    c.write(top[0] + 0.15, top[1], 'normal', 8, 'LM')
    start = mid + np.array([-2.75, 2.45])
    fig.plot(data=[[*start, *(mid + (start - mid) * 0.1)]], style='v0.22c+e+h0.3+s', pen=f'0.9p,{ACCENT}', fill=ACCENT,
             **c.page())
    c.write(start[0] - 0.1, start[1] + 0.12, 'incident P or S wave', 8, 'CB')
    first, last = np.degrees(np.arctan2(*(start - mid)[::-1])), np.degrees(np.arctan2(*across[::-1]))
    arc = np.radians(np.linspace(last, first, 30))
    fig.plot(x=mid[0] + 1.2 * np.cos(arc), y=mid[1] + 1.2 * np.sin(arc), pen=f'0.5p,{INK}', **c.page())
    middle = np.radians((first + last) / 2)
    c.write(mid[0] + 1.5 * np.cos(middle), mid[1] + 1.5 * np.sin(middle), '@~q@~', 9, 'CM')
    # 面のずれ：開口（法線の向き）と，すべり（面内の 2 方向）
    blue = COLOUR['dry']
    spot = mid + along * 1.25
    for sign in (1, -1):
        base = spot + across * 0.06 * sign
        fig.plot(data=[[*base, *(base + across * 0.5 * sign)]], style='v0.16c+e+h0.3+s', pen=f'0.9p,{blue}', fill=blue,
                 **c.page())
    c.write(*(spot + across * 0.75 + along * 0.1), 'opening', 8, 'LM')
    spot = mid + along * 0.35 - across * 0.4
    for sign in (1, -1):
        base = spot + along * 0.06 * sign
        fig.plot(data=[[*base, *(base + along * 0.55 * sign)]], style='v0.16c+e+h0.3+s', pen=f'0.9p,{blue}', fill=blue,
                 **c.page())
    c.write(*(mid + along * 0.35 - across * 1.12), 'slip (two in-plane directions)', 8, 'CT', angle=tilt)
    c.write(9.3, 10.25, '(b) One crack: the unknowns are the offsets of its faces', 8.5)
    notes = ('crack density  @~e@~ = @%Helvetica-Oblique%N a@%%@+3@+ / @%Helvetica-Oblique%V@%%   '
             '(@%Helvetica-Oblique%N@%% cracks in volume @%Helvetica-Oblique%V@%%)',
             'dry: faces are free',
             'gas-filled: a spring resists opening',
             'liquid-filled: no opening; slip is free or viscous')
    for k, text in enumerate(notes):
        c.write(9.5, 3.85 - 0.43 * k, text, 8)

    # (c) 計算の流れ
    c.write(0.3, 1.5, '(c) What is computed', 8.5)
    boxes = (('scattering by one crack', 'any frequency and angle'),
             ('mean wave in cracked rock', 'speed and attenuation'),
             ('scattering pattern', 'transport mean free path'),
             ('energy envelopes in 3-D', 'Monte Carlo radiative transfer'))
    width, gap, left = 3.8, 0.4, 0.3
    for k, (head, body) in enumerate(boxes):
        x = left + k * (width + gap)
        fig.plot(x=[x, x + width, x + width, x, x], y=[0.2, 0.2, 1.15, 1.15, 0.2], fill=PAPER, pen=f'0.5p,{GREY}', **c.page())
        c.write(x + width / 2, 0.85, head, 8, 'CM')
        c.write(x + width / 2, 0.47, body, 7, 'CM', colour='#555555')
        if k:
            fig.plot(data=[[x - gap + 0.05, 0.675, x - 0.05, 0.675]], style='v0.16c+e+h0.3+s', pen=f'0.8p,{INK}', fill=INK,
                     **c.page())
    c.save('concept', pdf)


# ---------------------------------------------------------------- 2 次元との比較

def curves(dimension, filling, density):
    rows = [r for r in read('disc_curves.csv')
            if (r['dimension'], r['filling'], r['density']) == (str(dimension), filling, f'{density:g}')]
    assert len(rows) in (29, 34), (dimension, filling, density, len(rows))
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0] if key not in ('dimension', 'filling')}


def attenuation(pdf=False):
    """クラック 1 枚あたりの減衰（密度 0.02）．2 次元と 3 次元を，中身ごとに並べる．"""
    c = Sheet(17.0, 11.2)
    fig = c.fig
    width, height, left, base, step, rise = 4.5, 3.5, 1.5, 1.95, 5.1, 4.5
    for i, (column, wave) in enumerate((('qinv_p_per_density', 'P'), ('qinv_s_per_density', 'S'))):
        for j, filling in enumerate(('dry', 'gas', 'liquid')):
            c.move(left + j * step, base + i * rise)
            view = dict(region=[0.1, 20, 0.003, 6], projection=f'X{width}cl/{height}cl')
            fig.basemap(frame=['WSrt' if j == 0 else 'wSrt',
                               'x' + ticks((0.1, 0.3, 1, 3, 10)) + ('+lS wavenumber @~\\264@~ crack radius' if i == 0 else ''),
                               'y' + ticks((0.003, 0.01, 0.03, 0.1, 0.3, 1, 3))
                               + (f'+l{wave}-wave Q@+-1@+ / crack density' if j == 0 else '')], **view)
            two, three = curves(2, filling, 0.02), curves(3, filling, 0.02)
            fig.plot(x=two['ks_a'], y=two[column], pen=f'1p,{COLOUR[filling]},4_2:0', **view)
            fig.plot(x=three['ks_a'], y=three[column], pen=f'1.6p,{COLOUR[filling]}', **view)
            title(fig, f"({'abcdef'[3 * (1 - i) + j]}) {wave} waves, {NAMES[filling]}")
            if j == 0:
                where = {'P': ((0.125, 0.3), (0.9, 0.02)), 'S': ((0.125, 0.12), (1.0, 0.02))}[wave]
                fig.text(x=where[0][0], y=where[0][1], text='2-D', font=f'8p,{FONT},{INK}', justify='LM', **view)
                fig.text(x=where[1][0], y=where[1][1], text='3-D', font=f'8p,{FONT},{INK}', justify='LM', **view)
    a = '@%Helvetica-Oblique%a@%%'
    c.key(1.5, 0.75, f'3-D: disc-shaped cracks, radius {a}, density = number @~\\264@~ {a}@+3@+ / volume',
          pen=f'1.6p,{INK}', length=0.8)
    c.key(1.5, 0.3, f'2-D: straight cracks in a plane, half-length {a}, density = number @~\\264@~ {a}@+2@+ / area',
          pen=f'1p,{INK},4_2:0', length=0.8)
    c.save('attenuation', pdf)


def needed():
    """観測された輸送平均自由行程を説明するのに必要な密度の下限．{場所: {(次元, 中身): (中ほど, 幅の下, 幅の上)}}．"""
    from observations.compare import CONNECTED, Cracks
    from observations.compare import points, sites
    from observations.compare import read as observed
    from observations.theory_grid import KA_DISC, load

    found = {}
    grouped = sites(observed('mean_free_path.csv'))
    for dimension, tables, options in ((2, load(), {}), (3, load(True), dict(limit=CONNECTED, ka=KA_DISC))):
        for filling, table in zip(('dry', 'gas', 'liquid'), tables.values()):
            cracks = Cracks(table, **options)
            for site, group in grouped.items():
                values = []
                for end in ('middle', 'high', 'low'):
                    f, length, velocity = points(group, end)
                    values.append(max(cracks.lowest_density(x) for x in length * f / velocity))
                found.setdefault(site, {})[dimension, filling] = values
    return found, {site: group[0]['bound'] == 'upper' for site, group in grouped.items()}


def transport(pdf=False):
    """(a) 輸送平均自由行程 ÷ 波長 × 密度．(b) 火山の観測値を説明するのに必要な密度．"""
    c = Sheet(17.0, 9.4)
    fig = c.fig
    c.move(1.45, 2.3)
    view = dict(region=[0.05, 6, 0.08, 20], projection='X6.3cl/6.0cl')
    fig.basemap(frame=['WSrt', 'x' + ticks((0.05, 0.1, 0.2, 0.5, 1, 2, 5)) + '+lCrack length / S wavelength',
                       'y' + ticks((0.1, 0.2, 0.5, 1, 2, 5, 10, 20))
                       + '+lTransport mean free path / wavelength @~\\264@~ density'], **view)
    spots = {}
    for filling in ('liquid', 'gas', 'dry'):
        for dimension, pen in ((2, f'1p,{COLOUR[filling]},4_2:0'), (3, f'1.6p,{COLOUR[filling]}')):
            d = curves(dimension, filling, 0.1)
            x, y = d['length_per_wavelength'], d['transport_s_per_wavelength_density']
            fig.plot(x=x, y=y, pen=pen, **view)
            i = int(y.argmin())
            spots[dimension, filling] = (x[i], y[i])
    for (dimension, filling), (x, y) in spots.items():
        fig.plot(x=[x], y=[y], style='c0.17c', fill=COLOUR[filling] if dimension == 3 else 'white',
                 pen=f'0.8p,{COLOUR[filling]}' if dimension == 2 else f'0.4p,{INK}', **view)
    title(fig, '(a) S waves, crack density 0.1')
    # 右上の空いたところに，線の色の説明と最小値の表を置く
    c.write(6.75, 8.0, 'smallest value', 8, 'CM')
    c.write(6.4, 7.62, '2-D', 8, 'CM')
    c.write(7.2, 7.62, '3-D', 8, 'CM')
    for k, filling in enumerate(('liquid', 'gas', 'dry')):
        y = 7.22 - 0.38 * k
        c.key(4.45, y, NAMES[filling].split('-')[0], pen=f'1.6p,{COLOUR[filling]}', length=0.35)
        c.write(6.4, y, f'{spots[2, filling][1]:.2f}', 8, 'CM')
        c.write(7.2, y, f'{spots[3, filling][1]:.2f}', 8, 'CM')
    c.key(1.45, 1.4, '3-D: disc-shaped cracks', pen=f'1.6p,{INK}', length=0.7)
    c.key(1.45, 0.95, '2-D: straight cracks in a plane', pen=f'1p,{INK},4_2:0', length=0.7)
    c.key(1.45, 0.5, 'smallest value (open: 2-D, filled: 3-D)', style='c0.17c', fill=INK, length=0.7)

    # (b)
    found, upper = needed()
    names = list(found)
    c.move(11.3, 2.3)
    view = dict(region=[0.01, 2.5, 0.4, len(names) + 0.6], projection=f'X5.3cl/-6.0c')
    fig.plot(x=[0.18, 0.30, 0.30, 0.18], y=[0.4, 0.4, len(names) + 0.6, len(names) + 0.6], fill=PAPER, **view)
    fig.basemap(frame=['WSrt', 'x' + ticks((0.01, 0.03, 0.1, 0.3, 1), (0.02, 0.05, 0.2, 0.5, 2)) + '+lCrack density needed',
                       'y' + named_ticks({k + 1: SITES[site] + (' *' if upper[site] else '') for k, site in enumerate(names)})],
                **view)
    for k, site in enumerate(names):
        for filling, shift in (('dry', -0.17), ('liquid', 0.17)):
            two, three = found[site][2, filling], found[site][3, filling]
            y = k + 1 + shift
            fig.plot(x=[two[0], three[0]], y=[y, y], pen=f'1p,{PALE[filling]}', **view)
            for value in (two, three):
                fig.plot(x=[value[1], value[2]], y=[y, y], pen=f'2.2p,{PALE[filling]}', **view)
            fig.plot(x=[two[0]], y=[y], style='c0.17c', fill='white', pen=f'0.9p,{COLOUR[filling]}', **view)
            fig.plot(x=[three[0]], y=[y], style='c0.17c', fill=COLOUR[filling], pen=f'0.4p,{INK}', **view)
    fig.text(x=0.17, y=0.72, text='discs start to connect', font=f'7p,{FONT},{INK}', justify='RM', **view)
    title(fig, '(b) Density needed for the observed transport mean free paths', shift=-3.2)
    c.key(8.0, 1.4, 'dry cracks', style='c0.17c', fill=COLOUR['dry'], pen=f'0.4p,{INK}', length=0.3)
    c.key(10.2, 1.4, 'liquid-filled cracks', style='c0.17c', fill=COLOUR['liquid'], pen=f'0.4p,{INK}', length=0.3)
    c.key(8.0, 0.95, 'open: 2-D theory;  filled: 3-D theory;  bar: range of the observation', style='c0.17c', fill='white',
          pen=f'0.9p,{INK}', length=0.3)
    c.write(8.0, 0.5, '* only an upper bound of the mean free path is known: lower bound of density', 7)
    c.write(8.0, 0.15, 'Density: number @~\\264@~ half-length@+2@+ / area (2-D), number @~\\264@~ radius@+3@+ / volume (3-D)', 7)
    c.save('transport', pdf)


# ---------------------------------------------------------------- 公表された差分計算

def published(pdf=False):
    """Saenger ほか (2004) の 3 次元の差分計算との比較．(a) P波の減衰，(b)(c) 速度，(d) 交わるクラックの速度．"""
    c = Sheet(17.0, 14.6)
    fig = c.fig
    rows = read('disc_published_attenuation.csv')
    get = lambda key: np.array([float(r[key]) for r in rows])
    freq = get('frequency_khz')
    c.move(1.35, 8.75)
    view = dict(region=[65, 197, 0, 26], projection='X6.6c/4.7c')
    fig.plot(x=np.r_[freq, freq[::-1]], y=np.r_[get('theory_0.045'), get('theory_0.052')[::-1]], fill=PALE['dry'], **view)
    fig.basemap(frame=['WSrt', 'xa20f10+lFrequency (kHz)', 'ya5f1+lAttenuation of mean P wave (1/m)'], **view)
    fig.plot(x=freq, y=get('long_wave_0.052'), pen=f'0.8p,{INK},4_2:0', **view)
    fig.plot(x=freq, y=get('finite_difference'), pen=f'1.2p,{INK}', **view)
    fig.text(x=[88, 174, 138], y=[9.0, 8.8, 22.0], text=['finite difference', 'this theory', 'long-wavelength limit'],
             font=f'8p,{FONT},{INK}', justify='CM', **view)
    fig.plot(x=[88, 97], y=[7.9, 3.4], pen=f'0.4p,{INK}', **view)
    fig.plot(x=[166, 178.5], y=[21.8, 20.6], pen=f'0.4p,{INK}', **view)
    title(fig, '(a) Attenuation, dry cracks, density 0.045 to 0.052')

    points = read('disc_published_velocity.csv')
    rock = Rock(5100.0, 2944.0, 2540.0)
    water = FluidFilled(Fluid(1000.0 * 1485.0 ** 2, 1000.0), aperture=1.155 * 0.0002, flow=False)

    def still(wave, filling, densities):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return [getattr(disc.coherent_wave(rock, Family(d, 0.0126, Dry() if filling == 'dry' else water), 100.0),
                            wave).velocity[0] / getattr(rock, 'v' + wave.lower()) for d in densities]

    def markers(view, chosen, colour):
        x = np.array([float(r['density']) for r in chosen])
        seen, bar = (np.array([float(r[key]) for r in chosen]) for key in ('finite_difference', 'half_bar'))
        for xi, value, half in zip(x, seen, bar):
            if half:
                fig.plot(x=[xi, xi], y=[value - half, value + half], pen=f'0.8p,{INK}', **view)
        fig.plot(x=x, y=[float(r['theory']) for r in chosen], style='d0.2c', fill='white', pen=f'0.9p,{colour}', **view)
        fig.plot(x=x, y=seen, style='c0.15c', fill=colour, pen=f'0.4p,{INK}', **view)

    grid = np.linspace(0.001, 0.17, 18)
    panels = (('P', '(b) P-wave speed, cracks do not intersect', 9.6, 8.75, [0.76, 1.0], {'dry': (0.118, 0.800), 'water': (0.118, 0.955)}),
              ('S', '(c) S-wave speed, cracks do not intersect', 1.35, 2.25, [0.86, 1.0], {'dry': (0.10, 0.898), 'water': (0.118, 0.951)}))
    for wave, text, left, base, span, labels in panels:
        c.move(left, base)
        view = dict(region=[0, 0.17, *span], projection='X6.6c/4.7c')
        fig.basemap(frame=['WSrt', 'xa0.05f0.01+lCrack density', 'ya0.05f0.01+lSpeed / speed in uncracked rock'], **view)
        for filling, colour in (('dry', COLOUR['dry']), ('water', COLOUR['liquid'])):
            fig.plot(x=grid, y=still(wave, filling, grid), pen=f'0.8p,{colour},4_2:0', **view)
            markers(view, [r for r in points if (r['wave'], r['filling'], r['crossing']) == (wave, filling, '0')], colour)
            fig.text(x=labels[filling][0], y=labels[filling][1], text={'dry': 'dry', 'water': 'water-filled'}[filling],
                     font=f'8p,{FONT},{INK}', justify='LM', **view)
        title(fig, text)

    c.move(9.6, 2.25)
    view = dict(region=[0, 1.03, 0.25, 1.0], projection='X6.6c/4.7c')
    fig.plot(x=[0.18, 0.30, 0.30, 0.18], y=[0.25, 0.25, 1.0, 1.0], fill=PAPER, **view)
    fig.basemap(frame=['WSrt', 'xa0.2f0.1+lCrack density', 'ya0.1f0.05+lSpeed / speed in uncracked rock'], **view)
    wide = np.linspace(0.001, 1.0, 26)
    fig.plot(x=wide, y=still('P', 'dry', wide), pen=f'0.8p,{COLOUR["dry"]},4_2:0', **view)
    markers(view, [r for r in points if r['crossing'] == '1'], COLOUR['dry'])
    fig.text(x=0.24, y=0.29, text='discs start to connect', font=f'7p,{FONT},{INK}', justify='ML', angle=90, **view)
    title(fig, '(d) P-wave speed, dry cracks that intersect')

    c.key(1.35, 0.95, 'finite difference (Saenger et al. 2004), bar: spread among models', style='c0.15c', fill=INK, length=0.3)
    c.key(1.35, 0.5, 'this theory, read in the same way (delay of the pulse peak)', style='d0.2c', fill='white', pen=f'0.9p,{INK}',
          length=0.3)
    c.key(10.2, 0.5, 'this theory, long-wavelength limit', pen=f'0.8p,{INK},4_2:0', length=0.7)
    c.key(10.2, 0.95, 'this theory, density 0.045 to 0.052 (panel a)', band=PALE['dry'], length=0.7)
    c.save('published', pdf)


def waveform(pdf=False):
    """Saenger ほか (2004) の図 3 の平均した波形と，理論で作った波形．"""
    rows = read('disc_published_waveform.csv')
    time = np.array([float(r['time_us']) for r in rows])
    trace = {key: np.array([float(r[key]) for r in rows]) for key in ('without_cracks', 'with_cracks', 'theory')}
    c = Sheet(17.0, 7.6)
    fig = c.fig
    c.move(1.45, 1.75)
    view = dict(region=[24, 48, -0.12, 1.06], projection='X14.6c/5.0c')
    fig.basemap(frame=['WSrt', 'xa4f1+lTime (@~m@~s)', 'ya0.2f0.1+lMean displacement (arbitrary units)'], **view)
    fig.plot(x=[24, 48], y=[0, 0], pen=f'0.25p,{GREY}', **view)
    fig.plot(x=time, y=trace['without_cracks'], pen=f'1p,{GREY}', **view)
    fig.plot(x=time, y=trace['theory'], pen=f'2.4p,{PALE["dry"]}', **view)
    fig.plot(x=time, y=trace['with_cracks'], pen=f'1p,{INK}', **view)
    fig.text(x=[33.3, 36.0, 38.4], y=[0.97, 0.62, 0.40],
             text=['finite difference, no cracks', 'finite difference, with cracks', 'this theory, with cracks'],
             font=f'8p,{FONT},{INK}', justify='LM', **view)
    fig.plot(x=[33.2, 31.6], y=[0.97, 0.965], pen=f'0.4p,{INK}', **view)
    fig.plot(x=[35.9, 34.5], y=[0.62, 0.62], pen=f'0.4p,{INK}', **view)
    fig.plot(x=[38.3, 35.9], y=[0.40, 0.40], pen=f'0.4p,{INK}', **view)
    title(fig, 'Mean P-wave pulse after a 0.08 m thick layer of dry cracks (radius 6.3 mm, crack density 0.052)')
    c.key(1.45, 0.45, 'finite difference, no cracks', pen=f'1p,{GREY}', length=0.7)
    c.key(6.2, 0.45, 'finite difference, with cracks', pen=f'1p,{INK}', length=0.7)
    c.key(11.2, 0.45, 'this theory, with cracks', pen=f'2.4p,{PALE["dry"]}', length=0.7)
    c.save('waveform', pdf)


# ---------------------------------------------------------------- 包絡線

SETTING = dict(rock=Rock(), length=200.0, density=0.1, freqs=(4.0, 5.0, 6.0, 7.0, 8.0), radii=(1000.0, 2000.0, 4000.0),
               span=16.0, step=0.25, n=200_000)
FILLINGS = {'dry': Dry(), 'liquid': KawaharaYamashita()}


def gas_filling(rock, length):
    """硬さ C = (K_f/μ)(長さ/開口) が 1 になるガス（密度と粘性は使わない）．"""
    return FluidFilled(Fluid(rock.rho * rock.vs ** 2, 1.0), aspect=1.0, flow=False)


def envelopes():
    """3 次元の包絡線を計算して results/disc_envelope.csv に書く．爆発（P波だけを出す震源）．"""
    s = SETTING
    edges = np.arange(0.0, s['span'] + 1e-9, s['step'])
    rows = []
    for name in ('dry', 'gas', 'liquid'):
        filling = gas_filling(s['rock'], s['length']) if name == 'gas' else FILLINGS[name]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            family = Family(s['density'], s['length'], filling)
            result = disc.energy_envelope(s['rock'], family, s['freqs'], None, s['radii'], edges, p_share=1.0, n=s['n'],
                                          seed=1, ring_width=100.0)
            spread = disc.energy_transport(s['rock'], family, np.array(s['freqs']))
        print(name, 'transport mean free path of S (m):', np.round(spread.S.transport_mean_free_path), flush=True)
        for j, radius in enumerate(s['radii']):
            for k, when in enumerate(result.time):
                rows.append((name, f'{radius:g}', f'{when:.4g}', f'{result.P[j, k]:.5g}', f'{result.S[j, k]:.5g}',
                             f'{result.total_error[j, k]:.3g}'))
    with open(ENVELOPE, 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['filling', 'distance_m', 'time_s', 'p_energy_per_m3', 's_energy_per_m3', 'error_per_m3'])
        writer.writerows(rows)


def envelope(pdf=False):
    """3 次元の放射伝達で求めた包絡線．直径 200 m，密度 0.1，4–8 Hz，爆発．"""
    if not ENVELOPE.exists():
        envelopes()
    rows = read('disc_envelope.csv')
    s = SETTING
    c = Sheet(17.0, 8.6)
    fig = c.fig
    for j, radius in enumerate(s['radii']):
        c.move(1.45 + j * 5.2, 2.2)
        view = dict(region=[0, s['span'], 1e-13, 1e-9], projection='X4.5c/5.2cl')
        fig.basemap(frame=['WSrt' if j == 0 else 'wSrt', 'xa4f1+lTime after the explosion (s)',
                           'ya1p' + ('+lEnergy density / source energy (1/m@+3@+)' if j == 0 else '')], **view)
        for when, text, justify, offset in ((radius / s['rock'].vp, 'P', 'BC', '-0.05c/0c'),
                                            (radius / s['rock'].vs, 'S', 'BC', '0.08c/0c')):
            fig.plot(x=[when, when], y=[1e-13, 2.0e-13], pen=f'0.8p,{INK}', **view)
            fig.text(x=when, y=2.3e-13, text=text, font=f'7p,{FONT},{INK}', justify=justify, offset=offset, **view)
        for name in ('liquid', 'gas', 'dry'):
            chosen = [r for r in rows if r['filling'] == name and float(r['distance_m']) == radius]
            t = np.array([float(r['time_s']) for r in chosen])
            energy = np.array([float(r['p_energy_per_m3']) + float(r['s_energy_per_m3']) for r in chosen])
            show = energy > 0
            fig.plot(x=t[show], y=energy[show], pen=f'1.4p,{COLOUR[name]}', **view)
        title(fig, f"({'abc'[j]}) {radius / 1000:g} km from the source")
    for k, name in enumerate(('dry', 'gas', 'liquid')):
        c.key(1.45 + 4.6 * k, 1.1, NAMES[name] + ' cracks', pen=f'1.4p,{COLOUR[name]}', length=0.7)
    c.write(1.45, 0.62, 'Cracks of 200 m diameter, crack density 0.1, 4 to 8 Hz, in rock with P and S speeds of 1.73 and 1.0 km/s.', 7.5)
    c.write(1.45, 0.25, 'Ticks at the bottom: arrival of direct P and S in uncracked rock.', 7.5)
    c.save('envelope', pdf)


# ---------------------------------------------------------------- 差分法のクラック 1 枚

def _mix(light, dark, share):
    """2 つの色の間の色．share が 0 なら light，1 なら dark．"""
    a, b = (np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) for c in (light, dark))
    return '#' + ''.join(f'{int(round(v)):02x}' for v in a + (b - a) * share)


def grid_cells(pdf=False, cells=8, place='tilted', shown='free1', pulse=2.0):
    """(a, b) 差分法の格子の上のクラック（開口とずれを自由にする割合），(c, d) 散乱波の波形（厳密な解と差分法）．"""
    from validation import disc_grid as dg
    from validation import rotated_grid as rg
    c = Sheet(17.0, 12.1)
    fig = c.fig
    rows = (7.25, 1.85)
    # 格子の面に沿う断面．クラックの法線がこの断面の中にある置き方を使う
    spot = dg.layout(cells, place)
    h, n, normal = spot['h'], spot['n'], spot['turn'][:, 2]
    index, _, opening, slip = rg.crack_shares((n,) * 3, h, spot['centre'], normal, 1.0, 'dry', rg.TRIM, rg.RAMP)
    i, j, k = np.unravel_index(index, (n,) * 3)
    here = j == n // 2
    x, z = h * (i[here] + 0.5) - spot['centre'][0], h * (k[here] + 0.5) - spot['centre'][2]
    along = np.array([normal[2], -normal[0]]) / np.hypot(normal[0], normal[2])
    half, size = 1.5, 4.0
    view = dict(region=[-half, half, -half, half], projection=f'X{size}c/{size}c')
    lines = h * (np.arange(-int(half / h) - 1, int(half / h) + 2) + 0.5)
    lines = lines[np.abs(lines) <= half]
    for row, (share, name) in enumerate(((opening[here], 'opening'), (slip[here], 'slip'))):
        c.move(1.25, rows[row])
        fig.basemap(frame=['WSrt', 'xa1f0.5+lx / a', 'ya1f0.5+lz / a'], **view)
        for value in np.unique(np.round(share, 3)):
            use = np.isclose(share, value, atol=6e-4) & (value > 0)
            if use.any():
                fig.plot(x=x[use], y=z[use], style=f's{size * h / (2 * half):.4f}c', fill=_mix('#ffffff', COLOUR['dry'], value),
                         **view)
        for line in lines:
            fig.plot(x=[line, line], y=[-half, half], pen=f'0.15p,{GREY}', **view)
            fig.plot(x=[-half, half], y=[line, line], pen=f'0.15p,{GREY}', **view)
        fig.plot(x=[-along[0], along[0]], y=[-along[1], along[1]], pen=f'1p,{ACCENT}', **view)
        title(fig, f'({"ab"[row]}) Share of {name} set free')
    c.move(0, 0)
    for step, value in enumerate((0.25, 0.5, 0.75, 1.0)):
        fig.plot(x=[1.25 + 0.95 * step], y=[0.45], style='s0.26c', fill=_mix('#ffffff', COLOUR['dry'], value),
                 pen=f'0.15p,{GREY}', **c.page())
        c.write(1.45 + 0.95 * step, 0.45, f'{value:g}', 7.5)
    c.key(5.05, 0.45, 'crack', pen=f'1p,{ACCENT}', length=0.5, size=7.5)
    # 波形．補正の値を決めるのに使っていない置き方で，厳密な解が最も大きい観測点と成分を描く．
    # 震源の波形は，この格子で数値分散が小さい周波数（中の帯域）に中心のあるものに取り替える
    spot = dg.layout(cells, shown)
    passed = dg.other_pulse(pulse)
    for row, kind in enumerate(('dry', 'liquid')):
        runs = {way: np.load(dg.path_of((cells, shown, way, 'general'))) for way in ('none', kind, f'{kind}_plain')}
        when = runs['none']['time']
        known = dg.exact_waveform(spot, when, runs['none']['series'], dg.filling_of(kind), passed)
        receiver, part = np.unravel_index(np.abs(known).max(0).argmax(), known.shape[1:])
        peak = np.abs(known[:, receiver, part]).max()
        trace = lambda way: dg.reshaped(when, runs[way]['seen'][:, receiver, part].astype(float)
                                        - runs['none']['seen'][:, receiver, part], passed) / peak
        c.move(7.0, rows[row])
        view = dict(region=[3, 14, -1.75, 1.75], projection='X9.6c/4.0c')
        fig.basemap(frame=['WSrt', 'xa2f1+lTime (a / S-wave speed)', 'ya0.5f0.25+lScattered velocity'], **view)
        fig.plot(x=[3, 14], y=[0, 0], pen=f'0.25p,{GREY}', **view)
        fig.plot(x=when, y=known[:, receiver, part] / peak, pen=f'2.6p,{PALE[kind]}', **view)
        fig.plot(x=when, y=trace(f'{kind}_plain'), pen=f'0.9p,{GREY}', **view)
        fig.plot(x=when, y=trace(kind), pen=f'0.9p,{INK}', **view)
        title(fig, f'({"cd"[row]}) {NAMES[kind].capitalize()} crack, {cells} cells per radius, '
                   f'pulse centred at k@-s@-a = {pulse:g}')
    c.key(7.0, 0.45, '', pen=f'2.6p,{PALE["dry"]}', length=0.35)
    c.key(7.35, 0.45, 'exact', pen=f'2.6p,{PALE["liquid"]}', length=0.35, size=7.5)
    c.key(8.85, 0.45, 'finite difference, extent corrected', pen=f'0.9p,{INK}', length=0.6, size=7.5)
    c.key(13.7, 0.45, 'not corrected', pen=f'0.9p,{GREY}', length=0.6, size=7.5)
    c.save('grid_cells', pdf)


def grid_accuracy(pdf=False):
    """散乱波のエネルギー（差分法 ÷ 厳密な解．記録の全体を同じ重みで数えた比）を，半径あたりの格子の数に対して描く．"""
    from validation import disc_grid as dg
    rows = [r for r in read('disc_grid.csv') if r['load'] == 'general' and int(r['cells']) <= dg.COARSE]
    reach = np.array(sorted({float(r['reach']) for r in rows}))
    sizes = sorted({int(r['cells']) for r in rows})

    def mean(way, place, cells, band, key='energy_ratio_whole'):
        part = {float(r['reach']): float(r[key]) for r in rows
                if (r['way'], r['place'], int(r['cells'])) == (way, place, cells)}
        use = reach[dg.in_band(reach, band)]
        return np.mean([part[v] for v in use]) if part else np.nan

    c = Sheet(17.0, 11.2)
    fig = c.fig
    width, height = 4.55, 3.75
    for row, kind in enumerate(('dry', 'liquid')):
        ways = [(kind, 'corrected'), (f'{kind}_plain', 'plain')] + ([('void', 'void')] if kind == 'dry' else [])
        for column, (band, (low, high)) in enumerate(dg.BANDS.items()):
            c.move(1.35 + (width + 0.55) * column, 6.75 - (height + 0.85) * row)
            view = dict(region=[7, 18.5, 0.6, 3.6], projection=f'X{width}cl/{height}cl')
            frame = ['WSrt' if column == 0 else 'wSrt',
                     f'x{ticks(sizes)}' + ('+lGrid cells per radius' if row == 1 else ''),
                     f'y{ticks([0.7, 1, 1.5, 2, 3], [0.6, 0.8, 0.9, 1.25, 1.75, 2.5, 3.5])}'
                     + ('+lScattered energy, grid / exact' if column == 0 else '')]
            fig.basemap(frame=frame, **view)
            fig.plot(x=[7, 18.5, 18.5, 7], y=[0.9, 0.9, 1.1, 1.1], fill=PAPER, **view)
            fig.plot(x=[7, 18.5], y=[1, 1], pen=f'0.4p,{GREY}', **view)
            for way, style in ways:
                colour = GREY if style == 'void' else COLOUR[kind]
                symbol = 's0.19c' if style == 'void' else 'c0.2c'
                values = np.array([[mean(way, place, size, band) for size in sizes] for place in dg.STANDARD])
                fig.plot(x=sizes, y=values.mean(0), pen=f'0.8p,{colour}' + (',3_2' if style == 'plain' else ''), **view)
                for shift, line in zip((0.975, 1.0, 1.025), values):
                    fig.plot(x=np.array(sizes) * shift, y=line, style=symbol, pen=f'0.7p,{colour}',
                             fill=colour if style == 'corrected' else 'white', **view)
            checks = np.array([[mean(kind, place, size, band) for size in sizes] for place in dg.FREE])
            for shift, line in zip((0.95, 1.0, 1.05), checks):
                seen = ~np.isnan(line)
                fig.plot(x=np.array(sizes)[seen] * shift, y=line[seen], style='x0.2c', pen=f'0.8p,{INK}', **view)
            # クラックのない計算の直達波の比．数値分散だけで生じるずれの目安になる
            direct = [np.mean([mean(kind, place, size, band, 'direct_ratio_whole') for place in dg.STANDARD]) for size in sizes]
            fig.plot(x=sizes, y=direct, pen=f'0.8p,{INK},1_1.5', **view)
            title(fig, f'{NAMES[kind].capitalize()} crack, k@-s@-a = {low:g} to {high:g}')
    for row, (y, kinds) in enumerate(((0.85, ('dry', 'liquid')),)):
        for step, kind in enumerate(kinds):
            c.key(1.35 + 0.3 * step, y, '' if step == 0 else 'extent corrected (three placements and their mean)',
                  style='c0.2c', fill=COLOUR[kind], pen=f'0.7p,{COLOUR[kind]}', length=0.3, size=7.5)
            c.key(9.5 + 0.3 * step, y, '' if step == 0 else 'not corrected', style='c0.2c', fill='white',
                  pen=f'0.7p,{COLOUR[kind]}', length=0.3, size=7.5)
    c.key(13.0, 0.85, 'void cells', style='s0.19c', fill='white', pen=f'0.7p,{GREY}', length=0.3, size=7.5)
    c.key(1.35, 0.4, 'corrected, three placements not used to set the correction', style='x0.2c',
          pen=f'0.8p,{INK}', length=0.3, size=7.5)
    c.key(9.5, 0.4, 'direct wave, no crack', pen=f'0.8p,{INK},1_1.5', length=0.6, size=7.5)
    c.key(13.3, 0.4, 'within 10 % of exact', band=PAPER, length=0.4, size=7.5)
    c.save('grid_accuracy', pdf)


# ---------------------------------------------------------------- クラック群の波形（境界積分法と差分法）

def _looking(azimuth, elevation):
    """斜めから見るための軸．行は順に，紙面の右，紙面の上，手前の向き．"""
    a, e = np.radians(azimuth), np.radians(elevation)
    toward = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    return np.stack([right, np.cross(toward, right), toward])


def _chords(centres, normals):
    """円盤（半径 1）が面 z = 0 を切る線分の両端．形は (切る円盤, 2, 2)．"""
    out = []
    for centre, normal in zip(centres, normals):
        steep = 1 - normal[2] ** 2
        if steep < 1e-12 or abs(centre[2]) >= np.sqrt(steep):
            continue
        foot = centre - centre[2] * (np.array([0.0, 0.0, 1.0]) - normal[2] * normal) / steep
        along = np.array([normal[1], -normal[0]]) / np.sqrt(steep)
        half = np.sqrt(1 - centre[2] ** 2 / steep)
        out.append([foot[:2] - half * along, foot[:2] + half * along])
    return np.array(out)


def cluster_concept(pdf=False, cells=8):
    """クラック群の計算の考え方．

    (a) 問題：点の力から出た波がクラックの群を通る，(b) 中身 3 通り（面のずれにかかる条件），(c) 2 つの計算方法，
    (d) 比較に使うランダム媒質，(e) 記録から読む量．
    (a) から (c) のクラックは模式的なもので，計算に使った並びではない．(d) は計算に使った媒質の断面，(e) は計算した包絡線である．
    """
    import pygmt
    import xarray
    from validation import disc_cluster as dc
    rng = np.random.default_rng(5)
    c = Sheet(17.0, 15.4)
    fig = c.fig
    turn = np.linspace(0, 2 * np.pi, 181)
    dark, box = '#2f3b4a', 3.4
    # (a) 問題．クラックは模式的に置く
    page = c.page()
    centre, unit = np.array([2.95, 12.3]), 2.35 / dc.DISTANCE              # unit：長さ a が紙の上で何 cm か
    for radius, dash in ((dc.SPHERE, '3_2:0'), (dc.DISTANCE, '1_1.5:0')):
        fig.plot(x=centre[0] + unit * radius * np.cos(turn), y=centre[1] + unit * radius * np.sin(turn),
                 pen=f'0.5p,{GREY},{dash}', **page)
    angles = np.radians(np.arange(10) * 36.0 + 12.0)
    around = np.column_stack([np.cos(angles), np.sin(angles)])
    stations = centre + unit * dc.DISTANCE * around
    spots = []
    while len(spots) < 12:
        spot = centre + unit * rng.uniform(-dc.SPHERE, dc.SPHERE, 2)
        if (0.5 < np.hypot(*(spot - centre)) < unit * dc.SPHERE - 0.12
                and all(np.hypot(*(spot - other)) > 0.7 for other in spots)):
            spots.append(spot)
    spots = np.array(spots)
    squash = np.maximum(rng.uniform(0, 1, len(spots)), 0.1)
    fig.plot(data=np.column_stack([spots, rng.uniform(0, 180, len(spots)), np.full(len(spots), 2 * unit), 2 * unit * squash]),
             style='e', fill='#dfe6ee', pen=f'0.5p,{dark}', **page)

    def near(x, y):
        return spots[np.argmin(np.hypot(*(spots - centre - [x, y]).T))]

    def clearance(station):
        """震源から観測点への線分と，クラックの中心との距離の最小値．"""
        way = station - centre
        share = np.clip((spots - centre) @ way / (way @ way), 0, 1)
        return np.hypot(*(spots - centre - share[:, None] * way).T).min()

    clear = stations[np.argmax([clearance(station) for station in stations])]      # 直達波は，クラックを通らない向きに描く
    fig.plot(x=[centre[0], clear[0]], y=[centre[1], clear[1]], pen=f'0.8p,{INK},3_2:0', **page)
    path = np.array([centre, near(-0.8, 0.6), near(-0.9, -0.7), near(0.5, -0.9), stations[8]])
    fig.plot(x=path[:, 0], y=path[:, 1], pen=f'0.8p,{ACCENT}', **page)
    fig.plot(x=stations[:, 0], y=stations[:, 1], style='i0.22c', fill=INK, pen=f'0.4p,{INK}', **page)
    fig.plot(x=[centre[0]], y=[centre[1]], style='a0.36c', fill=ACCENT, pen=f'0.4p,{INK}', **page)
    c.write(0.3, 15.05, '(a) Waves crossing a cluster of cracks', 8.5)
    c.key(0.3, 9.5, 'point force', style='a0.32c', fill=ACCENT, pen=f'0.4p,{INK}', length=0.3, size=7.5)
    c.key(2.25, 9.5, f'receivers (r = {dc.DISTANCE:g} a)', style='i0.22c', fill=INK, length=0.3, size=7.5)
    c.key(5.3, 9.5, 'direct wave', pen=f'0.8p,{INK},3_2:0', length=0.55, size=7.5)
    c.key(0.3, 9.1, 'wave scattered several times', pen=f'0.8p,{ACCENT}', length=0.55, size=7.5)
    c.key(5.3, 9.1, f'crack centres lie inside r = {dc.SPHERE:g} a', pen=f'0.5p,{GREY},3_2:0', length=0.55, size=7.5)
    # (b) 中身 3 通り．クラックを横から見て，2 つの面のずれ（開口と，面に沿うずれ）を矢印で描く
    c.write(7.0, 15.05, '(b) Three fillings: what the two faces of a crack may do', 8.5)
    inside = {'dry': 'white', 'gas': '#d6f2ec', 'liquid': '#fbdcc9'}
    words = {'dry': ('dry (empty)', 'opening: free;  slip: free'),
             'gas': ('gas-filled', 'opening: resisted by a spring;  slip: free'),
             'liquid': ('liquid-filled', 'opening: none;  slip: free')}
    long, gap, reach, aside = 2.7, 0.56, 0.36, 0.6
    edge = 0.5 * gap * np.sqrt(1 - (aside / (long / 2)) ** 2)              # 中心から aside だけ離れたところの，面の高さ
    for row, kind in enumerate(dc.CRACKED):
        mid = np.array([8.55, 13.85 - 1.55 * row])
        fig.plot(data=[[*mid, 0.0, long, gap]], style='e', fill=inside[kind], pen=f'0.9p,{INK}', **c.page())
        if kind != 'liquid':
            for sign in (1, -1):
                base = mid + [-aside, sign * (edge + 0.05)]
                fig.plot(data=[[*base, base[0], base[1] + sign * reach]], style='v0.16c+e+h0.3+s', pen=f'0.9p,{INK}',
                         fill=INK, **c.page())
        if kind == 'gas':
            zigzag = 0.07 * np.array([0, 1, -1, 1, -1, 1, -1, 1, 0])
            fig.plot(x=mid[0] - aside + zigzag, y=mid[1] + np.linspace(-edge, edge, len(zigzag)),
                     pen=f'0.8p,{MEDIUM_SHADES["gas"][1]}', **c.page())
        for sign in (1, -1):
            base = mid + [aside - sign * 0.3, sign * (edge + 0.13)]
            fig.plot(data=[[*base, base[0] + sign * 0.6, base[1]]], style='v0.16c+e+h0.3+s', pen=f'0.9p,{INK}', fill=INK,
                     **c.page())
        c.write(10.35, mid[1] + 0.2, words[kind][0], 8, bold=True)
        c.write(10.35, mid[1] - 0.2, words[kind][1], 7.5)
    # (c) 2 つの計算方法．同じ 5 枚のクラックを，面の上の未知数と，格子の箱で描く
    c.write(0.3, 8.5, '(c) Two ways to compute the same waves', 8.5)
    cracks = ((-0.5, 0.5, 35.0), (0.45, 0.55, -40.0), (-0.6, -0.35, 95.0), (0.2, -0.6, 10.0), (0.66, -0.08, 70.0))
    ends = np.array([[[x - 0.3 * np.cos(np.radians(t)), y - 0.3 * np.sin(np.radians(t))],
                      [x + 0.3 * np.cos(np.radians(t)), y + 0.3 * np.sin(np.radians(t))]] for x, y, t in cracks])
    c.move(0.3, 4.8)
    view = dict(region=[-1, 1, -1, 1], projection=f'X{box}c')
    fig.plot(x=[-1, 1, 1, -1, -1], y=[-1, -1, 1, 1, -1], fill='white', pen=f'0.5p,{GREY}', **view)
    mids = ends.mean(axis=1)
    for i in range(len(mids)):
        for j in range(i):
            fig.plot(x=mids[[i, j], 0], y=mids[[i, j], 1], pen='0.4p,#b5b5b5', **view)
    for first, second in ends:
        fig.plot(x=[first[0], second[0]], y=[first[1], second[1]], pen=f'2p,{dark}', **view)
        dots = first + np.linspace(0.1, 0.9, 5)[:, None] * (second - first)
        fig.plot(x=dots[:, 0], y=dots[:, 1], style='c0.09c', fill='white', pen=f'0.4p,{dark}', **view)
    fig.plot(x=[0], y=[0], style='a0.34c', fill=ACCENT, pen=f'0.4p,{INK}', **view)
    count, layer = 17, 2                                                   # 格子の箱の数と，吸収境界の厚さ（模式的）
    c.move(8.75, 4.8)
    view = dict(region=[0, count, 0, count], projection=f'X{box}c')
    fig.plot(x=[0, count, count, 0], y=[0, 0, count, count], fill=PAPER, **view)
    fig.plot(x=[layer, count - layer, count - layer, layer], y=[layer, layer, count - layer, count - layer], fill='white',
             **view)
    marked = set()
    for first, second in ends:
        for share in np.linspace(0, 1, 200):
            marked.add(tuple(np.floor((first + share * (second - first) + 1) / 2 * (count - 2 * layer) + layer).astype(int)))
    marked = np.array(sorted(marked)) + 0.5
    fig.plot(x=marked[:, 0], y=marked[:, 1], style=f's{box / count:.4f}c', fill=dark, **view)
    for k in range(count + 1):
        fig.plot(x=[k, k], y=[0, count], pen='0.25p,#c4c4c4', **view)
        fig.plot(x=[0, count], y=[k, k], pen='0.25p,#c4c4c4', **view)
    fig.plot(x=[0, count, count, 0, 0], y=[0, 0, count, count, 0], pen=f'0.5p,{GREY}', **view)
    fig.plot(x=[count / 2], y=[count / 2], style='a0.34c', fill=ACCENT, pen=f'0.4p,{INK}', **view)
    notes = ((3.95, 'Boundary integral method', ('unknowns: offsets of the faces', 'every crack acts on all others',
                                                 'one linear system per frequency', 'no grid; exact for one crack')),
             (12.4, 'Finite differences', ('the whole volume on a grid', 'crack: a layer of altered cells',
                                           'stepping in time', '8, 12 or 16 cells per radius')))
    for x, head, lines in notes:
        c.write(x, 7.75, head, 8, bold=True)
        for k, text in enumerate(lines):
            c.write(x, 7.25 - 0.42 * k, text, 7.5)
    c.write(8.75 + box / 2, 4.8 + 0.5 * layer * box / count, 'absorbing layer', 6.5, 'CM', colour='#555555')
    # (d) 比較に使うランダム媒質（計算に使った指数関数型の媒質の，震源を通る断面）
    c.write(0.3, 4.15, '(d) For comparison: a random medium without cracks', 8.5)
    palette = str(Path(SCRATCH.name) / 'cluster_concept.cpt')
    limit = dc.CLIP * max(setting['strength'] for setting in dc.MEDIA.values())
    pygmt.makecpt(cmap=f'{SLOW},{EVEN},{FAST}', series=[-limit, limit], continuous=True, background='o', output=palette)
    spot = dc.grid_of(cells)
    x = (np.arange(spot['n']) - spot['origin'] + 0.5) / cells
    field = dc.fluctuation('exponential', cells)[:, :, spot['origin']]
    c.move(0.3, 0.4)
    view = dict(region=[-dc.HALF, dc.HALF, -dc.HALF, dc.HALF], projection=f'X{box}c')
    fig.grdimage(grid=xarray.DataArray(field.T, coords={'y': x, 'x': x}, dims=('y', 'x')), cmap=palette, **view)
    fig.plot(x=dc.DISTANCE * np.cos(turn), y=dc.DISTANCE * np.sin(turn), pen=f'0.5p,{GREY},1_1.5:0', **view)
    fig.plot(x=dc.DISTANCE * around[:, 0], y=dc.DISTANCE * around[:, 1], style='i0.2c', fill=INK, pen='0.4p,white', **view)
    fig.plot(x=[0], y=[0], style='a0.34c', fill='white', pen=f'0.5p,{INK}', **view)
    fig.plot(x=[-dc.HALF, dc.HALF, dc.HALF, -dc.HALF, -dc.HALF], y=[-dc.HALF, -dc.HALF, dc.HALF, dc.HALF, -dc.HALF],
             pen=f'0.5p,{GREY}', **view)
    for k, text in enumerate(('no cracks', 'wave speeds and density fluctuate', '(red: slow, blue: fast)',
                              'correlation distance: a', 'exponential or Gaussian type', 'finite differences only')):
        c.write(3.95, 3.5 - 0.42 * k, text, 7.5)
    # (e) 記録から読む量．計算した包絡線（空のクラック群，境界積分法）に，表で使う時間の範囲を重ねる
    c.write(8.75, 4.15, '(e) What is read from the records', 8.5)
    cover = _columns('disc_cluster_envelope.csv')
    exact = f'exact{dc.SHOWN}'
    c.move(9.9, 1.15)
    top = 30.0
    view = dict(region=[0, dc.END, 1e-4, top], projection='X6.8c/2.75cl')
    for low, high in (dc.EARLY, dc.CODA):
        fig.plot(x=[low, high, high, low], y=[1e-4, 1e-4, top, top], fill=PAPER, **view)
    fig.plot(x=cover['time'], y=np.maximum(cover[f'none_{exact}_all'], 1e-9), pen=f'0.7p,{GREY}', **view)
    fig.plot(x=cover['time'], y=np.maximum(cover[f'dry_{exact}_all'], 1e-9), pen=f'1.3p,{COLOUR["dry"]}', **view)
    fig.basemap(frame=['WSrt', 'xa10f2+lTime (a / S-wave speed)', 'ya1p+lMean-square velocity'], **view)
    small = f'6.5p,{FONT},{INK}'
    fig.plot(x=[5.9, 9.2], y=[3.6, 1.15], pen=f'0.4p,{INK}', **view)
    for x, y, text, justify in ((0.7, 13.0, 'peak: height', 'LM'), (0.7, 4.2, 'and delay', 'LM'),
                                (np.mean(dc.EARLY), 13.0, 'just after', 'CM'), (np.mean(dc.EARLY), 4.2, 'direct wave', 'CM'),
                                (np.mean(dc.CODA), 13.0, 'coda:', 'CM'), (np.mean(dc.CODA), 4.2, 'level and decay time', 'CM'),
                                (13.8, 2.5e-4, 'no cracks', 'LM'), (24.3, 0.03, 'with cracks (dry)', 'LM')):
        fig.text(x=x, y=y, text=text, font=small, justify=justify, no_clip=True, **view)
    c.save('cluster_concept', pdf)


def cluster_model(pdf=False, cells=12):
    """クラック群とランダム媒質の計算で仮定した構造．

    (a) クラックの並びを斜めから見た図，(b) 震源を通る断面（z = 0），(c, d) ランダム媒質の同じ断面．
    """
    import pygmt
    import xarray
    from validation import disc_cluster as dc
    from validation import disc_many as dm
    centres, normals = dc.discs()
    axes = dm.frames(normals)
    points = dc.receivers()
    turn = np.linspace(0, 2 * np.pi, 121)
    size, left, right, low, high = 6.6, 1.3, 9.4, 2.55, 10.75
    c = Sheet(17.0, high + size + 0.6)
    fig = c.fig
    rings = ((dc.SPHERE, '3_2:0'), (dc.DISTANCE, '1_1.5:0'))
    # (a) 斜めから見た図．遠いものから順に描く
    look, half = _looking(-58.0, 22.0), 7.7
    c.move(left - 0.6, high)
    view = dict(region=[-half, half, -half, half], projection=f'X{size}c')
    fig.basemap(frame='+n', **view)
    for radius, dash in rings:
        fig.plot(x=radius * np.cos(turn), y=radius * np.sin(turn), pen=f'0.5p,{GREY},{dash}', **view)
    things = [(look[2] @ centre, 'disc', k) for k, centre in enumerate(centres)]
    things += [(look[2] @ point, 'receiver', k) for k, point in enumerate(points)] + [(0.0, 'source', 0)]
    for depth, kind, k in sorted(things):
        if kind == 'disc':
            edge = (centres[k] + np.cos(turn)[:, None] * axes[k, 0] + np.sin(turn)[:, None] * axes[k, 1]) @ look[:2].T
            shade = _mix(_mix('#7e8ea3', '#dfe6ee', abs(axes[k, 2] @ look[2])), '#ffffff', 0.35 * (1 - (depth + 5.5) / 11))
            fig.plot(x=edge[:, 0], y=edge[:, 1], fill=shade, pen='0.35p,#2f3b4a', **view)
        elif kind == 'receiver':
            spot = look[:2] @ points[k]
            fig.plot(x=[spot[0]], y=[spot[1]], style='i0.2c', fill=INK if depth > 0 else 'white', pen=f'0.4p,{INK}', **view)
        else:
            fig.plot(data=[[0.0, 0.0, *(look[:2] @ (2.6 * dc.FORCE))]], style='v0.2c+e+h0.3+s', pen=f'1.1p,{ACCENT}',
                     fill=ACCENT, **view)
            fig.plot(x=[0], y=[0], style='a0.38c', fill=ACCENT, pen=f'0.4p,{INK}', **view)
    corner = np.array([-6.7, -6.6])
    for name, axis in zip('xyz', np.eye(3)):
        tip = corner + 1.5 * (look[:2] @ axis)
        fig.plot(data=[[*corner, *tip]], style='v0.14c+e+h0.3+s', pen=f'0.7p,{INK}', fill=INK, **view)
        fig.text(x=tip[0], y=tip[1], text=name, font=f'8p,{FONT}-Oblique,{INK}', justify='CM',
                 offset='{:.2f}c/{:.2f}c'.format(*(0.22 * (tip - corner) / np.linalg.norm(tip - corner))), no_clip=True, **view)
    title(fig, f'(a) {dc.COUNT} disc-shaped cracks of radius a, seen at an angle')
    # (b) 震源を通る断面
    edge = dc.HALF + dc.LAYER / cells
    c.move(right, high)
    view = dict(region=[-edge, edge, -edge, edge], projection=f'X{size}c')
    fig.plot(x=[-edge, edge, edge, -edge], y=[-edge, -edge, edge, edge], fill=PAPER, **view)
    fig.plot(x=[-dc.HALF, dc.HALF, dc.HALF, -dc.HALF], y=[-dc.HALF, -dc.HALF, dc.HALF, dc.HALF], fill='white', **view)
    for radius, dash in rings:
        fig.plot(x=radius * np.cos(turn), y=radius * np.sin(turn), pen=f'0.5p,{GREY},{dash}', **view)
    for first, second in _chords(centres, normals):
        fig.plot(x=[first[0], second[0]], y=[first[1], second[1]], pen='1.1p,#2f3b4a', **view)
    near = np.abs(points[:, 2]) <= 1.0
    fig.plot(x=points[near, 0], y=points[near, 1], style='i0.2c', fill=INK, pen=f'0.4p,{INK}', **view)
    fig.plot(data=[[0.0, 0.0, *(2.6 * dc.FORCE[:2])]], style='v0.2c+e+h0.3+s', pen=f'1.1p,{ACCENT}', fill=ACCENT, **view)
    fig.plot(x=[0], y=[0], style='a0.38c', fill=ACCENT, pen=f'0.4p,{INK}', **view)
    fig.basemap(frame=['WSrt', 'xa4f1+lx / a', 'ya4f1+ly / a'], **view)
    title(fig, '(b) Section through the source (z = 0)')
    # (c, d) ランダム媒質
    palette = str(Path(SCRATCH.name) / 'cluster_fluctuation.cpt')
    limit = dc.CLIP * max(setting['strength'] for setting in dc.MEDIA.values())
    pygmt.makecpt(cmap=f'{SLOW},{EVEN},{FAST}', series=[-limit, limit], continuous=True, background='o', output=palette)
    spot = dc.grid_of(cells)
    x = (np.arange(spot['n']) - spot['origin'] + 0.5) / cells
    for k, name in enumerate(dc.MEDIA):
        field = dc.fluctuation(name, cells)[:, :, spot['origin']]
        c.move((left, right)[k], low)
        fig.grdimage(grid=xarray.DataArray(field.T, coords={'y': x, 'x': x}, dims=('y', 'x')), cmap=palette, **view)
        fig.plot(x=dc.DISTANCE * np.cos(turn), y=dc.DISTANCE * np.sin(turn), pen=f'0.5p,{GREY},1_1.5:0', **view)
        fig.plot(x=points[near, 0], y=points[near, 1], style='i0.2c', fill=INK, pen='0.4p,white', **view)
        fig.plot(x=[0], y=[0], style='a0.38c', fill='white', pen=f'0.5p,{INK}', **view)
        fig.basemap(frame=['WSrt', 'xa4f1+lx / a', 'ya4f1+ly / a'], **view)
        title(fig, f'({"cd"[k]}) {RANDOM_NAMES[name].capitalize()}, same section')
    # 凡例と色の目盛り
    row = high - 0.45
    c.key(left - 0.6, row, 'point force', style='a0.32c', fill=ACCENT, pen=f'0.4p,{INK}', length=0.3, size=7.5)
    c.key(left + 1.55, row, '', style='i0.2c', fill=INK, pen=f'0.4p,{INK}', length=0.25, size=7.5)
    c.key(left + 1.85, row, f'receivers, front and back (r = {dc.DISTANCE:g} a)', style='i0.2c', fill='white', pen=f'0.4p,{INK}',
          length=0.25, size=7.5)
    c.key(left - 0.6, row - 0.4, f'sphere holding the crack centres (r = {dc.SPHERE:g} a)', pen=f'0.5p,{GREY},3_2:0', length=0.6,
          size=7.5)
    c.move(left, 1.05)
    bar = np.linspace(-limit, limit, 241)
    strip = xarray.DataArray(np.tile(bar, (2, 1)), coords={'y': [0.0, 1.0], 'x': bar}, dims=('y', 'x'))
    view = dict(region=[-limit, limit, 0, 1], projection=f'X{size}c/0.24c')
    fig.grdimage(grid=strip, cmap=palette, **view)
    fig.basemap(frame=['wSne', 'xa0.2f0.1+lFluctuation of the P and S speeds, ln(V / V@-0@-)'], **view)
    first, second = dc.MEDIA.values()
    notes = (f'Random media: correlation distance {first["correlation"]:g} a;',
             f'r.m.s. fluctuation {100 * first["strength"]:g} % in (c), {100 * second["strength"]:g} % in (d);',
             f'density varies as V@+{dc.BIRCH:g}@+; no fluctuation beyond r = {dc.COVER[1]:g} a.',
             f'Grey band in (b): absorbing layer of the grid ({cells} cells per a).',
             'Receivers shown in (b) to (d) lie within a of the section.')
    for k, text in enumerate(notes):
        c.write(right, 1.72 - 0.36 * k, text, 7.5)
    c.save('cluster_model', pdf)


# 媒質ごとの色．線の色（1 色）と，帯域を分けるときの濃淡（低い帯域ほど淡い）
MEDIUM_COLOUR = {**COLOUR, 'exponential': RANDOM_SHADES['exponential'][1], 'gaussian': RANDOM_SHADES['gaussian'][1]}
MEDIUM_SHADES = {'dry': SHADES['dry'], 'gas': ('#00493d', '#008a71', '#2fbfa3', '#8fe0cf'), 'liquid': SHADES['liquid'],
                 **RANDOM_SHADES}
MEDIUM_NAMES = {'none': 'no cracks', 'dry': 'dry cracks', 'gas': 'gas-filled cracks', 'liquid': 'liquid-filled cracks',
                'exponential': 'exponential-type medium', 'gaussian': 'Gaussian-type medium'}
# 図に示す波形：(成分の名前, 見出し, 振幅に掛ける倍率)．A は力の向きに近い観測点，B は力に垂直な向きに近い観測点
TRACES = (('side_across', 'B transverse', 1), ('axis_radial', 'A radial', 2), ('side_radial', 'B radial', 4),
          ('axis_across', 'A transverse', 2))
SWING = 0.38                        # 波形の振幅 1（母岩だけの包絡線の最大値の平方根）を，波形の間隔の何倍に描くか
RECEIVER_NOTE = ('A: the receiver nearest to the direction of the force.  B: the receiver nearest to the plane normal to it.',
                 'Without scatterers, A radial is the P pulse and B transverse the S pulse; B radial and A transverse are small.')


def _columns(name):
    rows = read(name)
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}


def _smooth(values, width):
    """幅 width 点の移動平均．"""
    return np.convolve(values, np.ones(width) / width, mode='same')


def cluster_fillings(pdf=False):
    """クラック群の波形と包絡線を，中身（空，ガス，液体）ごとに並べ，境界積分法と差分法を重ねる．

    上段：2 つの観測点の波形．中段：観測点について平均した包絡線．下段：包絡線の比（差分法 ÷ 境界積分法）を格子ごとに．
    """
    from validation import disc_cluster as dc
    wave, cover = _columns('disc_cluster_waveform.csv'), _columns('disc_cluster_envelope.csv')
    time = wave['time']
    exact, grid = f'exact{dc.SHOWN}', f'grid{dc.SHOWN}'
    left, width, gap = 2.35, 4.45, 0.45
    tall, mid, low = 6.4, 3.5, 3.0
    base = 3.1
    rows = (base + low + 0.55 + mid + 0.55, base + low + 0.55, base)
    c = Sheet(17.0, rows[0] + tall + 0.65)
    fig = c.fig
    window = int(round(2.0 / dc.SAMPLE)) | 1
    show = lambda values: np.maximum(values, 1e-9)
    for column, kind in enumerate(dc.CRACKED):
        x0 = left + column * (width + gap)
        # 波形
        c.move(x0, rows[0])
        view = dict(region=[0, dc.END, -0.6, len(TRACES) - 0.4], projection=f'X{width}c/{tall}c')
        fig.basemap(frame=['wsrt', 'xa10f2'], **view)
        title(fig, f'({"abc"[column]}) {MEDIUM_NAMES[kind].capitalize()}')
        for row, (name, label, gain) in enumerate(TRACES):
            level = len(TRACES) - 1 - row
            fig.plot(x=time, y=level + gain * SWING * wave[f'none_{exact}_{name}'], pen=f'0.7p,{GREY}', **view)
            fig.plot(x=time, y=level + gain * SWING * wave[f'{kind}_{exact}_{name}'], pen=f'2.2p,{PALE[kind]}', **view)
            fig.plot(x=time, y=level + gain * SWING * wave[f'{kind}_{grid}_{name}'], pen=f'0.5p,{INK}', **view)
        # 包絡線
        c.move(x0, rows[1])
        view = dict(region=[0, dc.END, 1e-4, 3], projection=f'X{width}c/{mid}cl')
        fig.basemap(frame=['Wsrt' if column == 0 else 'wsrt', 'xa10f2',
                           'ya1p' + ('+lMean-square velocity' if column == 0 else '')], **view)
        fig.plot(x=time, y=show(cover[f'none_{exact}_all']), pen=f'0.7p,{GREY}', **view)
        fig.plot(x=time, y=show(cover[f'{kind}_{exact}_all']), pen=f'2.2p,{PALE[kind]}', **view)
        fig.plot(x=time, y=show(cover[f'{kind}_{grid}_all']), pen=f'0.5p,{INK}', **view)
        # 包絡線の比
        c.move(x0, rows[2])
        view = dict(region=[0, dc.END, 0.5, 3.0], projection=f'X{width}c/{low}cl')
        fig.basemap(frame=['WSrt' if column == 0 else 'wSrt', 'xa10f2+lTime (a / S-wave speed)',
                           f'y{ticks([0.5, 0.7, 1, 1.4, 2, 3], [0.6, 0.8, 0.9, 1.2, 1.7, 2.5])}'
                           + ('+lEnvelope, grid / integral' if column == 0 else '')], **view)
        fig.plot(x=[0, dc.END, dc.END, 0], y=[0.9, 0.9, 1.1, 1.1], fill=PAPER, **view)
        fig.plot(x=[0, dc.END], y=[1, 1], pen=f'0.4p,{GREY}', **view)
        for cells, shade in zip(dc.SIZES, MEDIUM_SHADES[kind][2::-1]):
            known = _smooth(cover[f'{kind}_exact{cells}_all'], window)
            found = _smooth(cover[f'{kind}_grid{cells}_all'], window)
            seen = (known > 1e-4) & (time > 1.0) & (time < dc.END - 1.0)
            fig.plot(x=time[seen], y=(found / known)[seen], pen=f'1p,{shade}', **view)
    for row, (name, label, gain) in enumerate(TRACES):
        height = rows[0] + tall * (len(TRACES) - 1 - row + 0.6) / len(TRACES)
        c.write(left - 0.15, height + 0.17, label, 7.5, 'MR')
        c.write(left - 0.15, height - 0.17, f'@~\\264@~ {gain}', 7, 'MR', colour='#555555')
    foot = base - 1.2
    for k, kind in enumerate(dc.CRACKED):
        c.key(left + 0.34 * k, foot, '', pen=f'2.2p,{PALE[kind]}', length=0.3)
    c.write(left + 1.12, foot, 'boundary integral method', 7.5)
    c.key(left + 4.9, foot, f'finite difference, {dc.SHOWN} cells per radius', pen=f'0.5p,{INK}', length=0.6, size=7.5)
    c.key(left + 10.6, foot, 'no cracks', pen=f'0.7p,{GREY}', length=0.6, size=7.5)
    c.write(left, foot - 0.42, 'Bottom row, grid cells per radius:', 7.5)
    for step, cells in enumerate(dc.SIZES):
        x = left + 4.55 + 1.75 * step
        for k, kind in enumerate(dc.CRACKED):
            c.key(x + 0.3 * k, foot - 0.42, '', pen=f'1p,{MEDIUM_SHADES[kind][2 - step]}', length=0.26)
        c.write(x + 1.0, foot - 0.42, f'{cells}', 7.5)
    c.key(left + 10.6, foot - 0.42, 'within 10 %', band=PAPER, length=0.6, size=7.5)
    notes = RECEIVER_NOTE + (f'Mean-square velocity: mean over the {dc.RECEIVERS} receivers (three components), divided by its '
                             'peak without cracks.',)
    for step, text in enumerate(notes):
        c.write(left, foot - 0.84 - 0.36 * step, text, 7)
    c.save('cluster_fillings', pdf)


def cluster_media(pdf=False):
    """クラック群（空，ガス，液体）とランダム媒質（指数関数型，ガウス型）の波形と包絡線を並べる．

    上段：3 つの成分の波形を媒質ごとに重ねる．中段：観測点について平均した包絡線（ほかの媒質を灰色で重ねる）．
    下段：帯域ごとの包絡線．クラック群は境界積分法，ランダム媒質は差分法．
    """
    from validation import disc_cluster as dc
    wave, cover = _columns('disc_cluster_waveform.csv'), _columns('disc_cluster_envelope.csv')
    time = wave['time']
    exact, grid = f'exact{dc.SHOWN}', f'grid{dc.SHOWN}'
    media = dc.CRACKED + tuple(dc.MEDIA)
    method = {**{name: exact for name in ('none',) + dc.CRACKED}, **{name: grid for name in dc.MEDIA}}
    left = 2.35
    tall, mid = 7.4, 3.2
    base = 2.9
    rows = (base + 2 * mid + 2.4, base + mid + 0.85, base)
    short = {'none': 'no scatterers', 'dry': 'dry', 'gas': 'gas-filled', 'liquid': 'liquid-filled',
             'exponential': 'exponential', 'gaussian': 'Gaussian'}
    c = Sheet(17.0, rows[0] + tall + 0.65)
    fig = c.fig
    # 波形
    width, gap = 4.45, 0.45
    shown = (TRACES[1], TRACES[0], TRACES[2])
    stacked = ('none',) + media
    for column, (name, label, gain) in enumerate(shown):
        x0 = left + column * (width + gap)
        c.move(x0, rows[0])
        view = dict(region=[0, dc.END, -0.75, len(stacked) - 0.25], projection=f'X{width}c/{tall}c')
        fig.basemap(frame=['wSrt', 'xa10f2+lTime (a / S-wave speed)'], **view)
        title(fig, f'({"abc"[column]}) {label}' + (f', amplitude @~\\264@~ {gain}' if gain != 1 else ''))
        for row, medium in enumerate(stacked):
            level = len(stacked) - 1 - row
            colour = GREY if medium == 'none' else MEDIUM_COLOUR[medium]
            fig.plot(x=time, y=level + gain * SWING * wave[f'{medium}_{method[medium]}_{name}'], pen=f'0.7p,{colour}', **view)
    for row, medium in enumerate(stacked):
        words = short[medium] + ('-type' if medium in dc.MEDIA else '')
        c.write(left - 0.15, rows[0] + tall * (len(stacked) - 1 - row + 0.75) / len(stacked), words, 7.5, 'MR')
    # 包絡線（全帯域）と，帯域ごとの包絡線
    width, gap = 2.65, 0.25
    names = list(dc.BANDS)
    for column, medium in enumerate(media):
        x0 = left + column * (width + gap)
        c.move(x0, rows[1])
        view = dict(region=[0, dc.END, 1e-4, 3], projection=f'X{width}c/{mid}cl')
        fig.basemap(frame=['WSrt' if column == 0 else 'wSrt', 'xa10f5',
                           'ya1p' + ('+lMean-square velocity' if column == 0 else '')], **view)
        show = lambda values: np.maximum(values, 1e-9)
        for other in media:
            if other != medium:
                fig.plot(x=time, y=show(cover[f'{other}_{method[other]}_all']), pen='0.5p,#c9c9c9', **view)
        fig.plot(x=time, y=show(cover[f'none_{exact}_all']), pen=f'0.6p,{INK},2_1.5', **view)
        fig.plot(x=time, y=show(cover[f'{medium}_{method[medium]}_all']), pen=f'1.3p,{MEDIUM_COLOUR[medium]}', **view)
        title(fig, f'({"defgh"[column]}) ' + short[medium].capitalize())
        c.move(x0, rows[2])
        fig.basemap(frame=['WSrt' if column == 0 else 'wSrt', 'xa10f5' + ('+lTime (a / S-wave speed)' if column == 2 else ''),
                           'ya1p' + ('+lMean-square velocity' if column == 0 else '')], **view)
        for band, shade in zip(names, MEDIUM_SHADES[medium][2::-1]):
            fig.plot(x=time, y=show(cover[f'{medium}_{method[medium]}_{band}']), pen=f'1p,{shade}', **view)
    foot = base - 1.05
    c.key(left, foot + 0.02, 'this medium', pen=f'1.3p,{MEDIUM_COLOUR["dry"]}', length=0.6, size=7.5)
    c.key(left + 2.7, foot + 0.02, 'the other four media', pen='0.5p,#c9c9c9', length=0.6, size=7.5)
    c.key(left + 6.5, foot + 0.02, 'no scatterers', pen=f'0.6p,{INK},2_1.5', length=0.6, size=7.5)
    c.write(left, foot - 0.4, 'Bottom row, bands of k@-s@-a (darker = higher):', 7.5)
    for step, (low, high) in enumerate(dc.BANDS.values()):
        c.key(left + 5.9 + 2.5 * step, foot - 0.4, f'{low:g} to {high:g}', pen=f'1p,{MEDIUM_SHADES["dry"][2 - step]}',
              length=0.6, size=7.5)
    notes = (f'Cracks: boundary integral method.  Random media: finite difference, {dc.SHOWN} cells per radius.',
             f'Envelopes: mean over the {dc.RECEIVERS} receivers (three components), divided by the peak without scatterers '
             'in that band.', RECEIVER_NOTE[0])
    for step, text in enumerate(notes):
        c.write(left, foot - 0.82 - 0.36 * step, text, 7)
    c.save('cluster_media', pdf)


DRAWINGS = {'concept': concept, 'attenuation': attenuation, 'transport': transport, 'published': published,
            'waveform': waveform, 'envelope': envelope, 'grid_cells': grid_cells, 'grid_accuracy': grid_accuracy,
            'cluster_concept': cluster_concept, 'cluster_model': cluster_model, 'cluster_fillings': cluster_fillings,
            'cluster_media': cluster_media}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('names', nargs='*', help=f"描く図（省くと全部）：{' '.join(DRAWINGS)}")
    parser.add_argument('--pdf', action='store_true', help='PDF も書く')
    args = parser.parse_args()
    for name in args.names or DRAWINGS:
        DRAWINGS[name](args.pdf)
