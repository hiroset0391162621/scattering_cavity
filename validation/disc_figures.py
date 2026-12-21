"""円盤状のクラック（3 次元）のまとめ（docs/disc_cracks.md）の図．PyGMT で描く．

    .venv/bin/python -m validation.disc_figures                 # 全部の図を docs/figures/disc_*.png に書く
    .venv/bin/python -m validation.disc_figures concept envelope  # 名前を挙げた図だけ

図は concept（モデルの概念図），attenuation（減衰．2 次元と 3 次元），transport（輸送平均自由行程と，観測を説明する
のに必要な密度），published（公表された差分計算との比較），waveform（その波形），envelope（3 次元の包絡線）の 6 枚．

図の材料は，validation.disc の結果（results/disc_*.csv．compare と published を先に実行しておく）と，
observations/theory_grid.py の 2 つの表，observations/mean_free_path.csv である．
3 次元の包絡線（envelope）だけはここで計算し（約 1 分），results/disc_envelope.csv に残す．
図の中の文字は英語にした（validation.synthetic_figures と同じ理由）．
"""
import argparse
import csv
import warnings

import numpy as np

from crackscatter import Dry, Family, Fluid, FluidFilled, KawaharaYamashita, Rock, disc
from validation.synthetic_figures import (ACCENT, COLOUR, FIGURES, FONT, GREY, INK, PAPER, RESULTS, Canvas,
                                          named_ticks, read, ticks)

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


DRAWINGS = {'concept': concept, 'attenuation': attenuation, 'transport': transport, 'published': published,
            'waveform': waveform, 'envelope': envelope}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('names', nargs='*', help=f"描く図（省くと全部）：{' '.join(DRAWINGS)}")
    parser.add_argument('--pdf', action='store_true', help='PDF も書く')
    args = parser.parse_args()
    for name in args.names or DRAWINGS:
        DRAWINGS[name](args.pdf)
