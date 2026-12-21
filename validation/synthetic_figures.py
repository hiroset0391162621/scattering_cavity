"""合成波形の試験のまとめ（docs/synthetic_test.md）の図．PyGMT で描く．

    .venv/bin/python -m validation.synthetic_figures                    # 全部の図を docs/figures/synthetic_*.png に書く
    .venv/bin/python -m validation.synthetic_figures structure waveforms  # 名前を挙げた図だけ
    .venv/bin/python -m validation.synthetic_figures --pdf              # PDF も書く

PyGMT は，リポジトリの .venv に入れて使う（GMT と Ghostscript が要る）．matplotlib に付いてくる contourpy も使う．

    python3 -m venv .venv --system-site-packages
    .venv/bin/python -m pip install pygmt

図の中の文字は英語にした．GMT の標準のフォントに日本語の字形がないためである．

図の材料は，保存してある合成波形（results/envelopes）と，二段階と一段階の解析の結果（results/*.csv，
results/one_stage_table.npz）である．多数クラックの直接計算はやり直さない．正しい値を入れた一段階のモデルの包絡線だけは
ここで計算し（3 プロセスで約 1 分），results/synthetic_figures_model.npz に残す．
推定値の幅の図（ranges）は，validation.resampling の結果（results/resampling_ranges.csv）を読む．
クラックのない媒質の図（random_*）は，validation.random_medium の結果（results/envelopes の exponential_*.npz と
gaussian_*.npz，results/random_medium*.csv）を読む．random_stiffness だけは，validation.stiffness の結果
（results/stiffness_*.csv）を読む．
"""
import argparse
import csv
import functools
import tempfile
import warnings
from pathlib import Path

import numpy as np

import validation.envelope_data as data
from crackscatter import Family, energy_transport
from crackscatter.meanwave import run_many
from validation import one_stage, two_stage
from validation.dense_media import UNIT

FIGURES = Path(__file__).parent.parent / 'docs' / 'figures'
RESULTS = Path(__file__).parent / 'results'
MODEL = RESULTS / 'synthetic_figures_model.npz'
FONT = 'Helvetica'
INK, GREY, GRID, PAPER, ACCENT = '#0b0b0b', '#8a8985', '#dddddd', '#f1f0ec', '#c8372d'
COLOUR = {'dry': '#257de0', 'liquid': '#f47230', 'gas': '#00b894'}             # ほかの図と同じ割り当て
# 距離 6，12，18，24 の線の色．中身の色の濃淡で，近いほど濃い
SHADES = {'dry': ('#0e3d7e', '#2370cd', '#5ea3ee', '#9dc8f7'), 'liquid': ('#7a300b', '#cf5416', '#f58f5b', '#f9bd9c')}
NAMES = {'dry': 'dry cracks', 'liquid': 'liquid-filled cracks', 'gas': 'gas-filled cracks (C = 1)'}
SOURCES = {'explosion': 'explosion', 'couple': 'shear source'}
BANDS = {'low': 'low band', 'middle': 'middle band', 'high': 'high band'}
CONFIG = dict(FONT_ANNOT_PRIMARY=f'8p,{FONT},black', FONT_LABEL=f'8.5p,{FONT},black', FONT_TITLE=f'9p,{FONT},black',
              MAP_FRAME_PEN='0.6p,black', MAP_TICK_PEN_PRIMARY='0.5p,black', MAP_TICK_LENGTH_PRIMARY='2p',
              MAP_ANNOT_OFFSET_PRIMARY='2p', MAP_LABEL_OFFSET='3p', FORMAT_FLOAT_MAP='%g', MAP_FRAME_TYPE='plain',
              MAP_GRID_PEN_PRIMARY=f'0.25p,{GRID}', FONT_HEADING=f'9p,{FONT},black')
SCRATCH = tempfile.TemporaryDirectory()


class Canvas:
    """1 枚の図．位置を紙の左下からの cm で指定して，パネルや文字を置く．"""

    def __init__(self, width, height):
        import pygmt
        self.fig = pygmt.Figure()
        pygmt.config(**CONFIG)
        self.width, self.height, self.x, self.y = width, height, 0.0, 0.0
        self.fig.basemap(frame='none', **self._whole())
        self.fig.plot(x=[0, width, width, 0], y=[0, 0, height, height], fill='white', **self._whole())

    def _whole(self):
        return dict(region=[0, self.width, 0, self.height], projection='x1c')

    def move(self, x, y):
        """原点を (x, y) に移す．このあとに描くパネルの左下がここに来る．"""
        self.fig.shift_origin(xshift=f'{x - self.x:.4f}c', yshift=f'{y - self.y:.4f}c')
        self.x, self.y = x, y

    def page(self):
        """紙の全体を cm で指す座標に戻し，その region と projection を返す．"""
        self.move(0.0, 0.0)
        return self._whole()

    def write(self, x, y, text, size=8.0, justify='ML', colour=INK, bold=False, angle=0.0, **options):
        """紙の上の位置 (x, y) に文字を書く．"""
        self.fig.text(x=x, y=y, text=text, font=f"{size}p,{FONT}{'-Bold' if bold else ''},{colour}", justify=justify,
                      angle=angle, no_clip=True, **self.page(), **options)

    def key(self, x, y, text, pen=None, fill=None, style=None, band=None, length=0.7, size=8.0):
        """凡例の 1 項目．線（pen），帯（band），記号（style と fill）の見本を描き，右に説明を書く．"""
        page = self.page()
        if band:
            self.fig.plot(x=[x, x + length, x + length, x], y=[y - 0.09, y - 0.09, y + 0.09, y + 0.09], fill=band, **page)
        if style:
            self.fig.plot(x=[x + length / 2], y=[y], style=style, fill=fill, pen=pen, **page)
        elif pen:
            self.fig.plot(x=[x, x + length], y=[y, y], pen=pen, **page)
        if text:
            self.write(x + length + 0.15, y, text, size)

    def save(self, name, pdf=False):
        FIGURES.mkdir(parents=True, exist_ok=True)
        for kind in ('png', 'pdf') if pdf else ('png',):
            self.fig.savefig(FIGURES / f'synthetic_{name}.{kind}', dpi=300)
        print(f'docs/figures/synthetic_{name}.png', flush=True)


def heading(fig, text, size=8.5, lift=0.12):
    """いま描いたパネルの左上の外に，見出しを書く．"""
    fig.text(position='TL', text=text, font=f'{size}p,{FONT},{INK}', justify='BL', offset=f'0c/{lift}c', no_clip=True)


def ticks(values, minor=()):
    """対数の軸に，選んだ値だけ目盛りを書くための指定（frame に渡す）．"""
    path = Path(SCRATCH.name) / f"ticks_{'_'.join(f'{v:g}' for v in values)}_{len(minor)}.txt"
    path.write_text(''.join(f'{v:g} a {v:g}\n' for v in values) + ''.join(f'{v:g} f\n' for v in minor))
    return f'c{path}'


def read(name):
    with open(RESULTS / name, newline='') as f:
        return list(csv.DictReader(f))


@functools.lru_cache(maxsize=None)
def seen(case, band, source):
    """合成波形の包絡線．全部の配置の平均と，配置ごとの並び．"""
    return two_stage.per_seed(case, band, source)


def waves(case, seed, band, source):
    """配置 1 つの速度波形．戻り値は (時刻, クラックがないときの波, 実際の波, 観測点の方位, 円の番号)．

    波は解析信号で，実部が波形，絶対値が包絡線．形は (成分 x と z, 観測点, 時刻)．時刻は震源の波形の中心を 0 とする．
    """
    d = np.load(data.FOLDER / f'{case}_{seed}.npz')
    k = list(data.SOURCES).index(source)
    weight = data.band_weight(d['omega'], band)
    used = weight > 0
    delay = data.delay_of(band)
    when = np.arange(0.0, data.WINDOW - 8.0, data.STEP)
    incident = data.signal(d['incident'][used, k], d['omega'][used], weight[used], when, delay)
    total = incident + data.signal(d['scattered'][used, k], d['omega'][used], weight[used], when, delay)
    return when - delay, incident, total, np.arctan2(d['z'], d['x']), d['ring']


def wavelengths():
    """帯域ごとの代表の角周波数と，母岩での S波の波長（クラックの半長が単位）．"""
    omega = {row['band']: float(row['omega']) for row in read('two_stage_fit.csv') if row['case'] == 'dry'}
    return {band: (omega[band], 2 * np.pi * UNIT.vs / omega[band]) for band in data.BANDS}


def concept(pdf=False):
    """モデルの概念図．(a) クラックの多い領域と波の経路，(b) クラック 1 本とその中身．"""
    rng = np.random.default_rng(3)
    c = Canvas(17.0, 9.7)
    fig, page = c.fig, c.page()
    centre, radius, half = np.array([4.5, 4.45]), 3.6, 0.21
    receivers = centre + np.array([[1.75, 0.55], [-1.45, 2.3], [1.0, -2.75]])
    spots = []                                      # 模式的なクラックの中心．互いに離して置く（計算に使った配置ではない）
    while len(spots) < 80:
        spot = centre + rng.uniform(-radius, radius, 2)
        if (0.6 < np.hypot(*(spot - centre)) < radius - 0.12 and all(np.hypot(*(spot - other)) > 0.5 for other in spots)
                and all(np.hypot(*(spot - other)) > 0.38 for other in receivers)):
            spots.append(spot)
    spots = np.array(spots)
    tilt = rng.uniform(0, np.pi, len(spots))
    reach = half * np.column_stack([np.cos(tilt), np.sin(tilt)])
    blank = np.full(len(spots), np.nan)
    turn = np.linspace(0, 2 * np.pi, 361)
    fig.plot(x=centre[0] + radius * np.cos(turn), y=centre[1] + radius * np.sin(turn), fill=PAPER, pen=f'0.5p,{GREY}', **page)
    fig.plot(x=np.column_stack([spots[:, 0] - reach[:, 0], spots[:, 0] + reach[:, 0], blank]).ravel(),
             y=np.column_stack([spots[:, 1] - reach[:, 1], spots[:, 1] + reach[:, 1], blank]).ravel(), pen=f'1p,{INK}', **page)

    def near(x, y):
        """震源から見て (x, y) に最も近いクラックの中心．"""
        return spots[np.argmin(np.hypot(*(spots - centre - [x, y]).T))]

    pens = {'S': f'0.8p,{INK}', 'P': f'0.8p,{INK},3_2:0'}
    paths = (([centre, receivers[0]], 'S'),
             ([centre, near(-1.9, 0.2), near(-2.7, 1.7), receivers[1]], 'SPS'),
             ([centre, near(0.2, -1.7), near(2.2, -1.5), receivers[2]], 'PPS'),
             ([centre, near(0.9, 1.9), near(2.3, 2.2), centre + [3.55, 3.35]], 'SSP'))
    for points, kinds in paths:
        for k, kind in enumerate(kinds):
            start, end = points[k], points[k + 1]
            if k < len(kinds) - 1:
                fig.plot(x=[start[0], end[0]], y=[start[1], end[1]], pen=pens[kind], **page)
            else:                                   # 最後の区間は矢印．観測点の記号の手前で止める
                end = end - 0.2 * (end - start) / np.hypot(*(end - start))
                fig.plot(data=[[*start, *end]], style='v0.2c+s+e+h0.2', pen=pens[kind], fill=INK, **page)
    fig.plot(x=receivers[:, 0], y=receivers[:, 1], style='i0.32c', fill=ACCENT, pen='0.5p,white', **page)
    fig.plot(x=[centre[0]], y=[centre[1]], style='a0.45c', fill=ACCENT, pen='0.5p,white', **page)

    def note(x, y, text, justify='ML', angle=0.0):
        fig.text(x=x, y=y, text=text, font=f'7.5p,{FONT},{INK}', justify=justify, angle=angle, fill='white@20',
                 clearance='0.04c/0.04c', no_clip=True, **page)

    note(centre[0] - 0.05, centre[1] - 0.38, 'source', 'TC')
    note(receivers[0][0] + 0.25, receivers[0][1], 'receiver')
    middle = (centre + receivers[0]) / 2
    note(middle[0], middle[1] + 0.1, 'direct wave', 'BC', np.degrees(np.arctan2(*(receivers[0] - centre)[::-1])))
    turned = (near(-1.9, 0.2) + near(-2.7, 1.7)) / 2                   # 2 回散乱された経路の途中
    fig.plot(x=[1.35, turned[0]], y=[8.2, turned[1]], pen=f'0.4p,{GREY}', **page)
    c.write(0.3, 8.7, 'scattered many times,', 7.5)
    c.write(0.3, 8.35, 'with conversion between P and S', 7.5)
    c.write(centre[0] + 3.25, centre[1] + 2.15, 'energy leaves', 7.5)
    c.write(centre[0] + 3.25, centre[1] + 1.8, 'the cracked region', 7.5)
    c.write(0.3, 0.75, 'host rock,', 7.5)
    c.write(0.3, 0.4, 'no cracks outside', 7.5)
    c.key(6.75, 0.75, 'S wave', pen=pens['S'], length=0.8, size=7.5)
    c.key(6.75, 0.4, 'P wave', pen=pens['P'], length=0.8, size=7.5)
    c.write(0.3, 9.25, '(a) Region with many cracks: multiple scattering', 8.5)

    left = 10.0
    c.write(left, 9.25, '(b) One crack: length and filling', 8.5)
    middle = np.array([13.2, 7.0])
    fig.plot(x=[middle[0] - 1.4, middle[0] + 1.4], y=[middle[1]] * 2, pen=f'2.4p,{INK}', **page)
    c.write(middle[0] - 1.55, middle[1], 'length 2a', 7.5, 'MR')
    fig.plot(data=[[left + 0.55, 8.5, middle[0] - 0.75, middle[1] + 0.3]], style='v0.22c+s+e+h0.2', pen=f'1.1p,{INK}',
             fill=INK, **page)
    c.write(left, 8.78, 'incident P or S wave', 7.5)
    for angle, kind in ((62, 'S'), (27, 'P'), (-27, 'S'), (-62, 'P')):
        way = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        fig.plot(data=[[*(middle + 0.45 * way), *(middle + 1.9 * way)]], style='v0.2c+s+e+h0.2', pen=pens[kind], fill=INK,
                 **page)
    c.write(middle[0] + 1.95, middle[1] + 0.18, 'scattered', 7.5)
    c.write(middle[0] + 1.95, middle[1] - 0.18, 'P and S', 7.5)
    c.write(left, 4.75, 'Strength, directions and P-S conversion depend on', 7.5)
    c.write(left, 4.4, 'length / wavelength and on what fills the crack:', 7.5)
    fillings = (('dry', 'dry (empty)', ('faces move', 'freely')), ('gas', 'gas', ('acts as a', 'weak spring')),
                ('liquid', 'liquid', ('cannot open or', 'close; slips freely')))
    for k, (kind, name, lines) in enumerate(fillings):
        x = left + 1.05 + 2.4 * k
        fig.plot(data=[[x, 3.55, 0, 1.75, 0.3]], style='e', fill=COLOUR[kind], pen=f'0.5p,{INK}', **page)
        c.write(x, 3.02, name, 8, 'MC', bold=True)
        for m, line in enumerate(lines):
            c.write(x, 2.62 - 0.34 * m, line, 7.5, 'MC')
    c.write(left, 1.2, 'To be estimated from seismogram envelopes:', 7.5)
    c.write(left, 0.85, 'half-length a, crack density (number per', 7.5)
    c.write(left, 0.5, 'unit area × a@+2@+) and filling', 7.5)
    c.save('concept', pdf)


def flow(pdf=False):
    """合成波形による試験の流れ．二段階と一段階の 2 つの道筋．"""
    c = Canvas(17.0, 8.3)
    fig, page = c.fig, c.page()
    columns = (1.75, 5.1, 8.45, 11.8, 15.15)
    rows = dict(two=6.6, data=3.9, one=1.2)
    wide, tall = 2.95, 1.5

    def box(x, y, lines, width=wide, fill='white'):
        fig.plot(x=[x], y=[y], style=f'R{width}c/{tall}c/0.15c', fill=fill, pen=f'0.6p,{INK}', **page)
        for k, line in enumerate(lines):
            c.write(x, y + 0.38 * ((len(lines) - 1) / 2 - k), line, 7 if k else 8, 'MC', bold=k == 0)

    def arrow(start, end, colour=INK):
        fig.plot(data=[[*start, *end]], style='v0.2c+s+e+h0.2', pen=f'0.8p,{colour}', fill=colour, **page)

    def chain(y, ends):
        """同じ行の箱を，左から右へ矢印でつなぐ．ends は (左の箱の右端, 右の箱の左端) の並び．"""
        for start, end in ends:
            arrow((start, y), (end, y))

    edge = lambda k, side: columns[k] + side * wide / 2
    box(columns[0], rows['data'], ('Cracks (known)', 'half-length, density,', 'filling'), fill=PAPER)
    box(columns[1], rows['data'], ('Direct calculation', 'boundary integral, all', 'multiple scattering'), fill=PAPER)
    box(columns[2], rows['data'], ('Synthetic envelopes', '4 distances, 3 bands,', '3 source types'), fill=PAPER)
    chain(rows['data'], [(edge(0, 1), edge(1, -1)), (edge(1, 1), edge(2, -1))])

    box(columns[2], rows['two'], ('Stage 1', 'fit a conventional model', '(S only, isotropic)'))
    box(columns[3], rows['two'], ('Stage 2', 'mean free path per band', 'vs. crack theory'))
    box(columns[4], rows['two'], ('Result', 'half-length, density', '(filling not resolved)'))
    chain(rows['two'], [(edge(2, 1), edge(3, -1)), (edge(3, 1), edge(4, -1))])
    arrow((columns[2], rows['data'] + tall / 2), (columns[2], rows['two'] - tall / 2))

    box(columns[0], rows['one'], ('Crack theory', 'trial cracks: scattering', 'of P and S, conversion'))
    box(columns[1], rows['one'], ('Radiative transfer', 'Monte Carlo simulation', 'of model envelopes'))
    box(columns[2], rows['one'], ('Direct comparison', 'model vs. synthetic', 'envelopes'))
    centre, width = (columns[3] + columns[4]) / 2, columns[4] - columns[3] + wide
    box(centre, rows['one'], ('Result', 'half-length, density, filling', 'also: P share of the source, absorption, region radius'),
        width)
    chain(rows['one'], [(edge(0, 1), edge(1, -1)), (edge(1, 1), edge(2, -1)), (edge(2, 1), edge(3, -1))])
    arrow((columns[2], rows['data'] - tall / 2), (columns[2], rows['one'] + tall / 2))

    arrow((columns[4], rows['two'] - tall / 2), (columns[4], rows['data'] + 0.5), GREY)
    arrow((columns[4], rows['one'] + tall / 2), (columns[4], rows['data'] - 0.5), GREY)
    c.write(columns[4], rows['data'] + 0.18, 'compared with', 7.5, 'MC', colour=GREY)
    c.write(columns[4], rows['data'] - 0.18, 'the known cracks', 7.5, 'MC', colour=GREY)
    for key, k, text in (('data', 0, 'Synthetic test data'), ('two', 2, 'Two-stage method'), ('one', 0, 'One-stage method')):
        c.write(edge(k, -1), rows[key] + tall / 2 + 0.3, text, 8.5, bold=True)
    c.save('flow', pdf)


def structure(pdf=False):
    """計算で仮定した構造．配置 1 のクラック，震源，観測点．"""
    d = np.load(data.FOLDER / 'dry_1.npz')
    reach_x, reach_z = d['crack_half_length'] * np.cos(d['crack_angle']), d['crack_half_length'] * np.sin(d['crack_angle'])
    blank = np.full(len(reach_x), np.nan)                              # 線の切れ目
    line_x = np.column_stack([d['crack_x'] - reach_x, d['crack_x'] + reach_x, blank]).ravel()
    line_z = np.column_stack([d['crack_z'] - reach_z, d['crack_z'] + reach_z, blank]).ravel()
    turn = np.linspace(0, 2 * np.pi, 361)
    placed = d['ring'] >= 0
    size, zoom = 7.0, 13.0                                              # 1.25 + size + 1.45 + size を紙の幅に収める
    c = Canvas(17.0, 11.1)
    fig = c.fig

    c.move(1.25, 3.2)
    view = dict(region=[-44, 44, -44, 44], projection=f'X{size}c')
    fig.basemap(frame=['WSne', 'xa20f10+lx  (unit: crack half-length a)', 'ya20f10+lz'], **view)
    fig.plot(x=data.RADIUS * np.cos(turn), y=data.RADIUS * np.sin(turn), fill=PAPER, pen=f'0.5p,{GREY}', **view)
    fig.plot(x=line_x, y=line_z, pen=f'0.35p,{INK}', **view)
    fig.plot(x=d['x'][placed], y=d['z'][placed], style='c0.05c', fill=ACCENT, **view)
    fig.plot(x=[-zoom, zoom, zoom, -zoom, -zoom], y=[-zoom, -zoom, zoom, zoom, -zoom], pen=f'0.6p,{INK},3_2:0', **view)
    fig.plot(x=[0], y=[0], style='a0.3c', fill=ACCENT, pen='0.4p,white', **view)
    fig.text(x=-zoom, y=zoom + 1.2, text='area of (b)', font=f'7p,{FONT},{INK}', justify='BL', fill='white', **view)
    heading(fig, f"(a) Whole model: {len(d['crack_x'])} cracks within radius {data.RADIUS:g}")

    c.move(1.25 + size + 1.45, 3.2)
    view = dict(region=[-zoom, zoom, -zoom, zoom], projection=f'X{size}c')
    fig.basemap(frame=['WSne+g' + PAPER, 'xa5f1+lx', 'ya5f1+lz'], **view)
    for radius in list(data.RINGS)[:2]:
        fig.plot(x=radius * np.cos(turn), y=radius * np.sin(turn), pen=f'0.4p,{ACCENT},1_2:0', **view)
    fig.plot(x=data.CLEAR * np.cos(turn), y=data.CLEAR * np.sin(turn), pen=f'0.5p,{GREY},3_2:0', **view)
    fig.plot(x=line_x, y=line_z, pen=f'1p,{INK}', **view)
    fig.plot(x=d['x'][placed], y=d['z'][placed], style='c0.13c', fill=ACCENT, pen='0.4p,white', **view)
    fig.plot(x=[0], y=[0], style='a0.42c', fill=ACCENT, pen='0.5p,white', **view)
    for radius in list(data.RINGS)[:2]:
        fig.text(x=radius * np.cos(np.radians(52)), y=radius * np.sin(np.radians(52)), text=f'r = {radius:g}',
                 font=f'7.5p,{FONT},{INK}', justify='BL', offset='0.08c/0.08c', fill='white@25', **view)
    heading(fig, '(b) Around the source')

    c.key(1.25, 1.75, 'source', style='a0.3c', fill=ACCENT, pen='0.4p,white', length=0.5)
    c.key(1.25, 1.3, 'receivers on four circles (r = 6, 12, 18, 24)', style='c0.13c', fill=ACCENT, pen='0.4p,white',
          length=0.5)
    c.key(1.25, 0.85, f"crack, length 2 ({len(d['crack_x'])} in this layout)", pen=f'1p,{INK}', length=0.5)
    c.key(1.25, 0.4, f'no crack centres inside this circle (r = {data.CLEAR:g})', pen=f'0.5p,{GREY},3_2:0', length=0.5)
    scale = size / (2 * zoom)                                           # (b) の 1 単位の長さ（cm）
    left = 1.25 + size + 1.45
    c.write(left, 2.2, 'Lengths at the scale of (b)', 7.5, colour=GREY)
    c.key(left, 1.75, 'crack length: 2', pen=f'1p,{INK}', length=data.LENGTH * scale)
    for row, (band, (_, length)) in zip((1.3, 0.85, 0.4), wavelengths().items()):
        c.key(left, row, f'S wavelength, {BANDS[band]}: {length:.1f}', pen=f'2.2p,{GREY}', length=length * scale)
    c.save('structure', pdf)


def waveforms(pdf=False, band='middle', seed=1):
    """波形の例．1 つの配置で，距離ごとに 1 点ずつ．クラックがない場合，空，液体入りを並べる．"""
    rows = (('couple', 'Shear source, transverse component of velocity'),
            ('explosion', 'Explosion, radial component of velocity'))
    columns = ((None, 'no cracks', GREY), ('dry', NAMES['dry'], COLOUR['dry']), ('liquid', NAMES['liquid'], COLOUR['liquid']))
    width, height, left, gap = 4.75, 5.0, 1.25, 0.35
    c = Canvas(17.0, 14.3)
    fig = c.fig
    letters = iter('abcdef')
    for i, (source, title) in enumerate(rows):
        bottom = 8.2 - i * 6.9
        for j, (case, name, colour) in enumerate(columns):
            t, quiet, shaken, angle, ring = waves(case or 'dry', seed, band, source)
            c.move(left + j * (width + gap), bottom)
            view = dict(region=[-4, 64, 0, 29], projection=f'X{width}c/{height}c')
            frame = ['xa20f10' + ('+lTime from the source pulse (a / V@-S@-)' if i == 1 else ''),
                     'ya6f6' + ('+lDistance from the source (a)' if j == 0 else '')]
            fig.basemap(frame=[('W' if j == 0 else 'w') + 'Sne', *frame], **view)
            distance = np.array([0.0, 29.0])
            fig.plot(x=distance / UNIT.vp, y=distance, pen=f'0.4p,{GREY},3_2:0', **view)
            fig.plot(x=distance / UNIT.vs, y=distance, pen=f'0.4p,{GREY},3_2:0', **view)
            for kind, speed in (('P', UNIT.vp), ('S', UNIT.vs)):
                fig.text(x=27.6 / speed, y=27.6, text=kind, font=f'7.5p,{FONT},{GREY}', justify='ML', offset='0.08c/0c', **view)
            for n, radius in enumerate(data.RINGS):
                on = np.where(ring == n)[0]
                p = on[np.argmin(abs(np.angle(np.exp(1j * (angle[on] - np.pi / 4)))))]     # 方位 45° に最も近い点
                turn = np.array([np.cos(angle[p]), np.sin(angle[p])] if source == 'explosion'
                                else [-np.sin(angle[p]), np.cos(angle[p])])
                plain, wave = turn @ quiet[:, p], turn @ (shaken if case else quiet)[:, p]
                gain = 2.3 / abs(plain).max()                           # クラックがないときの最大振幅で割る
                for sign in (1, -1):
                    fig.plot(x=t, y=radius + sign * gain * abs(wave), pen=f'0.4p,{INK}', **view)
                fig.plot(x=t, y=radius + gain * wave.real, pen=f'0.6p,{colour}', **view)
            heading(fig, f'({next(letters)}) {name}')
        c.write(left, bottom + height + 0.72, title, 9, bold=True)
    for k, colour in enumerate((GREY, COLOUR['dry'], COLOUR['liquid'])):
        c.key(left + 0.45 * k, 0.35, '', pen=f'0.6p,{colour}', length=0.35)
    c.write(left + 1.4, 0.35, 'waveform (each trace is divided by the peak amplitude without cracks at the same point)')
    c.key(left + 13.6, 0.35, 'envelope', pen=f'0.4p,{INK}', length=0.5)
    c.save('waveforms', pdf)


def envelope_making(pdf=False, band='middle', source='couple', n=1):
    """波形から包絡線を作る過程．観測点ごとのエネルギー密度，円周上の平均，配置についての平均．"""
    radius = list(data.RINGS)[n]
    width, height, left, gap = 7.2, 4.3, 1.45, 0.6
    region = [-4, 72, 2e-6, 6e-2]
    c = Canvas(17.0, 12.9)
    fig = c.fig
    for j, case in enumerate(data.CASES):
        colour = COLOUR[case]
        t, _, shaken, angle, ring = waves(case, 1, band, source)
        on = ring == n
        each_point = UNIT.rho * (abs(shaken[:, on]) ** 2).sum(0) / 2                # (観測点, 時刻)
        whole, each = seen(case, band, source)
        around = data._ring_weights(angle[on]) @ each_point
        each_point = each_point * (each[0]['energy'][n].max() / around.max())       # 震源のエネルギーで割った値に直す
        assert np.allclose(data._ring_weights(angle[on]) @ each_point, each[0]['energy'][n], rtol=1e-6, atol=1e-12)
        view = dict(region=region, projection=f'X{width}c/{height}cl')
        frame = [('W' if j == 0 else 'w') + 'Sne', 'ya1pf3' + ('+lEnergy density / source energy' if j == 0 else '')]

        c.move(left + j * (width + gap), 7.55)
        fig.basemap(frame=[*frame, 'xa20f10'], **view)
        blank = np.full((len(each_point), 1), np.nan)
        fig.plot(x=np.column_stack([np.tile(t, (len(each_point), 1)), blank]).ravel(),
                 y=np.column_stack([np.maximum(each_point, region[2] / 10), blank]).ravel(), pen=f'0.2p,{GREY}@40', **view)
        fig.plot(x=t, y=each[0]['energy'][n], pen=f'1.3p,{colour}', **view)
        heading(fig, f"({'ab'[j]}) {NAMES[case]}: each receiver, one layout")

        c.move(left + j * (width + gap), 2.1)
        fig.basemap(frame=[*frame, 'xa20f10+lTime from the source pulse (a / V@-S@-)'], **view)
        fig.plot(x=whole['time'], y=whole['homogeneous'][n], pen=f'0.7p,{GREY},3_2:0', **view)
        for one in each:
            fig.plot(x=one['time'], y=one['energy'][n], pen=f'0.5p,{colour}', **view)
        fig.plot(x=whole['time'], y=whole['energy'][n], pen=f'1.1p,{INK}', **view)
        heading(fig, f"({'cd'[j]}) {NAMES[case]}: each layout and the mean")
    count = int((np.load(data.FOLDER / 'dry_1.npz')['ring'] == n).sum())
    c.key(left, 0.85, f'single receiver ({count} points at r = {radius:g})', pen=f'0.3p,{GREY}')
    c.key(left + 7.8, 0.85, '', pen=f"1.3p,{COLOUR['dry']}", length=0.5)
    c.key(left + 8.4, 0.85, 'mean over the circle, one layout', pen=f"1.3p,{COLOUR['liquid']}", length=0.5)
    c.key(left, 0.35, f'mean over the circle and {len(data.SEEDS)} layouts (the envelope used in the analysis)',
          pen=f'1.1p,{INK}')
    c.key(left + 11.6, 0.35, 'without cracks', pen=f'0.7p,{GREY},3_2:0')
    c.save('envelope_making', pdf)


SHOWN = two_stage.SHOWN         # 包絡線の図に描く円（半径 6，12，24）


def spread(positions, gap):
    """近すぎる位置を，順序を保ったまま gap 以上に離す．"""
    order = np.argsort(positions)
    placed = np.array(positions, float)[order]
    for _ in range(200):
        overlap = gap - np.diff(placed)
        if (overlap <= 1e-9).all():
            break
        shift = np.maximum(overlap, 0) / 2
        placed[1:] += shift
        placed[:-1] -= shift
    out = np.empty(len(placed))
    out[order] = placed
    return out


def end_labels(fig, view, height, x, values, texts):
    """対数の縦軸のパネルの右の外に，線の名前を書く．重なるものは上下にずらす．"""
    low, high = np.log10(view['region'][2]), np.log10(view['region'][3])
    at = spread(height * (np.log10(values) - low) / (high - low), 0.3)
    for y, text in zip(at, texts):
        fig.text(x=x, y=10 ** (low + y / height * (high - low)), text=text, font=f'7.5p,{FONT},{INK}', justify='ML',
                 offset='0.1c/0c', no_clip=True, **view)


def envelope_panel(fig, view, d, shades, model=None, used=None, pen=None):
    """包絡線（色の線と，標準誤差の帯）と，モデル（黒の線）を 1 枚のパネルに描く．"""
    t, floor = d['time'], view['region'][2] / 10
    for i in SHOWN:
        low, high = np.maximum(d['energy'][i] - d['error'][i], floor), np.maximum(d['energy'][i] + d['error'][i], floor)
        fig.plot(x=np.r_[t, t[::-1]], y=np.r_[low, high[::-1]], fill=f'{shades[i]}@70', **view)
    for i in SHOWN:
        fig.plot(x=t, y=np.maximum(d['energy'][i], floor), pen=f'1.1p,{shades[i]}', **view)
    if model is not None:
        for i in SHOWN:
            keep = np.ones(len(t), bool) if used is None else used[i]
            fig.plot(x=t[keep], y=np.maximum(model[i][keep], floor), pen=pen, **view)


def envelope_keys(c, left, y, model_text, model_pen):
    """包絡線の図の凡例（3 行）．"""
    for k, i in enumerate(SHOWN):
        c.key(left + 0.42 * k, y, '', pen=f"1.1p,{SHADES['dry'][i]}", length=0.34)
        c.key(left + 0.42 * k, y - 0.42, '', pen=f"1.1p,{SHADES['liquid'][i]}", length=0.34)
    radii = ', '.join(f'{list(data.RINGS)[i]:g}' for i in SHOWN)
    c.write(left + 1.4, y, f'synthetic envelopes at r = {radii} (darker = nearer), dry cracks; '
                           'band: standard error over the layouts')
    c.write(left + 1.4, y - 0.42, 'same, liquid-filled cracks')
    c.key(left, y - 0.84, model_text, pen=model_pen, length=1.25)


def envelopes_two_stage(pdf=False):
    """S波の多い震源の包絡線と，従来の式（S波だけ，等方散乱）を当てはめた結果．"""
    fits = {(row['case'], row['band']): row for row in read('two_stage_fit.csv')}
    width, height, left, gap = 4.6, 4.0, 1.45, 0.3
    c = Canvas(17.0, 12.1)
    fig = c.fig
    letters = iter('abcdef')
    for i, case in enumerate(data.CASES):
        for j, band in enumerate(data.BANDS):
            d = seen(case, band, two_stage.SOURCE)[0]
            row = fits[case, band]
            v, path, loss = (float(row[key]) for key in ('theory_velocity_S', 'path', 'absorption_per_scattering'))
            model = float(row['amplitude']) * two_stage.transfer_model(d, v, path, path / (v * loss) if loss > 0 else 1e12)
            c.move(left + j * (width + gap), 7.2 - i * 5.0)
            view = dict(region=[-2, 62, 4e-5, 2e-2], projection=f'X{width}c/{height}cl')
            fig.basemap(frame=[('W' if j == 0 else 'w') + 'Sne',
                               'xa20f10' + ('+lTime from the source pulse (a / V@-S@-)' if i == 1 else ''),
                               'ya1pf3' + ('+lEnergy density / source energy' if j == 0 else '')], **view)
            envelope_panel(fig, view, d, SHADES[case], model, two_stage.window(d, v), f'0.7p,{INK},4_2:0')
            if j == 2:
                end_labels(fig, view, height, 62, [d['energy'][k][np.argmin(abs(d['time'] - 62))] for k in SHOWN],
                           [f"r = {d['radii'][k]:g}" for k in SHOWN])
            heading(fig, f"({next(letters)}) {NAMES[case].split()[0]}, L / @~l@~@-S@- = "
                         f"{float(row['length_per_wavelength']):.2f}")
    envelope_keys(c, left, 1.2, 'conventional model fitted to the envelopes (S waves only, isotropic scattering), over the '
                                'time window of the fit', f'0.7p,{INK},4_2:0')
    c.save('envelopes_two_stage', pdf)


WORKERS = 3


def model_envelopes():
    """正しい半長，密度，中身を入れた一段階のモデルの包絡線 {(中身, 帯域, 震源): (円, 時刻)}．計算して残す．"""
    tasks = [(case, band, source, 'group', 200_000) for case in data.CASES for source in SOURCES for band in data.BANDS]
    if MODEL.exists():
        saved = dict(np.load(MODEL))
    else:
        saved = {'_'.join(task[:3]): result for task, result in zip(tasks, run_many(one_stage._forward, tasks, WORKERS))}
        np.savez(MODEL, **saved)
    return {task[:3]: saved['_'.join(task[:3])] for task in tasks}


def envelopes_one_stage(pdf=False):
    """包絡線と，正しい半長，密度，中身を入れた一段階のモデル（何も合わせ込まない）．"""
    models = model_envelopes()
    fits = {(row['case'], row['band']): row for row in read('two_stage_fit.csv')}
    rows = [(case, source) for case in data.CASES for source in SOURCES]
    width, height, left, gap, step, base = 4.6, 3.1, 1.45, 0.3, 4.45, 2.5
    c = Canvas(17.0, base + step * len(rows) - 0.1)
    fig = c.fig
    letters = iter('abcdefghijkl')
    for i, (case, source) in enumerate(rows):
        bottom = base + step * (len(rows) - 1 - i)
        for j, band in enumerate(data.BANDS):
            d = one_stage.best_known(case, band, source)
            c.move(left + j * (width + gap), bottom)
            view = dict(region=[-2, float(d['time'][-1]), 3e-5, 2e-2], projection=f'X{width}c/{height}cl')
            fig.basemap(frame=[('W' if j == 0 else 'w') + 'Sne', 'xa20f10' + ('+lTime from the source pulse (a / V@-S@-)'
                                                                            if i == len(rows) - 1 else ''), 'ya1pf3'], **view)
            fig.plot(x=[two_stage.LATEST] * 2, y=view['region'][2:], pen=f'0.5p,{GREY},1_2:0', **view)
            envelope_panel(fig, view, d, SHADES[case], models[case, band, source], None, f'0.7p,{INK},4_2:0')
            if j == 2 and i == 0:
                end_labels(fig, view, height, float(d['time'][-1]), [d['energy'][k][-1] for k in SHOWN],
                           [f"r = {d['radii'][k]:g}" for k in SHOWN])
            heading(fig, f"({next(letters)}) L / @~l@~@-S@- = {float(fits[case, band]['length_per_wavelength']):.2f}", 8)
        c.write(left, bottom + height + 0.68, f'{NAMES[case].capitalize()}, {SOURCES[source]}', 8.5, bold=True)
    c.write(0.32, base + (step * (len(rows) - 1) + height) / 2, 'Energy density / source energy', 8.5, 'MC', angle=90)
    envelope_keys(c, left, 1.2, 'one-stage model with the true half-length, density and filling (nothing is fitted)',
                  f'0.7p,{INK},4_2:0')
    c.key(left + 6.4, 0.78, f'end of the time window usable by the conventional fit ({two_stage.LATEST:g})',
          pen=f'0.5p,{GREY},1_2:0', length=0.6)
    c.save('envelopes_one_stage', pdf)


FILLING_OF = {'空': 'dry', 'ガス（C = 1）': 'gas', '液体': 'liquid'}       # observations.theory_grid の中身の名前


def two_stage_results(pdf=False, tolerance=0.15):
    """二段階の方法の結果．上：従来法の平均自由行程と理論値．下：それに合うクラックの半長と密度．"""
    from contourpy import contour_generator
    from observations.compare import Cracks
    from observations.theory_grid import load as load_theory
    fits = {(row['case'], row['band']): row for row in read('two_stage_fit.csv')}
    theory = load_theory()
    width, height, left, gap = 6.9, 4.5, 1.5, 0.75
    c = Canvas(17.0, 14.4)
    fig = c.fig
    omega = np.geomspace(0.8, 5.2, 28)
    for j, case in enumerate(data.CASES):
        rows = [fits[case, band] for band in data.BANDS]
        density = seen(case, 'middle', two_stage.SOURCE)[0]['density']
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            e = energy_transport(UNIT, Family(density, data.LENGTH, data.CASES[case]), omega / (2 * np.pi))
        size = omega / (np.pi * e.S.velocity)                           # クラック長 ÷ 波長

        c.move(left + j * (width + gap), 9.0)
        view = dict(region=[0.27, 1.75, 2.5, 45], projection=f'X{width}cl/{height}cl')
        fig.basemap(frame=[('W' if j == 0 else 'w') + 'Sne', 'x' + ticks((0.3, 0.5, 1, 1.5), (0.4, 0.6, 0.7, 0.8, 0.9))
                           + '+lCrack length / S wavelength', 'y' + ticks((3, 5, 10, 20, 40), (4, 6, 7, 8, 9, 30))
                           + ('+lLength / crack half-length' if j == 0 else '')], **view)
        fig.plot(x=size, y=e.S.mean_free_path, pen=f'1p,{GREY}', **view)
        fig.plot(x=size, y=e.S.transport_mean_free_path, pen=f'1.4p,{COLOUR[case]}', **view)
        found = np.array([[float(r[key]) for key in ('length_per_wavelength', 'path', 'path_error')] for r in rows])
        fig.plot(data=found, style='c0.2c', fill=INK, pen='0.6p,white', error_bar=f'y+p0.7p,{INK}+w3p', **view)
        heading(fig, f"({'ab'[j]}) {NAMES[case]}: mean free path of S waves")

        c.move(left + j * (width + gap), 2.6)
        view = dict(region=[0.5, 2.6, 0.025, 0.45], projection=f'X{width}cl/{height}cl')
        fig.basemap(frame=[('W' if j == 0 else 'w') + 'Sne', 'x' + ticks((0.5, 0.7, 1, 1.5, 2), (0.6, 0.8, 0.9))
                           + '+lCrack half-length (true value 1)', 'y' + ticks((0.03, 0.05, 0.1, 0.2, 0.4), (0.04, 0.06, 0.07,
                           0.08, 0.09, 0.3)) + ('+lCrack density' if j == 0 else '')], **view)
        speed, path = (np.array([float(r[key]) for r in rows]) for key in ('theory_velocity_S', 'path'))
        angular = np.array([float(r['omega']) for r in rows])
        for name, grid in theory.items():
            colour = COLOUR[FILLING_OF[name]]
            worst = two_stage.recover(Cracks(grid), angular, speed, path)
            level = np.where(np.isfinite(worst), worst, 10.0).T
            outline = contour_generator(x=np.log10(two_stage.HALVES), y=np.log10(two_stage.DENSITIES), z=level,
                                        fill_type='OuterOffset').filled(-1.0, tolerance)
            for points, offsets in zip(*outline):
                edge = 10 ** points[offsets[0]:offsets[1]]
                fig.plot(x=edge[:, 0], y=edge[:, 1], fill=f'{colour}@65', pen=f'0.9p,{colour}', **view)
            m, n = np.unravel_index(worst.argmin(), worst.shape)
            if worst[m, n] <= tolerance:
                fig.plot(x=[two_stage.HALVES[m]], y=[two_stage.DENSITIES[n]], style='c0.19c', fill=colour, pen='0.6p,white',
                         **view)
        fig.plot(x=[1.0], y=[density], style='+0.42c', pen='2.6p,white', **view)
        fig.plot(x=[1.0], y=[density], style='+0.36c', pen=f'1.3p,{INK}', **view)
        heading(fig, f"({'cd'[j]}) Synthetics with {NAMES[case]}: cracks that fit")
    c.key(left, 7.8, 'theory: mean free path', pen=f'1p,{GREY}', length=0.6)
    c.key(left + 4.2, 7.8, '', pen=f"1.4p,{COLOUR['dry']}", length=0.42)
    c.key(left + 4.7, 7.8, 'theory: transport mean free path', pen=f"1.4p,{COLOUR['liquid']}", length=0.42)
    c.key(left + 10.3, 7.8, 'conventional fit to the envelopes', style='c0.2c', fill=INK, pen='0.6p,white', length=0.3)
    c.write(left, 1.3, f'Half-length and density that fit the three bands within {tolerance:g} (log), when the filling is '
                       'assumed to be')
    for k, kind in enumerate(('dry', 'gas', 'liquid')):
        c.key(left + (0.0, 2.2, 6.0)[k], 0.85, NAMES[kind].split()[0] + (' (C = 1)' if kind == 'gas' else ''),
              band=f'{COLOUR[kind]}@45', length=0.5)
    c.key(left, 0.4, 'best pair for each assumed filling', style='c0.19c', fill=GREY, pen='0.6p,white', length=0.5)
    c.key(left + 6.0, 0.4, 'cracks used for the synthetics', style='+0.3c', pen=f'1.3p,{INK}', length=0.5)
    c.save('two_stage_results', pdf)


def one_stage_misfit(pdf=False, label='explosion+couple'):
    """一段階の方法の残差を，クラックの半長と密度の面に描く．合成波形の中身（行）と仮定した中身（列）ごと．"""
    import xarray as xr
    levels, ramp = one_stage.LEVELS, one_stage.RAMP
    cpt = Path(SCRATCH.name) / 'misfit.cpt'
    cpt.write_text('\n'.join([f'{low:g} {colour} {high:g} {colour}' for low, high, colour in zip(levels[:-1], levels[1:], ramp)]
                             + [f'B {ramp[0]}', f'F {ramp[-1]}', 'N white']) + '\n')
    saved = one_stage.table(WORKERS)
    halves, densities = one_stage.finer(one_stage.HALVES), one_stage.finer(one_stage.DENSITIES)
    across, up = (np.linspace(np.log10(v[0]), np.log10(v[-1]), len(v)) for v in (halves, densities))
    width, height, left, gap, step = 4.4, 3.9, 1.55, 0.6, 5.55
    c = Canvas(17.0, 13.45)
    fig = c.fig
    letters = iter('abcdef')
    for i, case in enumerate(data.CASES):
        found = one_stage.misfits(saved, case)
        truth = seen(case, 'middle', two_stage.SOURCE)[0]['density']
        for j, name in enumerate(one_stage.FILLINGS):
            grids = found[label, name]
            c.move(left + j * (width + gap), 8.2 - i * step)
            fig.grdimage(grid=xr.DataArray(grids[0].T, coords=[('y', up), ('x', across)]), cmap=str(cpt),
                         region=[across[0], across[-1], up[0], up[-1]], projection=f'X{width}c/{height}c', dpi=600)
            view = dict(region=[halves[0], halves[-1], densities[0], densities[-1]], projection=f'X{width}cl/{height}cl')
            fig.basemap(frame=[('W' if j == 0 else 'w') + 'Sne', 'x' + ticks((0.5, 0.7, 1, 1.4, 2))
                               + ('+lCrack half-length' if i == 1 else ''), 'y' + ticks((0.025, 0.05, 0.1, 0.2, 0.4))
                               + ('+lCrack density' if j == 0 else '')], **view)
            for grid in grids[1:]:
                half, density, _, _ = one_stage.best(grid)
                fig.plot(x=[half], y=[density], style='c0.15c', fill='white', pen=f'0.6p,{INK}', no_clip=True, **view)
            half, density, value, _ = one_stage.best(grids[0])
            fig.plot(x=[half], y=[density], style='c0.24c', fill=INK, pen='0.8p,white', no_clip=True, **view)
            fig.plot(x=[1.0], y=[truth], style='+0.42c', pen='2.8p,white', **view)
            fig.plot(x=[1.0], y=[truth], style='+0.36c', pen=f'1.3p,{INK}', **view)
            kind = {'dry': 'dry', 'gas': 'gas (C = 1)', 'liquid': 'liquid'}[name]
            heading(fig, f'({next(letters)}) assumed {kind}: {value:.3f}', lift=0.2)
        c.write(left, 8.2 - i * step + height + 0.72, f'Synthetics with {NAMES[case]}', 9, bold=True)
    page = c.page()
    size, start = 1.25, left + 0.2
    for k, colour in enumerate(ramp):
        fig.plot(x=[start + k * size, start + (k + 1) * size, start + (k + 1) * size, start + k * size],
                 y=[0.95, 0.95, 1.2, 1.2], fill=colour, **page)
    for k, level in enumerate(levels[1:]):
        c.write(start + (k + 1) * size, 0.78, f'{level:g}', 7.5, 'TC')
    c.write(start, 1.42, 'Misfit: r.m.s. difference of log envelopes; the number in each title is the smallest value', 8, 'BL')
    c.key(left + 9.7, 1.08, 'cracks used for the synthetics', style='+0.3c', pen=f'1.3p,{INK}', length=0.4)
    c.key(left + 9.7, 0.66, 'best fit, mean of the layouts', style='c0.24c', fill=INK, pen='0.8p,white', length=0.4)
    c.key(left + 9.7, 0.24, 'best fit, each single layout', style='c0.15c', fill='white', pen=f'0.6p,{INK}', length=0.4)
    c.save('one_stage_misfit', pdf)


def one_stage_estimates(pdf=False, sources='explosion+couple'):
    """未知数を増やしていったときの，一段階の方法で求まる半長と密度（正しい中身を仮定）．"""
    common = dict(data='plain', lowest='0.025000', absorption='free', share='free')
    steps = (('half-length and density only', 'one_stage_invert.csv', {}),
             ('+ P share of the source', 'one_stage_shares.csv', dict(treatment='free')),
             ('+ absorption', 'one_stage_absorbing.csv', common),
             ('same, model table rebuilt', 'one_stage_region.csv', dict(common, region='known')),
             ('+ radius of the cracked region', 'one_stage_region.csv', dict(common, region='free')))

    def pick(name, case, wanted):
        rows = [r for r in read(name) if r['case'] == case and r['assumed'] == case and r['sources'] == sources
                and all(r[key] == value for key, value in wanted.items())]
        assert len(rows) == 1 + len(data.SEEDS), (name, case, len(rows))
        return {r['layout']: (float(r['half']), float(r['density'])) for r in rows}

    width, height, left, gap = 5.4, 7.2, 5.3, 0.5
    top = {'dry': 11.0, 'liquid': 4.8}
    panels = (('Crack half-length', [0.45, 2.25], (0.5, 0.7, 1, 1.4, 2), 1.0, (0.5, 2.0)),
              ('Crack density', [0.0215, 0.47], (0.025, 0.05, 0.1, 0.2, 0.4), None, (0.025, 0.4)))
    c = Canvas(17.0, 9.6)
    fig = c.fig
    for j, (title, span, marks, truth, limits) in enumerate(panels):
        c.move(left + j * (width + gap), 1.55)
        view = dict(region=[*span, -1.2, 11.8], projection=f'X{width}cl/{height}c')
        fig.basemap(frame=['wSne', 'x' + ticks(marks) + f'+l{title}'], **view)
        for limit in limits:
            fig.plot(x=[limit, limit], y=[-1.2, 11.8], pen=f'0.5p,{GREY},1_2:0', **view)
        for case in data.CASES:
            value = truth or seen(case, 'middle', two_stage.SOURCE)[0]['density']
            fig.plot(x=[value, value], y=[top[case] - 5.6, top[case] - 0.4], pen=f'0.8p,{GREY}', **view)
            for k, (text, name, wanted) in enumerate(steps):
                y = top[case] - 1 - k
                found = pick(name, case, wanted)
                fig.plot(x=span, y=[y, y], pen=f'0.25p,{GRID}', **view)
                for seed in data.SEEDS:
                    fig.plot(x=[found[str(seed)][j]], y=[y + 0.13 * (seed - 3.5)], style='c0.13c', fill='white',
                             pen=f'0.7p,{COLOUR[case]}', **view)
                fig.plot(x=[found['all'][j]], y=[y], style='c0.24c', fill=COLOUR[case], pen=f'0.6p,{INK}', **view)
                if j == 0:
                    fig.text(x=span[0], y=y, text=text, font=f'8p,{FONT},{INK}', justify='MR', offset='-0.2c/0c',
                             no_clip=True, **view)
            if j == 0:
                fig.text(x=span[0], y=top[case], text=f'Synthetics with {NAMES[case]}', font=f'8.5p,{FONT}-Bold,{INK}',
                         justify='MR', offset='-0.2c/0c', no_clip=True, **view)
        heading(fig, f"({'ab'[j]}) {title}")
    c.key(0.3, 0.55, '', style='c0.24c', fill=COLOUR['dry'], pen=f'0.6p,{INK}', length=0.3)
    c.key(0.65, 0.55, f'mean of the {len(data.SEEDS)} layouts', style='c0.24c', fill=COLOUR['liquid'], pen=f'0.6p,{INK}',
          length=0.3)
    c.key(4.6, 0.55, '', style='c0.13c', fill='white', pen=f"0.7p,{COLOUR['dry']}", length=0.3)
    c.key(4.95, 0.55, 'each single layout', style='c0.13c', fill='white', pen=f"0.7p,{COLOUR['liquid']}", length=0.3)
    c.key(8.6, 0.55, 'value used for the synthetics', pen=f'0.8p,{GREY}', length=0.5)
    c.key(13.6, 0.55, 'limits of the search', pen=f'0.5p,{GREY},1_2:0', length=0.5)
    c.save('one_stage_estimates', pdf)


def region(pdf=False):
    """クラックのある領域の半径の候補ごとの残差（吸収と P波の割合も未知数．配置の平均の波形）．"""
    rows = read('one_stage_region.csv')
    radii = one_stage.REGIONS[list(one_stage.FITTED)]
    columns = ('at_28', 'at_34', 'at_40', 'at_48', 'at_57', 'at_80')
    kinds = (('explosion+couple', 'explosion and shear source', ''), ('explosion', 'explosion only', ',4_2:0'),
             ('couple', 'shear source only', ',1_1.5:0'))
    width, height, left, gap = 6.9, 4.6, 1.5, 0.75
    c = Canvas(17.0, 7.3)
    fig = c.fig
    for j, case in enumerate(data.CASES):
        c.move(left + j * (width + gap), 1.95)
        view = dict(region=[26.5, 85, 0.03, 0.19], projection=f'X{width}cl/{height}c')
        fig.basemap(frame=[('W' if j == 0 else 'w') + 'Sne', 'x' + ticks([round(float(r), 1) for r in radii])
                           + '+lAssumed radius of the cracked region', 'ya0.05f0.01g0.05' + ('+lMisfit' if j == 0 else '')],
                    **view)
        fig.plot(x=[data.RADIUS] * 2, y=[0.03, 0.19], pen=f'0.8p,{GREY}', **view)
        for sources, _, dash in kinds:
            row = [r for r in rows if (r['data'], r['case'], r['assumed'], r['sources'], r['lowest'], r['absorption'],
                                       r['share'], r['region'], r['layout'])
                   == ('plain', case, case, sources, '0.025000', 'free', 'free', 'free', 'all')]
            assert len(row) == 1
            misfit = [float(row[0][key]) for key in columns]
            fig.plot(x=radii, y=misfit, pen=f'1.1p,{COLOUR[case]}{dash}', **view)
            fig.plot(x=radii, y=misfit, style='c0.15c', fill=COLOUR[case], pen='0.5p,white', **view)
        heading(fig, f"({'ab'[j]}) Synthetics with {NAMES[case]}")
    for k, (_, text, dash) in enumerate(kinds):
        c.key(left + (0.0, 4.7, 8.0)[k], 0.45, text, pen=f'1.1p,{INK}{dash}', length=0.8)
    c.key(left + 11.7, 0.45, 'radius of the synthetics', pen=f'0.8p,{GREY}', length=0.5)
    c.save('region', pdf)


def ranges(pdf=False):
    """配置の再標本化で求めた，二段階の方法と一段階の方法の推定値の幅（正しい中身を仮定．validation.resampling の結果）．"""
    rows = {(r['method'], r['sources'], r['case'], r['quantity']): r for r in read('resampling_ranges.csv')
            if r['assumed'] == r['case']}
    kinds = (('two_stage', 'couple', 'Two-stage, shear source'), ('one_stage', 'couple', 'One-stage, shear source'),
             ('one_stage', 'explosion+couple', 'One-stage, explosion and shear source'))
    width, height, left, gap = 5.4, 5.6, 5.9, 0.5
    top = {'dry': 8.0, 'liquid': 3.6}
    panels = (('Crack half-length', 'half', [0.69, 1.45], (0.7, 0.8, 0.9, 1, 1.2, 1.4)),
              ('Crack density', 'density', [0.055, 0.165], (0.06, 0.08, 0.1, 0.12, 0.15)))
    c = Canvas(17.0, 8.0)
    fig = c.fig
    for j, (title, quantity, span, marks) in enumerate(panels):
        c.move(left + j * (width + gap), 1.55)
        view = dict(region=[*span, -0.2, 8.6], projection=f'X{width}cl/{height}c')
        fig.basemap(frame=['wSne', 'x' + ticks(marks) + f'+l{title}'], **view)
        for case in data.CASES:
            true = float(rows[(*kinds[0][:2], case, quantity)]['true'])
            for k, (method, sources, text) in enumerate(kinds):
                y, row = top[case] - 1 - k, rows[method, sources, case, quantity]
                low, high = float(row['low95']), float(row['high95'])
                fig.plot(x=[low, high, high, low], y=[y - 0.4, y - 0.4, y + 0.4, y + 0.4], fill=SHADES[case][3], **view)
                if j == 0:
                    fig.text(x=span[0], y=y, text=text, font=f'8p,{FONT},{INK}', justify='MR', offset='-0.2c/0c',
                             no_clip=True, **view)
            fig.plot(x=[true, true], y=[top[case] - 3.55, top[case] - 0.45], pen=f'0.8p,{GREY}', **view)
            for k, (method, sources, _) in enumerate(kinds):
                y, row = top[case] - 1 - k, rows[method, sources, case, quantity]
                for seed in data.SEEDS:
                    fig.plot(x=[float(row[f'layout_{seed}'])], y=[y + 0.13 * (seed - 3.5)], style='c0.13c', fill='white',
                             pen=f'0.7p,{COLOUR[case]}', **view)
                fig.plot(x=[float(row['all'])], y=[y], style='c0.24c', fill=COLOUR[case], pen=f'0.6p,{INK}', **view)
            if j == 0:
                fig.text(x=span[0], y=top[case], text=f'Synthetics with {NAMES[case]}', font=f'8.5p,{FONT}-Bold,{INK}',
                         justify='MR', offset='-0.2c/0c', no_clip=True, **view)
        heading(fig, f"({'ab'[j]}) {title}")
    c.key(0.3, 0.55, '', style='c0.24c', fill=COLOUR['dry'], pen=f'0.6p,{INK}', length=0.3)
    c.key(0.65, 0.55, f'mean of the {len(data.SEEDS)} layouts', style='c0.24c', fill=COLOUR['liquid'], pen=f'0.6p,{INK}',
          length=0.3)
    c.key(4.2, 0.55, '', band=SHADES['dry'][3], length=0.45)
    c.key(4.7, 0.55, '95% range over resampled layouts', band=SHADES['liquid'][3], length=0.45)
    c.key(10.2, 0.55, '', style='c0.13c', fill='white', pen=f"0.7p,{COLOUR['dry']}", length=0.3)
    c.key(10.55, 0.55, 'each single layout', style='c0.13c', fill='white', pen=f"0.7p,{COLOUR['liquid']}", length=0.3)
    c.key(13.7, 0.55, 'value used', pen=f'0.8p,{GREY}', length=0.5)
    c.save('ranges', pdf)


RANDOM_NAMES = {'exponential': 'exponential-type random medium', 'gaussian': 'Gaussian-type random medium'}
# ランダム媒質の線の色．距離 6，12，18，24 の順で，近いほど濃い（クラックの色と同じ明るさの段）
RANDOM_SHADES = {'exponential': ('#4108a6', '#6d50e6', '#988efd', '#bebbff'), 'gaussian': ('#004f09', '#008a17', '#4bba4e', '#73e173')}
SLOW, EVEN, FAST = '#c8372d', '#efefef', '#1b64be'             # 速度のゆらぎの色（遅い，母岩と同じ，速い）


def random_structure(pdf=False, seed=1):
    """クラックのない媒質の試験で仮定した構造．速度のゆらぎ（配置 1），震源，観測点．"""
    import pygmt
    import xarray
    from validation import finite_difference as fd
    from validation import random_medium as rm

    n, origin, _ = rm.grid()
    x, z = fd.node_positions(n, rm.SPACING, origin, 'vx')
    fields = {name: xarray.DataArray(rm.fluctuation(name, seed, 'vx').T, coords={'y': z, 'x': x}, dims=('y', 'x'))
              for name in rm.RANDOM}
    px, pz, ring = rm.stations(seed)
    turn = np.linspace(0, 2 * np.pi, 361)
    size, zoom, left, gap, bottom = 4.75, 13.0, 1.25, 0.72, 3.25
    palette = str(Path(SCRATCH.name) / 'fluctuation.cpt')
    pygmt.makecpt(cmap=f'{SLOW},{EVEN},{FAST}', series=[-0.6, 0.6], continuous=True, background='o', output=palette)
    c = Canvas(17.0, bottom + size + 0.75)
    fig = c.fig

    c.move(left, bottom)
    view = dict(region=[-44, 44, -44, 44], projection=f'X{size}c')
    fig.grdimage(grid=fields['exponential'], cmap=palette, **view)
    fig.basemap(frame=['WSne', 'xa20f10+lx  (unit: crack half-length a)', 'ya20f10+lz'], **view)
    fig.plot(x=data.RADIUS * np.cos(turn), y=data.RADIUS * np.sin(turn), pen=f'0.5p,{INK},3_2:0', **view)
    fig.plot(x=px, y=pz, style='c0.035c', fill=INK, **view)
    fig.plot(x=[-zoom, zoom, zoom, -zoom, -zoom], y=[-zoom, -zoom, zoom, zoom, -zoom], pen=f'0.6p,{INK}', **view)
    fig.plot(x=[0], y=[0], style='a0.26c', fill='white', pen=f'0.5p,{INK}', **view)
    fig.text(x=-zoom, y=zoom + 1.2, text='area of (b), (c)', font=f'7p,{FONT},{INK}', justify='BL', fill='white@20', **view)
    heading(fig, '(a) Whole model, exponential type')

    for k, name in enumerate(rm.RANDOM):
        c.move(left + (k + 1) * (size + gap), bottom)
        view = dict(region=[-zoom, zoom, -zoom, zoom], projection=f'X{size}c')
        fig.grdimage(grid=fields[name], cmap=palette, **view)
        fig.basemap(frame=['wSne', 'xa5f1+lx'], **view)
        near = ring < 2
        fig.plot(x=px[near], y=pz[near], style='c0.1c', fill=INK, pen='0.3p,white', **view)
        fig.plot(x=[0], y=[0], style='a0.36c', fill='white', pen=f'0.6p,{INK}', **view)
        for radius in list(data.RINGS)[:2]:
            fig.text(x=radius * np.cos(np.radians(52)), y=radius * np.sin(np.radians(52)), text=f'r = {radius:g}',
                     font=f'7.5p,{FONT},{INK}', justify='BL', offset='0.08c/0.08c', fill='white@25', **view)
        heading(fig, '(b) Around the source, exponential type' if k == 0 else '(c) Same area, Gaussian type')

    # 色の目盛り．colorbar は棒の長さに合わせて文字を縮めるので，細いパネルとして描く
    c.move(left, 1.45)
    bar = np.linspace(-0.6, 0.6, 241)
    strip = xarray.DataArray(np.tile(bar, (2, 1)), coords={'y': [0.0, 1.0], 'x': bar}, dims=('y', 'x'))
    view = dict(region=[-0.6, 0.6, 0, 1], projection=f'X{size}c/0.24c')
    fig.grdimage(grid=strip, cmap=palette, **view)
    fig.basemap(frame=['wSne', 'xa0.3f0.1+lVelocity fluctuation, ln(V / V@-0@-)'], **view)
    c.write(left, 1.92, 'slower', 7.5, colour=GREY)
    c.write(left + size, 1.92, 'faster', 7.5, 'MR', colour=GREY)
    second = left + size + gap
    c.key(second, 1.85, 'source', style='a0.3c', fill='white', pen=f'0.5p,{INK}', length=0.5)
    c.key(second, 1.4, 'receivers (r = 6, 12, 18, 24)', style='c0.1c', fill=INK, pen='0.3p,white', length=0.5)
    c.key(second, 0.95, f'edge of the fluctuating region (r = {data.RADIUS:g})', pen=f'0.5p,{INK},3_2:0', length=0.5)
    c.write(second, 0.5, 'no fluctuation within r = 1 of the source', 8)
    scale = size / (2 * zoom)                                           # (b)，(c) の 1 単位の長さ（cm）
    third = left + 2 * (size + gap)
    c.write(third, 2.3, 'Lengths at the scale of (b), (c)', 7.5, colour=GREY)
    c.key(third, 1.85, 'correlation distance: 1', pen=f'1p,{INK}', length=scale)
    for row, (band, (_, length)) in zip((1.4, 0.95, 0.5), wavelengths().items()):
        c.key(third, row, f'S wavelength, {BANDS[band]}: {length:.1f}', pen=f'2.2p,{GREY}', length=length * scale)
    c.save('random_structure', pdf)


def fitted_model(saved, filling, d, half, density, use):
    """一段階のモデルの包絡線（半長と密度は表の格子の間を補間）に，範囲 use で合わせた振幅を掛けたもの．形は (円, 時刻)．"""
    from scipy.interpolate import PchipInterpolator
    value = np.log(np.maximum(one_stage.modelled(d, saved[f"{filling}_{d['band']}"].astype(float)), 1e-12))
    for grid, at in ((one_stage.HALVES, half), (one_stage.DENSITIES, density)):
        value = PchipInterpolator(np.log(grid), value, axis=0)(np.log(at))
    return np.exp(value + (np.log(d['energy'][use]) - value[use]).mean())


def random_best(sources):
    """クラックのない媒質ごとに，一段階の方法で残差が最小になった行（validation.random_medium solve の結果）．"""
    best = {}
    for row in read('random_medium.csv'):
        if row['method'] == 'one_stage' and row['sources'] == sources and row['case'] in RANDOM_NAMES:
            if row['case'] not in best or float(row['misfit']) < float(best[row['case']]['misfit']):
                best[row['case']] = row
    return best


def random_envelopes(pdf=False, sources='explosion+couple'):
    """クラックのない媒質の包絡線と，それに最もよく合うクラックのモデル（一段階の方法．半長，密度，中身を合わせた）．"""
    saved = dict(np.load(one_stage.TABLE))
    best = random_best(sources)
    rows = [(name, source) for name in RANDOM_NAMES for source in SOURCES]
    lengths = wavelengths()
    width, height, left, gap, step, base = 4.6, 3.1, 1.45, 0.3, 4.45, 3.37
    c = Canvas(17.0, base + step * len(rows) - 0.1)
    fig = c.fig
    letters = iter('abcdefghijkl')
    for i, (name, source) in enumerate(rows):
        bottom = base + step * (len(rows) - 1 - i)
        half, density, filling = float(best[name]['half']), float(best[name]['density']), best[name]['assumed']
        for j, band in enumerate(data.BANDS):
            d = {**seen(name, band, source)[0], 'band': band}
            use = one_stage.fit_window(d, two_stage.duration(seen(name, band, two_stage.SOURCE)[0]))
            c.move(left + j * (width + gap), bottom)
            view = dict(region=[-2, float(d['time'][-1]), 3e-5, 2e-2], projection=f'X{width}c/{height}cl')
            fig.basemap(frame=[('W' if j == 0 else 'w') + 'Sne', 'xa20f10' + ('+lTime from the source pulse (a / V@-S@-)'
                                                                            if i == len(rows) - 1 else ''), 'ya1pf3'], **view)
            envelope_panel(fig, view, d, RANDOM_SHADES[name], fitted_model(saved, filling, d, half, density, use), use,
                           f'0.7p,{INK},4_2:0')
            if j == 2 and i == 0:
                end_labels(fig, view, height, float(d['time'][-1]), [d['energy'][k][-1] for k in SHOWN],
                           [f"r = {d['radii'][k]:g}" for k in SHOWN])
            heading(fig, f"({next(letters)}) {BANDS[band]}, @~l@~@-S@- = {lengths[band][1]:.1f}", 8)
        c.write(left, bottom + height + 0.68, f'{RANDOM_NAMES[name].capitalize()}, {SOURCES[source]}', 8.5, bold=True)
    c.write(0.32, base + (step * (len(rows) - 1) + height) / 2, 'Energy density / source energy', 8.5, 'MC', angle=90)
    radii = ', '.join(f'{list(data.RINGS)[i]:g}' for i in SHOWN)
    for k, i in enumerate(SHOWN):
        c.key(left + 0.42 * k, 2.27, '', pen=f"1.1p,{RANDOM_SHADES['exponential'][i]}", length=0.34)
        c.key(left + 0.42 * k, 1.85, '', pen=f"1.1p,{RANDOM_SHADES['gaussian'][i]}", length=0.34)
    c.write(left + 1.4, 2.27, f'synthetic envelopes at r = {radii} (darker = nearer), exponential type; band: standard error over '
                              'the layouts')
    c.write(left + 1.4, 1.85, 'same, Gaussian type')
    c.key(left, 1.43, 'crack model that fits these envelopes best (one-stage method, both sources together), within the '
                      'fitted window', pen=f'0.7p,{INK},4_2:0', length=1.25)
    for row, name in zip((1.01, 0.59), RANDOM_NAMES):
        c.write(left + 1.4, row, f"best model for the {'exponential' if name == 'exponential' else 'Gaussian'} type: "
                                 f"{NAMES[best[name]['assumed']].split(' (')[0]}, half-length {float(best[name]['half']):.2f}, "
                                 f"density {float(best[name]['density']):.3f}")
    c.save('random_envelopes', pdf)


def random_results(pdf=False):
    """クラックのモデルが，クラックの合成波形とクラックのない媒質の包絡線に，それぞれどれだけ合うか．事前に決めた基準と比べる．"""
    from validation import random_medium as rm

    rows = read('random_medium.csv')
    cases = {'dry': ('synthetics with dry cracks', COLOUR['dry']), 'liquid': ('with liquid-filled cracks', COLOUR['liquid']),
             'exponential': ('exponential-type random medium', RANDOM_SHADES['exponential'][1]),
             'gaussian': ('Gaussian-type random medium', RANDOM_SHADES['gaussian'][1])}

    def lowest(method, sources, case):
        """仮定した中身の中で最小の値．(配置の平均の波形での値, 配置ごとの値)．"""
        part = [r for r in rows if (r['method'], r['sources'], r['case']) == (method, sources, case)]
        assert len(part) == 3, (method, sources, case, len(part))
        return (min(float(r['misfit']) for r in part),
                [min(float(r[f'layout_{seed}']) for r in part) for seed in data.SEEDS])

    def marks(view, y, value, each, colour):
        for k, one in enumerate(each):
            fig.plot(x=[one], y=[y + 0.11 * (k - (len(each) - 1) / 2)], style='c0.13c', fill='white', pen=f'0.7p,{colour}', **view)
        fig.plot(x=[value], y=[y], style='c0.24c', fill=colour, pen=f'0.6p,{INK}', **view)

    def names(view, y, text, bold=False):
        fig.text(x=view['region'][0], y=y, text=text, font=f"8p,{FONT}{'-Bold' if bold else ''},{INK}", justify='MR',
                 offset='-0.2c/0c', no_clip=True, **view)

    width, left, unit = 10.3, 6.2, 0.46                                  # unit は 1 行の高さ（cm）
    groups = (('couple', 'One-stage, shear source'), ('explosion', 'One-stage, explosion'),
              ('explosion+couple', 'One-stage, explosion and shear source'))
    tall = (len(cases) + 1) * len(groups) * unit
    c = Canvas(17.0, 1.95 + tall + 1.55 + (len(cases) + 1) * unit + 0.75)
    fig = c.fig

    # (a) 二段階の方法：第 2 段階で残る差
    c.move(left, 1.95 + tall + 1.55)
    view = dict(region=[0, 0.6, 0, len(cases) + 1], projection=f'X{width}c/{(len(cases) + 1) * unit}c')
    fig.plot(x=[0, rm.TOLERANCE, rm.TOLERANCE, 0], y=[0, 0, len(cases) + 1, len(cases) + 1], fill=PAPER, **view)
    fig.basemap(frame=['wSne', 'xa0.1f0.05+lLargest log difference from the three mean free paths of stage 1'], **view)
    fig.plot(x=[rm.TOLERANCE] * 2, y=[0, len(cases) + 1], pen=f'0.8p,{GREY}', **view)
    names(view, len(cases) + 0.5, 'Two-stage, shear source', True)
    for k, (case, (text, colour)) in enumerate(cases.items()):
        y = len(cases) - k - 0.5 + 0.5
        marks(view, y - 0.5, *lowest('two_stage', 'couple', case), colour)
        names(view, y - 0.5, text)
    heading(fig, '(a) Two-stage method: how far the best crack model stays from stage 1')

    # (b) 一段階の方法：包絡線の残差
    c.move(left, 1.95)
    view = dict(region=[0, 0.45, 0, (len(cases) + 1) * len(groups)], projection=f'X{width}c/{tall}c')
    fig.basemap(frame=['wSne', 'xa0.1f0.05+lMisfit of the best crack model to the envelopes'], **view)
    for g, (sources, title) in enumerate(groups):
        top = (len(cases) + 1) * (len(groups) - g)
        fine, poor = rm.CRITERIA[sources]
        fig.plot(x=[0, fine, fine, 0], y=[top - len(cases) - 0.9, top - len(cases) - 0.9, top - 0.1, top - 0.1], fill=PAPER, **view)
        fig.plot(x=[fine] * 2, y=[top - len(cases) - 0.9, top - 0.1], pen=f'0.8p,{GREY}', **view)
        fig.plot(x=[poor] * 2, y=[top - len(cases) - 0.9, top - 0.1], pen=f'0.8p,{GREY},3_2:0', **view)
        names(view, top - 0.5, title, True)
        for k, (case, (text, colour)) in enumerate(cases.items()):
            marks(view, top - 1.5 - k, *lowest('one_stage', sources, case), colour)
            names(view, top - 1.5 - k, text)
    fig.basemap(frame=['wSne'], **view)
    heading(fig, '(b) One-stage method: how far the best crack model stays from the envelopes')

    c.key(0.3, 0.75, '', style='c0.24c', fill=GREY, pen=f'0.6p,{INK}', length=0.3)
    c.write(0.75, 0.75, f'mean of the {len(data.SEEDS)} layouts')
    c.key(0.3, 0.3, '', style='c0.13c', fill='white', pen=f'0.7p,{GREY}', length=0.3)
    c.write(0.75, 0.3, 'each single layout')
    c.key(4.3, 0.75, 'shaded: fits as well as cracks, by the criteria set before the test', band=PAPER, pen=None, length=0.55)
    c.key(4.3, 0.3, 'at or right of the broken line: does not fit (one-stage method)', pen=f'0.8p,{GREY},3_2:0', length=0.55)
    c.save('random_results', pdf)


def random_ratio(pdf=False):
    """直達波の減衰の比 P ÷ S と，それを第 2 段階に加えたときのクラックのモデルの合い方（validation.random_medium の ratio の結果）．"""
    measured = {(r['case'], r['row']): r for r in read('random_medium_ratio_measured.csv')}
    rows = [r for r in read('random_medium_ratio.csv') if float(r['p_share']) == 1.0]
    cases = {'dry': ('synthetics with dry cracks', COLOUR['dry']), 'liquid': ('with liquid-filled cracks', COLOUR['liquid']),
             'exponential': ('exponential-type random medium', RANDOM_SHADES['exponential'][1]),
             'gaussian': ('Gaussian-type random medium', RANDOM_SHADES['gaussian'][1])}

    def marks(view, y, value, each, colour):
        for k, one in enumerate(each):
            if np.isfinite(one):
                fig.plot(x=[one], y=[y + 0.11 * (k - (len(each) - 1) / 2)], style='c0.13c', fill='white', pen=f'0.7p,{colour}',
                         **view)
        fig.plot(x=[value], y=[y], style='c0.24c', fill=colour, pen=f'0.6p,{INK}', **view)

    def names(view, y, text, bold=False):
        fig.text(x=view['region'][0], y=y, text=text, font=f"8p,{FONT}{'-Bold' if bold else ''},{INK}", justify='MR',
                 offset='-0.2c/0c', no_clip=True, **view)

    width, left, unit = 10.3, 6.2, 0.46                                  # unit は 1 行の高さ（cm）
    tall, small = (len(cases) + 1) * len(BANDS) * unit, (len(cases) + 1) * unit
    c = Canvas(17.0, 1.95 + small + 1.55 + tall + 0.75)
    fig = c.fig

    # (a) 直達波の窓で測った比．帯域ごと
    c.move(left, 1.95 + small + 1.55)
    span = (0.3, 5.0)
    view = dict(region=[*span, 0, (len(cases) + 1) * len(BANDS)], projection=f'X{width}cl/{tall}c')
    fig.basemap(frame=['wSne', 'x' + ticks((0.3, 0.5, 1, 2, 3, 5), (0.4, 0.6, 0.7, 0.8, 0.9, 4))
                       + '+lP-wave attenuation (1/Q) divided by S-wave attenuation'], **view)
    for g, (band, title) in enumerate(BANDS.items()):
        top = (len(cases) + 1) * (len(BANDS) - g)
        if g:
            fig.plot(x=span, y=[top, top], pen=f'0.25p,{GRID}', **view)
        names(view, top - 0.5, title.capitalize(), True)
        for k, (case, (text, colour)) in enumerate(cases.items()):
            each = [float(measured[case, f'layout_{seed}'][band]) for seed in data.SEEDS]
            marks(view, top - 1.5 - k, float(measured[case, 'all'][band]), each, colour)
            names(view, top - 1.5 - k, text)
    fig.basemap(frame=['wSne'], **view)
    heading(fig, '(a) P-to-S attenuation ratio measured around the direct arrivals')

    # (b) 平均自由行程と比の両方を使った第 2 段階で残る差
    c.move(left, 1.95)
    fine, poor = float(rows[0]['fine']), float(rows[0]['poor'])
    view = dict(region=[0, 1.2, 0, len(cases) + 1], projection=f'X{width}c/{small}c')
    fig.plot(x=[0, fine, fine, 0], y=[0, 0, len(cases) + 1, len(cases) + 1], fill=PAPER, **view)
    fig.basemap(frame=['wSne', 'xa0.2f0.1+lLargest log difference from the mean free paths and the ratios'], **view)
    fig.plot(x=[fine] * 2, y=[0, len(cases) + 1], pen=f'0.8p,{GREY}', **view)
    fig.plot(x=[poor] * 2, y=[0, len(cases) + 1], pen=f'0.8p,{GREY},3_2:0', **view)
    names(view, len(cases) + 0.5, 'Two-stage with the ratio', True)
    for k, (case, (text, colour)) in enumerate(cases.items()):
        part = [r for r in rows if r['case'] == case]
        assert len(part) == 3, (case, len(part))
        marks(view, len(cases) - k - 0.5, min(float(r['joint_gap']) for r in part),
              [min(float(r[f'layout_{seed}']) for r in part) for seed in data.SEEDS], colour)
        names(view, len(cases) - k - 0.5, text)
    heading(fig, '(b) Ratio added: how far the best crack model stays from stage 1')

    c.key(0.3, 0.75, '', style='c0.24c', fill=GREY, pen=f'0.6p,{INK}', length=0.3)
    c.write(0.75, 0.75, f'mean of the {len(data.SEEDS)} layouts')
    c.key(0.3, 0.3, '', style='c0.13c', fill='white', pen=f'0.7p,{GREY}', length=0.3)
    c.write(0.75, 0.3, 'each single layout')
    c.key(4.3, 0.75, 'shaded: fits as well as cracks, by the criteria set before the analysis', band=PAPER, pen=None, length=0.55)
    c.key(4.3, 0.3, 'at or right of the broken line: does not fit', pen=f'0.8p,{GREY},3_2:0', length=0.55)
    c.save('random_ratio', pdf)


def named_ticks(labels):
    """目盛りに文字を書くための指定（frame に渡す）．labels は {位置: 文字}．"""
    path = Path(SCRATCH.name) / f"named_{'_'.join(f'{x:g}{text}' for x, text in labels.items())}.txt".replace(' ', '')
    path.write_text(''.join(f'{x:g} a {text}\n' for x, text in labels.items()))
    return f'c{path}'


def random_stiffness(pdf=False):
    """中身の硬さを連続に変えたクラックのモデルが，平均的な波の測定値にどれだけ合うか（validation.stiffness の結果）．"""
    curves, fits = read('stiffness_curve.csv'), read('stiffness_fit.csv')
    limits = {r['kind']: float(r['tolerance']) for r in read('stiffness_limits.csv')}
    cases = {'dry': ('synthetics with dry cracks', COLOUR['dry']), 'liquid': ('with liquid-filled cracks', COLOUR['liquid']),
             'exponential': ('exponential-type random medium', RANDOM_SHADES['exponential'][1]),
             'gaussian': ('Gaussian-type random medium', RANDOM_SHADES['gaussian'][1])}
    stages = (('ratio', 'attenuation ratio only'), ('ratio+speed', 'ratio and speeds'), ('all', 'all measured quantities'))
    c = Canvas(17.0, 13.8)
    fig = c.fig

    # (a) 硬さごとの差の最小値．横軸は硬さの番号（対数で等間隔）で，両端の空と液体入りは，少し離して置く
    width, height, left, gap, base = 4.5, 3.9, 1.35, 0.75, 8.8
    stiff = [r['stiffness'] for r in curves if (r['case'], r['stage']) == ('dry', 'ratio')]
    place = [-1.4, *range(1, len(stiff) - 1), len(stiff) + 0.4]                    # 空，硬さ 25 通り，液体入り
    marks = {place[0]: 'dry', place[-1]: 'liquid', **{stiff.index(text): text for text in ('0.1', '1', '10', '100')}}
    edge = [-3.6, 29.6]
    assert len(stiff) == 27 and all(float(stiff[k]) == float(f'{10 ** ((k - 10) / 6):.3g}') for k in range(1, 26))
    for j, (stage, title) in enumerate(stages):
        c.move(left + j * (width + gap), base)
        upper = limits[f'upper_{stage}']
        view = dict(region=[*edge, 0, 6], projection=f'X{width}c/{height}c')
        fig.plot(x=[*edge, *edge[::-1]], y=[0, 0, 1, 1], fill=PAPER, **view)
        fig.basemap(frame=['WSrt' if j == 0 else 'wSrt', 'x' + named_ticks(marks) + '+lStiffness of the filling, C',
                           'ya1f0.5' + ('+lSmallest gap, in tolerances' if j == 0 else '')], **view)
        fig.plot(x=edge, y=[1, 1], pen=f'0.8p,{GREY}', **view)
        fig.plot(x=edge, y=[upper, upper], pen=f'0.8p,{GREY},3_2:0', **view)
        for case, (_, colour) in cases.items():
            gaps = [float(r['gap']) for r in curves if (r['case'], r['stage']) == (case, stage)]
            assert len(gaps) == len(stiff)
            fig.plot(x=place[1:-1], y=gaps[1:-1], pen=f'1.4p,{colour}', **view)
            fig.plot(x=[place[0], place[-1]], y=[gaps[0], gaps[-1]], style='c0.17c', fill=colour, pen=f'0.4p,{INK}', **view)
        fig.text(position='TL', text=f'Stage {j + 1}: {title}', font=f'8p,{FONT},{INK}', justify='BL', offset='0c/0.1c', no_clip=True)
        if j == 0:
            fig.text(position='TL', text='(a) How far the best crack model stays from the measured mean wave, for each stiffness of the filling',
                     font=f'8.5p,{FONT},{INK}', justify='BL', offset='-1.0c/0.55c', no_clip=True)
    for k, (case, (text, colour)) in enumerate(cases.items()):
        c.key(0.3 + 5.6 * (k % 2), 7.45 - 0.42 * (k // 2), text, pen=f'1.4p,{colour}', length=0.55)
    c.key(0.3, 6.61, 'shaded: overlaps, by the criteria set before the calculation', band=PAPER, length=0.55)
    c.key(9.3, 6.61, 'at or above the broken line: does not overlap', pen=f'0.8p,{GREY},3_2:0', length=0.55)

    # (b) 指数関数型の媒質の測定値と，段階 2，段階 3 で最もよく合ったクラックのモデル
    case, colour, pale = 'exponential', RANDOM_SHADES['exponential'][1], RANDOM_SHADES['exponential'][3]
    seen = {r['band']: r for r in read('stiffness_measured.csv') if r['case'] == case}
    model = {stage: {r['band']: r for r in read('stiffness_model.csv') if (r['case'], r['stage']) == (case, stage)}
             for stage in ('ratio+speed', 'all')}
    best = {r['stage']: r['stiffness'] for r in fits if r['case'] == case}
    both = lambda band: seen[band]['usable_P'] == '1' and seen[band]['usable_S'] == '1'
    width, height, left, step, base = 2.45, 3.1, 1.05, 3.3, 2.15
    # (見出し, 測った値の列, 使える帯域, 許容幅, 対数の軸か, 範囲, 目盛り)
    panels = (('P-to-S attenuation ratio', 'ratio', both, lambda band: max(limits['ratio'], 2 * float(seen[band]['ratio_log_error'])),
               True, [0.5, 2.0], (0.5, 0.7, 1, 1.5, 2)),
              ('S speed / matrix', 'speed_S', lambda band: seen[band]['usable_S'] == '1',
               lambda band: max(limits['speed'], 2 * float(seen[band]['speed_error_S'])), False, [0.94, 1.05], None),
              ('P speed / matrix', 'speed_P', lambda band: seen[band]['usable_P'] == '1',
               lambda band: max(limits['speed'], 2 * float(seen[band]['speed_error_P'])), False, [0.94, 1.05], None),
              ('S mean free path', 'path_S', lambda band: seen[band]['usable_S'] == '1',
               lambda band: max(limits['rate_S'], 2 * float(seen[band]['rate_log_error_S'])), True, [1, 120], (1, 3, 10, 30, 100)),
              ('P mean free path', 'path_P', lambda band: seen[band]['usable_P'] == '1',
               lambda band: max(limits['rate_P'], 2 * float(seen[band]['rate_log_error_P'])), True, [1, 120], (1, 3, 10, 30, 100)))
    lines = (('ratio+speed', -0.2, f'1p,{GREY},3_2:0', 's0.17c', 'white', f'0.8p,{GREY}'),
             ('all', 0.2, f'1p,{INK}', 'd0.19c', INK, f'0.4p,{INK}'))
    for j, (title, column, usable, wide, log, span, shown) in enumerate(panels):
        c.move(left + j * step, base)
        view = dict(region=[0.45, 3.55, *span], projection=f"X{width}c/{height}c{'l' if log else ''}")
        fig.basemap(frame=['WSrt', 'x' + named_ticks({1: 'low', 2: 'middle', 3: 'high'}),
                           'y' + (ticks(shown) if log else 'a0.02f0.01')], **view)
        for stage, shift, pen, style, fill, edge in lines:
            values = [float(model[stage][band][column]) for band in data.BANDS]
            fig.plot(x=[k + 1 + shift for k in range(3)], y=values, pen=pen, **view)
            fig.plot(x=[k + 1 + shift for k in range(3)], y=values, style=style, fill=fill, pen=edge, **view)
        for k, band in enumerate(data.BANDS):
            value = float(seen[band][column])
            if usable(band):
                ends = [value * np.exp(-wide(band)), value * np.exp(wide(band))] if log else [value - wide(band), value + wide(band)]
                fig.plot(x=[k + 1, k + 1], y=ends, pen=f'5p,{pale}', **view)
                fig.plot(x=[k + 1], y=[value], style='c0.22c', fill=colour, pen=f'0.5p,{INK}', **view)
            else:
                fig.plot(x=[k + 1], y=[value], style='c0.2c', fill='white', pen=f'0.8p,{colour}', **view)
        fig.text(position='TL', text=title, font=f'8p,{FONT},{INK}', justify='BL', offset='0c/0.1c', no_clip=True)
        if j == 0:
            fig.text(position='TL', text='(b) Exponential-type random medium: measured mean wave in the three bands, and the best crack models',
                     font=f'8.5p,{FONT},{INK}', justify='BL', offset='-0.7c/0.55c', no_clip=True)
    c.key(0.3, 1.05, '', band=pale, length=0.3)
    c.key(0.3, 1.05, 'measured, with the tolerance', style='c0.22c', fill=colour, pen=f'0.5p,{INK}', length=0.3)
    c.key(0.3, 0.6, 'measured, band not used (mean wave too weak)', style='c0.2c', fill='white', pen=f'0.8p,{colour}', length=0.3)
    c.key(8.0, 1.05, '', pen=lines[0][2], length=0.7)
    c.key(8.0, 1.05, f"best crack model for the ratio and speeds (C = {best['ratio+speed']})", style=lines[0][3], fill=lines[0][4],
          pen=lines[0][5], length=0.7)
    c.key(8.0, 0.6, '', pen=lines[1][2], length=0.7)
    c.key(8.0, 0.6, f"best crack model for all quantities (C = {best['all']})", style=lines[1][3], fill=lines[1][4], pen=lines[1][5],
          length=0.7)
    c.save('random_stiffness', pdf)


def random_lengths(pdf=False):
    """長さに分布のあるクラックのモデルが，平均的な波の測定値にどれだけ合うか（validation.lengths の結果）．"""
    profiles = read('lengths_profile.csv')
    limits = {r['kind']: float(r['tolerance']) for r in read('lengths_limits.csv')}
    cases = {'dry': ('synthetics with dry cracks', COLOUR['dry']), 'liquid': ('with liquid-filled cracks', COLOUR['liquid']),
             'exponential': ('exponential-type random medium', RANDOM_SHADES['exponential'][1]),
             'gaussian': ('Gaussian-type random medium', RANDOM_SHADES['gaussian'][1])}
    c = Canvas(17.0, 14.0)
    fig = c.fig
    height, base = 3.9, 9.05

    # (a) 探した長さの分布．半長 0.25–2.5 の全体を使ったときの，密度に占める割合（長さの対数あたり）
    low, high = 0.25, 2.5
    c.move(1.25, base)
    view = dict(region=[0.2, 3.1, 0, 2.3], projection=f'X3.9cl/{height}c')
    fig.basemap(frame=['WSrt', 'x' + ticks((0.25, 0.5, 1, 2.5)) + '+lCrack half-length', 'ya0.5f0.25+lShare of crack density'], **view)
    half = np.geomspace(low, high, 121)
    for exponent, shade in ((1, '#b9b7b1'), (3, '#7d7b76'), (5, '#2b2a28')):
        share = half ** (3.0 - exponent)
        share = share / (((share[1:] + share[:-1]) / 2) * np.diff(np.log(half))).sum()
        fig.plot(x=half, y=share, pen=f'1.4p,{shade}', **view)
    for x, y, text, justify, offset in ((high, 2.02, '@~g@~ = 1', 'RM', '-0.2c/0c'), (low, 2.02, '@~g@~ = 5', 'LM', '0.2c/0c'),
                                        (np.sqrt(low * high), 0.434, '@~g@~ = 3', 'CB', '0c/0.1c')):
        fig.text(x=x, y=y, text=text, font=f'8p,{FONT},{INK}', justify=justify, offset=offset, **view)
    fig.text(position='TL', text='(a) Length distributions searched', font=f'8.5p,{FONT},{INK}', justify='BL',
             offset='-0.9c/0.55c', no_clip=True)
    fig.text(position='TL', text='widest range of lengths', font=f'8p,{FONT},{INK}', justify='BL', offset='0c/0.1c', no_clip=True)

    # (b) 段階 3（測れた量すべて）の差の最小値．左は長さの範囲の広さごと，右は最も広い範囲での指数ごと
    upper = limits['upper_all']
    panels = (('span', [0.88, 11.4], 'l', 'x' + ticks((1, 2, 3, 5, 10)) + '+lLongest / shortest length', 'by width of the length range'),
              ('exponent_widest', [0.7, 5.3], '', 'xa1f0.5+lExponent @~g@~', 'by exponent, widest range of lengths'))
    for j, (kind, edge, log, axis, title) in enumerate(panels):
        c.move(7.0 + j * 5.0, base)
        view = dict(region=[*edge, 0, 6], projection=f'X4.4c{log}/{height}c')
        fig.plot(x=[*edge, *edge[::-1]], y=[0, 0, 1, 1], fill=PAPER, **view)
        fig.basemap(frame=['WSrt' if j == 0 else 'wSrt', axis, 'ya1f0.5' + ('+lSmallest gap, in tolerances' if j == 0 else '')], **view)
        fig.plot(x=edge, y=[1, 1], pen=f'0.8p,{GREY}', **view)
        fig.plot(x=edge, y=[upper, upper], pen=f'0.8p,{GREY},3_2:0', **view)
        for case, (_, colour) in cases.items():
            rows = [r for r in profiles if (r['case'], r['stage'], r['kind']) == (case, 'all', kind)]
            assert len(rows) == (13 if kind == 'span' else 9)
            x, y = [float(r['value']) for r in rows], [float(r['gap']) for r in rows]
            fig.plot(x=x, y=y, pen=f'1.4p,{colour}', **view)
            fig.plot(x=x, y=y, style='c0.12c', fill=colour, pen=f'0.3p,{INK}', **view)
        fig.text(position='TL', text=title, font=f'8p,{FONT},{INK}', justify='BL', offset='0c/0.1c', no_clip=True)
        if j == 0:
            fig.text(position='TL', text='(b) Smallest gap from the measured mean wave, in all quantities',
                     font=f'8.5p,{FONT},{INK}', justify='BL', offset='-1.0c/0.55c', no_clip=True)
    for k, (case, (text, colour)) in enumerate(cases.items()):
        c.key(0.3 + 5.6 * (k % 2), 7.7 - 0.42 * (k // 2), text, pen=f'1.4p,{colour}', length=0.55)
    c.key(0.3, 6.86, 'shaded: overlaps, by the criteria set before the calculation', band=PAPER, length=0.55)
    c.key(9.3, 6.86, 'at or above the broken line: does not overlap', pen=f'0.8p,{GREY},3_2:0', length=0.55)

    # (c) 指数関数型の媒質の測定値と，2 つのクラックのモデル（近似なしの理論の値）
    case, colour, pale = 'exponential', RANDOM_SHADES['exponential'][1], RANDOM_SHADES['exponential'][3]
    seen = {r['band']: r for r in read('stiffness_measured.csv') if r['case'] == case}
    exact = read('lengths_exact_model.csv')
    model = {kind: {r['band']: r for r in exact if (r['kind'], r['case'], r['stage']) == (kind, case, 'all')} for kind in ('paths', 'best')}
    assert all(len(model[kind]) == 3 and float(r['low']) < float(r['high']) for kind in model for r in model[kind].values())
    assert all(min(float(r['size_P']), float(r['size_S'])) >= 0.2 for kind in model for r in model[kind].values())
    both = lambda band: seen[band]['usable_P'] == '1' and seen[band]['usable_S'] == '1'
    width, height, left, step, base = 2.45, 3.1, 1.05, 3.3, 2.4
    # (見出し, 測った値の列, 使える帯域, 許容幅, 対数の軸か, 範囲, 目盛り)
    panels = (('P-to-S attenuation ratio', 'ratio', both, lambda band: max(limits['ratio'], 2 * float(seen[band]['ratio_log_error'])),
               True, [0.5, 2.0], (0.5, 0.7, 1, 1.5, 2)),
              ('S speed / matrix', 'speed_S', lambda band: seen[band]['usable_S'] == '1',
               lambda band: max(limits['speed'], 2 * float(seen[band]['speed_error_S'])), False, [0.86, 1.05], None),
              ('P speed / matrix', 'speed_P', lambda band: seen[band]['usable_P'] == '1',
               lambda band: max(limits['speed'], 2 * float(seen[band]['speed_error_P'])), False, [0.86, 1.05], None),
              ('S mean free path', 'path_S', lambda band: seen[band]['usable_S'] == '1',
               lambda band: max(limits['rate_S'], 2 * float(seen[band]['rate_log_error_S'])), True, [1, 120], (1, 3, 10, 30, 100)),
              ('P mean free path', 'path_P', lambda band: seen[band]['usable_P'] == '1',
               lambda band: max(limits['rate_P'], 2 * float(seen[band]['rate_log_error_P'])), True, [1, 120], (1, 3, 10, 30, 100)))
    lines = (('paths', -0.2, f'1p,{GREY},3_2:0', 't0.2c', 'white', f'0.8p,{GREY}'),
             ('best', 0.2, f'1p,{INK}', 'd0.19c', INK, f'0.4p,{INK}'))
    for j, (title, column, usable, wide, log, span, shown) in enumerate(panels):
        c.move(left + j * step, base)
        view = dict(region=[0.45, 3.55, *span], projection=f"X{width}c/{height}c{'l' if log else ''}")
        fig.basemap(frame=['WSrt', 'x' + named_ticks({1: 'low', 2: 'middle', 3: 'high'}),
                           'y' + (ticks(shown) if log else 'a0.04f0.02')], **view)
        for kind, shift, pen, style, fill, edge in lines:
            values = [float(model[kind][band][column]) for band in data.BANDS]
            fig.plot(x=[k + 1 + shift for k in range(3)], y=values, pen=pen, **view)
            fig.plot(x=[k + 1 + shift for k in range(3)], y=values, style=style, fill=fill, pen=edge, **view)
        for k, band in enumerate(data.BANDS):
            value = float(seen[band][column])
            if usable(band):
                ends = [value * np.exp(-wide(band)), value * np.exp(wide(band))] if log else [value - wide(band), value + wide(band)]
                fig.plot(x=[k + 1, k + 1], y=ends, pen=f'5p,{pale}', **view)
                fig.plot(x=[k + 1], y=[value], style='c0.22c', fill=colour, pen=f'0.5p,{INK}', **view)
            else:
                fig.plot(x=[k + 1], y=[value], style='c0.2c', fill='white', pen=f'0.8p,{colour}', **view)
        fig.text(position='TL', text=title, font=f'8p,{FONT},{INK}', justify='BL', offset='0c/0.1c', no_clip=True)
        if j == 0:
            fig.text(position='TL', text='(c) Exponential-type random medium: measured mean wave, and two crack models with a spread of lengths',
                     font=f'8.5p,{FONT},{INK}', justify='BL', offset='-0.7c/0.55c', no_clip=True)

    def named(kind):
        one = model[kind]['low']
        return f"C = {one['stiffness']}, half-lengths {float(one['low']):.2f} to {float(one['high']):.2f}, @~g@~ = {float(one['exponent']):g}"

    c.key(0.3, 1.3, '', band=pale, length=0.3)
    c.key(0.3, 1.3, 'measured, with the tolerance', style='c0.22c', fill=colour, pen=f'0.5p,{INK}', length=0.3)
    c.key(8.0, 1.3, 'measured, band not used (mean wave too weak)', style='c0.2c', fill='white', pen=f'0.8p,{colour}', length=0.3)
    c.key(0.3, 0.85, '', pen=lines[0][2], length=0.7)
    c.key(0.3, 0.85, f"crack model closest in the mean free paths alone ({named('paths')})", style=lines[0][3], fill=lines[0][4],
          pen=lines[0][5], length=0.7)
    c.key(0.3, 0.4, '', pen=lines[1][2], length=0.7)
    c.key(0.3, 0.4, f"crack model closest in all quantities ({named('best')})", style=lines[1][3], fill=lines[1][4], pen=lines[1][5],
          length=0.7)
    c.save('random_lengths', pdf)


DRAWINGS = {'concept': concept, 'flow': flow, 'structure': structure, 'waveforms': waveforms,
            'envelope_making': envelope_making,
            'envelopes_two_stage': envelopes_two_stage, 'two_stage_results': two_stage_results,
            'envelopes_one_stage': envelopes_one_stage, 'one_stage_misfit': one_stage_misfit,
            'one_stage_estimates': one_stage_estimates, 'region': region, 'ranges': ranges,
            'random_structure': random_structure, 'random_envelopes': random_envelopes, 'random_results': random_results,
            'random_ratio': random_ratio, 'random_stiffness': random_stiffness, 'random_lengths': random_lengths}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('names', nargs='*', help=f"描く図（省くと全部）：{' '.join(DRAWINGS)}")
    parser.add_argument('--pdf', action='store_true', help='PDF も書く')
    parser.add_argument('--workers', type=int, default=3, help='一段階のモデルの計算に使うプロセスの数')
    args = parser.parse_args()
    WORKERS = args.workers
    for name in args.names or DRAWINGS:
        DRAWINGS[name](args.pdf)
