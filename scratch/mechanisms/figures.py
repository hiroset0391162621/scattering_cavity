"""メカニズムの計算（scratch/mechanisms）の図．PyGMT で描く．

    .venv/bin/python scratch/mechanisms/figures.py                 # 全部の図を scratch/mechanisms/figures/*.png に書く
    .venv/bin/python scratch/mechanisms/figures.py source layout   # 名前を挙げた図だけ

図の様式（文字，色）は validation/synthetic_figures.py に合わせ，その Canvas などを使う．図の中の文字は英語
（GMT の標準のフォントに日本語の字形がないため）．材料は，このフォルダの csv，npz と out/ の応答で，新しい波の計算はしない．
patch の図だけは，保存済みの応答から方位ごとの相関の低下を測り，patch_azimuth.csv にも書く．
色の決まり：暖色は亀裂が開く側（遅くなる），青は亀裂が閉じる側（速くなる）．
"""
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'dvv'), str(HERE.parents[1])]

import csv
import tempfile

import numpy as np

from validation import synthetic_figures as sf
from validation.synthetic_figures import ACCENT, FONT, GREY, INK, Canvas, heading

OUT = HERE / 'figures'
SLOW = ('#fdeee4', '#fbd9c5', '#f8bd9b', '#f49c6d', '#ea7a44', '#d05a25', '#a8410f')     # 開く側（遅くなる）．薄い → 濃い
FAST = ('#e8f1fb', '#cfe2f7', '#a9cbf0', '#7cb0e8', '#4f93dd', '#2a73c4', '#16519a')     # 閉じる側（速くなる）
LEVELS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)                                                 # 色を変える絶対値の境界
MINUS = '@~\\055@~'
PAPER_FILL = '#f6f5f1'                                                                    # 模式図の箱の地の色


def save(c, name):
    OUT.mkdir(exist_ok=True)
    c.fig.savefig(OUT / f'{name}.png', dpi=300)
    print(f'scratch/mechanisms/figures/{name}.png', flush=True)


def read(name):
    with open(HERE / name, newline='') as f:
        return list(csv.DictReader(f))


def classes(values):
    """値を，符号と絶対値の境界で 14 の階級に分ける（0–6 が負で絶対値の大きい順，7–13 が正で小さい順）．"""
    step = np.searchsorted(LEVELS, np.abs(values))
    return np.where(values < 0, 6 - step, 7 + step).astype(float)


def class_cpt():
    path = Path(tempfile.mkdtemp()) / 'classes.cpt'
    colours = list(FAST[::-1]) + list(SLOW)
    path.write_text(''.join(f'{i - 0.5} {c} {i + 0.5} {c}\n' for i, c in enumerate(colours)))
    return str(path)


def class_key(c, x, y, width=0.62, height=0.26, unit=''):
    """階級の色の見本．左が閉じる側，右が開く側．"""
    page = c.page()
    colours = list(FAST[::-1]) + list(SLOW)
    for i, colour in enumerate(colours):
        c.fig.plot(x=[x + i * width, x + (i + 1) * width, x + (i + 1) * width, x + i * width],
                   y=[y, y, y + height, y + height], fill=colour, pen=f'0.2p,{GREY}', **page)
    bounds = [f'{MINUS}{v:g}' for v in LEVELS[::-1]] + ['0'] + [f'{v:g}' for v in LEVELS]
    for i, text in enumerate(bounds):
        c.write(x + (i + 1) * width, y - 0.2, text, 6.5, 'MC')
    c.write(x, y + height + 0.22, 'compression: cracks close, faster', 7, 'ML')
    c.write(x + 14 * width, y + height + 0.22, 'extension: cracks open, slower', 7, 'MR')
    if unit:
        c.write(x + 14 * width + 0.15, y + height / 2, unit, 7, 'ML')


# ---- 圧力源のひずみと応力 ---------------------------------------------------------------------------------------------

def source_figure():
    """圧力源（半無限体の中の膨張の点源）が膨らんだときの，体積ひずみと，鉛直断面の中の平均応力．

    (a) 体積ひずみ．向きがランダムなクラックの平均の開閉を決める．(b) 断面の中の平均応力 (σ_rr + σ_zz) / 2．
    法線が断面の中にあるクラックの平均の開閉を決める．(c)(d) 地表での値．(d) は縦軸を拡大した図．
    """
    import pygmt
    import xarray as xr

    import source

    r, z = np.linspace(0.0, 5.0, 1001), np.linspace(0.0, 3.0, 601)
    rr, zz = np.meshgrid(r, z)
    err, ett, ezz, erz = source.strain(rr, zz)
    volumetric = err + ett + ezz
    srr, stt, szz, srz = source.stress(rr, zz)
    in_plane = (srr + szz) / 2
    hidden = np.hypot(rr, zz - 1) < 0.12                      # 点源のすぐ近く（値が発散する）は塗らない
    c = Canvas(17.0, 15.0)
    fig = c.fig
    cpt = class_cpt()
    width, height, left = 9.0, 5.4, 1.3
    region, projection = [0, 5, 0, 3], f'X{width}c/-{height}c'
    panels = ((volumetric, 8.7, '(a) Volumetric strain (randomly oriented cracks)'),
              (in_plane, 1.9, '(b) Mean normal stress within the section (cracks striking across it)'))
    for values, bottom, title in panels:
        grid = xr.DataArray(np.where(hidden, np.nan, classes(values)), coords={'z': z, 'r': r}, dims=('z', 'r'))
        c.move(left, bottom)
        fig.grdimage(grid=grid, region=region, projection=projection, cmap=cpt, interpolation='n', nan_transparent=True)
        fig.basemap(region=region, projection=projection,
                    frame=['WSne', 'xa1f0.5+lhorizontal distance / source depth', 'ya1f0.5+ldepth / source depth'])
        smooth = xr.DataArray(np.where(np.hypot(rr, zz - 1) < 0.2, np.nan, values), coords={'z': z, 'r': r}, dims=('z', 'r'))
        fig.grdcontour(grid=smooth, levels=[0], pen=f'1p,{INK}', region=region, projection=projection)
        fig.plot(x=[0], y=[1], style='a0.42c', fill=INK, pen=f'0.3p,{INK}', no_clip=True)
        fig.text(x=0.16, y=1.0, text='source', font=f'7.5p,{FONT},{INK}', justify='ML')
        heading(fig, title)
    c.move(left, 8.7)
    fig.text(x=0.55, y=0.42, text='opens', font=f'8p,{FONT}-Bold,{INK}', justify='ML', region=region, projection=projection)
    fig.text(x=3.3, y=0.6, text='closes (weakly)', font=f'8p,{FONT}-Bold,{INK}', justify='ML')
    fig.text(x=2.45, y=2.2, text='zero: r = @~\\326@~2 (z + c)', font=f'7.5p,{FONT},{INK}', justify='MR', angle=-35.3)
    c.move(left, 1.9)
    fig.text(x=0.08, y=0.16, text='opens', font=f'8p,{FONT}-Bold,{INK}', justify='ML', region=region, projection=projection)
    fig.text(x=2.2, y=1.0, text='closes', font=f'8p,{FONT}-Bold,{INK}', justify='ML')
    fig.text(x=2.6, y=2.75, text='opens (weakly)', font=f'8p,{FONT}-Bold,{INK}', justify='ML')
    class_key(c, 1.3, 0.35, unit='')
    c.write(10.3, 0.48, 'units: A / c@+3@+ (strain),', 7)
    c.write(10.3, 0.16, '@~m@~ A / c@+3@+ (stress); A = @~D@~V / 4@~p@~', 7)

    # 地表での値
    rows = [row for row in read('source_surface.csv') if float(row['depth']) == 0.0]
    x = np.array([float(row['r']) for row in rows])
    theta = np.array([float(row['volumetric']) for row in rows])
    plane = np.array([float(row['in_plane_mean']) for row in rows])
    hoop = np.array([float(row['hoop_stress']) for row in rows])
    lines = ((theta, f'1.5p,{INK}', 'volumetric strain'), (plane, '1.5p,#2a73c4', 'in-section stress'),
             (hoop, '1.5p,#d05a25,4_2', 'hoop stress'))
    for bottom, (low, high), step, title in ((8.7, (-2.0, 10.5), 'a2f1', '(c) At the surface (+: extension)'),
                                             (1.9, (-0.9, 0.9), 'a0.3f0.1', '(d) Same, enlarged')):
        c.move(11.9, bottom)
        fig.basemap(region=[0, 5, low, high], projection=f'X4.6c/{height}c',
                    frame=['WSne', 'xa1f0.5+lhorizontal distance / source depth', f'y{step}'])
        fig.plot(x=[0, 5], y=[0, 0], pen=f'0.5p,{GREY}')
        fig.plot(x=[2 ** 0.5] * 2, y=[low, high], pen=f'0.5p,{GREY},2_2')
        for values, pen, _ in lines:
            fig.plot(x=x, y=values, pen=pen)
        heading(fig, title)
    c.move(11.9, 8.7)
    fig.text(x=2 ** 0.5 + 0.08, y=9.6, text='@~\\326@~2', font=f'7p,{FONT},{INK}', justify='ML', region=[0, 5, -2.0, 10.5], projection=f'X4.6c/{height}c')
    for i, (_, pen, name) in enumerate(lines):
        c.key(13.55, 13.1 - 0.36 * i, name, pen=pen, length=0.6, size=7)
    save(c, 'source')


# ---- クラックの配置 ---------------------------------------------------------------------------------------------------

def segments(x, z, angle, half):
    """クラックの線分を，1 回の plot で描ける形（NaN で区切った並び）にする．"""
    tx, tz = np.cos(angle) * half, np.sin(angle) * half
    xs = np.column_stack([x - tx, x + tx, np.full(len(x), np.nan)]).ravel()
    zs = np.column_stack([z - tz, z + tz, np.full(len(x), np.nan)]).ravel()
    return xs, zs


def layout_figure():
    """波長と同程度のクラックの配置と，変える部分．(a) 一様に現れる 50 本，(b) 閉じてなくなる 50 本，(c) 一部の場所だけに現れる 50 本．

    灰色は変わらないクラック，星は震源，円は観測点を並べた距離 12 と 18 の円．
    """
    import model
    from validation import envelope_data as data

    base = model.base_cracks()
    gone = model.removed()
    kept = np.setdiff1d(np.arange(len(base)), gone)
    panels = (('(a) 50 new cracks, spread evenly', np.arange(len(base)), model.new_cracks(model.EXTRA), SLOW[5], None),
              ('(b) 50 cracks close and vanish', kept, tuple(v[gone] for v in (base.x, base.z, base.angle, base.half_length)), FAST[5], None),
              ('(c) 50 new cracks within one patch', np.arange(len(base)), model.new_cracks(model.EXTRA, True), SLOW[5], model.PATCH))
    c = Canvas(17.0, 6.9)
    fig = c.fig
    size = 5.1
    for i, (title, stay, changed, colour, patch) in enumerate(panels):
        c.move(0.55 + i * 5.55, 0.95)
        region, projection = [-41, 41, -41, 41], f'X{size}c/{size}c'
        fig.basemap(region=region, projection=projection, frame=['wsne'])
        turn = np.linspace(0, 2 * np.pi, 181)
        fig.plot(x=data.RADIUS * np.cos(turn), y=data.RADIUS * np.sin(turn), pen=f'0.5p,{GREY}')
        if patch:
            fig.plot(x=patch[0] + patch[2] * np.cos(turn), y=patch[1] + patch[2] * np.sin(turn), pen=f'0.7p,{INK},3_2')
        for radius in (12.0, 18.0):
            fig.plot(x=radius * np.cos(turn), y=radius * np.sin(turn), pen=f'0.4p,{INK},1_1.5')
        xs, zs = segments(base.x[stay], base.z[stay], base.angle[stay], base.half_length[stay])
        fig.plot(x=xs, y=zs, pen='0.5p,#9a9a96')
        xs, zs = segments(*changed)
        fig.plot(x=xs, y=zs, pen=f'1.3p,{colour}')
        fig.plot(x=[0], y=[0], style='a0.3c', fill=INK)
        heading(fig, title)
    page = c.page()
    c.key(0.6, 0.45, 'cracks that stay (half-length 1)', pen='0.8p,#9a9a96', length=0.6, size=7.5)
    c.key(5.6, 0.45, 'cracks that appear', pen=f'1.5p,{SLOW[5]}', length=0.6, size=7.5)
    c.key(8.9, 0.45, 'cracks that close', pen=f'1.5p,{FAST[5]}', length=0.6, size=7.5)
    c.key(11.9, 0.45, 'receiver rings (12, 18)', pen=f'0.5p,{INK},1_1.5', length=0.6, size=7.5)
    c.key(0.6, 0.12, '', style='a0.26c', fill=INK, length=0.6)
    c.write(1.35, 0.12, 'source', 7.5)
    c.key(5.6, 0.12, 'region of cracks (radius 40)', pen=f'0.6p,{GREY}', length=0.6, size=7.5)
    c.key(11.9, 0.12, 'patch (a tenth of the area)', pen=f'0.8p,{INK},3_2', length=0.6, size=7.5)
    save(c, 'layout')


# ---- クラックの密度と速度，閉じる応力 ---------------------------------------------------------------------------------

def sensitivity_figure():
    """(a)(b) 微小亀裂の密度と速度（2 次元，3 次元）．色は中身，実線は S波，破線は P波．
    (c) 体積ひずみあたりの S波の速度変化と，閉じやすさを決める代表の縦横比．横線は観測された感度．
    """
    import sensitivity as sens

    rows = read('sensitivity.csv')
    colour = {'dry': sf.COLOUR['dry'], 'gas': sf.COLOUR['gas'], 'liquid': sf.COLOUR['liquid']}
    c = Canvas(17.0, 7.6)
    fig = c.fig
    for i, dim in enumerate((2, 3)):
        c.move(1.2 + i * 5.0, 1.9)
        fig.basemap(region=[0, 0.3, 0.55, 1.0], projection='X4.2c/4.9c',
                    frame=['WSne' if i == 0 else 'wSne', 'xa0.1f0.05+lcrack density', 'ya0.1f0.05' + ('+lspeed / speed without cracks' if i == 0 else '')])
        for name in ('dry', 'gas', 'liquid'):
            pick = [row for row in rows if int(row['dimension']) == dim and row['filling'] == name]
            e = np.array([float(row['density']) for row in pick])
            fig.plot(x=e, y=np.array([float(row['vp']) for row in pick]) / 3 ** 0.5, pen=f'1.2p,{colour[name]},4_2')
            fig.plot(x=e, y=np.array([float(row['vs']) for row in pick]), pen=f'1.5p,{colour[name]}')
        heading(fig, f'({"ab"[i]}) {"2-D (line cracks)" if dim == 2 else "3-D (disc cracks)"}')
    c.key(1.2, 0.62, 'dry', pen=f'1.5p,{colour["dry"]}', length=0.6, size=7.5)
    c.key(2.9, 0.62, 'gas-filled (C = 1)', pen=f'1.5p,{colour["gas"]}', length=0.6, size=7.5)
    c.key(6.4, 0.62, 'liquid-filled (no opening)', pen=f'1.5p,{colour["liquid"]}', length=0.6, size=7.5)
    c.key(1.2, 0.24, 'S wave', pen=f'1.5p,{INK}', length=0.6, size=7.5)
    c.key(2.9, 0.24, 'P wave', pen=f'1.2p,{INK},4_2', length=0.6, size=7.5)

    c.move(12.1, 1.9)
    region, projection = [1e-6, 1e-2, 1, 1e6], 'X4.3cl/4.9cl'
    fig.basemap(region=region, projection=projection,
                frame=['WSne', 'xa1p+lrepresentative aspect ratio of cracks', 'ya1p+l|dv/v| per unit volumetric strain'])
    alpha = np.logspace(-6, -2, 41)
    found = sens.table()
    for dim, pen in ((3, f'1.5p,{INK}'), (2, f'1.2p,{INK},4_2')):
        d = sens.slope(found[dim, 'dry'][:, 1], 0.1)
        fig.plot(x=alpha, y=-d * 0.1 * sens.strain_modulus(dim) / sens.closure_stress(alpha, dim), pen=pen)
    marks = ((6.9e4, 'tide, 1@~\\055@~2 Hz'), (5e3, 'tide, 2@~\\055@~8 Hz'), (1e2, 'volcano, long term'))
    for value, text in marks:
        fig.plot(x=[1e-6, 1e-2], y=[value, value], pen=f'0.6p,{ACCENT},2_2')
        fig.text(x=1.4e-6 if value < 1e3 else 8e-3, y=value * 1.5, text=text, font=f'7p,{FONT},{INK}', justify='BL' if value < 1e3 else 'BR')
    heading(fig, '(c) S wave, dry, density 0.1')
    c.key(12.1, 0.62, '3-D', pen=f'1.5p,{INK}', length=0.6, size=7.5)
    c.key(13.6, 0.62, '2-D', pen=f'1.2p,{INK},4_2', length=0.6, size=7.5)
    c.key(12.1, 0.24, 'observed sensitivities', pen=f'0.8p,{ACCENT},2_2', length=0.6, size=7.5)
    save(c, 'sensitivity')


# ---- 波形 -------------------------------------------------------------------------------------------------------------

WAVE_PAIRS = ((('base', 'close10'), '10 % of the microcracks close', FAST[5]),
              (('base', 'open10'), '10 % more microcracks open', SLOW[5]),
              (('base', 'remove10'), '50 of the 500 wavelength-scale cracks close', FAST[5]),
              (('base', 'add10'), '50 new wavelength-scale cracks appear', SLOW[5]))
ZOOMS = ((10.5, 18.5), (44.0, 52.0))


def waves_figure(band='middle', source='couple'):
    """変化の前後の波形．1 つの観測点（距離 12）の横成分．左は直達 S波のまわり，右は遅い経過時間．黒が前，色が後．"""
    import measure
    import model
    from validation import envelope_data as data

    pairs = [item for item in WAVE_PAIRS if model.path_of(item[0][1]).exists()]
    table = measure.read(measure.TABLE) if measure.TABLE.exists() else []
    d = np.load(model.path_of('base'))
    azimuth = np.radians(sf.shown_receivers()['B'])
    on = np.flatnonzero(d['ring'] == 1)
    b = on[np.argmin(np.abs(np.angle(np.exp(1j * (np.arctan2(d['z'][on], d['x'][on]) - azimuth)))))]
    row, top = 2.45, 0.75 + 2.45 * len(pairs)
    c = Canvas(17.0, top + 0.75)
    fig = c.fig
    left, width, gap = 0.6, 7.7, 0.5
    for i, (pair, text, colour) in enumerate(pairs):
        time, a, angle, _ = measure.record(pair[0], band, source)
        after = measure.record(pair[1], band, source)[1]
        across = lambda w: -w[0, b] * np.sin(angle[b]) + w[1, b] * np.cos(angle[b])
        bottom = top - (i + 1) * row + 0.45
        for k, (lo, hi) in enumerate(ZOOMS):
            inside = (time >= lo) & (time <= hi)
            peak = np.abs(across(a)[inside]).max()
            c.move(left + k * (width + gap), bottom)
            view = dict(region=[lo, hi, -1.5, 1.5], projection=f'X{width}c/1.55c')
            fig.basemap(frame=['wSrt', 'xa2f1' + ('+lTime (crack half-length / S-wave speed)' if i == len(pairs) - 1 else '')], **view)
            fig.plot(x=time[inside], y=across(a)[inside] / peak, pen=f'1p,{INK}', **view)
            fig.plot(x=time[inside], y=across(after)[inside] / peak, pen=f'1p,{colour}', **view)
            if k == 0:
                heading(fig, f'({"abcd"[i]}) {text}', 8.0, 0.08)
        pick = [r for r in table if (r['first'], r['second'], r['band'], r['source'], r['place']) == (*pair, band, source, 'all')
                and r['distance'] == 12.0 and (r['start'], r['end']) == (40.0, 48.0)]
        if pick:
            note = f"coda (lapse 40{MINUS}48): dv/v {pick[0]['dvv'] * 100:+.2f} %, correlation {pick[0]['correlation']:.2f}".replace('-', MINUS)
            c.write(left + 2 * width + gap, bottom + 1.55 + 0.2, note, 7.5, 'MR')
    c.write(left, top + 0.52, f'Transverse component at one receiver (distance 12), middle band, shear source.  Black: before.  Colour: after.', 7.5)
    c.write(left, top + 0.2, 'Left: around the direct S wave.  Right: late lapse time.  Each panel is scaled to the peak of the trace before the change.', 7.5)
    save(c, 'waves')


# ---- 速度変化と相関の低下のまとめ -------------------------------------------------------------------------------------

KINDS = {'matrix': ('microcracks open or close', sf.COLOUR['dry']), 'cracks': ('wavelength-scale cracks appear or close', sf.COLOUR['liquid']),
         'patch': ('new cracks within one patch', '#6d50e6'), 'spring': ('gas-filled cracks become softer', sf.COLOUR['gas'])}
PAIR_INFO = {('base', 'close10'): ('10 % of microcracks close', 'matrix'), ('base', 'open2'): ('2 % more microcracks', 'matrix'),
             ('base', 'open10'): ('10 % more microcracks', 'matrix'), ('wet', 'wet11'): ('10 % more liquid-filled microcracks', 'matrix'),
             ('base', 'remove10'): ('50 of 500 cracks close', 'cracks'), ('base', 'add2'): ('10 new cracks', 'cracks'),
             ('base', 'add10'): ('50 new cracks', 'cracks'), ('base', 'addlocal'): ('50 new cracks in one patch', 'patch'),
             ('gasC10', 'gasC08'): ('gas-filled cracks, C 1 @~\\256@~ 0.8', 'spring')}
BAND_MARK = {'low': 'c0.18c', 'middle': 's0.18c', 'high': 't0.22c'}


def coda_and_loss(table, pair, band):
    """波の計算の表から，コーダの dv/v（窓 16–56）と，遅い経過時間（48–56）の 1 - 相関 を，震源と距離で平均して返す．"""
    import measure

    pick = [r for r in table if (r['first'], r['second'], r['band'], r['place']) == (*pair, band, 'all')]
    dvv = np.mean([r['dvv'] for r in pick if (r['start'], r['end']) == measure.WINDOWS[-1]])
    loss = np.mean([1 - r['correlation'] for r in pick if (r['start'], r['end']) == measure.WINDOWS[5]])
    return dvv, loss


def summary_figure():
    """(a) コーダの dv/v（窓 16–56，3 つの震源と距離 12，18 の平均）．印は帯域，黒い短い縦線は平均的な波の理論による見積もり
    （一様な変化の場合．1 か所だけの変化には引かない）．
    (b) dv/v の大きさと，遅い経過時間（48–56）での相関の低下（引き伸ばして合わせた後の 1 - 相関）．色は変化の種類，印は帯域．
    """
    import measure

    table, theory = measure.read(measure.TABLE), measure.read(measure.THEORY)
    pairs = [pair for pair in PAIR_INFO if any((r['first'], r['second']) == pair for r in table)]

    def measured(pair, band):
        return coda_and_loss(table, pair, band)

    row, bottom = 0.7, 2.3
    height = row * len(pairs)
    c = Canvas(17.0, bottom + height + 0.65)
    fig = c.fig
    c.move(5.2, bottom)
    view = dict(region=[-2.0, 2.0, 0, len(pairs)], projection=f'X4.9c/{height}c')
    fig.basemap(frame=['wSnt', 'xa1f0.5g1+lcoda dv/v (%)'], **view)
    fig.plot(x=[0, 0], y=[0, len(pairs)], pen=f'0.6p,{INK}', **view)
    for i, pair in enumerate(pairs):
        y = len(pairs) - i - 0.5
        kind = PAIR_INFO[pair][1]
        for band, shift in (('low', 0.24), ('middle', 0.0), ('high', -0.24)):
            fig.plot(x=[measured(pair, band)[0] * 100], y=[y + shift], style=BAND_MARK[band], fill=KINDS[kind][1], pen='0.5p,white', **view)
            if kind != 'patch':
                th = next(r for r in theory if (r['first'], r['second'], r['band']) == (*pair, band))
                fig.plot(x=[th['mixed_mean'] * 100] * 2, y=[y + shift - 0.15, y + shift + 0.15], pen=f'0.9p,{INK}', **view)
    heading(fig, '(a) Velocity change in the coda')
    for i, pair in enumerate(pairs):
        c.write(5.0, bottom + (len(pairs) - i - 0.5) * row, PAIR_INFO[pair][0], 7.5, 'MR')

    c.move(11.9, bottom)
    view = dict(region=[0.01, 3.0, 1e-4, 1.5], projection=f'X4.6cl/{height}cl')
    fig.basemap(frame=['WSnt', 'xa1pf3+l|coda dv/v| (%)', 'ya1pf3+lloss of correlation, lapse 48 to 56'], **view)
    for pair in pairs:
        colour = KINDS[PAIR_INFO[pair][1]][1]
        for band in ('low', 'middle', 'high'):
            dvv, loss = measured(pair, band)
            fig.plot(x=[abs(dvv) * 100], y=[loss], style=BAND_MARK[band], fill=colour, pen='0.5p,white', **view)
    for x, y, text, justify in ((0.012, 1.0, 'wavelength-scale cracks', 'ML'), (0.2, 1.2e-3, 'microcracks', 'MR'),
                                (0.012, 0.03, 'softer gas-filled cracks', 'ML')):
        fig.text(x=x, y=y, text=text, font=f'7.5p,{FONT},{INK}', justify=justify, **view)
    heading(fig, '(b) Loss of correlation')
    names = list(KINDS.values())
    for k, (name, colour) in enumerate(names):
        c.key(0.4 + 7.0 * (k % 2), 1.0 - 0.36 * (k // 2), name, style='c0.18c', fill=colour, length=0.3, size=7.5)
    for k, (band, mark) in enumerate(BAND_MARK.items()):
        c.key(0.4 + 2.2 * k, 0.24, f'{band} band', style=mark, fill=GREY, length=0.3, size=7.5)
    c.key(7.4, 0.24, 'estimate from the mean-wave theory (uniform change), (a) only', pen=f'0.9p,{INK}', length=0.3, size=7.5)
    save(c, 'summary')

# ---- 1 か所だけに現れる場合 ------------------------------------------------------------------------------------------

PATCH_COLOUR = KINDS['patch'][1]
BAND_SHADE = {'low': '#988efd', 'middle': '#6d50e6', 'high': '#4108a6'}        # 同じ色相で，低い帯域ほど薄い


def patch_figure(band='middle', source='couple', window=(40.0, 56.0), count=12):
    """1 か所だけにクラックが現れる場合（base → addlocal）．(a) 配置と観測点の分け方，(b) 方位ごとの相関の低下，
    (c)(d) 現れた場所の側と反対側の観測点の波形．

    (b) は，距離 12 の円周を 30 度ごとの扇形（観測点 6 点ずつ）に分け，扇形ごとに引き伸ばして合わせた後の 1 − 相関を，
    3 つの震源で平均した値（経過時間は window）．table.csv にはない分け方で，保存済みの応答からこの図のために測り，
    patch_azimuth.csv に書く（方位は，現れた場所の方位から測った扇形の中心）．
    """
    import measure
    import model
    from validation import envelope_data as data

    pair = ('base', 'addlocal')
    base, new = model.base_cracks(), model.new_cracks(model.EXTRA, True)
    toward = np.arctan2(model.PATCH[1], model.PATCH[0])
    width = 360 // count
    centres = np.arange(-180, 180, width)
    loss = {}
    for name in BAND_MARK:
        found = np.zeros((len(measure.SOURCES), count))
        for k, kind in enumerate(measure.SOURCES):
            time, a, angle, where = measure.record(pair[0], name, kind)
            b = measure.record(pair[1], name, kind)[1]
            on = np.flatnonzero(where == 1)
            degrees = np.degrees((angle[on] - toward + np.pi) % (2 * np.pi) - np.pi)
            which = np.floor(((degrees + 180 + width / 2) % 360) / width).astype(int)
            for i in range(count):
                found[k, i] = 1 - measure.an.stretch(time, a[:, on[which == i]], b[:, on[which == i]], *window, measure.GRID)[1]
        loss[name] = found.mean(axis=0)
        print(f'{name:6s} 1 - 相関（方位 {centres[0]} から {width} 度ごと）：' + ' '.join(f'{v:.3f}' for v in loss[name]), flush=True)
    with open(HERE / 'patch_azimuth.csv', 'w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['band', 'azimuth', 'loss'])
        out.writerows([name, int(centre), f'{value:.6g}'] for name in BAND_MARK for centre, value in zip(centres, loss[name]))

    c = Canvas(17.0, 10.75)
    fig = c.fig
    # (a) 配置
    size = 5.0
    c.move(0.55, 5.1)
    fig.basemap(region=[-41, 41, -41, 41], projection=f'X{size}c/{size}c', frame=['wsne'])
    turn = np.linspace(0, 2 * np.pi, 181)
    fig.plot(x=data.RADIUS * np.cos(turn), y=data.RADIUS * np.sin(turn), pen=f'0.5p,{GREY}')
    xs, zs = segments(base.x, base.z, base.angle, base.half_length)
    fig.plot(x=xs, y=zs, pen='0.5p,#9a9a96')
    xs, zs = segments(*new)
    fig.plot(x=xs, y=zs, pen=f'1.3p,{SLOW[5]}')
    fig.plot(x=model.PATCH[0] + model.PATCH[2] * np.cos(turn), y=model.PATCH[1] + model.PATCH[2] * np.sin(turn), pen=f'0.7p,{INK},3_2')
    fig.plot(x=12 * np.cos(turn), y=12 * np.sin(turn), pen=f'0.4p,{INK},1_1.5')
    for middle, colour in ((toward, PATCH_COLOUR), (toward + np.pi, INK)):
        arc = middle + np.linspace(-np.pi / 4, np.pi / 4, 46)
        fig.plot(x=12 * np.cos(arc), y=12 * np.sin(arc), pen=f'2.4p,{colour}')
        fig.plot(x=[12 * np.cos(middle)], y=[12 * np.sin(middle)], style='i0.3c', fill='white', pen=f'1p,{colour}')
    fig.plot(x=[0], y=[0], style='a0.3c', fill=INK)
    heading(fig, '(a) 50 new cracks within one patch')

    # (b) 方位ごとの相関の低下
    c.move(7.4, 5.95)
    view = dict(region=[-195, 195, 0, 1], projection='X9.0c/4.15c')
    for lo, hi, fill in ((-45, 45, '#ece9fb'), (-195, -135, PAPER_FILL), (135, 195, PAPER_FILL)):
        fig.plot(x=[lo, hi, hi, lo], y=[0, 0, 1, 1], fill=fill, **view)
    fig.basemap(frame=['WSne', 'xa90f30+lazimuth of the receivers, from the direction of the patch (degrees)',
                       'ya0.2f0.1+lloss of correlation'], **view)
    x = np.append(centres, 180)
    for name in BAND_MARK:
        y = np.append(loss[name], loss[name][0])                # -180 度と 180 度は同じ扇形
        fig.plot(x=x, y=y, pen=f'1.2p,{BAND_SHADE[name]}', **view)
        fig.plot(x=x, y=y, style=BAND_MARK[name], fill=BAND_SHADE[name], pen='0.5p,white', **view)
    fig.text(x=0, y=0.06, text='near side', font=f'7.5p,{FONT},{INK}', justify='MC', **view)
    for at, justify in ((-190, 'ML'), (190, 'MR')):
        fig.text(x=at, y=0.93, text='far side', font=f'7.5p,{FONT},{INK}', justify=justify, **view)
    heading(fig, f'(b) Loss of correlation around the ring (distance 12), lapse {window[0]:g} to {window[1]:g}')

    # (c)(d) 波形
    table = measure.read(measure.TABLE)
    time, a, angle, where = measure.record(pair[0], band, source)
    after = measure.record(pair[1], band, source)[1]
    on = np.flatnonzero(where == 1)
    inside = (time >= window[0]) & (time <= window[1])
    for k, (middle, place, text) in enumerate(((toward, 'near', '(c) Receiver facing the patch'), (toward + np.pi, 'far', '(d) Receiver on the far side'))):
        i = on[np.argmin(np.abs(np.angle(np.exp(1j * (angle[on] - middle)))))]
        across = lambda w: -w[0, i] * np.sin(angle[i]) + w[1, i] * np.cos(angle[i])
        peak = np.abs(across(a)[inside]).max()
        c.move(0.6 + k * 8.2, 1.75)
        view = dict(region=[*window, -1.5, 1.5], projection='X7.7c/1.6c')
        fig.basemap(frame=['wSrt', 'xa4f1+lTime (crack half-length / S-wave speed)'], **view)
        fig.plot(x=time[inside], y=across(a)[inside] / peak, pen=f'1p,{INK}', **view)
        fig.plot(x=time[inside], y=across(after)[inside] / peak, pen=f'1p,{PATCH_COLOUR}', **view)
        heading(fig, text, 8.5, 0.5)
        pick = [r for r in table if (r['first'], r['second'], r['band'], r['source'], r['place']) == (*pair, band, source, place)
                and r['distance'] == 12.0 and (r['start'], r['end']) == (48.0, 56.0)]
        note = f"all {place}-side receivers, lapse 48{MINUS}56: correlation {pick[0]['correlation']:.2f} after stretching"
        c.write(0.6 + k * 8.2, 1.75 + 1.6 + 0.22, note, 7.5)
    c.key(0.6, 0.62, 'cracks that stay', pen='0.8p,#9a9a96', length=0.6, size=7.5)
    c.key(3.8, 0.62, 'cracks that appear', pen=f'1.5p,{SLOW[5]}', length=0.6, size=7.5)
    c.key(7.25, 0.62, 'patch', pen=f'0.8p,{INK},3_2', length=0.6, size=7.5)
    c.key(9.0, 0.62, 'near-side receivers', pen=f'2.4p,{PATCH_COLOUR}', length=0.6, size=7.5)
    c.key(12.55, 0.62, 'far-side receivers', pen=f'2.4p,{INK}', length=0.6, size=7.5)
    for k, name in enumerate(BAND_MARK):
        c.key(0.6 + 2.2 * k, 0.24, f'{name} band', style=BAND_MARK[name], fill=BAND_SHADE[name], length=0.3, size=7.5)
    c.key(7.25, 0.24, 'waveform before', pen=f'1p,{INK}', length=0.6, size=7.5)
    c.key(10.4, 0.24, 'waveform after', pen=f'1p,{PATCH_COLOUR}', length=0.6, size=7.5)
    c.write(0.6, 4.6, 'Waveforms at two receivers on the ring (triangles in a): transverse component, middle band, shear source, late lapse time.', 7.5)
    save(c, 'patch')


# ---- 回復 -------------------------------------------------------------------------------------------------------------

def day_ticks():
    """経過時間（日）の対数の軸に，読みやすい時刻だけ目盛りを書く指定．"""
    marks = ((300.0 / 86400.0, '5 min'), (1.0 / 24.0, '1 h'), (1.0, '1 d'), (30.0, '1 mo'), (365.25, '1 yr'), (3652.5, '10 yr'))
    path = Path(tempfile.mkdtemp()) / 'days.txt'
    path.write_text(''.join(f'{v:.6g} a {text}\n' for v, text in marks) + ''.join(f'{v:.6g} f\n' for v in (7.0, 100.0, 1095.75)))
    return f'c{path}'


def healing_figure():
    """強震動のあとの回復（法則は仮定）．(a) 表層の剛性率の不足（Sawazaki ほか 2009 の値）と，当てはめた緩和関数．
    (b)(c) その関数で時間に直した，コーダの dv/v と，相関の低下（中の帯域．healing.py と同じ計算）．
    """
    import healing

    size, longest, _, lack = healing.fit()
    start = {row['pair']: (float(row['dvv']), float(row['loss'])) for row in read('healing.csv') if float(row['time']) == healing.T0}
    t = np.logspace(np.log10(healing.T0), np.log10(10 * healing.YEAR), 240)
    n = healing.relaxation(t, longest)
    days = t / healing.DAY
    span = [healing.T0 / healing.DAY * 0.7, 10 * healing.YEAR / healing.DAY * 1.3]
    kinds = (('base-open10', 2, sf.COLOUR['dry'], '10 % more microcracks'), ('base-add10', 1, sf.COLOUR['liquid'], '50 new wavelength-scale cracks'))
    ticks = day_ticks()
    c = Canvas(17.0, 7.1)
    fig = c.fig
    width, height, bottom = 4.2, 4.2, 1.95

    c.move(1.25, bottom)
    view = dict(region=[*span, 0.0, 0.55], projection=f'X{width}cl/{height}c')
    fig.basemap(frame=['WSne', f'x{ticks}+ltime after the mainshock', 'ya0.1f0.05+lshear-modulus deficit'], **view)
    fig.plot(x=days, y=size * n, pen=f'1.5p,{INK}', **view)
    periods = ((None, None), (600.0, 7 * healing.DAY), (7 * healing.DAY, 30 * healing.DAY), (30 * healing.DAY, healing.YEAR),
               (healing.YEAR, 4 * healing.YEAR))
    for (when, _), value, (first, last) in zip(healing.OBSERVED, lack, periods):
        if first:
            fig.plot(x=[first / healing.DAY, last / healing.DAY], y=[value, value], pen=f'0.8p,{ACCENT}', **view)
        fig.plot(x=[when / healing.DAY], y=[value], style='c0.2c', fill=ACCENT, pen='0.5p,white', **view)
    heading(fig, '(a) Shear modulus of the top 11 m')

    c.move(6.85, bottom)
    view = dict(region=[*span, -1.6, 0.1], projection=f'X{width}cl/{height}c')
    fig.basemap(frame=['WSne', f'x{ticks}+ltime after the mainshock', 'ya0.5f0.1+lcoda dv/v (%)'], **view)
    fig.plot(x=span, y=[0, 0], pen=f'0.5p,{GREY}', **view)
    for name, _, colour, _ in kinds:
        fig.plot(x=days, y=start[name][0] * n * 100, pen=f'1.5p,{colour}', **view)
    fig.text(x=20 / 1440, y=-0.43, text='wavelength-scale', font=f'7p,{FONT},{INK}', justify='ML', **view)
    fig.text(x=2900.0, y=-0.9, text='microcracks', font=f'7p,{FONT},{INK}', justify='MR', **view)
    heading(fig, '(b) Velocity change')

    c.move(12.3, bottom)
    view = dict(region=[*span, 1e-5, 1.5], projection=f'X{width}cl/{height}cl')
    fig.basemap(frame=['WSne', f'x{ticks}+ltime after the mainshock', 'ya1p+lloss of correlation'], **view)
    for name, power, colour, _ in kinds:
        fig.plot(x=days, y=1 - (1 - start[name][1]) ** (n ** power), pen=f'1.5p,{colour}', **view)
    fig.text(x=20 / 1440, y=0.1, text='wavelength-scale', font=f'7p,{FONT},{INK}', justify='ML', **view)
    fig.text(x=1 / 24, y=8e-3, text='microcracks', font=f'7p,{FONT},{INK}', justify='ML', **view)
    heading(fig, '(c) Loss of correlation')

    c.key(1.25, 0.62, 'observed after the 2000 Western Tottori earthquake (bar: period of the measurement)', style='c0.2c', fill=ACCENT,
          length=0.3, size=7.5)
    c.key(1.25, 0.24, 'assumed relaxation, fitted', pen=f'1.5p,{INK}', length=0.6, size=7.5)
    for k, (_, _, colour, text) in enumerate(kinds):
        c.key(6.85 + 4.2 * k, 0.24, text, pen=f'1.5p,{colour}', length=0.6, size=7.5)
    save(c, 'healing')


# ---- クラックの大きさによる違い --------------------------------------------------------------------------------------

SIZE_ENDS = ((('base', 'open10'), 0.01, 'matrix', 'wave calculation: 10 % more microcracks'),
             (('base', 'add10'), 1.0, 'cracks', 'wave calculation: 50 new wavelength-scale cracks'))
SIZE_ZONES = ((0.0025, 0.02, 'microcracks'), (0.25, 2.0, 'wavelength-scale'))   # 波の計算で扱った，長さ ÷ S波の波長 の範囲（3 つの帯域を通じて）
SIZE_CHECK = (('base', 'addsmall'), 0.3, 'wave calculation: 556 new cracks of half-length 0.3')   # 見積もりを確かめた，その間の大きさ（size_check.csv）
CHECK_FILL = '#2f3b4a'
SIZE_MARK = {'low': 'c0.13c', 'middle': 's0.13c', 'high': 't0.16c'}             # 理論の印（白抜き）
SIZE_WAVE = {'low': 'c0.3c', 'middle': 's0.3c', 'high': 't0.36c'}                # 波の計算の印（塗り）．理論の印の下に見えるよう大きくする
ZONE = '#ecebe6'


def size_figure():
    """加えるクラックの大きさによる違い（size.py の理論の見積もり）．横軸は，加えるクラックの長さ ÷ S波の波長．
    (a) コーダの dv/v，(b) 経過時間 52 での相関の低下．線と白抜きの印が理論（印の形と線の濃さが帯域），塗った印が波の計算の値
    （青は微小亀裂が 1 割増える場合，橙は波長と同程度のクラックが 50 本現れる場合，濃い灰色は半長 0.3 のクラック 556 本が現れる場合）．
    灰色の帯は，微小亀裂と波長と同程度のクラックの長さの範囲．
    """
    import measure

    rows = read('size.csv')
    table = measure.read(measure.TABLE)
    check = measure.read(HERE / 'size_check.csv')
    points = [(table, pair, half, KINDS[kind][1]) for pair, half, kind, _ in SIZE_ENDS] + [(check, SIZE_CHECK[0], SIZE_CHECK[1], CHECK_FILL)]
    bands = ('low', 'middle', 'high')
    curve = {band: np.array([[float(r['half_length']), float(r['length_over_wavelength']), float(r['coda']) * 100, float(r['loss'])]
                             for r in rows if r['band'] == band]) for band in bands}
    c = Canvas(17.0, 8.3)
    fig = c.fig
    width, height, bottom, span = 6.5, 4.6, 3.05, [0.003, 3.0]
    ticks = sf.ticks((0.01, 0.1, 1), minor=(0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09,
                                            0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 2, 3))
    panels = ((1.5, 2, [-1.9, 0.1], 'ya0.5f0.1+lcoda dv/v (%)', '(a) Velocity change in the coda'),
              (9.9, 3, [0.0, 1.0], 'ya0.2f0.1+lloss of correlation', '(b) Loss of correlation at lapse time 52'))
    for left, column, limits, label, title in panels:
        c.move(left, bottom)
        view = dict(region=[*span, *limits], projection=f'X{width}cl/{height}c')
        for first, last, _ in SIZE_ZONES:
            fig.plot(x=[first, last, last, first], y=[limits[0], limits[0], limits[1], limits[1]], fill=ZONE, **view)
        if column == 2:
            fig.plot(x=span, y=[0, 0], pen=f'0.5p,{GREY}', **view)
            for first, last, text in SIZE_ZONES:
                fig.text(x=(first * last) ** 0.5, y=limits[0] + 0.14, text=text, font=f'7p,{FONT},{INK}', justify='MC', **view)
        for found, pair, half, fill in points:
            for band in bands:
                x = curve[band][np.isclose(curve[band][:, 0], half)][0, 1]
                dvv, loss = coda_and_loss(found, pair, band)
                fig.plot(x=[x], y=[dvv * 100 if column == 2 else loss], style=SIZE_WAVE[band], fill=fill, pen='0.5p,white',
                         no_clip=True, **view)
        for band in bands:
            fig.plot(x=curve[band][:, 1], y=curve[band][:, column], pen=f'1.1p,{BAND_SHADE[band]}', **view)
            fig.plot(x=curve[band][:, 1], y=curve[band][:, column], style=SIZE_MARK[band], fill='white', pen=f'0.8p,{BAND_SHADE[band]}',
                     no_clip=True, **view)
        fig.basemap(frame=['WSne', f'x{ticks}+lcrack length / S wavelength', label], **view)
        heading(fig, title)
    c.write(1.5, 1.78, 'Dry cracks of density 0.00995 (the same as 50 cracks of half-length 1) are added uniformly; only their length differs.', 7.5)
    for k, band in enumerate(bands):
        c.key(1.5 + 3.6 * k, 1.36, None, pen=f'1.1p,{BAND_SHADE[band]}', length=0.7)
        c.key(1.5 + 3.6 * k, 1.36, f'theory, {band} band', style=SIZE_MARK[band], fill='white', pen=f'0.8p,{BAND_SHADE[band]}', length=0.7, size=7.5)
    page = c.page()
    entries = [(KINDS[kind][1], text) for _, _, kind, text in SIZE_ENDS] + [(CHECK_FILL, SIZE_CHECK[2])]
    for (fill, text), (x, y) in zip(entries, ((1.5, 0.94), (8.5, 0.94), (1.5, 0.52))):
        for j, mark in enumerate(('c0.2c', 's0.2c', 't0.24c')):                      # 塗った印も，形は帯域
            fig.plot(x=[x + 0.12 + 0.3 * j], y=[y], style=mark, fill=fill, pen='0.5p,white', **page)
        c.write(x + 1.0, y, text, 7.5)
    c.key(10.4, 0.52, 'length ranges of the two crack classes', band=ZONE, length=0.7, size=7.5)
    save(c, 'size')


# ---- レイリー波への換算と，クラックの向き ----------------------------------------------------------------------------

def rayleigh_figure():
    """レイリー波への換算（rayleigh.py の理論）．(a) 一様な半無限体でのレイリー波の位相速度の，S波速度と P波速度への深さ方向の感度．
    (b) 地表からある深さまでの層が一様に変わったときの，レイリー波の速度変化 ÷ 層の速度変化．
    (c) 円盤状のクラック（3 次元，まばらで波長より十分短い極限）の密度が 0.01 増えたときの，水平に進む P波，SV波，SH波の速度変化．
    """
    from scipy.integrate import cumulative_trapezoid

    import rayleigh as ray

    z, to_p, to_s, _ = ray.depth_kernels(3 ** 0.5, 1.0, deepest=12.0, count=48001)
    run_p, run_s = cumulative_trapezoid(to_p, z, initial=0), cumulative_trapezoid(to_s, z, initial=0)
    near = np.flatnonzero(z <= 1.5)[::20]                         # 線が荒れないように，描く点を間引く
    c = Canvas(17.0, 8.3)
    fig = c.fig
    height, bottom = 4.9, 2.6

    c.move(1.25, bottom)
    view = dict(region=[0.0, 1.8, 0.0, 1.5], projection=f'X3.3c/-{height}c')
    fig.plot(x=to_p[near], y=z[near], pen=f'1.2p,{INK},4_2', **view)
    fig.plot(x=to_s[near], y=z[near], pen=f'1.5p,{INK}', **view)
    fig.text(x=1.2, y=0.52, text='S speed', font=f'7p,{FONT},{INK}', justify='ML', **view)
    fig.text(x=0.24, y=0.25, text='P speed', font=f'7p,{FONT},{INK}', justify='ML', **view)
    fig.basemap(frame=['WSne', 'xa0.5f0.1+lsensitivity (per wavelength)', 'ya0.5f0.1+ldepth / Rayleigh wavelength'], **view)
    heading(fig, '(a) Depth sensitivity')

    c.move(6.35, bottom)
    view = dict(region=[0.0, 1.5, 0.0, 1.05], projection=f'X3.7c/{height}c')
    fig.plot(x=[0, 1.5], y=[1, 1], pen=f'0.5p,{GREY}', **view)
    fig.plot(x=z[near], y=run_p[near], pen=f'1.2p,{INK},4_2', **view)
    fig.plot(x=z[near], y=run_s[near], pen=f'1.2p,{INK}', **view)
    fig.plot(x=z[near], y=(run_p + run_s)[near], pen=f'2p,{INK}', **view)
    for x, y, text, justify in ((0.5, 0.82, 'both', 'MR'), (0.82, 0.62, 'S only', 'ML'), (0.75, 0.2, 'P only', 'ML')):
        fig.text(x=x, y=y, text=text, font=f'7p,{FONT},{INK}', justify=justify, **view)
    fig.basemap(frame=['WSne', 'xa0.5f0.1+lthickness of the layer / wavelength', 'ya0.2f0.1+lRayleigh change / layer change'], **view)
    heading(fig, '(b) A surface layer changes')

    left, width = 12.75, 3.85
    groups = ('random', 'horizontal', 'vertical')
    waves = list(ray.WAVES.values())[:3]
    step = height / 9
    c.move(left, bottom)
    view = dict(region=[-2.0, 0.2, 0.0, 9.0], projection=f'X{width}c/{height}c')
    fig.plot(x=[0, 0], y=[0, 9], pen=f'0.6p,{INK}', **view)
    for row in (3, 6):
        fig.plot(x=[-2.0, 0.2], y=[row, row], pen=f'0.5p,{sf.GRID}', **view)
    marks = (('dry', 1 - ray.NU / 2, 'c0.2c', 0.16), ('liquid', 0.0, 'd0.24c', -0.16))
    for g, (normals, weights) in enumerate(ray.ORIENTATIONS.values()):
        for name, opening, mark, shift in marks:
            compliance = ray.crack_compliance(normals, weights, opening)
            for w, vectors in enumerate(waves):
                fig.plot(x=[ray.speed_change(compliance, *vectors)], y=[8.5 - 3 * g - w + shift], style=mark, fill=sf.COLOUR[name],
                         pen='0.5p,white', **view)
    fig.basemap(frame=['wSne', 'xa0.5f0.1+lspeed change (%)'], **view)
    heading(fig, '(c) Crack orientation')
    for g, group in enumerate(groups):
        for w, wave in enumerate(('P', 'SV', 'SH')):
            c.write(left - 0.15, bottom + (8.5 - 3 * g - w) * step, wave, 7.5, 'MR')
        c.write(left - 0.75, bottom + (7.5 - 3 * g) * step + (0.14 if g == 2 else 0.0), group, 7.5, 'MR')
    c.write(left - 0.75, bottom + 1.5 * step - 0.16, '(random strike)', 6.5, 'MR')

    c.key(1.25, 1.02, 'S speed', pen=f'1.5p,{INK}', length=0.6, size=7.5)
    c.key(3.2, 1.02, 'P speed', pen=f'1.2p,{INK},4_2', length=0.6, size=7.5)
    c.key(5.15, 1.02, 'both, by the same fraction', pen=f'2p,{INK}', length=0.6, size=7.5)
    c.key(10.4, 1.02, 'dry cracks', style='c0.2c', fill=sf.COLOUR['dry'], pen='0.5p,white', length=0.3, size=7.5)
    c.key(12.6, 1.02, 'liquid-filled cracks (no opening)', style='d0.24c', fill=sf.COLOUR['liquid'], pen='0.5p,white', length=0.3, size=7.5)
    c.write(1.25, 0.58, '(a), (b): uniform half-space, Poisson ratio 0.25; depth and thickness in Rayleigh wavelengths.', 7.5)
    c.write(1.25, 0.22, '(c): disc cracks in 3-D, dilute and far shorter than the wavelength; crack density raised by 0.01; '
            'waves travelling horizontally.', 7.5)
    save(c, 'rayleigh')


# ---- 考え方 -----------------------------------------------------------------------------------------------------------

def concept_figure():
    """文献で挙げられているメカニズムと，クラックのモデルでの表し方．上段 (a)–(c) が文献の変化，下段 (d)–(f) がモデルで変えるもの．

    模式図で，縮尺は合っていない（微小亀裂は波長と同程度のクラックの 100 分の 1 の長さ）．暖色は開く，現れる側，青は閉じる側．
    """
    rng = np.random.default_rng(11)
    c = Canvas(17.0, 12.7)
    fig = c.fig
    dark, faint, becomes = '#2f3b4a', '#a9a7a0', '@~\\256@~'
    opens, closes = SLOW[5], FAST[5]
    columns, width = (0.4, 6.0, 11.6), 5.0

    def scatter(count, low, high, apart, keep=None):
        """長方形の中に，互いに apart 以上離れた点を count 個選ぶ．keep は場所の条件（True の場所だけ使う）．"""
        found = []
        for _ in range(40000):
            if len(found) == count:
                break
            spot = rng.uniform(low, high)
            if (keep is None or keep(spot)) and all(np.hypot(*(spot - other)) > apart for other in found):
                found.append(spot)
        return np.array(found)

    def sticks(spots, half, pen, tilt=None):
        tilt = rng.uniform(0, np.pi, len(spots)) if tilt is None else tilt
        reach = half * np.column_stack([np.cos(tilt), np.sin(tilt)])
        blank = np.full(len(spots), np.nan)
        fig.plot(x=np.column_stack([spots[:, 0] - reach[:, 0], spots[:, 0] + reach[:, 0], blank]).ravel(),
                 y=np.column_stack([spots[:, 1] - reach[:, 1], spots[:, 1] + reach[:, 1], blank]).ravel(), pen=pen, **c.page())

    def box(x0, y0, x1, y1, fill=PAPER_FILL, pen=f'0.5p,{GREY}'):
        fig.plot(x=[x0, x1, x1, x0, x0], y=[y0, y0, y1, y1, y0], fill=fill, pen=pen, **c.page())

    def arrow(x0, y0, x1, y1):
        fig.plot(data=np.array([[x0, y0, x1, y1]]), style='v0.2c+s+e+h0.3', pen=f'1p,{INK}', fill=INK, **c.page())

    def notes(x, y, texts, justify='ML'):
        for k, text in enumerate(texts):
            c.write(x, y - 0.34 * k, text, 7.5, justify)

    def label(x, y, text, size=7.5):
        """箱の中の文字．下にあるクラックを隠す．"""
        c.write(x, y, text, size, fill=PAPER_FILL)

    def away(spots, apart):
        return lambda spot: np.all(np.hypot(*(spots - spot).T) > apart)

    # 上段：文献で挙げられている変化
    base, top = 8.53, 11.63
    c.write(0.4, 12.38, 'Mechanisms proposed in the literature', 9, bold=True)
    shallow = lambda spot: rng.uniform() < ((spot[1] - base) / (top - base)) ** 1.5          # 浅いほど多い
    # (a) 強震動：浅部に亀裂ができる，開く
    x0 = columns[0]
    c.write(x0, top + 0.27, '(a) Strong ground motion', 8.5)
    old = scatter(16, [x0 + 0.2, base + 0.55], [x0 + 2.2, top - 0.2], 0.3, shallow)
    tilt = rng.uniform(0, np.pi, len(old))
    for k, left in enumerate((x0, x0 + 2.6)):
        box(left, base, left + 2.4, top)
        fig.plot(x=[left, left + 2.4], y=[top, top], pen=f'1.4p,{INK}', **c.page())
        sticks(old + [left - x0, 0.0], 0.14, f'0.9p,{dark}', tilt)
        if k:
            spots = old + [left - x0, 0.0]
            sticks(scatter(13, [left + 0.2, base + 0.55], [left + 2.2, top - 0.2], 0.2, lambda spot: shallow(spot) and away(spots, 0.24)(spot)),
                   0.14, f'1.4p,{opens}')
        label(left + 0.1, base + 0.2, ('before', 'after shaking')[k])
    notes(x0, 8.18, ('cracks appear and open: slower,', 'mostly near the surface; recovers', 'with the logarithm of time'))
    # (b) 静的な応力，ひずみ：圧縮で閉じ，伸張で開く．矢印は 4 方向（平均の圧縮，伸張）
    x0 = columns[1]
    c.write(x0, top + 0.27, '(b) Static stress or strain', 8.5)
    low, high, reach, gap = base + 0.5, top - 0.5, 0.42, 0.06
    seeds = scatter(12, [x0 + 0.63, low + 0.18], [x0 + 1.77, high - 0.18], 0.3)
    tilt = rng.uniform(0, np.pi, len(seeds))
    for k, left in enumerate((x0 + 0.45, x0 + 3.05)):
        right, middle, level = left + 1.5, left + 0.75, (low + high) / 2
        box(left, low, right, high, pen=f'0.8p,{INK}')
        spots = seeds + [left - x0 - 0.45, 0.0]
        ends = ((middle, high + gap, middle, high + reach), (middle, low - gap, middle, low - reach),
                (left - gap, level, left - reach, level), (right + gap, level, right + reach, level))
        if k == 0:                                            # 圧縮：一部が閉じる
            sticks(spots[5:], 0.12, f'0.9p,{dark}', tilt[5:])
            sticks(spots[:5], 0.12, f'1.4p,{closes}', tilt[:5])
            for xa, ya, xb, yb in ends:
                arrow(xb, yb, xa, ya)
        else:                                                 # 伸張：閉じていた亀裂が開く
            sticks(spots, 0.12, f'0.9p,{dark}', tilt)
            sticks(scatter(5, [left + 0.18, low + 0.18], [right - 0.18, high - 0.18], 0.26, away(spots, 0.26)), 0.12, f'1.4p,{opens}')
            for xa, ya, xb, yb in ends:
                arrow(xa, ya, xb, yb)
        notes(middle, 8.18, (('compression:', 'extension:')[k], ('cracks close,', 'cracks open,')[k], ('faster', 'slower')[k]), 'MC')
    # (c) 圧力源：体積ひずみは円錐の内側が伸張，地表の外側が圧縮
    x0 = columns[2]
    c.write(x0, top + 0.27, '(c) Volcanic pressure source', 8.5)
    centre, depth = x0 + 2.5, 0.85
    turn = 2 ** 0.5 * depth                                             # 地表で体積ひずみの符号が変わる距離
    drop = 2.5 / 2 ** 0.5 - depth                                       # 境界が箱の横の辺に届く深さ
    box(x0, base, x0 + width, top, SLOW[1], None)
    for side in (-1, 1):
        fig.plot(x=[centre + side * turn, centre + side * 2.5, centre + side * 2.5], y=[top, top, top - drop], fill=FAST[2], **c.page())
        fig.plot(x=[centre + side * turn, centre + side * 2.5], y=[top, top - drop], pen=f'0.8p,{INK}', **c.page())
    box(x0, base, x0 + width, top, None)
    fig.plot(x=[x0, x0 + width], y=[top, top], pen=f'1.4p,{INK}', **c.page())
    inside = lambda spot: (abs(spot[0] - centre) < 2 ** 0.5 * (top - spot[1] + depth) - 0.25
                           and np.hypot(spot[0] - centre, spot[1] - (top - depth)) > 0.35
                           and not (0 < spot[0] - centre < 1.45 and abs(spot[1] - (top - depth)) < 0.3))
    sticks(scatter(16, [x0 + 0.2, base + 0.75], [x0 + width - 0.2, top - 0.15], 0.36,
                   lambda spot: inside(spot) and rng.uniform() < ((spot[1] - base) / (top - base)) ** 2), 0.13, f'1.4p,{opens}')
    for side in (-1, 1):
        sticks(np.array([[centre + side * 2.0, top - 0.2], [centre + side * 2.3, top - 0.5]]), 0.11, f'1.4p,{closes}')
    fig.plot(x=[centre], y=[top - depth], style='a0.4c', fill=INK, pen='0.4p,white', **c.page())
    c.write(centre + 0.28, top - depth - 0.05, 'source', 7.5)
    c.write(centre, base + 0.45, 'extension: cracks open, slower', 7.5, 'MC')
    notes(x0, 8.18, ('weak compression at the surface', 'beyond @~\\326@~2 @~\\264@~ depth; every sign', 'reverses when the source deflates'))

    # 下段：クラックのモデルで変えるもの
    base, top = 2.6, 5.7
    c.write(0.4, 6.92, 'How the crack model represents them', 9, bold=True)
    c.write(0.4, 6.5, f'(a), (b), (c) {becomes} (d) or (e), by the size of the cracks that change;    a change of the gas held in cracks {becomes} (f)', 8)
    large = scatter(6, [0.75, base + 0.45], [2.45, top - 0.35], 0.62)
    large_tilt = rng.uniform(0, np.pi, len(large))
    small = scatter(150, [0.46, base + 0.06], [2.74, top - 0.06], 0.1)
    small_tilt = rng.uniform(0, np.pi, len(small))
    # (d) 微小亀裂の開閉：母岩の速度が変わる
    x0 = columns[0]
    c.write(x0, top + 0.27, '(d) Microcracks open or close', 8.5)
    for k, left in enumerate((x0, x0 + 2.6)):
        box(left, base, left + 2.4, top)
        sticks(small + [left - 0.4, 0.0], 0.03, f'0.45p,{faint}', small_tilt)
        if k:
            sticks(scatter(15, [left + 0.06, base + 0.06], [left + 2.34, top - 0.06], 0.3), 0.03, f'0.9p,{opens}')
        sticks(large + [left - 0.4, 0.0], 0.19, f'1.1p,{dark}', large_tilt)
        label(left + 0.1, base + 0.2, ('before', 'after: 10 % more')[k])
    notes(x0, 2.25, ('far shorter than the wavelength: not', 'solved, they lower the matrix speeds;',
                     f'density 0.10 {becomes} 0.09, 0.102 or 0.11'))
    # (e) 波長と同程度のクラックの出現と閉鎖：散乱体が変わる
    x0 = columns[1]
    c.write(x0, top + 0.27, '(e) Wavelength-scale cracks', 8.5)
    for k, left in enumerate((x0, x0 + 2.6)):
        box(left, base, left + 2.4, top)
        sticks(small + [left - 0.4, 0.0], 0.03, f'0.45p,{faint}', small_tilt)
        spots = large + [left - 0.4, 0.0]
        sticks(spots, 0.19, f'1.1p,{dark}', large_tilt)
        if k:
            sticks(scatter(3, [left + 0.3, base + 0.5], [left + 2.1, top - 0.3], 0.5, away(spots, 0.5)), 0.19, f'1.5p,{opens}')
        label(left + 0.1, base + 0.2, ('before', 'after: new cracks')[k])
    wave = 2 * np.pi / 2.2 * 0.19                                       # 中の帯域の中心（S波の波数 × 半長 = 2.2）の波長を，図の縮尺で
    fig.plot(x=[x0 + 0.12, x0 + 0.12 + wave], y=[top - 0.2, top - 0.2], pen=f'1.2p,{INK}', **c.page())
    label(x0 + 0.2 + wave, top - 0.2, 'S wavelength', 7)
    notes(x0, 2.25, ('about a wavelength long: solved one', f'by one; 500 {becomes} 550 or 510 (appear),',
                     f'{becomes} 450 (close), or 50 new in one patch'))
    # (f) 亀裂の中のガスが柔らかくなる（ばねが弱まる）．厚さが 25 % 増すことに当たる
    x0 = columns[2]
    c.write(x0, top + 0.27, '(f) Softer gas in the cracks', 8.5)
    box(x0, base, x0 + width, top)
    for y, thick, text in ((top - 1.05, 0.22, 'before: spring C = 1'), (base + 0.95, 0.275, 'after: C = 0.8')):
        fig.plot(data=np.array([[x0 + 2.5, y, 0.0, 3.0, thick]]), style='e', fill='#d6f2ec', pen=f'0.9p,{dark}', **c.page())
        c.write(x0 + 2.5, y + 0.5, text, 7.5, 'MC')
    c.write(x0 + 2.5, base + 0.3, 'the gas resists opening like a spring', 7.5, 'MC')
    notes(x0, 2.25, ('all 500 cracks hold gas, a spring', 'against opening; it weakens by 20 %', '(crack 25 % thicker, or softer gas)'))

    c.key(0.4, 0.72, 'cracks that stay', pen=f'1.1p,{dark}', length=0.6, size=7.5)
    c.key(3.5, 0.72, 'cracks that appear or open: slower', pen=f'1.5p,{opens}', length=0.6, size=7.5)
    c.key(9.0, 0.72, 'cracks that close: faster', pen=f'1.5p,{closes}', length=0.6, size=7.5)
    c.key(13.2, 0.72, 'microcracks (matrix)', pen=f'0.6p,{faint},1.5_1.5:0', length=0.6, size=7.5)
    c.write(0.4, 0.3, 'Sketches, not to scale: the microcracks of the calculation are a hundredth of the length of the wavelength-scale cracks.', 7.5)
    save(c, 'concept')


# ---- 条件ごとの概念図と，追加した計算の図 -----------------------------------------------------------------------------

DARK, FAINT = '#2f3b4a', '#a9a7a0'            # 模式図の，変わらないクラックと微小亀裂の色（concept と同じ）


def segment_distance(one, many):
    """線分 one = (x, y, 角度, 半長) と，線分の並び many（同じ 4 つの配列）との最短距離．交われば 0．"""
    def ends(x, y, angle, half):
        reach = np.array([np.cos(angle), np.sin(angle)]) * half
        centre = np.array([x, y])
        return centre - reach, centre + reach

    def point_to(p, a, b):
        """点 p（2, n）から線分 a–b（2, n）への距離．"""
        ab = b - a
        t = np.clip(((p - a) * ab).sum(0) / np.maximum((ab * ab).sum(0), 1e-30), 0.0, 1.0)
        return np.hypot(*(p - a - t * ab))

    cross = lambda u, v: u[0] * v[1] - u[1] * v[0]
    many = tuple(np.atleast_1d(np.asarray(v, float)) for v in many)
    a0, a1 = (np.repeat(v[:, None], len(many[0]), 1) for v in ends(*one))
    b0, b1 = ends(*many)
    d1, d2 = cross(a1 - a0, b0 - a0), cross(a1 - a0, b1 - a0)
    d3, d4 = cross(b1 - b0, a0 - b0), cross(b1 - b0, a1 - b0)
    meet = (d1 * d2 < 0) & (d3 * d4 < 0)
    apart = np.minimum.reduce([point_to(a0, b0, b1), point_to(a1, b0, b1), point_to(b0, a0, a1), point_to(b1, a0, a1)])
    return np.where(meet, 0.0, apart)


class Sketch:
    """模式図の部品．位置は紙の左下からの cm．"""

    def __init__(self, c, seed):
        self.c, self.fig, self.rng = c, c.fig, np.random.default_rng(seed)

    def scatter(self, count, low, high, apart, keep=None):
        """長方形の中に，互いに apart 以上離れた点を count 個選ぶ．keep は場所の条件（True の場所だけ使う）．"""
        found = []
        for _ in range(40000):
            if len(found) == count:
                break
            spot = self.rng.uniform(low, high)
            if (keep is None or keep(spot)) and all(np.hypot(*(spot - other)) > apart for other in found):
                found.append(spot)
        return np.array(found).reshape(-1, 2)

    def sticks(self, spots, half, pen, tilt=None):
        if not len(spots):
            return
        tilt = self.rng.uniform(0, np.pi, len(spots)) if tilt is None else np.broadcast_to(tilt, len(spots))
        reach = half * np.column_stack([np.cos(tilt), np.sin(tilt)])
        blank = np.full(len(spots), np.nan)
        self.fig.plot(x=np.column_stack([spots[:, 0] - reach[:, 0], spots[:, 0] + reach[:, 0], blank]).ravel(),
                      y=np.column_stack([spots[:, 1] - reach[:, 1], spots[:, 1] + reach[:, 1], blank]).ravel(), pen=pen, **self.c.page())

    def place(self, count, half, low, high, others=(), gap=0.02, keep=None):
        """長方形の中に，互いにも others とも交わらない（すき間 gap 以上の）線分を count 本置く．(x, y, 角度, 半長) の配列を返す．

        others は同じ形の配列の並び．keep は中心の場所の条件．線分は長方形からはみ出さない．
        """
        seen = [np.column_stack(o) for o in others if len(o[0])]
        seen = np.concatenate(seen) if seen else np.zeros((0, 4))
        found = np.zeros((0, 4))
        for _ in range(200000):
            if len(found) == count:
                break
            x, y = self.rng.uniform(np.add(low, half), np.subtract(high, half))
            angle = self.rng.uniform(0, np.pi)
            if keep is not None and not keep(np.array([x, y])):
                continue
            rest = np.concatenate([seen, found])
            if len(rest) and segment_distance((x, y, angle, half), rest.T).min() < gap:
                continue
            found = np.vstack([found, [x, y, angle, half]])
        if len(found) < count:
            raise RuntimeError(f'置けたのは {len(found)} / {count} 本')
        return tuple(found.T)

    def draw(self, sticks, pen, shift=(0.0, 0.0), pick=None):
        """place の返す線分を描く．pick は描く番号．"""
        x, y, angle, half = (np.asarray(v)[pick] if pick is not None else np.asarray(v) for v in sticks)
        if len(x):
            xs, ys = segments(x + shift[0], y + shift[1], angle, half)
            self.fig.plot(x=xs, y=ys, pen=pen, **self.c.page())

    def box(self, x0, y0, x1, y1, fill=PAPER_FILL, pen=f'0.5p,{GREY}'):
        self.fig.plot(x=[x0, x1, x1, x0, x0], y=[y0, y0, y1, y1, y0], fill=fill, pen=pen, **self.c.page())

    def circle(self, x, y, radius, fill=None, pen=f'0.6p,{INK}'):
        turn = np.linspace(0, 2 * np.pi, 121)
        self.fig.plot(x=x + radius * np.cos(turn), y=y + radius * np.sin(turn), fill=fill, pen=pen, **self.c.page())

    def line(self, xs, ys, pen):
        self.fig.plot(x=xs, y=ys, pen=pen, **self.c.page())

    def arrow(self, x0, y0, x1, y1, pen=f'1p,{INK}', both=False):
        self.fig.plot(data=np.array([[x0, y0, x1, y1]]), style='v0.18c+s+e+h0.3' + ('+b' if both else ''), pen=pen, fill=INK, **self.c.page())

    def mark(self, x, y, style, fill=INK, pen='0.4p,white'):
        self.fig.plot(x=np.atleast_1d(x), y=np.atleast_1d(y), style=style, fill=fill, pen=pen, **self.c.page())

    def notes(self, x, y, texts, justify='ML', size=7.5):
        for k, text in enumerate(texts):
            self.c.write(x, y - 0.34 * k, text, size, justify)

    def label(self, x, y, text, size=7.5, justify='ML', fill=PAPER_FILL):
        """箱の中の文字．下にあるクラックを隠す．"""
        self.c.write(x, y, text, size, justify, fill=fill)


LIQUID_FILL, GAS_FILL = '#c3cfe6', '#bfe9df'      # 模式図での，クラックの中の液体とガス


def lens(k, x, y, length, thick, fill='white', pen=f'0.9p,{DARK}', tilt=0.0):
    """クラックを薄いレンズ（楕円）で描く．(x, y) は中心，length は長さ，thick は厚さ．"""
    k.fig.plot(data=np.array([[x, y, tilt, length, thick]]), style='e', fill=fill, pen=pen, **k.c.page())


def spring(k, x, y0, y1, width=0.09, turns=4, pen=f'0.7p,{INK}'):
    """縦のばね（ジグザグ）．"""
    ys = np.linspace(y0, y1, 2 * turns + 1)
    xs = x + width * np.array([0] + [(-1) ** j for j in range(2 * turns - 1)] + [0])
    k.line(xs, ys, pen)


def need_concept_figure():
    """クラックの密度と速度の計算（理論）の条件．(a) クラックのない岩石に，密度 ε のクラックが現れる．(b) 2 次元の線状のクラックと
    3 次元の円盤状のクラック．(c) クラックの中身の 3 通りと，面の動き方．模式図．
    """
    c = Canvas(17.0, 7.3)
    fig = c.fig
    k = Sketch(c, 31)
    c.write(0.4, 6.95, 'Cracks appear in rock without cracks: the mean-wave theory gives the speeds for each crack density', 9, bold=True)

    # (a) 前と後
    y0, y1 = 2.45, 5.55
    c.write(0.4, y1 + 0.52, '(a) What is compared', 8.5)
    for j, (x0, text) in enumerate(((0.4, 'before: no cracks'), (3.55, 'after: crack density @~e@~'))):
        k.box(x0, y0, x0 + 2.6, y1)
        c.write(x0, y1 + 0.18, text, 7.5)
        if j:
            sticks = k.place(22, 0.2, [x0 + 0.05, y0 + 0.05], [x0 + 2.55, y1 - 0.05], gap=0.05)
            k.draw(sticks, f'1.3p,{SLOW[5]}')
    k.arrow(3.08, (y0 + y1) / 2, 3.47, (y0 + y1) / 2)
    k.notes(0.4, y0 - 0.3, ('speeds without cracks: P @~\\326@~3, S 1', 'cracks: random directions, far shorter',
                            'than the wavelength; slower for any filling'))

    # (b) 2 次元と 3 次元
    x0 = 6.95
    c.write(x0, y1 + 0.52, '(b) Shape of a crack', 8.5)
    c.write(x0, y1 + 0.18, '2-D: line crack', 7.5)
    k.line([x0 + 0.3, x0 + 2.3], [y1 - 0.55, y1 - 0.55], f'1.6p,{DARK}')
    k.arrow(x0 + 0.3, y1 - 0.85, x0 + 2.3, y1 - 0.85, pen=f'0.6p,{INK}', both=True)
    c.write(x0 + 1.3, y1 - 1.1, 'length 2a', 7.5, 'MC')
    c.write(x0, y1 - 1.5, '@~e@~ = N a@+2@+ / area', 7.5)
    c.write(x0, 3.42, '3-D: disc crack', 7.5)
    lens(k, x0 + 1.3, 2.72, 2.0, 0.7, fill='#e3e2dd')
    k.arrow(x0 + 1.3, 2.72, x0 + 2.3, 2.72, pen=f'0.6p,{INK}')
    c.write(x0 + 1.75, 2.92, 'a', 7.5, 'MC')
    c.write(x0, 2.02, '@~e@~ = N a@+3@+ / volume', 7.5)
    k.notes(x0, 1.56, ('N: number of cracks;', 'both are calculated'))

    # (c) 中身の 3 通り
    x0 = 10.55
    c.write(x0, y1 + 0.52, '(c) Filling, and how the faces can move', 8.5)
    rows = (('dry', 'white', ('faces open freely', 'and slip freely'), True, False),
            ('gas (C = 1)', GAS_FILL, ('opening is resisted like a', 'spring; slip is free'), True, True),
            ('liquid', LIQUID_FILL, ('no opening;', 'slip is free'), False, False))
    for j, (name, fill, lines, opens, sprung) in enumerate(rows):
        y = y1 - 0.45 - 1.25 * j
        cx = x0 + 1.25
        lens(k, cx, y, 2.2, 0.34, fill=fill)
        if opens:                                               # 開く向きの矢印
            k.arrow(cx - 0.45, y + 0.2, cx - 0.45, y + 0.52, pen=f'0.8p,{INK}')
            k.arrow(cx - 0.45, y - 0.2, cx - 0.45, y - 0.52, pen=f'0.8p,{INK}')
        else:                                                   # 開かない：押さえる印
            k.line([cx - 0.62, cx - 0.28], [y + 0.3, y + 0.3], f'1.2p,{INK}')
            k.line([cx - 0.62, cx - 0.28], [y - 0.3, y - 0.3], f'1.2p,{INK}')
        if sprung:
            spring(k, cx - 0.1, y - 0.15, y + 0.15)
        k.arrow(cx + 0.25, y + 0.3, cx + 0.8, y + 0.3, pen=f'0.8p,{INK}')      # すべり：上の面と下の面が逆向き
        k.arrow(cx + 0.8, y - 0.3, cx + 0.25, y - 0.3, pen=f'0.8p,{INK}')
        c.write(x0 + 2.6, y + 0.36, name, 7.5, bold=True)
        k.notes(x0 + 2.6, y + 0.02, lines, size=7)
    c.write(x0, 1.56, 'vertical arrows: opening.  horizontal arrows: slip.', 7.5)
    c.write(0.4, 0.3, 'Sketches.  The theory is given for both shapes; the wave calculations of this note are 2-D (line cracks).', 7.5)
    save(c, 'need_concept')


def closure_concept_figure():
    """応力による開閉の計算（理論）の条件．(a) 薄いクラックほど小さい応力で閉じる．(b) 開いているクラックの密度が応力とともに減る
    という仮定．(c) 応力が向きによって違う場合（2 次元）．模式図（(b) の曲線は仮定した式そのもの）．
    """
    c = Canvas(17.0, 7.9)
    fig = c.fig
    k = Sketch(c, 37)
    c.write(0.4, 7.55, 'Cracks close under compression: thin cracks first, so the open-crack density falls with stress', 9, bold=True)
    top, low, note = 6.0, 3.3, 2.05

    # (a) 縦横比と閉じる応力
    c.write(0.4, 6.95, '(a) Thin cracks close first', 8.5)
    thick = (0.07, 0.2, 0.42)
    for j, text in enumerate(('low stress', 'higher', 'higher still')):
        x0 = 0.4 + 1.85 * j
        k.box(x0, low, x0 + 1.65, top)
        c.write(x0 + 0.08, top - 0.2, text, 7)
        for i, t in enumerate(thick):
            y = top - 0.72 - 0.72 * i
            if i < j:
                k.line([x0 + 0.22, x0 + 1.43], [y, y], f'1.5p,{FAST[5]}')
            else:
                lens(k, x0 + 0.825, y, 1.2, t)
        reach = 0.3 + 0.12 * j                                    # 圧縮の矢印（上下から）．応力が大きいほど長い
        k.arrow(x0 + 0.825, top + 0.08 + reach, x0 + 0.825, top + 0.08)
        k.arrow(x0 + 0.825, low - 0.08 - reach, x0 + 0.825, low - 0.08)
    k.notes(0.4, note, ('aspect ratio @~a@~ = thickness / length.', f'closure stress: @~a m@~ / (1 {MINUS} @~n@~) in 2-D,',
                        f'@~p a m@~ / (2 (1 {MINUS} @~n@~)) in 3-D', '(@~m@~: rigidity, @~n@~: Poisson ratio).  Blue: closed.'))

    # (b) 開いているクラックの密度と応力
    x0, w, h = 7.2, 3.6, 2.7
    c.write(x0 - 0.9, 6.95, '(b) Assumed closure law', 8.5)
    c.move(x0, low)
    view = dict(region=[0, 3, 0, 1.05], projection=f'X{w}c/{h}c')
    fig.basemap(frame=['WSne', 'xa1f0.5+lcompressive stress / stress scale', 'ya0.5f0.1+lopen-crack density'], **view)
    x = np.linspace(0, 3, 121)
    fig.plot(x=x, y=np.exp(-x), pen=f'1.5p,{INK}', **view)
    xa, xb = 0.7, 1.1
    fig.plot(x=[xa, xb, xb], y=[np.exp(-xa), np.exp(-xa), np.exp(-xb)], pen=f'0.8p,{FAST[5]}', **view)
    fig.plot(x=[xa, xb], y=[np.exp(-xa), np.exp(-xb)], style='c0.14c', fill=FAST[5], pen='0.4p,white', **view)
    fig.text(x=1.25, y=0.5, text='higher stress:', font=f'7p,{FONT},{INK}', justify='ML', **view)
    fig.text(x=1.25, y=0.38, text='fewer open cracks', font=f'7p,{FONT},{INK}', justify='ML', **view)
    fig.text(x=2.9, y=0.92, text=f'exp({MINUS}stress / scale)', font=f'7.5p,{FONT},{INK}', justify='MR', **view)
    c.page()
    k.notes(x0 - 0.9, 1.71, ('density, as a fraction of its value at no stress.', 'speed change per stress =',
                             '|d ln v / d(density)| @~\\264@~ density / scale'))

    # (c) 向きによって違う応力
    x0 = 12.0
    c.write(x0, 6.95, '(c) Stress differing by direction (2-D)', 8.5)
    side = 2.3
    bx0, by0 = x0 + 0.75, low + 0.2
    k.box(bx0, by0, bx0 + side, by0 + side, pen=f'0.8p,{INK}')
    spots = k.scatter(16, [bx0 + 0.22, by0 + 0.22], [bx0 + side - 0.22, by0 + side - 0.22], 0.4)
    tilt = k.rng.uniform(0, np.pi, len(spots))
    flat = np.abs(np.cos(tilt)) > np.cos(np.radians(32))          # 面が水平に近い（法線が強い圧縮の向き）
    k.sticks(spots[~flat], 0.16, f'0.9p,{DARK}', tilt[~flat])
    k.sticks(spots[flat], 0.16, f'1.5p,{FAST[5]}', tilt[flat])
    mx, my = bx0 + side / 2, by0 + side / 2
    k.arrow(mx, by0 + side + 0.6, mx, by0 + side + 0.06, pen=f'1.4p,{INK}')
    k.arrow(mx, by0 - 0.6, mx, by0 - 0.06, pen=f'1.4p,{INK}')
    k.arrow(bx0 - 0.36, my, bx0 - 0.06, my, pen=f'0.8p,{INK}')
    k.arrow(bx0 + side + 0.36, my, bx0 + side + 0.06, my, pen=f'0.8p,{INK}')
    c.write(mx + 0.12, by0 + side + 0.36, 'strong: p + q', 7, 'ML')
    c.write(bx0 + side + 0.42, my, f'weak: p {MINUS} q', 7, 'ML')
    k.notes(x0, note, ('cracks facing the strong compression', 'close most (blue); the speed then depends',
                       'on the direction of travel: P is fastest', 'along the strong compression'))
    c.write(0.4, 0.3, 'Sketches.  The closure law of (b) is an assumption.  In (c), p is the mean compression and q the difference between directions.', 7.5)
    save(c, 'closure_concept')


def source_concept_figure():
    """圧力源の計算（理論）の条件．(a) 半無限体の中の膨張の点源と，体積ひずみの符号（向きがランダムなクラック）．
    (b) 地表を上から見た図：断面を横切る走向のクラック．(c) 同：断面に沿う走向のクラック．模式図（符号が変わる距離は計算の値）．
    """
    c = Canvas(17.0, 7.7)
    fig = c.fig
    k = Sketch(c, 41)
    c.write(0.4, 7.35, 'An inflating point source in a half-space: where cracks open and where they close', 9, bold=True)

    # (a) 鉛直断面
    x0, y0, w, h = 0.4, 2.55, 7.0, 3.4
    top, mid, depth = y0 + h, x0 + w / 2, 1.15                       # depth は源の深さ c を紙の上で
    c.write(x0, 6.82, '(a) Vertical section: cracks of random directions', 8.5)
    turn = 2 ** 0.5 * depth
    drop = (w / 2) / 2 ** 0.5 - depth
    k.box(x0, y0, x0 + w, top, SLOW[1], None)
    for side in (-1, 1):
        fig.plot(x=[mid + side * turn, mid + side * w / 2, mid + side * w / 2], y=[top, top, top - drop], fill=FAST[1], **c.page())
        k.line([mid + side * turn, mid + side * w / 2], [top, top - drop], f'0.8p,{INK}')
    k.box(x0, y0, x0 + w, top, None)
    k.line([x0, x0 + w], [top, top], f'1.6p,{INK}')
    fig.plot(x=[mid], y=[top - depth], style='a0.42c', fill=INK, pen='0.4p,white', **c.page())
    for angle in (45, 135, 225, 315):                                # 膨らむ向きの小さい矢印
        dx, dy = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        k.arrow(mid + 0.26 * dx, top - depth + 0.26 * dy, mid + 0.52 * dx, top - depth + 0.52 * dy, pen=f'0.8p,{INK}')
    c.write(mid + 0.62, top - depth - 0.02, 'source: volume +@~D@~V', 7)
    k.arrow(mid - 0.75, top - 0.04, mid - 0.75, top - depth, pen=f'0.6p,{INK}', both=True)
    c.write(mid - 0.85, top - depth / 2, 'depth c', 7, 'MR')
    k.arrow(mid, top + 0.18, mid + turn, top + 0.18, pen=f'0.6p,{INK}', both=True)
    c.write(mid + turn + 0.12, top + 0.2, '@~\\326@~2 c', 7)
    c.write(x0 + 0.12, top + 0.2, 'surface', 7)
    c.write(mid, y0 + 0.75, 'extension: cracks open, slower', 7.5, 'MC')
    c.write(x0 + 0.1, top - 0.25, 'compression', 7)
    c.write(x0 + 0.1, top - 0.55, '(weak)', 7)
    k.notes(x0, 2.2, ('cracks of random directions follow the volumetric strain:', 'extension inside the cone r < @~\\326@~2 (z + c), compression',
                      'outside (r: distance, z: depth).  At the surface the compression', 'is at most 1.8 % of the extension above the source.'))

    # (b)(c) 地表を上から見た図
    unit, reach = 0.62, 2.75                                          # c を紙の上で，描く半径（c の倍数）
    views = ((9.75, '(b) Map view: cracks striking', 'across the radial section', 0.85, True,
              ('they follow the mean normal stress', 'within the section: tension inside', '0.85 c, compression outside')),
             (14.2, '(c) Map view: cracks striking', 'along the radial section', None, False,
              ('they follow the hoop stress:', 'tension everywhere at the surface,', 'so they open at any distance')))
    cy = y0 + h / 2 + 0.05
    for cx, line1, line2, zero, across, lines in views:
        c.write(cx - reach * unit - 0.1, 6.82, line1, 8.5)
        c.write(cx - reach * unit - 0.1 + 0.52, 6.46, line2, 8.5)
        k.circle(cx, cy, reach * unit, fill=PAPER_FILL, pen=f'0.5p,{GREY}')
        if zero:
            k.circle(cx, cy, zero * unit, pen=f'0.8p,{INK},3_2')
        for radius, count in ((0.45, 6), (1.3, 10), (2.15, 16)):
            angle = np.arange(count) * 2 * np.pi / count + 0.3 * radius
            spots = np.column_stack([cx + radius * unit * np.cos(angle), cy + radius * unit * np.sin(angle)])
            tilt = angle + np.pi / 2 if across else angle            # 走向：断面を横切る（円周に沿う）か，断面に沿う（放射状）
            opens = (radius < zero) if zero else True
            k.sticks(spots, 0.13, f'1.4p,{SLOW[5] if opens else FAST[5]}', tilt)
        fig.plot(x=[cx], y=[cy], style='a0.34c', fill=INK, pen='0.4p,white', **c.page())
        k.notes(cx - reach * unit - 0.1, 2.2, lines)
    k.line([9.75, 9.75 + 0.85 * unit * 0.7071], [cy, cy + 0.85 * unit * 0.7071], f'0.5p,{INK}')
    c.write(9.75 + 0.85 * unit + 0.1, cy + 0.62, '0.85 c', 7, fill=PAPER_FILL)
    c.key(0.4, 0.72, 'cracks that open: slower', pen=f'1.5p,{SLOW[5]}', length=0.6, size=7.5)
    c.key(5.0, 0.72, 'cracks that close: faster', pen=f'1.5p,{FAST[5]}', length=0.6, size=7.5)
    c.key(9.6, 0.72, '', style='a0.28c', fill=INK, length=0.4)
    c.write(10.15, 0.72, 'source (in the map views: the point above it)', 7.5)
    c.write(0.4, 0.3, 'Sketches for an inflating source; every sign reverses when it deflates.  Distances where the sign changes are those of the calculation.', 7.5)
    save(c, 'source_concept')


def healing_concept_figure():
    """回復の計算の条件．強震動でできた損傷（増えたクラック）が，時間とともに閉じて減る．上段は微小亀裂の損傷，下段は波長と同程度の
    クラックの損傷．箱の橙のクラックの数は，損傷の残り N(t) に比例させて描いた（上段は 20 本，下段は 5 本が N = 1）．模式図．
    """
    import healing

    longest = healing.fit()[1]
    times = (('before the shock', None), ('5 minutes after', 300.0), ('1 day', healing.DAY), ('1 month', 30 * healing.DAY), ('1 year', healing.YEAR))
    left = [float(healing.relaxation(t, longest)) if t else 0.0 for _, t in times]
    c = Canvas(17.0, 9.0)
    fig = c.fig
    k = Sketch(c, 43)
    size, x_first, step = 2.3, 3.55, 2.68
    rows = (5.15, 2.05)
    c.write(0.4, 8.65, 'Recovery after strong shaking: the cracks added by the shock close again with the logarithm of time', 9, bold=True)

    small = k.place(200, 0.04, [0.03, 0.03], [size - 0.03, size - 0.03], gap=0.025)
    extra_small = k.place(20, 0.04, [0.03, 0.03], [size - 0.03, size - 0.03], [small], gap=0.025)
    unit = size / (50 / 0.1) ** 0.5                                   # 長いクラック 50 本で密度 0.1
    long = k.place(50, unit, [0.03, 0.03], [size - 0.03, size - 0.03], gap=0.015)
    extra_long = k.place(5, unit, [0.03, 0.03], [size - 0.03, size - 0.03], [long], gap=0.015)

    for j, ((text, _), share) in enumerate(zip(times, left)):
        x0 = x_first + j * step
        c.write(x0, rows[0] + size + 0.52, text, 8)
        c.write(x0, rows[0] + size + 0.2, 'damage left: none' if j == 0 else f'damage left N = {share:.2f}', 7)
        for row, (stay, extra, pen_stay, pen_extra, full) in enumerate(((small, extra_small, f'0.6p,{FAINT}', f'1.1p,{SLOW[5]}', 20),
                                                                         (long, extra_long, f'0.9p,{DARK}', f'1.5p,{SLOW[5]}', 5))):
            y0 = rows[row]
            k.box(x0, y0, x0 + size, y0 + size, fill=PAPER_FILL, pen=None)
            k.draw(stay, pen_stay, (x0, y0))
            k.draw(extra, pen_extra, (x0, y0), np.arange(int(round(full * share))))
            k.box(x0, y0, x0 + size, y0 + size, fill=None, pen=f'0.6p,{INK}')
        if j:
            c.write(x0 - (step - size) / 2, rows[0] + size / 2, '@~\\256@~', 9, 'MC')
            c.write(x0 - (step - size) / 2, rows[1] + size / 2, '@~\\256@~', 9, 'MC')
    k.notes(0.4, rows[0] + size - 0.2, ('Microcracks (enlarged,', 'not solved one by one):', 'density 0.10 @~\\256@~', '0.10 + 0.01 N'), size=7.5)
    k.notes(0.4, rows[0] + 0.5, (f'dv/v @~\\265@~ N', f'{MINUS}ln(correlation) @~\\265@~ N@+2@+'), size=7.5)
    k.notes(0.4, rows[1] + size - 0.2, ('Wavelength-scale', 'cracks (to scale):', '500 @~\\256@~ 500 + 50 N'), size=7.5)
    k.notes(0.4, rows[1] + 0.5, (f'dv/v @~\\265@~ N', f'{MINUS}ln(correlation) @~\\265@~ N'), size=7.5)
    c.key(0.4, 1.38, 'cracks before the shock', pen=f'1.1p,{DARK}', length=0.6, size=7.5)
    c.key(4.9, 1.38, 'microcracks before the shock', pen=f'0.9p,{FAINT}', length=0.6, size=7.5)
    c.key(10.2, 1.38, 'cracks added by the shock (damage): slower', pen=f'1.5p,{SLOW[5]}', length=0.6, size=7.5)
    c.write(0.4, 0.94, 'N(t): share of the damage that is left, 1 at 5 minutes; assumed to fall with the logarithm of time (relaxation times up to 9.9 years,', 7.5)
    c.write(0.4, 0.6, 'fitted to the recovery of the near-surface rigidity after the 2000 Western Tottori earthquake).  Drawn in proportion: the shock', 7.5)
    c.write(0.4, 0.26, 'adds a tenth of the cracks (20 to 200 microcracks, or 5 to 50 wavelength-scale cracks), and the share N of them is left.', 7.5)
    save(c, 'healing_concept')


def rayleigh_concept_figure():
    """レイリー波への換算（理論）の 3 つの条件．(a) 半無限体の全体が一様に変わる．(b) 地表からある深さまでの層だけが変わる．
    (c) 向きのそろった円盤状のクラック（3 次元）と，水平に進む P波，SV波，SH波．模式図．
    """
    c = Canvas(17.0, 7.8)
    fig = c.fig
    k = Sketch(c, 47)
    c.write(0.4, 7.45, 'From the speed changes of P and S waves to the Rayleigh wave: the three cases of the conversion', 9, bold=True)
    top, low, w = 6.0, 3.4, 4.6
    wave = 1.5                                                        # レイリー波の波長を紙の上で

    def ground(x0, layer=None):
        """地表と，その下の媒質．layer は変わる層の厚さ（None なら全体が変わる）．"""
        k.box(x0, low, x0 + w, top, fill=PAPER_FILL, pen=None)
        k.box(x0, top - layer if layer else low, x0 + w, top, fill=SLOW[1], pen=None)
        ticks = k.place(110, 0.045, [x0 + 0.03, low + 0.03], [x0 + w - 0.03, top - 0.05], gap=0.03)
        k.draw(ticks, f'0.6p,{FAINT}')
        inside = (lambda q: q[1] > top - layer) if layer else None
        fresh = k.place(11 if not layer else 4, 0.045, [x0 + 0.03, low + 0.03], [x0 + w - 0.03, top - 0.05], [ticks], gap=0.03, keep=inside)
        k.draw(fresh, f'1.1p,{SLOW[5]}')
        k.box(x0, low, x0 + w, top, fill=None, pen=f'0.5p,{GREY}')
        k.line([x0, x0 + w], [top, top], f'1.6p,{INK}')
        x = np.linspace(x0 + 0.3, x0 + 0.3 + 1.5 * wave, 121)           # 地表を進むレイリー波（1.5 波長）
        k.line(x, top + 0.34 + 0.11 * np.sin(2 * np.pi * (x - x0 - 0.3) / wave), f'1p,{INK}')
        k.arrow(x0 + 0.4 + 1.5 * wave, top + 0.34, x0 + 0.85 + 1.5 * wave, top + 0.34, pen=f'1p,{INK}')
        c.write(x0 + 0.95 + 1.5 * wave, top + 0.34, 'Rayleigh wave', 7)

    # (a) 全体が一様に変わる
    x0 = 0.4
    c.write(x0, 6.98 + 0.0, '(a) The whole half-space changes', 8.5)
    ground(x0)
    k.notes(x0, 3.05, ('microcrack density 0.10 @~\\256@~ 0.11 everywhere.', 'Rayleigh change =',
                       'a@-S@- @~\\264@~ S change + a@-P@- @~\\264@~ P change, with',
                       'a@-S@- = 0.81@~\\055@~0.89 and a@-P@- = 0.11@~\\055@~0.19'))

    # (b) 表層だけが変わる
    x0 = 5.75
    c.write(x0, 6.98, '(b) Only a surface layer changes', 8.5)
    layer = 0.3 * wave
    ground(x0, layer)
    k.arrow(x0 + w + 0.16, top, x0 + w + 0.16, top - layer, pen=f'0.6p,{INK}', both=True)
    c.write(x0 + w + 0.24, top - layer / 2, 'h', 7.5)
    k.arrow(x0 + w + 0.16 + 0.42, top, x0 + w + 0.58, top - wave, pen=f'0.6p,{INK}', both=True)
    c.write(x0 + w + 0.66, top - wave / 2, '@~l@~', 7.5)
    k.notes(x0, 3.05, ('layer of thickness h; @~l@~: Rayleigh wavelength.', 'Rayleigh change / layer change:',
                       '0.27 for h = 0.2 @~l@~,  0.70 for h = 0.5 @~l@~'))

    # (c) 向きのそろったクラックと，水平に進む 3 つの波
    x0 = 11.75
    c.write(x0, 6.98, '(c) Disc cracks of one direction (3-D)', 8.5)
    side = 1.45
    for j, (name, how) in enumerate((('random', None), ('horizontal', 0.0), ('vertical', np.pi / 2))):
        bx = x0 + j * (side + 0.3)
        k.box(bx, top - side - 0.1, bx + side, top - 0.1)
        spots = k.scatter(9, [bx + 0.2, top - side + 0.1], [bx + side - 0.2, top - 0.3], 0.36)
        k.sticks(spots, 0.15, f'1.1p,{DARK}', None if how is None else np.full(len(spots), how))
        c.write(bx + side / 2, top + 0.08, name, 7, 'MC')
    y = low + 0.3                                                     # 水平に進む波と，揺れの向き
    k.arrow(x0, y, x0 + 1.2, y, pen=f'1p,{INK}')
    c.write(x0, y - 0.3, 'travel', 7)
    k.arrow(x0 + 1.75, y, x0 + 2.35, y, pen=f'0.9p,{INK}', both=True)
    c.write(x0 + 2.05, y - 0.3, 'P', 7, 'MC')
    k.arrow(x0 + 3.1, y - 0.28, x0 + 3.1, y + 0.28, pen=f'0.9p,{INK}', both=True)
    c.write(x0 + 3.3, y - 0.3, 'SV', 7)
    k.circle(x0 + 4.3, y, 0.13, fill='white', pen=f'0.9p,{INK}')
    fig.plot(x=[x0 + 4.3], y=[y], style='c0.07c', fill=INK, **c.page())
    c.write(x0 + 4.55, y - 0.3, 'SH', 7)
    c.write(x0 + 1.75, y + 0.5, 'direction of the motion:', 7)
    k.notes(x0, 3.05 - 0.5, ('SV and SH differ only when the cracks share', 'a direction (vertical: any strike).  SH moves', 'across the section (circled dot).'))
    c.write(0.4, 0.98, 'Orange: more microcracks, slower.  (a) and (b) are for a uniform half-space with a free surface and no layering; the ground', 7.5)
    c.write(0.4, 0.64, 'changes by the same amount everywhere in (a) and only above depth h in (b).  (c) is for cracks far shorter than the wavelength,', 7.5)
    c.write(0.4, 0.3, 'few enough not to interact.  Theory only: these three cases were not run as wave calculations.', 7.5)
    save(c, 'rayleigh_concept')


SURFACE_GREY = '#8d8c88'


def surface_parts():
    """地表を入れた計算の配置．(base のクラック, 加えるクラック, 震源の x, 観測点の x)．クラックは (x, 深さ, 角度, 半長)．"""
    import surface

    base, more = surface.layouts()
    flip = lambda q: (q[0], -q[1], -q[2], q[3])                       # z（上向き）を深さ（下向き）に直す
    return flip(base), flip(more), np.array(surface.SOURCE_X), np.array(surface.RECEIVER_X)


def surface_section(fig, view, base, more, sources, receivers, surface=True, cracks=True, new=True, span=65.0):
    """鉛直な断面を 1 枚描く．縦軸は深さ（下向きが正．projection の高さを負にして下向きにする）．"""
    west, east, shallow, deep = view['region']
    fig.plot(x=[west, east, east, west], y=[shallow, shallow, deep, deep], fill=PAPER_FILL, **view)
    if surface:
        fig.plot(x=[west, east, east, west], y=[shallow, shallow, 0, 0], fill='#dcdbd6', **view)
    if cracks:
        xs, zs = segments(*base)
        fig.plot(x=xs, y=zs, pen=f'0.7p,{SURFACE_GREY}', **view)
        if new:
            xs, zs = segments(*more)
            fig.plot(x=xs, y=zs, pen=f'1.4p,{SLOW[5]}', **view)
    if surface:
        fig.plot(x=[max(west, -span), min(east, span)], y=[0, 0], pen=f'1.6p,{INK}', **view)
    else:
        fig.plot(x=[west, east], y=[0, 0], pen=f'0.4p,{INK},1_2', **view)
    seen = receivers[(receivers >= west) & (receivers <= east)]
    comb = np.column_stack([seen, seen, np.full(len(seen), np.nan)]).ravel()
    fig.plot(x=comb, y=np.tile([0.3, 0.3 + 0.045 * (deep - shallow), np.nan], len(seen)), pen=f'0.3p,{INK}', **view)
    fig.plot(x=sources, y=np.full(len(sources), 0.3), style='a0.2c', fill=INK, pen='0.3p,white', **view)


def surface_concept_figure():
    """地表を入れた計算の 5 つの状態と，地表の作り方．(a)–(e) は計算に使った配置の一部（|x| ≤ 21，深さ 13 まで）を同じ縮尺で描く．
    (f) は模式図で，地表の代わりに置いた長い空のクラックと，クラックを置く範囲．
    """
    import surface

    base, more, sources, receivers = surface_parts()
    c = Canvas(17.0, 9.9)
    fig = c.fig
    k = Sketch(c, 53)
    c.write(0.4, 9.55, 'A free surface in the vertical section: the five states compared (part of the layout used, to scale)', 9, bold=True)
    w, h, lefts, rows = 5.15, 1.95, (0.4, 5.92, 11.44), (6.55, 3.35)
    region = [-21, 21, -2.6, 13]
    panels = ((0, 0, '(a) plain: the surface alone', dict(cracks=False)),
              (1, 0, '(b) base: 200 cracks below the surface', dict(new=False)),
              (2, 0, '(c) added: 20 new cracks, shallow', dict()),
              (0, 1, '(d) base_free: (b) without the surface', dict(new=False, surface=False)),
              (1, 1, '(e) added_free: (c) without the surface', dict(surface=False)))
    for col, row, title, how in panels:
        c.move(lefts[col], rows[row])
        view = dict(region=region, projection=f'X{w}c/-{h}c')
        surface_section(fig, view, base, more, sources, receivers, **how)
        fig.basemap(frame=['wsne'], **view)
        heading(fig, title, 8.0, 0.08)
        if (col, row) == (0, 0):
            fig.text(x=-20.2, y=-1.3, text='above the surface: not part of the model', font=f'6.5p,{FONT},{INK}', justify='ML', **view)
            for j, band in enumerate(('low', 'middle', 'high')):            # レイリー波の波長（帯域の中央）
                length = surface.rayleigh_band(band) * surface.period(band)
                fig.plot(x=[-19.6 + 1.5 * j, -19.6 + 1.5 * j], y=[0.9, 0.9 + length], pen=f'2p,{BAND_SHADE[band]}', **view)
            fig.text(x=-15.4, y=2.3, text='Rayleigh wavelength:', font=f'6.5p,{FONT},{INK}', justify='ML', **view)
            fig.text(x=-15.4, y=4.4, text='low, middle, high band', font=f'6.5p,{FONT},{INK}', justify='ML', **view)
        if (col, row) == (2, 0):
            fig.plot(x=[-21, 21], y=[5, 5], pen=f'0.5p,{INK},3_2', **view)
            fig.text(x=20.4, y=6.2, text='depth 5', font=f'6.5p,{FONT},{INK}', justify='MR', fill=PAPER_FILL, **view)
    page = c.page()
    k.notes(lefts[0], rows[0] - 0.25, ('the matrix (with smeared microcracks) under', 'a traction-free surface; no cracks to solve'), size=7)
    k.notes(lefts[1], rows[0] - 0.25, ('dry cracks, half-length 1, random directions,', 'density 0.1 down to depth 20; none above 0.69'), size=7)
    k.notes(lefts[2], rows[0] - 0.25, ('same kind of cracks; centres at depth 0.9@~\\055@~4.9;', 'density of the layer 0.5@~\\055@~5: 0.101 @~\\256@~ 0.143'), size=7)
    k.notes(lefts[0], rows[1] - 0.25, ('controls: same cracks, sources and receivers', 'in a full space (dotted: where the surface was)'), size=7)
    k.notes(lefts[1], rows[1] - 0.25, ('compared with (d) to see what the surface', 'changes in the later arrivals'), size=7)

    # (f) 地表の作り方（模式図．横は縮尺どおり，縦は 2 倍に引き伸ばす）
    x0, y0 = lefts[2], rows[1]
    c.write(x0, y0 + h + 0.2, '(f) How the surface is made (sketch)', 8.0)
    k.box(x0, y0, x0 + w, y0 + h, fill=PAPER_FILL, pen=f'0.5p,{GREY}')
    scale = w / 140.0
    mid, level = x0 + w / 2, y0 + h - 0.68
    k.box(x0, level, x0 + w, y0 + h, fill='#dcdbd6', pen=None)
    k.box(mid - 50 * scale, level - 20 * scale * 1.5, mid + 50 * scale, level, fill='white', pen=f'0.5p,{INK},2_2')
    k.line([mid - 65 * scale, mid + 65 * scale], [level, level], f'1.8p,{INK}')
    c.write(mid, y0 + h - 0.2, 'long dry crack (half-length 65):', 6.5, 'MC')
    c.write(mid, y0 + h - 0.48, 'its lower face is the surface', 6.5, 'MC')
    c.write(mid, level - 0.24, 'cracks: |x| @~\\243@~ 50, depth @~\\243@~ 20', 6.5, 'MC')
    c.write(mid, level - 0.54, 'sources: |x| @~\\243@~ 16, depth 0.3', 6.5, 'MC')
    c.write(mid, level - 0.84, 'receivers: |x| @~\\243@~ 40, depth 0.3', 6.5, 'MC')
    k.box(x0, y0, x0 + w, y0 + h, fill=None, pen=f'0.6p,{INK}')
    c.key(0.4, 1.9, 'cracks of the base state', pen=f'0.9p,{SURFACE_GREY}', length=0.6, size=7.5)
    c.key(4.7, 1.9, 'new cracks: slower', pen=f'1.5p,{SLOW[5]}', length=0.6, size=7.5)
    c.key(8.3, 1.9, '', style='a0.26c', fill=INK, length=0.4)
    c.write(8.85, 1.9, 'sources (vertical forces)', 7.5)
    k.line(np.column_stack([12.6 + 0.07 * np.arange(9)] * 2 + [np.full(9, np.nan)]).ravel(), np.tile([1.82, 1.98, np.nan], 9), f'0.3p,{INK}')
    c.write(13.35, 1.9, 'receivers, every 0.5', 7.5)
    c.write(0.4, 1.46, 'Compared: (a) @~\\256@~ (b), the cracks slow and scatter the Rayleigh wave;  (b) @~\\256@~ (c), new cracks appear near the surface;', 7.5)
    c.write(0.4, 1.12, '(d) @~\\256@~ (e), the same change without the surface.  Lengths are in units of the crack half-length.  The Rayleigh wavelength is', 7.5)
    c.write(0.4, 0.78, '4.8, 2.4 and 1.2 at the centres of the three bands.  The shallowest crack point lies at depth 0.69 in (b) and (d), 0.64 in (c) and (e).', 7.5)
    save(c, 'surface_concept')


def surface_layout_figure():
    """地表を入れた計算の配置（計算に使ったもの）．(a) 全体．(b) 震源のまわりの拡大．(c) 深さごとのクラックの密度（深さ 1 ごと）．"""
    import surface

    base, more, sources, receivers = surface_parts()
    c = Canvas(17.0, 9.6)
    fig = c.fig
    k = Sketch(c, 59)
    # (a) 全体
    w = 16.0
    region = [-68, 68, -3, 21.5]
    h = w * (region[3] - region[2]) / (region[1] - region[0])
    c.move(0.6, 5.75)
    view = dict(region=region, projection=f'X{w}c/-{h:.3f}c')
    surface_section(fig, view, base, more, sources, receivers)
    fig.plot(x=[-50, 50, 50, -50, -50], y=[0, 0, 20, 20, 0], pen=f'0.4p,{INK},2_2', **view)
    fig.plot(x=[-50, 50], y=[5, 5], pen=f'0.4p,{INK},3_2', **view)
    fig.plot(x=[-22, 22, 22, -22, -22], y=[-1.2, -1.2, 9, 9, -1.2], pen=f'0.6p,{ACCENT}', **view)
    fig.basemap(frame=['WSne', 'xa20f10+lx', 'ya10f5+ldepth'], **view)
    heading(fig, '(a) The whole section: surface, 200 cracks of the base state and the 20 new cracks', 8.5)
    # (b) 拡大
    w2 = 10.6
    region2 = [-22, 22, -1.2, 9]
    h2 = w2 * (region2[3] - region2[2]) / (region2[1] - region2[0])
    c.move(0.6, 1.95)
    view = dict(region=region2, projection=f'X{w2}c/-{h2:.3f}c')
    surface_section(fig, view, base, more, sources, receivers)
    fig.plot(x=[-22, 22], y=[5, 5], pen=f'0.4p,{INK},3_2', **view)
    fig.basemap(frame=['WSne', 'xa10f2+lx', 'ya5f1+ldepth'], **view)
    heading(fig, '(b) Around the sources (the box in (a))', 8.5)
    # (c) 深さごとの密度
    depth, before = surface.density_profile([(base[0], -base[1], -base[2], base[3])], step=1.0, deepest=21.0)
    after = surface.density_profile([(q[0], -q[1], -q[2], q[3]) for q in (base, more)], step=1.0, deepest=21.0)[1]
    c.move(12.9, 1.95)
    view = dict(region=[0, 0.2, 0, 21], projection=f'X3.7c/-{h2:.3f}c')
    step = lambda v: (np.repeat(v, 2), np.column_stack([depth - 0.5, depth + 0.5]).ravel())
    fig.plot(x=step(after)[0], y=step(after)[1], pen=f'1.4p,{SLOW[5]}', **view)
    fig.plot(x=step(before)[0], y=step(before)[1], pen=f'1p,{SURFACE_GREY}', **view)
    fig.plot(x=[0, 0.2], y=[5, 5], pen=f'0.4p,{INK},3_2', **view)
    fig.basemap(frame=['WSne', 'xa0.1f0.05+lcrack density', 'ya5f1+ldepth'], **view)
    heading(fig, '(c) Crack density by depth', 8.5)
    page = c.page()
    c.key(0.6, 0.78, 'cracks of the base state (200)', pen=f'0.9p,{SURFACE_GREY}', length=0.6, size=7.5)
    c.key(5.6, 0.78, 'new cracks (20)', pen=f'1.5p,{SLOW[5]}', length=0.6, size=7.5)
    c.key(8.6, 0.78, '', style='a0.26c', fill=INK, length=0.4)
    c.write(9.15, 0.78, 'sources', 7.5)
    k.line(np.column_stack([10.7 + 0.07 * np.arange(9)] * 2 + [np.full(9, np.nan)]).ravel(), np.tile([0.7, 0.86, np.nan], 9), f'0.3p,{INK}')
    c.write(11.45, 0.78, 'receivers', 7.5)
    c.key(13.2, 0.78, 'depth 5', pen=f'0.5p,{INK},3_2', length=0.6, size=7.5)
    c.write(0.6, 0.34, 'Thick line: the long dry crack that acts as the surface (|x| @~\\243@~ 65).  Dashed box: where cracks are placed.  Grey band: outside the model.', 7.5)
    save(c, 'surface_layout')


def surface_rows():
    """surface.csv の行．数値の列は float に直す．"""
    text = ('kind', 'first', 'second', 'band', 'component', 'note')
    out = []
    for r in read('surface_out/surface.csv'):
        out.append({key: (v if key in text else (float(v) if v not in ('', 'nan') else np.nan)) for key, v in r.items()})
    return out


SURFACE_ZOOMS = ((8.0, 30.0), (34.0, 56.0))


def surface_waves_figure(source=4, distance=12.0):
    """地表を入れた計算の波形．1 組の震源と観測点（震源 x = 0，観測点 x = 12）の鉛直成分．行は帯域．
    左は直達のレイリー波のまわり（灰色：地表だけ，黒：クラック 200 本，橙：浅い所に 20 本が加わった後．地表だけの最大で規格化），
    右は後続波（黒と橙．黒の最大で規格化）．
    """
    import surface

    rows = surface_rows()
    j = int(np.flatnonzero(np.isclose(surface.RECEIVER_X, surface.SOURCE_X[source] + distance))[0])
    bands = ('low', 'middle', 'high')
    c = Canvas(17.0, 8.6)
    fig = c.fig
    left, width, gap, row, top = 0.5, 7.75, 0.5, 2.25, 7.6
    pens = {'plain': f'0.8p,{SURFACE_GREY}', 'base': f'1p,{INK}', 'added': f'1p,{SLOW[5]}'}
    for i, band in enumerate(bands):
        time, wave = {}, {}
        for state in pens:
            time, full = surface.record(state, band, 'vertical')
            wave[state] = full[source, j].real
        bottom = top - (i + 1) * row + 0.5
        for col, (lo, hi) in enumerate(SURFACE_ZOOMS):
            inside = (time >= lo) & (time <= hi)
            states = ('plain', 'base', 'added') if col == 0 else ('base', 'added')
            peak = np.abs(wave['plain'][inside]).max() if col == 0 else max(np.abs(wave[state][inside]).max() for state in states)
            c.move(left + col * (width + gap), bottom)
            view = dict(region=[lo, hi, -1.25, 1.25], projection=f'X{width}c/1.45c')
            fig.basemap(frame=['wSrt', 'xa4f1' + ('+lTime (crack half-length / S-wave speed without cracks)' if i == len(bands) - 1 else '')], **view)
            for state in states:
                fig.plot(x=time[inside], y=wave[state][inside] / peak, pen=pens[state], **view)
            if col == 0:
                heading(fig, f'({"abc"[i]}) {band} band', 8.0, 0.06)
        direct = [r for r in rows if (r['kind'], r['first'], r['second'], r['band'], r['component']) == ('ballistic', 'base', 'added', band, 'vertical')
                  and r['distance'] == distance][0]
        late = [r for r in rows if (r['kind'], r['first'], r['second'], r['band'], r['component']) == ('coda', 'base', 'added', band, 'vertical')
                and r['distance'] == distance][0]
        note = f"Rayleigh wave: dv/v {direct['dvv_joint'] * 100:+.2f} @~\\261@~ {direct['dvv_jack'] * 100:.2f} %"
        c.write(left + width, bottom + 1.45 + 0.17, note.replace('-', MINUS), 7, 'MR')
        note = (f"later arrivals (lapse {late['start']:.0f}{MINUS}56): dv/v {late['dvv_joint'] * 100:+.2f} @~\\261@~ {late['dvv_jack'] * 100:.2f} %, "
                f"1 {MINUS} correlation {late['loss_joint']:.2f}")
        c.write(left + 2 * width + gap, bottom + 1.45 + 0.17, note.replace('-', MINUS, 1) if late['dvv_joint'] < 0 else note, 7, 'MR')
    c.key(left, top + 0.66, 'surface alone (plain)', pen=pens['plain'], length=0.6, size=7.5)
    c.key(left + 4.2, top + 0.66, '200 cracks (base)', pen=pens['base'], length=0.6, size=7.5)
    c.key(left + 8.1, top + 0.66, '20 new shallow cracks (added)', pen=pens['added'], length=0.6, size=7.5)
    c.write(left, top + 0.3, 'Vertical component, source at x = 0, receiver at x = 12 (distance 12), both at depth 0.3.  Left: the Rayleigh wave.  Right: later arrivals.', 7.5)
    c.write(left, 0.28, 'Left panels are scaled to the peak of the grey trace, right panels to the larger peak of the two.  The values are for all 18 pairs at this distance.', 7.5)
    save(c, 'surface_waves')


def surface_result_figure():
    """地表を入れた計算の結果（クラック 200 本 → 浅い所に 20 本が加わる）．(a) 直達のレイリー波の dv/v と距離．塗った印が測定，
    破線が層の平均からの見積もり，白抜きの印が震源と観測点の間のクラックだけを数えた見積もり．(b) 後続波の dv/v．塗った印が
    地表あり，白抜きが地表なしの対照．(c) 後続波の相関の低下と経過時間（距離 12）．印の形と濃さが帯域．
    """
    rows = surface_rows()
    bands = ('low', 'middle', 'high')
    pick = lambda kind, first, band, **more: sorted((r for r in rows if (r['kind'], r['first'], r['band']) == (kind, first, band)
                                                     and all(r[key] == v for key, v in more.items())), key=lambda r: (r['distance'], r['start']))
    c = Canvas(17.0, 8.5)
    fig = c.fig
    bottom, height = 3.35, 4.3

    def bars(view, x, y, e, pen):
        fig.plot(x=np.column_stack([x, x, np.full(len(x), np.nan)]).ravel(),
                 y=np.column_stack([np.subtract(y, e), np.add(y, e), np.full(len(x), np.nan)]).ravel(), pen=pen, **view)

    # (a) 直達のレイリー波
    c.move(1.25, bottom)
    view = dict(region=[0, 36, -2.6, 0.6], projection=f'X5.4c/{height}c')
    fig.plot(x=[0, 36], y=[0, 0], pen=f'0.5p,{GREY}', **view)
    for band in bands:
        shade = BAND_SHADE[band]
        level = [r for r in rows if (r['kind'], r['first'], r['band']) == ('predicted_rayleigh', 'base', band)][0]['value'] * 100
        fig.plot(x=[0, 36], y=[level, level], pen=f'0.9p,{shade},4_2', **view)
        found = pick('ballistic', 'base', band, component='vertical')
        x = np.array([r['distance'] for r in found])
        y = np.array([r['dvv_joint'] for r in found]) * 100
        bars(view, x, y, np.array([r['dvv_jack'] for r in found]) * 100, f'0.7p,{shade}')
        fig.plot(x=x, y=y, style=BAND_MARK[band], fill=shade, pen='0.5p,white', **view)
        path = pick('predicted_rayleigh_path', 'base', band)
        x = np.array([r['distance'] for r in path]) + 1.4                     # 経路ごとの見積もり：短い横棒（測定の印の右にずらす）
        y = np.array([r['value'] for r in path]) * 100
        bars(view, x, y, np.array([r['dvv_std'] for r in path]) * 100, f'0.5p,{shade}')
        fig.plot(x=np.column_stack([x - 1.0, x + 1.0, np.full(len(x), np.nan)]).ravel(), y=np.repeat(y, 3), pen=f'2p,{shade}', **view)
    fig.basemap(frame=['WSne', 'xa8f4+ldistance', 'ya0.5f0.1+ldv/v (%)'], **view)
    heading(fig, '(a) Rayleigh wave')
    # (b) 後続波の dv/v
    c.move(7.6, bottom)
    view = dict(region=[0.2, 9.8, -2.6, 1.9], projection=f'X4.3c/{height}c')
    fig.plot(x=[0.2, 9.8], y=[0, 0], pen=f'0.5p,{GREY}', **view)
    for g, band in enumerate(bands):
        shade = BAND_SHADE[band]
        for first, fill, pen, shift in (('base', shade, '0.5p,white', -0.16), ('base_free', 'white', f'0.9p,{shade}', 0.16)):
            found = pick('coda', first, band, component='vertical')
            x = np.array([1 + 3.2 * g + {12.0: 0, 18.0: 1, 24.0: 2}[r['distance']] for r in found]) + shift
            y = np.array([r['dvv_joint'] for r in found]) * 100
            bars(view, x, y, np.array([r['dvv_jack'] for r in found]) * 100, f'0.7p,{shade}')
            fig.plot(x=x, y=y, style=BAND_MARK[band], fill=fill, pen=pen, **view)
        fig.text(x=2 + 3.2 * g, y=1.62, text=band, font=f'7p,{FONT},{INK}', justify='MC', **view)
    ticks = Path(tempfile.mkdtemp()) / 'ticks.txt'
    ticks.write_text(''.join(f'{1 + 3.2 * g + k} a {d}\n' for g in range(3) for k, d in enumerate((12, 18, 24))))
    fig.basemap(frame=['WSne', f'xc{ticks}+ldistance', 'ya1f0.5+ldv/v (%)'], **view)
    heading(fig, '(b) Later arrivals: dv/v')
    # (c) 後続波の相関の低下
    c.move(13.0, bottom)
    view = dict(region=[8, 56, 0, 0.8], projection=f'X3.7c/{height}c')
    for band in bands:
        shade = BAND_SHADE[band]
        for first, fill, pen, line in (('base', shade, '0.5p,white', f'1p,{shade}'), ('base_free', 'white', f'0.9p,{shade}', None)):
            found = pick('window', first, band, component='vertical', distance=12.0)
            x = np.array([(r['start'] + r['end']) / 2 for r in found])
            y = np.array([r['loss_joint'] for r in found])
            if line:
                fig.plot(x=x, y=y, pen=line, **view)
            fig.plot(x=x, y=y, style=BAND_MARK[band], fill=fill, pen=pen, **view)
    fig.basemap(frame=['WSne', 'xa16f8+llapse time', f'ya0.2f0.1+l1 {MINUS} correlation'], **view)
    heading(fig, '(c) Loss of correlation')
    page = c.page()
    for j, band in enumerate(bands):
        c.key(1.25 + 3.0 * j, 2.26, f'{band} band', style=BAND_MARK[band], fill=BAND_SHADE[band], pen='0.5p,white', length=0.3, size=7.5)
    c.key(1.25, 1.84, 'measured, with the surface', style='c0.18c', fill=BAND_SHADE['middle'], pen='0.5p,white', length=0.3, size=7.5)
    c.key(6.2, 1.84, 'control without the surface, in (b) and (c)', style='c0.18c', fill='white', pen=f'0.9p,{BAND_SHADE["middle"]}', length=0.3, size=7.5)
    c.key(1.25, 1.42, 'estimate in (a): mean density of the layer', pen=f'0.9p,{BAND_SHADE["middle"]},4_2', length=0.5, size=7.5)
    c.key(8.3, 1.42, 'estimate in (a): only the cracks under each path', pen=f'2p,{BAND_SHADE["middle"]}', length=0.35, size=7.5)
    c.write(1.25, 0.98, 'Change: 200 cracks @~\\256@~ 20 new shallow cracks among them.  Vertical component.  Negative dv/v: slower.', 7.5)
    c.write(1.25, 0.62, 'Bars: spread when one source is left out (for the estimates in (a): spread among the pairs).', 7.5)
    c.write(1.25, 0.26, '(c) is for distance 12, in lapse windows of length 8; the Rayleigh wave lies in the first two or three windows.', 7.5)
    save(c, 'surface_result')


STATE_LIQUID, STATE_GAS = '#c3cfe6', '#bfe9df'
# 波の計算の状態の箱：題，箱の下の注記，種類（matrix：母岩の微小亀裂が変わる，gas：ガスが柔らかくなる，cracks：クラックが変わる），描き方
STATE_BOXES = {
    'base': ('Base state', ('500 dry cracks,', 'half-length 1;', 'microcrack density 0.10'), 'matrix', dict()),
    'close10': ('10 % close', ('dry microcracks:', 'density 0.10 @~\\256@~ 0.09', 'matrix faster'), 'matrix', dict(tint=FAST[1], closing=True)),
    'open2': ('2 % more', ('dry microcracks:', 'density 0.10 @~\\256@~ 0.102', 'matrix slower'), 'matrix', dict(tint=SLOW[0], opening=1)),
    'open10': ('10 % more', ('dry microcracks:', 'density 0.10 @~\\256@~ 0.11', 'matrix slower'), 'matrix', dict(tint=SLOW[1], opening=3)),
    'wet11': ('10 % more, liquid', ('liquid-filled:', 'density 0.10 @~\\256@~ 0.11', 'matrix slower'), 'matrix',
              dict(tint=SLOW[0], opening=3, halo=STATE_LIQUID)),
    'gasC10': ('Before: gas, C = 1', ('all 500 cracks hold gas', '(spring C = 1);', 'no microcracks'), 'gas', dict(soft=False)),
    'gasC08': ('Softer gas', ('all 500 cracks hold gas:', 'spring C = 1 @~\\256@~ 0.8;', 'no microcracks'), 'gas', dict(soft=True)),
    'add2': ('10 new cracks', ('500 @~\\256@~ 510 cracks', '(drawn: 1 new)'), 'cracks', dict(new=('more', 1))),
    'add10': ('50 new cracks', ('500 @~\\256@~ 550 cracks', '(drawn: 5 new)'), 'cracks', dict(new=('more', None))),
    'remove10': ('50 cracks close', ('500 @~\\256@~ 450 cracks', '(drawn: 5 closing)'), 'cracks', dict(close=True)),
    'addlocal': ('50 new in a patch', ('500 @~\\256@~ 550 cracks, all', 'in a tenth of the area', '(drawn: 5 new)'), 'cracks',
                 dict(new=('local', None), patch=True)),
    'addsmall': ('556 short cracks', ('half-length 0.3, dry:', '500 @~\\256@~ 500 + 556 cracks', '(drawn: 56 new)'), 'cracks',
                 dict(new=('short', None)))}


class StateBoxes:
    """波の計算の状態を，1 つずつ箱に描く．色のついた部分が，前の状態から変わるもの．

    箱の中の長いクラックは縮尺どおり（箱の 1 辺は長さ 22.4 で，半長 1 のクラック 50 本が密度 0.1 になる）．現れる本数，
    閉じる本数も割合どおりに描く（500 本に対する 10，50，556 本が，50 本に対する 1，5，56 本）．
    微小亀裂は長いクラックの 100 分の 1 の長さで描けないので，母岩の色で表し，丸の中に拡大した模式図を置く．
    一覧の図と節ごとの図で同じ絵になるよう，乱数の種と置く順番を固定している．
    """

    def __init__(self, c, size=2.5, seed=23):
        self.c, self.size = c, size
        k = self.k = Sketch(c, seed)
        unit = self.unit = size / (50 / 0.1) ** 0.5                 # 長さ 1 が紙の上で何 cm か
        edge = ([0.03, 0.03], [size - 0.03, size - 0.03])
        self.base = k.place(50, unit, *edge)
        self.more = k.place(5, unit, *edge, [self.base])
        self.spot = np.array([0.72, 1.72])                          # 1 か所だけに現れる場所の中心．半径は箱の面積の 1 割の円
        self.reach = (0.1 * size ** 2 / np.pi) ** 0.5
        self.local = k.place(5, unit, *edge, [self.base], gap=0.012,
                             keep=lambda q: np.hypot(*(q - self.spot)) < self.reach - 0.6 * unit)
        self.short = k.place(56, 0.3 * unit, *edge, [self.base], gap=0.012)
        self.gone = k.rng.choice(50, 5, replace=False)
        self.centre, self.radius = np.array([size - 0.6, 0.6]), 0.5
        inside = lambda q: np.hypot(*(q - self.centre)) < self.radius - 0.09
        self.tiny = k.place(26, 0.062, self.centre - self.radius, self.centre + self.radius, gap=0.03, keep=inside)
        self.fresh = k.place(3, 0.062, self.centre - self.radius, self.centre + self.radius, [self.tiny], gap=0.03, keep=inside)
        self.shut = k.rng.choice(26, 3, replace=False)

    def inset(self, x0, y0, closing=False, opening=0, halo=None):
        """丸の中の，拡大した微小亀裂．"""
        k, at = self.k, (x0, y0)
        k.circle(x0 + self.centre[0], y0 + self.centre[1], self.radius, fill='white')
        if halo:
            k.draw(self.tiny, f'2.6p,{halo}', at)
            k.draw(self.fresh, f'2.6p,{halo}', at, np.arange(opening))
        stay = np.setdiff1d(np.arange(26), self.shut) if closing else np.arange(26)
        k.draw(self.tiny, f'0.7p,{FAINT if not halo else DARK}', at, stay)
        if closing:
            k.draw(self.tiny, f'1.2p,{FAST[5]}', at, self.shut)
        k.draw(self.fresh, f'1.2p,{SLOW[5]}', at, np.arange(opening))

    def box(self, key, x0, y0, letter, name=None):
        """状態 key の箱を，左下 (x0, y0) に描く．"""
        title, lines, kind, how = STATE_BOXES[key]
        c, k, size, at = self.c, self.k, self.size, (x0, y0)
        k.box(x0, y0, x0 + size, y0 + size, fill=how.get('tint', 'white' if kind == 'gas' else PAPER_FILL), pen=None)
        c.write(x0, y0 + size + 0.2, f'({letter}) {name or title}', 7.5)
        k.notes(x0, y0 - 0.25, lines, size=7)
        if kind == 'matrix':
            k.draw(self.base, f'0.9p,{DARK}', at)
            self.inset(x0, y0, **{name: how[name] for name in ('closing', 'opening', 'halo') if name in how})
        elif kind == 'gas':
            k.draw(self.base, f'3p,{STATE_GAS}', at)
            k.draw(self.base, f'0.9p,{SLOW[5] if how["soft"] else DARK}', at)
        else:
            k.draw(self.base, f'0.9p,{DARK}', at, np.setdiff1d(np.arange(50), self.gone) if how.get('close') else None)
            if how.get('close'):
                k.draw(self.base, f'1.5p,{FAST[5]}', at, self.gone)
            if how.get('new'):
                sticks, count = how['new']
                k.draw(getattr(self, sticks), f'1.5p,{SLOW[5]}', at, None if count is None else np.arange(count))
            if how.get('patch'):
                k.circle(x0 + self.spot[0], y0 + self.spot[1], self.reach, pen=f'0.7p,{INK},3_2')
        k.box(x0, y0, x0 + size, y0 + size, fill=None, pen=f'0.6p,{INK}')

    def scale(self, x0, y0):
        """縮尺：クラックの長さと，3 つの帯域の S波の波長．"""
        c, k, size, unit = self.c, self.k, self.size, self.unit
        c.write(x0, y0 + size + 0.2, 'Scale of the boxes', 7.5)
        waves = [2 * 0.3 / float(r['length_over_wavelength']) * unit for r in read('size.csv') if np.isclose(float(r['half_length']), 0.3)]
        k.line([x0, x0 + 2 * unit], [y0 + size - 0.2, y0 + size - 0.2], f'1.6p,{DARK}')
        c.write(x0 + 0.72, y0 + size - 0.2, 'crack length 2', 7)
        c.write(x0, y0 + size - 0.62, 'S wavelength:', 7)
        for j, (length, text) in enumerate(zip(waves, ('low band', 'middle band', 'high band'))):
            y = y0 + size - 0.98 - 0.36 * j
            k.line([x0, x0 + length], [y, y], f'1.6p,{INK}')
            c.write(x0 + 0.72, y, text, 7)
        k.notes(x0, y0 + 0.4, ('box side 22.4;', '50 cracks: density 0.1'), size=7)


def states_figure():
    """波の計算で比べた状態の一覧．1 つの状態に 1 つの箱．"""
    c = Canvas(17.0, 11.6)
    s = StateBoxes(c)
    k, size = s.k, s.size
    step, left = 2.77, 0.3
    rows = (7.2, 2.55)
    # 上段：基準，母岩の微小亀裂が変わる 4 つ，ガスが柔らかくなる 1 つ．下段：クラックが変わる 4 つと，短いクラックが現れる 1 つ
    for col, key in enumerate(('base', 'close10', 'open2', 'open10', 'wet11', 'gasC08')):
        s.box(key, left + col * step, rows[0], 'abcdef'[col])
    for col, key in enumerate(('add2', 'add10', 'remove10', 'addlocal', 'addsmall')):
        s.box(key, left + col * step, rows[1], 'ghijk'[col])
    s.scale(left + 5 * step, rows[1])

    def group(first, last, row, text):                    # 群の見出し
        xa, xb, y = left + first * step, left + last * step + size, rows[row] + size + 0.5
        k.line([xa, xb], [y, y], f'0.5p,{GREY}')
        c.write(xa, y + 0.2, text, 8)

    group(0, 0, 0, 'Reference')
    group(1, 4, 0, 'The microcracks of the matrix change (not solved one by one)')
    group(5, 5, 0, 'The gas softens')
    group(0, 3, 1, 'Wavelength-scale cracks appear or close (solved one by one)')
    group(4, 4, 1, 'Shorter cracks appear')

    c.write(left, 11.22, 'States compared in the wave calculations: what changes from the base state', 9, bold=True)
    c.key(left, 1.05, 'cracks that stay', pen=f'1.1p,{DARK}', length=0.6, size=7.5)
    c.key(left + 3.0, 1.05, 'appear, or soften: slower', pen=f'1.5p,{SLOW[5]}', length=0.6, size=7.5)
    c.key(left + 7.3, 1.05, 'close: faster expected', pen=f'1.5p,{FAST[5]}', length=0.6, size=7.5)
    c.key(left + 11.2, 1.05, 'liquid inside', pen=f'3p,{STATE_LIQUID}', length=0.6, size=7.5)
    c.key(left + 14.0, 1.05, 'gas inside', pen=f'3p,{STATE_GAS}', length=0.6, size=7.5)
    c.key(left, 0.62, 'matrix slower', band=SLOW[1], length=0.6, size=7.5)
    c.key(left + 3.0, 0.62, 'matrix faster', band=FAST[1], length=0.6, size=7.5)
    c.key(left + 7.3, 0.62, 'patch of (j)', pen=f'0.7p,{INK},3_2', length=0.6, size=7.5)
    c.write(left + 11.2, 0.62, 'circle: microcracks, enlarged (not to scale)', 7.5)
    c.write(left, 0.22, 'The long cracks are drawn to scale and in proportion.  The microcracks are a hundredth of their length: shown by the matrix colour.', 7.5)
    save(c, 'states')


def states_micro_figure():
    """「波の計算：微小亀裂の開閉」の条件．基準の状態と，母岩の微小亀裂が変わる 4 つの状態（一覧の図と同じ絵）．"""
    c = Canvas(17.0, 6.8)
    s = StateBoxes(c)
    step, left, y0 = 2.77, 0.3, 2.95
    for col, key in enumerate(('base', 'close10', 'open2', 'open10', 'wet11')):
        s.box(key, left + col * step, y0, 'abcde'[col])
    s.scale(left + 5 * step, y0)
    c.write(left, 6.42, 'The microcracks of the matrix open or close: four changes from the base state', 9, bold=True)
    c.key(left, 1.45, 'wavelength-scale cracks: the same 500 in every state', pen=f'1.1p,{DARK}', length=0.6, size=7.5)
    c.key(left + 8.6, 1.45, 'matrix slower', band=SLOW[1], length=0.6, size=7.5)
    c.key(left + 11.6, 1.45, 'matrix faster', band=FAST[1], length=0.6, size=7.5)
    c.key(left, 1.02, 'new microcracks', pen=f'1.5p,{SLOW[5]}', length=0.6, size=7.5)
    c.key(left + 3.3, 1.02, 'microcracks that close', pen=f'1.5p,{FAST[5]}', length=0.6, size=7.5)
    c.key(left + 7.4, 1.02, 'liquid inside', pen=f'3p,{STATE_LIQUID}', length=0.6, size=7.5)
    c.write(left + 10.2, 1.02, 'circle: microcracks, enlarged (not to scale)', 7.5)
    c.write(left, 0.6, 'The microcracks are a hundredth as long as the dark cracks and are not solved one by one: they set the speeds of the matrix.', 7.5)
    c.write(left, 0.22, '(e) starts from liquid-filled microcracks of density 0.10, not from the dry base state.', 7.5)
    save(c, 'states_micro')


def states_cracks_figure():
    """「波の計算：波長と同程度の亀裂の出現と閉鎖」の条件．基準の状態と，クラックが現れるか閉じる 4 つの状態（一覧の図と同じ絵）．"""
    c = Canvas(17.0, 6.4)
    s = StateBoxes(c)
    step, left, y0 = 2.77, 0.3, 2.55
    for col, key in enumerate(('base', 'add2', 'add10', 'remove10', 'addlocal')):
        s.box(key, left + col * step, y0, 'abcde'[col])
    s.scale(left + 5 * step, y0)
    c.write(left, 6.02, 'Wavelength-scale cracks appear or close: four changes from the base state', 9, bold=True)
    c.key(left, 1.05, 'cracks that stay', pen=f'1.1p,{DARK}', length=0.6, size=7.5)
    c.key(left + 3.0, 1.05, 'new cracks: slower', pen=f'1.5p,{SLOW[5]}', length=0.6, size=7.5)
    c.key(left + 6.4, 1.05, 'cracks that close: faster expected', pen=f'1.5p,{FAST[5]}', length=0.6, size=7.5)
    c.key(left + 11.6, 1.05, 'patch of (e)', pen=f'0.7p,{INK},3_2', length=0.6, size=7.5)
    c.write(left, 0.62, 'New and closing cracks are dry, of half-length 1 and of random directions, like the other 500; all are solved one by one.', 7.5)
    c.write(left, 0.22, 'Drawn to scale and in proportion (a tenth of the true numbers).  The microcracks of the matrix (circle in (a)) stay the same.', 7.5)
    save(c, 'states_cracks')


def states_gas_figure():
    """「波の計算：亀裂の中のガスが柔らかくなる場合」の条件．前（C = 1）と後（C = 0.8），ガス入りのクラック 1 本の模式図．"""
    c = Canvas(17.0, 6.4)
    s = StateBoxes(c)
    k = s.k
    step, left, y0 = 2.77, 0.3, 2.55
    s.box('gasC10', left, y0, 'a')
    s.box('gasC08', left + step, y0, 'b', name='After: softer gas')
    # (c) ガス入りのクラック 1 本
    x0 = left + 2 * step + 0.2
    c.write(x0, y0 + s.size + 0.2, '(c) One gas-filled crack (sketch)', 7.5)
    cx, cy = x0 + 1.5, y0 + 1.55
    lens(k, cx, cy, 2.7, 0.46, fill=STATE_GAS)
    spring(k, cx - 0.15, cy - 0.2, cy + 0.2)
    k.arrow(cx - 0.6, cy + 0.27, cx - 0.6, cy + 0.68, pen=f'0.8p,{INK}')
    k.arrow(cx - 0.6, cy - 0.27, cx - 0.6, cy - 0.68, pen=f'0.8p,{INK}')
    k.arrow(cx + 0.3, cy + 0.38, cx + 0.95, cy + 0.38, pen=f'0.8p,{INK}')
    k.arrow(cx + 0.95, cy - 0.38, cx + 0.3, cy - 0.38, pen=f'0.8p,{INK}')
    k.notes(x0 + 3.2, cy + 0.5, ('opening is resisted', 'like a spring of', 'stiffness C;', 'slip is free'), size=7)
    k.notes(x0, y0 - 0.25, ('C = (bulk modulus of the gas / rigidity of the rock) @~\\264@~', '(length of the crack / its thickness).  C falls by a fifth when', 'the cracks get 25 % thicker or the gas a fifth softer.'), size=7)
    s.scale(left + 5 * step, y0)
    c.write(left, 6.02, 'The gas in the cracks softens: the spring of all 500 cracks weakens by a fifth', 9, bold=True)
    c.key(left, 1.05, 'cracks before', pen=f'1.1p,{DARK}', length=0.6, size=7.5)
    c.key(left + 2.8, 1.05, 'cracks with the softer gas: slower', pen=f'1.5p,{SLOW[5]}', length=0.6, size=7.5)
    c.key(left + 8.2, 1.05, 'gas inside', pen=f'3p,{STATE_GAS}', length=0.6, size=7.5)
    c.write(left, 0.62, 'Only this calculation has no microcracks in the matrix (white).  Positions, lengths and directions of the 500 cracks do not change.', 7.5)
    c.write(left, 0.22, 'Drawn to scale (a tenth of the true number).  In (c), vertical arrows: opening; horizontal arrows: slip.', 7.5)
    save(c, 'states_gas')


def size_concept_figure():
    """大きさの違うクラックを同じ密度だけ加える計算の条件．(a) 基準の状態，(b) 微小亀裂，(c) 半長 0.3，(d) 半長 1 のクラックが加わる．

    クラックの配置は，計算に使ったものの一部（震源のまわりの 28 × 28 の範囲）を同じ縮尺で描く．微小亀裂（長さ 0.02）は 1 本ずつ
    描けないので，母岩の色を変え，丸の中に拡大した模式図を置く．
    """
    import model

    base = model.base_cracks()
    short, long = model.short_cracks(), model.new_cracks(model.EXTRA)
    reach, size = 14.0, 3.8
    scale = size / (2 * reach)
    wavelengths = [2 * 0.3 / float(r['length_over_wavelength']) for r in read('size.csv') if np.isclose(float(r['half_length']), 0.3)]
    c = Canvas(17.0, 8.5)
    fig = c.fig
    k = Sketch(c, 5)
    bottom, lefts = 3.0, [0.45 + i * (size + 0.3) for i in range(4)]
    panels = (('(a) Base state', None, None, ('500 dry cracks, half-length 1;', 'microcracks in the matrix')),
              ('(b) Added: microcracks', None, SLOW[0], ('500 000 cracks, half-length 0.01:', 'length / S wavelength 0.004@~\\055@~0.015')),
              ('(c) Added: short cracks', short, None, ('556 cracks, half-length 0.3:', 'length / S wavelength 0.12@~\\055@~0.46')),
              ('(d) Added: wavelength-scale', long, None, ('50 cracks, half-length 1:', 'length / S wavelength 0.38@~\\055@~1.5')))
    turn = np.linspace(0, 2 * np.pi, 181)
    for left, (title, extra, tint, lines) in zip(lefts, panels):
        c.move(left, bottom)
        view = dict(region=[-reach, reach, -reach, reach], projection=f'X{size}c/{size}c')
        fig.basemap(frame=['wsne'], **view)
        if tint:
            fig.plot(x=[-reach, reach, reach, -reach], y=[-reach, -reach, reach, reach], fill=tint, **view)
        fig.plot(x=12.0 * np.cos(turn), y=12.0 * np.sin(turn), pen=f'0.4p,{INK},1_1.5', **view)
        xs, zs = segments(base.x, base.z, base.angle, base.half_length)
        fig.plot(x=xs, y=zs, pen='0.7p,#8d8c88', **view)
        if extra is not None:
            xs, zs = segments(*extra)
            fig.plot(x=xs, y=zs, pen=f'1.2p,{SLOW[5]}', **view)
        fig.plot(x=[0], y=[0], style='a0.28c', fill=INK, pen='0.3p,white', **view)
        fig.basemap(frame=['wsne'], **view)
        heading(fig, title)
        k.notes(left, bottom - 0.3, lines, size=7)
    # (b) の丸：微小亀裂を拡大した模式図
    cx, cy, r = lefts[1] + size - 0.78, bottom + 0.78, 0.66
    fig.plot(x=[cx], y=[cy], style=f'c{2 * r}c', fill='white', pen=f'0.6p,{INK}', **c.page())
    inside = lambda spot: np.hypot(spot[0] - cx, spot[1] - cy) < r - 0.12
    old = k.scatter(20, [cx - r, cy - r], [cx + r, cy + r], 0.17, inside)
    k.sticks(old, 0.07, f'0.7p,{FAINT}')
    new = k.scatter(2, [cx - r, cy - r], [cx + r, cy + r], 0.3, lambda spot: inside(spot) and np.all(np.hypot(*(old - spot).T) > 0.16))
    k.sticks(new, 0.07, f'1.2p,{SLOW[5]}')
    c.write(cx - r - 0.08, cy - r + 0.12, 'enlarged sketch', 6.5, 'MR', fill=SLOW[0])
    # 波長の物差し（パネルと同じ縮尺）
    x = 0.45
    c.write(x, 1.78, 'S wavelength, at the scale of the panels:', 7.5)
    x += 5.35
    for name, value in zip(('low band', 'middle band', 'high band'), wavelengths):
        k.line([x, x + value * scale], [1.78, 1.78], f'1.6p,{INK}')
        c.write(x + value * scale + 0.12, 1.78, name, 7.5)
        x += value * scale + 2.1
    c.key(0.45, 1.38, 'cracks of the base state', pen='0.9p,#8d8c88', length=0.6, size=7.5)
    c.key(4.6, 1.38, 'added cracks', pen=f'1.4p,{SLOW[5]}', length=0.6, size=7.5)
    c.key(7.4, 1.38, '', style='a0.26c', fill=INK, length=0.4)
    c.write(7.95, 1.38, 'source', 7.5)
    c.key(9.4, 1.38, 'receivers at distance 12', pen=f'0.5p,{INK},1_1.5', length=0.6, size=7.5)
    c.write(0.45, 0.94, 'The added crack density is the same in (b), (c) and (d): 0.00995, that of 50 cracks of half-length 1.', 7.5)
    c.write(0.45, 0.58, '(b) is not solved crack by crack: the microcracks only lower the wave speeds of the matrix (shaded).', 7.5)
    c.write(0.45, 0.22, 'Length / S wavelength is given from the centre of the low band to the centre of the high band.', 7.5)
    c.write(0.45, bottom + size + 0.75, 'Cracks of one density and three lengths are added to the base state (part of the layouts used, to scale)', 9, bold=True)
    save(c, 'size_concept')


CHECK_ZOOMS = ((9.0, 20.0), (40.0, 51.0))


def size_check_figure(source='couple'):
    """半長 0.3 のクラック 556 本が現れる計算（base → addsmall）の波形と，相関の低下の時間変化．

    左：距離 12 の観測点 1 つの横成分．3 つの帯域．黒が前，橙が後．左の列は直達 S波のまわり，右の列は遅い経過時間．
    右：-ln(相関) と経過時間．印が測定（窓ごと，3 つの震源と距離 12，18 の平均），線が見積もり（経過時間に比例）．
    """
    import measure
    import model

    pair = ('base', 'addsmall')
    check = measure.read(HERE / 'size_check.csv')
    rate = {r['band']: float(r['rate_scatter']) + float(r['rate_drift']) for r in read('size.csv') if np.isclose(float(r['half_length']), 0.3)}
    d = np.load(model.path_of('base'))
    azimuth = np.radians(sf.shown_receivers()['B'])
    on = np.flatnonzero(d['ring'] == 1)
    b = on[np.argmin(np.abs(np.angle(np.exp(1j * (np.arctan2(d['z'][on], d['x'][on]) - azimuth)))))]
    bands = ('low', 'middle', 'high')
    c = Canvas(17.0, 8.6)
    fig = c.fig
    left, width, gap, row, top = 0.5, 4.5, 0.35, 2.05, 7.55
    for i, band in enumerate(bands):
        time, a, angle, _ = measure.record(pair[0], band, source)
        after = measure.record(pair[1], band, source)[1]
        across = lambda w: -w[0, b] * np.sin(angle[b]) + w[1, b] * np.cos(angle[b])
        bottom = top - (i + 1) * row + 0.5
        for j, (lo, hi) in enumerate(CHECK_ZOOMS):
            inside = (time >= lo) & (time <= hi)
            peak = np.abs(across(a)[inside]).max()
            c.move(left + j * (width + gap), bottom)
            view = dict(region=[lo, hi, -1.5, 1.5], projection=f'X{width}c/1.3c')
            fig.basemap(frame=['wSrt', 'xa2f1' + ('+lTime' if i == len(bands) - 1 else '')], **view)
            fig.plot(x=time[inside], y=across(a)[inside] / peak, pen=f'1p,{INK}', **view)
            fig.plot(x=time[inside], y=across(after)[inside] / peak, pen=f'1p,{SLOW[5]}', **view)
            if j == 0:
                heading(fig, f'({"abc"[i]}) {band} band', 8.0, 0.06)
        pick = [r for r in check if (r['band'], r['source'], r['place']) == (band, source, 'all') and r['distance'] == 12.0
                and (r['start'], r['end']) == (40.0, 48.0)]
        note = f"lapse 40{MINUS}48: dv/v {pick[0]['dvv'] * 100:+.2f} %, correlation {pick[0]['correlation']:.2f}".replace('-', MINUS)
        c.write(left + 2 * width + gap, bottom + 1.3 + 0.17, note, 7, 'MR')
    c.write(left, top + 0.62, 'Transverse component at one receiver (distance 12), shear source.  Black: before.  Orange: after.', 7.5)
    c.write(left, top + 0.3, 'Left: around the direct S wave.  Right: late lapse time.  Each panel is scaled to its peak before the change.', 7.5)

    x0, y0, w, h = 11.55, 2.45, 4.9, 4.55
    c.move(x0, y0)
    view = dict(region=[10, 60, 0.01, 4], projection=f'X{w}cl/{h}cl')
    xt = sf.ticks((10, 20, 30, 40, 50, 60))
    yt = sf.ticks((0.01, 0.1, 1), minor=(0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 2, 3, 4))
    fig.basemap(frame=['WSne', f'x{xt}+llapse time', f'y{yt}+l@~\\055@~ln(correlation)'], **view)
    lapse = np.array([12.0, 20.0, 28.0, 36.0, 44.0, 52.0])
    for band in bands:
        fig.plot(x=[10, 60], y=[rate[band] * 10, rate[band] * 60], pen=f'1.1p,{BAND_SHADE[band]}', **view)
        value = []
        for t in lapse:
            rows = [r for r in check if r['band'] == band and r['place'] == 'all' and (r['start'], r['end']) == (t - 4, t + 4)]
            value.append(-np.log(np.mean([r['correlation'] for r in rows])))
        fig.plot(x=lapse, y=value, style=SIZE_WAVE[band], fill=CHECK_FILL, pen='0.5p,white', **view)
    for band, x, y in (('high band', 15.0, 1.9), ('middle band', 30.0, 0.2), ('low band', 30.0, 0.02)):
        fig.text(x=x, y=y, text=band, font=f'7p,{FONT},{INK}', justify='ML', **view)
    heading(fig, '(d) Loss of correlation against lapse time')
    c.key(x0, 1.05, 'wave calculation (per lapse window)', style='c0.2c', fill=CHECK_FILL, pen='0.5p,white', length=0.3, size=7.5)
    c.key(x0, 0.68, 'estimate: proportional to lapse time', pen=f'1.1p,{BAND_SHADE["middle"]}', length=0.5, size=7.5)
    c.write(left, 0.3, '556 dry cracks of half-length 0.3 appear among the 500 wavelength-scale cracks (base state): length / S wavelength 0.12, 0.23, 0.46.', 7.5)
    save(c, 'size_check')



DRAWINGS = {'concept': concept_figure, 'sensitivity': sensitivity_figure, 'source': source_figure, 'layout': layout_figure,
            'waves': waves_figure, 'summary': summary_figure, 'patch': patch_figure, 'size': size_figure, 'healing': healing_figure,
            'rayleigh': rayleigh_figure, 'size_concept': size_concept_figure, 'size_check': size_check_figure,
            'states': states_figure, 'need_concept': need_concept_figure, 'closure_concept': closure_concept_figure,
            'source_concept': source_concept_figure, 'healing_concept': healing_concept_figure,
            'rayleigh_concept': rayleigh_concept_figure, 'surface_concept': surface_concept_figure,
            'surface_layout': surface_layout_figure, 'surface_waves': surface_waves_figure, 'surface_result': surface_result_figure,
            'states_micro': states_micro_figure, 'states_cracks': states_cracks_figure, 'states_gas': states_gas_figure}

if __name__ == '__main__':
    for name in sys.argv[1:] or DRAWINGS:
        DRAWINGS[name]()
