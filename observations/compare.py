"""火山で観測された輸送平均自由行程と，P波と S波の減衰の比を，理論と比べる．

    python3 -m observations.compare table        # 観測を説明するのに必要なクラックの密度と長さ
    python3 -m observations.compare table --disc # 同じ表を，3 次元（円盤状のクラック）の理論値で作る．散乱係数の比も出す
    python3 -m observations.compare variations   # ガスの硬さ，長さの分布，並び方による違いと，粘性による吸収
    python3 -m observations.compare figure       # docs/figures/ に図を書く

観測値は mean_free_path.csv と attenuation_ratio.csv にある．理論値は theory_grid.py の表（向きがランダムで
長さの揃ったクラック．2 次元と，円盤状のクラックの 3 次元）を使う．波長は，観測された速度（クラックを含む媒質の
速度）÷ 周波数とする．図は 2 次元の理論値で描く．
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from observations.theory_grid import DENSITY, FILLINGS, KA, KA_DISC, UNIT, load
from validation.limits import long_wave, short_wave

HERE = Path(__file__).parent
FIGURES = HERE.parent / 'docs' / 'figures'
NUMBERS = ('freq_low', 'freq_high', 'length_low', 'length_high', 'velocity', 'ratio_low', 'ratio_high')
TESTED = 0.4                                    # 直接計算で確かめた密度の上限（2 次元）
CONNECTED = 0.3                                 # 円盤が互いにつながり始める密度の上の端（3 次元．Saenger ほか 2004 の引用）
CONVERSION_SITE = '浅間'                        # P波と S波の変換を含む解析（Yamamoto & Sato 2010）のある場所


def read(name):
    with open(HERE / name, encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key in NUMBERS:
            if key in row:
                row[key] = float(row[key]) if row[key] else None
    return rows


class Cracks:
    """長さの揃ったクラックの S波の輸送平均自由行程（表の補間）．長さの単位は半長，波長は媒質の中の値．"""

    def __init__(self, table, limit=TESTED, ka=KA):
        self.limit = limit                                          # fit で探す密度の上限
        self.reach = ka[None, :] / table['velocity_S']              # 媒質の中の S波の波数 × 半長
        self.transport = table['transport_S']                       # 輸送平均自由行程 ÷ 半長
        self.slowdown = table['velocity_S']                         # 媒質の速度 ÷ 母岩の速度
        in_wavelengths = self.transport * self.reach / (2 * np.pi)
        best = in_wavelengths.argmin(1)
        rows = np.arange(len(DENSITY))
        self.shortest = in_wavelengths[rows, best]                  # 密度ごとの，輸送平均自由行程 ÷ 波長 の下限
        self.best_length = self.reach[rows, best] / np.pi           # そのときの クラック長 ÷ 波長

    def at(self, density, reach):
        """密度と（波数 × 半長）での (輸送平均自由行程 ÷ 半長, 速度の比)．どちらも表の範囲内で使う．"""
        reach = np.atleast_1d(np.asarray(reach, float))
        length = np.array([np.interp(np.log(reach), np.log(r), np.log(t)) for r, t in zip(self.reach, self.transport)])
        speed = np.array([np.interp(np.log(reach), np.log(r), s) for r, s in zip(self.reach, self.slowdown)])
        pick = lambda values: np.array([np.interp(np.log(density), np.log(DENSITY), v) for v in values.T])
        return np.exp(pick(length)), pick(speed)

    def lowest_density(self, in_wavelengths):
        """輸送平均自由行程 ÷ 波長 がこの値になりうる最小の密度．表の範囲を超えるときは，密度に反比例すると
        して外へ延ばす（確かめていない範囲）．"""
        product = self.shortest * DENSITY
        if in_wavelengths < self.shortest[-1]:
            return product[-1] / in_wavelengths
        if in_wavelengths > self.shortest[0]:
            return product[0] / in_wavelengths
        return float(np.exp(np.interp(-np.log(in_wavelengths), -np.log(self.shortest), np.log(DENSITY))))

    def fit(self, freq, length, velocity, tolerance=0.2):
        """観測（周波数，輸送平均自由行程，速度）に合う，長さの揃ったクラックの半長と密度．

        半長を決めるごとに最もよく合う密度を探し，対数の差の最大値が tolerance 以下になる組を返す．
        戻り値は (半長, 密度, 差の最大値) の配列．合う組がなければ空．
        """
        freq, length = np.asarray(freq, float), np.asarray(length, float)
        found = []
        densities = np.geomspace(DENSITY[0], self.limit, 61)
        for half in np.geomspace(0.02, 3.0, 90) * velocity / freq.min():
            reach = 2 * np.pi * freq * half / velocity
            if reach.max() > self.reach[:, -1].min() or reach.min() < self.reach[:, 0].max():
                continue                                            # 表の範囲の外
            model = np.array([self.at(d, reach)[0] for d in densities]) * half
            misfit = np.abs(np.log(model / length)).max(1)
            i = misfit.argmin()
            if misfit[i] <= tolerance:
                found.append((half, densities[i], misfit[i]))
        return np.array(found).reshape(-1, 3)


def sites(rows):
    """速度の分かっている S波の観測を，場所ごとにまとめる．"""
    grouped = {}
    for row in rows:
        if row['group'] == 'volcano' and row['wave'] == 'S' and row['velocity']:
            grouped.setdefault(row['site'], []).append(row)
    return grouped


def points(group, end='middle'):
    """場所ごとの観測を，(周波数, 輸送平均自由行程, 速度) の点にする．帯域で与えられた値は両端に置く．

    値に幅があるとき，end が 'middle' なら幅の中ほど（相乗平均），'low' なら短い方，'high' なら長い方を使う．
    """
    freq, length = [], []
    for row in group:
        value = {'middle': (row['length_low'] * row['length_high']) ** 0.5,
                 'low': row['length_low'], 'high': row['length_high']}[end]
        for f in sorted({row['freq_low'], row['freq_high']}):
            freq.append(f)
            length.append(value)
    return np.array(freq), np.array(length), group[0]['velocity']


def table(discs=False):
    tables = load(discs)
    rows = read('mean_free_path.csv')
    limit, ka = (CONNECTED, KA_DISC) if discs else (TESTED, KA)
    if discs:
        print('3 次元（円盤状のクラック）の理論値．密度は半径の 3 乗の和 ÷ 体積，クラック長は直径')
    inside = DENSITY <= limit + 1e-9
    print(f'輸送平均自由行程 ÷ 波長 の下限 × 密度（密度 0.02–{limit:g} での範囲）と，そのときの クラック長 ÷ 波長')
    for name, t in tables.items():
        c = Cracks(t, limit, ka)
        product, best = (c.shortest * DENSITY)[inside], c.best_length[inside]
        print(f'  {name:12s} {product.min():.3f}–{product.max():.3f}   {best.min():.2f}–{best.max():.2f}')
    print()
    if discs:
        print(f'観測を説明するのに必要な密度の下限（最も不利な周波数で決まる）．* は円盤が互いにつながり始める密度（{limit} 程度まで）')
        print('を超える値．3 次元の理論は，多数のクラックの直接計算とは比べていない．')
    else:
        print('観測を説明するのに必要な密度の下限（最も不利な周波数で決まる）．* は確かめた範囲（0.4 まで）の外．')
    print('かっこの中は，観測値の幅の両端を使った場合')
    print(f"{'':24s}{'周波数 Hz':>10s} {'ℓ* m':>10s} {'ℓ*/波長':>11s} {'波数×ℓ*':>8s}  " + '  '.join(f'{n:>22s}' for n in tables))
    for site, group in sites(rows).items():
        freq, length, velocity = points(group)
        in_wavelengths = length * freq / velocity
        need = {}
        for end in ('middle', 'high', 'low'):
            f, value, _ = points(group, end)
            need[end] = [max(Cracks(t, limit, ka).lowest_density(x) for x in value * f / velocity)
                         for t in tables.values()]
        mark = '≦' if group[0]['bound'] == 'upper' else ' '
        print(f"{site:22s}{freq.min():5g}–{freq.max():<4g} {mark}{length.min():5.0f}–{length.max():<5.0f}"
              f" {in_wavelengths.min():5.2f}–{in_wavelengths.max():<5.2f} {2 * np.pi * in_wavelengths.min():7.1f}  "
              + '  '.join(f"{n:7.3f}{'*' if n > limit else ' '} ({a:.2f}–{b:.2f})"
                          for n, a, b in zip(need['middle'], need['high'], need['low'])))
    print()
    print('長さの揃ったクラックで，すべての周波数の値に合う最も短いクラックと，そのときの密度（対数の差が 0.2 以下，')
    print(f'密度は {limit} まで）．これより長いクラックでも，密度を長さにほぼ比例して増やせば合う')
    fitted = {}
    for site, group in sites(rows).items():
        if group[0]['bound'] == 'upper':
            continue
        freq, length, velocity = points(group)
        for name, t in tables.items():
            c = Cracks(t, limit, ka)
            found = c.fit(freq, length, velocity)
            if not len(found):
                print(f'{site:22s}{name:12s} 合う組がない')
                continue
            first = found[found[:, 0].argmin()]
            speed = c.at(first[1], 2 * np.pi * freq.min() * first[0] / velocity)[1][0]
            fitted[site, name] = (2 * first[0], first[1], velocity / speed)
            print(f'{site:22s}{name:12s} クラック長 {2 * first[0]:4.0f} m 以上（最も長い波長の {2 * first[0] * freq.min() / velocity:.2f} 倍），'
                  f'密度 {first[1]:.2f}，S波速度は母岩の {speed:.2f} 倍')
    if discs:
        conversion({name: fitted[CONVERSION_SITE, name] for name in tables if (CONVERSION_SITE, name) in fitted})


def conversion(cracks, freqs=(8.0, 11.3, 16.0)):
    """浅間で求められた散乱係数の比（Yamamoto & Sato 2010 の要旨）にあたる量を，3 次元の理論で求める．

    cracks は，中身の名前ごとの（直径 m，密度，母岩の S波速度 m/s）．上の表で観測の輸送平均自由行程に合った最も短い
    クラックを使う．散乱係数は，波が単位距離を進む間に散乱される割合で，すべての散乱角を足した値と，散乱角が
    30° を超える分だけの値を出す（前方への散乱は，等方的な散乱を仮定した解析では散乱として数えられにくい）．
    """
    from crackscatter import Family, Rock, disc
    print()
    print(f'{CONVERSION_SITE}の {freqs[0]:g}–{freqs[-1]:g} Hz での散乱係数の比．観測は P→S，S→S とも P→P の約 3 倍（要旨）．')
    print('かっこの中は，散乱角が 30° を超える分だけで比べた値')
    print(f"{'':12s}{'直径 m':>8s} {'密度':>5s}  {'P→S ÷ P→P':>24s}  {'S→S ÷ P→P':>24s}")
    for name, (length, density, vs) in cracks.items():
        result = disc.energy_transport(Rock(vs * UNIT.vp, vs, 2300.0), Family(density, length, FILLINGS[name]),
                                       np.array(freqs))
        step = result.angle[1] - result.angle[0]
        ratios = []
        for part in (result.pattern, result.pattern * (result.angle > np.radians(30))):
            g = part.sum(-1) * step                                   # (周波数, 入る波, 出る波)
            ratios.append((g[:, 0, 1] / g[:, 0, 0], g[:, 1, 1] / g[:, 0, 0]))
        (ps, ss), (ps_wide, ss_wide) = ratios
        print(f'{name:12s}{length:6.0f} {density:7.2f}  '
              f'{ps.min():5.1f}–{ps.max():<4.1f} ({ps_wide.min():.1f}–{ps_wide.max():.1f})   '
              f'{ss.min():5.1f}–{ss.max():<4.1f} ({ss_wide.min():.1f}–{ss_wide.max():.1f})')


def variations():
    """ガスの硬さ，長さの分布，並び方を変えたときの S波の輸送平均自由行程と，中身の粘性による吸収．"""
    import warnings

    from crackscatter import (Family, Fluid, FluidFilled, KawaharaYamashita, PowerLaw, arrangement_effect,
                              coherent_wave, energy_transport, random_cracks)
    warnings.simplefilter('ignore')
    density, freq = 0.2, KA / (2 * np.pi)
    print('ガスの硬さ C =（ガスの体積弾性率 ÷ 岩石の剛性率）×（クラック長 ÷ 開口）．クラック長は 2，密度 0.2')
    print('     C   輸送平均自由行程÷波長 の下限×密度   そのときの クラック長÷波長   P波とS波の減衰の比')
    for stiffness in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
        family = Family(density, 2.0, FluidFilled(Fluid(stiffness, 1e-3), aperture=2.0, flow=False))
        spread, wave = energy_transport(UNIT, family, freq), coherent_wave(UNIT, family, freq)
        reach = KA / (spread.S.velocity / UNIT.vs)
        in_wavelengths = spread.S.transport_mean_free_path * reach / (2 * np.pi)
        i, ratio = in_wavelengths.argmin(), wave.P.qinv / wave.S.qinv
        print(f'  {stiffness:5.1f}   {density * in_wavelengths[i]:19.3f}   {reach[i] / np.pi:23.2f}   {ratio.min():10.2f}–{ratio.max():.2f}')
    print()
    print('クラックの長さの分布（空のクラック）．最も長いクラックを 2 とし，本数が長さの -3 乗に比例する分布と比べる')
    freq = np.geomspace(0.1, 1.6, 9)
    for shortest in (2.0, 0.2, 0.02):
        length = 2.0 if shortest == 2.0 else PowerLaw(shortest, 2.0, 3.0)
        spread = energy_transport(UNIT, Family(density, length, FILLINGS['空']), freq)
        wavelength = spread.S.velocity / freq
        name = '長さが揃っている' if shortest == 2.0 else f'長さ {shortest:g}–2 に分布'
        print(f'  {name}')
        print('    最長のクラック ÷ 波長     ' + ' '.join(f'{v:6.2f}' for v in 2.0 / wavelength))
        print('    輸送平均自由行程 ÷ 波長   ' + ' '.join(f'{v:6.2f}' for v in spread.S.transport_mean_free_path / wavelength))
        print('    輸送平均自由行程          ' + ' '.join(f'{v:6.2f}' for v in spread.S.transport_mean_free_path))
    print()
    print('交わらないように並べたときの，輸送平均自由行程 ÷ 波長 × 密度（空のクラック）．配置の効果の見積もりは，')
    print('波長がクラック長の 2 倍以上（波数 × 半長が 1.5 以下）で使える')
    reach = np.array([0.7, 0.85, 1.0, 1.15, 1.3, 1.5])
    freq, side = reach / (2 * np.pi), 10 * 2 * np.pi / reach.min()
    print('  密度   母岩の S波の波数 × 半長 ' + ' '.join(f'{v:6.2f}' for v in reach) + '   最小')
    for density in (0.1, 0.2, 0.4):
        family, box = Family(density, 2.0, FILLINGS['空']), (0, side, 0, side)
        layouts = [random_cracks(family, box, seed=seed) for seed in range(6)]
        effect = arrangement_effect(UNIT, family, freq, layouts, box)
        for name, spread in (('無関係に散らばる', energy_transport(UNIT, family, freq)),
                             ('交わらない      ', energy_transport(UNIT, family, freq, arrangement=effect))):
            value = density * spread.S.transport_mean_free_path * freq / spread.S.velocity
            print(f'  {density:4.1f}   {name}      ' + ' '.join(f'{v:6.3f}' for v in value) + f'   {value.min():.3f}')
    print()
    print('中身の粘性による吸収（開口の変わらない液体，密度 0.1）．σ =（粘性率 ÷ 開口）÷（岩石の密度 × S波速度）')
    print('       σ   吸収の距離 ÷ 輸送平均自由行程（S波の波数 × 半長が 0.3，1，3）')
    freq = np.array([0.3, 1.0, 3.0]) / (2 * np.pi)
    for sigma in (1e-6, 1e-3, 1e-2, 0.1, 1.0, 10.0):
        spread = energy_transport(UNIT, Family(0.1, 2.0, KawaharaYamashita(sigma)), freq)
        print(f'  {sigma:6.0e}   ' + ' '.join(f'{v:10.3g}' for v in spread.S.absorption_length / spread.S.transport_mean_free_path))


def figure():
    from crackscatter.plotting import INK, SERIES, SUBTLE, figure as new_figure
    FIGURES.mkdir(parents=True, exist_ok=True)
    tables = load()
    density_bounds(tables, new_figure, INK, SUBTLE)
    frequency_dependence(tables, new_figure, INK, SUBTLE, SERIES)
    attenuation_ratio(tables, new_figure, INK, SUBTLE, SERIES)


SHADES = ('#a9cbf3', '#6da7ea', '#257de0', '#0f4f9c')         # 密度の小さい方から（同じ色相で濃くする）
LABEL_AT = {                                                    # 場所の名前を書く位置（波長 m，長さ m，そろえ方）
    'メラピ': (63, 108, 'right'), 'ベスビオ': (88, 200, 'right'), '浅間': (67, 960, 'right'),
    '霧島・雲仙・磐梯・岩手': (270, 300, 'center'), 'ガレラス': (410, 640, 'left'),
    'デセプション島': (760, 950, 'left'), 'テネリフェ': (280, 4000, 'right'), 'エトナ': (300, 1750, 'center'),
}


def density_bounds(tables, new_figure, ink, subtle):
    """観測された輸送平均自由行程と波長．線は，クラックの密度ごとの下限．"""
    rows = read('mean_free_path.csv')
    fig, axes = new_figure(1, 2, (9.4, 4.9), sharey=True)
    wavelength = np.array([45.0, 1400.0])
    for ax, name, title in zip(axes, ('空', '液体'), ('空のクラック', '液体入りのクラック（開口が変化しない）')):
        cracks = Cracks(tables[name])
        limit = np.interp(TESTED, DENSITY, cracks.shortest) * wavelength
        ax.fill_between(wavelength, 10, limit, color='#f1f1f1', lw=0, zorder=0)
        for density, shade in zip((0.05, 0.1, 0.2, 0.4), SHADES):
            shortest = float(np.exp(np.interp(np.log(density), np.log(DENSITY), np.log(cracks.shortest))))
            ax.plot(wavelength, shortest * wavelength, color=shade, lw=1.8, zorder=2, label=f'密度 {density:g}')
        for site, group in sites(rows).items():
            xs, ys = [], []
            for row in group:
                short, long = row['velocity'] / row['freq_high'], row['velocity'] / row['freq_low']
                middle = (row['length_low'] * row['length_high']) ** 0.5
                if row['length_low'] != row['length_high']:
                    ax.plot([long, long], [row['length_low'], row['length_high']], color=ink, lw=1.0, zorder=3)
                if short != long:
                    ax.plot([short, long], [middle, middle], color=ink, lw=1.6, zorder=3)
                    if row['bound'] == 'upper':
                        for x in (short, long):
                            ax.annotate('', (x, middle / 1.45), (x, middle), zorder=3,
                                        arrowprops=dict(arrowstyle='-|>', color=ink, lw=1.0, mutation_scale=7))
                else:
                    xs.append(long)
                    ys.append(middle)
            if xs:
                ax.plot(xs, ys, '-o', color=ink, lw=1.0, ms=3.6, zorder=4)
            x, y, align = LABEL_AT[site]
            ax.annotate(site, (x, y), ha=align, va='center', fontsize=8, color=ink, zorder=5,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=0.8))
        ax.set(xscale='log', yscale='log', xlim=(45, 1400), ylim=(40, 7000), title=title,
               xlabel='S 波の波長（速度 ÷ 周波数）[m]')
        ticks = (50, 100, 200, 500, 1000)
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.annotate('密度 0.4 でも届かない', (1250, 52), ha='right', va='bottom', fontsize=8, color=subtle)
    ticks = (50, 100, 200, 500, 1000, 2000, 5000)
    axes[0].set_yticks(ticks, [str(t) for t in ticks])
    axes[0].set_ylabel('輸送平均自由行程 [m]')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=4,
               title='線：その密度のクラックで実現できる最短の輸送平均自由行程（黒は観測値，矢印は上限）')
    fig.savefig(FIGURES / 'volcano_density.png')


def frequency_dependence(tables, new_figure, ink, subtle, series):
    """メラピと浅間の観測値と，長さの揃ったクラックの理論値の周波数による変化．"""
    rows = read('mean_free_path.csv')
    grouped = sites(rows)
    cases = (('メラピ', 0.36, (130.0, 40.0)), ('浅間', 0.045, (150.0, 40.0)))
    fig, axes = new_figure(1, 2, (9.4, 4.4))
    freq = np.geomspace(3, 26, 80)
    cracks = Cracks(tables['空'])
    styles = (dict(color=series[0], lw=1.9), dict(color=series[1], lw=1.9))
    for ax, (site, density, lengths) in zip(axes, cases):
        group = grouped[site]
        velocity = group[0]['velocity']
        for crack_length, style in zip(lengths, styles):
            reach = 2 * np.pi * freq * (crack_length / 2) / velocity
            inside = reach <= cracks.reach[:, -1].min()
            model = cracks.at(density, reach[inside])[0] * crack_length / 2
            ax.plot(freq[inside], model, label=f'クラック長 {crack_length:.0f} m', **style)
        f = [row['freq_low'] for row in group]
        low, high = (np.array([row[k] for row in group]) for k in ('length_low', 'length_high'))
        middle = (low * high) ** 0.5
        ax.errorbar(f, middle, [middle - low, high - middle], fmt='o', color=ink, ms=5, elinewidth=1,
                    label='観測値（縦線は測線による幅）' if site == 'メラピ' else '観測値', zorder=4)
        ax.set(xscale='log', yscale='log', xlim=(3, 26), xlabel='周波数 [Hz]',
               title=f'{site}（空のクラック，密度 {density:g}，S 波速度 {velocity / 1000:g} km/s）')
        ticks = (4, 6, 8, 12, 16, 20)
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.legend(loc='upper right')
    axes[0].set_ylim(25, 3000)
    axes[1].set_ylim(150, 20000)
    for ax, ticks in zip(axes, ((50, 100, 200, 500, 1000, 2000), (200, 500, 1000, 2000, 5000, 10000))):
        ax.set_yticks(ticks, [str(t) for t in ticks])
    axes[0].set_ylabel('輸送平均自由行程 [m]')
    fig.savefig(FIGURES / 'volcano_frequency.png')


def attenuation_ratio(tables, new_figure, ink, subtle, series):
    """P波と S波の減衰の比：理論の範囲と観測値．"""
    rows = read('attenuation_ratio.csv')
    limits = {name: {d: (long_wave(d, key)['ratio'], short_wave(d, key)['ratio']) for d in (2, 3)}
              for name, key in (('空', 'dry'), ('液体', 'liquid'))}
    limits['ガス（C = 1）'] = {2: (limits['空'][2][1],)}                # 波長が短い極限では空と同じ
    colours = dict(zip(('空', '液体', 'ガス（C = 1）'), series))
    names = {'空': '空のクラック', 'ガス（C = 1）': 'ガス入り（C = 1）', '液体': '液体入り'}
    fig, ax = new_figure(size=(7.6, 6.6))
    labels, y, headings = [], 0, [(0, '理論（散乱による減衰，2 次元）')]
    for name, t in tables.items():
        values = np.r_[(t['qinv_P'] / t['qinv_S']).ravel(), limits[name][2]]
        ax.plot([values.min(), values.max()], [y, y], color=colours[name], lw=7, solid_capstyle='butt', zorder=3)
        for value, marker in zip(limits[name].get(3, ()), ('D', 's')):
            ax.plot(value, y, marker, ms=6, mfc='white', mec=ink, mew=1.1, zorder=4)
        labels.append(names[name])
        y -= 1
    separators = [y + 0.5]
    for group, heading in (('volcano', '火山・地熱地域（観測）'), ('crust', '地殻（観測）')):
        headings.append((y, heading))
        chosen = sorted((r for r in rows if r['group'] == group), key=lambda r: -(r['ratio_low'] * r['ratio_high']))
        for row in chosen:
            if row['ratio_low'] != row['ratio_high']:
                ax.plot([row['ratio_low'], row['ratio_high']], [y, y], color=ink, lw=1.6, zorder=3)
            else:
                ax.plot(row['ratio_low'], y, 'o', color=ink, ms=5, zorder=3)
            labels.append(row['site'])
            y -= 1
        separators.append(y + 0.5)
    ax.axvline(1, color=subtle, lw=1.0, ls=(0, (4, 3)), zorder=1)
    for s in separators[:-1]:
        ax.axhline(s, color='#c9c9c9', lw=0.8, zorder=1)
    for at, heading in headings:
        ax.annotate(heading, (0.205, at + 0.36), ha='left', va='center', fontsize=8, color=subtle)
    ax.set(xscale='log', xlim=(0.2, 4.2), ylim=(y + 0.4, 0.75),
           xlabel='P 波の減衰 ÷ S 波の減衰（Qp⁻¹/Qs⁻¹）．1 より大きいと P 波の方が強く減衰する')
    ticks = (0.25, 0.5, 1, 2, 4)
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks(-np.arange(len(labels)), labels)
    ax.minorticks_off()
    ax.grid(axis='y', visible=False)
    from matplotlib.lines import Line2D
    marks = [Line2D([], [], marker=m, ls='', ms=6, mfc='white', mec=ink, mew=1.1) for m in ('D', 's')]
    fig.legend(marks, ['3 次元の理論，波長が長い極限', '3 次元の理論，波長が短い極限'], loc='outside lower center', ncols=2)
    fig.savefig(FIGURES / 'volcano_attenuation_ratio.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=('table', 'variations', 'figure'))
    parser.add_argument('--disc', action='store_true', help='table を 3 次元（円盤状のクラック）の理論値で作る')
    chosen = parser.parse_args()
    if chosen.disc and chosen.action != 'table':
        parser.error('--disc は table でだけ使えます')
    if chosen.action == 'table':
        table(chosen.disc)
    else:
        {'variations': variations, 'figure': figure}[chosen.action]()
