"""図の共通設定（matplotlib が必要）．色は色覚の多様性に配慮した組を決まった順に使う．"""
import numpy as np

SERIES = ('#257de0', '#f47230', '#00b894')      # 青，橙，緑
INK, SUBTLE, GRID = '#191919', '#666666', '#e3e3e3'
JAPANESE_FONTS = ('Hiragino Sans', 'Yu Gothic', 'Noto Sans CJK JP', 'IPAexGothic')


def figure(rows=1, columns=1, size=(6.4, 4.2), **options):
    """白地に細い罫線の図を作り，(fig, axes) を返す．"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [name for name in JAPANESE_FONTS if name in installed][:1] + ['DejaVu Sans']
    plt.rcParams.update({
        'font.family': fonts,
        'font.size': 9, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left', 'text.color': INK,
        'axes.labelcolor': SUBTLE, 'xtick.color': SUBTLE, 'ytick.color': SUBTLE, 'axes.edgecolor': GRID,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
        'grid.linewidth': 0.6, 'axes.axisbelow': True, 'xtick.major.size': 0, 'ytick.major.size': 0,
        'xtick.minor.size': 0, 'ytick.minor.size': 0, 'lines.linewidth': 1.6, 'lines.solid_capstyle': 'round',
        'legend.frameon': False, 'axes.unicode_minus': False, 'savefig.dpi': 200, 'figure.facecolor': 'white',
    })
    return plt.subplots(rows, columns, figsize=size, layout='constrained', **options)


def label_ends(ax, x, values, names, spacing=11.0):
    """線の右端に名前を書く．近い線どうしでは，文字が重ならないように上下へずらす（spacing はポイント）．"""
    scale = 72 / ax.figure.dpi
    ax.figure.canvas.draw()
    height = ax.transData.transform([(x, v) for v in values])[:, 1] * scale
    order = np.argsort(height)
    placed = height[order].copy()
    for _ in range(100):
        overlap = spacing - np.diff(placed)
        if (overlap <= 1e-6).all():
            break
        shift = np.maximum(overlap, 0) / 2
        placed[1:] += shift
        placed[:-1] -= shift
    for i, y in zip(order, placed):
        ax.annotate(names[i], (x, values[i]), xytext=(6, y - height[i]), textcoords='offset points', va='center')
