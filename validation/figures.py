"""理論と直接計算を比べる図．validation.dense_media figure から呼ばれる．"""
from pathlib import Path

import numpy as np

from crackscatter import Family, coherent_wave
from crackscatter.plotting import INK, SERIES, SUBTLE, figure

FIGURES = Path(__file__).parent.parent / 'docs' / 'figures'
PLAIN = '#9a9a9a'


def wavelength(wave, ka):
    """波長とクラック長の比（ka は S 波の波数 × 半長）．"""
    return np.pi / ka * (3 ** 0.5 if wave == 'P' else 1)


def dense_media(rows):
    FIGURES.mkdir(parents=True, exist_ok=True)
    density_curves(rows, 'liquid', '液体入り（開口が変化しない）クラック')
    density_curves(rows, 'dry', '空のクラック')
    arrangement(rows)


def density_curves(rows, case, title):
    """減衰とクラック密度の関係．"""
    from validation.dense_media import FILLINGS, UNIT
    fig, axes = figure(2, 3, (9.0, 5.4), sharex=True)
    density = np.linspace(0.005, 0.4, 24)
    for row, wave in zip(axes, 'SP'):
        for ax, ka in zip(row, (0.5, 1.0, 2.0)):
            for form, colour, label in (('ky', PLAIN, '元の K&Y'), (None, SERIES[0], '拡張した理論（無関係に散らばる配置）')):
                q = [getattr(coherent_wave(UNIT, Family(d, 2.0, FILLINGS[case]), ka / (2 * np.pi), form=form),
                             wave).qinv[0] for d in density]
                ax.plot(density, q, color=colour, label=label)
            points = sorted((r for r in rows if (r['case'], r['wave'], r['x']) == (case, wave, ka)),
                            key=lambda r: r['density'])
            d = [r['density'] for r in points]
            ax.plot([0, *d], [0, *(r['qinv_arranged'] for r in points)], color=SERIES[1],
                    label='同，交わらない配置の効果を含む')
            ax.errorbar(d, [r['qinv'] for r in points], [r['qinv_error'] for r in points], fmt='o', color=INK, ms=5,
                        elinewidth=1, label='直接計算（交わらない配置，±標準誤差）')
            top = max(max(r['qinv'] + r['qinv_error'] for r in points), q[-1])
            ax.set(xlim=(0, 0.42), ylim=(0, 1.08 * top), xticks=(0, 0.1, 0.2, 0.3, 0.4),
                   title=f'{wave} 波，波長はクラック長の {wavelength(wave, ka):.1f} 倍')
        row[0].set_ylabel('減衰 1/Q')
    for ax in axes[1]:
        ax.set_xlabel('クラック密度 Σa²/面積')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=2)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11)
    fig.savefig(FIGURES / f'dense_{case}.png')


def arrangement(rows):
    """配置の効果の予測と，直接計算で得た減衰の変化．"""
    fig, ax = figure(size=(5.6, 5.2))
    groups = (('交わらないだけの配置', lambda c: ',' not in c), ('間隔を広げた配置', lambda c: c.endswith('spaced')),
              ('塊に集まった配置', lambda c: c.endswith('clustered')))
    ax.plot((0.2, 4), (0.2, 4), color=SUBTLE, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.annotate('予測どおり', (2.45, 2.6), rotation=45, rotation_mode='anchor', ha='right', color=SUBTLE)
    for (label, member), colour in zip(groups, SERIES):
        chosen = [r for r in rows if member(r['case']) and r['case'] != 'viscous']
        ax.plot([r['effect'] for r in chosen], [r['qinv'] / r['qinv_differential'] for r in chosen], 'o', ms=7,
                color=colour, mec='white', mew=0.8, label=label)
    ticks = (0.3, 0.5, 1, 2, 3)
    ax.set(xscale='log', yscale='log', xlim=(0.25, 3.2), ylim=(0.25, 3.2), xticks=ticks, yticks=ticks,
           xticklabels=ticks, yticklabels=ticks, aspect='equal', xlabel='配置の効果の予測（散乱が何倍になるか）',
           ylabel='直接計算の減衰 ÷ 無関係に散らばる配置の理論')
    ax.minorticks_off()
    ax.legend(loc='upper left')
    fig.savefig(FIGURES / 'arrangement.png')
