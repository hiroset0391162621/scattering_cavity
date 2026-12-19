"""公表された結果との比較．

    python3 -m validation.published --workers 4

1. Kawahara & Yamashita (1992) の減衰曲線．河原 (2001, 地震2, 54, 91-108) の図5 から読み取った値と比べる．
2. Suzuki et al. (2013, Earth Planets Space, 65) の差分法の結果．向きの揃った空のクラック（密度 0.1）の
   図10 から読み取った値と比べる．
読み取りの誤差は 1 が 5% 程度，2 が 10% 程度ある．
"""
import argparse
import csv
import os
import warnings
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np

from crackscatter import Dry, Family, KawaharaYamashita, Rock, coherent_wave, measure_mean_wave

UNIT = Rock(3 ** 0.5, 1.0, 1.0)
RESULTS = Path(__file__).parent / 'results' / 'suzuki2013.csv'

# Q^-1/密度（SV波，クラックに垂直に入射）．{粘性抵抗 σ: {S波の波数 × 半長: 値}}
KY1992 = {
    0.0: {0.15: .0170, 0.2: .0312, 0.3: .0732, 0.5: .222, 0.7: .492, 1.5: 1.81, 2: 1.83, 3: 1.45, 5: .785, 7: .565,
          15: .270, 25: .163},
    0.5: {0.15: .242, 0.2: .336, 0.3: .532, 0.5: .956, 0.7: 1.30, 1.5: 1.26, 2: .977, 3: .693, 5: .390, 7: .289,
          15: .136, 25: .0814},
    5.0: {0.15: 1.15, 0.2: 1.12, 0.3: .943, 0.5: .662, 1.5: .238, 2: .180, 3: .124, 5: .0737, 7: .0523, 15: .0251,
          25: .0151},
}
# Q^-1（密度 0.1）．{(クラックと波の向き, 波): {S波の波数 × 半長: 差分法の値}}
SUZUKI2013 = {
    ('垂直', 'P'): {0.6: .1555, 1.0: .4784, 2.0: .4157, 4.0: .1943},
    ('垂直', 'S'): {0.6: .0265, 1.0: .0877, 2.0: .1854, 4.0: .1195},
    ('平行', 'P'): {0.6: .0075, 1.0: .0280, 2.0: .0317, 4.0: .0261},
    ('平行', 'S'): {0.6: .0302, 1.0: .0714, 2.0: .0799, 4.0: .0393},
}


def compare_ky():
    print('Kawahara & Yamashita (1992)：Q^-1/密度（SV波，垂直入射），計算 / 図の値')
    for sigma, values in KY1992.items():
        family = Family(1e-3, 2.0, KawaharaYamashita(sigma), angle=0.0)
        ratios = [coherent_wave(UNIT, family, ka / (2 * np.pi), form='ky').S.qinv[0] / 1e-3 / v
                  for ka, v in values.items()]
        print(f'  σ={sigma:<4g} 最小 {min(ratios):.3f}  最大 {max(ratios):.3f}  ({len(ratios)} 点)')


def compare_suzuki(workers):
    RESULTS.parent.mkdir(exist_ok=True)
    rows = []
    for (setting, wave), values in SUZUKI2013.items():
        family = Family(0.1, 2.0, Dry(), angle=0.0 if setting == '垂直' else 90.0)
        for ka, published in values.items():
            freq = ka / (2 * np.pi)
            measured = measure_mean_wave(UNIT, family, freq, 100.0, 24.0, 12, seed=50, gap=0.15, workers=workers)[wave]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                theory = [getattr(coherent_wave(UNIT, family, freq, form=f), wave).qinv[0]
                          for f in ('ky', 'k2', 'compliance')]
            rows.append([setting, wave, ka, published, *(f'{v:.4g}' for v in
                                                         (measured.qinv, measured.qinv_error, *theory))])
    with open(RESULTS, 'w', newline='') as f:
        csv.writer(f).writerows([['setting', 'wave', 'ka', 'published_fdm', 'direct', 'direct_error',
                                  'ky', 'k2', 'compliance'], *rows])
    print('Suzuki et al. (2013)：密度 0.1 の空のクラックの Q^-1')
    print('  向き 波  ka    差分法   直接計算 (誤差)     元のK&Y   k2     compliance')
    for r in rows:
        print('  {} {} {:4g}  {:.4f}   {} (±{})   {}  {}  {}'.format(*r))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    compare_ky()
    compare_suzuki(args.workers)
