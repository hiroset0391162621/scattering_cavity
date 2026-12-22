"""analyse.py の出力（analyse_<前>_<後>.log）から，帯域ごとの要約を作る．

    python3 scratch/mixed/summary.py dry gas dry liquid ...      # 前後の組を並べて書く

コーダの dv/v は，窓 32–40，40–48，48–56 と距離 12，18 の 6 つの値の範囲．相関は，距離 12 と 18 の平均．
-ln(相関) ÷ [角周波数^2 × (P と S の変化の差)^2 × 経過時間] は，P と S の変化の違いで相関が下がるとしたときの係数
（P と S が入れ替わる時間の目安 × P の割合 × S の割合）．
"""
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CENTRE = {'low': 1.05, 'middle': 2.1, 'high': 4.2}
CODA = ('32–40', '40–48', '48–56')
NUMBER = r'([+-]?\d+\.\d+)'


def read(first, second):
    """{帯域: {'theory': {...}, 'direct': {(波, 距離): (値, ±, 理論)}, 'coda': {(震源, 距離, 窓): (dv/v, ±, 相関)}}}"""
    out, band, source, ring = {}, None, None, None
    for line in (HERE / f'analyse_{first}_{second}.log').read_text().split('\n'):
        if line.startswith('== 帯域'):
            band = line.split()[2].split('（')[0]
            out[band] = {'direct': {}, 'coda': {}}
        elif '理論の dv/v' in line:
            v = [float(x) for x in re.findall(NUMBER + '%', line)]
            out[band]['theory'] = dict(matrix_P=v[0], matrix_S=v[1], mean_P=v[2], mean_S=v[3], mixed=v[4])
        elif re.match(r'\s+[PS] 距離', line):
            kind, r = line.split()[0], float(line.split()[2].split('：')[0])
            v = [float(x) for x in re.findall(NUMBER, line.split('：')[1])]
            out[band]['direct'][kind, r] = (v[0], v[1], v[2])
        elif '震源' in line:
            source, ring = line.split()[1].split('，')[0], float(line.split()[2])
        elif re.match(r'\s+窓', line):
            window = re.sub(r'\s', '', line.split('窓')[1].split('：')[0])
            v = [float(x) for x in re.findall(NUMBER, line.split('：')[1])]
            out[band]['coda'][source, ring, window] = (v[0], v[1], v[2])
    return out


def main(pairs):
    for first, second in pairs:
        found = read(first, second)
        print(f'\n#### {first} → {second}')
        for band, d in found.items():
            t = d['theory']
            print(f'  {band:6s} 理論：母岩 P {t["matrix_P"]:+.2f} S {t["matrix_S"]:+.2f}  平均的な波 P {t["mean_P"]:+.2f} S {t["mean_S"]:+.2f}  混ざった場合 {t["mixed"]:+.2f}')
            print('         直達波  ' + '  '.join(f'{k} r={r:g}: {v[0]:+.2f}±{v[1]:.2f}' for (k, r), v in d['direct'].items()))
            for source in ('couple', 'explosion', 'force'):
                values = np.array([d['coda'][source, r, w][0] for r in (12.0, 18.0) for w in CODA])
                long = [d['coda'][source, r, '16–56'] for r in (12.0, 18.0)]
                cc = {w: np.mean([d['coda'][source, r, w][2] for r in (12.0, 18.0)]) for w in ('16–24', '24–32', '32–40', '40–48', '48–56')}
                gap = (t['matrix_P'] - t['matrix_S']) / 100
                rate = [-np.log(cc[w]) / (CENTRE[band] ** 2 * gap ** 2 * (float(w.split('–')[0]) + 4)) for w in cc]
                print(f'         {source:9s} コーダ dv/v {values.min():+.2f}〜{values.max():+.2f}（中央値 {np.median(values):+.2f}；窓 16–56：{long[0][0]:+.2f}，{long[1][0]:+.2f}）'
                      f'  相関 ' + ' '.join(f'{c:.3f}' for c in cc.values()) + '  係数 ' + ' '.join(f'{x:.2f}' for x in rate))


if __name__ == '__main__':
    args = sys.argv[1:]
    main(list(zip(args[::2], args[1::2])))
