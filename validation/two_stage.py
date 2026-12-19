"""二段階の解析の予行演習．合成波形に従来の解析をかけ，得られた値を理論の値と比べる．

    python3 -m validation.two_stage fit        # 従来法で求めた平均自由行程・拡散係数と，理論値との比
    python3 -m validation.two_stage cracks     # 求めた平均自由行程から，クラックの長さと密度を逆に求める
    python3 -m validation.two_stage figure     # docs/figures/ に図を書く
    python3 -m validation.two_stage absorption # 吸収のある場合に，吸収と散乱を分けて求められるか
    python3 -m validation.two_stage all        # fit，cracks，figure を続けて行う（当てはめは 1 回で済む）

fit と cracks の結果は results/two_stage_fit.csv，results/two_stage_cracks.csv にも書く．

第 1 段階は従来の解析で，S波だけが等方的に散乱されるとみなす．放射伝達の式（crackscatter.envelope）を
包絡線に当てはめ，平均自由行程と吸収の時間を帯域ごとに求める．遅い時刻だけを使う拡散の式の当てはめも行う．
第 2 段階では，その値をクラックの理論（輸送平均自由行程の表）に当てはめ，長さと密度を求める．

合成波形は validation.envelope_data が作る（クラックの配置が既知）．クラックを置いた領域が有限なので，
領域の外へ逃げるエネルギーは，当てはめでは吸収として現れる．
"""
import argparse
import csv
import functools
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import validation.envelope_data as data
from crackscatter import Family, energy_transport
from crackscatter.envelope import diffusion, direct, scattered_mean
from observations.compare import Cracks
from observations.theory_grid import load as load_table
from validation.dense_media import UNIT

SOURCE = 'couple'               # 従来法に渡す波形の震源（S波が 9 割）
LATEST = 56.0                   # 当てはめに使う時刻の上限．領域の端で散乱された S波が戻り始める前
LIMIT = 1000.0                  # 平均自由行程や拡散係数がこの値に達したら，決まらなかったとみなす
RESULTS = Path(__file__).parent / 'results'


def centred_pulse(d, kind='S'):
    """震源から出た波のエネルギーの時間変化を，中心が 0 の刻みに取り直す（合計 × 刻み = 1）．"""
    half = int(d['lag'][-1] / data.STEP)
    lag = np.arange(-half, half + 1) * data.STEP
    pulse = np.interp(lag, d['lag'], d['pulse_' + kind])
    return pulse / (pulse.sum() * data.STEP)


def smear(impulse, pulse):
    """瞬間的な震源への応答（円, 時刻）に，震源の波形のエネルギーをたたみ込む．"""
    return np.array([np.convolve(row, pulse * data.STEP, mode='same') for row in impulse])


def duration(d):
    """震源の波形のエネルギーが最大の半分を超えている時間．"""
    return (d['pulse_S'] > d['pulse_S'].max() / 2).sum() * data.STEP


def stretched(d):
    """包絡線の時刻を，震源の波形の長さだけ先へ延ばしたもの．

    震源の波形をたたみ込むには，時間軸の終わりより先の応答も要る．延ばさずに計算すると，終わりの近くで
    モデルが小さくなる（波形の長い低い帯域で，時刻 56 のとき 1 割ほど）．
    """
    extra = int(round(d['lag'][-1] / data.STEP))
    return np.concatenate([d['time'], d['time'][-1] + data.STEP * np.arange(1, extra + 1)])


def transfer_model(d, velocity, free_path, absorption_time):
    """等方散乱の放射伝達による (円, 時刻) のエネルギー密度（出したエネルギーが 1）．"""
    t, half = stretched(d), data.STEP / 2
    impulse = scattered_mean(d['radii'][:, None], t - half, t + half, velocity, free_path, absorption_time)
    for i, radius in enumerate(d['radii']):         # 直達波は，到着時刻をはさむ 2 つの刻みに分けて置く
        j = np.searchsorted(t, radius / velocity)
        share = (radius / velocity - t[j - 1]) / data.STEP
        amount = direct(radius, velocity, free_path, absorption_time) / data.STEP
        impulse[i, j - 1] += (1 - share) * amount
        impulse[i, j] += share * amount
    return smear(impulse, centred_pulse(d))[:, :len(d['time'])]


def diffusion_model(d, velocity, diffusivity, absorption_time):
    impulse = diffusion(d['radii'][:, None], stretched(d)[None, :], diffusivity, absorption_time)
    return smear(impulse, centred_pulse(d))[:, :len(d['time'])]


def window(d, velocity, late=False):
    """当てはめに使う (円, 時刻) の範囲．late なら，直達波が通り過ぎたあとだけを使う．"""
    t, arrival = d['time'][None, :], (d['radii'] / velocity)[:, None]
    start = arrival + 1.5 * duration(d) if late else arrival - 0.5 * duration(d)
    return (t > start) & (t < LATEST)


def fit(model, d, energy, velocity, start, late=False, amplitude=None):
    """対数の差の 2 乗平均が最小になる (第 1 の量, 吸収の時間, 振幅, 残差)．

    第 1 の量は平均自由行程か拡散係数．振幅は震源のエネルギーの倍率で，amplitude を与えなければ当てはめる．
    """
    use = window(d, velocity, late) & (energy > 0)

    def misfit(p):
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            calculated = model(d, velocity, min(np.exp(p[0]), LIMIT), 1 / max(np.exp(p[1]) - 1e-4, 1e-12))
            gap = np.log(energy[use]) - np.log(np.maximum(calculated[use], 1e-300))
        shift = gap.mean() if amplitude is None else np.log(amplitude)
        return np.mean((gap - shift) ** 2), shift

    # 吸収の強さは 1e-4 を引いた形で持ち，吸収なしにも届くようにする
    tries = [minimize(lambda p: misfit(p)[0], [np.log(s), np.log(rate + 1e-4)], method='Nelder-Mead',
                      options=dict(xatol=1e-3, fatol=1e-7, maxiter=400))
             for s in start for rate in (1e-3, 2e-2)]
    best = min(tries, key=lambda result: result.fun)
    rate = max(np.exp(best.x[1]) - 1e-4, 0.0)
    return min(np.exp(best.x[0]), LIMIT), (1 / rate if rate > 0 else np.inf), np.exp(misfit(best.x)[1]), np.sqrt(best.fun)


def direct_decay(d, part, velocity):
    """直達波のエネルギーが距離とともに減る割合から求めた，見かけの平均自由行程．

    到着時刻の前後（震源の波形の半値幅ずつ）で成分 part（'radial' か 'transverse'）のエネルギーを積分し，
    幾何減衰を補正した量（距離 × エネルギー）の対数を距離の 1 次式に当てはめる．
    """
    t, reach = d['time'], duration(d)
    amount = np.array([energy[abs(t - radius / velocity) <= reach].sum() for radius, energy in zip(d['radii'], d[part])])
    return -1 / np.polyfit(d['radii'], np.log(d['radii'] * amount), 1)[0]


def theory(case, d, n=5):
    """帯域の中で，出したエネルギーの配分に合わせて平均した理論値．"""
    share = np.cumsum(d['spectrum'])
    omega = np.interp((np.arange(n) + 0.5) / n, share, d['omega'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        e = energy_transport(UNIT, Family(d['density'], data.LENGTH, data.CASES[case]), omega / (2 * np.pi))
    mean_path = lambda lengths: 1 / np.mean(1 / lengths)            # 散乱係数を平均する
    return dict(omega=omega.mean(), density=d['density'], velocity_S=e.S.velocity.mean(), velocity_P=e.P.velocity.mean(),
                free_S=mean_path(e.S.mean_free_path), transport_S=mean_path(e.S.transport_mean_free_path),
                free_P=mean_path(e.P.mean_free_path), transport_P=mean_path(e.P.transport_mean_free_path),
                diffusivity=e.diffusivity.mean(), s_to_p=e.s_to_p_energy.mean())


def per_seed(case, band, source=SOURCE, actual=False):
    """配置ごとの包絡線（誤差の見積もり用）と，全配置の平均．

    actual を真にすると，震源が実際に出したエネルギーで割った包絡線になる（それが分かる配置だけ）．
    そういう配置がなければ (None, []) を返す．
    """
    seeds = data.SEEDS
    try:
        each = []
        for seed in seeds:
            data.SEEDS = (seed,)
            try:
                each.append(data.observed(case, band, source, actual))
            except FileNotFoundError:
                pass
    finally:
        data.SEEDS = seeds
    return (data.observed(case, band, source, actual) if each else None), each


@functools.lru_cache(maxsize=None)
def estimates(case, band):
    """従来法の結果と理論値．それぞれ (全配置の平均の包絡線での値, 配置ごとの値の標準誤差, 配置ごとの値)．

    transfer, diffusion は (平均自由行程か拡散係数, 吸収の時間, 振幅, 残差)．
    transfer_known と transfer_fixed は，震源が実際に出したエネルギーで割った包絡線（それが分かる配置だけ）に，
    振幅を未知数にして，または 1 に固定して当てはめた結果．そういう配置がなければ None．
    transfer_explosion と diffusion_explosion は，P波だけを出す震源の波形に同じ当てはめをした結果．
    direct は直達波の減り方から求めた (S波の見かけの平均自由行程, P波の同じ量, その比 P ÷ S)．
    by_distance は，距離ごとに別々に放射伝達の式を当てはめたときの平均自由行程（距離の数だけ並ぶ）．
    """
    together, each = per_seed(case, band)
    blast, each_blast = per_seed(case, band, 'explosion')
    known, each_known = per_seed(case, band, actual=True)
    expected = theory(case, together)
    v = expected['velocity_S']
    start_path, start_spread = (2.0, 6.0, 20.0), (1.0, 4.0, 15.0)

    def both(run, whole=together, parts=each):
        value = np.array(run(whole))
        separate = np.array([run(d) for d in parts])
        with np.errstate(invalid='ignore'):                         # 吸収なし（時間が無限大）どうしの差は気にしない
            error = separate.std(0, ddof=1) / np.sqrt(len(separate)) if len(separate) > 1 else np.zeros(len(value))
        return value, error, separate

    def decay(pair):
        shear = direct_decay(pair[0], 'transverse', v)
        push = direct_decay(pair[1], 'radial', expected['velocity_P'])
        return shear, push, push / shear

    def alone(d):
        rings = [dict(d, radii=d['radii'][i:i + 1], energy=d['energy'][i:i + 1]) for i in range(len(d['radii']))]
        return [fit(transfer_model, one, one['energy'], v, start_path)[0] for one in rings]

    return dict(band=band, case=case, theory=expected, duration=duration(together), seeds=len(each),
                transfer=both(lambda d: fit(transfer_model, d, d['energy'], v, start_path)),
                transfer_known=both(lambda d: fit(transfer_model, d, d['energy'], v, start_path), known, each_known)
                if known else None,
                transfer_fixed=both(lambda d: fit(transfer_model, d, d['energy'], v, start_path, amplitude=1.0), known,
                                    each_known) if known else None,
                radiated=known['radiated'] if known else None,
                diffusion=both(lambda d: fit(diffusion_model, d, d['energy'], v, start_spread, late=True)),
                transfer_explosion=both(lambda d: fit(transfer_model, d, d['energy'], v, start_path), blast, each_blast),
                diffusion_explosion=both(lambda d: fit(diffusion_model, d, d['energy'], v, start_spread, late=True),
                                         blast, each_blast),
                direct=both(decay, (together, blast), list(zip(each, each_blast))),
                by_distance=both(alone))


def _ratio(upper, lower, k=0):
    """2 つの結果の k 番目の量の比と，配置ごとの比から求めた標準誤差．"""
    each = upper[2][:, k] / lower[2][:, k]
    return upper[0][k] / lower[0][k], each.std(ddof=1) / np.sqrt(len(each)) if len(each) > 1 else 0.0


def _spread(ratios):
    """配置ごとの比の，対数で平均した値と，その標準誤差（比に直したもの）．"""
    logs = np.log(ratios)
    middle = np.exp(logs.mean())
    return middle, middle * logs.std(ddof=1) / np.sqrt(len(logs)) if len(logs) > 1 else 0.0


def _shown(value, error, digits=2):
    """値 ± 標準誤差．上限に達したか，誤差が値の半分を超えるなら，決まらなかったと書き添える．"""
    poor = '（決まらない）' if value >= LIMIT or error > value / 2 else ''
    return f'{value:.{digits}f} ± {error:.{digits}f}{poor}'


def _save(name, rows):
    """行（辞書）の並びを results/ の CSV に書く．小数は有効 5 桁．"""
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / name, 'w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows({k: (f'{v:.5g}' if isinstance(v, float) else v) for k, v in row.items()} for row in rows)


def _record(r):
    """estimates の結果を，CSV の 1 行（辞書）にする．"""
    t, v = r['theory'], r['theory']['velocity_S']
    path, time, size, rest = r['transfer'][0]
    row = dict(case=r['case'], band=r['band'], seeds=r['seeds'], omega=t['omega'], length_per_wavelength=t['omega'] / (np.pi * v),
               theory_free_S=t['free_S'], theory_transport_S=t['transport_S'], theory_free_P=t['free_P'],
               theory_transport_P=t['transport_P'], theory_diffusivity=t['diffusivity'], theory_velocity_S=v,
               theory_velocity_P=t['velocity_P'],
               path=path, path_error=r['transfer'][1][0], absorption_per_scattering=path / (v * time), amplitude=size,
               amplitude_error=r['transfer'][1][2], residual=rest)
    row.update({f'path_at_{radius:g}': x for radius, x in zip(data.RINGS, r['by_distance'][0])})
    row['far_per_near'], row['far_per_near_error'] = _spread(r['by_distance'][2][:, -1] / r['by_distance'][2][:, 0])
    row.update(diffusivity=r['diffusion'][0][0], diffusivity_error=r['diffusion'][1][0], diffusivity_residual=r['diffusion'][0][3],
               explosion_path=r['transfer_explosion'][0][0], explosion_path_error=r['transfer_explosion'][1][0],
               explosion_residual=r['transfer_explosion'][0][3],
               explosion_diffusivity=r['diffusion_explosion'][0][0], explosion_diffusivity_error=r['diffusion_explosion'][1][0])
    for name, pair in (('explosion_path_ratio', _ratio(r['transfer_explosion'], r['transfer'])),
                       ('explosion_diffusivity_ratio', _ratio(r['diffusion_explosion'], r['diffusion']))):
        row[name], row[name + '_error'] = pair
    for k, name in enumerate(('direct_S', 'direct_P', 'direct_ratio')):
        row[name], row[name + '_error'] = r['direct'][0][k], r['direct'][1][k]
    known, fixed = r['transfer_known'], r['transfer_fixed']
    row.update(known_seeds=len(r['radiated']) if known else 0,
               radiated=float(np.mean(r['radiated'])) if known else np.nan,
               known_path=known[0][0] if known else np.nan, known_path_error=known[1][0] if known else np.nan,
               known_amplitude=known[0][2] if known else np.nan, known_amplitude_error=known[1][2] if known else np.nan,
               fixed_path=fixed[0][0] if known else np.nan, fixed_path_error=fixed[1][0] if known else np.nan,
               fixed_residual=fixed[0][3] if known else np.nan)
    return {k: (float(x) if isinstance(x, (float, np.floating)) else x) for k, x in row.items()}


def table():
    print('従来法（S波だけ，等方散乱）で求めた値と理論値．長さの単位はクラックの半長，時間は 半長 ÷ 母岩の S波速度．')
    print('± は，配置ごとに求めた値のばらつきから求めた標準誤差．')
    _save('two_stage_fit.csv', [_record(estimates(case, band)) for case in data.CASES for band in data.BANDS])
    for case in data.CASES:
        for band in data.BANDS:
            r = estimates(case, band)
            t = r['theory']
            v = t['velocity_S']
            path, time, size, rest = r['transfer'][0]
            spread = r['diffusion'][0][0]
            blast, blast_spread = r['transfer_explosion'][0], r['diffusion_explosion'][0]
            shear, push, ratio = r['direct'][0]
            print(f"{case} {band}：クラック長 ÷ 波長 {t['omega'] / (np.pi * v):.2f}（角周波数 {t['omega']:.2f}），配置 {r['seeds']} 通り")
            print(f"  理論：平均自由行程 {t['free_S']:.2f}，輸送平均自由行程 {t['transport_S']:.2f}（P波 {t['transport_P']:.2f}），"
                  f"拡散係数 {t['diffusivity']:.2f}，S波速度 {v:.3f}，P波速度 {t['velocity_P']:.3f}")
            print(f"  S波の多い震源，放射伝達の式：平均自由行程 {_shown(path, r['transfer'][1][0])}"
                  f"（輸送平均自由行程の {path / t['transport_S']:.2f} 倍，平均自由行程の {path / t['free_S']:.2f} 倍），"
                  f"吸収 ÷ 散乱 {path / (v * time):.3f}，振幅 {size:.2f}，残差 {rest:.2f}")
            near, far = r['by_distance'][2][:, 0], r['by_distance'][2][:, -1]
            print(f"      距離ごとに当てはめ：{' '.join(f'{x:.1f}' for x in r['by_distance'][0])}．"
                  f"最も遠い距離 ÷ 最も近い距離は，配置ごとに {' '.join(f'{x:.2f}' for x in far / near)}"
                  f"（対数の平均から {_shown(*_spread(far / near))} 倍）")
            if r['transfer_known']:
                known, fixed = r['transfer_known'], r['transfer_fixed']
                print(f"      震源が実際に出したエネルギーで割った包絡線（配置 {len(r['radiated'])} 通り．実際に出したエネルギーは"
                      f"クラックのないときの {' '.join(f'{x:.2f}' for x in r['radiated'])} 倍）：")
                print(f"        振幅も未知数：{_shown(known[0][0], known[1][0])}（{known[0][0] / t['transport_S']:.2f} 倍），"
                      f"振幅 {_shown(known[0][2], known[1][2])}．振幅を 1 に固定：{_shown(fixed[0][0], fixed[1][0])}"
                      f"（{fixed[0][0] / t['transport_S']:.2f} 倍），残差 {fixed[0][3]:.2f}")
            print(f"  S波の多い震源，拡散の式：拡散係数 {_shown(spread, r['diffusion'][1][0])}"
                  f"（S波だけの値 vℓ*/2 の {2 * spread / (v * t['transport_S']):.2f} 倍，P波も含めた理論値の {spread / t['diffusivity']:.2f} 倍），"
                  f"残差 {r['diffusion'][0][3]:.2f}")
            print(f"  P波だけの震源，放射伝達の式：平均自由行程 {_shown(blast[0], r['transfer_explosion'][1][0])}"
                  f"（S波の多い震源の {_shown(*_ratio(r['transfer_explosion'], r['transfer']))} 倍），残差 {blast[3]:.2f}")
            print(f"  P波だけの震源，拡散の式：拡散係数 {_shown(blast_spread[0], r['diffusion_explosion'][1][0])}"
                  f"（S波の多い震源の {_shown(*_ratio(r['diffusion_explosion'], r['diffusion']))} 倍），残差 {blast_spread[3]:.2f}")
            print(f"  直達波の減り方：見かけの平均自由行程 S波 {_shown(shear, r['direct'][1][0], 1)}，"
                  f"P波 {_shown(push, r['direct'][1][1], 1)}，"
                  f"比 P ÷ S {_shown(ratio, r['direct'][1][2])}（理論の比：平均自由行程 {t['free_P'] / t['free_S']:.2f}，"
                  f"輸送平均自由行程 {t['transport_P'] / t['transport_S']:.2f}）．減衰 1/Q の比 P ÷ S {t['velocity_P'] / v / ratio:.2f}",
                  flush=True)


def absorption(given=0.3):
    """吸収のある媒質の包絡線から，吸収と散乱を分けて求められるかを確かめる．

    合成波形に吸収はない．P波と S波の吸収の時間が同じなら，吸収のある媒質の包絡線は，吸収のない包絡線に
    exp(-時刻 ÷ 吸収の時間) を掛け，震源の波形のエネルギーにも同じ因子を掛けたものと厳密に同じになる．
    そこで，この因子を掛けた包絡線に従来の式を当てはめ，求めた吸収の強さから与えた分を引く．残りが，
    S波だけの等方散乱という単純化が生む見かけの吸収である．吸収のない包絡線にそのまま当てはめると，吸収の
    強さを負にできないので，見かけの吸収が負のときに 0 と区別できない．

    given は，与える 吸収 ÷ 散乱（平均自由行程 ÷ (S波速度 × 吸収の時間)．平均自由行程には理論の輸送平均
    自由行程を使う）．
    """
    print(f'吸収 ÷ 散乱 が {given:g} になる吸収を与えて当てはめた結果．見かけの吸収は，求めた値から与えた分を引いたもの')
    saved = []
    for case in data.CASES:
        for band in data.BANDS:
            d = data.observed(case, band, SOURCE)
            expected = theory(case, d)
            v = expected['velocity_S']
            rate = given * v / expected['transport_S']
            lossy = dict(d, energy=d['energy'] * np.exp(-rate * d['time']), pulse_S=d['pulse_S'] * np.exp(-rate * d['lag']))
            plain = fit(transfer_model, d, d['energy'], v, (2.0, 6.0, 20.0))
            path, time, size, rest = fit(transfer_model, lossy, lossy['energy'], v, (2.0, 6.0, 20.0))
            apparent = (1 / time - rate) * path / v
            print(f"  {case} {band}：求めた吸収 ÷ 与えた吸収 {1 / (time * rate):.2f}，見かけの吸収 ÷ 散乱 {apparent:+.3f}，"
                  f"平均自由行程 {path:.2f}（吸収を 0 以上に限った当てはめでは {plain[0]:.2f}，その {path / plain[0]:.2f} 倍），"
                  f"残差 {rest:.2f}", flush=True)
            saved.append(dict(case=case, band=band, given=float(given), given_rate=float(rate), found_rate=float(1 / time),
                              apparent_per_scattering=float(apparent), path=float(path), path_bounded=float(plain[0]),
                              amplitude=float(size), residual=float(rest)))
    _save('two_stage_absorption.csv', saved)


HALVES, DENSITIES = np.geomspace(0.25, 4.0, 81), np.geomspace(0.03, 0.4, 53)       # 第 2 段階で探す範囲


def recover(model, omega, speed, path):
    """帯域ごとの平均自由行程 path に，半長と密度の組がどれだけ合うか．

    model は observations.compare.Cracks（中身ごとの輸送平均自由行程の表），omega は帯域の角周波数，speed は
    媒質の S波速度．戻り値は，対数の差の最大値を (半長, 密度) の格子に並べたもの．表の範囲の外は無限大．
    """
    worst = np.full((len(HALVES), len(DENSITIES)), np.inf)
    for i, half in enumerate(HALVES):
        reach = omega * half / speed
        if reach.max() > model.reach[:, -1].min() or reach.min() < model.reach[:, 0].max():
            continue
        for j, density in enumerate(DENSITIES):
            worst[i, j] = np.abs(np.log(model.at(density, reach)[0] * half / path)).max()
    return worst


def cracks(tolerance=0.15):
    """第 2 段階：帯域ごとの平均自由行程（放射伝達の当てはめ）から，クラックの半長と密度を求める．"""
    grids = load_table()
    saved = []
    for case in data.CASES:
        rows = [estimates(case, band) for band in data.BANDS]
        omega = np.array([r['theory']['omega'] for r in rows])
        speed = np.array([r['theory']['velocity_S'] for r in rows])
        print(f"{case}：正しい値は 半長 1，密度 {rows[0]['theory']['density']:.3f}")
        for label, key in (('S波の多い震源', 'transfer'), ('同，実際に出したエネルギーで割り，振幅を 1 に固定', 'transfer_fixed'),
                           ('P波だけを出す震源', 'transfer_explosion')):
            if any(r[key] is None for r in rows):
                continue
            path = np.array([r[key][0][0] for r in rows])
            print(f"  {label}：従来法の平均自由行程 {' '.join(f'{v:.2f}' for v in path)}")
            for name, grid in grids.items():
                worst = recover(Cracks(grid), omega, speed, path)
                i, j = np.unravel_index(worst.argmin(), worst.shape)
                fine = worst <= tolerance
                row = dict(case=case, data=key, assumed=name, true_half=1.0, true_density=float(rows[0]['theory']['density']),
                           best_half=float(HALVES[i]), best_density=float(DENSITIES[j]), best_gap=float(worst[i, j]),
                           tolerance=tolerance, half_low=np.nan, half_high=np.nan, density_low=np.nan, density_high=np.nan,
                           at_edge=0)
                saved.append(row)
                if not fine.any():
                    print(f'    中身を「{name}」と仮定：合う組なし（最もよく合う 半長 {HALVES[i]:.2f}，密度 {DENSITIES[j]:.3f} でも'
                          f'差 {worst.min():.2f}）')
                    continue
                ok_half, ok_density = HALVES[fine.any(1)], DENSITIES[fine.any(0)]
                at_edge = ok_half.max() >= HALVES[np.isfinite(worst).any(1)].max()
                edge = '（表の端）' if at_edge else ''
                ratio = (HALVES[:, None] / DENSITIES[None, :])[fine]
                row.update(half_low=float(ok_half.min()), half_high=float(ok_half.max()), density_low=float(ok_density.min()),
                           density_high=float(ok_density.max()), at_edge=int(at_edge))
                print(f'    中身を「{name}」と仮定：最もよく合うのは 半長 {HALVES[i]:.2f}，密度 {DENSITIES[j]:.3f}'
                      f'（差 {worst[i, j]:.2f}）．差 {tolerance} 以内は 半長 {ok_half.min():.2f}–{ok_half.max():.2f}{edge}，'
                      f'密度 {ok_density.min():.3f}–{ok_density.max():.3f}，半長 ÷ 密度 {ratio.min():.1f}–{ratio.max():.1f}',
                      flush=True)
    _save('two_stage_cracks.csv', saved)


NAMES = {'dry': '空のクラック', 'liquid': '液体入り（開口が変化しない）クラック'}
SHORT = {'dry': '空', 'liquid': '液体入り'}
SHOWN = (0, 1, 3)               # 包絡線の図に描く円（半径 6，12，24）


def figure():
    from crackscatter.plotting import INK, SERIES, figure as new_figure, label_ends
    from validation import figures
    figures.FIGURES.mkdir(parents=True, exist_ok=True)
    results = {(case, band): estimates(case, band) for case in data.CASES for band in data.BANDS}
    envelopes(results, figures.FIGURES, new_figure, label_ends, INK, SERIES)
    lengths(results, figures.FIGURES, new_figure, INK, SERIES, figures.PLAIN)
    recovery(results, figures.FIGURES, new_figure, INK, SERIES)


def envelopes(results, folder, new_figure, label_ends, ink, series):
    """合成波形の包絡線と，従来の式（S波だけ，等方散乱の放射伝達）を当てはめた結果．"""
    fig, axes = new_figure(len(data.CASES), len(data.BANDS), (10.0, 6.2), sharex=True, sharey=True, squeeze=False)
    for row, case in zip(axes, data.CASES):
        for ax, band in zip(row, data.BANDS):
            r = results[case, band]
            d = data.observed(case, band, SOURCE)
            t, v = d['time'], r['theory']['velocity_S']
            path, absorption, size, _ = r['transfer'][0]
            model = size * transfer_model(d, v, path, absorption)
            used = window(d, v)
            ends = []
            for i, colour in zip(SHOWN, series):
                shown = (t > -2) & (t < 62)
                ax.fill_between(t[shown], (d['energy'][i] - d['error'][i])[shown], (d['energy'][i] + d['error'][i])[shown],
                                color=colour, alpha=0.22, lw=0)
                ax.plot(t[shown], d['energy'][i][shown], color=colour, lw=1.4,
                        label=f"合成波形，震源からの距離 {d['radii'][i]:g}" + ('（帯は配置による標準誤差）' if i == SHOWN[0] else ''))
                ax.plot(t[used[i]], model[i][used[i]], color=ink, lw=1.0, ls=(0, (4, 2)),
                        label='従来の式の当てはめ（当てはめに使った範囲）' if i == SHOWN[0] else None)
                ends.append(d['energy'][i][np.argmin(abs(t - 62))])
            if ax is axes[0, -1]:
                label_ends(ax, 62, ends, [f"距離 {d['radii'][i]:g}" for i in SHOWN])
            ax.set(yscale='log', xlim=(-2, 62), ylim=(4e-5, 2e-2),
                   title=f"{SHORT[case]}，クラック長 ÷ 波長 {r['theory']['omega'] / (np.pi * v):.2f}")
            ax.minorticks_off()
        row[0].set_ylabel('エネルギー密度 ÷ 震源のエネルギー')
    for ax in axes[-1]:
        ax.set_xlabel('震源からの時刻（単位は 半長 ÷ S波速度）')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=2)
    fig.savefig(folder / 'two_stage_envelopes.png')


def lengths(results, folder, new_figure, ink, series, plain):
    """従来法で求めた平均自由行程と，理論の平均自由行程・輸送平均自由行程．"""
    fig, axes = new_figure(1, len(data.CASES), (9.4, 4.6), sharey=True, squeeze=False)
    omega = np.geomspace(0.8, 5.2, 28)
    for ax, case in zip(axes[0], data.CASES):
        density = results[case, 'low']['theory']['density']
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            e = energy_transport(UNIT, Family(density, data.LENGTH, data.CASES[case]), omega / (2 * np.pi))
        size = omega / (np.pi * e.S.velocity)                       # クラック長 ÷ 波長
        ax.plot(size, e.S.mean_free_path, color=plain, label='理論：S波の平均自由行程')
        ax.plot(size, e.S.transport_mean_free_path, color=series[0], lw=1.9, label='理論：S波の輸送平均自由行程')
        ax.plot(size, 2 * e.diffusivity / e.S.velocity, color=series[1],
                label='理論：P波も含めた拡散係数を，S波だけとみなして長さに直した値')
        rows = [results[case, band] for band in data.BANDS]
        x = np.array([r['theory']['omega'] / (np.pi * r['theory']['velocity_S']) for r in rows])
        value, error = (np.array([r['transfer'][k][0] for r in rows]) for k in (0, 1))
        ax.errorbar(x / 1.03, value, error, fmt='o', color=ink, ms=5.5, elinewidth=1,
                    label='従来法：放射伝達の式の当てはめ（縦線は配置による標準誤差）')
        value, error = (np.array([2 * r['diffusion'][k][0] / r['theory']['velocity_S'] for r in rows]) for k in (0, 1))
        fine = error < 0.5 * value
        ax.errorbar((x * 1.03)[fine], value[fine], error[fine], fmt='s', color=ink, mfc='white', ms=5.5, elinewidth=1,
                    label='従来法：拡散の式の当てはめ（遅い時刻）')
        ticks = (0.3, 0.5, 1, 1.5)
        ax.set(xscale='log', yscale='log', xlim=(0.25, 1.75), xlabel='クラック長 ÷ S波の波長', title=NAMES[case])
        ax.set_xticks(ticks, [str(tick) for tick in ticks])
        ax.minorticks_off()
    ticks = (3, 5, 10, 20, 50)
    axes[0, 0].set_yticks(ticks, [str(tick) for tick in ticks])
    axes[0, 0].set_ylabel('長さ ÷ クラックの半長')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=2)
    fig.savefig(folder / 'two_stage_lengths.png')


def recovery(results, folder, new_figure, ink, series, tolerance=0.15):
    """第 2 段階：従来法の平均自由行程に合う，クラックの半長と密度の範囲．中身の仮定ごとに描く．"""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    grids = load_table()
    colours = dict(zip(('空', '液体', 'ガス（C = 1）'), series))        # ほかの図と同じ割り当て
    fig, axes = new_figure(1, len(data.CASES), (9.4, 4.5), sharey=True, squeeze=False)
    for ax, case in zip(axes[0], data.CASES):
        rows = [results[case, band] for band in data.BANDS]
        omega = np.array([r['theory']['omega'] for r in rows])
        speed = np.array([r['theory']['velocity_S'] for r in rows])
        path = np.array([r['transfer'][0][0] for r in rows])
        for name, grid in grids.items():
            worst = recover(Cracks(grid), omega, speed, path)
            shown = np.where(np.isfinite(worst), worst, 10.0).T
            ax.contourf(HALVES, DENSITIES, shown, levels=[0, tolerance], colors=[colours[name]], alpha=0.35)
            ax.contour(HALVES, DENSITIES, shown, levels=[tolerance], colors=[colours[name]], linewidths=1.2)
            i, j = np.unravel_index(worst.argmin(), worst.shape)
            if worst[i, j] <= tolerance:
                ax.plot(HALVES[i], DENSITIES[j], 'o', ms=6, color=colours[name], mec='white', mew=0.9, zorder=4)
        ax.plot(1.0, rows[0]['theory']['density'], '+', ms=13, mew=1.8, color=ink, zorder=5)
        ax.set(xscale='log', yscale='log', xlim=(0.5, 2.6), ylim=(0.025, 0.45), xlabel='クラックの半長',
               title=f'合成波形のクラック：{NAMES[case]}')
        ax.set_xticks((0.5, 0.7, 1, 1.5, 2), ('0.5', '0.7', '1', '1.5', '2'))
        ax.minorticks_off()
    axes[0, 0].set_yticks((0.03, 0.05, 0.1, 0.2, 0.4), ('0.03', '0.05', '0.1', '0.2', '0.4'))
    axes[0, 0].set_ylabel('クラックの密度')
    handles = [Patch(fc=colours[name], alpha=0.5, ec=colours[name], label=f'中身を「{name}」と仮定して合う範囲（点は最もよく合う組）')
               for name in grids]
    handles.append(Line2D([], [], marker='+', ms=11, mew=1.8, color=ink, ls='', label='合成波形に使った値'))
    fig.legend(handles=handles, loc='outside lower center', ncols=2)
    fig.savefig(folder / 'two_stage_cracks.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('fit', 'cracks', 'figure', 'absorption', 'all'))
    args = parser.parse_args()
    for command in (('fit', 'cracks', 'figure') if args.command == 'all' else (args.command,)):
        dict(fit=table, cracks=cracks, figure=figure, absorption=absorption)[command]()
