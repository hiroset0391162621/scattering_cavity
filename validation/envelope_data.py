"""包絡線（エンベロープ）の解析を試すための合成波形．多数クラックの直接計算で作る．

    python3 -m validation.envelope_data run --workers 3     # 直接計算（約 80 分．できた分は残り，続きから再開する）
    python3 -m validation.envelope_data run --case gas --workers 3      # ガス入りのクラックの群（同じ配置）
    python3 -m validation.envelope_data show                # 帯域と震源ごとの要約

円形の領域にクラックをランダムに置き，中心の震源から出た波を同心円上の観測点で求める．周波数ごとの応答を
results/envelopes に保存しておき，あとで帯域を選んで時間波形に直す．単位は，クラックの半長と母岩の S 波速度を
1 とする．地表は含まない．

observed(case, band, source) が返すのは，観測点と配置について平均したエネルギー密度（密度 × 速度の 2 乗）を，
震源が出したエネルギーで割った値である．放射伝達や拡散の式の「単位のエネルギーを出したときのエネルギー密度」と
そのまま比べられる．時刻は，震源の波形の中心を 0 とする．
"""
import argparse
import os
import time
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np

from crackscatter import (CrackSet, CrackSystem, Dry, Family, Fluid, FluidFilled, KawaharaYamashita, LineForce, LineMoment,
                          random_cracks)
from crackscatter.meanwave import run_many
from crackscatter.population import point_segment_distance
from validation.dense_media import UNIT

FOLDER = Path(__file__).parent / 'results' / 'envelopes'
LENGTH, DENSITY = 2.0, 0.1
RADIUS, CLEAR = 40.0, 1.5                   # クラックを置く領域の半径と，震源のまわりに置かない半径
CASES = {'dry': Dry(), 'liquid': KawaharaYamashita()}
# 包絡線を並べて比べるためだけに計算する中身（validation.envelope_compare）．二段階，一段階の方法の試験は CASES の 2 通りで
# 行ったので，CASES には加えない．ガス入りは，開口にばねが働く条件（その場の圧縮だけ．C = 1）で，一段階の方法のモデルが
# 仮定するガス入り（validation.one_stage.FILLINGS）と同じである
EXTRA_CASES = {'gas': FluidFilled(Fluid(1.0, 1e-3), aspect=1.0, flow=False)}
FILLINGS = {**CASES, **EXTRA_CASES}
SEEDS = (1, 2, 3, 4, 5, 6)
RINGS = {6.0: 48, 12.0: 72, 18.0: 96, 24.0: 120}                    # 観測点を並べる円の半径と点数
SOURCES = {'explosion': LineMoment(0.0, 0.0),                       # P波だけを出す
           'couple': LineMoment(0.0, 0.0, 1.0, -1.0, 0.0),          # 断層型．エネルギーの 9 割が S波
           'force': LineForce(0.0, 0.0)}                            # 力．エネルギーの 4 分の 3 が S波
# 帯域の下端と上端（角周波数 = 母岩の S波の波数 × 半長）．重みは中央で最大で，端に向かってなめらかに 0 になる．
# エネルギーの大半は中央の ±10% ほどに入る（band_weight を参照）
BANDS = {'low': (0.7, 1.4), 'middle': (1.4, 2.8), 'high': (2.8, 5.6)}
P_SHARE = {'explosion': 1.0, 'couple': 1 / (1 + (UNIT.vp / UNIT.vs) ** 4), 'force': 1 / (1 + (UNIT.vp / UNIT.vs) ** 2)}
WINDOW = 96.0                               # 計算する時間の枠
DAMPING = np.log(300.0) / WINDOW            # 枠の外から回り込む波を抑えるための，角周波数の虚部
OMEGA = 2 * np.pi * np.arange(8, 97) / WINDOW + 1j * DAMPING
STEP = 0.25                                 # 時間波形の刻み
NEAR = 0.02                                 # 震源のすぐそばに置く 4 点までの距離（震源が実際に出したエネルギーを求める）
NEAR_SEEDS = (4, 5, 6)                      # その 4 点を置く配置．配置 1–3 は，この点を加える前に計算した


def layout(case, seed):
    """クラックの配置．領域の外や震源のすぐ近くに置かれたものは除く．"""
    inside = lambda x, z: float(CLEAR < np.hypot(x, z) < RADIUS)
    drawn = random_cracks(Family(DENSITY * np.pi / 4, LENGTH, FILLINGS[case]), (-RADIUS, RADIUS, -RADIUS, RADIUS),
                          seed, weight=inside)
    keep = (np.hypot(drawn.x, drawn.z) > CLEAR) & (np.hypot(drawn.x, drawn.z) < RADIUS)
    return CrackSet(drawn.x[keep], drawn.z[keep], drawn.angle[keep], drawn.half_length[keep], drawn.filling,
                    drawn.kind[keep])


def receivers(cracks, seed):
    """観測点の (x, z, 円の番号)．クラックのごく近く（半長の 5% 以内）の点は，計算の精度が落ちるので除く．

    NEAR_SEEDS の配置では，最後に震源のすぐそばの 4 点（±x，±z の向きに NEAR だけ離れた点）を加える．
    円の番号は -1 とする．
    """
    rng = np.random.default_rng(1000 + seed)
    tx, tz = cracks.tangent
    xs, zs, rings = [], [], []
    for i, (radius, count) in enumerate(RINGS.items()):
        angle = 2 * np.pi * (np.arange(count) + rng.uniform()) / count
        x, z = radius * np.cos(angle), radius * np.sin(angle)
        gap = np.array([point_segment_distance(px, pz, cracks.x, cracks.z, tx, tz, cracks.half_length).min()
                        for px, pz in zip(x, z)])
        xs.append(x[gap > 0.05])
        zs.append(z[gap > 0.05])
        rings.append(np.full((gap > 0.05).sum(), i))
    if seed in NEAR_SEEDS:
        xs.append(np.array([NEAR, -NEAR, 0.0, 0.0]))
        zs.append(np.array([0.0, 0.0, NEAR, -NEAR]))
        rings.append(np.full(4, -1))
    return np.concatenate(xs), np.concatenate(zs), np.concatenate(rings)


def _one_frequency(args):
    case, seed, omega = args
    cracks = layout(case, seed)
    x, z, _ = receivers(cracks, seed)
    field = CrackSystem(UNIT, cracks, omega=omega).solve(list(SOURCES.values()))
    return field.incident(x, z), field.scattered(x, z)


def run(workers, cases=('liquid', 'dry')):
    FOLDER.mkdir(parents=True, exist_ok=True)
    for case in cases:
        for seed in SEEDS:
            path = FOLDER / f'{case}_{seed}.npz'
            if path.exists():
                continue
            start = time.time()
            cracks = layout(case, seed)
            x, z, ring = receivers(cracks, seed)
            results = run_many(_one_frequency, [(case, seed, w) for w in OMEGA], workers)
            np.savez(path, omega=OMEGA, x=x, z=z, ring=ring,
                     incident=np.array([r[0] for r in results]), scattered=np.array([r[1] for r in results]),
                     crack_x=cracks.x, crack_z=cracks.z, crack_angle=cracks.angle,
                     crack_half_length=cracks.half_length)
            print(f'{case} 配置 {seed}：クラック {len(cracks)} 本，観測点 {len(x)} か所，{time.time() - start:.0f} 秒',
                  flush=True)


def load(case):
    """保存してある配置ごとの応答の並び．"""
    paths = [FOLDER / f'{case}_{seed}.npz' for seed in SEEDS]
    found = [dict(np.load(p)) for p in paths if p.exists()]
    if not found:
        raise FileNotFoundError('合成波形がありません．python3 -m validation.envelope_data run で作ってください')
    return found


def band_shape(band):
    """帯域の (中央の角周波数, 重みの幅)．"""
    low, high = BANDS[band]
    return (low + high) / 2, (high - low) / 4


def band_weight(omega, band):
    """帯域の重み．ガウス関数に，幅の 3 倍のところで 0 になる余弦の 2 乗を掛けた形．

    途中で打ち切ると，時間波形の前後に長い裾が出て，遅い時刻の弱いコーダ波に重なる．
    """
    centre, width = band_shape(band)
    offset = np.clip(abs(np.real(omega) - centre) / width, 0, 3)
    return np.exp(-offset ** 2 / 2) * np.cos(np.pi * offset / 6) ** 2


def delay_of(band):
    """計算の枠の中で，震源の波形の中心を置く時刻．波形の裾が時刻 0 より前にはみ出さないように決める．"""
    return 5 / band_shape(band)[1]


def signal(spectra, omega, weight, when, delay):
    """帯域を通した速度の解析信号（実部が波形）．spectra の先頭の軸が周波数で，戻り値の末尾の軸が時刻．

    when は計算の枠の中の時刻で，震源の波形の中心が delay に来る．
    """
    factor = -1j * omega * weight * np.exp(1j * omega * delay) * 2 / WINDOW
    back = np.exp(-1j * np.outer(omega.real, when)) * np.exp(DAMPING * when)
    return np.tensordot(spectra * factor.reshape(-1, *[1] * (spectra.ndim - 1)), back, axes=(0, 0))


def _ring_weights(angle):
    """円周上の点の重み（合計 1）．隣の点までの角度を半分ずつ受け持たせ，点が抜けていても平均が偏らないようにする．"""
    order = np.argsort(angle)
    gap = np.diff(np.concatenate([angle[order], angle[order][:1] + 2 * np.pi]))     # 次の点までの角度
    weights = np.empty(len(angle))
    weights[order] = (gap + np.roll(gap, 1)) / (4 * np.pi)
    return weights


def _parts(wave, angle):
    """解析信号（成分, 点, 時刻）を，震源から見た動径成分と接線成分のエネルギー密度（2, 点, 時刻）にする．

    エネルギー密度は 密度 × 速度の 2 乗の時間平均で，進む波では運動と変形のエネルギーの和にあたる．
    """
    radial = wave[0] * np.cos(angle)[:, None] + wave[1] * np.sin(angle)[:, None]
    around = -wave[0] * np.sin(angle)[:, None] + wave[1] * np.cos(angle)[:, None]
    return UNIT.rho * np.abs(np.array([radial, around])) ** 2 / 2


def work_at_source(response, omega, weight, when, delay, source):
    """波が震源にされる仕事（その波として震源から出ていくエネルギー）．

    response は震源のすぐそばの 4 点（+x，-x，+z，-z の向きに NEAR）での変位の応答で，形は (周波数, 成分, 4)．
    力の震源では 力 × 速度，モーメントの震源では モーメント × ひずみ速度 を時間について積分する．
    散乱波の応答を渡すと，まわりのクラックのために震源が余分に出す（負なら出しそこなう）エネルギーになる．
    """
    wave = signal(response, omega, weight, when, delay)                    # 速度の解析信号 (成分, 4, 時刻)
    drive = signal(1j / omega, omega, weight, when, delay)                 # 震源の時間関数の解析信号
    along = (wave[0, 0] - wave[0, 1]) / (2 * NEAR)                          # x 方向の伸びの速さ
    down = (wave[1, 2] - wave[1, 3]) / (2 * NEAR)                           # z 方向の伸びの速さ
    rate = {'explosion': along + down, 'couple': along - down, 'force': wave[1].mean(0)}[source]
    return float((np.conj(drive) * rate).real.sum() * STEP / 2)


def observed(case, band, source, actual=False):
    """帯域 band（BANDS のキー），震源 source（SOURCES のキー）での包絡線．

    actual を真にすると，震源のそばの点がある配置だけを使い，配置ごとに，震源が実際に出したエネルギー
    （クラックのない岩石の中で出す量に，散乱波が震源にした仕事を足したもの）で割る．

    戻り値の辞書：
      time        震源の波形の中心からの時刻
      radii       観測点の円の半径
      energy      エネルギー密度 ÷ 出したエネルギー．形は (円, 時刻)．配置と観測点についての平均
      radial, transverse     そのうち，震源から見た動径成分と接線成分の分（和が energy）
      error       energy の標準誤差（配置ごとの平均のばらつきから）
      homogeneous, homogeneous_radial, homogeneous_transverse   クラックがないときの同じ量
      p_share     出したエネルギーのうち P波の割合（遠方での理論値）
      lag, pulse_P, pulse_S  震源から出た波のエネルギーの時間変化（時間について積分すると 1）．S波を出さない
                             震源では S波から求められないので，pulse_S にも P波の値を入れる
      omega, spectrum        帯域の中の角周波数と，出したエネルギーの配分（合計 1）
      density     実際に置いたクラックの密度（配置の平均）
      emitted_check          出したエネルギーを 1 つ内側の円で求めた値との比（1 に近いはず）
      radiated    配置ごとの，実際に出したエネルギー ÷ クラックのない岩石の中で出すエネルギー（分からなければ nan）
    """
    k = list(SOURCES).index(source)
    delay = delay_of(band)
    when = np.arange(0.0, WINDOW - 8.0, STEP)
    radii = np.array(list(RINGS))
    far = len(radii) - 1
    reach = 4 / band_shape(band)[1]
    lag = np.arange(-reach, reach + STEP / 2, STEP)
    speeds = (UNIT.vp, UNIT.vs)
    per_seed, plain, emitted, inner, pulses, spectra, densities, extra = [], [], [], [], [], [], [], []
    for data in load(case):
        beside = data['ring'] == -1
        if actual and not beside.any():
            continue
        omega, weight = data['omega'], band_weight(data['omega'], band)
        used = weight > 0
        angle = np.arctan2(data['z'], data['x'])
        incident = signal(data['incident'][used, k], omega[used], weight[used], when, delay)    # (成分, 点, 時刻)
        total = incident + signal(data['scattered'][used, k], omega[used], weight[used], when, delay)
        rings = [data['ring'] == i for i in range(len(radii))]
        weights = [_ring_weights(angle[ring]) for ring in rings]
        average = lambda wave: np.array([np.einsum('cpt,p->ct', _parts(wave[:, ring], angle[ring]), w)
                                         for ring, w in zip(rings, weights)])                   # (円, 2, 時刻)
        quiet, shaken = average(incident), average(total)

        def through(i):
            """クラックがないとき，i 番目の円を通り抜ける P波（動径成分）と S波（接線成分）のエネルギー．"""
            passing = (when > delay + radii[i] / UNIT.vp - reach) & (when < delay + radii[i] / UNIT.vs + reach)
            return np.array([2 * np.pi * radii[i] * v * flow[passing].sum() * STEP for v, flow in zip(speeds, quiet[i])])

        emitted.append(through(far))
        inner.append(through(far - 1))
        pulses.append([np.interp(delay + radii[far] / v + lag, when, flow) for v, flow in zip(speeds, quiet[far])])
        per_seed.append(shaken)
        plain.append(quiet)
        power = (np.abs(omega[used] * weight[used]) ** 2
                 * ((np.abs(data['incident'][used, k][:, :, rings[far]]) ** 2).sum(1) @ weights[far]))
        spectra.append(power / power.sum())
        densities.append(len(data['crack_x']) / (np.pi * RADIUS ** 2))
        extra.append(work_at_source(data['scattered'][used, k][:, :, beside], omega[used], weight[used], when, delay,
                                    source) if beside.any() else np.nan)
    if not per_seed:
        raise FileNotFoundError('震源のそばの点を含む配置がありません')
    emitted = np.mean(emitted, 0)
    radiated = 1 + np.array(extra) / emitted.sum()
    per_seed = np.array(per_seed) / emitted.sum()                       # (配置, 円, 2, 時刻)
    if actual:
        per_seed = per_seed / radiated[:, None, None, None]
    plain = np.mean(plain, 0) / emitted.sum()
    pulses = np.mean(pulses, 0)
    pulses = pulses / (pulses.sum(1, keepdims=True) * STEP + 1e-300)
    if P_SHARE[source] == 1:
        pulses[1] = pulses[0]
    whole = per_seed.sum(2)
    spread = whole.std(0, ddof=1) / np.sqrt(len(whole)) if len(whole) > 1 else np.zeros_like(whole[0])
    return dict(time=when - delay, radii=radii, energy=whole.mean(0), error=spread,
                radial=per_seed.mean(0)[:, 0], transverse=per_seed.mean(0)[:, 1],
                homogeneous=plain.sum(1), homogeneous_radial=plain[:, 0], homogeneous_transverse=plain[:, 1],
                p_share=P_SHARE[source], p_share_measured=emitted[0] / emitted.sum(),
                lag=lag, pulse_P=pulses[0], pulse_S=pulses[1], omega=np.real(omega[used]), spectrum=np.mean(spectra, 0),
                density=float(np.mean(densities)), seeds=len(per_seed),
                emitted_check=float(np.mean(inner, 0).sum() / emitted.sum()), radiated=radiated)


def show():
    for case in CASES:
        for band in BANDS:
            for source in SOURCES:
                d = observed(case, band, source)
                late = (d['time'] > 40) & (d['time'] < 50)
                print(f"{case:6s} {band:6s} {source:9s} 配置 {d['seeds']}，密度 {d['density']:.4f}，"
                      f"P波の割合 {d['p_share']:.3f}（外側の円での測定 {d['p_share_measured']:.3f}），"
                      f"出したエネルギーの検算 {d['emitted_check']:.3f}，"
                      f"時刻 40–50 のエネルギー密度 × 1e4：{' '.join(f'{1e4 * e[late].mean():.3f}' for e in d['energy'])}"
                      f"（標準誤差 {' '.join(f'{1e4 * e[late].mean():.3f}' for e in d['error'])}），"
                      f"そのうち動径成分の割合 {' '.join(f'{a[late].mean() / e[late].mean():.2f}' for a, e in zip(d['radial'], d['energy']))}，"
                      f"実際に出したエネルギー ÷ クラックのないとき {' '.join(f'{x:.2f}' for x in d['radiated'])}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('run', 'show'))
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--case', choices=tuple(FILLINGS), action='append',
                        help='run で計算する中身（繰り返し指定できる）．省くと liquid と dry')
    args = parser.parse_args()
    run(args.workers, tuple(args.case or ('liquid', 'dry'))) if args.command == 'run' else show()
