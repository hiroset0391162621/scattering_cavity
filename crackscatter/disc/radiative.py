"""円盤状クラックのモデルから，エネルギーの包絡線を直接求める．3 次元の放射伝達のモンテカルロ計算．

粒の動かし方は 2 次元の radiative.py と同じで，違うのは次の点である．

- 粒は 3 次元の空間を動く．散乱のあとの向きは，散乱角を pattern から選び，進行方向のまわりの角度は一様に選ぶ．
- エネルギー密度は，原点を中心とする球殻（半径 radii，厚さ ring_width）の体積と時間の区間で平均した値 [1/m³]．
- region_radius はクラックのある球の半径，clear_radius は震源のまわりのクラックのない球の半径．
- S波の振動の向きは追わない（散乱の向きの分布は，振動の向きについて平均したもの）．

答えのわかっている場合との比較は validation/disc.py（walk）にある．
"""
import numpy as np

from ..radiative import AT_ONCE, Envelope, _deposit, _emit
from .theory import coherent_wave
from .transport import energy_transport


def energy_velocity(rock, population, freqs, step=0.02):
    """エネルギーが進む速さ [m/s]．形は (周波数, 2) で，P波と S波．

    平均的な波の群速度を使い，母岩の速度を上限とする（考え方は 2 次元の energy_velocity と同じ）．
    """
    freqs = np.atleast_1d(np.asarray(freqs, float))
    below, above = (coherent_wave(rock, population, freqs * (1 + shift)) for shift in (-step, step))
    speeds = []
    for kind, top in (('P', rock.vp), ('S', rock.vs)):
        change = getattr(above, kind).wavenumber.real - getattr(below, kind).wavenumber.real
        group = 4 * np.pi * step * freqs / np.where(change > 0, change, 1e-300)
        speeds.append(np.minimum(group, top))
    return np.stack(speeds, -1)


def energy_envelope(rock, population, freqs, weights, radii, time_edges, region_radius=None, p_share=1.0,
                    n=200_000, seed=0, *, absorption_time=np.inf, clear_radius=0.0, ring_width=None,
                    speed='group', batches=8):
    """円盤状クラックの直径，密度，中身から，エネルギー密度の時間変化（Envelope．値は [1/m³]）を求める．

    population      : Family またはその並び．density は Σa³/体積，length は直径，向きはランダムに限る
    freqs, weights  : 帯域を代表する周波数 [Hz] と，その重み（None なら等しい重み）
    radii           : 球殻の半径 [m]．震源からの距離にあたる
    time_edges      : 時間の区間の区切り [s]
    region_radius   : クラックのある球の半径 [m]．None なら無限に広がっているとする．半径の並びも可
    p_share         : 震源が出すエネルギーのうち P波の割合
    n, seed         : 粒の数と，乱数の種
    absorption_time : 追加の吸収の時定数 [s]
    clear_radius    : 震源のまわりの，クラックのない球の半径 [m]
    speed           : 'group' なら energy_velocity の値（群速度），'phase' なら平均的な波の位相速度
    ring_width, batches は random_walk を参照．

    母岩に吸収（rock.qp, rock.qs）があれば，P波と S波それぞれに 角周波数 / Q の割合の吸収として加える．
    """
    if speed not in ('group', 'phase'):
        raise ValueError("speed は 'group' か 'phase'")
    freqs = np.atleast_1d(np.asarray(freqs, float))
    transport = energy_transport(rock, population, freqs)
    with np.errstate(divide='ignore'):
        rate = 1 / np.broadcast_to(np.asarray(absorption_time, float), (len(freqs), 2))
        rate = rate + 2 * np.pi * freqs[:, None] / np.array([rock.qp, rock.qs])
        absorption_time = 1 / rate
    velocity = energy_velocity(rock, population, freqs) if speed == 'group' else None
    return random_walk(transport, radii, time_edges, weights, region_radius, p_share, n, seed,
                       absorption_time=absorption_time, clear_radius=clear_radius, ring_width=ring_width,
                       velocity=velocity, outside_velocity=(rock.vp, rock.vs), batches=batches)


def random_walk(transport, radii, time_edges, weights=None, region_radius=None, p_share=1.0, n=200_000, seed=0,
                *, absorption_time=np.inf, clear_radius=0.0, ring_width=None, velocity=None, outside_velocity=None,
                batches=8):
    """energy_transport（3 次元）の結果から，エネルギー密度の時間変化（Envelope）を求める．

    引数の意味は 2 次元の random_walk と同じで，リングが球殻に，円が球に変わる．transport の angle は散乱角
    （0 から π），pattern は進行方向のまわりの角度について積分した値であること．
    """
    radii = np.atleast_1d(np.asarray(radii, float))
    edges = np.asarray(time_edges, float)
    speed = np.stack([transport.P.velocity, transport.S.velocity], -1).astype(float)        # (周波数, 波)
    n_freq = len(speed)
    if velocity is not None:
        speed = np.broadcast_to(np.asarray(velocity, float), (n_freq, 2))
    step = transport.angle[1] - transport.angle[0]
    chance = np.asarray(transport.pattern, float).reshape(n_freq, 2, -1) * step             # (周波数, 波, 行き先)
    rate = chance.sum(-1)                                   # 単位距離あたりに散乱される割合
    with np.errstate(divide='ignore', invalid='ignore'):
        free = 1 / rate
        cumulative = np.cumsum(chance / np.where(rate > 0, rate, 1.0)[..., None], axis=-1)
        absorbed = speed / np.stack([transport.P.absorption_length, transport.S.absorption_length], -1)
        extra = 1 / np.broadcast_to(np.asarray(absorption_time, float), (n_freq, 2))
    outside = speed if outside_velocity is None else np.broadcast_to(np.asarray(outside_velocity, float), (n_freq, 2))
    several = region_radius is not None and np.ndim(region_radius) > 0
    regions = np.sort(np.asarray(region_radius, float).ravel()) if several else None        # 小さい順
    if several:
        given, region_radius = np.asarray(region_radius, float).ravel(), None if np.isinf(regions[-1]) else regions[-1]
    if region_radius is not None and clear_radius >= (regions[0] if several else region_radius):
        raise ValueError('clear_radius は region_radius より小さくすること')
    if ring_width is None:
        ring_width = min(speed.min() * np.diff(edges).min(), 0.1 * radii[radii > 0].min())
    order = np.argsort(radii)                               # 球殻は小さい順に並べて計算し，最後に元の順に戻す
    inner, outer = np.maximum(radii[order] - ring_width / 2, 0.0), radii[order] + ring_width / 2
    if several and outer.max() > regions[0]:
        raise ValueError('region_radius を並びで与えるときは，どの球殻も最も小さい球の中にあること')
    weights = np.full(n_freq, 1 / n_freq) if weights is None else np.asarray(weights, float) / np.sum(weights)
    share = np.broadcast_to(np.asarray(p_share, float), (n_freq,))
    tables = dict(speed=speed, outside=outside, free=free, cumulative=cumulative, angle=np.asarray(transport.angle),
                  inside_decay=absorbed + extra, outside_decay=extra)
    per_batch = max(n // batches, 4 * n_freq)
    seeds = np.random.SeedSequence(seed).spawn(batches)
    density = np.empty((batches, *((len(regions),) if several else ()), 2, len(radii), len(edges) - 1))
    for b in range(batches):
        rng = np.random.default_rng(seeds[b])
        index, mode, weight = _emit(per_batch, weights, share)
        tally = np.zeros(density.shape[1:])
        for start in range(0, len(index), AT_ONCE):
            part = slice(start, start + AT_ONCE)
            _follow(tally, index[part], mode[part], weight[part], tables, (clear_radius, region_radius),
                    inner, outer, edges, rng, regions)
        density[b] = tally / (4 * np.pi / 3 * (outer ** 3 - inner ** 3))[:, None] / np.diff(edges)
    density[..., order, :] = density.copy()

    def envelope(part):
        """組ごとの値 part（組, 波, 球殻, 区間）から Envelope を作る．"""
        mean = part.mean(0)
        error = part.std(0, ddof=1) / np.sqrt(batches)
        total_error = part.sum(1).std(0, ddof=1) / np.sqrt(batches)
        return Envelope(radii, edges, float(ring_width), mean[0], mean[1], error[0], error[1], total_error)

    if not several:
        return envelope(density)
    density = np.cumsum(density, axis=1)                    # ある半径での結果は，その半径を越えるまでの分の合計
    return [envelope(density[:, k]) for k in np.searchsorted(regions, given)]


def _isotropic(rng, n):
    """球面上で一様な向き．形は (n, 3)．"""
    cosine, azimuth = rng.uniform(-1, 1, n), rng.uniform(0, 2 * np.pi, n)
    sine = np.sqrt(1 - cosine ** 2)
    return np.stack([sine * np.cos(azimuth), sine * np.sin(azimuth), cosine], -1)


def _turn(direction, polar, azimuth):
    """向き direction（単位ベクトル）を，角度 polar だけ曲げる．azimuth は，もとの向きのまわりの角度．"""
    dx, dy, dz = direction.T
    flat = np.hypot(dx, dy)
    upright = flat < 1e-12
    safe = np.where(upright, 1.0, flat)
    first = np.stack([np.where(upright, 1.0, dz * dx / safe), np.where(upright, 0.0, dz * dy / safe),
                      np.where(upright, 0.0, -flat)], -1)
    second = np.stack([np.where(upright, 0.0, -dy / safe), np.where(upright, 1.0, dx / safe), np.zeros_like(dx)], -1)
    side = np.cos(azimuth)[:, None] * first + np.sin(azimuth)[:, None] * second
    turned = np.cos(polar)[:, None] * direction + np.sin(polar)[:, None] * side
    return turned / np.linalg.norm(turned, axis=-1, keepdims=True)


def _follow(tally, index, mode, weight, tables, zone, inner, outer, edges, rng, regions=None):
    """粒を時刻 0 から edges[-1] まで動かし，球殻の中で過ごした時間（重みつき）を tally[波, 球殻, 区間] に足す．

    2 次元の _follow と同じ手順．まっすぐ進む間の原点からの距離は，進む向きに測った位置と，原点に最も近づく
    ときの距離だけで決まるので，球殻の中で過ごした時間は 2 次元の _deposit でそのまま求まる．
    """
    clear, region = zone
    speed, free, cumulative, angle = tables['speed'], tables['free'], tables['cumulative'], tables['angle']
    n, step, n_angles = len(index), angle[1] - angle[0], len(angle)
    stacked = (cumulative.reshape(-1, 2 * n_angles) + 2 * np.arange(2 * len(cumulative))[:, None]).ravel()
    mode, weight = mode.copy(), weight.copy()
    position, t = np.zeros((n, 3)), np.zeros(n)
    direction = _isotropic(rng, n)
    alive = np.ones(n, bool)
    bare = np.full(n, clear > 0)                                # クラックのない球の中にいる
    shells_outside = region is not None and outer.max() > region
    reached = None if regions is None else np.zeros(n)          # これまでの折れ点での，原点からの距離の最大
    while alive.any():
        i = np.flatnonzero(alive)
        f, m, empty = index[i], mode[i], bare[i]
        v = np.where(empty, tables['outside'][f, m], speed[f, m])
        decay = np.where(empty, tables['outside_decay'][f, m], tables['inside_decay'][f, m])
        scale = np.where(empty, np.inf, free[f, m])
        to_scatter = np.where(np.isfinite(scale), scale, 1.0) * rng.standard_exponential(len(i))
        to_scatter[~np.isfinite(scale)] = np.inf
        along = np.sum(position[i] * direction[i], -1)          # 進む向きに測った位置．原点に最も近い点が 0
        miss = np.maximum(np.sum(position[i] ** 2, -1) - along ** 2, 0.0)   # 原点に最も近づくときの距離の 2 乗
        enters = np.zeros(len(i), bool)                         # このまま進むと，クラックのない球に入る
        to_wall = np.full(len(i), np.inf)
        if region is not None:
            to_wall = -along + np.sqrt(np.maximum(region ** 2 - miss, 0.0))
        if clear > 0:
            enters = ~empty & (along < 0) & (miss < clear ** 2)
            reach = np.sqrt(np.maximum(clear ** 2 - miss, 0.0))
            to_wall = np.where(empty, -along + reach, np.where(enters, np.maximum(-along - reach, 0.0), to_wall))
        choices = np.array([to_scatter, v * (edges[-1] - t[i]), to_wall])   # 散乱，計算の終わり，境目
        event, length = choices.argmin(0), choices.min(0)
        level = None if regions is None else np.minimum(np.searchsorted(regions, reached[i]), len(regions) - 1)
        aside, zero, one = np.sqrt(miss), np.zeros(len(i)), np.ones(len(i))
        _deposit(tally, m, aside, along, zero, one, t[i], v, length, weight[i], decay, inner, outer, edges, level)
        weight[i] *= np.exp(-decay * length / v)
        position[i] += length[:, None] * direction[i]
        t[i] += length / v
        if regions is not None:
            reached[i] = np.maximum(reached[i], np.linalg.norm(position[i], axis=-1))
        crossed = event == 2
        switch = i[crossed & (empty | enters)]                  # クラックのない球に出入りした
        bare[switch] = ~bare[switch]
        gone = crossed & ~(empty | enters)                      # クラックのある球の外に出た．もう戻らない
        if shells_outside and gone.any():
            k = i[gone]
            v_out = tables['outside'][index[k], mode[k]]
            along_out = np.sum(position[k] * direction[k], -1)
            aside_out = np.sqrt(np.maximum(np.sum(position[k] ** 2, -1) - along_out ** 2, 0.0))
            _deposit(tally, mode[k], aside_out, along_out, np.zeros(len(k)), np.ones(len(k)), t[k], v_out,
                     v_out * (edges[-1] - t[k]), weight[k], tables['outside_decay'][index[k], mode[k]], inner, outer,
                     edges)
        alive[i[(event == 1) | gone]] = False
        hit = i[event == 0]
        if len(hit):
            group = index[hit] * 2 + mode[hit]                  # 周波数と波の種類ごとに，行き先の表が違う
            pick = np.searchsorted(stacked, rng.random(len(hit)) + 2 * group) - group * 2 * n_angles
            pick = np.minimum(pick, 2 * n_angles - 1)
            polar = angle[pick % n_angles] + rng.uniform(-step / 2, step / 2, len(hit))
            direction[hit] = _turn(direction[hit], polar, rng.uniform(0, 2 * np.pi, len(hit)))
            mode[hit] = pick // n_angles
