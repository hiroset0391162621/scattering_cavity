"""クラックのモデルから，エネルギーの包絡線（エンベロープ）を直接求める．2 次元の放射伝達のモンテカルロ計算．

energy_transport が返す量（速度，平均自由行程，P波と S波の変換を含む散乱の向きの分布，吸収）をそのまま使い，
エネルギーの粒を時間を追って動かす．時刻 0 に原点から等方的に出た単位のエネルギーが，原点を中心とするリング
（円環）と時間の区間ごとにどれだけの密度になるかを，P波と S波に分けて返す．合わせ込む量はない．

- 粒は，波の種類，位置，向き，重み（エネルギー）を持つ．次に散乱されるまでの距離は平均自由行程の指数分布から，
  散乱のあとの波の種類と向きは pattern から選ぶ（validation/transport_check.py の random_walk と同じ選び方）．
- 粒が進む速さには，平均的な波の群速度を使う（energy_velocity）．包絡線が進む速さにあたる．
- 吸収は，重みを時間とともに減らして表す．
- region_radius を与えると，クラックは原点を中心とするその半径の円の中だけにあるとする．円の外に出た粒は
  散乱されずに飛び続け，戻らない．震源のまわりにクラックのない円（clear_radius）を置くこともできる．
  クラックのあるところとないところの境目での反射や屈折は考えない．region_radius に半径の並びを与えると，
  同じ粒の動きから，それぞれの半径での結果を一度に求める（円の外に出た粒は戻らないので，ある半径での結果は，
  粒がその半径を越えるまでの分だけを足したものになる）．
- エネルギー密度は，粒がリングの中で過ごした時間から求める．リングの面積と時間の区間で平均した値になる．

1 つの帯域の中でも散乱の強さは周波数で変わるので，いくつかの周波数に重みをつけて平均できる．
答えのわかっている場合との比較は validation/one_stage.py（checks）にある．
"""
from dataclasses import dataclass

import numpy as np

from .theory import coherent_wave
from .transport import energy_transport

AT_ONCE = 50_000        # 一度に動かす粒の数（メモリの節約）


@dataclass
class Envelope:
    """エネルギー密度の時間変化．震源が出したエネルギーを 1 とした値 [1/m²] で，形は (リング, 時間の区間)．

    値は，リングの面積と時間の区間で平均したもの．*_error はモンテカルロ計算の標準誤差で，粒をいくつかの組に
    分けて別々に計算したときの，組の間のばらつきから求める．
    """

    radii: np.ndarray
    time_edges: np.ndarray
    ring_width: float
    P: np.ndarray
    S: np.ndarray
    P_error: np.ndarray
    S_error: np.ndarray
    total_error: np.ndarray

    @property
    def time(self):
        """時間の区間の中央 [s]．"""
        return (self.time_edges[:-1] + self.time_edges[1:]) / 2

    @property
    def total(self):
        return self.P + self.S


def energy_velocity(rock, population, freqs, step=0.02):
    """エネルギーが進む速さ [m/s]．形は (周波数, 2) で，P波と S波．

    平均的な波の群速度（波数の実部を周波数で微分した値の逆数）を使い，母岩の速度を上限とする．波長がクラックより
    十分長ければ平均的な波の速度（位相速度）と同じになり，短ければ母岩の速度になる．その間では位相速度が周波数と
    ともに上がるので，波のまとまり（包絡線）は位相速度より速く進む．散乱による減衰が強い帯域では，群速度が母岩の
    速度を超える値になるが，波の先頭は母岩の速度より速く進めないので，そこで頭打ちにする．

    step は微分に使う周波数の幅（周波数に対する割合）．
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
                    arrangement=None, speed='group', batches=8):
    """クラックの長さ，密度，中身から，エネルギー密度の時間変化（Envelope）を求める．

    population      : Family またはその並び（向きはランダムに限る）
    freqs, weights  : 帯域を代表する周波数 [Hz] と，その重み（None なら等しい重み）
    radii           : リングの半径 [m]．震源からの距離にあたる
    time_edges      : 時間の区間の区切り [s]
    region_radius   : クラックのある円の半径 [m]．None なら無限に広がっているとする．半径の並びを与えると，
                      それぞれの半径での結果（Envelope の並び）を返す（random_walk を参照）
    p_share         : 震源が出すエネルギーのうち P波の割合
    n, seed         : 粒の数と，乱数の種
    absorption_time : 追加の吸収の時定数 [s]
    clear_radius    : 震源のまわりの，クラックのない円の半径 [m]
    arrangement     : arrangement_effect の結果（freqs と同じ周波数で求めたもの）
    speed           : クラックのあるところでエネルギーが進む速さ．'group' なら energy_velocity の値（群速度），
                      'phase' なら平均的な波の位相速度
    ring_width, batches は random_walk を参照．

    母岩に吸収（rock.qp, rock.qs）があれば，P波と S波それぞれに 角周波数 / Q の割合の吸収として加える．クラックが
    母岩の吸収を少し変える効果は含めない．クラックのないところでは母岩の速度で進む．
    """
    if speed not in ('group', 'phase'):
        raise ValueError("speed は 'group' か 'phase'")
    freqs = np.atleast_1d(np.asarray(freqs, float))
    transport = energy_transport(rock, population, freqs, arrangement)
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
    """energy_transport の結果から，エネルギー密度の時間変化（Envelope）を求める．

    transport        : energy_transport の結果．周波数が複数あれば weights で平均する
    radii            : リングの半径 [m]
    time_edges       : 時間の区間の区切り [s]（小さい順）．最後の値まで計算する
    weights          : 周波数ごとの重み．None なら等しい重み
    region_radius    : クラックのある円の半径 [m]．None なら無限に広がっているとする．半径の並び（np.inf も可）を
                       与えると，最も大きい半径で粒を動かし，それぞれの半径での結果を，与えた順の Envelope の並びで
                       返す．粒がその半径を越えるまでにリングに残した分だけを足すので，半径ごとに計算し直した場合と
                       同じ量になる．このときは，どのリングも最も小さい円の中にあること
    p_share          : 震源が出すエネルギーのうち P波の割合（周波数ごとの配列も可）
    n, seed          : 粒の数と，乱数の種
    absorption_time  : クラックの中身による吸収とは別に加える吸収の時定数 [s]．数値 1 つ，(P, S) の組，
                       または (周波数, 2) の配列．クラックのないところでも働く
    clear_radius     : 震源のまわりの，クラックのない円の半径 [m]
    ring_width       : リングの幅 [m]．None なら，最も遅い波が最も短い時間の区間に進む距離と，最小の半径の
                       1/10 のうち小さい方．広げると誤差は減るが，直達波の到着が 幅 ÷ 速度 だけぼやける
    velocity         : クラックのあるところでエネルギーが進む速さ [m/s]．(P, S) の組か (周波数, 2) の配列．
                       None なら transport の速度（平均的な波の位相速度）．energy_velocity を参照
    outside_velocity : クラックのないところでの速度 (P, S) [m/s]．None ならクラックのあるところと同じ
    batches          : 誤差を見積もるために粒を分ける組の数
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
    order = np.argsort(radii)                               # リングは小さい順に並べて計算し，最後に元の順に戻す
    inner, outer = np.maximum(radii[order] - ring_width / 2, 0.0), radii[order] + ring_width / 2
    if several and outer.max() > regions[0]:
        raise ValueError('region_radius を並びで与えるときは，どのリングも最も小さい円の中にあること')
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
        density[b] = tally / (np.pi * (outer ** 2 - inner ** 2))[:, None] / np.diff(edges)
    density[..., order, :] = density.copy()

    def envelope(part):
        """組ごとの値 part（組, 波, リング, 区間）から Envelope を作る．"""
        mean = part.mean(0)
        error = part.std(0, ddof=1) / np.sqrt(batches)
        total_error = part.sum(1).std(0, ddof=1) / np.sqrt(batches)
        return Envelope(radii, edges, float(ring_width), mean[0], mean[1], error[0], error[1], total_error)

    if not several:
        return envelope(density)
    density = np.cumsum(density, axis=1)                    # ある半径での結果は，その半径を越えるまでの分の合計
    return [envelope(density[:, k]) for k in np.searchsorted(regions, given)]


def _emit(n, weights, share):
    """n 個ほどの粒を周波数と波の種類に割り振る．戻り値は (周波数の番号, 波の種類, 重み) で，重みの合計は 1．"""
    index, mode, weight = [], [], []
    for f, (w, p) in enumerate(zip(weights, share)):
        if w <= 0:
            continue
        count = max(int(round(n * w)), 2)
        n_p = int(round(count * p))
        if 0 < p < 1:
            n_p = min(max(n_p, 1), count - 1)
        for m, c, energy in ((0, n_p, w * p), (1, count - n_p, w * (1 - p))):
            index.append(np.full(c, f))
            mode.append(np.full(c, m))
            weight.append(np.full(c, energy / max(c, 1)))
    return np.concatenate(index), np.concatenate(mode), np.concatenate(weight)


def _follow(tally, index, mode, weight, tables, zone, inner, outer, edges, rng, regions=None):
    """粒を時刻 0 から edges[-1] まで動かし，リングの中で過ごした時間（重みつき）を tally[波, リング, 区間] に足す．

    zone は (震源のまわりのクラックのない円の半径, クラックのある円の半径)．後者は None なら無限．
    散乱されるまでの距離は指数分布なので，境目を越えるたびに選び直しても結果は変わらない．

    regions（小さい順の半径の並び）を与えると，tally[段, 波, リング, 区間] に分けて足す．段は，粒がそれまでに
    越えた半径の数．粒はまっすぐ進むので，原点からの距離が最大になるのは折れ点（散乱や境目の点）であり，
    折れ点での距離の最大を覚えておけば足りる．リングは最も小さい半径より内側にあること．
    """
    clear, region = zone
    speed, free, cumulative, angle = tables['speed'], tables['free'], tables['cumulative'], tables['angle']
    n, step, n_angles = len(index), angle[1] - angle[0], len(angle)
    # 表を 1 列につなぐ．表ごとに 2 ずつずらしてあるので，1 回の探索で自分の表の中の位置が決まる
    stacked = (cumulative.reshape(-1, 2 * n_angles) + 2 * np.arange(2 * len(cumulative))[:, None]).ravel()
    mode, weight = mode.copy(), weight.copy()
    x, z, t = np.zeros(n), np.zeros(n), np.zeros(n)
    heading = rng.uniform(0, 2 * np.pi, n)
    alive = np.ones(n, bool)
    bare = np.full(n, clear > 0)                                # クラックのない円の中にいる
    rings_outside = region is not None and outer.max() > region
    reached = None if regions is None else np.zeros(n)          # これまでの折れ点での，原点からの距離の最大
    while alive.any():
        i = np.flatnonzero(alive)
        f, m, empty = index[i], mode[i], bare[i]
        dx, dz = np.sin(heading[i]), np.cos(heading[i])
        v = np.where(empty, tables['outside'][f, m], speed[f, m])
        decay = np.where(empty, tables['outside_decay'][f, m], tables['inside_decay'][f, m])
        scale = np.where(empty, np.inf, free[f, m])
        to_scatter = np.where(np.isfinite(scale), scale, 1.0) * rng.standard_exponential(len(i))
        to_scatter[~np.isfinite(scale)] = np.inf
        along = x[i] * dx + z[i] * dz                           # 進む向きに測った位置．原点に最も近い点が 0
        miss = x[i] ** 2 + z[i] ** 2 - along ** 2               # 原点に最も近づくときの距離の 2 乗
        enters = np.zeros(len(i), bool)                         # このまま進むと，クラックのない円に入る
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
        _deposit(tally, m, x[i], z[i], dx, dz, t[i], v, length, weight[i], decay, inner, outer, edges, level)
        weight[i] *= np.exp(-decay * length / v)
        x[i] += length * dx
        z[i] += length * dz
        t[i] += length / v
        if regions is not None:
            reached[i] = np.maximum(reached[i], np.hypot(x[i], z[i]))
        crossed = event == 2
        switch = i[crossed & (empty | enters)]                  # クラックのない円に出入りした
        bare[switch] = ~bare[switch]
        gone = crossed & ~(empty | enters)                      # クラックのある円の外に出た．もう戻らない
        if rings_outside and gone.any():
            k = i[gone]
            v_out = tables['outside'][index[k], mode[k]]
            _deposit(tally, mode[k], x[k], z[k], dx[gone], dz[gone], t[k], v_out, v_out * (edges[-1] - t[k]),
                     weight[k], tables['outside_decay'][index[k], mode[k]], inner, outer, edges)
        alive[i[(event == 1) | gone]] = False
        hit = i[event == 0]
        if len(hit):
            group = index[hit] * 2 + mode[hit]                  # 周波数と波の種類ごとに，行き先の表が違う
            pick = np.searchsorted(stacked, rng.random(len(hit)) + 2 * group) - group * 2 * n_angles
            pick = np.minimum(pick, 2 * n_angles - 1)
            heading[hit] += angle[pick % n_angles] + rng.uniform(-step / 2, step / 2, len(hit))
            mode[hit] = pick // n_angles


def _deposit(tally, mode, x, z, dx, dz, start, speed, length, weight, decay, inner, outer, edges, level=None):
    """まっすぐ進む間にリングの中で過ごした時間に重みを掛け，時間の区間ごとに tally に足す．

    位置 (x, z) から向き (dx, dz) へ，時刻 start から速さ speed で距離 length だけ進む．重みは出発時に weight で，
    時間あたり decay の割合で減る．inner と outer（リングの内側と外側の半径）は小さい順に並んでいること．
    level（粒ごとの段の番号）を与えると，tally[段, 波, リング, 区間] に足す．
    """
    along = x * dx + z * dz                                     # 進む向きに測った位置．原点に最も近い点が 0
    ahead = along + length
    miss = np.maximum(x * x + z * z - along ** 2, 0.0)          # 原点に最も近づくときの距離の 2 乗
    passes = (along <= 0) & (ahead >= 0)                        # 進む間に，原点に最も近い点を通る
    nearest = np.sqrt(miss + np.where(passes, 0.0, np.minimum(along ** 2, ahead ** 2)))
    farthest = np.sqrt(miss + np.maximum(along ** 2, ahead ** 2))
    # 通る可能性のあるリングだけを，(粒, リング) の組として並べる
    lowest = np.searchsorted(outer, nearest, side='right')
    count = np.maximum(np.searchsorted(inner, farthest, side='left') - lowest, 0)
    i = np.repeat(np.arange(len(x)), count)
    if not len(i):
        return
    j = np.arange(len(i)) - np.repeat(np.cumsum(count) - count, count) + lowest[i]
    far = np.sqrt(np.maximum(outer[j] ** 2 - miss[i], 0.0))
    near = np.sqrt(np.maximum(inner[j] ** 2 - miss[i], 0.0))
    for low, high in ((-far, -near), (near, far)):              # 原点に近づく側と，遠ざかる側
        first = np.clip(low - along[i], 0.0, length[i])
        last = np.clip(high - along[i], 0.0, length[i])
        keep = last > first
        k = i[keep]
        if not len(k):
            continue
        begin = start[k] + first[keep] / speed[k]
        end = start[k] + last[keep] / speed[k]
        at_begin = weight[k] * np.exp(-decay[k] * (begin - start[k]))
        row = mode[k] * len(inner) + j[keep]
        if level is not None:
            row = row + level[k] * 2 * len(inner)
        _spread(tally, row, begin, end, at_begin, decay[k], edges)


def _spread(tally, row, begin, end, weight, decay, edges):
    """時刻 begin から end までの滞在を時間の区間に分け，重みの時間積分を足す．weight は begin での重み．"""
    n_bins = len(edges) - 1
    keep = (end > edges[0]) & (begin < edges[-1])
    row, begin, end, weight, decay = (v[keep] for v in (row, begin, end, weight, decay))
    start = np.maximum(begin, edges[0])
    weight = weight * np.exp(-decay * (start - begin))
    end = np.minimum(end, edges[-1])
    k = np.clip(np.searchsorted(edges, start, side='right') - 1, 0, n_bins - 1)
    while len(start):
        stop = np.minimum(end, edges[k + 1])
        span = stop - start
        loss = decay * span
        small = loss < 1e-8
        mean = np.where(small, 1 - loss / 2, -np.expm1(-loss) / np.where(small, 1.0, loss))     # 区間内の重みの平均
        tally += np.bincount(row * n_bins + k, weight * span * mean, tally.size).reshape(tally.shape)
        more = end > stop
        row, end, decay, k = row[more], end[more], decay[more], k[more] + 1
        weight, start = weight[more] * np.exp(-loss[more]), stop[more]
