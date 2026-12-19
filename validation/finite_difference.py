"""2 次元の弾性波（P–SV）の時間領域の差分法．クラックのない，なめらかに不均質な媒質の波形を作るために使う．

速度と応力を半格子ずらして置き（Virieux 1986），空間は 4 次，時間は 2 次の精度で進める（Levander 1988）．外側には
吸収境界（CPML．Komatitsch & Martin 2007）を置く．媒質は，格子点ごとの密度，λ，μ で与える．クラックは扱えない
（クラックのある媒質は crackscatter.direct で計算する）．

格子の並び（i は x，j は z の番号，h は格子間隔，(x0, z0) は番号 0 の vx の位置）：
    vx        (x0 + i h,          z0 + j h)
    sxx, szz  (x0 + (i + 1/2) h,  z0 + j h)
    sxz       (x0 + i h,          z0 + (j + 1/2) h)
    vz        (x0 + (i + 1/2) h,  z0 + (j + 1/2) h)
時刻は，応力が n Δt，速度が (n + 1/2) Δt．モーメントの震源は sxx, szz の点に置き，モーメントの時間微分を応力から引く．
"""
from dataclasses import dataclass

import numpy as np

C1, C2 = 9 / 8, -1 / 24                         # 4 次精度の差分の係数
COURANT = 1 / (np.sqrt(2) * (C1 - C2))          # Δt × 最大の速度 ÷ h の上限（0.606）
OFFSETS = {'vx': (0.0, 0.0), 'normal': (0.5, 0.0), 'shear': (0.0, 0.5), 'vz': (0.5, 0.5)}   # 格子間隔を単位とする位置のずれ

_IN = slice(2, -2)
# 差分に使う 4 点の切り出し方．前進差分は半格子だけ先，後退差分は半格子だけ手前での微分になる
_FORWARD = (slice(3, -1), _IN, slice(4, None), slice(1, -3))
_BACKWARD = (_IN, slice(1, -3), slice(3, -1), slice(None, -4))


@dataclass
class Model:
    """格子点ごとの媒質．どの配列も形は (n, n)．

    density_vx, density_vz は vx, vz の点での密度，lame と shear は sxx, szz の点での λ と μ，shear_xz は sxz の点での μ．
    """

    density_vx: np.ndarray
    density_vz: np.ndarray
    lame: np.ndarray
    shear: np.ndarray
    shear_xz: np.ndarray

    @classmethod
    def uniform(cls, n, rock):
        mu = rock.rho * rock.vs ** 2
        full = lambda value: np.full((n, n), float(value))
        return cls(full(rock.rho), full(rock.rho), full(rock.rho * rock.vp ** 2 - 2 * mu), full(mu), full(mu))

    @property
    def fastest(self):
        return float(np.sqrt((self.lame + 2 * self.shear) / np.minimum(self.density_vx, self.density_vz)).max())


def time_step(model, h, safety=0.95):
    """安定に計算できる時間刻み．"""
    return safety * COURANT * h / model.fastest


class _Layer:
    """吸収境界（CPML）の 1 つの微分の項．軸 axis の両端の帯で，微分に補正を足す．"""

    def __init__(self, position, low, high, thickness, strength, shift, dt, axis, count, across):
        depth = np.maximum(np.maximum(low - position, position - high), 0.0) / thickness
        damping = strength * depth ** 2
        decay = np.exp(-(damping + shift * (1 - np.minimum(depth, 1.0))) * dt)
        gain = np.where(damping > 0, damping / (damping + shift * (1 - np.minimum(depth, 1.0)) + 1e-300) * (decay - 1), 0.0)
        self.parts = []
        for ends in (slice(0, count), slice(len(position) - count, len(position))):
            shape = (count, 1) if axis == 0 else (1, count)
            where = (ends, slice(None)) if axis == 0 else (slice(None), ends)
            memory = np.zeros((count, across) if axis == 0 else (across, count))
            self.parts.append((where, decay[ends].reshape(shape), gain[ends].reshape(shape), memory))

    def apply(self, derivative):
        for where, decay, gain, memory in self.parts:
            memory *= decay
            memory += gain * derivative[where]
            derivative[where] += memory


def _difference(field, axis, cut, out, work):
    """4 点の差分（C1 で割った値）を out に入れる．cut は _FORWARD か _BACKWARD．"""
    a, b, c, d = ((s, _IN) if axis == 0 else (_IN, s) for s in cut)
    np.subtract(field[a], field[b], out=out)
    np.subtract(field[c], field[d], out=work)
    work *= C2 / C1
    out += work
    return out


def _weights(position, start, h, n):
    """position を挟む 4 点の番号と，3 次の補間の重み．start は番号 0 の点の位置．"""
    u = (np.asarray(position, float) - start) / h
    first = np.clip(np.floor(u).astype(int) - 1, 0, n - 4)
    t = u - first
    nodes = np.arange(4)
    weights = np.ones((len(u), 4))
    for k in nodes:
        for m in nodes[nodes != k]:
            weights[:, k] *= (t - m) / (k - m)
    return first[:, None] + nodes, weights


class Sampler:
    """観測点での値を，まわりの 4 × 4 点から 3 次の補間で取り出す．"""

    def __init__(self, x, z, start_x, start_z, h, n):
        (i, wx), (j, wz) = _weights(x, start_x, h, n), _weights(z, start_z, h, n)
        self.index = (i[:, :, None] * n + j[:, None, :]).reshape(len(i), 16)
        self.weight = (wx[:, :, None] * wz[:, None, :]).reshape(len(i), 16)

    def __call__(self, field):
        return (field.ravel()[self.index] * self.weight).sum(1)


def simulate(model, h, dt, steps, origin, source, moment_rate, receivers, layer=2.0, reflection=1e-5, shift=0.3):
    """モーメントの震源から出た波の，観測点での速度．

    origin      : 番号 0 の vx の位置 (x0, z0)
    source      : 震源を置く sxx, szz の点の番号 (i, j) と，モーメントテンソルの (Mxx, Mzz)．((i, j), (mxx, mzz)) の形
    moment_rate : モーメントの時間微分．時刻 (n + 1/2) Δt での値を steps 個
    receivers   : 観測点の (x の並び, z の並び)
    layer       : 吸収境界の厚さ．吸収の強さは，垂直に入る P波の反射が reflection になるように決める．
                  shift は低い周波数や浅い角度で入る波のための項（CPML の α の最大値）
    戻り値は (時刻, vx, vz)．vx, vz の形は (steps, 観測点)，時刻は (n + 1/2) Δt．
    """
    n = model.shear.shape[0]
    inner = n - 4
    (i0, j0), (mxx, mzz) = source
    x0, z0 = origin
    vx, vz, sxx, szz, sxz = (np.zeros((n, n)) for _ in range(5))
    scale = dt * C1 / h
    light_x, light_z = scale / model.density_vx[_IN, _IN], scale / model.density_vz[_IN, _IN]
    lame, stiff = scale * model.lame[_IN, _IN], scale * (model.lame + 2 * model.shear)[_IN, _IN]
    shear = scale * model.shear_xz[_IN, _IN]
    first, second, work = (np.empty((inner, inner)) for _ in range(3))

    # 吸収境界．微分を取る向きの位置（整数の格子点か，半格子ずれた点か）ごとに係数を作る
    whole, half = h * np.arange(2, n - 2), h * (np.arange(2, n - 2) + 0.5)
    low, high = h * 2 + layer, h * (n - 3) - layer
    strength = -3 * model.fastest * np.log(reflection) / (2 * layer)
    count = int(np.ceil(layer / h)) + 2
    make = lambda position, axis: _Layer(position, low, high, layer, strength, shift, dt, axis, count, inner)
    layers = {name: make(half if staggered else whole, axis)
              for name, staggered, axis in (('sxx_x', False, 0), ('sxz_z', False, 1), ('sxz_x', True, 0), ('szz_z', True, 1),
                                            ('vx_x', True, 0), ('vz_z', False, 1), ('vx_z', True, 1), ('vz_x', False, 0))}

    xs, zs = (np.atleast_1d(np.asarray(v, float)) for v in receivers)
    at_vx = Sampler(xs, zs, x0, z0, h, n)
    at_vz = Sampler(xs, zs, x0 + h / 2, z0 + h / 2, h, n)
    seen_x, seen_z = np.empty((steps, len(xs))), np.empty((steps, len(xs)))
    push = dt / h ** 2
    for step in range(steps):
        # 速度
        layers['sxx_x'].apply(_difference(sxx, 0, _BACKWARD, first, work))
        layers['sxz_z'].apply(_difference(sxz, 1, _BACKWARD, second, work))
        first += second
        first *= light_x
        vx[_IN, _IN] += first
        layers['sxz_x'].apply(_difference(sxz, 0, _FORWARD, first, work))
        layers['szz_z'].apply(_difference(szz, 1, _FORWARD, second, work))
        first += second
        first *= light_z
        vz[_IN, _IN] += first
        # 応力
        layers['vx_x'].apply(_difference(vx, 0, _FORWARD, first, work))
        layers['vz_z'].apply(_difference(vz, 1, _BACKWARD, second, work))
        np.multiply(first, stiff, out=work)
        sxx[_IN, _IN] += work
        np.multiply(second, lame, out=work)
        sxx[_IN, _IN] += work
        first *= lame
        szz[_IN, _IN] += first
        second *= stiff
        szz[_IN, _IN] += second
        layers['vx_z'].apply(_difference(vx, 1, _FORWARD, first, work))
        layers['vz_x'].apply(_difference(vz, 0, _BACKWARD, second, work))
        first += second
        first *= shear
        sxz[_IN, _IN] += first
        sxx[i0, j0] -= push * mxx * moment_rate[step]
        szz[i0, j0] -= push * mzz * moment_rate[step]
        seen_x[step], seen_z[step] = at_vx(vx), at_vz(vz)
    return dt * (np.arange(steps) + 0.5), seen_x, seen_z


def node_positions(n, h, origin, kind):
    """kind（'vx'，'normal'，'shear'，'vz'）の点の (x, z)．それぞれ長さ n の並び．"""
    dx, dz = OFFSETS[kind]
    return origin[0] + h * (np.arange(n) + dx), origin[1] + h * (np.arange(n) + dz)


def spectrum(time, series, omega):
    """Σ f(t) exp(iωt) Δt．omega は複素数でもよい（虚部が正なら，遅い時刻ほど小さい重みになる）．

    series の先頭の軸が時刻．戻り値の先頭の軸が周波数．
    """
    kernel = np.exp(1j * np.outer(omega, time)) * (time[1] - time[0])
    return np.tensordot(kernel, series, axes=(1, 0))
