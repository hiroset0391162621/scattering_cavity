"""3 次元の弾性波の時間領域の差分法（回転食い違い格子）．空隙や流体の薄い層を含む媒質の波形を作るために使う．

速度の 3 成分を格子点に，応力の 6 成分を箱（格子点 8 つで囲まれた立方体）の中心に置く（Saenger et al. 2000）．応力の
成分がすべて同じ点にあるので，媒質は箱ごとの値をそのまま使える．密度，λ，μ がすべて 0 の箱は空隙になり，その面は
応力が働かない面になる．微分は，箱の辺に沿う差を，向きの同じ 4 本について平均して作る．空間，時間とも 2 次の精度．
外側には吸収境界（CPML．Komatitsch & Martin 2007）を置く．

厚さのないクラックは，クラックの面が通る箱を，面の両側の食い違いが応力を生まない異方的な箱に置き換えて表す
（crack_stiffness．Coates & Schoenberg 1995 の考え方）．密度と，面に沿う向きの硬さは母岩のまま残る．

格子の並び（h は格子間隔）：
    速度    (i h, j h, k h)                             i = 0..nx，j = 0..ny，k = 0..nz
    応力    ((i + 1/2) h, (j + 1/2) h, (k + 1/2) h)     i = 0..nx-1，j = 0..ny-1，k = 0..nz-1
時刻は，応力が n Δt，速度が (n + 1/2) Δt．格子点の密度は，まわりの 8 つの箱の平均とする．外側の面の格子点は動かさない．

速度が格子点ごとに符号を変える並び（市松模様）は，どの箱にもひずみを作らないので，一度できると消えない．これに近い
並びも，ほとんど進まずに残る．力を 1 つの格子点だけに加えたり，クラックの縁や階段状の面に波が当たったりするとできる．
そこで，力は 27 個の格子点に重み (1/4, 1/2, 1/4) の積で分けて加え（spread_force），さらに，箱にひずみを作らない
成分だけを少しずつ弱める（_Checker）．なめらかな波への影響は，格子間隔の 4 乗に比例して小さい．
"""
from dataclasses import dataclass

import numpy as np

COURANT = 1.0                                   # Δt × 最大の P波速度 ÷ h の上限
SPREAD = np.array([0.25, 0.5, 0.25])
# 円盤状のクラックにする範囲の補正（put_crack）．クラック 1 枚の散乱を厳密な解と比べて決めた（validation/disc_grid.py）．
# 母岩の P波と S波の速度の比が √3 のときの値で，ほかの比では確かめていない
TRIM, RAMP = (0.15, 1.0), 1.0


@dataclass
class Model:
    """箱ごとの媒質．どの配列も形は (nx, ny, nz)．空隙の箱は 3 つとも 0 にする．

    cells と stiffness を与えると，その箱だけは λ と μ の代わりに 6 × 6 の行列で応力を決める．cells は箱の通し番号
    （np.ravel_multi_index の値），stiffness の形は (箱の数, 6, 6)．成分の順は xx, yy, zz, xy, xz, yz で，
    せん断ひずみは工学ひずみ（2 ε）で数える．
    """

    density: np.ndarray
    lame: np.ndarray
    shear: np.ndarray
    cells: np.ndarray | None = None
    stiffness: np.ndarray | None = None

    @classmethod
    def uniform(cls, shape, rock, dtype=np.float32):
        mu = rock.rho * rock.vs ** 2
        full = lambda value: np.full(shape, value, dtype)
        return cls(full(rock.rho), full(rock.rho * rock.vp ** 2 - 2 * mu), full(mu))

    @property
    def fastest(self):
        solid = self.density > 0
        return float(np.sqrt((self.lame[solid] + 2 * self.shear[solid]) / self.density[solid]).max())


def side_steps(above):
    """箱ごとの段のベクトル．above は，格子点が面の上側にあるかどうか（形は (nx+1, ny+1, nz+1)）．

    箱の辺のうち，軸の正の向きに進むと下側から上側に移るものの数から，逆に移るものの数を引く（軸ごとに -4 から 4）．
    面の両側が d だけ食い違うと，箱のひずみ（格子点の値の差の平均）には sym(d ⊗ 段) / (4h) が現れる．
    面が通らない箱では 0 になる．戻り値の形は (nx, ny, nz, 3)．
    """
    side = above.astype(np.int8)
    out = np.empty(tuple(n - 1 for n in side.shape) + (3,), np.int8)
    for axis in range(3):
        cut = lambda part: tuple(part if a == axis else slice(None) for a in range(3))
        change = side[cut(slice(1, None))] - side[cut(slice(None, -1))]
        i, j = [a for a in range(3) if a != axis]
        pick = lambda a, b: tuple(slice(a, a - 1 or None) if c == i else slice(b, b - 1 or None) if c == j else slice(None)
                                  for c in range(3))
        out[..., axis] = change[pick(0, 0)] + change[pick(1, 0)] + change[pick(0, 1)] + change[pick(1, 1)]
    return out


def crack_stiffness(lame, shear, normal, opening=1.0, slip=1.0, step=None, spring=0.0):
    """クラックの面が通る箱の，6 × 6 の行列（Coates & Schoenberg 1995 の考え方を，階段状の面に合わせたもの）．

    面の両側が d だけ食い違うと，箱のひずみには sym(d ⊗ step) に比例する分が加わる（side_steps）．自由にする食い違い
    d について，この分が応力を生まないようにする：C − C E (Eᵀ C E + K)⁻¹ Eᵀ C．E の列は，食い違いが作るひずみ．
    step が法線と同じ向きなら，面に働く応力（のうち自由にした食い違いに対応する成分）が 0 になる．階段状の面では
    step は箱ごとに違い，法線とは向きがずれる．法線をそのまま使うと，面に沿うずれが箱の中の硬さに妨げられる．

    opening : 開口（法線の向きの食い違い）を自由にする割合．1 で自由，0 で母岩のまま
    slip    : 面に沿うずれを自由にする割合
    両方 1 なら空のクラック（残りのひずみには，平面応力の母岩として働く），slip だけ 1 なら液体で満たされたクラック
    （開口は変化しない．KawaharaYamashita の条件）．間の値は，クラックの縁の箱を部分的にクラックにするために使う
    （K は対角で，割合 w の成分に (1/w − 1) × Eᵀ C E の対角成分を入れる）．
    spring  : 開口に比例して面に働く応力の係数（ガスのような，圧縮される中身）× 格子間隔．開口 d は箱のひずみ
              d × |step| / (4h) にあたり，箱の中の面の面積は h² × |step| / 4 と数えるので，K の開口の成分に
              spring × 4 / |step| を足す（面が格子の面に重なるときは spring そのもの）．縁の箱では，これも 1/w 倍する
    """
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    m = n if step is None else np.asarray(step, float) / np.linalg.norm(step)
    first = np.cross(n, np.eye(3)[np.abs(n).argmin()])
    first /= np.linalg.norm(first)
    allowed = [(d, share) for d, share in ((n, opening), (first, slip), (np.cross(n, first), slip)) if share > 0]
    full = np.zeros((6, 6))
    full[:3, :3] = lame
    full[:3, :3] += 2 * shear * np.eye(3)
    full[3:, 3:] = shear * np.eye(3)
    if not allowed:
        return full
    strains = np.array([[d[0] * m[0], d[1] * m[1], d[2] * m[2], d[0] * m[1] + d[1] * m[0], d[0] * m[2] + d[2] * m[0],
                         d[1] * m[2] + d[2] * m[1]] for d, _ in allowed]).T
    held = full @ strains
    inner = strains.T @ held
    if spring and opening > 0:
        inner[0, 0] += spring * (1.0 if step is None else 4 / np.linalg.norm(step))
    inner[np.diag_indices_from(inner)] *= [1 / share for _, share in allowed]
    return full - held @ np.linalg.solve(inner, held.T)


def crack_cells(shape, h, centre, normal, radius):
    """円盤状のクラックの面が通る箱のうち，中心が面に沿って radius 以内にあるもの．

    格子点を面の上側と下側に分け，両側の格子点を持つ箱を選ぶ（面にちょうど乗る格子点は下側）．こうすると，面の両側の
    母岩の箱は格子点を共有しない．選ばれる箱の層の厚さは，法線の成分の絶対値の和 × h になる．
    戻り値は (箱の通し番号, 箱ごとの段のベクトル, 箱の中心の，クラックの軸からの距離)．
    """
    centre, normal = np.asarray(centre, float), np.asarray(normal, float) / np.linalg.norm(normal)
    reach = int(np.ceil((radius + 1e-9) / h)) + 2
    low = np.maximum(np.floor(centre / h).astype(int) - reach, 0)
    high = np.minimum(np.floor(centre / h).astype(int) + reach + 1, shape)          # 調べる箱の範囲（low 以上 high 未満）
    at = lambda shift, count: np.stack(np.meshgrid(*[h * (a + shift + np.arange(c)) for a, c in zip(low, count)],
                                                   indexing='ij'), -1) - centre
    steps = side_steps(at(0.0, high - low + 1) @ normal > 1e-9 * h)
    x = at(0.5, high - low)
    height = x @ normal
    away = np.sqrt(np.maximum(np.einsum('...a,...a->...', x, x) - height ** 2, 0.0))
    chosen = steps.any(-1) & (away <= radius)
    index = np.argwhere(chosen) + low
    return np.ravel_multi_index(tuple(index.T), shape), steps[chosen], away[chosen]


def crack_shares(shape, h, centre, normal, radius, kind='dry', trim=TRIM, ramp=RAMP):
    """円盤状のクラックにする箱と，箱ごとに開口とずれを自由にする割合．

    kind : 'dry'（開口もずれも自由），'liquid'（面に沿うずれだけが自由），'void'（箱を空隙にする）
    trim : 開口とずれについて，クラックにする範囲の半径を radius から何格子ぶん小さくするか．差分法のクラックは，
           箱を選んだ範囲より大きいクラックとして働き，その大きさが開口とずれで違うので，その分を引く．
           void では 1 つ目だけを使う
    ramp : 縁で，クラックにする割合を 1 から 0 に変える幅（格子の数）．0 なら箱の中心が範囲の中かどうかで決める
    戻り値は (箱の通し番号, 箱ごとの段のベクトル, 開口の割合, ずれの割合)．void では割合は 1．
    """
    cells, steps, away = crack_cells(shape, h, centre, normal, radius - h * (min(trim) - ramp / 2))
    share = lambda cut: (away <= radius - h * cut).astype(float) if ramp == 0 else np.clip(
        (radius - h * cut - away) / (h * ramp) + 0.5, 0.0, 1.0)
    if kind == 'void':
        used = share(trim[0]) >= 0.5
        return cells[used], steps[used], np.ones(used.sum()), np.ones(used.sum())
    opening = share(trim[0]) if kind == 'dry' else np.zeros(len(cells))
    slip = share(trim[1])
    used = (opening > 0) | (slip > 0)
    return cells[used], steps[used], opening[used], slip[used]


def put_crack(model, h, centre, normal, radius, kind='dry', trim=TRIM, ramp=RAMP, spring=0.0):
    """媒質に円盤状のクラックを 1 枚置く（引数は crack_shares と同じ）．戻り値はクラックにした箱の数．

    spring は，開口に比例して面に働く応力の係数（応力 ÷ 開口）．kind が 'dry' のとき，圧縮される中身（ガス）を表す．
    """
    cells, steps, opening, slip = crack_shares(model.density.shape, h, centre, normal, radius, kind, trim, ramp)
    if kind == 'void':
        for field in (model.density, model.lame, model.shear):
            field.ravel()[cells] = 0.0
        return len(cells)
    key = np.column_stack([steps, np.round(opening, 6), np.round(slip, 6)])
    lame, shear = float(model.lame.ravel()[cells[0]]), float(model.shear.ravel()[cells[0]])
    shapes, which = np.unique(key, axis=0, return_inverse=True)
    matrices = np.array([crack_stiffness(lame, shear, normal, opening=row[3], slip=row[4], step=row[:3], spring=spring * h)
                         for row in shapes])
    model.cells = cells if model.cells is None else np.concatenate([model.cells, cells])
    added = matrices[which.ravel()]
    model.stiffness = added if model.stiffness is None else np.concatenate([model.stiffness, added])
    return len(cells)


def time_step(model, h, safety=0.8):
    """安定に計算できる時間刻み．"""
    return safety * COURANT * h / model.fastest


class _Differences:
    """箱の辺に沿う差を，向きの同じ 4 本について足す（微分 × 4h）．入力の形が (a, b, c) なら出力は (a-1, b-1, c-1)．"""

    def __init__(self, shape, dtype):
        a, b, c = shape
        self.z = np.empty((a, b, c - 1), dtype)
        self.yz = np.empty((a, b - 1, c - 1), dtype)
        self.xz = np.empty((a - 1, b, c - 1), dtype)
        self.y = np.empty((a, b - 1, c), dtype)
        self.xy = np.empty((a - 1, b - 1, c), dtype)

    def __call__(self, field, x=None, y=None, z=None):
        """x, y, z に渡した配列に，それぞれの向きの差を入れる．"""
        if x is not None or y is not None:
            np.add(field[:, :, 1:], field[:, :, :-1], out=self.z)
        if x is not None:
            np.add(self.z[:, 1:], self.z[:, :-1], out=self.yz)
            np.subtract(self.yz[1:], self.yz[:-1], out=x)
        if y is not None:
            np.add(self.z[1:], self.z[:-1], out=self.xz)
            np.subtract(self.xz[:, 1:], self.xz[:, :-1], out=y)
        if z is not None:
            np.add(field[:, 1:], field[:, :-1], out=self.y)
            np.add(self.y[1:], self.y[:-1], out=self.xy)
            np.subtract(self.xy[:, :, 1:], self.xy[:, :, :-1], out=z)


class _Layer:
    """吸収境界（CPML）の 1 つの微分の項．軸 axis の両端の帯で，微分に補正を足す．"""

    def __init__(self, position, low, high, thickness, strength, shift, dt, axis, count, shape, dtype):
        depth = np.maximum(np.maximum(low - position, position - high), 0.0) / thickness
        damping = strength * depth ** 2
        shifted = shift * (1 - np.minimum(depth, 1.0))
        decay = np.exp(-(damping + shifted) * dt)
        gain = np.where(damping > 0, damping / (damping + shifted + 1e-300) * (decay - 1), 0.0)
        self.parts = []
        for ends in (slice(0, count), slice(len(position) - count, len(position))):
            where = tuple(ends if a == axis else slice(None) for a in range(3))
            form = tuple(count if a == axis else 1 for a in range(3))
            size = tuple(count if a == axis else n for a, n in enumerate(shape))
            self.parts.append((where, decay[ends].reshape(form).astype(dtype), gain[ends].reshape(form).astype(dtype),
                               np.zeros(size, dtype), np.empty(size, dtype)))

    def apply(self, derivative):
        for where, decay, gain, memory, work in self.parts:
            memory *= decay
            np.multiply(derivative[where], gain, out=work)
            memory += work
            derivative[where] += memory


class _Checker:
    """速度から，箱にひずみを作らない成分を弱める．

    箱の 8 つの角の値から，角ごとに符号を変える 4 種類の並び（xy, yz, xz, xyz の向きに交互）の大きさを取り出し，
    その並びを角から引く．weight は箱ごとの強さで，市松模様が 1 回で弱まる割合．クラックや空隙の箱では 0 にして，
    面の両側をつながないようにする（面をまたいで弱めると，面のずれまで抑えてしまう）．
    """

    def __init__(self, shape, weight, dtype):
        a, b, c = shape                                           # 格子点の数
        self.weight = (weight / 64).astype(dtype)
        empty = lambda *size: np.empty(size, dtype)
        self.dx, self.dy = empty(a - 1, b, c), empty(a, b - 1, c)
        self.dxy, self.dxz, self.dyz = empty(a - 1, b - 1, c), empty(a - 1, b, c - 1), empty(a, b - 1, c - 1)
        self.size = empty(a - 1, b - 1, c - 1)
        a, b, c = a - 1, b - 1, c - 1                             # 箱の数
        self.gx, self.gy = empty(a - 1, b, c), empty(a, b - 1, c)
        self.gxy, self.gxz, self.gyz = empty(a - 1, b - 1, c), empty(a - 1, b, c - 1), empty(a, b - 1, c - 1)
        self.part, self.total = empty(a - 1, b - 1, c - 1), empty(a - 1, b - 1, c - 1)

    def _back(self, kind, add):
        """箱ごとの並びの大きさ（self.size）を，格子点に戻して self.total に足す．"""
        g = self.size
        g *= self.weight
        if kind in ('xy', 'xyz', 'xz'):
            np.subtract(g[1:], g[:-1], out=self.gx)
        if kind in ('xy', 'xyz'):
            np.subtract(self.gx[:, 1:], self.gx[:, :-1], out=self.gxy)
            (np.add if kind == 'xy' else np.subtract)(self.gxy[:, :, 1:], self.gxy[:, :, :-1], out=self.part)
        elif kind == 'xz':
            np.subtract(self.gx[:, :, 1:], self.gx[:, :, :-1], out=self.gxz)
            np.add(self.gxz[:, 1:], self.gxz[:, :-1], out=self.part)
        else:
            np.subtract(g[:, 1:], g[:, :-1], out=self.gy)
            np.subtract(self.gy[:, :, 1:], self.gy[:, :, :-1], out=self.gyz)
            np.add(self.gyz[1:], self.gyz[:-1], out=self.part)
        if not add:
            self.total[:] = self.part
        elif kind == 'xyz':                                       # 差を 3 回取る並びは，戻すときに符号が変わる
            self.total -= self.part
        else:
            self.total += self.part

    def __call__(self, v):
        np.subtract(v[1:], v[:-1], out=self.dx)
        np.subtract(self.dx[:, 1:], self.dx[:, :-1], out=self.dxy)
        np.add(self.dxy[:, :, 1:], self.dxy[:, :, :-1], out=self.size)
        self._back('xy', False)
        np.subtract(self.dxy[:, :, 1:], self.dxy[:, :, :-1], out=self.size)
        self._back('xyz', True)
        np.subtract(self.dx[:, :, 1:], self.dx[:, :, :-1], out=self.dxz)
        np.add(self.dxz[:, 1:], self.dxz[:, :-1], out=self.size)
        self._back('xz', True)
        np.subtract(v[:, 1:], v[:, :-1], out=self.dy)
        np.subtract(self.dy[:, :, 1:], self.dy[:, :, :-1], out=self.dyz)
        np.add(self.dyz[1:], self.dyz[:-1], out=self.size)
        self._back('yz', True)
        v[1:-1, 1:-1, 1:-1] -= self.total


def node_density(density):
    """格子点の密度（まわりの 8 つの箱の平均）．外側の面を除いた格子点について返す．"""
    total = density[:, :, 1:] + density[:, :, :-1]
    total = total[:, 1:] + total[:, :-1]
    return (total[1:] + total[:-1]) / 8


def spread_force(node, force):
    """格子点 node に加える力 force を，まわりの 27 個の格子点に分ける．戻り値は (格子点の番号, 力) で，形は (27, 3)．"""
    offsets = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing='ij'), -1).reshape(-1, 3)
    weights = SPREAD[offsets[:, 0] + 1] * SPREAD[offsets[:, 1] + 1] * SPREAD[offsets[:, 2] + 1]
    return np.asarray(node) + offsets, weights[:, None] * np.asarray(force, float)


def simulate(model, h, dt, steps, nodes, forces, series, receivers, layer=12, reflection=1e-5, shift=1.0,
             checker=0.5, every=4, dtype=np.float32):
    """格子点に加えた力から出た波の，観測点での速度．

    nodes, forces : 力を加える格子点の番号 (力の数, 3) と，力のベクトル (力の数, 3)．外側の面と吸収境界の中には置かない
    series        : 力の時間変化．時刻 n Δt での値を steps 個
    receivers     : 観測する格子点の番号 (観測点, 3)
    layer         : 吸収境界の厚さ（箱の数）．吸収の強さは，垂直に入る P波の反射が reflection になるように決める．
                    shift は低い周波数や浅い角度で入る波のための項（CPML の α の最大値）
    checker       : 市松模様に近い成分を弱める強さ．every 歩ごとに，この割合だけ弱める．0 なら何もしない．
                    剛性率が 0 の箱と，行列で応力を決める箱（クラック）では行わない
    戻り値は (時刻, 速度)．速度の形は (steps, 観測点, 3)，時刻は (n + 1/2) Δt．
    """
    shape = model.density.shape
    inner = tuple(n - 1 for n in shape)                       # 外側の面を除いた格子点の数
    velocity = [np.zeros(tuple(n + 1 for n in shape), dtype) for _ in range(3)]
    sxx, syy, szz, sxy, sxz, syz = (np.zeros(shape, dtype) for _ in range(6))
    scale = dt / (4 * h)
    heavy = node_density(model.density.astype(float))
    light = np.where(heavy > 0, scale / np.where(heavy > 0, heavy, 1.0), 0.0).astype(dtype)
    lame, shear = (scale * model.lame).astype(dtype), (scale * model.shear).astype(dtype)
    special = model.cells is not None and len(model.cells) > 0
    if special:                                               # 行列で応力を決める箱では，λ と μ による分を 0 にする
        lame.ravel()[model.cells] = 0
        shear.ravel()[model.cells] = 0
        matrix = (scale * model.stiffness).astype(dtype)
        taken = np.empty((len(model.cells), 6), dtype)
    twice = 2 * shear
    to_cells, to_nodes = _Differences(velocity[0].shape, dtype), _Differences(shape, dtype)
    exx, eyy, ezz, first, second, third, fourth = (np.empty(shape, dtype) for _ in range(7))
    pull = [np.empty(inner, dtype) for _ in range(3)]
    one, two = np.empty(inner, dtype), np.empty(inner, dtype)
    middle = (slice(1, -1),) * 3

    # 吸収境界．箱の中心での微分（速度の勾配）と，格子点での微分（応力の勾配）で，位置が半格子ずれる．
    # 微分の項ごとに 1 つ置く．番号は (成分, 微分を取る軸)
    thickness = layer * h
    strength = -3 * model.fastest * np.log(reflection) / (2 * thickness)
    of_velocity, of_stress = {}, {}
    for axis in range(3):
        n = shape[axis]
        for component in range(3):
            of_velocity[component, axis] = _Layer(h * (np.arange(n) + 0.5), thickness, n * h - thickness, thickness,
                                                  strength, shift, dt, axis, layer, shape, dtype)
            of_stress[component, axis] = _Layer(h * np.arange(1, n), thickness, n * h - thickness, thickness,
                                                strength, shift, dt, axis, layer, inner, dtype)

    nodes, receivers = np.asarray(nodes), np.asarray(receivers)
    at, watched = tuple(nodes.T), tuple(receivers.T)
    push = (dt / h ** 3 * np.asarray(forces, float) / heavy[tuple((nodes - 1).T)][:, None]).astype(dtype)
    seen = np.empty((steps, len(receivers), 3), dtype)
    vx, vy, vz = velocity
    solid = model.shear > 0
    if special:
        solid.ravel()[model.cells] = False
    calm = _Checker(vx.shape, checker * solid, dtype) if checker else None
    for step in range(steps):
        # 速度．pull[c] に，成分 c を動かす応力の勾配を集める
        for c, (stress, axis) in enumerate(((sxx, 'x'), (syy, 'y'), (szz, 'z'))):
            to_nodes(stress, **{axis: pull[c]})
            of_stress[c, c].apply(pull[c])
        for stress, a, b in ((sxy, 0, 1), (sxz, 0, 2), (syz, 1, 2)):          # 応力の成分 (a, b)
            to_nodes(stress, **{'xyz'[a]: one, 'xyz'[b]: two})
            of_stress[b, a].apply(one)                                         # a の向きの微分は，成分 b を動かす
            of_stress[a, b].apply(two)
            pull[b] += one
            pull[a] += two
        for c, v in enumerate(velocity):
            pull[c] *= light
            v[middle] += pull[c]
            v[at] += push[:, c] * dtype(series[step])
        # 応力
        to_cells(vx, x=exx, y=first, z=second)
        to_cells(vy, x=third, y=eyy, z=fourth)
        for (c, axis), strain in (((0, 0), exx), ((0, 1), first), ((0, 2), second), ((1, 0), third), ((1, 1), eyy),
                                  ((1, 2), fourth)):
            of_velocity[c, axis].apply(strain)
        first += third
        if special:
            taken[:, 3] = first.ravel()[model.cells]
        first *= shear
        sxy += first
        to_cells(vz, x=first, y=third, z=ezz)
        for axis, strain in ((0, first), (1, third), (2, ezz)):
            of_velocity[2, axis].apply(strain)
        second += first
        fourth += third
        if special:
            for column, field in enumerate((exx, eyy, ezz, None, second, fourth)):
                if field is not None:
                    taken[:, column] = field.ravel()[model.cells]
        second *= shear
        sxz += second
        fourth *= shear
        syz += fourth
        np.add(exx, eyy, out=first)
        first += ezz
        first *= lame
        for stress, normal in ((sxx, exx), (syy, eyy), (szz, ezz)):
            stress += first
            normal *= twice
            stress += normal
        if special:
            change = np.einsum('nab,nb->na', matrix, taken)
            for column, stress in enumerate((sxx, syy, szz, sxy, sxz, syz)):
                stress.ravel()[model.cells] += change[:, column]
        for c, v in enumerate(velocity):
            seen[step, :, c] = v[watched]
            if calm is not None and step % every == every - 1:
                calm(v)
    return dt * (np.arange(steps) + 0.5), seen


def spectrum(time, series, omega):
    """Σ f(t) exp(iωt) Δt．omega は複素数でもよい（虚部が正なら，遅い時刻ほど小さい重みになる）．

    series の先頭の軸が時刻．戻り値の先頭の軸が周波数．
    """
    kernel = np.exp(1j * np.outer(omega, time)) * (time[1] - time[0])
    return np.tensordot(kernel, series, axes=(1, 0))
