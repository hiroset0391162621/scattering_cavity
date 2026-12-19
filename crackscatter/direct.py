"""多数のクラックによる P-SV 波の多重散乱を，クラック間の相互作用をすべて含めて解く．

1つの周波数について，各クラックの開口とすべりを未知数とする連立方程式を作る．
  (自分のずれによる応力 + 中身の応力) - (他のクラックのずれによる応力) = 入射波の応力
クラック間の項は弾性波の式をそのまま使い，近い組ほど積分点を増やす．
"""
import numpy as np
from scipy.linalg import lu_factor, lu_solve

from .basis import quadrature
from .crack import basis_size, self_traction
from .kernel import HankelTable, Medium, traction_operator
from .population import point_segment_distance, segment_gap
from .sources import PlaneWave

CHUNK = 150_000        # 一度に計算する積分点の組の数（メモリの節約）
BYTES = 24             # 行列の 1 要素に使うメモリ（倍精度の行列と単精度の分解）


def _node_count(n_basis, half_length, gap):
    """積分点の数．相手が近いほど増やす．計算をまとめやすいように，とびとびの値に切り上げる．"""
    wanted = n_basis + 3 + 6 * half_length / gap
    return np.ceil(1.15 ** np.ceil(np.log(wanted) / np.log(1.15)) - 1e-9).astype(int)


def _grouped(*keys):
    """キーの組が同じものをまとめ，(キーの組, 添字) を順に返す．"""
    order = np.lexsort(keys)
    table = np.stack(keys)[:, order]
    cuts = np.flatnonzero(np.any(np.diff(table, axis=1) != 0, axis=0)) + 1
    for part in np.split(order, cuts):
        if len(part):
            yield tuple(int(k[part[0]]) for k in keys), part


def _chunks(index, size):
    for s in range(0, len(index), max(size, 1)):
        yield index[s:s + max(size, 1)]


def _project(f, left, right):
    """Σ left[m, p] right[n, q] f[p, q, 組]"""
    p, q, n = f.shape
    g = (left @ f.reshape(p, -1).view(float)).view(complex).reshape(-1, q, n).swapaxes(0, 1)
    h = (right @ np.ascontiguousarray(g).reshape(q, -1).view(float)).view(complex)
    return h.reshape(len(right), len(left), n).swapaxes(0, 1)


class _Factored:
    """単精度で行列を分解し，倍精度の残差で補正しながら解く．倍精度の分解より 2 倍以上速い．"""

    def __init__(self, matrix):
        self.matrix = matrix
        self.factors = lu_factor(matrix.astype(np.complex64), overwrite_a=True, check_finite=False)

    def solve(self, b):
        x, goal = np.zeros_like(b), 1e-11 * np.abs(b).max(0)
        rest = b.copy()
        for _ in range(12):
            scale = np.abs(rest).max(0)
            if np.all(scale <= goal):
                return x
            scale = np.where(scale > 0, scale, 1.0)
            x += scale * lu_solve(self.factors, (rest / scale).astype(np.complex64), check_finite=False)
            rest = b - self.matrix @ x
        return np.linalg.solve(self.matrix, b)


class CrackSystem:
    """1つの周波数での連立方程式．作るときに行列を分解しておき，波源を変えて何度でも解ける．

    freq [Hz] か，複素数も許す角周波数 omega のどちらかを与える．
    ずれの展開の項数は，波長で決まる分に extra_basis と，隣のクラックが近いほど増やす分（最大 refine）を足す．
    近い隣があるとずれの形が局所的に変わるので，波形を計算するときは refine を減らさない方がよい．
    平均的な波だけが必要なら refine=3 程度で足りる．
    必要なメモリは 24 * size**2 バイト（size は未知数の数）で，memory_limit_gb を超えるなら計算せずに止まる．
    中身が KawaharaYamashita のクラックは開口の未知数を省くので，数倍速い．
    """

    def __init__(self, rock, cracks, freq=None, *, omega=None, extra_basis=3, refine=12,
                 memory_limit_gb=8.0):
        self.medium = Medium.at(rock, 2 * np.pi * freq if omega is None else omega)
        self.rock, self.cracks = rock, cracks
        tx, tz = cracks.tangent
        self.normal, self.tangent = (-tz, tx), (tx, tz)
        a = cracks.half_length
        self._pairs = self._measure_gaps()
        nearest = np.full(len(a), np.inf)
        for index in self._pairs[:2]:
            np.minimum.at(nearest, index, self._pairs[2])
        self._n_smooth = basis_size(self.medium.ks, a, extra_basis)
        self.n_basis = self._n_smooth + np.minimum(np.ceil(a / nearest), refine).astype(int)
        # クラック i のずれの係数は offset[i] から，開口 n_basis[i] 個，すべり n_basis[i] 個の順に並ぶ
        ends = np.cumsum(2 * self.n_basis)
        self.offset, self.length = ends - 2 * self.n_basis, int(ends[-1]) if len(ends) else 0
        self._opens = np.array([cracks.filling[k].opens for k in cracks.kind], bool)
        solved = np.ones(self.length, bool)
        for i in np.flatnonzero(~self._opens):
            solved[self.offset[i]:self.offset[i] + self.n_basis[i]] = False
        self._solved = np.flatnonzero(solved)           # 係数のうち未知数として解くもの
        self._row = np.cumsum(solved) - 1               # 係数の番号 -> 行列の行
        self.size = len(self._solved)
        self.operators = [traction_operator(*v, *self.normal, self.medium) for v in (self.normal, self.tangent)]
        self.fillings = [None] * len(cracks)
        memory = 1e-9 * BYTES * self.size ** 2
        if memory > memory_limit_gb:
            raise MemoryError(f'未知数 {self.size} 個の行列に {memory:.1f} GB 必要です（上限 {memory_limit_gb:g} GB）．'
                              'クラックを減らすか，短いものを smear_small_cracks で母岩に含めてください')
        if len(cracks):
            self._factors = _Factored(self._assemble())

    # ---- 行列の組み立て -------------------------------------------------------------------

    def _assemble(self):
        matrix = np.zeros((self.size, self.size), complex, order='F')
        self._add_own(matrix)
        if len(self.cracks) > 1:
            self._add_interactions(matrix)
        return matrix

    def _add_own(self, matrix):
        c, m = self.cracks, self.medium
        for (n,), index in _grouped(self.n_basis):
            elastic = self_traction(m.kp, m.ks, c.half_length[index], n)
            for row, i in enumerate(index):
                filling = c.filling[c.kind[i]].stiffness(self.rock, m.omega, c.half_length[i], n)
                self.fillings[i] = filling
                for part in (0, 1) if self._opens[i] else (1,):
                    start = self._row[self.offset[i] + part * n]
                    matrix[start:start + n, start:start + n] = elastic[part][row] + filling[part]

    def _measure_gaps(self):
        """すべての組 (i, j) の最短距離と中心間の距離．"""
        c, (tx, tz) = self.cracks, self.tangent
        a = c.half_length
        i, j = np.triu_indices(len(a), 1)
        centre = np.hypot(c.x[i] - c.x[j], c.z[i] - c.z[j])
        gap = centre - a[i] - a[j]                       # 遠い組は下限の見積もりで足りる
        near = np.flatnonzero(gap < 3 * np.maximum(a[i], a[j]))
        pick = lambda q: (c.x[q], c.z[q], tx[q], tz[q], a[q])
        gap[near] = segment_gap(pick(i[near]), pick(j[near]))
        if np.any(gap <= 0):
            raise ValueError('交わっているクラックがあります．この計算は交わらない配置だけを扱えます')
        return i, j, gap, centre

    def _add_interactions(self, matrix):
        a, n = self.cracks.half_length, self.n_basis
        i, j, gap, centre = self._pairs
        # 遠い相手の波はなめらかなので，高次の項への影響は省く
        terms = [np.minimum(n[q], self._n_smooth[q] + np.ceil(3 * a[q] / gap).astype(int)) for q in (i, j)]
        tables = [HankelTable(k, gap.min() * 0.9, (centre + a[i] + a[j]).max())
                  for k in (self.medium.kp, self.medium.ks)]
        keys = (*terms, _node_count(terms[0], a[i], gap), _node_count(terms[1], a[j], gap),
                self._opens[i].astype(int), self._opens[j].astype(int))
        for (ti, tj, qi, qj, open_i, open_j), index in _grouped(*keys):
            parts = ((0, 1) if open_i else (1,)), ((0, 1) if open_j else (1,))
            for pick in _chunks(index, CHUNK // (qi * qj)):
                block = self._interaction(i[pick], j[pick], (ti, tj), (qi, qj), parts, tables)
                r = self._rows_of(i[pick], parts[0], ti)[:, None]
                s = self._rows_of(j[pick], parts[1], tj)[None]
                matrix[r, s] = -block
                matrix[s, r] = -block                    # 相反性

    def _rows_of(self, cracks, parts, terms):
        """クラックの低次から terms 個の係数が並ぶ行．形は (係数, 組)．"""
        return self._row[np.concatenate([self.offset[cracks] + p * self.n_basis[cracks]
                                         + np.arange(terms)[:, None] for p in parts])]

    def _interaction(self, i, j, terms, n_nodes, parts, tables):
        """クラック j のずれが i の面に作る応力．形は (i の係数, j の係数, 組)．"""
        c, (tx, tz), a = self.cracks, self.tangent, self.cracks.half_length
        (ni, nj), (qi, qj) = terms, n_nodes
        ti, wi = quadrature(ni, qi)
        tj, wj = quadrature(nj, qj)
        along_i, along_j = ti[:, None] * a[i], tj[:, None] * a[j]
        dx = (c.x[i] + along_i * tx[i])[:, None] - (c.x[j] + along_j * tx[j])[None]
        dz = (c.z[i] + along_i * tz[i])[:, None] - (c.z[j] + along_j * tz[j])[None]
        r = np.hypot(dx, dz)
        turn2 = ((dx + 1j * dz) / r) ** 2
        turn4 = turn2 * turn2
        out = np.zeros((len(parts[0]), ni, len(parts[1]), nj, len(i)), complex)
        for w, table in enumerate(tables):
            h = table(r, 4)
            f0, f2, f2m, f4, f4m = (_project(f, wi, wj) for f in (
                h[0], h[2] * turn2, h[2] * turn2.conj(), h[4] * turn4, h[4] * turn4.conj()))
            for row, p in enumerate(parts[0]):
                r0, ru, rd = (x[i] for x in self.operators[p][w])
                for column, q in enumerate(parts[1]):
                    s0, su, sd = (x[j] for x in self.operators[q][w])
                    out[row, :, column] += ((r0 * s0 + ru * sd + rd * su) * f0 + (r0 * su + ru * s0) * f2
                                           + (r0 * sd + rd * s0) * f2m + ru * su * f4 + rd * sd * f4m)
        out *= 0.25j / self.medium.ks ** 2 * a[i] * a[j]
        return out.reshape(len(parts[0]) * ni, len(parts[1]) * nj, len(i))

    # ---- 解く ---------------------------------------------------------------------------

    def load(self, source, **options):
        """波源が各クラックに作る応力を，ずれの展開関数に射影したもの．"""
        c, (tx, tz), b = self.cracks, self.tangent, np.zeros(self.length, complex)
        for (n,), i in _grouped(self.n_basis):
            t, w = quadrature(n, n + 24)
            along = t[:, None] * c.half_length[i]
            x, z = c.x[i] + along * tx[i], c.z[i] + along * tz[i]
            for part, v in enumerate((self.normal, self.tangent)):
                traction = source.traction(self.medium, x, z, v[0][i], v[1][i],
                                           self.normal[0][i], self.normal[1][i], **options)
                b[self.offset[i] + part * n + np.arange(n)[:, None]] = w @ traction * c.half_length[i]
        return b

    def solve(self, sources):
        """波源（1つまたは並び）に対する解．"""
        sources = [sources] if not isinstance(sources, (list, tuple)) else list(sources)
        loads = np.array([self.load(s) for s in sources]).T.reshape(self.length, len(sources))
        slips = np.zeros_like(loads)
        if self.size:
            slips[self._solved] = self._factors.solve(loads[self._solved])
        return Field(self, sources, loads, slips)


class Field:
    """解．coefficients は各クラックのずれ（開口，すべりの順）の展開係数 [m]．"""

    def __init__(self, system, sources, loads, coefficients):
        self.system, self.sources = system, sources
        self.loads, self.coefficients = loads, coefficients

    def jump(self, i, t, source=0):
        """クラック i の位置 t（-1 から 1）での開口とすべり [m]．"""
        s, n = self.system, self.system.n_basis[i]
        theta = np.arccos(np.asarray(t, float))
        shape = np.sin(np.outer(theta, np.arange(1, n + 1)))      # sqrt(1-t²) U_m(t)
        c = self.coefficients[s.offset[i]:s.offset[i] + 2 * n, source]
        return shape @ c[:n], shape @ c[n:]

    # ---- 変位 ---------------------------------------------------------------------------

    def incident(self, x, z):
        """クラックが無いときの変位．形は (波源, 2, 点)．"""
        x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float))
        return np.array([s.displacement(self.system.medium, x, z) for s in self.sources], complex)

    def scattered(self, x, z):
        """クラックが出す波の変位．クラックから半長の 1% 以内の点では精度が落ちる．"""
        x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float))
        out = np.zeros((len(self.sources), 2, len(x)), complex)
        n = len(self.system.cracks)
        if n:
            for part in _chunks(np.arange(len(x)), max(1_000_000 // n, 1)):
                self._add_scattered(out, x, z, part)
        return out

    def total(self, x, z):
        return self.incident(x, z) + self.scattered(x, z)

    def _add_scattered(self, out, x, z, points):
        s, c = self.system, self.system.cracks
        (tx, tz), a, m = s.tangent, c.half_length, s.medium
        p, j = (q.ravel() for q in np.meshgrid(points, np.arange(len(c)), indexing='ij'))
        far = np.maximum(point_segment_distance(x[p], z[p], c.x[j], c.z[j], tx[j], tz[j], a[j]), 0.01 * a[j])
        reach = np.hypot(x[p] - c.x[j], z[p] - c.z[j]) + a[j]
        tables = [HankelTable(k, 1e-3 * far.min(), reach.max()) for k in (m.kp, m.ks)]
        for (n, q), index in _grouped(s.n_basis[j], _node_count(s.n_basis[j], a[j], far)):
            t, w = quadrature(n, q)
            for part in _chunks(index, CHUNK // q):
                pp, jj = p[part], j[part]
                along = t[:, None] * a[jj]
                dx, dz = x[pp] - c.x[jj] - along * tx[jj], z[pp] - c.z[jj] - along * tz[jj]
                r = np.maximum(np.hypot(dx, dz), 1e-3 * far.min())
                turn = (dx + 1j * dz) / r
                for wave, (k, table, spin) in enumerate(zip((m.kp, m.ks), tables, (1, -1j))):
                    h = table(r, 3)
                    e1, e3 = h[1] * turn, h[3] * turn ** 3
                    e1m, e3m = h[1] * turn.conj(), h[3] * turn.conj() ** 3
                    for comp in (0, 1):
                        same, up, down = (v[jj] for v in s.operators[comp][wave])
                        plus = -spin * k * (same * e1 + up * e3 - down * e1m)
                        minus = np.conj(spin) * k * (up * e1 - same * e1m - down * e3m)
                        rows = s.offset[jj] + comp * n + np.arange(n)[:, None]
                        scale = 0.25j / m.ks ** 2 * a[jj]
                        ux, uz = w @ (plus + minus) * scale / 2, w @ (plus - minus) * scale / 2j
                        for k_src in range(len(self.sources)):
                            slip = self.coefficients[rows, k_src]
                            for axis, u in enumerate((ux, uz)):
                                value = (u * slip).sum(0)
                                out[k_src, axis] += (np.bincount(pp, value.real, len(x))
                                                     + 1j * np.bincount(pp, value.imag, len(x)))

    # ---- 平面波に対する量 -----------------------------------------------------------------

    def _plane_wave(self, source):
        wave = self.sources[source]
        if not isinstance(wave, PlaneWave):
            raise TypeError('平面波の入射だけで計算できる量です')
        return wave, self.system.medium.kp if wave.kind == 'P' else self.system.medium.ks

    def forward_amplitude(self, source=0):
        """各クラックが前方に出す平面波の振幅 × 幅 [m]．幅で割って足すと平均的な波が得られる．"""
        wave, k = self._plane_wave(source)
        s = self.system
        work = self.coefficients[:, source] * s.load(wave, sign=-1)
        return 0.5j * k / s.medium.ks ** 2 / wave.amplitude ** 2 * np.add.reduceat(work, s.offset)

    def scattering_pattern(self, source=0, n_angles=None):
        """遠方での散乱波の向きの分布．

        戻り値は (向き [rad], 断面積 [m/rad])．向きは真上から x 向きに測り，断面積は P波と S波を分けた
        形 (2, 向き) で，向きについて積分すると散乱断面積になる．
        """
        wave, k = self._plane_wave(source)
        s, c, m = self.system, self.system.cracks, self.system.medium
        slip = self.coefficients[:, source]
        size = np.hypot(np.ptp(c.x), np.ptp(c.z)) + 2 * c.half_length.max()
        n_angles = n_angles or int(4 * abs(m.ks) * size) + 200
        toward = 2 * np.pi * (np.arange(n_angles) + 0.5) / n_angles
        gx, gz = np.sin(toward), np.cos(toward)
        far = np.zeros((2, n_angles), complex)
        (nx, nz), (tx, tz) = s.normal, s.tangent
        for i in range(len(c)):
            n, a = s.n_basis[i], c.half_length[i]
            t, w = quadrature(n, n + 24)
            opening, slide = (slip[s.offset[i]:s.offset[i] + 2 * n].reshape(2, n) @ w) * a
            xx = opening * (m.lam + 2 * nx[i] ** 2) + slide * 2 * tx[i] * nx[i]
            zz = opening * (m.lam + 2 * nz[i] ** 2) + slide * 2 * tz[i] * nz[i]
            xz = opening * 2 * nx[i] * nz[i] + slide * (tx[i] * nz[i] + tz[i] * nx[i])
            x, z = c.x[i] + a * t * tx[i], c.z[i] + a * t * tz[i]
            for q, kq in enumerate((m.kp, m.ks)):
                phase = np.exp(-1j * kq * (np.outer(gx, x) + np.outer(gz, z)))
                axx, azz, axz = phase @ xx, phase @ zz, phase @ xz
                far[q] += (gx * gx * axx + gz * gz * azz + 2 * gx * gz * axz if q == 0
                           else gx * gz * (axx - azz) + (gz * gz - gx * gx) * axz)
        strength = np.array([(kq / m.ks) ** 4 for kq in (m.kp, m.ks)]).real[:, None]
        return toward, np.real(k) * strength / (8 * np.pi) * np.abs(far) ** 2 / wave.amplitude ** 2

    def cross_sections(self, source=0, n_angles=None):
        """入射波から取り去られた，散乱された，中身に吸収されたエネルギー（断面積 [m]）．

        母岩に吸収がなければ removed = scattered + absorbed になるはずで，計算の検算に使える．
        scattered は遠方の波から，他の 2 つとは別に計算している．
        """
        wave, k = self._plane_wave(source)
        s, m = self.system, self.system.medium
        slip, scale = self.coefficients[:, source], k / m.ks ** 2 / wave.amplitude ** 2
        removed = scale * (1j * np.vdot(slip, self.loads[:, source])).real
        absorbed = 0.0
        for i in range(len(s.cracks)):
            n = s.n_basis[i]
            parts = slip[s.offset[i]:s.offset[i] + 2 * n].reshape(2, n)
            absorbed += scale * sum((1j * np.vdot(d, f @ d)).real for d, f in zip(parts, s.fillings[i]))
        toward, pattern = self.scattering_pattern(source, n_angles)
        return dict(removed=removed, scattered=pattern.sum() * (toward[1] - toward[0]), absorbed=absorbed)
