"""長波長と短波長の極限での散乱．2 次元（この理論）と 3 次元（円盤状のクラック）を同じ考え方で比べる．

    python3 -m validation.limits

クラックは向きがランダムで少ないとする．密度は，2 次元で Σa²/面積（a は半長），3 次元で Σa³/体積（a は半径）．
中身は，空（'dry'）と，開口が変化せず面に沿って自由にすべる場合（'liquid'）．

長波長：クラックの食い違いは静的な値になり，それが波源として出す P波と S波を足し合わせる．3 次元の結果は
Hudson (1981) の式 (54)(57)(62) を向きについて平均したものと一致する．
短波長：クラックの面を無限に広い面とみなし，平面波の反射と透過を解く．前方への回折は，透過しなかった分の影として
加える．
"""
import numpy as np

KINDS = 'PS'


def long_wave(dimension, filling, vp=3 ** 0.5, vs=1.0):
    """長波長の極限．{'qs': Qs⁻¹ ÷ (密度 × (ks a)^n)，'ratio': Qp⁻¹/Qs⁻¹，'g': 散乱係数の比の表}．

    n は 2 次元で 2，3 次元で 3．'g'[i][q] は波 i から波 q への散乱係数（共通の係数を除く）．
    """
    k = vp / vs
    lam = k ** 2 - 2                                    # 剛性率を 1 としたラメ定数
    nu = lam / (2 * (lam + 1))
    if dimension == 2:
        # 食い違いの面積 = π(1-ν)a² × 応力（開口，すべりとも）
        opening, slip = np.pi * (1 - nu), np.pi * (1 - nu)
        # 開口またはすべりの波源が出すエネルギー（P波，S波）．向きについて積分したもの
        radiated = {'opening': (2 * np.pi * (lam ** 2 + 2 * lam + 1.5) / k ** 4, np.pi),
                    'slip': (np.pi / k ** 4, np.pi)}
        # 入射波がクラックにかける応力の 2 乗の，向きについての平均（法線方向，せん断）
        stress = {'P': (lam ** 2 + 2 * lam + 1.5, 0.5), 'S': (0.5, 0.5)}
        common = 1 / (8 * np.pi)
    else:
        # 食い違いの体積 = U a³ × 応力．U は Hudson (1981) の式 (20)(12)
        opening, slip = 8 * (1 - nu) / 3, 16 * (1 - nu) / (3 * (2 - nu))
        radiated = {'opening': ((lam ** 2 + 4 * lam / 3 + 0.8) / k ** 5, 8 / 15),
                    'slip': ((4 / 15) / k ** 5, 0.4)}
        # S波は偏りがないとする（SV と SH の平均）
        stress = {'P': (lam ** 2 + 4 * lam / 3 + 0.8, 8 / 15), 'S': (4 / 15, 0.4)}
        common = 1 / (4 * np.pi)
    if filling == 'liquid':
        opening = 0.0
    g = np.zeros((2, 2))
    for i, kind in enumerate(KINDS):
        incident = (1 / k ** 2) if kind == 'P' else 1.0         # (k_i a)² を (ks a)² で表す
        for q in (0, 1):
            g[i, q] = incident * common * (opening ** 2 * stress[kind][0] * radiated['opening'][q]
                                           + slip ** 2 * stress[kind][1] * radiated['slip'][q])
    qinv = g.sum(1)                                             # Q⁻¹ ÷ (密度 × (ks a)^n)
    per_length = qinv * np.array([1 / k, 1.0])                  # 散乱係数は Q⁻¹ × 波数
    return {'qs': qinv[1], 'ratio': qinv[0] / qinv[1], 'g': g * np.array([[1 / k], [1.0]]), 'coefficient': per_length}


def _wave(kind, p, sign, vp, vs):
    """水平の遅さ p で，z 方向に sign の向きへ進む（または減衰する）波の (変位の向き, 鉛直の遅さ)．"""
    v = vp if kind == 'P' else vs
    q = np.sqrt(1 / v ** 2 - p ** 2 + 0j)
    q = sign * (np.conj(q) if q.imag < 0 else q)
    return (np.array([p, q]) if kind == 'P' else np.array([q, -p])) * v, q


def _boundary(d, p, q, lam):
    """面 z = 0 での (u_z, σ_zz, σ_xz)（共通の係数を除く）．"""
    return np.array([d[1], lam * (p * d[0] + q * d[1]) + 2 * q * d[1], q * d[0] + p * d[1]])


def interface(kind, angle, filling, vp=3 ** 0.5, vs=1.0):
    """面に入射角 angle で入った平面波の行き先．

    戻り値は ({(側, 波): (エネルギーの割合, 進む向きの変化 [rad])}, 同じ波のまま透過する複素振幅)．
    側は 'R'（反射）か 'T'（透過）．
    """
    lam = (vp / vs) ** 2 - 2
    v = vp if kind == 'P' else vs
    p = np.sin(angle) / v
    d0, q0 = _wave(kind, p, +1, vp, vs)
    names = [('R', 'P'), ('R', 'S'), ('T', 'P'), ('T', 'S')]
    waves = [_wave(k, p, -1 if side == 'R' else +1, vp, vs) for side, k in names]
    b0 = _boundary(d0, p, q0, lam)
    b = [_boundary(d, p, q, lam) for d, q in waves]
    if filling == 'dry':                # 自由表面：σ_zz = σ_xz = 0．透過はない
        amplitude = np.r_[np.linalg.solve([[b[0][1], b[1][1]], [b[0][2], b[1][2]]], [-b0[1], -b0[2]]), 0, 0]
    else:                               # すべる面：u_z と σ_zz が連続で，両側とも σ_xz = 0
        matrix = [[b[0][0], b[1][0], -b[2][0], -b[3][0]], [b[0][1], b[1][1], -b[2][1], -b[3][1]],
                  [b[0][2], b[1][2], 0, 0], [0, 0, b[2][2], b[3][2]]]
        amplitude = np.linalg.solve(matrix, [-b0[0], -b0[1], -b0[2], 0])
    out = {}
    for (side, k), a, (d, q) in zip(names, amplitude, waves):
        speed = vp if k == 'P' else vs
        share = abs(a) ** 2 * abs(q.real) * speed ** 2 / (q0.real * v ** 2) if abs(q.imag) < 1e-12 else 0.0
        other = np.arcsin(min(1.0, p * speed))
        out[side, k] = (share, np.pi - angle - other if side == 'R' else other - angle)
    return out, amplitude[2 if kind == 'P' else 3]


def short_wave(dimension, filling, n=4000, vp=3 ** 0.5, vs=1.0):
    """短波長の極限．{'free': ℓ ε/a（P波，S波），'transport': ℓ* ε/a，'ratio': Qp⁻¹/Qs⁻¹，'g': 散乱係数の表，
    'turned': 前方への回折を除いた散乱係数，'momentum': 向きの変化 (1 - cos) で重みをつけた散乱係数}．
    """
    if dimension == 2:
        tilt = (np.arange(n) + 0.5) * (np.pi / 2) / n           # 波の進む向きと面の法線のなす角．円周上で一様
    else:
        tilt = np.arccos((np.arange(n) + 0.5) / n)              # 球面上で一様
    g, forward, shadow = np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2))   # 見かけの大きさ × 本数密度 が単位
    for i, kind in enumerate(KINDS):
        for angle in tilt:
            out, through = interface(kind, angle, filling, vp, vs)
            parts = [(1.0, out, through)]
            if dimension == 3 and kind == 'S':                  # 半分は SH で，どちらの面でも全反射する
                parts = [(0.5, out, through), (0.5, {('R', 'S'): (1.0, np.pi - 2 * angle)}, 0.0)]
            for weight, waves, t in parts:
                seen = weight * np.cos(angle) / n
                g[i, i] += seen * abs(1 - t) ** 2               # 前方への回折
                forward[i, i] += seen * abs(1 - t) ** 2
                shadow[i, i] += seen * abs(1 - t) ** 2
                for (side, k), (share, turn) in waves.items():
                    if side == 'T' and k == kind:
                        continue                                # 向きを変えずに通り抜けた分は散乱ではない
                    g[i, KINDS.index(k)] += seen * share
                    forward[i, KINDS.index(k)] += seen * share * np.cos(turn)
    total = g.sum(1)
    keep = total - forward.diagonal()
    det = keep[0] * keep[1] - forward[0, 1] * forward[1, 0]
    size = 2.0 if dimension == 2 else np.pi                     # 長さ 2a，面積 πa²
    transport = np.array([keep[1] + forward[0, 1], keep[0] + forward[1, 0]]) / det / size
    free = 1 / (size * total)
    return {'free': free, 'transport': transport, 'ratio': (vp / free[0]) / (vs / free[1]), 'g': g,
            'turned': g - shadow, 'momentum': g - forward}


def crossover(dimension, filling):
    """長波長と短波長の式が交わる (S波の波数 × 半長, そこでの Qs⁻¹ ÷ 密度)．減衰が最大になる位置と高さの目安．"""
    rise = long_wave(dimension, filling)['qs']                  # Qs⁻¹ = rise × 密度 × (ks a)^n
    fall = 1 / short_wave(dimension, filling, n=1500)['free'][1]    # Qs⁻¹ = fall × 密度 / (ks a)
    reach = (fall / rise) ** (1 / (dimension + 1))
    return reach, fall / reach


def table():
    print('長波長の極限（ν = 0.25）')
    for filling in ('dry', 'liquid'):
        for dimension in (2, 3):
            r = long_wave(dimension, filling)
            print(f"  {filling:6s} {dimension} 次元：Qs⁻¹ = {r['qs']:.4f} × 密度 × (ks a)^{dimension}，Qp⁻¹/Qs⁻¹ = {r['ratio']:.3f}，"
                  f"g_PS/g_PP = {r['g'][0, 1] / r['g'][0, 0]:.2f}，g_SS/g_PP = {r['g'][1, 1] / r['g'][0, 0]:.2f}，"
                  f"g_PS/g_SP = {r['g'][0, 1] / r['g'][1, 0]:.3f}")
    print('短波長の極限')
    for filling in ('dry', 'liquid'):
        for dimension in (2, 3):
            r = short_wave(dimension, filling)
            print(f"  {filling:6s} {dimension} 次元：ℓ ε/a = {r['free'][0]:.3f}（P），{r['free'][1]:.3f}（S），"
                  f"ℓ* ε/a = {r['transport'][0]:.3f}（P），{r['transport'][1]:.3f}（S），Qp⁻¹/Qs⁻¹ = {r['ratio']:.3f}，"
                  f"g_PS/g_SP = {r['g'][0, 1] / r['g'][1, 0]:.3f}")
            for key, name in (('turned', '前方への回折を除く'), ('momentum', '向きの変化で重みをつける')):
                m = r[key]
                print(f"      {name}：g_PS/g_PP = {m[0, 1] / m[0, 0]:.2f}，g_SS/g_PP = {m[1, 1] / m[0, 0]:.2f}")


    print('長波長と短波長の式が交わる位置（S波）')
    for filling in ('dry', 'liquid'):
        for dimension in (2, 3):
            reach, height = crossover(dimension, filling)
            print(f'  {filling:6s} {dimension} 次元：波数 × 半長 = {reach:.2f}，Qs⁻¹ = {height:.2f} × 密度，'
                  f'平均自由行程 ÷ 波長 = {1 / (2 * np.pi * height):.3f} ÷ 密度')


if __name__ == '__main__':
    table()
