"""速度変化のメカニズムとして挙げられる変化を，クラックのモデルの状態として与えて波を計算する（境界積分法）．

    python3 scratch/mechanisms/model.py list                       # 状態の一覧と，基準にする保存済みの結果
    python3 scratch/mechanisms/model.py check                      # 配置の確認（本数，密度，交わりのないこと，観測点が同じこと）
    python3 scratch/mechanisms/model.py run 3 add10 close10 ...    # 3 プロセスで，指定した状態を計算する

混合モデル（scratch/mixed/model.py）と同じ設定で，変える対象を 2 つに広げる．
  母岩の微小亀裂（半長 0.01，平均として含める）   密度や中身を変える．領域の外も含めて一様に変わる
  波長と同程度のクラック（半長 1，配置 1 の 500 本） 本数を変える（現れる，閉じる），一部の場所だけに現れる，ばねの強さを変える
  短いクラック（半長 0.3，addsmall）               add10 と同じ密度だけ現れる（size.py の見積もりを確かめる）
震源，観測点，周波数は validation.envelope_data の配置 1 と同じ．観測点は，どの状態でも基準の配置で決めたものを使う
（新しく置くクラックは，観測点から 0.2 以上離す）．結果は，このフォルダの out/ に，scratch/mixed/out と同じ形式で置く．

基準にする状態は計算し直さず，保存済みの結果を読む（BASELINES）．
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import os
import time
import warnings
from multiprocessing import get_context

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '2')

import numpy as np

from crackscatter import CrackSet, CrackSystem, Dry, Family, Fluid, FluidFilled, smear_small_cracks
from crackscatter.population import point_segment_distance, segment_gap
from validation import envelope_data as data
from validation.dense_media import UNIT

OUT = HERE / 'out'
SEED = 1                                      # 波長と同程度のクラックの並び（validation.envelope_data の配置 1）
SMALL_HALF, SMALL_DENSITY = 0.01, 0.1         # 微小亀裂の半長と，基準の密度
LIQUID = data.FILLINGS['liquid']              # 開口しない（すべりは自由）．液体で満たされた薄いクラック
GAP, AWAY = 0.1, 0.2                          # 新しいクラックと，ほかのクラック，観測点との最短距離
EXTRA, EXTRA_SEED = 50, 2001                  # 新しく現れるクラックの本数（基準の 1 割）と乱数の種
PATCH = (20.0, 0.0, 40.0 * 0.1 ** 0.5)       # 一部の場所：中心 (20, 0)，半径 12.65（領域の面積の 1 割）
SHORT_COUNT, SHORT_HALF, SHORT_SEED = 556, 0.3, 2101   # addsmall で現れる短いクラックの本数（≈ 50 / 0.3²），半長，乱数の種
LIMIT_GB = 14.0                               # 1 周波数の行列に使ってよいメモリ（短いクラックを加えると未知数が 2 万を超える）

# 保存済みの結果を基準として使う状態
BASELINES = {'base': HERE.parent / 'mixed' / 'out' / 'dry_1.npz',        # 微小亀裂は空で密度 0.1，クラックは空で 500 本
             'open10': HERE.parent / 'mixed' / 'out' / 'dry11_1.npz',    # 空の微小亀裂が 1 割増える
             'wet': HERE.parent / 'mixed' / 'out' / 'liquid_1.npz',      # 微小亀裂がすべて液体入り（密度 0.1）
             'gasC10': data.FOLDER / 'gas_1.npz'}                        # 微小亀裂なし．クラックはガス入り（C = 1）
# 新しく計算する状態．matrix は微小亀裂の (基準の密度に対する割合, 中身) の並び（None なら微小亀裂なし）
STATES = {
    'close10': dict(matrix=((0.90, Dry()),), text='空の微小亀裂の 1 割が閉じる（密度 0.10 → 0.09）'),
    'close2': dict(matrix=((0.98, Dry()),), text='空の微小亀裂の 2 % が閉じる（密度 0.10 → 0.098）'),
    'open2': dict(matrix=((1.02, Dry()),), text='空の微小亀裂が 2 % 増える（密度 0.10 → 0.102）'),
    'wet11': dict(matrix=((1.10, LIQUID),), text='液体入りの微小亀裂が 1 割増える（密度 0.10 → 0.11）．基準は wet'),
    'add10': dict(matrix=((1.0, Dry()),), extra=EXTRA, text='波長と同程度の空のクラックが 50 本現れる（500 → 550 本）'),
    'add2': dict(matrix=((1.0, Dry()),), extra=EXTRA // 5, text='波長と同程度の空のクラックが 10 本現れる（500 → 510 本）'),
    'remove10': dict(matrix=((1.0, Dry()),), remove=EXTRA, text='波長と同程度のクラックが 50 本閉じてなくなる（500 → 450 本）'),
    'addlocal': dict(matrix=((1.0, Dry()),), extra=EXTRA, patch=True,
                     text='空のクラック 50 本が，領域の面積の 1 割の円の中だけに現れる'),
    'gasC08': dict(matrix=None, spring=0.8, text='微小亀裂なし．ガス入りのクラックのばねの強さ C が 1 → 0.8（厚さが 25 % 増す）．基準は gasC10'),
    'addsmall': dict(matrix=((1.0, Dry()),), short=True,
                     text='半長 0.3 の空のクラックが 556 本現れる（加わる密度は add10 と同じ 0.00995）'),
}


def gas(spring):
    """開口にばねが働くクラック（その場の圧縮だけ）．spring が C = (K_f/μ)(長さ/厚さ)．"""
    return FluidFilled(Fluid(spring, 1e-3), aspect=1.0, flow=False)


def base_cracks():
    return data.layout('dry', SEED)


def new_cracks(count, patch=False):
    """基準の配置に加える空のクラック．ほかのクラックと GAP × 半長，観測点と AWAY 以上離す．count を減らすと先頭から取る．

    一様に置くときは，基準の配置と同じ範囲（震源から CLEAR より外，RADIUS より内）．patch なら PATCH の円の中．
    """
    base = base_cracks()
    rx, rz, _ = data.receivers(base, SEED)
    rng = np.random.default_rng(EXTRA_SEED + int(patch))
    x, z, th, a = list(base.x), list(base.z), list(base.angle), list(base.half_length)
    start, half = len(x), data.LENGTH / 2
    while len(x) < start + EXTRA:
        if patch:
            r, phi = PATCH[2] * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
            px, pz = PATCH[0] + r * np.cos(phi), PATCH[1] + r * np.sin(phi)
        else:
            px, pz = rng.uniform(-data.RADIUS, data.RADIUS, 2)
        angle = rng.uniform(0, np.pi)
        if not data.CLEAR < np.hypot(px, pz) < data.RADIUS:
            continue
        tx, tz = np.cos(angle), np.sin(angle)
        if point_segment_distance(rx, rz, px, pz, tx, tz, half).min() < AWAY:
            continue
        ox, oz, oa, oh = (np.array(v) for v in (x, z, th, a))
        close = np.hypot(ox - px, oz - pz) < oh + (1 + GAP) * half
        if close.any() and np.any(segment_gap((px, pz, tx, tz, half),
                                              (ox[close], oz[close], np.cos(oa[close]), np.sin(oa[close]), oh[close])) < GAP * half):
            continue
        x.append(px), z.append(pz), th.append(angle), a.append(half)
    pick = slice(start, start + count)
    return np.array(x[pick]), np.array(z[pick]), np.array(th[pick]), np.array(a[pick])


def short_cracks():
    """addsmall で基準の配置に加える，半長 SHORT_HALF の空のクラック SHORT_COUNT 本（乱数の種は SHORT_SEED で，new_cracks とは別）．

    置く範囲は new_cracks の一様な場合と同じ（中心が震源から CLEAR より外，RADIUS より内．向きはランダム）．
    ほかのクラックとの最短距離は GAP × (2 本のうち長い方の半長)．基準のクラック（半長 1）とは 0.1 で，new_cracks と同じ，
    短いもの同士は 0.03．どのクラックでも 半長 ÷ 最短距離 が 10 以下に収まり，既存の配置と同じ範囲の分割で解ける．
    観測点とは AWAY 以上離す．
    """
    base = base_cracks()
    rx, rz, _ = data.receivers(base, SEED)
    rng = np.random.default_rng(SHORT_SEED)
    x, z, th, a = list(base.x), list(base.z), list(base.angle), list(base.half_length)
    start, half = len(x), SHORT_HALF
    while len(x) < start + SHORT_COUNT:
        px, pz = rng.uniform(-data.RADIUS, data.RADIUS, 2)
        angle = rng.uniform(0, np.pi)
        if not data.CLEAR < np.hypot(px, pz) < data.RADIUS:
            continue
        tx, tz = np.cos(angle), np.sin(angle)
        if point_segment_distance(rx, rz, px, pz, tx, tz, half).min() < AWAY:
            continue
        ox, oz, oa, oh = (np.array(v) for v in (x, z, th, a))
        need = GAP * np.maximum(oh, half)
        close = np.hypot(ox - px, oz - pz) < oh + half + need
        if close.any() and np.any(segment_gap((px, pz, tx, tz, half),
                                              (ox[close], oz[close], np.cos(oa[close]), np.sin(oa[close]), oh[close])) < need[close]):
            continue
        x.append(px), z.append(pz), th.append(angle), a.append(half)
    return tuple(np.array(v[start:]) for v in (x, z, th, a))


def removed():
    """閉じてなくなるクラックの番号（基準の配置の中から EXTRA 本）．"""
    return np.sort(np.random.default_rng(EXTRA_SEED + 7).choice(len(base_cracks()), EXTRA, replace=False))


def cracks_of(state):
    """状態ごとの，波長と同程度のクラックの配置．"""
    s, base = STATES[state], base_cracks()
    x, z, th, a = base.x, base.z, base.angle, base.half_length
    if s.get('extra'):
        more = new_cracks(s['extra'], s.get('patch', False))
        x, z, th, a = (np.concatenate(pair) for pair in zip((x, z, th, a), more))
    if s.get('short'):
        x, z, th, a = (np.concatenate(pair) for pair in zip((x, z, th, a), short_cracks()))
    if s.get('remove'):
        keep = np.setdiff1d(np.arange(len(x)), removed()[:s['remove']])
        x, z, th, a = x[keep], z[keep], th[keep], a[keep]
    filling = gas(s['spring']) if s.get('spring') else Dry()
    return CrackSet(x, z, th, a, [filling], np.zeros(len(x), int))


def matrix(state):
    """微小亀裂を平均として含めた母岩．"""
    parts = STATES[state]['matrix']
    if parts is None:
        return UNIT
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return smear_small_cracks(UNIT, [Family(SMALL_DENSITY * share, 2 * SMALL_HALF, filling) for share, filling in parts])


def path_of(state):
    return BASELINES[state] if state in BASELINES else OUT / f'{state}_{SEED}.npz'


def one_frequency(task):
    state, omega = task
    start = time.time()
    cracks = cracks_of(state)
    x, z, _ = data.receivers(base_cracks(), SEED)
    rock = matrix(state)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        system = CrackSystem(rock, cracks, omega=omega, memory_limit_gb=LIMIT_GB)
        field = system.solve(list(data.SOURCES.values()))
        kp, ks = rock.wavenumbers(omega)
    return field.incident(x, z), field.scattered(x, z), system.size, time.time() - start, kp, ks, rock.shear_modulus(omega)


def run(workers, states):
    OUT.mkdir(exist_ok=True)
    for state in states:
        path = path_of(state)
        if path.exists():
            print(f'{path.name} はすでにある', flush=True)
            continue
        start = time.time()
        cracks = cracks_of(state)
        x, z, ring = data.receivers(base_cracks(), SEED)
        with get_context('spawn').Pool(workers, maxtasksperchild=4) as pool:
            results = pool.map(one_frequency, [(state, w) for w in data.OMEGA], chunksize=1)
        np.savez(path, omega=data.OMEGA, x=x, z=z, ring=ring, incident=np.array([r[0] for r in results]),
                 scattered=np.array([r[1] for r in results]), crack_x=cracks.x, crack_z=cracks.z, crack_angle=cracks.angle,
                 crack_half_length=cracks.half_length, kp=np.array([r[4] for r in results]), ks=np.array([r[5] for r in results]),
                 mu=np.array([r[6] for r in results]))
        sizes = [r[2] for r in results]
        print(f'{state}：クラック {len(cracks)} 本，未知数 {min(sizes)}–{max(sizes)}，観測点 {len(x)}，'
              f'1 周波数 {np.mean([r[3] for r in results]):.0f} 秒（最大 {max(r[3] for r in results):.0f} 秒），全体 {time.time() - start:.0f} 秒', flush=True)


def check():
    """配置の確認．"""
    base = base_cracks()
    rx, rz, ring = data.receivers(base, SEED)
    area = np.pi * data.RADIUS ** 2
    saved = np.load(BASELINES['base'])
    same = np.allclose(saved['crack_x'], base.x) and np.allclose(saved['x'], rx) and np.allclose(np.load(BASELINES['gasC10'])['crack_x'], base.x)
    print(f'基準：クラック {len(base)} 本，密度 {base.density(area):.4f}，観測点 {len(rx)}．保存済みの結果（base，gasC10）と配置が同じ：{same}')
    for state, s in STATES.items():
        c = cracks_of(state)
        tx, tz = c.tangent
        gaps = [segment_gap((c.x[i], c.z[i], tx[i], tz[i], c.half_length[i]),
                            (np.delete(c.x, i), np.delete(c.z, i), np.delete(tx, i), np.delete(tz, i), np.delete(c.half_length, i))).min()
                for i in range(len(c))]
        near = min(point_segment_distance(px, pz, c.x, c.z, tx, tz, c.half_length).min() for px, pz in zip(rx, rz))
        inside = np.hypot(c.x - PATCH[0], c.z - PATCH[1]) < PATCH[2]
        rock = matrix(state)
        kp, ks = rock.wavenumbers(2.1)
        print(f'{state:9s} クラック {len(c):3d} 本，密度 {c.density(area):.4f}（円の中 {np.sum(c.half_length[inside] ** 2) / (np.pi * PATCH[2] ** 2):.3f}），'
              f'クラック同士の最短距離 {min(gaps):.3f}，観測点との最短距離 {near:.3f}，母岩 P {2.1 / kp.real:.4f} S {2.1 / ks.real:.4f}   {s["text"]}')
    more, few = new_cracks(EXTRA), new_cracks(EXTRA // 5)
    print(f'add2 の 10 本は add10 の先頭の 10 本と同じ：{np.allclose(more[0][:10], few[0])}．remove10 で除く番号の例 {removed()[:8]}')
    check_saved()
    check_short()


def check_saved():
    """計算済みの状態の配置と観測点が，保存した結果と同じこと（新しい状態を加えても，乱数の並びが変わっていないこと）．"""
    rx, rz, _ = data.receivers(base_cracks(), SEED)
    for state in STATES:
        path = path_of(state)
        if not path.exists():
            print(f'{state:9s} 結果はまだない')
            continue
        d, c = np.load(path), cracks_of(state)
        same = len(c) == len(d['crack_x']) and all(np.array_equal(d[k], v) for k, v in
                                                   (('crack_x', c.x), ('crack_z', c.z), ('crack_angle', c.angle), ('crack_half_length', c.half_length)))
        print(f'{state:9s} 保存した結果とクラックの配置が同じ：{same}，観測点が同じ：{np.array_equal(d["x"], rx) and np.array_equal(d["z"], rz)}')


def check_short():
    """addsmall の短いクラックの本数，密度，最短距離（短いもの同士，基準のクラックと），観測点との最短距離．"""
    base, (x, z, th, a) = base_cracks(), short_cracks()
    rx, rz, _ = data.receivers(base, SEED)
    area = np.pi * data.RADIUS ** 2
    tx, tz = np.cos(th), np.sin(th)
    btx, btz = base.tangent
    own = [segment_gap((x[i], z[i], tx[i], tz[i], a[i]), tuple(np.delete(v, i) for v in (x, z, tx, tz, a))).min() for i in range(len(x))]
    other = [segment_gap((x[i], z[i], tx[i], tz[i], a[i]), (base.x, base.z, btx, btz, base.half_length)).min() for i in range(len(x))]
    near = point_segment_distance(rx[:, None], rz[:, None], x, z, tx, tz, a).min()
    r = np.hypot(x, z)
    print(f'addsmall の短いクラック：{len(x)} 本，半長 {a.min():g}–{a.max():g}，加わる密度 {np.sum(a ** 2) / area:.5f}'
          f'（add10 の 50 本は {EXTRA * (data.LENGTH / 2) ** 2 / area:.5f}），中心の震源からの距離 {r.min():.2f}–{r.max():.2f}')
    print(f'  最短距離：短いもの同士 {min(own):.4f}（下限 {GAP * SHORT_HALF:g}），基準のクラックと {min(other):.4f}（下限 {GAP:g}），'
          f'観測点と {near:.4f}（下限 {AWAY:g}）．同じ種で 2 回作った配置が同じ：{np.array_equal(x, short_cracks()[0])}')


if __name__ == '__main__':
    if sys.argv[1] == 'list':
        for name, path in BASELINES.items():
            print(f'{name:9s} 保存済み {path.relative_to(HERE.parents[1])}')
        for name, s in STATES.items():
            print(f'{name:9s} {s["text"]}')
    elif sys.argv[1] == 'check':
        check()
    else:
        run(int(sys.argv[2]), sys.argv[3:])
