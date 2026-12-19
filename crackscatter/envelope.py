"""エネルギーの広がりを表す従来の式（2 次元）．観測した包絡線から散乱と吸収の強さを求める解析に使う．

波の種類は 1 つ，散乱は向きによらない（等方）とする．時刻 0 に 1 点から単位のエネルギーを等方的に出したときの，
距離 r，時刻 t でのエネルギー密度 [1/m²] を返す．吸収は exp(-t / absorption_time) の形で入る．

放射伝達の式は 2 次元の厳密解（Shang & Gao 1988; Sato 1993; Paasschens 1997）で，散乱されずに届く直達波
（r = vt の円周上）と，散乱された波（r < vt）の和になる．直達波は時間について積分した量を別に返す．
"""
import numpy as np


def scattered(r, t, velocity, mean_free_path, absorption_time=np.inf):
    """散乱された波のエネルギー密度 [1/m²]（等方散乱の放射伝達）．r >= vt では 0．

    r = vt の直後で (1 - r²/v²t²)^(-1/2) の形に大きくなるが，時間について積分すれば有限である．時間の区間で
    平均した値が必要なら scattered_mean を使う．
    """
    r, t = np.broadcast_arrays(np.asarray(r, float), np.asarray(t, float))
    out = np.zeros(r.shape)
    inside = velocity * t > r
    path, reach = velocity * t[inside], r[inside]
    behind = np.sqrt(path ** 2 - reach ** 2)
    out[inside] = (np.exp((behind - path) / mean_free_path - t[inside] / absorption_time)
                   / (2 * np.pi * mean_free_path * behind))
    return out


def scattered_mean(r, start, end, velocity, mean_free_path, absorption_time=np.inf, n=24):
    """scattered を時刻 start から end まで平均した値．r, start, end は同じ形にそろえられる配列．

    直達波の到着時刻 r/v をまたぐ区間でも使える（到着前の部分は 0 として平均する）．
    """
    r, start, end = np.broadcast_arrays(np.asarray(r, float), np.asarray(start, float), np.asarray(end, float))
    arrival = r / velocity
    first = np.maximum(start, arrival)
    span = np.maximum(end - first, 0.0)
    # t = first + span * u² と置くと，到着直後の発散が消える
    u, w = np.polynomial.legendre.leggauss(n)
    u, w = (u + 1) / 2, w / 2
    t = first[..., None] + span[..., None] * u ** 2
    values = scattered(r[..., None], t, velocity, mean_free_path, absorption_time)
    integral = (values * 2 * u * w).sum(-1) * span
    return integral / np.maximum(end - start, 1e-300)


def direct(r, velocity, mean_free_path, absorption_time=np.inf):
    """直達波のエネルギー密度を時間について積分した量 [s/m²]．"""
    r = np.asarray(r, float)
    return np.exp(-r / mean_free_path - r / (velocity * absorption_time)) / (2 * np.pi * r * velocity)


def diffusion(r, t, diffusivity, absorption_time=np.inf):
    """拡散の式によるエネルギー密度 [1/m²]．多重散乱が十分に進んだあとの近似．"""
    r, t = np.broadcast_arrays(np.asarray(r, float), np.asarray(t, float))
    out = np.zeros(r.shape)
    late = t > 0
    spread = 4 * diffusivity * t[late]
    out[late] = np.exp(-r[late] ** 2 / spread - t[late] / absorption_time) / (np.pi * spread)
    return out
