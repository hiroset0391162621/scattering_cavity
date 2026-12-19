"""直接計算による時間波形．周波数ごとに解いてから逆フーリエ変換する．

角周波数に小さな虚部を加えて計算し，あとで exp(虚部 * t) を掛けて戻す．こうすると，計算時間の枠より
あとに来る波が波形の先頭に回り込まない．枠の終わりほど数値誤差も拡大されるので，枠は求める長さより
広く取り，余りは捨てる．
"""
from dataclasses import dataclass

import numpy as np

from .direct import CrackSystem
from .meanwave import run_many
from .sources import PlaneWave

WRAP = np.log(300.0)        # 枠の外から回り込む波を 1/300 に抑える
MARGIN = 1.25               # 計算する枠の長さ / 求める波形の長さ


@dataclass(frozen=True)
class Ricker:
    """中心周波数 peak [Hz]，時刻 delay [s] に中心が来るリッカー波．"""

    peak: float
    delay: float | None = None

    @property
    def centre(self):
        return 1.5 / self.peak if self.delay is None else self.delay

    def __call__(self, t):
        u = (np.pi * self.peak * (np.asarray(t) - self.centre)) ** 2
        return (1 - 2 * u) * np.exp(-u)

    def spectrum(self, omega):
        """∫ s(t) exp(iωt) dt（ω は複素数可）"""
        w0 = 2 * np.pi * self.peak
        return 4 * np.sqrt(np.pi) * omega ** 2 / w0 ** 3 * np.exp(-(omega / w0) ** 2 + 1j * omega * self.centre)


@dataclass
class Seismograms:
    """変位の時間波形 [m]．形は (観測点, 2 成分 xz, 時刻)．"""

    time: np.ndarray
    total: np.ndarray
    incident: np.ndarray

    @property
    def scattered(self):
        return self.total - self.incident


def _one_frequency(args):
    rock, cracks, source, x, z, omega, options = args
    field = CrackSystem(rock, cracks, omega=omega, **options).solve(source)
    incident = field.incident(x, z)[0]
    return incident, field.scattered(x, z)[0]


def seismograms(rock, cracks, source, receivers, wavelet, duration, dt=None, fmax=None, workers=1, **options):
    """観測点での変位の時間波形．

    source    : 平面波なら wavelet が変位の波形，LineForce / LineMoment なら力やモーメントの時間変化
    receivers : (x の並び, z の並び)
    duration  : 波形の長さ [s]．計算する周波数の数は約 1.25 * duration * fmax
    fmax      : 計算する周波数の上限．既定は wavelet.peak の 3 倍
    options   : CrackSystem に渡す
    """
    x, z = (np.atleast_1d(np.asarray(v, float)) for v in receivers)
    if isinstance(source, PlaneWave):
        ends = cracks.ends()
        first = min(source.distance(ends[:, 0], ends[:, 1]).min(initial=np.inf), source.distance(x, z).min())
        if first < 0:
            raise ValueError('PlaneWave の origin を，すべてのクラックと観測点より手前に置いてください')
    fmax = fmax or 3 * wavelet.peak
    dt = dt or 1 / (4 * fmax)
    window = MARGIN * duration
    n = int(np.ceil(window * fmax)) + 1
    damping = WRAP / window
    omega = 2 * np.pi * np.arange(n) / window + 1j * damping
    results = run_many(_one_frequency, [(rock, cracks, source, x, z, w, options) for w in omega], workers)
    time = np.arange(int(round(duration / dt))) * dt
    # u(t) = (2/T) exp(虚部 t) Re Σ' U(ω) S(ω) exp(-iωt)．上限の手前 15% はなめらかに 0 に落とす
    taper = np.cos(np.pi / 2 * np.clip((omega.real / (2 * np.pi * fmax) - 0.85) / 0.15, 0, 1)) ** 2
    weight = wavelet.spectrum(omega) * taper * np.where(np.arange(n) == 0, 0.5, 1.0) * 2 / window
    back = np.exp(-1j * np.outer(omega.real, time)) * np.exp(damping * time)
    incident, scattered = (np.einsum('fcr,f,ft->rct', np.array([r[i] for r in results]), weight, back).real
                           for i in (0, 1))
    return Seismograms(time, incident + scattered, incident)
