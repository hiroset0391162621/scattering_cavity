"""円盤状のクラック（3 次元）による P波と S波の散乱．

2 次元の関数と同じ名前で，同じ手順の計算ができる．クラックは Family で与え，length を円盤の直径，density を
3 次元のクラック密度（半径の 3 乗の和 ÷ 体積）と読む．向きはランダムに限る．

    from crackscatter import Dry, Family, Rock, disc
    wave = disc.coherent_wave(Rock(), Family(0.1, 200.0, Dry()), [2.0, 4.0, 8.0])

理論   : coherent_wave（速度，減衰，平均自由行程），energy_transport（多重散乱した波の広がり方），
         energy_envelope（エネルギーの包絡線．3 次元の放射伝達のモンテカルロ計算）
クラック 1 枚の計算は single.py（DiscResponse）にある．多数のクラックの直接計算は 3 次元にはない．
"""
from .radiative import energy_envelope, energy_velocity, random_walk
from .single import DiscResponse
from .theory import coherent_wave, effective_medium, effective_wavenumbers
from .transport import energy_transport, scattering_pattern

__all__ = ['DiscResponse', 'coherent_wave', 'effective_medium', 'effective_wavenumbers', 'energy_envelope',
           'energy_transport', 'energy_velocity', 'random_walk', 'scattering_pattern']
