"""クラック面のずれを展開する関数 φ_m(t) = sqrt(1-t^2) U_m(t)（-1 < t < 1）．

U_m は第2種チェビシェフ多項式．先端で平方根型に閉じるので，少ない項数で精度が出る．
"""
from functools import lru_cache

import numpy as np
from scipy.special import jv


def _second_kind(n_basis, theta):
    return np.sin(np.outer(np.arange(1, n_basis + 1), theta)) / np.sin(theta)


def _frozen(*arrays):
    for a in arrays:
        a.flags.writeable = False
    return arrays if len(arrays) > 1 else arrays[0]


@lru_cache(maxsize=None)
def quadrature(n_basis, n_nodes):
    """分点 t_q と重み W．∫φ_m(t) f(t) dt ≈ Σ_q W[m, q] f(t_q)．"""
    theta = np.arange(1, n_nodes + 1) * np.pi / (n_nodes + 1)
    return _frozen(np.cos(theta), _second_kind(n_basis, theta) * (np.pi / (n_nodes + 1) * np.sin(theta) ** 2))


@lru_cache(maxsize=None)
def gram(n_basis):
    """∫φ_m φ_n dt（局所的なばね則や粘性抵抗の行列）．"""
    t, w = np.polynomial.legendre.leggauss(n_basis + 2)
    u = _second_kind(n_basis, np.arccos(t))
    return _frozen((u * w * (1 - t * t)) @ u.T)


@lru_cache(maxsize=None)
def cosine_projection(n_basis, n_modes=50):
    """∫φ_m(t) cos(iπ(t+1)/2) dt．先端が閉じたクラック内の圧力の展開に使う．"""
    t, w = quadrature(n_basis, n_basis + 2 * n_modes)
    return _frozen(w @ np.cos(np.outer(np.arange(n_modes), np.pi * (t + 1) / 2)).T)


def fourier(n_basis, s):
    """∫φ_m(t) exp(-ist) dt．s は任意の形の配列（複素数可）で，最後に m の軸が付く．"""
    s = np.asarray(s)[..., None]
    m = np.arange(n_basis)
    small = np.abs(s) < 1e-8
    ratio = np.where(small, 0.5 * (m == 0), jv(m + 1, s) / np.where(small, 1.0, s))
    return np.pi * (m + 1) * (-1j) ** m * ratio
