# This file is part of 4DRadar-Simulation.
# Copyright (c) 2026, Eijiro Shibusawa <phd_kimberlite@yahoo.co.jp>
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
# ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
# ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
# (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
# ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import numpy as np
import pytest

from sensor import ULA
from signal_processing import MUSIC
from signal_processing import SpatialSmoothing
from signal_processing import KhatriRaoProductExtension

D = 0.5
ANGLES = np.deg2rad([-30, 0, 10])


def get_steering(positions, angles):
    return np.exp(2j * np.pi * D * np.asarray(positions)[:, None] * np.sin(angles)[None, :])


def get_rank(R, tol=1e-9):
    w = np.linalg.eigvalsh(R)
    return int(np.sum(w > tol * np.max(w)))


def get_coherent_covariance(num_elements=8, angles=ANGLES):
    # x(l) = g x0(l): the covariance of the signals has rank one
    g = np.array([1.0, 0.8 * np.exp(1j * 1.1), 0.6 * np.exp(-1j * 2.3)])[:len(angles)]
    A = get_steering(np.arange(num_elements), angles)
    return A @ np.outer(g, g.conj()) @ A.conj().T


def get_music_peaks(spectrum, theta, num_peaks):
    s = np.abs(spectrum)
    idx = [k for k in range(1, s.shape[0] - 1) if s[k] > s[k - 1] and s[k] > s[k + 1]]
    idx = sorted(idx, key=lambda k: -s[k])[:num_peaks]
    return np.sort(theta[idx])


def test_music_finds_incoherent_signals():
    # the eigenvalues must be in descending order for the noise subspace
    rng = np.random.default_rng(0)
    A = get_steering(np.arange(8), ANGLES)
    X = rng.normal(size=(3, 256)) + 1j * rng.normal(size=(3, 256))
    N = 0.05 * (rng.normal(size=(8, 256)) + 1j * rng.normal(size=(8, 256)))
    Y = A @ X + N
    R = Y @ Y.conj().T / Y.shape[1]
    theta = np.deg2rad(np.linspace(-90, 90, 721))
    s = MUSIC(lambda w: 3).get_music_spectrum(R, ULA(8, D).get_steering_vector_matrix(theta))
    assert np.allclose(get_music_peaks(s, theta, 3), np.sort(ANGLES), atol=np.deg2rad(0.5))


def test_coherent_covariance_has_rank_one():
    assert get_rank(get_coherent_covariance()) == 1


@pytest.mark.parametrize('K, expected_rank', [(6, 3), (7, 2)])
def test_forward_smoothing_recovers_rank(K, expected_rank):
    # P = N - K + 1 subarrays give the rank min(P, M)
    R = SpatialSmoothing(K).get_smoothed_covariance(get_coherent_covariance())
    assert R.shape == (K, K)
    assert get_rank(R) == expected_rank


def test_forward_backward_smoothing_recovers_rank():
    # 2P >= M: P = 2 subarrays are enough for M = 3
    R = SpatialSmoothing(7, forward_backward=True).get_smoothed_covariance(get_coherent_covariance())
    assert get_rank(R) == 3


def test_forward_backward_equals_subarray_average():
    # the full-array procedure equals the average of the forward and backward covariances of the subarrays
    Rxx = get_coherent_covariance()
    K = 6
    J = np.eye(K)[::-1]
    P = Rxx.shape[0] - K + 1
    expected = sum((Rxx[i:i+K, i:i+K] + J @ Rxx[i:i+K, i:i+K].conj() @ J) / 2 for i in range(P)) / P
    R = SpatialSmoothing(K, forward_backward=True).get_smoothed_covariance(Rxx)
    assert np.allclose(R, expected)


def test_reversed_conjugate_steering_vector():
    K = 7
    J = np.eye(K)[::-1]
    for t in ANGLES:
        s = get_steering(np.arange(K), np.array([t]))[:, 0]
        assert np.allclose(J @ s.conj(), np.exp(-2j * np.pi * (K - 1) * D * np.sin(t)) * s)


def test_khatri_rao_extension_of_mra4():
    positions = np.array([0, 1, 4, 6])
    kr = KhatriRaoProductExtension(positions)
    assert np.array_equal(kr.get_virtual_positions(), np.arange(-6, 7))
    # uncorrelated signals: the virtual signal vector is the virtual ULA response to the signal powers
    powers = np.array([1.0, 0.5, 0.25])
    A = get_steering(positions, ANGLES)
    R = A @ np.diag(powers) @ A.conj().T
    z = kr.get_signal(R)
    assert np.allclose(z, get_steering(np.arange(-6, 7), ANGLES) @ powers)


def test_khatri_rao_extension_rejects_holes():
    with pytest.raises(ValueError):
        KhatriRaoProductExtension(np.array([0, 1, 5]))
