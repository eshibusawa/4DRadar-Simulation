# This file is part of 4DRadar-Simulation.
# Copyright (c) 2024, 2026, Eijiro Shibusawa <phd_kimberlite@yahoo.co.jp>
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

from typing import Callable

import numpy as np

from radar_simulation import ChirpConfiguration
from sensor import MIMOVirtualArray

class RangeDopplerFFT:
    def __init__(self):
        self.use_2D_FFT = False

    @staticmethod
    def get_fft_size(sz:int) -> int:
        ret = (2 ** int(np.ceil(np.log(sz) / np.log(2))))
        return ret

    @staticmethod
    def get_fft_sizes(szl:list[int]) -> tuple[int]:
        ret = list()
        for sz in szl:
            ret.append(RangeDopplerFFT.get_fft_size(sz))
        return tuple(ret)

    @staticmethod
    def get_range_bins(cc:ChirpConfiguration) -> np.ndarray:
        sz = RangeDopplerFFT.get_fft_size(cc.num_adc)
        if cc.num_adc == sz:
            ret = np.arange(0, cc.range_max, cc.range_resolution)
        else:
            ret = np.arange(0, cc.range_max, cc.range_max / sz)
        return ret

    @staticmethod
    def get_velocity_bins(cc:ChirpConfiguration) -> np.ndarray:
        return np.linspace(-cc.doppler_max, cc.doppler_max, RangeDopplerFFT.get_fft_size(cc.num_chirps))

    def get_2d_fft(self, data_cube:np.ndarray) -> np.ndarray:
        szl = RangeDopplerFFT.get_fft_sizes(data_cube.shape[-2:])
        if self.use_2D_FFT:
            dfft = np.fft.fftshift(np.fft.fft2(data_cube, s=szl[::-1], axes=(-1, -2)), axes=-2)
        else:
            # use this like process for windowing
            rfft = np.fft.fft(data_cube, n=szl[-1], axis=-1)
            dfft = np.fft.fft(rfft, n=szl[-2], axis=-2)
            dfft = np.fft.fftshift(dfft, axes=-2)

        return dfft

    def get_1d_fft(self, data_cube:np.ndarray) -> np.ndarray:
        sz = RangeDopplerFFT.get_fft_size(data_cube.shape[-1])
        rfft = np.fft.fft(data_cube, n=sz, axis=-1)

        return rfft

class BeamFormingDOA:
    def __init__(self, mva:MIMOVirtualArray, angle_fft_size: int = 256):
        self.angle_fft_size = angle_fft_size
        self.array_dimension = mva.get_array_dimension()
        self.angle_bins = mva.get_fft_angle_bins(self.angle_fft_size)

    def get_angle_bins(self) -> np.ndarray:
        return self.angle_bins

    def get_angle_fft(self, X: np.ndarray) -> np.ndarray:
        if self.array_dimension == 1:
            ret = np.fft.fftshift(np.fft.fft(X, n=self.angle_fft_size, axis=-1), axes=-1)
        elif self.array_dimension == 2:
            ret = np.fft.fftshift(np.fft.fft2(X, s=(self.angle_fft_size[0], self.angle_fft_size[1]), axes=(-2, -1)), axes=(-2, -1))
        else:
            ret = None
        return ret

class MUSIC:
    def __init__(self, rank_estimator: Callable):
        self.rank_estimator = rank_estimator

    def get_music_spectrum(self, Rxx: np.ndarray, Atheta: np.ndarray) -> np.ndarray:
        ret = np.empty(Atheta.shape[1], dtype=Rxx.dtype)
        w, V = np.linalg.eigh(Rxx) # Rxx is Hermitian; eigenvalues in ascending order
        w, V = w[::-1], V[:,::-1] # descending order: the signal subspace comes first
        rank = self.rank_estimator(w)
        En = V[:,rank:]

        for s in range(Atheta.shape[1]):
            EnVs = np.dot(En.conj().T, Atheta[:,s])
            ret[s] = np.inner(Atheta[:,s].conj(), Atheta[:,s]) / np.inner(EnVs.conj(), EnVs)

        return ret

class SpatialSmoothing:
    # [1] Y. Karasawa, Technical Report YK-050, 2020 (forward and forward/backward spatial smoothing)
    def __init__(self, subarray_size: int, forward_backward: bool = False):
        self.subarray_size = subarray_size
        self.forward_backward = forward_backward

    def get_num_subarrays(self, num_elements: int) -> int:
        return num_elements - self.subarray_size + 1

    def get_smoothed_covariance(self, Rxx: np.ndarray) -> np.ndarray:
        K = self.subarray_size
        P = self.get_num_subarrays(Rxx.shape[0])
        if P < 1:
            raise ValueError('subarray size exceeds the number of elements')
        R = Rxx
        if self.forward_backward:
            J = np.eye(Rxx.shape[0])[::-1] # exchange matrix
            R = (Rxx + J @ Rxx.conj() @ J) / 2 # Eqs. (19) and (20) in [1]
        ret = np.zeros((K, K), dtype=Rxx.dtype)
        for i in range(P):
            ret += R[i:i+K, i:i+K] # covariance of the i-th subarray, Eq. (16) in [1]
        ret /= P
        return ret

class KhatriRaoProductExtension:
    # [2] S. Shirai, H. Yamada, and Y. Yamaguchi, IEICE Trans. Commun., vol. E96-B, no. 10, pp. 2475-2482, 2013
    def __init__(self, positions: np.ndarray):
        # positions: element positions in units of the element spacing d (integers)
        self.positions = np.asarray(positions, dtype=np.int32)
        lags = self.positions[:, None] - self.positions[None, :]
        max_lag = np.max(lags)
        self.virtual_positions = np.arange(-max_lag, max_lag + 1)
        if not np.all(np.isin(self.virtual_positions, lags)):
            raise ValueError('the difference coarray has holes')
        self.lags = lags

    def get_virtual_positions(self) -> np.ndarray:
        return self.virtual_positions

    def get_signal(self, Rxx: np.ndarray) -> np.ndarray:
        # vec(Rxx) of Eq. (6) in [2] with the repeated elements averaged:
        # Rxx[p, q] is the response of a virtual element at positions[p] - positions[q]
        ret = np.empty(self.virtual_positions.shape[0], dtype=Rxx.dtype)
        for k, lag in enumerate(self.virtual_positions):
            ret[k] = np.mean(Rxx[self.lags == lag])
        return ret
