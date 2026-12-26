"""本頁共用：有色雜訊、白化與單位範數的 DFT。"""
import numpy as np
from _spa import project, rot_z


def dft(x):
    return np.fft.fft2(x, norm="ortho")


def idft(X):
    return np.real(np.fft.ifft2(X, norm="ortho"))


def freq(L):
    f = np.fft.fftfreq(L)
    return f[None, :], f[:, None]                      # kx, ky（週期／像素）


def ice_psd(L, white=0.4, low=20.0, k0=0.04, p=1):
    """示範用的雜訊功率譜：白雜訊加上低頻較強的背景。"""
    kx, ky = freq(L)
    return white + low / (1 + (kx ** 2 + ky ** 2) / k0 ** 2) ** p


def color(rng, psd, n):
    """功率譜為 psd 的平穩常態雜訊。"""
    return idft(dft(rng.normal(size=(n, *psd.shape))) * np.sqrt(psd))


def view(L, angle=0.0, shift=(0.0, 0.0), R0=np.eye(3)):
    """小模擬分子在某個方向的投影，再做平面內旋轉與位移；減去平均。"""
    a = np.atleast_1d(angle)
    s = np.broadcast_to(np.atleast_2d(shift), (len(a), 2))
    x = project(rot_z(a) @ R0, L=L, shifts=s)
    return x - x.mean((1, 2), keepdims=True)
