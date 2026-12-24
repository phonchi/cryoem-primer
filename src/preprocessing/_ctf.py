"""帶像散的 CTF 與功率譜估計。"""
import numpy as np

LAM, CS, W = 0.019687, 2.7e7, 0.1                        # 300 kV 的波長（Å）、球差（Å）、振幅對比

def freq(L, px):
    f = np.fft.fftshift(np.fft.fftfreq(L, px))
    return np.hypot(f[None], f[:, None]), np.arctan2(f[:, None], f[None])

def ctf2d(k, a, du, dv, ang):
    """du、dv 是兩個主軸的離焦（Å，欠焦為正），ang 是 du 軸與 x 軸的夾角。"""
    df = (du + dv) / 2 + (du - dv) / 2 * np.cos(2 * (a - ang))
    return -np.sin(np.pi * LAM * df * k ** 2 - np.pi / 2 * CS * LAM ** 3 * k ** 4 + np.arcsin(W))

def mean_periodogram(img, n):
    """重疊 50% 的小塊，乘 Hann 窗後平均 |FFT|²；白雜訊的期望值等於其變異數。"""
    w = np.outer(np.hanning(n), np.hanning(n)); w /= np.sqrt(np.mean(w ** 2)); s = n // 2
    P = [np.abs(np.fft.fft2(w * (b - b.mean()))) ** 2 for i in range(0, img.shape[0] - n + 1, s)
         for j in range(0, img.shape[1] - n + 1, s) for b in [img[i:i + n, j:j + n]]]
    return np.fft.fftshift(np.mean(P, 0)) / n ** 2, len(P)
