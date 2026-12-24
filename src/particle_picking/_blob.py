"""多尺度 LoG 分數。"""
import numpy as np

def log_score(y, radii):
    """多尺度、尺度正規化的 -σ²∇²G * y；σ = 半徑/√2。以 Fourier 計算。"""
    k2 = (2 * np.pi) ** 2 * np.add.outer(np.fft.fftfreq(len(y)) ** 2, np.fft.fftfreq(len(y)) ** 2); F = np.fft.fft2(y - y.mean())
    out = []
    for r in radii:
        s2 = r ** 2 / 2
        out.append(np.real(np.fft.ifft2(F * s2 * k2 * np.exp(-s2 * k2 / 2))))
    return np.max(out, 0)
