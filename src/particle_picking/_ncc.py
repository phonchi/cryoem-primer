"""以 FFT 計算的局部正規化互相關。"""
import numpy as np
from _mic import BOX

g = np.arange(BOX) - BOX // 2
MASK = (np.add.outer(g ** 2, g ** 2) <= 16 ** 2).astype(float)      # 半徑 16 像素的圓形遮罩

def conv(F, h, L):
    """h 以方框中心為原點，計算 Σ_u h(u) y(r+u)。F 是 y 的 FFT。"""
    b = len(h); H = np.zeros((L, L)); H[:b, :b] = h; H = np.roll(H, (-(b // 2), -(b // 2)), (0, 1))
    return np.real(np.fft.ifft2(F * np.fft.fft2(H).conj()))

def fast_ncc(y, temps, mask):
    """回傳每個位置對所有模板的最大 NCC，以及是哪個模板。"""
    L, m = len(y), mask.sum(); F, F2 = np.fft.fft2(y), np.fft.fft2(y ** 2)
    mean = conv(F, mask, L) / m                          # 局部平均
    sd = np.sqrt(np.maximum(conv(F2, mask, L) / m - mean ** 2, 1e-12))       # 局部標準差
    best, arg = np.full((L, L), -np.inf), np.zeros((L, L), int)
    for i, t in enumerate(temps):
        t = (t - t[mask > 0].mean()) * mask; t = t / np.sqrt((t ** 2).sum())   # 遮罩內平均 0、長度 1
        c = conv(F, t, L) / (np.sqrt(m) * sd)            # 模板平均是 0，不必再減局部平均
        best, arg = np.maximum(best, c), np.where(c > best, i, arg)
    return best, arg
