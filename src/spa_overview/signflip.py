"""少知道一個正負號，要多付多少資料？"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GRAY

rng = np.random.default_rng(9)
x, trials = 1.0, 4000
def errors(snr, n):
    """回傳兩種做法估計 x² 的相對均方根誤差。用充分統計量的分布直接抽樣，不必真的產生 n 筆。"""
    s2 = x ** 2 / snr
    known = rng.normal(x, np.sqrt(s2 / n), trials) ** 2 - s2 / n                # 正負號已知：先平均再平方
    unknown = s2 / n * rng.noncentral_chisquare(n, n * snr, trials) - s2        # 未知：Σy²/n - σ²
    return [np.sqrt(np.mean((e / x ** 2 - 1) ** 2)) for e in (known, unknown)]

print("SNR     n = 100/SNR 時的相對誤差：已知、未知     未知時要達到相同精度的倍數（理論）")
for snr in (1.0, 0.1, 0.01):
    a, b = errors(snr, int(100 / snr)); print(f"{snr:5.2f} {a:22.2f} {b:8.2f} {(2 + 4 * snr) / (4 * snr):28.1f}")
# hide
    value(**{f"k{int(snr*100)}": a, f"u{int(snr*100)}": b, f"m{int(snr*100)}": (2 + 4 * snr) / (4 * snr)})
# show
# hide
