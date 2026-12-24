"""同樣的殘差平方和，在有色雜訊下代表的意思不同。"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY
from _tools import color, dft, freq, ice_psd, idft, view

rng = np.random.default_rng(0)
L, m = 48, 3000
S = ice_psd(L)                                          # 雜訊功率譜 σ²(k)
A, B = view(L, [0.0, 0.2])                              # 同一個投影，平面內旋轉相差 0.2 弧度
A, B = 0.35 * A, 0.35 * B
whiten = lambda x: idft(dft(x) / np.sqrt(S))            # W = F* diag(1/σ(k)) F

y = A + color(rng, S, m)                                # 真相是 A
raw = ((y - A) ** 2).sum((1, 2)) < ((y - B) ** 2).sum((1, 2))
wy, wA, wB = whiten(y), whiten(A), whiten(B)
wht = ((wy - wA) ** 2).sum((1, 2)) < ((wy - wB) ** 2).sum((1, 2))
print(f"普通平方距離選對 {raw.mean():.3f}；白化後選對 {wht.mean():.3f}")
# hide
from scipy.stats import norm
D = np.abs(dft(A - B)) ** 2
p_w = norm.cdf(0.5 * np.sqrt((D / S).sum())); p_r = norm.cdf(0.5 * D.sum() / np.sqrt((D * S).sum()))
print(f"公式預測：{p_r:.3f} 與 {p_w:.3f}")
value(raw=raw.mean(), wht=wht.mean(), p_r=p_r, p_w=p_w)
kx, ky = freq(L); k = np.hypot(kx, ky); b = np.arange(1, 25) / L
ring = lambda Z: np.array([Z[np.abs(k - c) < .5 / L].mean() for c in b])
fig, ax = plt.subplots(1, 4, figsize=(11, 2.9), width_ratios=[1, 1, 1, 1.5])
show(ax[0], A, "模板 A"); show(ax[1], y[0], "觀測 y"); show(ax[2], wy[0], "白化後的 y")
ax[3].semilogy(b, ring(S), color=ORANGE, label="雜訊功率譜"); ax[3].semilogy(b, ring(D), color=BLUE, label="兩個候選的差異")
ax[3].semilogy(b, ring((np.abs(dft(wy - wA)) ** 2).mean(0)), color=GRAY, label="白化後的雜訊")
ax[3].set_xlabel("頻率（週期／像素）"); ax[3].set_ylim(1e-4, 60); ax[3].legend(fontsize=8.5)
save(fig, "whiten")
# show
