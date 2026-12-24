"""三種門檻曲線：3σ、半位元與固定值。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY

def bit_threshold(bits, n):
    """每個係數累積 bits 位元資訊時的 FSC；n 是殼內係數個數（含 Friedel 對）。"""
    s = (2 ** bits - 1) / 2                         # 全圖的 SNR 除以 2，得半圖的 SNR
    return (s + (2 * np.sqrt(s) + 1) / np.sqrt(n)) / (s + 1 + 2 * np.sqrt(s) / np.sqrt(n))

# hide
r = np.arange(1, 65); n = 4 * np.pi * r ** 2
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(r, 3 / np.sqrt(n), color=GRAY, label="3σ"); ax.plot(r, bit_threshold(.5, n), color=BLUE, label="半位元"); ax.plot(r, bit_threshold(1, n), color=GREEN, label="一位元")
ax.axhline(.143, color=RED, ls="--", lw=1.4, label="0.143"); ax.axhline(.5, color=ORANGE, ls="--", lw=1.4, label="0.5")
ax.set_ylim(0, 1); ax.set_xlabel("殼層半徑（1/L 為單位）"); ax.set_ylabel("門檻"); ax.legend(ncol=2, fontsize=9)
save(fig, "thresholds")
print(" FSC   半圖SSNR  全圖SSNR  C_ref  每係數位元")
for t in (.143, 1 / 7, .1716, 1 / 3, .5, .8):
    h = t / (1 - t); print(f"{t:.3f}  {h:7.3f}  {2*h:7.3f}  {np.sqrt(2*t/(1+t)):6.3f}  {np.log2(1+2*h):6.3f}")
print("半位元門檻，半徑 5、10、20、40 殼：", np.round(bit_threshold(.5, 4 * np.pi * np.array([5, 10, 20, 40.]) ** 2), 3))
value(h5=bit_threshold(.5, 4 * np.pi * 25), h20=bit_threshold(.5, 4 * np.pi * 400), lim=(2 ** .5 - 1) / (2 ** .5 + 1), bit143=np.log2(4 / 3), sig20=3 / np.sqrt(4 * np.pi * 400))
