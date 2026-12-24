"""q 指數權重：有限支撐與影響函數"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY, RED
from _gsup import weight

# 由 (q, γ, σ) 直接算 exp_q(u)^{γ-(1-q)}，再和 (s, τ) 的寫法比較
q, gam, sig = 0.98, 0.82, 1.3
s, tau = (1 - q) / (gam - (1 - q)), sig * np.sqrt(2 / (gam - (1 - q)))
d2 = np.linspace(0, 200, 2001)
direct = np.maximum(1 - (1 - q) * d2 / (2 * sig ** 2), 0) ** ((gam - (1 - q)) / (1 - q))
print(f"s = {s:.3f}，τ = {tau:.3f}，兩種寫法的最大差距 {np.abs(direct - weight(d2 / tau ** 2, s)).max():.1e}")
print(f"權重變成 0 的距離：τ/√s = {tau / np.sqrt(s):.2f}，σ√(2/(1-q)) = {sig * np.sqrt(2 / (1 - q)):.2f}")
# hide
print("\n距離/τ      1        2        3        5        7")
r = np.array([1, 2, 3, 5, 7.0])
for ss in (0.025, 0.2, 1.0): print(f"s={ss:<6}", " ".join(f"{w:8.1e}" for w in weight(r ** 2, ss)))
value(s=s, tau=tau, w2=weight(np.array([4.0]), .025)[0], w3=weight(np.array([9.0]), .025)[0], reach=1 / np.sqrt(.025))
x = np.linspace(0, 4, 500); fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3))
for ss, c in ((0.025, BLUE), (0.2, GREEN), (1.0, ORANGE)):
    w = weight(x ** 2, ss); ax[0].plot(x, w, color=c, label=f"s = {ss}"); ax[1].plot(x, x * w, color=c, label=f"s = {ss}")
ax[0].plot(x, np.exp(-x ** 2), ":", color=GRAY, label="高斯（s→0）"); ax[1].plot(x, x, "--", color=RED, label="樣本平均（w=1）")
ax[0].set_title("權重"); ax[1].set_title("一個點對中心的拉力：權重 × 距離"); ax[1].set_ylim(0, 1.2)
for a in ax: a.set_xlabel("距離 / τ"); a.legend(fontsize=9)
save(fig, "weight")
