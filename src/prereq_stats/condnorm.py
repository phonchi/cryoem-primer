"""看到 y 之後，x 的分布怎麼改變。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GRAY

rng = np.random.default_rng(2); tau2, s2, n = 1.0, 0.5, 200000
x = rng.normal(0, np.sqrt(tau2), n); y = x + rng.normal(0, np.sqrt(s2), n)
near = np.abs(y - 1.5) < 0.05                                                    # 用抽樣近似「已知 y = 1.5」
w = tau2 / (tau2 + s2); print(f"公式：平均 {w * 1.5:.3f}，變異數 {tau2 - tau2 ** 2 / (tau2 + s2):.3f}"); print(f"抽樣：平均 {x[near].mean():.3f}，變異數 {x[near].var():.3f}（{near.sum()} 筆）")
print(f"平方誤差：直接用 y {np.mean((y - x) ** 2):.3f}，用條件期望 {np.mean((w * y - x) ** 2):.3f}")
# hide
value(m=w * 1.5, v=s2 * w, ms=x[near].mean(), vs=x[near].var(), e1=np.mean((y - x) ** 2), e2=np.mean((w * y - x) ** 2))
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4)); ax[0].plot(x[:2500], y[:2500], ".", ms=3, color=BLUE, alpha=.35); ax[0].axhline(1.5, color=ORANGE); t = np.linspace(-3.5, 3.5, 200); ax[0].plot(w * t, t, "--", color="k", lw=1.5, label="E[x | y]"); ax[0].set_ylim(-4, 4); ax[0].set_xlabel("x"); ax[0].set_ylabel("y"); ax[0].legend()
g = lambda m, v: np.exp(-(t - m) ** 2 / 2 / v) / np.sqrt(2 * np.pi * v); ax[1].plot(t, g(0, tau2), color=GRAY, label="邊際 p(x)"); ax[1].plot(t, g(w * 1.5, w * s2), color=ORANGE, label="條件 p(x | y = 1.5)"); ax[1].hist(x[near], 40, density=True, color=ORANGE, alpha=.25); ax[1].set_ylim(0, 1.05); ax[1].set_xlabel("x"); ax[1].legend(loc="upper left", fontsize=9); save(fig, "condnorm")
# show
