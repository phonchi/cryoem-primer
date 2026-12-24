"""用一個常態分布近似雙峰分布：兩個方向的 KL 給出不同答案。"""
import numpy as np
from scipy.optimize import minimize
from _lab import plt, save, value, BLUE, ORANGE, GRAY

x = np.linspace(-9, 9, 3601); dx = x[1] - x[0]; g = lambda m, s: np.exp(-(x - m) ** 2 / (2 * s * s)) / (np.sqrt(2 * np.pi) * s)
p = 0.6 * g(-2, .7) + 0.4 * g(2.2, .8)
kl = lambda a, b: np.sum(a * (np.log(a + 1e-300) - np.log(b + 1e-300))) * dx
fit = lambda f, m0: minimize(lambda u: f(g(u[0], np.exp(u[1]))), [m0, 0.0], method="Nelder-Mead").x
a = fit(lambda q: kl(p, q), 0.5); b = [fit(lambda q: kl(q, p), m) for m in (-2.0, 2.0)]
print(f"最小化 KL(p‖q)：平均 {a[0]:.2f}，標準差 {np.exp(a[1]):.2f}；p 的平均 {np.sum(x * p) * dx:.2f}，標準差 {np.sqrt(np.sum(x * x * p) * dx - (np.sum(x * p) * dx) ** 2):.2f}")
for u in b: print(f"最小化 KL(q‖p)：平均 {u[0]:.2f}，標準差 {np.exp(u[1]):.2f}，KL = {kl(g(u[0], np.exp(u[1])), p):.3f}")
# hide
value(am=a[0], as_=np.exp(a[1]), b1=kl(g(b[0][0], np.exp(b[0][1])), p), b2=kl(g(b[1][0], np.exp(b[1][1])), p)); fig, ax = plt.subplots(figsize=(7, 3)); ax.fill_between(x, p, color=GRAY, alpha=.3, label="p"); ax.plot(x, g(a[0], np.exp(a[1])), color=BLUE, label="最小化 KL(p‖q)"); ax.plot(x, g(b[0][0], np.exp(b[0][1])), color=ORANGE, label="最小化 KL(q‖p)，從左峰開始"); ax.plot(x, g(b[1][0], np.exp(b[1][1])), color=ORANGE, ls="--", label="從右峰開始"); ax.set_xlim(-6, 8.5); ax.legend(fontsize=9); save(fig, "kl")
# show
