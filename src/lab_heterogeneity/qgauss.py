"""高斯與 q-高斯：沿一個方向積分之後還是不是同一族？"""
import numpy as np
from scipy.special import beta as B
from scipy.integrate import quad
from _lab import plt, save, value, BLUE, ORANGE, GREEN, PURPLE, RED, GRAY

def e_q(u, q):
    """q-指數函數；q→1 時就是 exp(u)。"""
    return np.exp(u) if q == 1 else np.maximum(1 + (1 - q) * u, 0) ** (1 / (1 - q))

def projected(rho2, q, b):
    """∫ e_q(−b(ρ²+z²)) dz 的閉式：仍是 q-高斯，但 1/(1−q′) = 1/(1−q) + 1/2。"""
    if q == 1: return np.sqrt(np.pi / b) * np.exp(-b * rho2)
    p = 1 / (1 - q); q2 = 1 - 1 / (p + .5); b2 = b * (p + .5) / p
    c = B(.5, p + 1) * np.sqrt(p / b) if q < 1 else B(.5, -p - .5) * np.sqrt(-p / b)
    return c * e_q(-b2 * rho2, q2)

# hide
fig, ax = plt.subplots(1, 3, figsize=(11.3, 3.3)); r = np.linspace(0, 3.5, 200); qs = [(.5, ORANGE), (.9, GREEN), (1, GRAY), (1.5, BLUE)]; worst = 0
for q, c in qs:
    ax[0].plot(r, e_q(-r ** 2 / 2, q), color=c, label=f"q = {q}"); g = r * e_q(-r ** 2 / 2, q) ** q; ax[1].plot(r, g, color=c)
    num = np.array([quad(lambda z: float(e_q(-(x * x + z * z) / 2, q)), -60, 60, points=[-3, 0, 3], limit=400)[0] for x in r[::12]])
    cl = projected(r ** 2, q, .5); ax[2].plot(r, cl / cl[0], color=c); ax[2].plot(r[::12], num / cl[0], "o", ms=4, color=c)
    m = abs(num - projected(r[::12] ** 2, q, .5)).max(); worst = max(worst, m if q != 1.5 else 0); q2 = 1 if q == 1 else 1 - 1 / (1 / (1 - q) + .5); print(f"q = {q}：投影後 q′ = {q2:.3f}，閉式與數值積分最大差 {m:.1e}"); value(**{f"q{int(q*10)}": q2})
for a, t in zip(ax, ("三維剖面 $e_q(-r^2/2)$", "對中心位置的梯度大小", "投影後的剖面（線：閉式，點：數值積分）")): a.set_title(t); a.set_xlabel("離中心的距離")
ax[0].legend(fontsize=9); save(fig, "qgauss")
