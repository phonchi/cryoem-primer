"""由散度得到的加權平均：離群值的權重會變小。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

def expq(u, q): return np.exp(u) if q == 1 else np.maximum(1 + (1 - q) * u, 0) ** (1 / (1 - q))
def weight(r2, gamma, q): return expq(-r2 / 2, q) ** (gamma - (1 - q)) * (expq(-r2 / 2, q) > 0)       # r2 = ‖x-μ‖²/σ²
def center(x, gamma, q=1.0, iters=100):
    mu = np.median(x)
    for _ in range(iters): w = weight((x - mu) ** 2, gamma, q); mu = np.sum(w * x) / np.sum(w)
    return mu
rng = np.random.default_rng(8); rate = [0, .05, .1, .2, .3]; T = {}
for e in rate:
    E = []
    for _ in range(400): x = rng.normal(size=200); x[: int(200 * e)] += 6; E.append([x.mean(), np.median(x), center(x, .5), center(x, .5, .8)])
    T[e] = np.sqrt(np.mean(np.square(E), 0)); print(f"離群值 {e:4.0%}：平均數 {T[e][0]:.3f}，中位數 {T[e][1]:.3f}，γ = 0.5 {T[e][2]:.3f}，γ = 0.5 且 q = 0.8 {T[e][3]:.3f}")
# hide
value(m2=T[.2][0], d2=T[.2][1], g2=T[.2][2], q2=T[.2][3], m0=T[0][0], g0=T[0][2]); fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.2)); r = np.linspace(0, 6, 300)
for (g, q, l), c in zip(((0, 1, "γ → 0：平均數"), (.5, 1, "γ = 0.5，常態"), (.5, .8, "γ = 0.5，q = 0.8")), (GRAY, BLUE, ORANGE)): ax[0].plot(r, weight(r ** 2, g, q), color=c, label=l)
ax[0].set_xlabel("離中心的距離／σ"); ax[0].set_ylabel("權重"); ax[0].legend(fontsize=9); Q = np.array(list(T.values()))
for j, (l, c) in enumerate(zip(("平均數", "中位數", "γ = 0.5，常態", "γ = 0.5，q = 0.8"), (GRAY, GREEN, BLUE, ORANGE))): ax[1].semilogy(rate, Q[:, j], "o-", color=c, label=l)
ax[1].set_xlabel("離群值比例"); ax[1].set_ylabel("均方根誤差"); ax[1].legend(fontsize=9); save(fig, "robust")
# show
