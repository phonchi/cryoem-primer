"""四個數字的 EM，以及下界如何把概似往上推。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

x = np.array([0.0, 1, 3, 4])
phi = lambda x, m: np.exp(-(x - m) ** 2 / 2) / np.sqrt(2 * np.pi)

def em_round(mu, pi):
    p = pi * phi(x[:, None], mu); r = p / p.sum(1, keepdims=True)      # E 步：責任
    N = r.sum(0)
    return r, (r * x[:, None]).sum(0) / N, N / len(x), np.log(p.sum(1)).sum()

mu, pi = np.array([0.0, 4.0]), np.array([.5, .5])
for t in range(4):
    r, mu_new, pi_new, ll = em_round(mu, pi)
    print(f"第 {t} 輪：μ = {np.round(mu, 3)}，對數概似 {ll:.4f}，第 1 群的後驗機率 {np.round(r[:, 0], 4)}")
    mu, pi = mu_new, pi_new
# hide
# 只有一個參數：兩群平均為 ±m，畫出對數概似與兩次迭代的下界
rng = np.random.default_rng(0); y = rng.choice([-1, 1], 60) * 1.5 + rng.normal(size=60)
ell = lambda m: np.log(.5 * phi(y, m) + .5 * phi(y, -m)).mean()
def bound(m, m0):
    r = 1 / (1 + np.exp(-2 * y * m0)); q = np.array([r, 1 - r])
    return (q * (np.log(.5) + np.log(np.array([phi(y, m), phi(y, -m)])) - np.log(q))).sum(0).mean()
g = np.linspace(0, 2.6, 200); m0 = .35; up = lambda m: (np.tanh(y * m) * y).mean(); m1 = up(m0); m2 = up(m1)
fig, ax = plt.subplots(figsize=(6.6, 3.6)); ax.plot(g, [ell(m) for m in g], color="k", label="對數概似 ℓ(m)")
for a, c, n in ((m0, ORANGE, "第 1 輪的下界"), (m1, BLUE, "第 2 輪的下界")):
    ax.plot(g, [bound(m, a) for m in g], color=c, label=n); ax.plot([a], [ell(a)], "o", color=c)
    b = up(a); ax.plot([b, b], [bound(b, a), ell(b)], ":", color=GRAY); ax.plot([b], [bound(b, a)], "^", color=c)
ax.set_ylim(ell(0) - .25, max(ell(m) for m in g) + .05); ax.set_xlabel("參數 m"); ax.set_ylabel("每筆資料平均"); ax.legend(fontsize=9)
save(fig, "bound"); value(m0=m0, m1=m1, m2=m2)
# show
