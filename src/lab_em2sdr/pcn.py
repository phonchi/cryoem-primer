"""網格加密時，隨機漫步 Metropolis 與 pCN 的接受率。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE

rng = np.random.default_rng(3); xo = np.array([.15, .35, .5, .7, .9]); yo = np.array([.6, 1., .4, -.5, -.2]); so = .3
def accept(m, beta, method, steps=6000):
    """u(x) = Σ λ_i ξ_i √2 sin(iπx)，λ_i = 2/(iπ)；資料是五個點的函數值加雜訊。直接在係數 ξ 上跑。"""
    i = np.arange(1, m + 1); H = 2 / (i * np.pi) * np.sqrt(2) * np.sin(np.pi * np.outer(xo, i)); nll = lambda z: np.sum((yo - H @ z) ** 2) / (2 * so ** 2)
    z = np.zeros(m); l = nll(z); q = 0; keep = 0
    for _ in range(steps):
        w = rng.normal(size=m); v = z + beta * w if method == "rwm" else np.sqrt(1 - beta ** 2) * z + beta * w; lv = nll(v)
        log_a = l - lv + ((z @ z - v @ v) / 2 if method == "rwm" else 0)
        if np.log(rng.random()) < log_a: z, l = v, lv; keep += 1
    return keep / steps
ms = [4, 16, 64, 256, 1024, 4096]; beta = .2
A = {k: [accept(m, beta, k) for m in ms] for k in ("rwm", "pcn")}
# hide
fig, ax = plt.subplots(figsize=(6.2, 3.3)); ax.semilogx(ms, A["rwm"], "s--", color=ORANGE, label="隨機漫步 Metropolis"); ax.semilogx(ms, A["pcn"], "o-", color=BLUE, label="pCN")
ax.set_xticks(ms, ms); ax.minorticks_off(); ax.set_xlabel("展開的項數"); ax.set_ylabel("接受率"); ax.set_ylim(-.03, 1); ax.legend(fontsize=9); save(fig, "pcn")
print("項數      隨機漫步    pCN"); [print(f"{m:5d}{a:10.3f}{b:9.3f}") for m, a, b in zip(ms, A["rwm"], A["pcn"])]
value(r4=A["rwm"][0], r256=A["rwm"][3], r4096=A["rwm"][-1], p4=A["pcn"][0], p4096=A["pcn"][-1])
