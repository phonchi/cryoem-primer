"""四個估計量在已知維度的流形上差多少。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, PURPLE, GRAY
from _est import ESTIMATORS, ball, sphere, swiss

N, reps, dims = 1000, 5, [2, 5, 10, 20, 30, 50]
def run(make):
    """(方法, 重複)"""
    return np.array([[f(X) for f in ESTIMATORS.values()] for X in (make(np.random.default_rng(s)) for s in range(reps))]).T

up = np.array([run(lambda r, d=d: sphere(N, d, r)).mean(1) for d in dims])        # 維度升高
ns = [250, 500, 1000, 2000, 4000]
grow = np.array([run(lambda r, n=n: sphere(n, 20, r)).mean(1) for n in ns])       # 樣本變多
roll = run(lambda r: swiss(N, r)).mean(1)
etas = [0, .02, .05, .1, .2]
Q = np.linalg.qr(np.random.default_rng(9).normal(size=(20, 20)))[0][:, :4]         # 三維球面，放進二十維
noise = np.array([run(lambda r, e=e: sphere(N, 3, r) @ Q.T + r.normal(scale=e, size=(N, 20))).mean(1) for e in etas])
# hide
cols = (GRAY, ORANGE, GREEN, BLUE); names = list(ESTIMATORS); fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.7))
for j, (m, c) in enumerate(zip(names, cols)):
    ax[0].plot(dims, up[:, j], "o-", color=c, label=m); ax[1].plot(ns, grow[:, j], "o-", color=c); ax[2].plot(etas, noise[:, j], "o-", color=c)
ax[0].plot([0, 50], [0, 50], color=RED, ls="--", lw=1.2, label="真值"); ax[1].axhline(20, color=RED, ls="--", lw=1.2); ax[2].axhline(3, color=RED, ls="--", lw=1.2)
ax[0].legend(fontsize=9); ax[0].set_xlabel("球面的維度"); ax[0].set_ylabel("估計值"); ax[1].set_xscale("log"); ax[1].set_xticks(ns, [str(n) for n in ns]); ax[1].minorticks_off(); ax[1].set_ylim(0, 22); ax[1].set_xlabel("樣本數（維度 20）"); ax[2].set_xlabel("每個座標的雜訊標準差（維度 3）")
save(fig, "bias")
head = "".join(f"{m:>9s}" for m in names); print("球面維度" + head)
for a, b in zip(dims, up): print(f"{a:8d}" + "".join(f"{v:10.2f}" for v in b))
print("瑞士捲 2" + "".join(f"{v:10.2f}" for v in roll)); print("\n雜訊   " + head)
for a, b in zip(etas, noise): print(f"{a:8.2f}" + "".join(f"{v:10.2f}" for v in b))
print("\n樣本數  " + head)
for a, b in zip(ns, grow): print(f"{a:8d}" + "".join(f"{v:10.2f}" for v in b))
K = ("pca", "mle", "two", "mind")
value(**{f"{k}{d}": up[i, j] for i, d in enumerate(dims) for j, k in enumerate(K)}, **{f"{k}_n{i}": noise[i, j] for i in range(5) for j, k in enumerate(K)}, **{f"{k}_s{n}": grow[i, j] for i, n in enumerate(ns) for j, k in enumerate(K)}, **{f"{k}_roll": roll[j] for j, k in enumerate(K)})
