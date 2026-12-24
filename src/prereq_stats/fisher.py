"""平均數、中位數與 Cramér–Rao 下界。"""
import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar
from _lab import plt, save, value, BLUE, ORANGE, GREEN

rng = np.random.default_rng(3); n, rep, nu = 40, 3000, 3
info = {"常態": 1.0, "t(3)": (nu + 1) / (nu + 3)}                                 # 每筆資料對位置參數的 Fisher 資訊
Z = {"常態": rng.normal(size=(rep, n)), "t(3)": rng.standard_t(nu, size=(rep, n))}
mle = lambda x: minimize_scalar(lambda m: -stats.t.logpdf(x - m, nu).sum(), bracket=(np.median(x) - .3, np.median(x) + .3)).x
V = {k: [n * np.var(z.mean(1)), n * np.var(np.median(z, 1)), n * np.var([mle(r) for r in z[:1000]]) if k != "常態" else n * np.var(z.mean(1))] for k, z in Z.items()}
for k in V: print(f"{k:4s}：下界 n·CRB = {1 / info[k]:.2f}；平均數 {V[k][0]:.2f}，中位數 {V[k][1]:.2f}，最大概似 {V[k][2]:.2f}")
# hide
value(nm=V["常態"][0], nd=V["常態"][1], tm=V["t(3)"][0], td=V["t(3)"][1], tl=V["t(3)"][2], tb=1 / info["t(3)"])
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2)); g = np.linspace(-1, 1, 200)
for m, c in ((10, ORANGE), (40, BLUE)):
    z = rng.normal(size=m); l = np.array([stats.norm.logpdf(z, a).sum() for a in g]); ax[0].plot(g, l - l.max(), color=c, label=f"n = {m}")
ax[0].set_ylim(-8, .5); ax[0].set_xlabel("θ"); ax[0].set_ylabel("對數概似 − 最大值"); ax[0].legend(); i = np.arange(2)
for j, (nm, c) in enumerate(zip(("平均數", "中位數", "最大概似"), (BLUE, ORANGE, GREEN))): ax[1].bar(i + .25 * j - .25, [V[k][j] for k in V], .23, color=c, label=nm)
ax[1].hlines([1, 1 / info["t(3)"]], [-.42, .58], [.42, 1.42], color="k", ls="--", lw=1.4, label="下界"); ax[1].set_xticks(i, ["常態資料", "t(3) 資料"]); ax[1].set_ylabel("n × 變異數"); ax[1].legend(fontsize=9); save(fig, "fisher")
# show
