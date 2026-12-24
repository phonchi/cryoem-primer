"""教學示範：同一個網路、同一批影像，只換旋轉的表示法。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, PURPLE, GRAY
from _net import data, features, fit
from _rep import *

rng = np.random.default_rng(1)
q, R, X, sig = data(20000, 5., rng)                       # 訓練
qt, Rt, Xt, _ = data(2000, 5., rng, sig)                 # 測試
phi = features(X); F, Ft = phi(X), phi(Xt)
unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
methods = {
    "Euler 角": (to_euler(R), from_euler),
    "四元數（w ≥ 0）": (q, lambda y: quat_to_R(unit(y))),
    "六維表示": (to_six(R), from_six),
    "四元數外積": (to_quad(q), lambda y: quat_to_R(from_quad(y)[0])),
}
err = {k: angle(dec(fit(F, Y)(Ft)), Rt) for k, (Y, dec) in methods.items()}
# hide
w = np.abs(qt[:, 0]); edges = np.quantile(w, np.linspace(0, 1, 9)); mid = (edges[1:] + edges[:-1]) / 2
near = w < .15; cols = (RED, ORANGE, BLUE, GREEN)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
for (k, e), c in zip(err.items(), cols):
    ax[0].plot(np.sort(np.rad2deg(e)), np.linspace(0, 1, len(e)), color=c, label=k)
    ax[1].plot(mid, [np.rad2deg(np.median(e[(w >= a) & (w <= b)])) for a, b in zip(edges[:-1], edges[1:])], "o-", color=c, label=k)
ax[0].set_xscale("log"); ax[0].set_xlim(1, 180); ax[0].set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"]); ax[0].minorticks_off()
ax[0].set_xlabel("角度誤差（度）"); ax[0].set_ylabel("累積比例"); ax[0].legend(fontsize=9)
ax[1].set_xlabel("真實四元數的 |w|（0 是不連續處）"); ax[1].set_ylabel("誤差中位數（度）")
save(fig, "regress")
print("測試誤差（度）        中位數   90% 分位   >30 度比例   |w|<0.15 的中位數")
for k, e in err.items():
    d = np.rad2deg(e); print(f"{k}\t{np.median(d):8.2f}{np.quantile(d, .9):10.2f}{np.mean(d > 30):10.1%}{np.median(d[near]):12.2f}")
v = {}
for s, e in zip("eqsm", err.values()):
    d = np.rad2deg(e); v |= {s + "_med": np.median(d), s + "_90": np.quantile(d, .9), s + "_bad": np.mean(d > 30), s + "_near": np.median(d[near])}
value(**v)
