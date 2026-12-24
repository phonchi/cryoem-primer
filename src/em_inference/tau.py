"""由資料估計先驗變異數 τ²：三種更新規則會停在哪裡。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

def iterate(P, nu, rule, T=1.0, tau2=None, iters=200):
    """P：某一圈上 |ȳ|² 的平均；nu：平均後的雜訊變異數 σ²/n。回傳收縮權重 w。"""
    tau2 = P if tau2 is None else tau2
    for _ in range(iters):
        w = tau2 / (tau2 + nu)                          # M 步：x̂ = w ȳ
        tau2 = T * w ** 2 * P                           # τ² = T·平均|x̂|²
        if rule == "posterior": tau2 += w * nu          # 補上事後變異數
    return tau2 / (tau2 + nu)

ssnr = np.geomspace(.05, 100, 300); w_opt = ssnr / (1 + ssnr)          # 真正的 S/ν 與最佳權重
curves = {"T = 1": [iterate(s + 1, 1.0, "plain", 1) for s in ssnr], "T = 4": [iterate(s + 1, 1.0, "plain", 4) for s in ssnr],
          "加上事後變異數": [iterate(s + 1, 1.0, "posterior") for s in ssnr]}
# hide
crit = ssnr[np.argmax(np.array(curves["T = 1"]) > .1)]; print(f"T = 1 時，SSNR 低於 {crit:.2f} 的頻率會被歸零（理論值 3）")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3)); ax[0].semilogx(ssnr, w_opt, color="k", lw=4, alpha=.25, label="最佳 Wiener 權重")
for (k, v), c in zip(curves.items(), (ORANGE, GREEN, BLUE)): ax[0].semilogx(ssnr, v, color=c, label=k, ls="--" if c == BLUE else "-")
ax[0].set_xlabel("平均圖在這一圈的 S/ν"); ax[0].set_ylabel("收縮權重 w"); ax[0].legend(fontsize=9)
rng = np.random.default_rng(6); k = np.arange(1, 41); S = 300 * np.exp(-k / 5.0); m = 2 * k          # 每圈 m 個實係數
mse = {}
for rep in range(200):
    X = [np.sqrt(s) * rng.normal(size=q) for s, q in zip(S, m)]; Yb = [x + rng.normal(size=len(x)) for x in X]
    P = np.array([np.mean(y ** 2) for y in Yb])
    rules = {"不收縮": np.ones(40), "T = 1": np.array([iterate(p, 1., "plain", 1) for p in P]) if rep < 200 else 0, "T = 4": np.array([iterate(p, 1., "plain", 4, iters=60) for p in P]), "加上事後變異數": np.array([iterate(p, 1., "posterior", iters=60) for p in P]), "最佳": S / (S + 1)}
    for n, w in rules.items(): mse.setdefault(n, []).append([np.sum((a * y - x) ** 2) for a, y, x in zip(w, Yb, X)])
tot = {n: np.mean(v, 0) for n, v in mse.items()}
for (n, v), c in zip(tot.items(), (GRAY, ORANGE, GREEN, BLUE, "k")): ax[1].plot(k, np.cumsum(v), color=c, label=f"{n}", lw=1.2 if c == "k" else 2)
ax[1].set_xlabel("頻率圈"); ax[1].set_ylabel("累積平方誤差"); ax[1].legend(fontsize=9); save(fig, "tau")
print("總平方誤差：", {n: round(float(v.sum()), 1) for n, v in tot.items()})
value(crit=crit, raw=tot["不收縮"].sum(), t1=tot["T = 1"].sum(), t4=tot["T = 4"].sum(), pv=tot["加上事後變異數"].sum(), opt=tot["最佳"].sum())
# show
