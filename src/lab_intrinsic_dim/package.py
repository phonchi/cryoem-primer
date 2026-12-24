"""用公開套件 componentwise-danco 比較 Full 與 Profiled。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY
from _danco import load
from _est import mind_ml, mle, sphere

DANCo = load()
# 先重現套件說明文件的例子：D = 50 裡的 20 維常態
X = np.zeros((1000, 50)); X[:, :20] = np.random.default_rng(0).normal(size=(1000, 20))
quick = DANCo(N=1000, k=10, random_state=0, version="DANCo").evaluate_all(X, maxDim=50)

rng = np.random.default_rng(3)
Q = np.linalg.qr(rng.normal(size=(40, 40)))[0]
emb = lambda Y: np.c_[Y, np.zeros((len(Y), 40 - Y.shape[1]))] @ Q
Z = rng.normal(size=(1000, 20))
data = {"常態 20 維": emb(Z), "球面 20 維": emb(sphere(1000, 20, rng)),
        "振幅不齊 σ=0.25": emb(np.exp(.25 * rng.normal(size=(1000, 1))) * Z), "振幅不齊 σ=0.5": emb(np.exp(.5 * rng.normal(size=(1000, 1))) * Z)}
est = DANCo(N=1000, k=10, random_state=0, version="DANCo")        # 校正樣本算一次，重複使用
res = {k: est.evaluate_all(Y, maxDim=40) for k, Y in data.items()}
# hide
ref = est.calibration_statistic["statistics"]; m = np.arange(1, len(ref) + 1); ok = m >= 6
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
ax[0].plot(m, [s["dhat"] for s in ref], "o-", ms=3.5, color=BLUE); ax[0].plot(m, m, color=RED, ls="--", lw=1.2); ax[0].set_xlabel("校正球的真實維度"); ax[0].set_ylabel("MiND 距離估計"); ax[0].set_title("同樣 1,000 點的參考曲線")
nu = np.rad2deg([s["mu_nu"] for s in ref]); ax[1].plot(m[ok], nu[ok], "o-", ms=3.5, color=BLUE, label="校正球")
for (k, s), c in zip(res.items(), (GREEN, GRAY, ORANGE, RED)): ax[1].axhline(np.rad2deg(s["mu_nu"]), color=c, ls="--", lw=1.4, label=k)
ax[1].set_xlabel("校正球的真實維度"); ax[1].set_ylabel("夾角中心 ν（度）"); ax[1].legend(fontsize=8.5, ncol=2, loc="lower left"); ax[1].set_ylim(50, 88)
save(fig, "package")
print(f"套件說明的例子（真值 20）：Full {quick['de_standard']:.3f}，Profiled {quick['de_nustrip']:.3f}\n")
print("資料                 MLE   未校正    ν（度）   Full   Profiled")
v = dict(q0=quick["de_standard"], q1=quick["de_nustrip"])
for t, (k, s) in zip(("g", "s", "a", "b"), res.items()):
    e = mle(data[k]); f, p, h, nn = s["de_standard"], s["de_nustrip"], s["dhat"], np.rad2deg(s["mu_nu"])
    print(f"{k:<14s}\t{e:7.2f}{h:8.2f}{nn:10.1f}{f:9.2f}{p:9.2f}"); v |= {t + "_mle": e, t + "_f": f, t + "_p": p, t + "_h": h, t + "_nu": nn}
value(**v)
