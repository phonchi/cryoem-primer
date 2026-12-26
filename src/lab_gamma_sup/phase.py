"""相變圖：群數隨 τ 的變化，和三行公式的預測"""
import numpy as np
from sklearn.metrics import adjusted_rand_score
from _lab import plt, save, value, BLUE, ORANGE, GRAY, GREEN, RED
from _gsup import gamma_sup, groups, sqdist, weight
from _views import views, mpca_scores

K, m, r, T, s = 20, 50, 12, 30, 0.025
Y, clean, z, sig = views(K, [m] * K, snr=0.2, L=32, seed=0)
F = mpca_scores(Y, 8, r) / sig                                    # 以雜訊標準差為單位

def shrink(tau, n, D0, T=T):
    """一個類別內兩兩平方距離的遞迴。"""
    D = D0
    for _ in range(T):
        w = weight(np.array(D / tau ** 2), s); D = D * ((1 - w) / (1 + (n - 1) * w)) ** 2
    return D

def critical(n, D0):
    """T 輪內，距離縮到原來的百分之一所需的最小 τ。"""
    t = np.linspace(0.3, 8, 3000); return t[np.argmax([shrink(a, n, D0) < 1e-4 * D0 for a in t])]

tc = critical(m, 2 * r)
taus = np.array([1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0, 2.3, 2.6, 3.0, 3.5])
Kt, ari = [], []
for t in taus:
    lab = groups(gamma_sup(F.astype(np.float32), t, s, iters=T) / t, 0.05)
    Kt.append(lab.max() + 1); ari.append(adjusted_rand_score(z, lab))
print("同類兩兩平方距離的中位數", round(float(np.median(sqdist(F[z == 0], F[z == 0])[np.triu_indices(m, 1)])), 1), "，公式 2r =", 2 * r)
print("τ     ", " ".join(f"{t:5.1f}" for t in taus)); print("群數  ", " ".join(f"{k:5d}" for k in Kt)); print("ARI   ", " ".join(f"{a:5.2f}" for a in ari))
print("預測的臨界 τ（每類 25、50、400 張）", [round(float(critical(n, 2 * r)), 2) for n in (25, 50, 400)])
print("預測的臨界 τ（維度 r = 12、50、200）", [round(float(critical(50, 2 * d)), 2) for d in (12, 50, 200)])
# hide
M = np.array([F[z == k].mean(0) for k in range(K)]); D = sqdist(M, M)[np.triu_indices(K, 1)]
Km = [groups(gamma_sup(M, t, s, iters=T) / t, .05).max() + 1 for t in taus]
print("只拿類別平均來跑的群數", Km)
value(tc=tc, t25=critical(25, 24), t400=critical(400, 24), r50=critical(50, 100), r200=critical(50, 400), best=max(ari), tb=taus[int(np.argmax(ari))], kb=int(Kt[int(np.argmax(ari))]),
      within=float(np.median(sqdist(F[z == 0], F[z == 0])[np.triu_indices(m, 1)])), dmin=D.min(), dmed=float(np.median(D)), k1=int(Kt[0]), klast=int(Kt[-1]))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].semilogy(taus, Kt, "o-", color=BLUE, label="γ-SUP"); ax[0].semilogy(taus, Km, "^--", color=GREEN, lw=1.2, label="只拿 20 個類別平均來跑")
ax[0].axhline(K, color=GRAY, ls=":", lw=1); ax[0].text(3.5, K * 1.12, "真正的類別數 20", ha="right", fontsize=9, color=GRAY)
ax[0].axvline(tc, color=RED, ls="--", lw=1.3); ax[0].text(tc + .05, 420, "公式預測的\n臨界 τ", color=RED, fontsize=9)
ax[0].set_ylabel("群數"); ax[0].legend(fontsize=9, loc="upper right"); ax[0].set_title("群數")
ax[1].plot(taus, ari, "o-", color=ORANGE); ax[1].axvline(tc, color=RED, ls="--", lw=1.3); ax[1].set_title("和真實類別的一致程度（ARI）"); ax[1].set_ylim(-.03, 1.03)
for a in ax: a.set_xlabel("τ（以雜訊標準差為單位）")
save(fig, "phase")
