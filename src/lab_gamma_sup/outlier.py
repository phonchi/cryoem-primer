"""兩成影像沒對齊：γ-SUP 與 k-means 怎麼處理"""
import numpy as np
from sklearn.cluster import KMeans
from _lab import plt, save, show, value
from _gsup import gamma_sup, groups
from _views import views, mpca_scores

rng = np.random.default_rng(1)
K, m, r = 20, 50, 12; n = K * m
bad = np.zeros(n, bool); bad[rng.choice(n, n // 5, replace=False)] = True
turn = np.where(bad, np.deg2rad(7.2) * rng.integers(1, 7, n), 0)       # 轉 7.2 到 43.2 度，和論文相同
Y, clean, z, sig = views(K, [m] * K, snr=0.2, L=32, seed=0, turn=turn)
F = (mpca_scores(Y, 8, r) / sig).astype(np.float32)
truth = np.where(bad, K + np.arange(n), z)                             # 每張沒對齊的影像自成一類

def impurity(truth, lab):
    """論文的兩個指標：輸出群混了別類的張數，以及真類別被拆散的張數。"""
    C = np.zeros((truth.max() + 1, lab.max() + 1), int); np.add.at(C, (truth, lab), 1)
    return n - C.max(0).sum(), n - C.max(1).sum()

def by_size(run, taus, least=10):
    """不看答案選 τ：讓張數不少於 least 的群最多。"""
    labs = [run(t) for t in taus]; good = [(np.bincount(l) >= least).sum() for l in labs]
    return labs[int(np.argmax(good))], taus[int(np.argmax(good))]

taus = np.array([1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.2, 2.5])
lab, tau = by_size(lambda t: groups(gamma_sup(F, t, iters=30) / t, 0.05), taus)
# hide
ref = np.array([clean[(z == k) & ~bad][0] for k in range(K)])
def report(name, key, lab):
    a, b = impurity(truth, lab); c = np.bincount(lab); big = np.flatnonzero(c >= 10)
    inbig = np.isin(lab, big); caught = (~inbig[bad]).mean(); lost = (~inbig[~bad]).mean()
    err = []
    for k in range(K):                                                # 每個真類別找張數最多的輸出群，量類別平均中的訊號誤差
        g = np.bincount(lab[(z == k) & ~bad]).argmax(); err.append(((clean[lab == g].mean(0) - ref[k]) ** 2).sum() / (ref[k] ** 2).sum())
    print(f"{name:<22}{len(c):5d}{len(big):8d}{a:8d}{b:8d}{caught:10.2f}{lost:10.2f}{np.mean(err):10.3f}")
    value(**{key + "K": len(c), key + "big": len(big), key + "imp": int(a), key + "cimp": int(b), key + "out": caught, key + "lost": lost, key + "err": float(np.mean(err))})
print(f"γ-SUP 選到 τ = {tau}；{bad.sum()} 張沒對齊\n方法                    群數  ≥10張   混雜    拆散   離群排除  誤排正常影像  平均影像偏差"); value(tau=float(tau), nbad=int(bad.sum()))
report("γ-SUP", "s", lab)
kms = {}
for k in (20, 40, 120):
    kms[k] = KMeans(k, n_init=10, random_state=0).fit_predict(F); report(f"k-means K={k}", f"k{k}", kms[k])
c = np.bincount(lab); top = np.argsort(-c)[:8]; fig, ax = plt.subplots(2, 8, figsize=(10.5, 3.0))
for j, g in enumerate(top):
    k = np.bincount(z[lab == g]).argmax(); kk = kms[20]; h = np.bincount(kk[(z == k) & ~bad]).argmax()
    show(ax[0, j], Y[lab == g].mean(0), f"{c[g]} 張"); show(ax[1, j], Y[kk == h].mean(0), f"{(kk == h).sum()} 張")
ax[0, 0].set_ylabel("γ-SUP"); ax[1, 0].set_ylabel("k-means")
save(fig, "outlier")
