"""purity、加權 F1 與排序相關：同一組潛變數估計，換指標就換結論。"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, f1_score
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY, RED

def purity(cluster, truth):
    """每一群取最多的那個真類別，算答對比例。"""
    C = np.zeros((cluster.max() + 1, truth.max() + 1)); np.add.at(C, (cluster, truth), 1)
    return C.max(1).sum() / len(truth)

# hide
rng = np.random.default_rng(6); n = 4000; fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
t = rng.integers(4, size=n); z = np.eye(4)[t] * 2.2 + rng.normal(size=(n, 4)); Ks = [2, 4, 8, 16, 32, 64, 128, 256, 512]; P, Q, A = [], [], []
for K in Ks:
    l = KMeans(K, n_init=1, random_state=0).fit_predict(z); P.append(purity(l, t)); Q.append(purity(rng.permutation(l), t)); A.append(adjusted_rand_score(t, l))
for y, c, s in ((P, BLUE, "purity"), (Q, GRAY, "purity，標籤隨機打亂"), (A, ORANGE, "調整蘭德指數")): ax[0].semilogx(Ks, y, "o-", color=c, label=s)
ax[0].set_xticks(Ks[::2], Ks[::2]); ax[0].minorticks_off(); ax[0].set_xlabel("分成幾群（真正是 4 類）"); ax[0].legend(fontsize=9); ax[0].set_ylim(-.02, 1)
Ms = np.array([4, 8, 16, 32, 64]); s = .015; u = rng.random(n); e = u + s * rng.normal(size=n); F, T = [], []
for M in Ms:
    a, b = np.minimum((u * M).astype(int), M - 1), np.clip(np.floor(e * M), 0, M - 1).astype(int); F.append(f1_score(a, b, average="weighted")); T.append(1 - s * (M - 1) * np.sqrt(2 / np.pi))
rho = np.corrcoef(np.argsort(np.argsort(u)), np.argsort(np.argsort(e)))[0, 1]
ax[1].semilogx(Ms, F, "o-", color=BLUE, label="加權 F1"); ax[1].plot(Ms, np.maximum(T, 0), "--", color=RED, label="公式（雜訊遠小於類別寬度）"); ax[1].axhline(rho, color=GREEN, label="排序相關")
ax[1].set_xticks(Ms, Ms); ax[1].minorticks_off(); ax[1].set_xlabel("連續構形切成幾類"); ax[1].legend(fontsize=9, loc="lower left"); ax[1].set_ylim(0, 1.05); save(fig, "metrics")
print("群數     ", *[f"{k:6d}" for k in Ks]); print("purity   ", *[f"{v:6.2f}" for v in P]); print("隨機標籤 ", *[f"{v:6.2f}" for v in Q]); print("ARI      ", *[f"{v:6.2f}" for v in A])
print("類別數   ", *[f"{k:6d}" for k in Ms]); print("加權 F1  ", *[f"{v:6.2f}" for v in F]); print("公式     ", *[f"{v:6.2f}" for v in T]); print(f"排序相關 {rho:.4f}")
value(p4=P[1], p512=P[-1], q4=Q[1], q512=Q[-1], a4=A[1], a512=A[-1], f4=F[0], f16=F[2], f64=F[-1], rho=rho)
