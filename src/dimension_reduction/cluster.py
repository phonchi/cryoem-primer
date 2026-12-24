"""降維到底幫分類多少忙？"""
import numpy as np
from itertools import permutations
from sklearn.cluster import KMeans
from _lab import plt, save, value, BLUE, ORANGE, GRAY
from _spa import project, random_rotations

rng = np.random.default_rng(10)
L, K, n = 48, 5, 1500; d = L * L
T = project(random_rotations(K, rng), L).reshape(K, d)
z = rng.integers(0, K, n)
def acc(lab):
    C = np.zeros((K, K));  np.add.at(C, (lab, z), 1)
    return max(C[list(p), range(K)].sum() for p in permutations(range(K))) / n
rs, snrs = [1, 2, 4, 8, 16, 32, 64, 128, 256], [0.15, 0.06]
fig, ax = plt.subplots(figsize=(6.8, 3.5))
for snr, c in zip(snrs, (BLUE, ORANGE)):
    out = []
    for _ in range(4):
        Y = T[z] + rng.normal(scale=np.sqrt(T.var() / snr), size=(n, d)); Y -= Y.mean(0)
        U, s, _ = np.linalg.svd(Y, full_matrices=False)
        km = lambda A: acc(KMeans(K, n_init=5, random_state=0).fit_predict(A))
        out.append([km(U[:, :r] * s[:r]) for r in rs] + [km(U * s)])   # U*s 與原像素的兩兩距離完全相同
    m = np.mean(out, 0)
    ax.semilogx(rs, m[:-1], "o-", color=c, label=f"SNR {snr}", base=2); ax.axhline(m[-1], color=c, ls=":")
    print(f"SNR {snr}：", " ".join(f"r={r}:{v:.2f}" for r, v in zip(rs, m)), f" 全部像素:{m[-1]:.2f}")
    value(**{f"best{snr}".replace(".", "_"): m[:-1].max(), f"all{snr}".replace(".", "_"): m[-1], f"r1{snr}".replace(".", "_"): m[0]})
ax.set_xlabel("保留的主成分個數 r"); ax.set_ylabel("分群正確率"); ax.set_xticks(rs, rs); ax.legend()
save(fig, "cluster")
