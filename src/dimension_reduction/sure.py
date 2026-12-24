"""用 SURE 選秩：公式、數值微分與真實風險三方對照。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

def svd_df(s, m, n, r):
    """截斷 SVD 的散度；s 是全部奇異值。"""
    top, rest = s[:r] ** 2, s[r:] ** 2
    return abs(m - n) * r + r ** 2 + 2 * np.sum(top[:, None] / (top[:, None] - rest[None, :]))

# hide
rng = np.random.default_rng(5)
m, n, r0, sig = 200, 60, 4, 1.0
U = np.linalg.qr(rng.normal(size=(m, r0)))[0]; V = np.linalg.qr(rng.normal(size=(n, r0)))[0]
S = U * np.array([60, 45, 34, 26.0]) @ V.T
ks = np.arange(0, 11)
def low(Y, k):
    u, s, vt = np.linalg.svd(Y, full_matrices=False); return (u[:, :k] * s[:k]) @ vt[:k]
Rk, Sk, Nk, Fk = [], [], [], []
for _ in range(60):
    Y = S + rng.normal(scale=sig, size=S.shape); s = np.linalg.svd(Y, compute_uv=False)
    rss = np.array([np.sum(s[k:] ** 2) for k in ks]); df = np.array([svd_df(s, m, n, k) for k in ks])
    Fk.append(rss); Rk.append([np.sum((low(Y, k) - S) ** 2) for k in ks])
    Sk.append(rss + 2 * sig ** 2 * df - m * n * sig ** 2)
    Nk.append(rss + 2 * sig ** 2 * ks * (m + n - ks) - m * n * sig ** 2)
Rk, Sk, Nk, Fk = map(np.array, (Rk, Sk, Nk, Fk))
eps, k = 1e-5, 4                              # 有限差分核對散度
D = rng.choice([-1.0, 1.0], size=(400, m, n))
num = np.array([np.sum(d * (low(Y + eps * d, k) - low(Y - eps * d, k))) / (2 * eps) for d in D])
print(f"秩 4 的散度：公式 {svd_df(s, m, n, 4):.1f}，數值微分 {num.mean():.1f} ± {num.std()/20:.1f}，參數計數 {4*(m+n-4)}")
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(ks, Fk.mean(0), color=GRAY, label="訓練殘差"); ax.plot(ks, Rk.mean(0), "o-", color=GREEN, label="真實損失")
ax.plot(ks, Sk.mean(0), "s--", color=BLUE, label="SURE"); ax.plot(ks, Nk.mean(0), ":", color=ORANGE, label="改用參數計數當自由度")
ax.set_ylim(0, 13000); ax.set_xlabel("秩"); ax.set_ylabel("平方誤差總和"); ax.legend(fontsize=9)
save(fig, "sure")
pick = lambda M: np.mean(np.argmin(M, 1) == r0)
print("平均真實損失：", np.round(Rk.mean(0)[:8])); print("平均 SURE　　：", np.round(Sk.mean(0)[:8]))
print(f"選到秩 4 的比例：SURE {pick(Sk):.2f}")
value(df=svd_df(s, m, n, 4), num=num.mean(), cnt=4 * (m + n - 4), pick=100 * pick(Sk), r4=Rk.mean(0)[4], s4=Sk.mean(0)[4],
      r7=Rk.mean(0)[7], s7=Sk.mean(0)[7], sd=(Sk - Rk)[:, 4].std())
