"""重做 2SDR 論文的 H_MPCA 模擬，再把 c 往下調，看 SURE 何時選錯維度。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _sdr import mpca, df_grid, sure_grid, second_stage

rng = np.random.default_rng(20)
orth = lambda a, b: np.linalg.qr(rng.normal(size=(a, b)))[0]

def h_mpca(n, p, p0, kappa, c, s2):
    """X = A U Bᵀ + E，vec(U) = Gν + ε；κ 是 r 個大特徵值，c 是 ε 的變異數。回傳 X 與不含 ε 的影像。"""
    A, B, G = orth(p, p0), orth(p, p0), orth(p0 * p0, len(kappa))
    u = rng.normal(size=(n, len(kappa))) * np.sqrt(kappa - c) @ G.T
    e = np.sqrt(c) * rng.normal(size=u.shape)
    T = A @ u.reshape(n, p0, p0) @ B.T
    return T + A @ e.reshape(n, p0, p0) @ B.T + np.sqrt(s2) * rng.normal(size=T.shape), T

def errors(n, s2, p=50, p0=8, r=8):
    X, T = h_mpca(n, p, p0, 40.0 * (9 - np.arange(1, r + 1)), 1.001 * s2, s2); m = X.mean(0); X = X - m
    u, s, v = np.linalg.svd(X.reshape(n, -1), full_matrices=False)
    A, B, _, _ = mpca(X, p0, p0)
    return [np.mean((m + Z - T) ** 2) for Z in (((u[:, :r] * s[:r]) @ v[:r]).reshape(X.shape), A @ (A.T @ X @ B) @ B.T, second_stage(X, A, B, r)[2])]

T1 = {(n, s2): np.mean([errors(n, s2) for _ in range(4)], 0) for n in (1000, 100) for s2 in (1.1, 5.6)}

# 選維度：4×4 的包絡，SURE 在 8×8 內搜尋
cs = [0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5]; hit = {}
def pick(n, c):
    X, _ = h_mpca(n, 20, 4, np.array([8.0, 6.0]) + c, c, 1.0); X = X - X.mean(0)
    A, B, lam, xi = mpca(X, 8, 8); S = sure_grid(X, A, B, lam, xi, 1.0)
    return tuple(int(v) + 1 for v in np.unravel_index(S.argmin(), S.shape))
for n in (100, 400, 1200): hit[n] = [np.mean([pick(n, c) == (4, 4) for _ in range(20)]) for c in cs]

# hide
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4)); names = ["PCA", "MPCA", "2SDR"]
for k, col in enumerate((ORANGE, GREEN, BLUE)):
    v = [T1[a][k] for a in T1]; ax[0].bar(np.arange(4) + .26 * (k - 1), v, .25, color=col, label=names[k])
ax[0].set_yscale("log"); ax[0].set_xticks(range(4), [f"n={a}\nσ²={b}" for a, b in T1], fontsize=9); ax[0].set_ylabel("每像素均方誤差"); ax[0].legend(fontsize=9); ax[0].set_ylim(5e-3, 2)
for (n, h), col in zip(hit.items(), (GRAY, ORANGE, BLUE)): ax[1].plot(cs, h, "o-", ms=4, color=col, label=f"n = {n}")
ax[1].axvline(1, color=GRAY, ls=":"); ax[1].set_xscale("log"); ax[1].set_xticks([.02, .05, .1, .2, .5, 1], ["0.02", "0.05", "0.1", "0.2", "0.5", "1"]); ax[1].minorticks_off()
ax[1].set_xlabel(r"$c/\sigma^2$"); ax[1].set_ylabel("SURE 選對 (4,4) 的比例"); ax[1].legend(fontsize=9); save(fig, "table1")
print("   n   σ²     PCA    MPCA    2SDR")
for (n, s), v in T1.items(): print(f"{n:5d}{s:5.1f}" + "".join(f"{x:8.4f}" for x in v))
print("\nSURE 選對的比例（20 次）\nc/σ² " + "".join(f"{c:6.2f}" for c in cs))
for n, h in hit.items(): print(f"{n:5d}" + "".join(f"{x:6.2f}" for x in h))
a, b, c, d = (T1[k] for k in T1)
value(p1=a[0], m1=a[1], t1=a[2], p2=b[0], m2=b[1], t2=b[2], p3=c[0], m3=c[1], t3=c[2], p4=d[0], m4=d[1], t4=d[2])
