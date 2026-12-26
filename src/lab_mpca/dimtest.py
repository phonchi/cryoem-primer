"""解釋變異的檢定：第一類錯誤與檢定力。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _mpca import mpca

def rho_test(X, k, l, normal=False):
    """回傳解釋變異比例與標準誤。X 已中心化。"""
    n = len(X); A, B = mpca(X, k, l, tol=1e-6); U = A.T @ X @ B
    u, t = np.sum(U ** 2, (1, 2)), np.sum(X ** 2, (1, 2))
    rho, tot = u.mean() / t.mean(), t.mean()
    if not normal:
        return rho, np.std(u - rho * t) / tot / np.sqrt(n)             # 不假設常態
    G, H = X.reshape(n, -1) @ X.reshape(n, -1).T / n, U.reshape(n, -1) @ U.reshape(n, -1).T / n
    v = 2 * (np.sum(H * H) - 2 * rho * np.sum(H * G) + rho ** 2 * np.sum(G * G)) / tot ** 2
    return rho, np.sqrt(v / n)                                         # 常態公式

# hide
rng = np.random.default_rng(21)
p = q = 16; p0 = q0 = 4; s2 = 0.3; k = 3
A0 = np.linalg.qr(rng.normal(size=(p, p0)))[0]; B0 = np.linalg.qr(rng.normal(size=(q, q0)))[0]
Q = np.linalg.qr(rng.normal(size=(16, 16)))[0]; T = Q @ np.diag(12 * 0.75 ** np.arange(16)) @ Q.T; half = np.linalg.cholesky(T)
def sample(n):
    U = (rng.normal(size=(n, 16)) @ half.T).reshape(n, q0, p0).transpose(0, 2, 1)
    X = A0 @ U @ B0.T + rng.normal(scale=np.sqrt(s2), size=(n, p, q)); return X - X.mean(0)
Sig = np.kron(B0, A0) @ T @ np.kron(B0, A0).T + s2 * np.eye(256)       # 母體解：把 Σ^{1/2} 的 256 行當成影像
w, V = np.linalg.eigh(Sig); roots = (V * np.sqrt(w)).T.reshape(256, q, p).transpose(0, 2, 1)
A, B = mpca(roots, k, k); true = np.sum((A.T @ roots @ B) ** 2) / np.trace(Sig)
ns = [50, 100, 200, 400, 800]; reps = 500; rate = np.zeros((len(ns), 2)); bias = []; store = {}
for i, n in enumerate(ns):
    E = []
    for _ in range(reps if n < 800 else 300):
        X = sample(n); r, se = rho_test(X, k, k); se2 = rho_test(X, k, k, True)[1]; E.append((r, se, se2))
    E = np.array(E); store[n] = E; bias.append(E[:, 0].mean() - true)
    rate[i] = [np.mean(E[:, 0] > true + 1.645 * E[:, j]) for j in (1, 2)]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
ax[0].semilogx(ns, rate[:, 0], "o-", color=BLUE, label="不假設常態"); ax[0].semilogx(ns, rate[:, 1], "s--", color=ORANGE, label="常態公式")
ax[0].axhline(.05, color=GRAY, ls=":"); ax[0].set_ylim(0, max(.3, rate.max() * 1.1)); ax[0].set_xticks(ns, ns); ax[0].minorticks_off()
ax[0].set_xlabel("影像張數 n"); ax[0].set_ylabel(r"$\rho=\rho_0$ 時的拒絕率"); ax[0].set_title("第一類錯誤（名目 0.05）"); ax[0].legend(fontsize=9)
gap = np.linspace(0, .06, 25)
for n, c in zip((100, 200, 400, 800), (GRAY, GREEN, ORANGE, BLUE)):
    E = store[n]; ax[1].plot(gap, [np.mean(E[:, 0] > true - g + 1.645 * E[:, 1]) for g in gap], color=c, label=f"n = {n}")
ax[1].set_xlabel(r"$\rho-\rho_0$"); ax[1].set_ylabel("拒絕率"); ax[1].set_title("檢定力"); ax[1].legend(fontsize=9)
save(fig, "dimtest")
print(f"母體的 ρ(3,3) = {true:.4f}"); print("    n   ρ̂ 的偏差   標準誤    第一類錯誤（一般 / 常態）")
for n, b, r in zip(ns, bias, rate): print(f"{n:5d}{b:10.4f}{store[n][:,1].mean():10.4f}{r[0]:12.3f} / {r[1]:.3f}")
pw = lambda n, g: np.mean(store[n][:, 0] > true - g + 1.645 * store[n][:, 1])
value(true=true, e50=rate[0, 0], e200=rate[2, 0], e800=rate[-1, 0], g50=rate[0, 1], g800=rate[-1, 1], b50=bias[0], se50=store[50][:, 1].mean(), b800=bias[-1], se800=store[800][:, 1].mean(),
      pw100=pw(100, .03), pw400=pw(400, .03),
      sr=store[800][:, 1].mean() * np.sqrt(800), plan=((1.645 + 1.282) * store[800][:, 1].mean() * np.sqrt(800) / .03) ** 2, pw200=pw(200, .03))
