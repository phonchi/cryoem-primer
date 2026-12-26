"""帶限制的座標精修：限制的權重怎麼選，過度擬合怎麼看。"""
import numpy as np
from scipy.optimize import minimize
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY

L, pix, B, n = 20, 2.0, 60.0, 45; s2 = B / (8 * np.pi ** 2); g = (np.arange(L) - L // 2) * pix
def rho(x, jac=False):
    e = np.exp(-(g[None, None] - x.T[:, :, None]) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2); V = np.einsum("ak,aj,ai->kji", e[2], e[1], e[0], optimize=True)
    return (V, e) if jac else V
pairs = np.array([(i, i + 1) for i in range(n - 1)] + [(i, i + 2) for i in range(n - 2)]); d0 = np.array([3.8] * (n - 1) + [5.6] * (n - 2)); sd = np.array([.03] * (n - 1) + [.10] * (n - 2))

def energy(v, V, sig, w):
    """E(x) = ||V − ρ(x)||² / (2σ²) + w Σ (d − d0)² / (2 s²)，連同梯度。"""
    x = v.reshape(-1, 3); P, e = rho(x, True); r = P - V; G = np.empty_like(x)
    for a in range(3):                                                      # ∂ρ/∂x_a = ρ · (r_a − x_a) / s²
        f = [e[0], e[1], e[2]]; f[a] = e[a] * (g[None] - x[:, a:a + 1]) / s2
        T_ = np.einsum("kja,aj->ka", r @ f[0].T, f[1]); G[:, a] = np.einsum("ka,ak->a", T_, f[2]) / sig ** 2
    i, j = pairs.T; u = x[i] - x[j]; d = np.linalg.norm(u, axis=1); t = (d - d0) / sd ** 2; F = (w * t / d)[:, None] * u
    np.add.at(G, i, F); np.add.at(G, j, -F)
    return np.sum(r ** 2) / (2 * sig ** 2) + w * np.sum((d - d0) ** 2 / sd ** 2) / 2, G.ravel()

# hide
def make(rng):
    while True:                                                            # 1–2 距離 3.8、1–3 距離 5.6 的緊密折線
        p = [np.zeros(3), np.array([3.8, 0, 0])]; tries = 0
        while len(p) < n and tries < 4000:
            tries += 1; u = (p[-1] - p[-2]) / 3.8; c = (5.6 ** 2 / (2 * 3.8 ** 2)) - 1; q = rng.normal(size=3); q -= q @ u * u; q /= np.linalg.norm(q); y = p[-1] + 3.8 * (c * u + np.sqrt(1 - c * c) * q)
            if np.linalg.norm(y - np.mean(p, 0)) < 12.5 and (len(p) < 3 or min(np.linalg.norm(y - np.array(p[:-2]), axis=1)) > 4.5): p.append(y)
            elif tries % 60 == 0: p = p[: max(2, len(p) - 10)]
        if len(p) == n: return np.array(p) - np.mean(p, 0)
ws = (0.0, .003, .01, .03, .1, .3, 1, 10, 100); T = 5; cc = lambda a, b: np.corrcoef(a.ravel(), b.ravel())[0, 1]; res = np.zeros((T, len(ws), 6)); keep = None
for t in range(T):
    rng = np.random.default_rng(20 + t); x0 = make(rng); S = rho(x0); sig = S.std() / np.sqrt(.12); V1, V2 = (S + rng.normal(scale=sig, size=S.shape) for _ in range(2)); st = x0 + rng.normal(scale=.7, size=x0.shape)
    for k, w in enumerate(ws):
        x = minimize(energy, st.ravel(), (V1, sig, w), jac=True, method="L-BFGS-B", options={"maxiter": 200}).x.reshape(-1, 3); P = rho(x); d = np.linalg.norm(x[1:] - x[:-1], axis=1)
        J = np.empty((L ** 3, 3 * n), np.float32); _, e = rho(x, True)
        for a in range(3):
            f = [e[0], e[1], e[2]]; f[a] = e[a] * (g[None] - x[:, a:a + 1]) / s2; J[:, a::3] = np.einsum("ak,aj,ai->kjia", f[2], f[1], f[0], optimize=True).reshape(-1, n)
        A = (J.T @ J).astype(float) / sig ** 2; K = np.zeros_like(A)
        for (i, j), s_ in zip(pairs, sd): u = (x[i] - x[j]); u = u / np.linalg.norm(u); z = np.zeros(3 * n); z[3*i:3*i+3] = u; z[3*j:3*j+3] = -u; K += w * np.outer(z, z) / s_ ** 2
        pe = np.trace(np.linalg.solve(A + K + 1e-9 * np.eye(3 * n), A)); gap = (np.sum((V2 - P) ** 2) - np.sum((V1 - P) ** 2)) / sig ** 2 - (np.sum((V2 - S) ** 2) - np.sum((V1 - S) ** 2)) / sig ** 2
        res[t, k] = (cc(P, V1), cc(P, V2), np.sqrt(np.mean(np.sum((x - x0) ** 2, 1))), np.sqrt(np.mean((d - 3.8) ** 2)), pe, gap)
m = res.mean(0); xs = np.arange(len(ws)); best = int(m[:, 1].argmax()); btrue = int(m[:, 2].argmin())
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4)); ax[0].plot(xs, m[:, 0], "o-", color=ORANGE, label="精修用的半圖"); ax[0].plot(xs, m[:, 1], "o-", color=BLUE, label="另一張半圖"); ax[0].set_title("模型與密度的相關"); ax[0].legend(fontsize=9)
ax[1].plot(xs, m[:, 2], "o-", color=GREEN, label="對真座標的 RMSD"); ax[1].plot(xs, m[:, 3], "o-", color=RED, label="鍵長偏差"); ax[1].set_title("座標誤差（Å）"); ax[1].legend(fontsize=9); ax[2].plot(xs, 2 * m[:, 4], "o-", color=GRAY, label=r"$2p_{\rm eff}$"); ax[2].errorbar(xs, m[:, 5], res[:, :, 5].std(0) / np.sqrt(T), fmt="o", color=ORANGE, label="實際的差距", capsize=2); ax[2].set_title("兩張半圖殘差平方和的差（除以 σ²）"); ax[2].legend(fontsize=9)
for a in ax: a.set_xticks(xs); a.set_xticklabels([f"{w:g}" for w in ws], fontsize=8.5); a.set_xlabel("限制的權重 $w$")
save(fig, "refine")
print("w      精修半圖  另一半  RMSD   鍵長偏差  2p_eff  差距"); [print(f"{w:<6g} {a[0]:.3f}    {a[1]:.3f}   {a[2]:.2f}   {a[3]:.3f}    {2*a[4]:5.0f}  {a[5]:5.0f}") for w, a in zip(ws, m)]
o = ws.index(1); value(a0=m[0, 0], b0=m[0, 1], r0=m[0, 2], k0=m[0, 3], a1=m[o, 0], b1=m[o, 1], r1=m[o, 2], k1=m[o, 3], r9=m[-1, 2], a9=m[-1, 0], best=ws[best], bt=ws[btrue], p0=2 * m[0, 4], g0=m[0, 5], p1=2 * m[o, 4], g1=m[o, 5], P=3 * n)
