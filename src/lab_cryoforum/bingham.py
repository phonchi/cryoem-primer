"""從 Bingham 分布抽四元數，核對角度散布與特徵值間距的關係。"""
import numpy as np
from scipy.optimize import brentq
from _lab import plt, save, value, BLUE, ORANGE, RED, GRAY

def sample_bingham(A, n, rng):
    """密度 ∝ exp(−qᵀAq)；用角中心高斯分布當提議分布的拒絕抽樣。"""
    lam, U = np.linalg.eigh(A); lam = lam - lam[0]
    b = brentq(lambda b: (1 / (b + 2 * lam)).sum() - 1, 1e-9, 4 + 1e-6)
    om = 1 + 2 * lam / b
    logM = -(4 - b) / 2 + 2 * np.log(4 / b)
    out = []
    while sum(map(len, out)) < n:
        x = rng.normal(size=(2 * n, 4)) / np.sqrt(om); x /= np.linalg.norm(x, axis=1, keepdims=True)
        logr = -(x ** 2 @ lam) + 2 * np.log((x ** 2) @ om) - logM
        out.append(x[np.log(rng.random(len(x))) < logr])
    return (np.concatenate(out)[:n]) @ U.T

rng = np.random.default_rng(0)
U = np.linalg.qr(rng.normal(size=(4, 4)))[0]
gaps = np.array([1, 3, 10, 30, 100, 300, 1000.])
rms, th = [], []
for g in gaps:
    lam = np.array([0, g, 2 * g, 4 * g])
    q = sample_bingham(U @ np.diag(lam) @ U.T, 20000, rng)
    a = 2 * np.arccos(np.clip(np.abs(q @ U[:, 0]), 0, 1))       # 與眾數的夾角
    rms.append(np.rad2deg(np.sqrt((a ** 2).mean()))); th.append(np.rad2deg(np.sqrt((2 / lam[1:]).sum())))
# hide
u = 2 * np.arccos(np.abs(sample_bingham(np.eye(4), 20000, rng)[:, 0])); unif = np.rad2deg(np.sqrt((u ** 2).mean()))
fig, ax = plt.subplots(figsize=(5.8, 3.6))
ax.loglog(gaps, th, color=GRAY, ls="--", label=r"小角度近似 $\sqrt{\sum 2/\lambda_i}$"); ax.loglog(gaps, rms, "o", color=BLUE, label="抽樣")
ax.axhline(unif, color=RED, lw=1.2, ls=":"); ax.text(60, unif * 1.08, "均勻分布", color=RED); ax.set_yticks([3, 10, 30, 100], ["3", "10", "30", "100"]); ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
ax.set_xlabel("第一個間距 $\\lambda_2-\\lambda_1$"); ax.set_ylabel("角度的均方根（度）"); ax.legend(fontsize=9); save(fig, "bingham")
print("間距     抽樣    近似（度）")
for g, r, t in zip(gaps, rms, th): print(f"{g:6.0f} {r:8.2f} {t:8.2f}")
print(f"均勻分布 {unif:.2f} 度")
value(r10=rms[2], t10=th[2], r100=rms[4], t100=th[4], r1=rms[0], t1=th[0], u=unif)
