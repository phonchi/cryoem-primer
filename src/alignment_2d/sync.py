"""角度同步化：九成的兩兩量測是亂的，還能不能找回所有角度？"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

def measure(theta, p, rng):
    """H_ij = exp(i(θ_i − θ_j))，每一對以機率 p 正確，否則是均勻亂數。"""
    n = len(theta); D = theta[:, None] - theta[None]
    bad = rng.random((n, n)) > p; D = np.where(bad, rng.uniform(0, 2 * np.pi, (n, n)), D)
    H = np.triu(np.exp(1j * D), 1); return H + H.conj().T

def spectral(H, iters=100):
    """最大特徵值的特徵向量（用平移過的冪次法），再把每個元素投影回單位圓。"""
    v = np.random.default_rng(0).normal(size=len(H)) + 0j; c = 2 * np.sqrt(len(H))
    for _ in range(iters): v = H @ v + c * v; v /= np.linalg.norm(v)
    return np.angle(v), np.real(v.conj() @ H @ v)

# hide
rng = np.random.default_rng(4); n = 400
corr = lambda a, b: abs(np.mean(np.exp(1j * (a - b))))
ps = np.array([.02, .035, .05, .065, .08, .1, .13, .17, .22, .3]); eig, star, lam = [], [], []
for p in ps:
    e, s, l = [], [], []
    for _ in range(8):
        th = rng.uniform(0, 2 * np.pi, n); H = measure(th, p, rng); a, ev = spectral(H)
        e.append(corr(a, th)); l.append(ev); s.append(corr(np.angle(H[:, 0]), th))
    eig.append(np.mean(e)); star.append(np.mean(s)); lam.append(np.mean(l))
pc = 1 / np.sqrt(n); q = np.linspace(pc, .3, 100); th_c = np.sqrt(1 - (1 - q ** 2) / (n * q ** 2) )
fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.4))
ax[0].plot(ps, eig, "o-", color=BLUE, label="特徵向量法"); ax[0].plot(ps, star, "s-", color=ORANGE, label="全部只和第 1 張比"); ax[0].axvline(pc, color=GRAY, ls=":"); ax[0].text(pc + .004, .93, r"$1/\sqrt{n}$", color=GRAY)
ax[0].set_xlabel("正確量測的比例 p"); ax[0].set_ylabel("和真實角度的相關"); ax[0].legend(fontsize=9)
H = measure(rng.uniform(0, 2 * np.pi, n), .13, rng); w = np.linalg.eigvalsh(H); ax[1].hist(w, 60, color=BLUE, alpha=.75); R = 2 * np.sqrt(n * (1 - .13 ** 2))
ax[1].axvline(R, color=GRAY, ls=":"); ax[1].annotate("訊號", (w[-1], 1), (w[-1] - 3, 7), arrowprops=dict(arrowstyle="->"), ha="center"); ax[1].set_xlabel("H 的特徵值"); ax[1].set_title("p = 0.13")
save(fig, "sync")
pr = n * .13 + (1 - .13 ** 2) / .13
print(f"n = {n}，門檻 1/√n = {pc:.3f}"); print("   p   特徵向量法  只和第 1 張比"); [print(f"{p:.3f}    {a:.2f}       {b:.2f}") for p, a, b in zip(ps, eig, star)]
print(f"p = 0.13：最大特徵值 {w[-1]:.1f}（預測 np + (1−p²)/p = {pr:.1f}），雜訊半徑 {R:.1f}")
value(e10=eig[5], s10=star[5], e2=eig[0], e5=eig[2], pc=pc, w=w[-1], pr=pr, R=R, e13=eig[6])
