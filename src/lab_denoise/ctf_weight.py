"""每張影像的 CTF 不同時，逐張 Wiener 再平均的效率。"""
import numpy as np
from _spa import ctf
from _lab import plt, save, value, BLUE, ORANGE, GRAY

def efficiency(w, H):
    """Σ w_i Y_i 的訊雜比，相對於最佳權重 w_i ∝ H_i 的比例（Cauchy–Schwarz，最大為 1）。"""
    return np.sum(w * H, 0) ** 2 / (np.sum(w ** 2, 0) * np.sum(H ** 2, 0))

# hide
L, n = 128, 400; rng = np.random.default_rng(0); H = np.stack([ctf(L, d, pixel=1.5)[0, 1: L // 2] for d in rng.uniform(1, 2.5, n)])
env = np.sqrt(np.mean(H ** 2, 0)); band = env > .3; rho = np.logspace(-3, 3, 40)
e = np.array([efficiency(H * r / (H ** 2 * r + 1), H)[band].mean() for r in rho])
y = np.array([(np.mean(H ** 2 * r / (H ** 2 * r + 1), 0))[band].mean() for r in rho])
fig, ax = plt.subplots(figsize=(6.4, 3.3)); ax.semilogx(rho, e, color=BLUE, label="訊雜比效率"); ax.semilogx(rho, y, "--", color=ORANGE, label="平均後剩下的振幅")
ax.set_xlabel("單張影像在該頻率的訊雜比 $S/\\sigma^2$（未乘 CTF）"); ax.set_ylim(0, 1.05); ax.legend(fontsize=9); save(fig, "ctf_weight")
g = lambda r: float(np.interp(np.log(r), np.log(rho), e)); a = lambda r: float(np.interp(np.log(r), np.log(rho), y))
print("S/σ²     效率   剩下的振幅"); [print(f"{r:6g} {g(r):7.3f} {a(r):8.3f}") for r in (.01, .1, 1, 10, 100)]
value(e001=g(.01), a001=a(.01), e01=g(.1), a01=a(.1), e10=g(10), a10=a(10), e100=g(100))
