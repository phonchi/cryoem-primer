"""由漸近公式反推：要把子空間誤差壓到 5% 需要幾張影像。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

p = q = 64; p0 = q0 = 8; m0 = p0 * q0
def need(snr, target=0.05):
    """T = τI，τ/σ² = snr·pq/m0；誤差以上限 2·m0 為 1。回傳 MPCA、(2D)²PCA、PCA 的張數。"""
    tau = snr * p * q / m0
    side = lambda extra: 2 * p0 * (p - p0) * (tau + extra) / tau ** 2 + 2 * q0 * (q - q0) * (tau + extra) / tau ** 2
    pca = 2 * (p * q - m0) * m0 * (tau + 1) / tau ** 2
    return np.array([side(1), side(q / q0), pca]) / (2 * m0 * target)

# hide
snr = np.logspace(-2.3, 0, 60); N = np.array([need(s) for s in snr])
fig, ax = plt.subplots(figsize=(6.4, 3.5))
for k, (c, l) in enumerate(((BLUE, "MPCA"), (GREEN, "(2D)²PCA"), (ORANGE, "PCA"))): ax.loglog(snr, N[:, k], color=c, label=l)
ax.set_xlabel("訊噪比"); ax.set_ylabel("需要的影像張數"); ax.legend(fontsize=9); ax.grid(True, which="major"); save(fig, "plan")
print("訊噪比     MPCA  (2D)²PCA       PCA")
for s in (0.5, 0.1, 0.05, 0.01):
    a = need(s); print(f"{s:6.2f}{a[0]:9.0f}{a[1]:10.0f}{a[2]:10.0f}")
a, b = need(.1), need(.01); value(a0=a[0], a1=a[1], a2=a[2], b0=b[0], b1=b[1], b2=b[2], r=b[1] / b[0])
