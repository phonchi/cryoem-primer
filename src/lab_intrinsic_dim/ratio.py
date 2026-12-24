"""核對距離比的分布、夾角分布，以及兩種 KL 的封閉式。"""
import numpy as np
from math import comb
from scipy.integrate import quad
from scipy.special import digamma as Psi, beta as Beta, ive, gammaln
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY
from _est import neighbors, angles

rng = np.random.default_rng(0)
d, k, n = 5, 10, 20000
X = rng.random((n, d))
r, _ = neighbors(X, k + 1)
core = np.all((X > .2) & (X < .8), 1)                        # 只看遠離邊界的點
mu, rho = (r[:, 1] / r[:, 0])[core], (r[:, 0] / r[:, -1])[core]

def pdf(mu, d, a, b):
    """μ = r_b / r_a 的密度。"""
    return d * (mu ** d - 1) ** (b - a - 1) / (mu ** (d * (b - 1) + 1) * Beta(b - a, a))

def kl_ratio(d1, d2, a, b):
    """兩個維度的距離比分布之間的 KL 散度。"""
    g = d2 / d1
    I = sum((-1) ** j * comb(b - a - 1, j) / (a + j) * (Psi(1) - Psi((a + j) / g)) for j in range(b - a)) / Beta(b - a, a)
    return np.log(d1 / d2) + (b - 1) * (g - 1) * (Psi(b) - Psi(a)) + (b - a - 1) * (Psi(b - a) - Psi(a) - I)

def kl_vm(n1, t1, n2, t2):
    """von Mises 的 KL，用縮放過的 Bessel 函數避免溢位。"""
    A = ive(1, t1) / ive(0, t1)
    logI = lambda t: np.log(ive(0, t)) + t
    return logI(t2) - logI(t1) + A * (t1 - t2 * np.cos(n2 - n1))

rows = []
for a, b in ((1, 2), (5, 10), (1, 11)):
    num = quad(lambda x: pdf(x, 8, a, b) * np.log(pdf(x, 8, a, b) / pdf(x, 12, a, b)), 1 + 1e-12, 30, points=[1.05, 1.5, 3], limit=400)[0]
    rows.append((f"r{b}/r{a}", kl_ratio(8, 12, a, b), num))
f = lambda t, nu, tau: np.exp(tau * (np.cos(t - nu) - 1)) / (2 * np.pi * ive(0, tau))
num = quad(lambda t: f(t, 1.4, 9) * np.log(f(t, 1.4, 9) / f(t, 1.2, 14)), -np.pi, np.pi, limit=400)[0]
rows.append(("von Mises", kl_vm(1.4, 9, 1.2, 14), num))
# hide
fig, ax = plt.subplots(1, 3, figsize=(11.4, 3.4))
m = np.linspace(1.0005, 3, 400); ax[0].hist(mu, 120, range=(1, 3), density=True, color="#cfdaf2"); ax[0].plot(m, pdf(m, d, 1, 2), color=BLUE); ax[0].set_xlabel("$r_2/r_1$"); ax[0].set_title("相鄰兩個距離的比")
s = np.linspace(0, 1, 300); ax[1].hist(rho, 60, range=(0, 1), density=True, color="#cfdaf2"); ax[1].plot(s, k * d * s ** (d - 1) * (1 - s ** d) ** (k - 1), color=BLUE); ax[1].set_xlabel("$r_1/r_{11}$"); ax[1].set_title("MiND 用的比")
for q, c in ((3, RED), (10, ORANGE), (40, GREEN)):
    th = np.linspace(0, np.pi, 400); w = np.exp(gammaln(q / 2) - gammaln((q - 1) / 2)) / np.sqrt(np.pi) * np.sin(th) ** (q - 2)
    ax[2].plot(np.rad2deg(th), w, color=c, label=f"維度 {q}")
ax[2].set_xticks([0, 60, 90, 120, 180]); ax[2].set_xlabel("夾角（度）"); ax[2].set_title("均勻方向的夾角密度"); ax[2].legend(fontsize=9)
save(fig, "ratio")
print("KL 散度       封閉式      數值積分")
for a, b, c in rows: print(f"{a:<10s}{b:12.8f}{c:12.8f}")
dm = 1 / np.log(mu).mean(); print(f"\n內部點 {core.sum()} 個，TWO-NN 估計 {dm:.3f}（真值 5）；ρ⁵ 的平均 {np.mean(rho**5):.4f}，Beta(1,10) 的平均 {1/11:.4f}")
value(dm=dm, maxerr=max(abs(b - c) for _, b, c in rows))
