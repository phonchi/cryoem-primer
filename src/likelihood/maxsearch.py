"""搜尋很多位置與角度時，雜訊的最大值有多高。"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _tools import freq, view

rng = np.random.default_rng(5)
M, n_ang, n_rep = 96, 60, 500
ang = 2 * np.pi * np.arange(n_ang) / n_ang
bank = view(M, ang); bank /= np.sqrt((bank ** 2).sum((1, 2), keepdims=True))      # 單位範數的旋轉模板
Fb = np.conj(np.fft.fft2(bank))
m1, m2 = [], []
for _ in range(n_rep):
    Z = np.real(np.fft.ifft2(Fb * np.fft.fft2(rng.normal(size=(M, M)))))           # 每個位置、每個角度的統計量
    m1.append(Z[0].max()); m2.append(Z.max())
m1, m2 = np.sort(m1), np.sort(m2)

# 平滑高斯場的預測：Λ 是統計量對 (x, y, 角度) 的梯度共變異數
h = 1e-3; s0 = bank[0]
kx, ky = freq(M); F = np.fft.fft2(s0)
D = [np.real(np.fft.ifft2(F * 2j * np.pi * k)) for k in (kx, ky)]
sp, sm = view(M, [h, -h]); nrm = np.linalg.norm(view(M)[0]); D.append((sp - sm) / (2 * h) / nrm)
Lam = np.array([[np.sum(a * b) for b in D] for a in D])
ec2 = lambda u: M ** 2 * np.sqrt(np.linalg.det(Lam[:2, :2])) * (2 * np.pi) ** -1.5 * u * np.exp(-u * u / 2)
ec3 = lambda u: M ** 2 * 2 * np.pi * np.sqrt(np.linalg.det(Lam)) * (2 * np.pi) ** -2 * (u * u - 1) * np.exp(-u * u / 2)
# hide
N1, N2 = M ** 2, M ** 2 * n_ang
bon = lambda N: norm.isf(0.05 / N)
t2, t3 = brentq(lambda u: ec2(u) - .05, 2, 9), brentq(lambda u: ec3(u) - .05, 2, 9)
print(f"5% 門檻，只搜位置：模擬 {np.quantile(m1, .95):.2f}，平滑場 {t2:.2f}，Bonferroni {bon(N1):.2f}")
print(f"5% 門檻，位置加角度：模擬 {np.quantile(m2, .95):.2f}，平滑場 {t3:.2f}，Bonferroni {bon(N2):.2f}")
neff = lambda t: 0.05 / norm.sf(t)
print(f"平均最大值 {m1.mean():.2f} 與 {m2.mean():.2f}；有效檢定個數約 {neff(np.quantile(m1, .95)):.0f}（共 {N1}）與 {neff(np.quantile(m2, .95)):.0f}（共 {N2}）")
value(q1=np.quantile(m1, .95), q2=np.quantile(m2, .95), t2=t2, t3=t3, b1=bon(N1), b2=bon(N2), n1=neff(np.quantile(m1, .95)), n2=neff(np.quantile(m2, .95)), N1=N1, N2=N2, e1=m1.mean(), e2=m2.mean())
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2)); u = np.linspace(2.5, 6.2, 200); lz = np.random.default_rng(0).normal(size=100)
surv = lambda m: np.array([(m > x).mean() for x in u])
for m, ec, N, c, nm in ((m1, ec2, N1, BLUE, "只搜位置"), (m2, ec3, N2, ORANGE, "位置＋60 個角度")):
    ax[0].plot(u, surv(m), color=c, label=nm); ax[0].plot(u, np.minimum(ec(u), 1), "--", color=c, lw=1.3); ax[0].plot(u, np.minimum(N * norm.sf(u), 1), ":", color=c, lw=1.3)
ax[0].set_xlabel("門檻 u"); ax[0].set_ylabel("雜訊最大值超過 u 的機率"); ax[0].legend(fontsize=9); ax[0].set_title("實線：模擬　虛線：平滑場　點線：Bonferroni", fontsize=10); ax[1].set_title("5% 整體錯誤率下的檢定力", fontsize=10)
rho = np.linspace(0, 9, 200)
for t, c, nm in ((norm.isf(.05), GRAY, "只檢定一次"), (t2, BLUE, "搜位置"), (t3, ORANGE, "搜位置與角度")): ax[1].plot(rho, norm.cdf(rho - t), color=c, label=nm)
ax[1].set_xlabel("訊號強度 ρ"); ax[1].set_ylabel("檢定力"); ax[1].legend(fontsize=9)
save(fig, "maxsearch")
# show
