"""去模糊問題的最小平方與脊迴歸，並和 scikit-learn 對照。"""
import numpy as np
from sklearn.linear_model import Ridge
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(4); p = 60; t = np.arange(p)
A = np.exp(-(t[:, None] - t) ** 2 / (2 * 1.5 ** 2)); A /= A.sum(1, keepdims=True)       # 每個觀測是附近幾點的加權平均
b = np.exp(-(t - 20) ** 2 / 18) - .7 * np.exp(-(t - 38) ** 2 / 30); sigma = 0.05
U, s, Vt = np.linalg.svd(A); beta = Vt @ b                                              # 真值在奇異向量上的座標
def solve(y, lam): return Vt.T @ (s / (s ** 2 + lam) * (U.T @ y))
lams = np.geomspace(1e-8, 1e1, 80)
bias2 = np.array([np.sum((l * beta / (s ** 2 + l)) ** 2) for l in lams]); var = np.array([sigma ** 2 * np.sum((s / (s ** 2 + l)) ** 2) for l in lams])
best = lams[(bias2 + var).argmin()]; Y = A @ b + sigma * rng.normal(size=(500, p)); sim = np.mean([np.sum((solve(y, best) - b) ** 2) for y in Y])
print(f"條件數 {s[0] / s[-1]:.1e}；最小平方的期望誤差 {sigma ** 2 * np.sum(1 / s ** 2):.1e}"); print(f"最佳 λ = {best:.1e}：理論誤差 {(bias2 + var).min():.3f}，500 次模擬 {sim:.3f}")
print(f"與 sklearn.linear_model.Ridge 的最大差 {np.abs(Ridge(alpha=best, fit_intercept=False, solver='svd').fit(A, Y[0]).coef_ - solve(Y[0], best)).max():.1e}")
# hide
value(cond=s[0] / s[-1], ls=sigma ** 2 * np.sum(1 / s ** 2), lam=best, mse=(bias2 + var).min(), sim=sim, b0=np.sum(b ** 2))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3)); ax[0].loglog(lams, bias2, color=ORANGE, label="偏差平方"); ax[0].loglog(lams, var, color=BLUE, label="變異數"); ax[0].loglog(lams, bias2 + var, color="k", label="總和"); ax[0].axvline(best, color=GRAY, ls=":"); ax[0].set_ylim(1e-4, 1e4); ax[0].set_xlabel("λ"); ax[0].legend(fontsize=9)
ax[1].plot(t, solve(Y[0], 2e-3), color=GRAY, lw=1.2, label="λ 太小（0.002）"); ax[1].plot(t, solve(Y[0], best), color=BLUE, label="最佳 λ"); ax[1].plot(t, solve(Y[0], 3), color=ORANGE, label="λ 太大（3）"); ax[1].plot(t, b, "k--", lw=1.3, label="真值"); ax[1].set_ylim(-2.4, 2.9); ax[1].legend(fontsize=9, ncol=2, loc="upper right"); ax[1].set_xlabel("位置"); save(fig, "ridge")
# show
