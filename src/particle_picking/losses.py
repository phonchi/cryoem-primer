"""分割損失：難易樣本的梯度，以及 Dice 的最佳門檻。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

def dice(h, y):
    return 2 * np.sum(h * y) / (np.sum(h) + np.sum(y))

def d_dice(s, y):
    """軟 Dice 對每個像素機率 s 的導數。"""
    D, W = dice(s, y), np.sum(s) + np.sum(y)
    return (2 * y - D) / W

# hide
rng = np.random.default_rng(1); s = rng.uniform(.01, .99, 50); y = (rng.random(50) < .3) * 1.0; h = 1e-6
num = np.array([(dice(s + h * np.eye(50)[i], y) - dice(s - h * np.eye(50)[i], y)) / (2 * h) for i in range(50)]); print(f"Dice 導數與數值微分的最大差距：{np.abs(num - d_dice(s, y)).max():.1e}")
N = 400000; p = np.where(rng.random(N) < .12, rng.beta(4, 3, N), rng.beta(.5, 12, N)); y = rng.random(N) < p              # p 是校準過的像素機率
t = np.linspace(.02, .9, 177); D = np.array([dice(p >= c, y) for c in t]); A = np.array([np.mean((p >= c) == y) for c in t]); i = D.argmax(); at5 = D[np.argmin(abs(t - .5))]
print(f"粒子像素占 {y.mean():.1%}；Dice 最大 {D[i]:.3f}，門檻 {t[i]:.3f}，D*/2 = {D[i]/2:.3f}；門檻 0.5 的 Dice {at5:.3f}")
fig, ax = plt.subplots(1, 3, figsize=(11, 3.3)); q = np.linspace(.001, .999, 400); ez = 1 - q
for g, c in [(0, GRAY), (1, GREEN), (2, BLUE), (5, ORANGE)]: ax[0].plot(q, (1 - q) ** g * (1 - q) - g * (1 - q) ** g * q * np.log(q), color=c, label="交叉熵" if g == 0 else f"focal，γ = {g}")
ax[0].set_xlabel("正確類別的機率 $p_t$"); ax[0].set_title("對分數的梯度大小"); ax[0].legend(fontsize=8.5)
ax[1].plot(t, D, color=BLUE, label="Dice"); ax[1].plot(t, A, color=GRAY, label="像素正確率"); ax[1].axvline(D[i] / 2, color=ORANGE, ls="--", label="$D^*/2$"); ax[1].set_xlabel("機率門檻"); ax[1].set_title("最佳門檻不是 0.5"); ax[1].legend(fontsize=8.5); ax[1].set_ylim(0, 1.02)
r = np.geomspace(1e-3, .5, 60)                           # 前景比例；所有像素輸出同一個機率 0.1 時，單一前景像素的梯度比例
ce = r * .9 / (r * .9 + (1 - r) * .1); ds = lambda r, s=.1: (lambda D, : r * (2 - D) / (r * (2 - D) + (1 - r) * D))(2 * s * r / (s + r))
ax[2].semilogx(r, ce, color=GRAY, label="交叉熵"); ax[2].semilogx(r, ds(r), color=BLUE, label="Dice"); ax[2].set_xlabel("前景像素的比例"); ax[2].set_title("前景占全部梯度的比例"); ax[2].legend(fontsize=8.5); ax[2].set_ylim(0, 1)
save(fig, "losses"); value(D=D[i], t=t[i], d5=at5, fg=y.mean(), ce1=float(np.interp(.01, r, ce)), di1=float(np.interp(.01, r, ds(r))))
