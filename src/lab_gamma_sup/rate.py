"""收斂速度：資料跟著動，差距是三次方縮小"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GRAY
from _gsup import sqdist

rng = np.random.default_rng(3)
x = rng.normal(size=(3000, 1)); h2 = 0.5            # 高斯權重 exp(-d²/τ²)，τ=1，h²=τ²/2
sd, path = [x.std()], [x.mean() + 1.0]
y, mu = x.copy(), np.array([[x.mean() + 1.0]])
for t in range(200):
    if t < 6:
        W = np.exp(-sqdist(y, y)); y = W @ y / W.sum(1, keepdims=True); sd.append(y.std())
    w = np.exp(-sqdist(mu, x)); mu = w @ x / w.sum(1, keepdims=True); path.append(mu[0, 0])
m = np.abs(np.array(path[:13]) - path[-1]); m /= m[0]            # 離最後停下位置的距離
th = [sd[0]]
for _ in range(6): th.append(th[-1] ** 3 / (th[-1] ** 2 + h2))
lin = (1 / (1 + h2)) ** np.arange(13)
print("輪數  資料跟著動：模擬的標準差   公式 | 資料固定：離終點的距離   公式")
for t in range(7): print(f"{t:3d}   {sd[t]:18.2e} {th[t]:12.2e} | {m[t]:18.2e} {lin[t]:12.2e}")
# hide
value(s3=sd[3], s4=sd[4], s5=sd[5], t4=th[4], m5=m[5], rate=1 / (1 + h2))
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.semilogy(range(6), sd[:6], "o", color=BLUE, label="資料跟著動（模擬）"); ax.semilogy(range(6), th[:6], "-", color=BLUE, lw=1, label="公式")
ax.semilogy(range(13), m, "s", color=ORANGE, label="資料固定（模擬）"); ax.semilogy(range(13), lin, "-", color=ORANGE, lw=1, label="公式")
ax.set_ylim(1e-10, 3); ax.set_xlabel("輪數"); ax.set_ylabel("離群中心的距離"); ax.legend(fontsize=9); save(fig, "rate")
