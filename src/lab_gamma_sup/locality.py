"""γ-loss 的局部性：一個分量一個谷"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(2)
means, props, n = [0, 6, 11], [0.6, 0.3, 0.1], 1000
z = rng.choice(3, n, p=props); x = rng.normal(np.array(means)[z], 1)

def gamma_loss(mu, g, sig=1.0):
    """模型 N(mu, sig²) 的 γ-loss；第二項與 mu 無關，但保留以便比較不同 γ。"""
    f = np.exp(-(x[:, None] - mu) ** 2 / (2 * sig ** 2)) / np.sqrt(2 * np.pi * sig ** 2)
    second = np.log((2 * np.pi * sig ** 2) ** (-g / 2) / np.sqrt(1 + g)) / (1 + g)
    return -np.log(np.mean(f ** g, 0)) / g + second

grid = np.linspace(-3, 14, 851)
# hide
fig, ax = plt.subplots(2, 1, figsize=(7.4, 4.8), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
ax[0].hist(x, 70, color="#a9c5ee"); ax[0].set_ylabel("張數")
print(" γ      局部極小的位置")
for g, c in ((0.01, GRAY), (0.2, GREEN), (0.5, ORANGE), (1.0, BLUE)):
    L = gamma_loss(grid, g); m = grid[1:-1][(L[1:-1] < L[:-2]) & (L[1:-1] < L[2:])]
    ax[1].plot(grid, L - L.min(), color=c, label=f"γ = {g}"); print(f"{g:4.2f}   ", np.round(m, 2))
    value(**{f"n{int(g*100)}": len(m)})
    if g == 1.0: value(a=m[0], b=m[1], c=m[2])
ax[1].set_ylim(-.3, 9); ax[1].set_xlabel("單一模型的中心 μ"); ax[1].set_ylabel("γ-loss（扣掉最小值）"); ax[1].legend(fontsize=9)
value(mean=x.mean()); print(f"樣本平均 {x.mean():.2f}"); save(fig, "locality")
