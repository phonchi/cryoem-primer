"""高維距離：同一個訊號差距，在不同像素數下還看得出來嗎？"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE

rng = np.random.default_rng(0)
delta2, sigma, m = 60.0, 1.0, 4000          # 兩類平均影像的平方距離固定為 60
fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
print("像素數 d   同類平均   異類平均   可分性 d'")
for ax, d in zip(axes, [100, 1024, 16900]):
    mu = np.zeros(d); mu[: min(d, 100)] = np.sqrt(delta2 / min(d, 100))
    same, diff = [], []
    for _ in range(m // 500):
        e = rng.normal(scale=np.sqrt(2) * sigma, size=(500, d)).astype(np.float32)   # 兩個獨立雜訊之差
        same.append((e ** 2).sum(1)); diff.append(((e + mu) ** 2).sum(1))
    same, diff = np.concatenate(same), np.concatenate(diff)
    dprime = (diff.mean() - same.mean()) / np.sqrt((same.var() + diff.var()) / 2)
    print(f"{d:8d} {same.mean():10.1f} {diff.mean():10.1f} {dprime:10.2f}")
    value(**{f"dp{d}": dprime, f"th{d}": delta2 / np.sqrt(8 * d + 4 * delta2)})
    b = np.linspace(min(same.min(), diff.min()), max(same.max(), diff.max()), 45)
    ax.hist(same, b, alpha=.65, color=BLUE, label="同一類")
    ax.hist(diff, b, alpha=.65, color=ORANGE, label="不同類")
    ax.set_title(f"{d} 個像素"); ax.set_xlabel("平方距離")
axes[0].set_ylabel("對數"); axes[0].legend()
save(fig, "distance")
