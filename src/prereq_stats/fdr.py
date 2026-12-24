"""Bonferroni 與 Benjamini–Hochberg。"""
import numpy as np
from scipy.stats import false_discovery_control, norm
from _lab import plt, save, value, BLUE, ORANGE, GRAY, GREEN

rng = np.random.default_rng(7); m, m1, mu, alpha = 2000, 200, 3.2, 0.1
def bh(p, alpha):
    """回傳拒絕的位置：找最大的 k，使第 k 小的 p 值 ≤ αk/m。"""
    o = np.argsort(p); ok = np.where(p[o] <= alpha * np.arange(1, len(p) + 1) / len(p))[0]; r = np.zeros(len(p), bool)
    if len(ok): r[o[:ok[-1] + 1]] = True
    return r
h1 = np.arange(m) < m1; S = {"不校正": [], "Bonferroni": [], "BH": []}
for _ in range(500):
    p = norm.sf(rng.normal(size=m) + mu * h1)
    for k, r in (("不校正", p < alpha), ("Bonferroni", p < alpha / m), ("BH", bh(p, alpha))): S[k].append([(r & ~h1).sum() / max(r.sum(), 1), (r & h1).sum() / m1, (r & ~h1).any()])
print("與 scipy.stats.false_discovery_control 相同：", np.array_equal(bh(p, alpha), false_discovery_control(p) <= alpha))
for k, v in S.items(): v = np.mean(v, 0); print(f"{k:10s}：偽發現比例的平均 {v[0]:.3f}，找到的訊號 {v[1]:.1%}，至少一個偽陽性的機率 {v[2]:.2f}")
# hide
value(fdr=np.mean(S["BH"], 0)[0], pw=np.mean(S["BH"], 0)[1], bpw=np.mean(S["Bonferroni"], 0)[1], nf=np.mean(S["不校正"], 0)[0], th=alpha * (m - m1) / m, any=np.mean(S["BH"], 0)[2])
o = np.argsort(p); k = np.arange(1, m + 1); fig, ax = plt.subplots(figsize=(7, 3.3)); ax.scatter(k, p[o], s=12, c=np.where(h1[o], BLUE, GRAY)); ax.plot(k, alpha * k / m, color=ORANGE, label="αk/m"); ax.axhline(alpha / m, color=GREEN, ls="--", label="α/m"); ax.axvline(bh(p, alpha).sum(), color="k", ls=":", lw=1.2); ax.set_xlim(0, 300); ax.set_ylim(-.001, .03); ax.set_xlabel("排序後的編號 k"); ax.set_ylabel("p 值"); ax.legend(); save(fig, "fdr")
# show
