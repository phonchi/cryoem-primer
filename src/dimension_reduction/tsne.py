"""t-SNE 的群可以是假的，距離也不能拿來量。"""
import numpy as np
from sklearn.manifold import TSNE
from _lab import plt, save, BLUE, ORANGE, GREEN

rng = np.random.default_rng(12)
pure = rng.normal(size=(300, 40))
mu = np.zeros((3, 40)); mu[1, 0] = 8; mu[2, 0] = 40                      # 第三群離得遠五倍
z = np.repeat([0, 1, 2], 100); sd = np.array([1, 1, 1.0])
three = mu[z] + rng.normal(size=(300, 40)) * sd[z][:, None]
fig, ax = plt.subplots(1, 4, figsize=(11, 3))
for a, (X, p, t, c) in zip(ax, [(pure, 3, "純雜訊，perplexity 3", None), (pure, 50, "純雜訊，perplexity 50", None),
                                (three, 30, "三群的 t-SNE", z), (three, None, "三群的前兩個主成分", z)]):
    E = TSNE(perplexity=p, random_state=0, init="pca").fit_transform(X) if p else (X - X.mean(0)) @ np.linalg.svd(X - X.mean(0))[2][:2].T
    col = BLUE if c is None else np.array([BLUE, ORANGE, GREEN])[c]
    a.scatter(*E.T, s=7, c=col); a.set_title(t, fontsize=11); a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal", "datalim")
save(fig, "tsne")
