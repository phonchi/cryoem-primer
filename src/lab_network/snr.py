"""共通線距離圖與交互相關圖，隨 SNR 的變化"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _cl import conformations, particles, lines, line_dist, knn_graph, labels, split2, accuracy, purity, same_edge

V = conformations(2); z = np.repeat([0, 1], 100); k = 12
snrs = [None, 30, 10, 5, 3, 2, 1]; rows = []
print("  SNR   共通線圖：同構形邊  特徵向量正確率  Louvain 群數  純度 | 交互相關圖：同構形邊  正確率")
for s in snrs:
    rep = []
    for seed in (0, 1, 2):
        Y, _, _ = particles(z, s, V, seed=10 * seed)
        G = knn_graph(line_dist(lines(Y, 60, 5)), k); H = knn_graph(1 - np.corrcoef(Y.reshape(len(Y), -1)), k); lab = labels(G)
        rep.append([same_edge(z, G), accuracy(z, split2(G)), lab.max() + 1, purity(z, lab), same_edge(z, H), accuracy(z, split2(H))])
    rows.append(np.mean(rep, 0)); r = rows[-1]
    print(f"{'無雜訊' if s is None else s:>5}{r[0]:16.2f}{r[1]:14.2f}{r[2]:13.1f}{r[3]:10.2f} |{r[4]:14.2f}{r[5]:12.2f}")
# hide
rows = np.array(rows); names = ["inf", "30", "10", "5", "3", "2", "1"]
value(**{f"{a}{n}": r[c] for n, r in zip(names, rows) for a, c in (("e", 0), ("a", 1), ("K", 2), ("p", 3), ("ce", 4), ("ca", 5))})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3)); x = np.arange(len(snrs)); lb = ["無雜訊"] + names[1:]
ax[0].plot(x, rows[:, 0], "o-", color=BLUE, label="共通線距離"); ax[0].plot(x, rows[:, 4], "s-", color=ORANGE, label="交互相關"); ax[0].set_title("圖中同構形的邊所占比例")
ax[1].plot(x, rows[:, 1], "o-", color=BLUE, label="共通線距離"); ax[1].plot(x, rows[:, 5], "s-", color=ORANGE, label="交互相關"); ax[1].set_title("切成兩群的正確率")
for a in ax: a.axhline(.5, color=GRAY, ls=":", lw=1); a.set_xticks(x, lb); a.set_xlabel("SNR"); a.set_ylim(.45, 1.03); a.legend(fontsize=9)
save(fig, "snr")
