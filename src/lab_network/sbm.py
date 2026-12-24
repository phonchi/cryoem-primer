"""隨機區塊模型：邊的差異要多大才分得出來"""
import numpy as np
import networkx as nx
from _lab import plt, save, value, BLUE, ORANGE, RED, GRAY
from _cl import split2, labels, accuracy

n, mean_deg, reps = 600, 12, 4; z = np.repeat([0, 1], n // 2)
edge = 2 * np.sqrt(mean_deg)                                   # 門檻：c_in - c_out = 2 sqrt(平均分支度)
gaps = np.array([0, 3, 5, 7, 8, 10, 12, 16, 20]); acc = []; lou = []
for g in gaps:
    cin, cout = mean_deg + g / 2, mean_deg - g / 2; r = []; l = []
    for seed in range(reps):
        G = nx.stochastic_block_model([n // 2] * 2, [[cin / n, cout / n], [cout / n, cin / n]], seed=seed)
        r.append(accuracy(z, split2(G))); l.append(accuracy(z, labels(G)))
    acc.append(np.mean(r)); lou.append(np.mean(l))
print(f"平均分支度 {mean_deg}，門檻 c_in - c_out = {edge:.2f}，相當於同群邊占 {.5 + edge / 4 / mean_deg:.2f}")
print("c_in - c_out ", " ".join(f"{g:5d}" for g in gaps)); print("同群邊的比例 ", " ".join(f"{.5 + g / 4 / mean_deg:5.2f}" for g in gaps)); print("特徵向量     ", " ".join(f"{a:5.2f}" for a in acc)); print("Louvain      ", " ".join(f"{a:5.2f}" for a in lou))
value(edge=edge, share=.5 + edge / 4 / mean_deg, a5=acc[2], a7=acc[3], a10=acc[5], a16=acc[7], l10=lou[5], l16=lou[7])
# hide
fig, ax = plt.subplots(figsize=(6.6, 3.4)); ax.plot(gaps, acc, "o-", color=BLUE, label="模組度矩陣的特徵向量"); ax.plot(gaps, lou, "s-", color=ORANGE, label="Louvain")
ax.axvline(edge, color=RED, ls="--"); ax.text(edge + .2, .22, "理論門檻", color=RED, fontsize=9); ax.axhline(.5, color=GRAY, ls=":"); ax.set_xlabel("$c_{in}-c_{out}$"); ax.set_ylabel("正確率"); ax.legend(fontsize=9); save(fig, "sbm")
