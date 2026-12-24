"""同一批影像的兩張圖：交互相關與共通線距離（三個構形）"""
import numpy as np
import networkx as nx
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _cl import conformations, particles, lines, line_dist, knn_graph, labels, accuracy, same_edge

V = conformations(3); z = np.repeat([0, 1, 2], 80)
Y, _, _ = particles(z, 30, V, seed=3)
G = knn_graph(line_dist(lines(Y, 60, 5)), 10); H = knn_graph(1 - np.corrcoef(Y.reshape(len(Y), -1)), 10)
for name, key, g in (("交互相關", "cc", H), ("共通線距離", "cl", G)):
    lab = labels(g); Q = nx.community.modularity(g, [set(np.flatnonzero(lab == c).tolist()) for c in range(lab.max() + 1)])
    Qz = nx.community.modularity(g, [set(np.flatnonzero(z == c).tolist()) for c in range(3)])
    print(f"{name}：同構形邊 {same_edge(z, g):.2f}  Louvain {lab.max() + 1} 群  正確率 {accuracy(z, lab):.2f}  模組度 {Q:.2f}（依真實構形切：{Qz:.2f}）")
    value(**{key + "e": same_edge(z, g), key + "K": int(lab.max() + 1), key + "a": accuracy(z, lab), key + "Q": Q, key + "Qz": Qz})
# hide
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4)); col = np.array([BLUE, ORANGE, GREEN])[z]
for a, g, t in ((ax[0], H, "交互相關"), (ax[1], G, "共通線距離")):
    pos = nx.spring_layout(g, seed=1, iterations=80); nx.draw_networkx_edges(g, pos, ax=a, alpha=.13, width=.6, edge_color=GRAY); nx.draw_networkx_nodes(g, pos, ax=a, node_size=22, node_color=col); a.set_title(t); a.axis("off")
save(fig, "graphs")
