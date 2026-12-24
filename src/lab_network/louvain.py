"""Louvain 的第一階段：一次搬一個點，看模組度怎麼上升"""
import numpy as np
import networkx as nx
from _lab import plt, steps, value, save, BLUE, ORANGE, GREEN, PURPLE, RED, GRAY

G = nx.Graph([(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (3, 4), (4, 5), (4, 6), (5, 6), (5, 7), (6, 7), (2, 8), (8, 9), (8, 10), (9, 10), (9, 11), (10, 11), (7, 11)])
A = nx.to_numpy_array(G); k = A.sum(1); two_m = k.sum(); n = len(A); c = np.arange(n)
Q = lambda c: ((A - np.outer(k, k) / two_m) * (c[:, None] == c)).sum() / two_m

def gain(i, g, c):
    """把孤立的點 i 放進社群 g 的模組度增量（公式）。"""
    inside = (c == g) & (np.arange(n) != i); return 2 * A[i, inside].sum() / two_m - 2 * k[i] * k[inside].sum() / two_m ** 2

hist = [(c.copy(), Q(c), None, "每個點先自成一個社群。")]; worst = 0
for sweep in range(5):
    moved = False
    for i in range(n):
        own, near = c[i], sorted(set(c[np.flatnonzero(A[i])]))
        g = max(near + [own], key=lambda g: (round(gain(i, g, c), 12), g == own)); d = gain(i, g, c) - gain(i, own, c)
        if g != own and d > 1e-12:
            q0 = Q(c); c[i] = g; worst = max(worst, abs(Q(c) - q0 - d)); moved = True
            hist.append((c.copy(), Q(c), i, f"點 {i} 搬到點 {min(np.flatnonzero((c == g) & (np.arange(n) != i)))} 所在的社群，模組度增加 {d:.3f}。"))
    if not moved: break
print("搬動次數", len(hist) - 1, "  社群", [np.flatnonzero(c == g).tolist() for g in np.unique(c)], f"  模組度 {Q(c):.3f}\n公式與直接計算的最大差距 {worst:.1e}")
print("networkx 的 Louvain", [sorted(s) for s in nx.community.louvain_communities(G, seed=0)])
# hide
value(moves=len(hist) - 1, Q=Q(c), Q0=Q(np.arange(n)), K=len(np.unique(c)))
pos = nx.spring_layout(G, seed=3); pal = [BLUE, ORANGE, GREEN, PURPLE, RED, "#0EA5B7", "#C2A300", "#7A5C3E", "#E377C2", "#94A3B8", "#475569", "#A3E635"]
frames = []
for cc, q, i, text in hist:
    fig, ax = plt.subplots(figsize=(5.4, 4)); nx.draw_networkx_edges(G, pos, ax=ax, edge_color=GRAY, alpha=.6)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=[pal[g] for g in cc], node_size=420, linewidths=[3 if v == i else 0 for v in G], edgecolors="black"); nx.draw_networkx_labels(G, pos, {v: str(v) for v in G}, ax=ax, font_color="white", font_size=10)
    ax.set_title(f"模組度 Q = {q:.3f}"); ax.axis("off"); frames.append((fig, text))
steps("louvain-steps", [(f, t, [1, 2] if j == 0 else [4, 5, 6]) for j, (f, t) in enumerate(frames)], """
# louvain_phase1(A)
每個點自成一個社群
算出初始模組度 Q
repeat
    for 每個點 i
        對每個相鄰社群 C，計算搬過去的 ΔQ
        搬到 ΔQ 最大的社群；若都不大於 0 就留在原處
until 一整輪沒有點搬動
return 社群
""")
