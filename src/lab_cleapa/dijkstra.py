"""逐步動畫：在 60 個點的小圖上走一次能量權重的 Dijkstra。"""
import heapq
import numpy as np
from _lab import plt, steps, value, BLUE, ORANGE, GREEN, RED, GRAY
from _land import A, B, C, sample
from _path import knn, node_energy

rng = np.random.default_rng(3)
z = sample(600, rng); z = z[np.all((z > -1) & (z < 4), 1)]
dist, nbr = knn(z, 30)
E, _ = node_energy(dist, .4)
keep = np.r_[[np.argmin(((z - p) ** 2).sum(1)) for p in (A, B, C)], rng.choice(len(z), 57, replace=False)]
keep = np.array(list(dict.fromkeys(keep.tolist())))
P, e = z[keep], E[keep]
_, nb = knn(P, 7)
adj = {i: set() for i in range(len(P))}
for i in range(len(P)):
    for j in nb[i, 1:]:
        adj[i].add(int(j)); adj[int(j)].add(i)                 # 小圖改成無向，比較好讀
best, prev, done, heap, trace = {0: 0.}, {}, [], [(0., 0)], []
while heap:
    c, i = heapq.heappop(heap)
    if i in done:
        continue
    done.append(i); trace.append((c, i, dict(best), dict(prev)))
    if i == 1:
        break
    for j in adj[i]:
        w = (e[i] + e[j]) / 2
        if j not in done and c + w < best.get(j, np.inf):
            best[j], prev[j] = c + w, i; heapq.heappush(heap, (best[j], j))

# 對照：強迫經過 C 要多少成本；權重改成 能量 × 邊長 又會怎麼走
import networkx as nx
G = nx.Graph((i, j, dict(e=(e[i] + e[j]) / 2, l=(e[i] + e[j]) / 2 * np.linalg.norm(P[i] - P[j]))) for i in adj for j in adj[i])
viaC = nx.dijkstra_path_length(G, 0, 2, weight="e") + nx.dijkstra_path_length(G, 2, 1, weight="e")
alt = nx.dijkstra_path(G, 0, 1, weight="l"); altd = np.linalg.norm(P[alt] - C, axis=1).min()
# hide
def draw(k, final=False):
    c, i, b, pr = trace[k]; fin = set(done[: k + 1])
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for a in adj:
        for d in adj[a]:
            ax.plot(*P[[a, d]].T, color="#dfe4ec", lw=.8, zorder=0)
    sc = ax.scatter(*P.T, c=e, cmap="YlOrRd", s=55, edgecolor=[BLUE if m in fin else "#c4ccd8" for m in range(len(P))], linewidth=[2.4 if m in fin else .8 for m in range(len(P))], vmin=0, vmax=3.4)
    path = [i]
    while path[-1] in pr: path.append(pr[path[-1]])
    ax.plot(*P[path].T, color=RED if final else BLUE, lw=3 if final else 2.2, zorder=1)
    fr = [m for m in b if m not in fin]
    if fr and not final: ax.scatter(*P[fr].T, s=150, facecolor="none", edgecolor=GREEN, linewidth=1.6)
    for m, s in ((0, "A"), (1, "B"), (2, "C")): ax.annotate(s, P[m], (-17, 7), textcoords="offset points", weight="bold", size=13)
    ax.set_xticks([]); ax.set_yticks([]); fig.colorbar(sc, ax=ax, label="節點能量（kT）", shrink=.8)
    return fig, path, fr
n = len(trace); ks = sorted({0, 1, n // 6, n // 3, n // 2, 3 * n // 4, n - 2}); frames = []
for k in ks:
    fig, path, fr = draw(k)
    if k == 0: txt = "起點 A 的成本是 0。取出 A，檢查它的鄰居，每條邊的權重是兩端能量的平均。綠圈是有暫定成本、還沒確定的點。"
    else: txt = f"第 {k + 1} 次取出：暫定成本最小的點，成本 {trace[k][0]:.2f}。藍框的 {k + 1} 個點已經確定，藍線是到這一點的最佳路徑，還有 {len(fr)} 個候選。"
    frames.append((fig, txt, [1, 2] if k == 0 else [4, 5, 6, 7, 8]))
fig, path, _ = draw(n - 1, True)
via = np.linalg.norm(P[path] - C, axis=1).min()
frames.append((fig, f"取出 B，結束。沿前一點往回走得到紅色路徑，共 {len(path) - 1} 條邊，總成本 {trace[-1][0]:.2f}。離過渡態 C 最近 {via:.2f}。", [5, 9]))
steps("dijkstra-steps", frames, """
    # Dijkstra(圖, E, A, B)
    cost[A] ← 0，其他點 ← 無限大
    heap ← {A}
    repeat
      i ← heap 中 cost 最小的點，取出並確定
      if i = B: 跳到第 9 行
      for each 未確定的鄰居 j
        c ← cost[i] + (E[i] + E[j]) / 2
        if c < cost[j]: cost[j] ← c，prev[j] ← i，放進 heap
    return 從 B 沿 prev 走回 A
    """)
print(f"{len(P)} 個點，取出 {n} 個就到達 B；路徑 {len(path) - 1} 條邊，總成本 {trace[-1][0]:.3f}，離 C 最近 {via:.2f}")
print(f"強迫經過 C 的總成本 {viaC:.3f}；權重改成能量 × 邊長，離 C 最近 {altd:.2f}")
value(viaC=viaC, altd=altd, n=len(P), pop=n, cost=trace[-1][0], via=via)
