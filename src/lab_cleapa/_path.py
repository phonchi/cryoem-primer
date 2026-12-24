"""CLEAPA 的核心：k 最近鄰圖、局部計數、能量權重、Dijkstra 與分位數搜尋。"""
import heapq
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from sklearn.neighbors import NearestNeighbors


def knn(z, N=50):
    """每點的 N 個最近鄰（含自己，與公開程式相同）。"""
    return NearestNeighbors(n_neighbors=N).fit(z).kneighbors(z)


def node_energy(dist, q):
    """門檻 θ 取全部鄰居距離的 q 分位數；能量是 -log(n/n_max)。"""
    theta = np.quantile(dist, q)
    n = (dist <= theta).sum(1)
    return -np.log(n / n.max()), theta


def heap_dijkstra(nbr, w, s, t):
    """nbr[i], w[i]：第 i 點的鄰居與邊權重。"""
    best, prev, done, heap = {s: 0.}, {}, set(), [(0., s)]
    while heap:
        c, i = heapq.heappop(heap)
        if i in done:
            continue
        done.add(i)
        if i == t:
            path = [t]
            while path[-1] != s:
                path.append(prev[path[-1]])
            return path[::-1], c
        for j, wij in zip(nbr[i], w[i]):
            if c + wij < best.get(j, np.inf):
                best[j], prev[j] = c + wij, i
                heapq.heappush(heap, (best[j], j))
    return None, np.inf


def fast_path(nbr, w, s, t):
    """同一個問題交給 SciPy；加上極小值，避免稀疏矩陣把 0 當成沒有邊。"""
    n, k = nbr.shape
    G = csr_matrix(((w + 1e-12).ravel(), nbr.ravel(), np.arange(0, n * k + 1, k)), shape=(n, n))
    d, prev = dijkstra(G, indices=s, return_predecessors=True)
    if not np.isfinite(d[t]):
        return None, np.inf
    path = [t]
    while path[-1] != s:
        path.append(prev[path[-1]])
    return np.array(path[::-1]), d[t]


def cleapa(z, s, t, N=50, qs=np.arange(.1, .95, .1), ratio=(.01, .1), solver=fast_path, geo=None):
    """回傳 [(q, 零能量比例, 路徑, 選擇準則)]，準則越小越好。"""
    dist, nbr = geo or knn(z, N)
    out = []
    for q in qs:
        E, theta = node_energy(dist, q)
        r0 = np.mean(E == 0)
        if not ratio[0] <= r0 <= ratio[1]:
            out.append((q, r0, None, np.inf)); continue
        path, _ = solver(nbr, (E[:, None] + E[nbr]) / 2, s, t)
        if path is None:
            out.append((q, r0, None, np.inf)); continue
        near = dist[path] < theta
        out.append((q, r0, np.array(path), ((dist[path] * near).sum(1) / np.maximum(near.sum(1), 1)).mean()))
    return out


def euclid_path(z, s, t, N=10, qs=np.arange(.1, 1.05, .1), geo=None):
    """對照（GT-q）：刪掉長度超過 q 分位數的邊，以歐氏距離為權重，用同一個準則選 q；q = 1 是不刪邊。"""
    dist, nbr = geo or knn(z, N)
    out = []
    for q in qs:
        keep = dist <= np.quantile(dist, min(q, 1))
        i, k = np.nonzero(keep)
        G = csr_matrix((dist[i, k] + 1e-12, (i, nbr[i, k])), shape=(len(z),) * 2)
        d, prev = dijkstra(G, indices=s, return_predecessors=True)
        if not np.isfinite(d[t]):
            continue
        path = [t]
        while path[-1] != s:
            path.append(prev[path[-1]])
        path = np.array(path[::-1])
        out.append((q, path, ((dist * keep).sum(1) / np.maximum(keep.sum(1), 1))[path].mean()))
    return min(out, key=lambda r: r[2])[:2]
