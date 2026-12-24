"""方法一：去雜訊、交互相關圖、社群平均，再用平均影像的共通線建圖"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY
from _spa import random_rotations
from _cl import conformations, particles, lines, line_dist, knn_graph, labels, split2, accuracy, purity, same_edge, denoise

nv, m, snr = 40, 20, 0.5; V = conformations(2); rng = np.random.default_rng(0)
view = np.repeat(np.arange(2 * nv), m); z = view // nv; n = len(z)      # 每個構形 40 個方向，每個方向 20 張
Y, clean, _ = particles(z, snr, V, rots=np.repeat(random_rotations(2 * nv, rng), m, 0))
corr = lambda X: 1 - np.corrcoef(X.reshape(len(X), -1))

H0 = knn_graph(corr(Y), 10); H = knn_graph(corr(denoise(Y)), 10)
same_view = lambda G: np.mean([view[a] == view[b] for a, b in G.edges])

def average_then_split(res):
    """第一次分群取平均，平均影像用共通線距離再分成兩群。"""
    lab = labels(H, resolution=res); K = lab.max() + 1; avg = np.array([Y[lab == c].mean(0) for c in range(K)])
    top = split2(knn_graph(line_dist(lines(avg, 60, 5)), 8)); return lab, K, avg, purity(z, lab), accuracy(z, top[lab])

runs = {res: average_then_split(res) for res in (1, 2, 4, 8)}
sub = rng.permutation(n)[:300]; P = lines(Y, 60, 5); two = split2(knn_graph(line_dist(P[sub]), 12))
print(f"交互相關圖中同方向的邊：原圖 {same_view(H0):.2f}，去雜訊後 {same_view(H):.2f}")
print(f"真正的方向 {2 * nv} 個\n解析度參數  第一次分群數  群內構形純度  方法一正確率")
for res, (_, K, _, pur, acc) in runs.items():
    print(f"{res:6d}{K:14d}{pur:14.2f}{acc:14.2f}"); value(**{f"K{res}": int(K), f"pur{res}": pur, f"acc{res}": acc})
lab, K, avg = runs[4][:3]
print(f"方法二：直接對 300 張原圖建圖，正確率 {accuracy(z[sub], two):.2f}\n共通線距離的影像對數：方法一 {K * (K - 1) // 2:,}，方法二 {300 * 299 // 2 + 300 * (n - 300):,}，全部兩兩 {n * (n - 1) // 2:,}")
value(raw=same_view(H0), den=same_view(H), two=accuracy(z[sub], two), p1=int(K * (K - 1) // 2), p2=int(300 * 299 // 2 + 300 * (n - 300)), pall=n * (n - 1) // 2, size=n / K)
value(m=H.number_of_edges(), cut=H.number_of_edges() * 2 / (2 * nv) ** 2)
# hide
fig, ax = plt.subplots(1, 6, figsize=(11, 2.1)); D = denoise(Y); c0 = np.bincount(lab).argmax(); i = np.flatnonzero(lab == c0)[0]
for a, im, t in zip(ax, (Y[i], D[i], avg[c0], clean[i], avg[(c0 + 5) % K], avg[(c0 + 9) % K]), ("單張影像", "2SDR 重建", "社群平均", "無雜訊", "另一群的平均", "另一群的平均")): show(a, im, t)
save(fig, "average")
