"""由遮罩找粒子中心：高斯加權分數與非極大值抑制（NMS），對照 scikit-image。"""
import numpy as np
from scipy.ndimage import gaussian_filter, label, center_of_mass, maximum_filter
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max
from _lab import plt, save, show, value, BLUE, ORANGE, RED
from _mic import micrographs
from _seg import truth, fit, logit


def nms(score, r, thr):
    """由高分到低分，收下一點就刪掉半徑 r 內的其他點；只考慮局部極大。"""
    cand = np.argwhere((score > thr) & (score == maximum_filter(score, 3)))
    order = np.argsort(-score[tuple(cand.T)], kind="stable")
    cand, tree, dead, keep = cand[order], cKDTree(cand[order]), np.zeros(len(cand), bool), []
    for i in range(len(cand)):
        if not dead[i]:
            keep.append(cand[i])
            dead[tree.query_ball_point(cand[i], r)] = True
    return np.array(keep)


def match(pred, true, tol=5):
    """一對一配對（貪婪），回傳 precision、recall、平均中心誤差。"""
    d = np.linalg.norm(pred[:, None] - true[None], axis=-1)
    hits = []
    while d.size and d.min() < tol:
        i, j = np.unravel_index(d.argmin(), d.shape)
        hits.append(d[i, j]); d[i], d[:, j] = np.inf, np.inf
    return len(hits) / max(len(pred), 1), len(hits) / len(true), np.mean(hits)


noisy, clean, cen, _ = micrographs(7, 0.05, 11, per=30, dist=19)
T = np.stack([truth(c) for c in clean])
clf = fit(noisy[:3], T[:3])
out = {"連通區塊的質心": [], "NMS（numpy）": [], "NMS（scikit-image）": []}
same = []
for i in range(3, 7):
    p = 1 / (1 + np.exp(-logit(clf, noisy[i])))
    m = p > 0.5
    lab, k = label(m)
    size = np.bincount(lab.ravel())[1:]
    A = np.array(center_of_mass(m, lab, [j + 1 for j in range(k) if size[j] >= 60]))
    s = gaussian_filter(p, 4)                                    # 高斯加權分數
    B = nms(s, 8, 0.35)
    C = peak_local_max(s, min_distance=8, threshold_abs=0.35, exclude_border=False)
    for key, c in zip(out, (A, B, C)):
        out[key].append(match(c, cen[i].astype(float)))
    if i == 3:
        keep = (p, m, A, B)
R = {k: np.mean(v, 0) for k, v in out.items()}
print("                       precision recall 中心誤差（像素）")
for k, v in R.items():
    print(f"{k:<20s}", np.round(v, 2))
value(**{f"{n}{q}": R[k][j] for n, k in zip("abc", R) for j, q in enumerate("pre")})

# hide
p, m, A, B = keep
fig, ax = plt.subplots(1, 3, figsize=(11.4, 3.9))
show(ax[0], clean[3], "無雜訊的顯微照片")
show(ax[1], m, "遮罩與連通區塊的質心"); ax[1].plot(A[:, 1], A[:, 0], "o", color=ORANGE, ms=6)
show(ax[2], p, "機率圖與 NMS 中心", vmin=0, vmax=1); ax[2].plot(B[:, 1], B[:, 0], "o", color=BLUE, ms=6)
for a in ax:
    a.plot(cen[3][:, 1], cen[3][:, 0], "+", color=RED, ms=8)
save(fig, "centers")
