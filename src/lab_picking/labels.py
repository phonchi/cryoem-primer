"""把粒子座標變成像素標籤：投影遮罩、圓形遮罩，與最小交叉熵門檻。"""
import warnings
import numpy as np
import aspire
import skimage
from skimage.filters import threshold_li
from _lab import plt, save, show, value
from _spa import project, random_rotations, grid
from _mic import micrographs, L, SIZE
warnings.filterwarnings("ignore")


def li(img, tol=1e-4):
    """最小交叉熵門檻的不動點迭代。"""
    x = img - img.min()
    t = x.mean()
    while True:
        hi, lo = x[x > t].mean(), x[x <= t].mean()
        new = (hi - lo) / (np.log(hi) - np.log(lo))
        if abs(new - t) < tol * x.max():
            return new + img.min()
        t = new


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


def small_rot(deg, n, rng):
    """繞隨機軸轉 deg 度。"""
    u = rng.normal(size=(n, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    K = np.zeros((n, 3, 3)); a = np.deg2rad(deg)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -u[:, 2], u[:, 1], -u[:, 0]
    K -= K.transpose(0, 2, 1)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


rng = np.random.default_rng(0)
R = random_rotations(300, rng)
clean = project(R, L)
truth = np.stack([c > li(c) for c in clean])
gap = max(abs(li(c) - threshold_li(c)) / np.ptp(c) for c in clean)      # 與 scikit-image 比較

X, Y = grid(L)
radii = np.arange(5, 15)
circle = [np.mean([iou(m, X ** 2 + Y ** 2 <= r * r) for m in truth]) for r in radii]

degs = [0, 5, 10, 20, 40]
proj = {}
for s in (0, 1, 2):                                                  # 位移誤差（像素）
    proj[s] = []
    for d in degs:
        a = rng.uniform(0, 2 * np.pi, 300)
        est = project(small_rot(d, 300, rng) @ R, L, shifts=s * np.stack([np.cos(a), np.sin(a)], 1))
        proj[s].append(np.mean([iou(m, e > li(e)) for m, e in zip(truth, est)]))

best = int(np.argmax(circle))
print(f"ASPIRE {aspire.__version__}、scikit-image {skimage.__version__}")
print(f"Li 門檻：numpy 版與 threshold_li 最大差距（占灰階範圍） {gap:.1e}")
print(f"圓形遮罩最好的半徑 {radii[best]}，平均 IoU {circle[best]:.3f}")
print("取向誤差（度）    ", degs)
for s in proj:
    print(f"投影遮罩，位移 {s} 像素", np.round(proj[s], 3))
value(gap=gap, rbest=radii[best], circ=circle[best], circ14=circle[-1], p0=proj[0][0], p5=proj[1][1], p10=proj[1][2],
      p40=proj[1][4], s2=proj[2][0], ver=aspire.__version__, sk=skimage.__version__)

# hide
noisy, cl, cen, _ = micrographs(1, 0.1, 3)
mp, mc = np.zeros((SIZE, SIZE), bool), np.zeros((SIZE, SIZE), bool)
yy, xx = np.mgrid[:SIZE, :SIZE]
t = li(cl[0])
for r, c in cen[0]:
    mc |= (yy - r) ** 2 + (xx - c) ** 2 <= radii[best] ** 2
mp = cl[0] > t
fig, ax = plt.subplots(1, 4, figsize=(12.6, 3.3))
show(ax[0], noisy[0], "合成顯微照片（SNR 0.1）")
show(ax[1], cl[0], "無雜訊")
show(ax[2], mp, "投影後取門檻")
show(ax[3], mc, "固定半徑的圓")
save(fig, "labels")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(radii, circle, "o-"); ax[0].set(xlabel="圓的半徑（像素）", ylabel="與真遮罩的 IoU", title="圓形遮罩", ylim=(0, 1))
for s in proj:
    ax[1].plot(degs, proj[s], "o-", label=f"位移誤差 {s} 像素")
ax[1].axhline(circle[best], color="#8a94a6", ls="--", label="最好的圓")
ax[1].set(xlabel="取向誤差（度）", title="投影遮罩", ylim=(0, 1.02)); ax[1].legend()
save(fig, "label_err")
