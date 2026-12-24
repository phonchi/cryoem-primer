"""合成顯微照片、挑選結果的配對與非極大值抑制。"""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from _spa import ctf, project, random_rotations

BOX, RAD, PX = 40, 14, 4.0                               # 粒子盒、粒子半徑（像素）、像素大小（Å）

def through_ctf(img, defocus=2.0):
    """乘上 |CTF|，等於已經做過相位翻轉的影像。"""
    return np.real(np.fft.ifft2(np.fft.fft2(img) * np.abs(ctf(img.shape[-1], defocus, pixel=PX, B=80.0))))

def micrograph(L, n, rng, amp=1.0, junk=0, ramp=0.0, noise=1.0, gap=30):
    """n 顆粒子、junk 塊污染、背景明暗梯度，再加白雜訊。粒子是亮的。回傳影像與真實中心 (x, y)。"""
    xy = []
    while len(xy) < n + junk:
        c = rng.integers(BOX // 2 + 4, L - BOX // 2 - 4, 2)
        if all(np.hypot(*(c - q)) >= gap for q in xy): xy.append(c)
    xy = np.array(xy).reshape(-1, 2); obj = np.zeros((L, L)); h = BOX // 2; amps = np.broadcast_to(amp, n); amp = np.mean(amp)
    for a, (x, y), p in zip(amps, xy[:n], project(random_rotations(n, rng), BOX) if n else []):
        obj[y - h:y + h, x - h:x + h] += a * p / 12
    for x, y in xy[n:]:                                  # 污染：小而亮的冰塊
        blob = np.zeros((L, L)); blob[y, x] = 1; s = rng.uniform(3, 5); obj += amp * 1.5 * 2 * np.pi * s * s * gaussian_filter(blob, s)
    X, Y = np.meshgrid(np.linspace(-1, 1, L), np.linspace(-1, 1, L))
    return through_ctf(obj) + ramp * (X + .6 * Y + .5 * X * Y) + noise * rng.normal(size=(L, L)), xy[:n]

def templates(m, rng, angles=12):
    """m 個投影方向，各轉 angles 個平面角。"""
    from _spa import rot_z
    R = random_rotations(m, rng); Z = rot_z(np.arange(angles) * 2 * np.pi / angles)
    P = project(np.concatenate([z @ R for z in Z]), BOX) / 12
    return np.stack([through_ctf(p) for p in P])

def nms(score, thr, radius):
    """由高到低取局部極大值；和已選的點距離小於 radius 就丟掉。"""
    py, px = np.where((score >= thr) & (score == maximum_filter(score, 3)))
    o = np.argsort(-score[py, px]); cand = np.c_[px, py][o]; keep = []
    for c in cand:
        if all((c[0] - k[0]) ** 2 + (c[1] - k[1]) ** 2 >= radius ** 2 for k in keep): keep.append(c)
    keep = np.array(keep).reshape(-1, 2).astype(int)
    return keep, score[keep[:, 1], keep[:, 0]]

def match(pick, true, tol):
    """一對一配對，距離不超過 tol 才算對。回傳每個挑選是否正確。"""
    ok = np.zeros(len(pick), bool)
    if len(pick) and len(true):
        D = cdist(pick, true); i, j = linear_sum_assignment(np.where(D <= tol, D, 1e6)); ok[i[D[i, j] <= tol]] = True
    return ok

def prf(ok, n_true):
    p = ok.mean() if len(ok) else 0.0; r = ok.sum() / n_true
    return p, r, 2 * p * r / max(p + r, 1e-12)
