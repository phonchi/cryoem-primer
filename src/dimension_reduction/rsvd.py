"""隨機化 SVD：只看幾個隨機組合就找到主子空間。"""
import time
import numpy as np
from _spa import project, random_rotations, rot_z, add_noise
from _lab import value

def rsvd(X, r, extra=10, power=4, rng=None):
    Q = np.linalg.qr(X @ rng.normal(size=(X.shape[1], r + extra)))[0]   # 值域的草圖
    for _ in range(power):                                              # 次冪迭代，拉開訊號與雜訊
        Q = np.linalg.qr(X.T @ Q)[0]
        Q = np.linalg.qr(X @ Q)[0]
    U, s, Vt = np.linalg.svd(Q.T @ X, full_matrices=False)              # 小矩陣上的精確 SVD
    return (Q @ U)[:, :r], s[:r], Vt[:r]

rng = np.random.default_rng(8)
X, _ = add_noise(project(random_rotations(4000, rng), 48), 0.3, rng)
X = X.reshape(4000, -1); X -= X.mean(0)
t = time.perf_counter(); s0, V0 = (lambda a: (a[1][:20], a[2][:20]))(np.linalg.svd(X, full_matrices=False)); t0 = time.perf_counter() - t
t = time.perf_counter(); _, s1, V1 = rsvd(X, 20, rng=rng); t1 = time.perf_counter() - t
e = np.max(np.abs(s1 - s0) / s0); a = np.linalg.norm(V0[:10] @ V1.T) ** 2 / 10
print(f"資料 {X.shape[0]} × {X.shape[1]}，取前 20 個主成分")
print(f"奇異值最大相對差 {e:.1e}；前 10 個方向落在近似子空間內的比例 {a:.4f}")
print("隨機化版本比完整 SVD 快十倍以上：", t0 / t1 > 10)
value(err=e, cap=a)
