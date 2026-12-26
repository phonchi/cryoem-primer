"""用最小特徵值的特徵向量對齊兩組向量，並和 SciPy 比對；間距告訴我們旋轉決定了沒有。"""
import numpy as np
from scipy.spatial.transform import Rotation
from _lab import value
from _rep import quat_to_R, random_quat, angle

def left(p):                                     # p·q = left(p) @ q，四元數乘法寫成矩陣
    w, x, y, z = p; return np.array([[w, -x, -y, -z], [x, w, -z, y], [y, z, w, -x], [z, -y, x, w]])
def right(p):                                    # q·p = right(p) @ q
    w, x, y, z = p; return np.array([[w, -x, -y, -z], [x, w, z, -y], [y, -z, w, x], [z, y, -x, w]])

def solve(a, b):
    """使 Σ‖b − R a‖² 最小的旋轉。"""
    A = sum((lambda M: M.T @ M)(left(np.r_[0, v]) - right(np.r_[0, u])) for u, v in zip(a, b))
    lam, vec = np.linalg.eigh(A)
    return vec[:, 0], lam

rng = np.random.default_rng(0)
R = quat_to_R(random_quat(1, rng))[0]
gaps, diff = {}, 0
print("向量對數   λ2 − λ1    誤差（度）   與 SciPy 的差（度）")
for n in (1, 2, 5, 50):
    a = rng.normal(size=(n, 3)); b = a @ R.T + rng.normal(scale=.05, size=(n, 3))
    q, lam = solve(a, b); est = quat_to_R(q[None])
    ref = Rotation.align_vectors(b, a)[0].as_matrix()[None]
    e, d = (np.rad2deg(angle(est, x))[0] for x in (R[None], ref))
    gaps[n] = lam[1] - lam[0]; diff = max(diff, d) if n > 1 else diff
    print(f"{n:6d} {gaps[n]:12.4f} {e:10.2f} " + (f"{d:14.1e}" if n > 1 else "        解不唯一"))
value(g1=abs(gaps[1]), g2=gaps[2], g50=gaps[50], diff=diff)
