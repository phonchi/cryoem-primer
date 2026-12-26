"""移動物質與內插密度：變形場要不要乘 Jacobian。"""
import numpy as np
from scipy.ndimage import map_coordinates
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY

L = 96; x = np.arange(L) - L / 2; X, Y = np.meshgrid(x, x)
g = lambda cx, cy, w, a: a * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * w * w))
V0 = g(-14, 0, 7, 1.) + g(8, 0, 6, .8) + g(27, 0, 4, 1.2)

def flow(px, py, t):
    """右半邊的物質沿弧線彎曲，同時向外伸展。彎曲夠緩，行列式處處為正，變形可逆。"""
    s = np.maximum(px, 0); th = .0175 * t * s; r = s * (1 + .25 * t)
    return np.where(px > 0, r * np.cos(th), px), np.where(px > 0, py * 1. + r * np.sin(th), py)

def pull(V, t, it=30):
    """反向取值 V0(g⁻¹(r))：g⁻¹ 用不動點迭代求。jac 是 |det ∂g⁻¹/∂r|。"""
    qx, qy = X.copy(), Y.copy()
    for _ in range(it): gx, gy = flow(qx, qy, t); qx, qy = qx + .7 * (X - gx), qy + .7 * (Y - gy)
    jac = np.abs(np.gradient(qx, axis=1) * np.gradient(qy, axis=0) - np.gradient(qx, axis=0) * np.gradient(qy, axis=1))
    return map_coordinates(V, [qy + L / 2, qx + L / 2], order=1), jac

def push(V, t, m=4):
    """正向搬運：每個像素切成 m×m 份，各自送到 g(r)，用雙線性權重分給四個鄰居。"""
    u = (np.arange(m * L) + .5) / m - .5 - L / 2; px, py = np.meshgrid(u, u); V = map_coordinates(V, [py + L / 2, px + L / 2], order=1, mode="nearest") / m ** 2
    gx, gy = flow(px, py, t); gx, gy = gx + L / 2, gy + L / 2; i, j = np.floor(gy).astype(int), np.floor(gx).astype(int); fy, fx = gy - i, gx - j; out = np.zeros((L, L))
    for di, wy in ((0, 1 - fy), (1, fy)):
        for dj, wx in ((0, 1 - fx), (1, fx)): ok = (i + di >= 0) & (i + di < L) & (j + dj >= 0) & (j + dj < L); np.add.at(out, ((i + di)[ok], (j + dj)[ok]), (V * wy * wx)[ok])
    return out

# hide
P1, J = pull(V0, 1.); F1 = push(V0, 1.); mass = lambda A: A.sum() / V0.sum(); mid = push(V0, .5); lin = (V0 + F1) / 2
fig, ax = plt.subplots(1, 6, figsize=(13, 2.6)); vm = 1.1
for a, (im, nm) in zip(ax, ((V0, "起點 t = 0"), (F1, "正向搬運 t = 1"), (P1, "反向取值，不乘 Jacobian"), (P1 * J, "反向取值，乘 Jacobian"), (mid, "搬運到一半 t = 0.5"), (lin, "兩端密度的平均"))): show(a, im, nm, vmin=0, vmax=vm)
save(fig, "deform"); cc = lambda A, B: np.corrcoef(A.ravel(), B.ravel())[0, 1]
print(f"總質量（起點 = 1）：正向搬運 {mass(F1):.3f}，反向取值 {mass(P1):.3f}，反向取值乘 Jacobian {mass(P1*J):.3f}"); print(f"與正向搬運的相關：不乘 {cc(P1, F1):.3f}，乘 {cc(P1*J, F1):.3f}；兩端平均與真正的中間態 {cc(lin, mid):.3f}")
value(mf=mass(F1), mp=mass(P1), mj=mass(P1 * J), cl=cc(lin, mid))
