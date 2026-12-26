"""由三張影像的 common line 求相對旋轉（angular reconstitution）。"""
import numpy as np
from _spa import random_rotations
from _ops import angle, images, molecule, polar, register
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, RED

rng = np.random.default_rng(6)
L, nth = 32, 360; mol = molecule(); R = random_rotations(3, rng); y = images(R, L, mol)
kr = np.arange(1, 13.0)
P = polar(y, kr, nth).transpose(0, 2, 1)                                  # (影像, 角度, 半徑)
P = P / np.linalg.norm(P, axis=-1, keepdims=True)

def common_line(i, j):
    """兩張影像裡相關最高的一對線，回傳角度（弧度）。"""
    C = (P[i] @ P[j].conj().T).real[: nth // 2]                           # 線的另一半是共軛，只查 180°
    a, b = np.unravel_index(C.argmax(), C.shape)
    return 2 * np.pi * np.array([a, b]) / nth, C

(a12, a21), C12 = common_line(0, 1); (a13, a31), _ = common_line(0, 2); (a23, a32), _ = common_line(1, 2)
u = lambda t: np.array([np.cos(t), np.sin(t), 0])

# 三條共同線 q12, q13, q23 是三維單位向量；同一張影像裡的兩條線的夾角量得到
g = np.array([[1, np.cos(a12 - a13), np.cos(a21 - a23)],
              [np.cos(a12 - a13), 1, np.cos(a31 - a32)],
              [np.cos(a21 - a23), np.cos(a31 - a32), 1]])
Q = np.linalg.cholesky(g)                                                 # 三列就是 q12, q13, q23（差一個旋轉或鏡像）

def rotation(q1, c1, q2, c2):
    """Rᵀ 把影像內的 c1、c2 送到 q1、q2，解出 R。"""
    B = lambda s, t: np.stack([s, t, np.cross(s, t)], 1)
    U, _, W = np.linalg.svd(B(q1, q2) @ np.linalg.inv(B(c1, c2)))
    return (U @ W).T

est = np.stack([rotation(Q[0], u(a12), Q[1], u(a13)), rotation(Q[0], u(a21), Q[2], u(a23)), rotation(Q[1], u(a31), Q[2], u(a32))])
# hide
aligned, med, flip, _ = register(est, R); e = angle(aligned, R)
fig, ax = plt.subplots(1, 5, figsize=(12.6, 2.8), gridspec_kw={"width_ratios": [1, 1, 1, 1.3, 1.25]}); c = L // 2 - .5; col = {(0, 1): BLUE, (0, 2): ORANGE, (1, 2): GREEN}
for i in range(3):
    show(ax[i], y[i], f"影像 {i + 1}"); ax[i].set_xlim(-.5, L - .5); ax[i].set_ylim(L - .5, -.5)
    for (p, q), (s, t) in {(0, 1): (a12, a21), (0, 2): (a13, a31), (1, 2): (a23, a32)}.items():
        if i in (p, q): th = s if i == p else t; ax[i].plot(16 + np.array([-15, 15]) * np.cos(th), 16 + np.array([-15, 15]) * np.sin(th), color=col[p, q], lw=2)
im = ax[3].imshow(C12, extent=[0, 360, 180, 0], cmap="magma", aspect="auto"); ax[3].plot(np.degrees(a21), np.degrees(a12), "o", mfc="none", mec="w", ms=12); ax[3].set_xlabel("影像 2 的角度"); ax[3].set_ylabel("影像 1 的角度"); ax[3].set_title("線與線的相關係數")
ax[4].axis("off"); ax[4].text(0, .5, "夾角的 Gram 矩陣\n\n" + "\n".join("  ".join(f"{v:6.2f}" for v in r) for r in g) + f"\n\n行列式 {np.linalg.det(g):.3f}", va="center", fontsize=12)
save(fig, "cl_three")
print("三個夾角（度）", np.round(np.degrees(np.arccos(g[np.triu_indices(3, 1)])), 1).tolist()); print("角度誤差（度，對齊全域旋轉後）", np.round(e, 2).tolist(), "　需要鏡像：", flip)
value(det=np.linalg.det(g), err=e.max(), corr=C12.max())
