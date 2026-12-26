"""整體旋轉、鏡像與中心平移：換一張密度圖，產生完全相同的影像。"""
import numpy as np
from _lab import plt, save, show, value
from _spa import project, random_rotations, CENTERS

rng = np.random.default_rng(3)
L, n = 48, 200
R, t = random_rotations(n, rng), rng.normal(scale=2, size=(n, 2))
Q = random_rotations(1, rng)[0]                              # 任意的整體旋轉
J = np.diag([1.0, 1.0, -1.0])                                # 對 z = 0 平面的鏡射，det J = -1
a = np.array([1.5, -2.0, 1.0])                               # 整體平移

y = project(R, L, shifts=t)
y_rot = project(R @ Q.T, L, shifts=t, centers=CENTERS @ Q.T)          # 密度圖轉 Q，姿態換成 R Qᵀ
y_mir = project(J @ R @ J, L, shifts=t, centers=CENTERS @ J)          # 密度圖鏡射，姿態換成 J R J
y_shift = project(R, L, shifts=t - (R @ a)[:, :2], centers=CENTERS + a)   # 密度圖平移 a，位移抵銷
y_bad = project(R, L, shifts=t, centers=CENTERS @ J)                  # 只鏡射密度圖，姿態不變
for name, u in [("整體旋轉", y_rot), ("鏡像", y_mir), ("整體平移", y_shift), ("只鏡射密度圖、姿態不變", y_bad)]:
    print(f"{name}：與原影像的最大差 {np.abs(u - y).max():.2e}")
print("J R J 的行列式", np.round(np.linalg.det(J @ R[0] @ J), 6))
# hide
value(rot=np.abs(y_rot - y).max(), mir=np.abs(y_mir - y).max(), bad=np.abs(y_bad - y).max(), peak=y.max())
fig = plt.figure(figsize=(10.5, 4.2)); gs = fig.add_gridspec(2, 6)
for r, (C, tt) in enumerate([(CENTERS, "結構 $V$"), (CENTERS @ J, "鏡像 $V^J$")]):
    ax = fig.add_subplot(gs[r, :2], projection="3d")
    ax.scatter(*C.T, s=[260, 110, 130, 95, 70, 85], c=["#1f5fbf", "#d9730d", "#0f7a55", "#7a3ea8", "#c0392b", "#8a94a6"], depthshade=False)
    for i, j in [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5)]: ax.plot(*C[[i, j]].T, color="#99a", lw=1.2)
    ax.set_title(tt, fontsize=11); ax.set_xticks([]), ax.set_yticks([]), ax.set_zticks([]); ax.view_init(20, -60)
    ax.set_xlabel("x", labelpad=-14), ax.set_ylabel("y", labelpad=-14), ax.set_zlabel("z", labelpad=-14)
    for c in range(4):
        show(fig.add_subplot(gs[r, 2 + c]), (y, y_mir)[r][c], [f"$R_{c+1}$", f"$JR_{c+1}J$"][r])
save(fig, "ident")
