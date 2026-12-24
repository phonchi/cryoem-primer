"""主動與被動：同一個矩陣，轉物體還是轉座標軸？"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY
from _spa import grid

a = np.radians(30); M = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
p = np.array([8.0, 0.0])                                    # 物體上的一個點
print("主動，點轉到新位置：      ", np.round(M @ p, 3))
print("被動，座標軸轉了 30 度：  ", np.round(M.T @ p, 3), "（同一個點在新座標系的讀數）")

X, Y = grid(41); blob = lambda x, y: np.exp(-((x - 8) ** 2 + y ** 2) / 8) + .5 * np.exp(-(x ** 2 + y ** 2) / 20)
xy = np.stack([X.ravel(), Y.ravel()])
pull = lambda B: blob(*(B @ xy)).reshape(41, 41)            # 影像在 (x, y) 的值取自物體的 B(x, y)
peak = lambda I: xy[:, np.argmax(I)]
print("I(u) = f(Mᵀu) 的亮點在", peak(pull(M.T)), "；I(u) = f(Mu) 的亮點在", peak(pull(M)))
# hide
fig, ax = plt.subplots(1, 3, figsize=(8.4, 3))
for x, im, t in ((ax[0], pull(np.eye(2)), "$f(u)$"), (ax[1], pull(M.T), "$f(M^{\\sf T} u)$：物體轉 $M$"), (ax[2], pull(M), "$f(Mu)$：物體轉 $M^{\\sf T}$")):
    show(x, im, t, origin="upper"); x.axhline(20, color=GRAY, lw=.6); x.axvline(20, color=GRAY, lw=.6)
save(fig, "active")
