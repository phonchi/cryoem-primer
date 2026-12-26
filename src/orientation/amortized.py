"""攤銷推論：訓練一個小網路由影像直接猜角度，和投影比對比較。"""
import warnings
import numpy as np
from sklearn.neural_network import MLPRegressor
from _spa import random_rotations, volume
from _ops import angle, images, match, molecule, polar, so3_grid, templates
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

warnings.filterwarnings("ignore"); rng = np.random.default_rng(7)
L, m, snr = 32, 12000, 1.0; mol = molecule(); V = volume(L, *mol)

def features(y):
    """低通到 16×16，再標準化。"""
    y = y.reshape(-1, 16, 2, 16, 2).mean((2, 4)).reshape(len(y), -1); return (y - y.mean(1, keepdims=True)) / y.std(1, keepdims=True)

def to_rotation(h):
    """六維輸出 → Gram–Schmidt → 旋轉矩陣（前兩列）。"""
    a = h[:, :3] / np.linalg.norm(h[:, :3], axis=1, keepdims=True); b = h[:, 3:] - np.sum(a * h[:, 3:], 1, keepdims=True) * a
    b /= np.linalg.norm(b, axis=1, keepdims=True); return np.stack([a, b, np.cross(a, b)], 1)

R = random_rotations(m, rng); X = images(R, L, mol); sigma = np.sqrt(X.var() / snr)
net = MLPRegressor(hidden_layer_sizes=(256, 256), max_iter=25, batch_size=200, learning_rate_init=1e-3, early_stopping=False, random_state=0)
net.fit(features(X + rng.normal(scale=sigma, size=X.shape)), R[:, :2].reshape(m, 6))

# hide
Rt = random_rotations(300, rng); Xt = images(Rt, L, mol); kr = np.arange(1, 12.0); G = so3_grid(4, 48); T = templates(V, G[:, 0], kr, 48); mol2 = molecule(seed=19); X2 = images(Rt, L, mol2)
err = {}
for q in (4, 1, .25):
    y = Xt + rng.normal(scale=np.sqrt(X.var() / q), size=Xt.shape)
    err["網路", q] = angle(to_rotation(net.predict(features(y))), Rt); err["投影比對", q] = angle(G.reshape(-1, 3, 3)[match(polar(y, kr, 48), T).reshape(300, -1).argmin(1)], Rt)
other = angle(to_rotation(net.predict(features(X2 + rng.normal(scale=sigma, size=X2.shape)))), Rt)
near = np.degrees(np.arccos(np.clip(((Rt.reshape(-1, 9) @ R.reshape(-1, 9).T).max(1) - 1) / 2, -1, 1)))
fig, ax = plt.subplots(1, 3, figsize=(11.4, 3), sharey=True)
for a, q in zip(ax, (4, 1, .25)):
    for k, c in (("網路", ORANGE), ("投影比對", BLUE)): a.plot(np.sort(err[k, q]), np.linspace(0, 1, 300), color=c, label=k)
    a.set_title(f"SNR {q}" + ("（訓練用的 SNR）" if q == 1 else "")); a.set_xlabel("角度誤差（度）"); a.set_xlim(0, 180)
ax[0].set_ylabel("累積比例"); ax[0].legend(fontsize=9)
save(fig, "amortized")
print("誤差中位數（度）"); [print(f"  SNR {q}　網路 {np.median(err['網路', q]):.1f}　投影比對 {np.median(err['投影比對', q]):.1f}") for q in (4, 1, .25)]
print(f"  換一個分子　網路 {np.median(other):.1f}"); value(n1=np.median(err["網路", 1]), m1=np.median(err["投影比對", 1]), n025=np.median(err["網路", .25]), m025=np.median(err["投影比對", .25]), n4=np.median(err["網路", 4]), other=np.median(other), near=np.median(near), big=np.mean(err["網路", 1] > 60))
