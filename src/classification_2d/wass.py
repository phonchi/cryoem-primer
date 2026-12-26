"""用小波係數近似 Wasserstein-1 距離，和像素的歐氏距離比較。"""
import numpy as np
import pywt

def w1_features(X, levels=5, wavelet="sym5"):
    """影像先除以總和變成機率分布；‖f(x) − f(y)‖_1 近似 W1，粗尺度（搬得遠）的權重大。"""
    X = np.maximum(X, 0); X = X / X.sum((1, 2), keepdims=True); out = []
    c = pywt.wavedec2(X, wavelet, mode="zero", level=levels, axes=(1, 2))
    for j, det in enumerate(c[1:]):                                      # c[1] 最粗，尺度 2^levels
        s = levels - j; out += [2.0 ** (2 * s) * v.reshape(len(X), -1) for v in det]   # 尺度 2^s：權重 2^{2s}
    return np.concatenate(out + [2.0 ** (2 * levels) * c[0].reshape(len(X), -1)], 1)

# hide
import warnings; warnings.filterwarnings("ignore")
from scipy.stats import spearmanr
from _cl import PART
from _lab import plt, save, value, BLUE, ORANGE
from _spa import project, random_rotations
L = 48; R0 = random_rotations(1, np.random.default_rng(3))[0]; g = np.arange(0, 61, 2.)
def tilt(a, phi):                                                       # 繞平面內的軸轉 a 度：投影方向剛好改變 a 度
    a = np.deg2rad(a); u = np.array([np.cos(phi), np.sin(phi), 0]); K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
l2, w1 = [], []
for q in range(12):
    R0 = random_rotations(1, np.random.default_rng(q))[0]; X = project(np.array([tilt(a, q) @ R0 for a in g]), L, **PART); f = w1_features(X)
    l2.append(np.linalg.norm(X - X[0], axis=(1, 2))); w1.append(np.abs(f - f[0]).sum(1))
l2, w1 = np.array(l2), np.array(w1); r = lambda D: (D / D[:, [10]]).mean(0)       # 都以 20° 時的距離為 1
print("投影方向差      10°    20°    40°    60°"); [print(f"{nm:<12} " + " ".join(f"{r(D)[i]:6.2f}" for i in (5, 10, 20, 30))) for nm, D in (("歐氏距離", l2), ("小波 W1", w1))]
sh = np.arange(0, 17); X = project(np.repeat(R0[None], 17, 0), 64, np.c_[sh, 0 * sh].astype(float), **PART); f = w1_features(X); a = np.linalg.norm(X - X[0], axis=(1, 2)); b = np.abs(f - f[0]).sum(1)
print("平移像素數       2      4      8      16"); [print(f"{nm:<12} " + " ".join(f"{d[i] / d[4]:6.2f}" for i in (2, 4, 8, 16))) for nm, d in (("歐氏距離", a), ("小波 W1", b))]
value(l40=r(l2)[20], w40=r(w1)[20], l60=r(l2)[30], w60=r(w1)[30], sl=a[16] / a[4], sw=b[16] / b[4])
fig, ax = plt.subplots(1, 2, figsize=(8, 2.9))
for D, d, c, nm in ((l2, a, BLUE, "歐氏距離"), (w1, b, ORANGE, "小波 W1")): ax[0].plot(g, r(D), color=c, label=nm); ax[1].plot(sh, d / d[4], color=c, label=nm)
ax[0].set_xlabel("投影方向差（度）"); ax[0].set_ylabel("距離（20° 時為 1）"); ax[1].set_xlabel("平移（像素）"); ax[1].set_ylabel("距離（4 像素時為 1）"); ax[0].legend(fontsize=9); save(fig, "wass")
