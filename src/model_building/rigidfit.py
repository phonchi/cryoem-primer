"""六維剛體擬合：平移用 FFT，旋轉用格點，比較三種分數。"""
import numpy as np
from scipy.fft import rfftn, irfftn
from scipy.ndimage import binary_erosion, laplace
from scipy.spatial.transform import Rotation
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, RED, GRAY
from _mol import chain, atoms, density

def core_weights(m):
    """逐層侵蝕遮罩再相加：越靠近分子核心，權重越大。"""
    w = np.zeros(m.shape)
    while m.any():
        w += m; m = binary_erosion(m)
    return w

def lcc_scan(V, probe, w):
    """對所有平移一次算出加權的局部相關。V 與 probe 同尺寸，probe 在中心。"""
    W = w.sum(); p = np.where(w > 0, probe, 0); m = (w * p).sum() / W; p = p - m
    p = p / np.sqrt((w * p ** 2).sum() / W)                                 # 在權重下平均為 0、單位變異數
    X = lambda a, b: irfftn(rfftn(a) * rfftn(np.fft.ifftshift(b)).conj(), a.shape)
    gc, a1, a2 = X(V, w * p), X(V, w), X(V ** 2, w)                         # 三次卷積
    var = np.maximum(a2 / W - (a1 / W) ** 2, 1e-4 * V.var())
    return gc / W / np.sqrt(var)

# hide
class Probe:
    """和 lcc_scan 同一個公式，把探針的 Fourier 轉換先算好，反覆使用。"""
    def __init__(self, probe, w):
        self.W = W = w.sum(); p = np.where(w > 0, probe, 0); p = p - (w * p).sum() / W; p /= np.sqrt((w * p ** 2).sum() / W)
        self.f = [rfftn(np.fft.ifftshift(a).astype(np.float32)).conj() for a in (w * p, w)]
    def scan(self, F, F2, v, shape):
        a = irfftn(np.stack([F * self.f[0], F * self.f[1], F2 * self.f[1]]), shape, axes=(1, 2, 3)) / self.W
        return a[0] / np.sqrt(np.maximum(a[2] - a[1] ** 2, 1e-4 * v))

L, pix, trials, names = 32, 4.0, 10, ("LCC", "核加權", "拉普拉斯＋核加權"); rng = np.random.default_rng(3); lap = lambda a: laplace(a, mode="wrap")
sub = atoms(chain(110, rng), rng); sub -= sub.mean(0); qs = Rotation.random(900, random_state=1).as_quat(); keep = [0]
for i in range(1, len(qs)):
    if np.degrees(2 * np.arccos(np.minimum(abs(qs[keep] @ qs[i]).max(), 1))) > 30: keep.append(i)
rots = Rotation.from_quat(qs[keep]); ress = (10, 15, 20, 25); hit = np.zeros((2, 3, len(ress))); keepmap = None
data = []
for t in range(trials):                                                    # 每次換鄰居、換真姿態
    r = np.random.default_rng(50 + t); R, sh = Rotation.random(random_state=t), r.uniform(-14, 14, 3).round(0); nb = [atoms(chain(110, r), r) for _ in range(3)]
    dirs = Rotation.random(random_state=t).as_matrix() * 27.0; data.append((np.concatenate([R.apply(sub) + sh] + [n - n.mean(0) + sh + d for n, d in zip(nb, dirs)]), R, sh))
for ri, res in enumerate(ress):
    B = 8 * np.pi ** 2 * (res * .225) ** 2; T = [density(x.apply(sub), L, pix, B) for x in rots]; M = [a > .15 * a.max() for a in T]; C = [core_weights(m) for m in M]
    pr = [[Probe(a, m.astype(float)) for a, m in zip(T, M)], [Probe(a, c) for a, c in zip(T, C)], [Probe(lap(a), c) for a, c in zip(T, C)]]
    for t, (x, R, sh) in enumerate(data):
        clean = density(x, L, pix, B)
        for ni, snr in enumerate((100.0, 1.0)):
            V = (clean + np.random.default_rng(t).normal(scale=np.sqrt(clean.var() / snr), size=clean.shape)).astype(np.float32)
            for k in range(3):
                U = lap(V) if k == 2 else V; F, F2, v = rfftn(U), rfftn(U ** 2), U.var(); sc = [p.scan(F, F2, v, U.shape) for p in pr[k]]; b = int(np.argmax([a.max() for a in sc])); pos = np.array(np.unravel_index(int(sc[b].argmax()), V.shape))
                ang = np.degrees((R * rots[b].inv()).magnitude()); d = np.linalg.norm((pos - L // 2)[::-1] * pix - sh); hit[ni, k, ri] += (ang < 35) & (d < 10)
                if ri == 1 and t == 0 and ni == 1 and k == 1: keepmap = (V, sc[b].max(0), T[b]); assert np.allclose(sc[b], lcc_scan(V, T[b], C[b]), atol=2e-3)
    if ri == 1: vol = M[0].sum() * pix ** 3; nind = vol / res ** 3; sz = 1 / np.sqrt(nind - 3)
hit /= trials
fig, ax = plt.subplots(1, 5, figsize=(13, 2.9), gridspec_kw={"width_ratios": [1, 1, 1, 1.35, 1.35]}); show(ax[0], keepmap[0].sum(0), "複合體，15 Å"); show(ax[1], keepmap[2].sum(0), "探針（最佳角度）"); show(ax[2], keepmap[1], "平移分數（沿 $z$ 取最大）")
for ni, t in enumerate(("幾乎沒有雜訊", "每格 SNR = 1")):
    for k, c in enumerate((GRAY, BLUE, GREEN)): ax[3 + ni].plot(ress, hit[ni, k] + (k - 1) * .012, "o-", color=c, label=names[k])
    ax[3 + ni].set_ylim(-.05, 1.08); ax[3 + ni].set_xlabel("解析度（Å）"); ax[3 + ni].set_title("找對的比例：" + t)
ax[4].legend(fontsize=8.5, loc="upper right"); save(fig, "rigidfit")
print(f"旋轉格點 {len(rots)} 個（彼此至少差 30°），平移 {L**3} 個，合計 {len(rots)*L**3:.1e} 個姿態；每點 {trials} 個複合體"); print("解析度（Å）", *[f"{s:5d}" for s in ress])
for ni, t in enumerate(("SNR 100", "SNR 1")):
    for n, h in zip(names, hit[ni]): print(t, n, *[f"{v:5.2f}" for v in h])
print(f"15 Å 時探針體積 {vol:.0f} Å³，獨立資料約 {nind:.0f} 個，z 的標準誤 {sz:.2f}")
value(nr=len(rots), npose=len(rots) * L ** 3 / 1e6, l=hit[0, 0].tolist(), c=hit[0, 1].tolist(), p=hit[0, 2].tolist(), nl=hit[1, 0].tolist(), nc=hit[1, 1].tolist(), np=hit[1, 2].tolist(), nind=nind, sz=sz, tr=trials, vol=vol)
