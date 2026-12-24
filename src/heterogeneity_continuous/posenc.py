"""座標網路與 Fourier 位置編碼：同樣的網路，能不能學到細節。"""
import warnings
import numpy as np
from sklearn.neural_network import MLPRegressor
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY
from _toy import blobs
warnings.filterwarnings("ignore")

def encode(c, m, top):
    """座標 c∈[-1,1]² 換成 sin、cos(π f c)，f 由 1 到 top 等比排列。"""
    f = np.geomspace(1, top, m); a = np.pi * c[:, :, None] * f
    return np.concatenate([np.sin(a), np.cos(a)], 1).reshape(len(c), -1)

# hide
p = 48; g = (np.arange(p) - p / 2) / (p / 2); Xg, Yg = np.meshgrid(g, g); c = np.stack([Xg.ravel(), Yg.ravel()], 1); rng = np.random.default_rng(2)
im = blobs(p, [(0, 0, 9, .8)] + [(*(rng.uniform(-15, 15, 2)), 1.5, .8) for _ in range(22)]); noisy = im + rng.normal(scale=.25, size=im.shape)
def fit(F, y): return MLPRegressor(hidden_layer_sizes=(64, 64), activation="relu", learning_rate_init=3e-3, batch_size=256, max_iter=120, random_state=0, tol=0, n_iter_no_change=999).fit(F, y).predict(F)
def shell(e): F = np.abs(np.fft.fft2(e.reshape(p, p))) ** 2; k = np.rint(np.hypot(*np.meshgrid(np.fft.fftfreq(p) * p, np.fft.fftfreq(p) * p))).astype(int); return np.bincount(k.ravel(), F.ravel())[:p // 2]
sets = [("只給座標", c), ("編碼到 f = 4", encode(c, 8, 4)), ("編碼到 f = 24", encode(c, 8, 24))]; fig, ax = plt.subplots(1, 5, figsize=(13, 2.7), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.5]}); show(ax[0], im.reshape(p, p), "目標", vmin=0, vmax=1.6)
for j, ((nm, F), col) in enumerate(zip(sets, (GRAY, ORANGE, BLUE))):
    q = fit(F, im); qn = fit(F, noisy); show(ax[j + 1], q.reshape(p, p), nm, vmin=0, vmax=1.6); ax[4].plot(shell(q - im) / shell(im), color=col, label=nm); e, en = np.mean((q - im) ** 2) / im.var(), np.mean((qn - im) ** 2) / im.var()
    print(f"{nm}：乾淨目標的誤差 {e:.3f}；目標加雜訊時，與真值的誤差 {en:.3f}"); value(**{f"c{j}": e, f"n{j}": en})
ax[4].set_yscale("log"); ax[4].set_title("各頻率的相對誤差"); ax[4].set_xlabel("頻率（每張影像的週期數）"); ax[4].legend(fontsize=8); save(fig, "posenc")
