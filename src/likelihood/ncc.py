"""互相關、正規化互相關與最小平方，何時選出不同的方向。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _spa import ctf, random_rotations, project

rng = np.random.default_rng(7)
L, K, n = 32, 150, 6000
R = random_rotations(K, rng)
C = np.array([[0, 0, z] for z in (-11, -5.5, 0, 5.5, 11)] + [[5, 0, 9.0], [0, -5, -4.0]])   # 長條形的模擬分子
X = project(R, L, centers=C, widths=np.full(7, 1.9), amps=np.ones(7)); X -= X.mean((1, 2), keepdims=True)

def match(X, y):
    """X: (K,d) 候選預測影像；y: (n,d)。回傳三種分數選到的候選。"""
    cc, nrm2 = y @ X.T, (X ** 2).sum(1)
    return cc.argmax(1), (cc / np.sqrt(nrm2)).argmax(1), (cc - nrm2 / 2).argmax(1)      # CC、NCC、最小平方

H = ctf(L, 1.6)
out = {}
for name, pred, amp in (("無 CTF", X, 1.0), ("有 CTF，模板也乘 CTF", np.real(np.fft.ifft2(np.fft.fft2(X) * H)), 1.0), ("亮度不固定", X, None)):
    sg = np.sqrt((pred ** 2).mean() / 0.06); z = rng.integers(K, size=n)
    a = np.ones(n) if amp else rng.lognormal(-.4, .6, n)
    y = a[:, None, None] * pred[z] + sg * rng.normal(size=(n, L, L))
    pick = match(pred.reshape(K, -1), y.reshape(n, -1)); acc = [(p == z).mean() for p in pick]
    out[name] = (acc, pick, np.linalg.norm(pred.reshape(K, -1), axis=1))
    print(f"{name}：選對的比例  互相關 {acc[0]:.3f}　正規化 {acc[1]:.3f}　最小平方 {acc[2]:.3f}")
# hide
nr = out["無 CTF"][2]; pk = out["無 CTF"][1]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
for p, c, nm in zip(pk, (ORANGE, GREEN, BLUE), ("互相關", "正規化互相關", "最小平方")): ax[0].plot(nr / nr.mean(), np.bincount(p, minlength=K) / (n / K), ".", color=c, label=nm)
ax[0].axhline(1, color=GRAY, lw=1); ax[0].set_xlabel("模板範數／平均"); ax[0].set_ylabel("被選次數／期望次數"); ax[0].legend(fontsize=9)
x = np.arange(3)
for j, (c, nm) in enumerate(zip((ORANGE, GREEN, BLUE), ("互相關", "正規化互相關", "最小平方"))): ax[1].bar(x + (j - 1) * .26, [out[k][0][j] for k in out], .24, color=c, label=nm)
ax[1].set_xticks(x, ["無 CTF", "有 CTF", "亮度不固定"]); ax[1].set_ylabel("選對的比例")
save(fig, "ncc")
value(**{f"{k}{j}": v[0][i] for j, v in enumerate(out.values()) for i, k in enumerate(("cc", "ncc", "ls"))}, ratio=nr.max() / nr.min())
# show
