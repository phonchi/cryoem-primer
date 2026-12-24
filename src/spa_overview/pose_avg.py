"""位移未知時：選一個最像的，還是全部加權？誤差怎麼隨張數改變。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GRAY

rng = np.random.default_rng(0); L = 32; g = np.arange(L)
x = np.exp(-(g - 10) ** 2 / 8) + .6 * np.exp(-(g - 19) ** 2 / 3); x = (x - x.mean()) / x.std()     # 一維「結構」，變異數 1
ROLL = (g[None] - g[:, None]) % L                             # x[ROLL] 的第 s 列是 x 位移 s

def estimate(y, sigma, mode, iters=60):
    """從真值出發，輪流更新位移與結構。mode：argmax 選一個，average 依機率加權。"""
    v = x.copy(); Fy = np.fft.fft(y)
    for _ in range(iters):
        c = np.real(np.fft.ifft(Fy * np.conj(np.fft.fft(v)))) / sigma ** 2       # 每個位移的對數概似（差常數）
        if mode == "argmax": w = np.eye(L)[c.argmax(1)]
        else: w = np.exp(c - c.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        v = np.real(np.fft.ifft((np.conj(np.fft.fft(w)) * Fy).mean(0)))          # 反位移後加權平均
    return v

error = lambda v: min(np.linalg.norm(np.roll(v, s) - x) for s in g) / np.linalg.norm(x)     # 整體位移不可識別，先對齊
snr = 0.2; sigma = 1 / np.sqrt(snr); ns = [100, 1000, 10000, 100000]; res = []
print("   張數   位移已知   選一個   加權平均   （相對誤差）")
for n in ns:
    s = rng.integers(L, size=n); y = x[ROLL[s]] + rng.normal(scale=sigma, size=(n, L))
    known = y[np.arange(n)[:, None], (g[None] + s[:, None]) % L].mean(0)
    one, avg = estimate(y, sigma, "argmax"), estimate(y, sigma, "average")
    res.append([error(known), error(one), error(avg)])
    print(f"{n:7,d} {res[-1][0]:10.3f} {res[-1][1]:8.3f} {res[-1][2]:10.3f}")
# hide
r = np.array(res); value(k=r[-1, 0], a=r[-1, 1], m=r[-1, 2], a3=r[1, 1], m3=r[1, 2])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
for j, (t, c) in enumerate((("位移已知", GRAY), ("選一個最像的", ORANGE), ("依機率加權", BLUE))): ax[0].loglog(ns, r[:, j], "o-", color=c, label=t)
ax[0].set_xlabel("張數 $n$"); ax[0].set_title("估計的相對誤差"); ax[0].legend(fontsize=9)
ax[1].plot(x, color=GRAY, lw=3, alpha=.5, label="真實結構")
for v, c, t in ((one, ORANGE, "選一個"), (avg, BLUE, "加權")):
    k = min(g, key=lambda s: np.linalg.norm(np.roll(v, s) - x)); ax[1].plot(np.roll(v, k), color=c, label=t)
ax[1].set_title("100,000 張的結果"); ax[1].set_xlabel("位置"); ax[1].legend(fontsize=9)
save(fig, "pose_avg")
