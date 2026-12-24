"""原子密度的高斯模型：與 gemmi 對照、兩顆原子何時分得開、定位精度的下界。"""
import gemmi
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, RED, GRAY
from _chain import two_helices, gemmi_map, gauss_map

SIZE, STEP = 48.0, 0.75
at = two_helices()
xyz = np.concatenate(list(at.values()))
print("gemmi", gemmi.__version__)
print("解析度(Å)  高斯寬 s(Å)   B(Å²)   與 gemmi 圖的相關係數")
maps, cc = {}, {}
for d in (2.0, 3.0, 4.0):
    s = 0.225 * d                                               # 常用的換算：寬度與解析度成正比
    B = 8 * np.pi ** 2 * s ** 2
    V = gemmi_map(at, SIZE, STEP, B)
    s_eff = np.sqrt(s ** 2 + 0.45 ** 2)                         # 加上原子本身的寬度
    G = gauss_map(xyz, SIZE, STEP, s_eff)
    maps[d], cc[d] = V, np.corrcoef(V.ravel(), G.ravel())[0, 1]
    print(f"{d:6.1f} {s:12.2f} {B:9.1f} {cc[d]:12.4f}")

# 兩顆相同高斯：中點是谷還是峰
s = np.linspace(.3, 2.5, 200)
pairs = {"N–Cα 1.46 Å": 1.46, "Cα–C 1.53 Å": 1.53, "相鄰 Cα 3.8 Å": 3.8}

# 定位精度：已知形狀的單顆原子加白雜訊，最大概似估計對 Fisher 下界
rng = np.random.default_rng(0)
a, sn, w = 1.0, 0.1, 6
g = (np.arange(2 * w + 1) - w) * a
Z = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1)
sg, crlb, rmse, peak = np.array([.8, 1.0, 1.3, 1.6, 2.0]), [], [], []
for q in sg:
    crlb.append(np.sqrt(2 * sn ** 2 * a ** 3 / (np.pi ** 1.5 * q)))      # 每個座標軸的標準差（振幅 1）
    e, f = [], []
    for _ in range(400):
        c = rng.uniform(-.5, .5, 3)
        y = np.exp(-((Z - c) ** 2).sum(-1) / (2 * q * q)) + rng.normal(scale=sn, size=Z.shape[:3])
        f.append(g[np.array(np.unravel_index(y.argmax(), y.shape))] - c)
        h = np.zeros(3)
        for _ in range(12):                                     # Gauss–Newton
            m = np.exp(-((Z - h) ** 2).sum(-1) / (2 * q * q))
            J = (m[..., None] * (Z - h) / q ** 2).reshape(-1, 3)
            h = h + np.linalg.lstsq(J, (y - m).ravel(), rcond=None)[0]
        e.append(h - c)
    rmse.append(np.sqrt(np.mean(np.square(e)))); peak.append(np.sqrt(np.mean(np.square(f))))
print("\n高斯寬(Å)  下界   最大概似   最大體素   （每軸，Å；雜訊 0.1，體素 1 Å）")
for r in zip(sg, crlb, rmse, peak):
    print("{:6.1f} {:9.3f} {:9.3f} {:9.3f}".format(*r))
value(cc2=cc[2.0], cc3=cc[3.0], cc4=cc[4.0], lb=crlb[1], ml=rmse[1], pk=peak[1], lb2=crlb[4], pk2=peak[4], ratio=max(np.array(rmse) / crlb), ver=gemmi.__version__)

# hide
fig, ax = plt.subplots(1, 3, figsize=(11.4, 4))
for k, d in enumerate((2.0, 3.0, 4.0)):
    show(ax[k], maps[d][:, 30:36].max(1).T, f"模擬解析度 {d:.0f} Å", origin="lower", cmap="magma")
save(fig, "density")
fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.6))
for (nm, dd), c in zip(pairs.items(), (BLUE, ORANGE, GREEN)):
    mid, end = 2 * np.exp(-dd ** 2 / 8 / s ** 2), 1 + np.exp(-dd ** 2 / 2 / s ** 2)
    ax[0].plot(s, mid / end, color=c, label=nm); ax[0].axvline(dd / 2, color=c, ls=":", lw=1.2)
ax[0].axhline(1, color=GRAY, lw=1); ax[0].set(xlabel="高斯寬 $s$（Å）", ylabel="中點密度 / 原子位置密度", title="兩顆原子併成一個峰"); ax[0].legend(fontsize=9)
ax[1].plot(sg, crlb, color=GRAY, label="下界"), ax[1].plot(sg, rmse, "o", color=BLUE, label="最大概似"), ax[1].plot(sg, peak, "s-", color=ORANGE, label="取最大體素")
ax[1].set(xlabel="高斯寬 $s$（Å）", ylabel="每軸均方根誤差（Å）", title="單顆原子的定位誤差", ylim=(0, None)); ax[1].legend(fontsize=9)
save(fig, "resolve")
