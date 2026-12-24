"""厚度多大時，投影近似會出錯？"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY

lam = lambda kv: 12.2643 / np.sqrt(kv * 1e3 * (1 + 0.978466e-6 * kv * 1e3))

def transfer(s, D, kv=300, dz=1e4, Cs=2.7e7, m=400):
    """厚度 D（Å）的均勻薄片：高度 z 的一層，離焦是 dz + z。回傳各層 CTF 的複數平均的大小。"""
    z = (np.arange(m) + .5) / m * D - D / 2; l = lam(kv)
    return np.abs(np.mean(np.exp(1j * np.pi * l * z[:, None] * s ** 2), 0))

def limit(D, kv, level=0.8):
    """衰減到 level 的解析度（Å），由 sinc(λ D s²/2) 解出。"""
    x = np.linspace(1e-6, 1, 200001); u = x[np.argmax(np.sinc(x) < level)]           # np.sinc(u) = sin(πu)/(πu)
    return np.sqrt(lam(kv) * D / (2 * u))

s = np.linspace(.01, .8, 500)
print("解析度   單層離焦誤差造成 90° 相位的厚度半幅 d²/2λ（300 kV）")
for d in (4, 3, 2, 1.5): print(f"{d:4.1f} Å {d * d / (2 * lam(300)):10.0f} Å")
for D in (100, 200, 500, 1000): print(f"厚度 {D:4d} Å：衰減到 0.8 的解析度 300 kV {limit(D, 300):.2f} Å，100 kV {limit(D, 100):.2f} Å")
chk = np.max(np.abs(transfer(s, 300) - np.abs(np.sinc(lam(300) * 300 * s ** 2 / 2)))); print(f"逐層相加與 sinc 公式的最大差 {chk:.1e}")
# hide
value(l200=limit(200, 300), l500=limit(500, 300), l1000=limit(1000, 300), l200k1=limit(200, 100), d2=4 / (2 * lam(300)), d3=9 / (2 * lam(300)), chk=chk)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
k = np.linspace(-.5, .5, 300); ax[0].plot(k, lam(300) * k ** 2 / 2 * 1e3, color=BLUE, label="Ewald 球（300 kV）"); ax[0].plot(k, lam(100) * k ** 2 / 2 * 1e3, color=ORANGE, label="Ewald 球（100 kV）")
ax[0].axhline(0, color=GRAY, lw=1.2, label="切片定理的平面"); ax[0].set_xlabel("$k_x$（1/Å）"); ax[0].set_ylabel("$k_z$（$10^{-3}$/Å）"); ax[0].legend(fontsize=9)
for D, c in ((100, GREEN), (200, BLUE), (500, ORANGE), (1000, RED)): ax[1].plot(s, transfer(s, D), color=c, label=f"{D} Å")
ax[1].set_xlabel("空間頻率（1/Å）"); ax[1].set_title("因厚度造成的對比衰減（300 kV）"); ax[1].legend(fontsize=9, title="厚度")
save(fig, "ewald")
