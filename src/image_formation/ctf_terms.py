"""CTF 的每一項各改變什麼，零點在哪裡。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

def wavelength(kv):
    """相對論修正的電子波長（Å）。"""
    V = kv * 1e3
    return 12.2643 / np.sqrt(V * (1 + 0.978466e-6 * V))

def ctf1d(s, dz_um, kv=300, cs_mm=2.7, w=0.1, B=0.0):
    lam = wavelength(kv)
    chi = np.pi * lam * dz_um * 1e4 * s ** 2 - 0.5 * np.pi * cs_mm * 1e7 * lam ** 3 * s ** 4
    return -np.sin(chi + np.arcsin(w)) * np.exp(-B * s ** 2 / 4)

def zeros(dz_um, m, kv=300, cs_mm=2.7, w=0.1):
    """第 m 個零點：χ(s) + arcsin w = mπ，對 s² 是二次方程式。"""
    lam = wavelength(kv); a, b = 0.5 * cs_mm * 1e7 * lam ** 3, lam * dz_um * 1e4
    c = m - np.arcsin(w) / np.pi
    return np.sqrt((b - np.sqrt(b * b - 4 * a * c)) / (2 * a))

s = np.linspace(1e-4, 0.35, 200001)
print("波長：", {kv: round(float(wavelength(kv)), 5) for kv in (100, 200, 300)}, "Å")
for dz in (1.0, 2.0):
    c = ctf1d(s, dz); num = s[1:][np.sign(c[1:]) != np.sign(c[:-1])][:4]      # 數值上的變號位置
    print(f"離焦 {dz} µm：公式 {np.round(1 / zeros(dz, np.arange(1, 5)), 3)} Å，數值 {np.round(1 / num, 3)} Å")
n35 = int(np.sum(np.sign(ctf1d(s[s < 1 / 3.5], 1.0))[1:] != np.sign(ctf1d(s[s < 1 / 3.5], 1.0))[:-1]))
print(f"離焦 1 µm，到 3.5 Å 為止變號 {n35} 次")
# hide
value(l100=wavelength(100), l200=wavelength(200), l300=wavelength(300), z1=1 / zeros(1.0, 1), z2=1 / zeros(2.0, 1), n35=n35,
      zerr=max(abs(1 / zeros(d, np.arange(1, 5)) - 1 / s[1:][np.sign(ctf1d(s, d)[1:]) != np.sign(ctf1d(s, d)[:-1])][:4]).max() for d in (1., 2.)))
fig, ax = plt.subplots(2, 2, figsize=(10.5, 5.2), sharey=True); k = np.linspace(0, .3, 3000)
for a, curves, t in [(ax[0, 0], [(dict(dz_um=.6), "0.6 µm"), (dict(dz_um=1.8), "1.8 µm")], "離焦"),
                     (ax[0, 1], [(dict(dz_um=1, cs_mm=0), "$C_s=0$"), (dict(dz_um=1), "$C_s=2.7$ mm")], "球差（離焦 1 µm）"),
                     (ax[1, 0], [(dict(dz_um=.6, w=0), "$w=0$"), (dict(dz_um=.6, w=.1), "$w=0.1$")], "振幅對比（離焦 0.6 µm）"),
                     (ax[1, 1], [(dict(dz_um=1), "$B=0$"), (dict(dz_um=1, B=100), "$B=100$ Å²")], "包絡（離焦 1 µm）")]:
    for (kw, l), c in zip(curves, (BLUE, ORANGE)): a.plot(k, ctf1d(k, **kw), color=c, label=l, lw=1.5)
    a.axhline(0, color=GRAY, lw=.8); a.set_title(t); a.legend(loc="upper right", fontsize=9, ncol=2, frameon=True, framealpha=.9, edgecolor="none"); a.set_ylim(-1.05, 1.45)
for a in ax[1]: a.set_xlabel("空間頻率（1/Å）")
save(fig, "ctf_terms")
