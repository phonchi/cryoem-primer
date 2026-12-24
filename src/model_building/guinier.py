"""Guinier 圖與 B-factor 的估計，和 RELION 對照。"""
import os
import tempfile
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY
from _mol import chain, atoms, density, freq2, shells, radial, fsc
from _relion import relion, relion_version, write_mrc, star_table

def guinier_fit(FA, FB, L, pix, dmin, dmax=10.0, weight=True):
    """回傳 B 與它的標準誤。weight：先把振幅乘上 C_ref，扣掉雜訊的貢獻。"""
    s = shells(L); n = np.bincount(s.ravel())[: L // 2]; q = np.arange(L // 2) / (L * pix)
    amp = np.sqrt(radial(abs((FA + FB) / 2) ** 2, s, L)); c = np.clip(fsc(FA, FB, s, L), 1e-3, 1)
    if weight:
        amp = amp * np.sqrt(2 * c / (1 + c))
    use = (q >= 1 / dmax) & (q <= 1 / dmin)
    X = np.stack([np.ones(use.sum()), q[use] ** 2], 1); y = np.log(amp[use]); W = n[use]
    cov = np.linalg.inv(X.T @ (W[:, None] * X)); b = cov @ X.T @ (W * y)
    res = y - X @ b; s2 = np.sum(W * res ** 2) / (use.sum() - 2)          # 殘差決定的變異數尺度
    return -4 * b[1], 4 * np.sqrt(s2 * cov[1, 1]), q, amp, use, b

# hide
L, pix, Bt = 64, 1.1, 100.0; f2 = freq2(L, pix); s = shells(L); E = np.exp(-Bt * f2 / 4); est, se, raw, own = [], [], [], []
for t in range(24):
    rng = np.random.default_rng(100 + t); V = density(atoms(chain(150, rng), rng), L, pix, B=8.0); FS = np.fft.fftn(V) * E
    sig = np.sqrt(radial(abs(FS) ** 2, s, L)[int(L * pix / 4.0)] / L ** 3 * 2.0)        # 4 Å 附近半圖 SSNR ≈ 0.5
    FA, FB = (FS + np.fft.fftn(rng.normal(scale=sig, size=(L,) * 3)) for _ in range(2)); r = guinier_fit(FA, FB, L, pix, 4.0); u = guinier_fit(FA, FB, L, pix, 3.0, weight=False)
    est.append(r[0]); se.append(r[1]); raw.append(u[0]); FV = np.fft.fftn(V); own.append(guinier_fit(FV, FV, L, pix, 4.0)[0])
    if t == 0: keep = (FA, FB, r, u, V)
FA, FB, r, u, V = keep
with tempfile.TemporaryDirectory() as d:
    for n, F in (("h1", FA), ("h2", FB)): write_mrc(f"{d}/{n}.mrc", np.fft.ifftn(F).real, pix)
    os.mkdir(f"{d}/o"); relion("postprocess", d, i="h1.mrc", i2="h2.mrc", o="o/p", angpix=pix, auto_bfac=True, autob_lowres=10, autob_highres=4.0)
    g = star_table(f"{d}/o/p.star", "general"); Br = float(g["rlnBfactorUsedForSharpening"]); ver = relion_version()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7)); q = r[2]; k = slice(2, L // 2)
ax[0].plot(q[k] ** 2, np.log(u[3][k]), color=ORANGE, label="平均圖的振幅"); ax[0].plot(q[k] ** 2, np.log(r[3][k]), color=BLUE, label=r"乘上 $C_{\rm ref}$")
ax[0].plot(q[k] ** 2, .5 * np.log(radial(abs(np.fft.fftn(V) * E) ** 2, s, L)[k]), ":", color="k", lw=1.4, label="真訊號"); xx = np.array([.01, 1 / 16]); ax[0].plot(xx, r[5][0] + r[5][1] * xx, color=RED, label="10–4 Å 的直線")
ax[0].set_xlabel("$1/d^2$（1/Å²）"); ax[0].set_ylabel("振幅的自然對數"); ax[0].legend(fontsize=9); ax[0].set_ylim(np.log(u[3][k]).min() - 2, None)
ax[1].hist(raw, 9, color=ORANGE, alpha=.6, label="未加權，擬合到 3 Å"); ax[1].hist(est, 9, color=BLUE, alpha=.6, label="加權，擬合到 4 Å"); ax[1].axvline(Bt + 8, color="k", ls="--", lw=1.3, label="真值"); ax[1].set_xlabel("估計的 $B$（Å²）"); ax[1].set_yticks([]); ax[1].legend(fontsize=9, loc="upper center"); ax[1].set_ylim(0, 9)
save(fig, "guinier")
print(f"真值 {Bt+8:.0f} Å²（衰減 {Bt:.0f} 加上原子本身 8）"); print(f"第一組資料：自寫 {r[0]:.0f} ± {r[1]:.0f}，RELION {ver} {Br:.0f}（RELION 的負號表示銳化）")
print(f"24 個分子：加權 {np.mean(est):.0f}，彼此的標準差 {np.std(est):.0f}，公式的標準誤平均 {np.mean(se):.0f}；未加權擬合到 3 Å {np.mean(raw):.0f}")
print(f"同樣的分子不加衰減也不加雜訊，10–4 Å 擬合出的 B：{np.mean(own):.0f}（原子只用了 8）")
value(b=r[0], se=r[1], rel=Br, ver=ver, m=np.mean(est), sd=np.std(est), mse=np.mean(se), raw=np.mean(raw), true=Bt + 8, own=np.mean(own), net=np.mean(est) - np.mean(own))
