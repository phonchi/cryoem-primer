"""FSC 的定義、訊雜比換算，以及和 ASPIRE 的對照。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _fsc import molecule, envelope, noise_with

def fsc(A, B):
    """兩張同樣大小的密度圖，逐殼計算相關係數。"""
    L = A.shape[0]
    f = np.fft.fftfreq(L) * L
    r = np.sqrt(sum(g ** 2 for g in np.meshgrid(f, f, f, indexing="ij")))
    shell = np.rint(r).astype(int).ravel()                       # 每個係數屬於第幾殼
    FA, FB = np.fft.fftn(A).ravel(), np.fft.fftn(B).ravel()
    total = lambda v: np.bincount(shell, v)[: L // 2]            # 殼內加總
    return total((FA * FB.conj()).real) / np.sqrt(total(abs(FA) ** 2) * total(abs(FB) ** 2))

# hide
rng = np.random.default_rng(1); L, pix = 64, 1.5
V, _ = molecule(L); S = np.fft.ifftn(np.fft.fftn(V) * envelope(L, 90)).real
PN = np.full((L,) * 3, 60.0 * L ** 3 * 1e-6 * 25)
f = np.fft.fftfreq(L) * L; r = np.sqrt(sum(g ** 2 for g in np.meshgrid(f, f, f, indexing="ij"))); sh = np.rint(r).astype(int).ravel()
tot = lambda v: np.bincount(sh, v.ravel())[: L // 2]
PS = tot(abs(np.fft.fftn(S)) ** 2) / tot(np.ones_like(PN))
A, B = S + noise_with(PN, rng), S + noise_with(PN, rng)
c = fsc(A, B); full = (A + B) / 2; cref = fsc(full, S); ssnr = PS / PN.flat[0]
th = ssnr / (1 + ssnr)
from aspire.utils import FourierShellCorrelation
import logging, aspire; logging.disable(logging.WARNING)
fa = FourierShellCorrelation(A.astype(np.float64), B.astype(np.float64), pixel_size=pix)
ca = np.asarray(fa.correlations).ravel(); ra = float(np.ravel(fa.analyze_correlations(0.143))[0])
k = np.arange(L // 2) / (L * pix)
import subprocess, tempfile
from _relion import write_mrc
with tempfile.TemporaryDirectory() as d:
    write_mrc(f"{d}/a.mrc", A, pix); write_mrc(f"{d}/b.mrc", B, pix)
    subprocess.run(["e2proc3d.py", "a.mrc", "fsc.txt", "--calcfsc=b.mrc"], cwd=d, check=True, capture_output=True)
    em = np.loadtxt(f"{d}/fsc.txt")
ce = np.interp(k, em[:, 0], em[:, 1])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(k, th, color=GRAY, lw=5, alpha=.45, label="SSNR/(1+SSNR)"); ax[0].plot(k, c, color=BLUE, label="兩張半圖的 FSC")
ax[0].axhline(0, color=GRAY, lw=.8); ax[0].axhline(.143, color=GRAY, ls=":", lw=1.2); ax[0].legend(fontsize=9)
ax[1].plot(k, cref, color=GREEN, label="平均圖對真值的相關"); ax[1].plot(k, np.sqrt(np.clip(2 * c / (1 + c), 0, None)), "--", color=ORANGE, label=r"由半圖換算 $\sqrt{2\,\mathrm{FSC}/(1+\mathrm{FSC})}$")
ax[1].axhline(.5, color=GRAY, ls=":", lw=1.2); ax[1].axhline(0, color=GRAY, lw=.8); ax[1].legend(fontsize=9)
for a in ax: a.set_xlabel("空間頻率（1/Å）"); a.set_ylim(-.12, 1.03)
save(fig, "fsc_basic")
from _fsc import crossing
odd = [X[:-1, :-1, :-1] for X in (A, B)]                              # 奇數邊長：兩者的格點中心相同
do = np.abs(fsc(*odd)[1:] - np.asarray(FourierShellCorrelation(*[o.copy() for o in odd], pixel_size=pix).correlations).ravel()[:-1 if fsc(*odd).size == 31 else None][:fsc(*odd).size - 1]).max()
x = crossing(c, .143); y = crossing(cref, .5)
print(f"aspire {aspire.__version__}；殼層數 {L//2}，像素 {pix} Å")
print("殼層   頻率    SSNR   理論   FSC   ASPIRE  EMAN2")
for i in (4, 8, 12, 16, 20, 24): print(f"{i:3d}  {k[i]:.4f} {ssnr[i]:7.2f} {th[i]:6.3f} {c[i]:6.3f} {ca[i-1]:7.3f} {ce[i]:7.3f}")
print(f"最大差異（自寫第 i 殼對 ASPIRE 第 i−1 格）：{np.abs(c[1:] - ca[:-1]).max():.1e}")
print(f"把密度圖裁成 63³ 之後的最大差異：{do:.1e}")
print(f"0.143 交點：自寫（內插）{L*pix/x:.2f} Å，ASPIRE 回報 {ra:.2f} Å；對真值相關 0.5 的交點 {L*pix/y:.2f} Å")
print(f"自寫對 EMAN2 的最大差異：{np.abs(c - ce)[1:].max():.1e}")
value(eman=np.abs(c - ce)[1:].max(), odd=do, mine=L * pix / x, asp=ra, ctrue=L * pix / y, maxd=np.abs(c[1:] - ca[:-1]).max(), s16=ssnr[16], t16=th[16], f16=c[16], ver=str(aspire.__version__))
