"""從電子波算強度：弱相位近似在多大的相位內成立？"""
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, RED
from _spa import project, random_rotations

L, px, lam, Cs = 128, 2.0, 0.01969, 2.7e7                    # 像素與波長單位 Å
p = project(random_rotations(1, np.random.default_rng(2)), L)[0]; p = p / p.max()
f = np.fft.fftfreq(L, px); s2 = f[None] ** 2 + f[:, None] ** 2

def chi(dz):
    """透鏡的額外相位（欠焦為正，單位 Å）。"""
    return np.pi * lam * dz * s2 - 0.5 * np.pi * Cs * lam ** 3 * s2 ** 2

def intensity(phase, dz):
    """完整的波：exp(iφ) 經過透鏡 exp(iχ)，取絕對值平方。"""
    return np.abs(np.fft.ifft2(np.fft.fft2(np.exp(1j * phase)) * np.exp(1j * chi(dz)))) ** 2

def linear(phase, dz):
    """弱相位近似：1 + F⁻¹{ -2 sin χ · F φ }。"""
    return 1 + np.real(np.fft.ifft2(-2 * np.sin(chi(dz)) * np.fft.fft2(phase)))

print("最大相位 (rad)   正焦對比    1.5 µm 欠焦對比   線性模型的相對誤差")
for a in (0.01, 0.05, 0.2, 1.0):
    I0, I, J = intensity(a * p, 0.0), intensity(a * p, 1.5e4), linear(a * p, 1.5e4)
    err = np.linalg.norm(I - J) / np.linalg.norm(I - 1)
    print(f"{a:10.2f} {I0.std():15.2e} {I.std():15.2e} {err:18.3f}")
# hide
    value(**{f"e{int(a*100)}": err, f"c{int(a*100)}": I.std(), f"f{int(a*100)}": I0.std()})
# show
# hide
fig, ax = plt.subplots(1, 4, figsize=(10.5, 2.8))
show(ax[0], .05 * p, "相位 φ（最大 0.05 rad）")
v = dict(vmin=.93, vmax=1.07)
show(ax[1], intensity(.05 * p, 0.0), "正焦的強度", **v); show(ax[2], intensity(.05 * p, 1.5e4), "欠焦 1.5 µm 的強度", **v)
aa = np.logspace(-2, .3, 14); e = [np.linalg.norm(intensity(a * p, 1.5e4) - linear(a * p, 1.5e4)) / np.linalg.norm(intensity(a * p, 1.5e4) - 1) for a in aa]
ax[3].loglog(aa, e, "o-", color=BLUE, ms=4); ax[3].set_xlabel("最大相位（rad）"); ax[3].set_title("線性模型的相對誤差")
save(fig, "wpoa")
