"""類別平均的 FRC：能說明訊雜比，不能說明類別裡只有一種影像。"""
import numpy as np

def frc(a, b):
    """兩張影像在每個頻率圓環上的相關。"""
    L = len(a); f = np.fft.fftfreq(L) * L; ring = np.round(np.hypot(*np.meshgrid(f, f))).astype(int).ravel()
    A, B = np.fft.fft2(a).ravel(), np.fft.fft2(b).ravel(); s = lambda v: np.bincount(ring, v)[:L // 2]
    return s(np.real(A * B.conj())) / np.sqrt(s(np.abs(A) ** 2) * s(np.abs(B) ** 2))

def half_frc(Y, rng):
    p = rng.permutation(len(Y)); h = len(Y) // 2
    return frc(Y[p[:h]].mean(0), Y[p[h:]].mean(0))

# hide
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY
from _cl import PART
from _spa import project, random_rotations
rng = np.random.default_rng(0); L, n = 48, 200; T = project(random_rotations(5, np.random.default_rng(7)), L, **PART); s = np.sqrt(T.var() / .1); noise = lambda: rng.normal(scale=s, size=(n, L, L))
one = T[0] + noise(); mix = T[[0, 4]][rng.integers(0, 2, n)] + noise(); few = one[:20]; C = {"單一方向，200 張": one, "兩個方向混合，200 張": mix, "單一方向，20 張": few}
F = {k: np.mean([half_frc(v, rng) for _ in range(20)], 0) for k, v in C.items()}; x = np.arange(L // 2) / L
for k, v in F.items(): print(f"{k:<14} 頻率 0.10、0.15、0.20 的 FRC：" + " ".join(f"{np.interp(q, x, v):.2f}" for q in (.1, .15, .2)))
value(o=np.interp(.15, x, F["單一方向，200 張"]), m=np.interp(.15, x, F["兩個方向混合，200 張"]), f=np.interp(.15, x, F["單一方向，20 張"]))
fig, ax = plt.subplots(1, 4, figsize=(9.2, 2.5), width_ratios=[1, 1, 1, 1.7])
for a, (k, v) in zip(ax, C.items()): show(a, v.mean(0), k)
for (k, v), c in zip(F.items(), (BLUE, ORANGE, GRAY)): ax[3].plot(x, v, color=c, label=k)
ax[3].set_xlabel("空間頻率（像素⁻¹）"); ax[3].set_title("兩半平均的 FRC"); ax[3].legend(fontsize=8); save(fig, "classfrc")
