"""不同離焦的影像怎麼平均：直接平均、翻正相位、Wiener 型加權。"""
import numpy as np

def class_average(Yh, H, w, s2, tau2):
    """Yh：已擺正影像的 Fourier 係數；H：各自的 CTF；w：後驗權重。"""
    w = w[:, None, None]
    return np.sum(w * H * Yh, 0) / (np.sum(w * H ** 2, 0) + s2 / tau2)

# hide
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, GRAY
from _cl import PART
from _spa import add_noise, ctf, project, random_rotations
rng = np.random.default_rng(2); L, n = 64, 100; a = project(random_rotations(1, np.random.default_rng(7)), L, **{k: v * (1.2 if k == "centers" else .8) for k, v in PART.items()})[0]
df = rng.uniform(1.0, 2.5, n); H = np.array([ctf(L, d, pixel=3.0) for d in df]); X = np.real(np.fft.ifft2(np.fft.fft2(a) * H)); Y, sig = add_noise(X, .1, rng); Yh = np.fft.fft2(Y); ah = np.fft.fft2(a); s2 = sig ** 2 * L * L
f = np.hypot(*np.meshgrid(np.fft.fftfreq(L), np.fft.fftfreq(L))); sh = np.round(f * L).astype(int); ps = np.bincount(sh.ravel(), (np.abs(ah) ** 2).ravel()) / np.bincount(sh.ravel()); tau2 = ps[sh]
E = {"直接平均": Yh.mean(0), "翻正相位": (np.sign(H) * Yh).mean(0), "Wiener 型": class_average(Yh, H, np.ones(n), s2, tau2)}
def frc(u, v): b = lambda x: np.bincount(sh.ravel(), x.ravel())[:L // 2]; return b(np.real(u * v.conj())) / np.sqrt(b(np.abs(u) ** 2) * b(np.abs(v) ** 2))
err = {k: np.linalg.norm(v - ah) / np.linalg.norm(ah) for k, v in E.items()}
print(f"{n} 張影像，離焦 1.0–2.5 µm，SNR 0.1"); [print(f"{k:<8} 和真投影的相關 {np.corrcoef(np.real(np.fft.ifft2(v)).ravel(), a.ravel())[0, 1]:.2f}，相對誤差 {err[k]:.2f}") for k, v in E.items()]
value(**{f"c{i}": np.corrcoef(np.real(np.fft.ifft2(v)).ravel(), a.ravel())[0, 1] for i, v in enumerate(E.values())}, **{f"e{i}": v for i, v in enumerate(err.values())})
fig, ax = plt.subplots(1, 6, figsize=(10.5, 2.3), width_ratios=[1] * 5 + [1.6]); show(ax[0], a, "真投影"); show(ax[1], Y[0], "一張影像")
for q, (k, v), c in zip(ax[2:5], E.items(), (GRAY, ORANGE, GREEN)): show(q, np.real(np.fft.ifft2(v)), k); ax[5].plot(np.arange(L // 2) / L / 3, frc(v, ah), color=c, label=k, lw=1.5)
ax[5].set_xlabel("空間頻率（1/Å）"); ax[5].set_title("和真投影的 FRC"); ax[5].legend(fontsize=8); save(fig, "ctfavg")
