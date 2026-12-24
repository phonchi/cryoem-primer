"""用 ASPIRE 產生同一批影像，與共用模擬器比對。"""
import logging
logging.disable(logging.WARNING)
import numpy as np
import aspire
from aspire.noise import WhiteNoiseAdder
from aspire.operators import CTFFilter
from aspire.source import Simulation
from aspire.utils import Rotation
from aspire.volume import Volume
from _lab import plt, save, show, value
from _spa import volume, project, ctf, apply_ctf

L, n, pixel = 48, 200, 3.0
rng = np.random.default_rng(2)
V = volume(L)                                            # 陣列順序 [z, y, x]
angles = np.column_stack([rng.uniform(0, 2 * np.pi, n), np.arccos(rng.uniform(-1, 1, n)), rng.uniform(0, 2 * np.pi, n)])
offsets = rng.normal(scale=1.5, size=(n, 2))
defocus = np.array([1.2, 1.8, 2.4]); idx = rng.integers(0, 3, n)

src = Simulation(L=L, n=n, vols=Volume(V, pixel_size=pixel), angles=angles, offsets=-offsets,   # ASPIRE 的 offsets 是「移回中心」的量
 amplitudes=np.ones(n),
                 unique_filters=[CTFFilter(voltage=300, defocus_u=u * 1e4, defocus_v=u * 1e4, Cs=2.7, alpha=0.1) for u in defocus],
                 filter_indices=idx, noise_adder=WhiteNoiseAdder.from_snr(0.1, seed=2), dtype=np.float64)
clean, noisy = src.clean_images[:].asnumpy(), src.images[:].asnumpy()

R = np.transpose(Rotation.from_euler(angles).matrices, (0, 2, 1))     # ASPIRE 的矩陣是本站 R 的轉置
H = np.stack([ctf(L, u, pixel, B=0) for u in defocus])[idx]
mine = apply_ctf(project(R, L, shifts=offsets), H) / L                # ASPIRE 的投影多除以 L
err = np.linalg.norm(clean - mine) / np.linalg.norm(mine)
print(f"ASPIRE {aspire.__version__}：{n} 張影像，相對誤差 {err:.2e}")
nv = (noisy - clean).var(); disk = np.hypot(*np.meshgrid(np.arange(L) - L // 2, np.arange(L) - L // 2)) < L // 2
print(f"設定 SNR 0.1；內切圓內的訊號均方／雜訊變異 {(clean[:, disk] ** 2).mean() / nv:.3f}，整張影像的訊號變異／雜訊變異 {clean.var() / nv:.3f}")
# hide
value(err=err, snr=clean.var() / nv, ms=(clean[:, disk] ** 2).mean() / nv, wrong=np.corrcoef(apply_ctf(project(np.transpose(R, (0, 2, 1)), L, shifts=offsets), H).ravel(), clean.ravel())[0, 1])
fig, ax = plt.subplots(2, 5, figsize=(10, 4.3))
for c in range(5):
    show(ax[0, c], clean[c], "ASPIRE" if c == 0 else ""); show(ax[1, c], mine[c], "共用模擬器" if c == 0 else "")
save(fig, "aspire_sim")
