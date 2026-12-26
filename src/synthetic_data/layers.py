"""把成像模型一層一層疊上去，並核對兩種等價的寫法。"""
import numpy as np
from _data import L, PIX, VERSION, make
from _ops import ft2
from _pipe import half_plane, phase, slices
from _lab import plt, save, show, value

d = make(n=300); Y, H, R, t, z = ft2(d["clean"]), d["H"], d["R"], d["t"], d["z"]
m = half_plane(L, L // 2 - 1); ok = z == 0
mine = slices(d["V"][0], R[ok], m) * H[ok][:, m]                            # Fourier 切片 × CTF
theirs = (Y * phase(t, L))[ok][:, m]                                        # ASPIRE 的實空間投影、平移、濾波，再乘回相位
rel = np.linalg.norm(mine - theirs) / np.linalg.norm(theirs)
wrong = {"旋轉矩陣忘記轉置": (slices(d["V"][0], R[ok].transpose(0, 2, 1), m) * H[ok][:, m], theirs), "位移正負號相反": (mine, (Y * phase(-t, L))[ok][:, m]), "CTF 正負號相反": (-mine, theirs)}
cc = {k: np.vdot(a, b).real / np.linalg.norm(a) / np.linalg.norm(b) for k, (a, b) in wrong.items()}
# hide
s = d["src"]; pick = [np.flatnonzero(z == k)[j] for k, j in ((0, 0), (1, 0), (2, 0), (3, 0))]; proj = s.projections[:].asnumpy(); shifted = np.stack([np.fft.ifft2(np.fft.fft2(p) * np.exp(-2j * np.pi * (np.fft.fftfreq(L)[None] * a[0] + np.fft.fftfreq(L)[:, None] * a[1]))).real for p, a in zip(proj, t)])
rows = (("投影", proj), ("＋平移", shifted), ("＋CTF", d["clean"]), ("＋有色雜訊", d["y"])); fig, ax = plt.subplots(4, 4, figsize=(7.4, 7.6))
for i, (n, I) in enumerate(rows):
    for j, k in enumerate(pick): show(ax[i, j], I[k], ("構形 A", "構形 B", "空框", "聚集體")[j] if i == 0 else "")
    ax[i, 0].set_ylabel(n, fontsize=11)
save(fig, "layers"); print(f"ASPIRE {VERSION}；{ok.sum()} 張構形 A 的影像，兩種寫法的相對差異 {rel:.1e}"); [print(f"  {k}：相關 {v:+.3f}") for k, v in cc.items()]; print("各類張數", np.bincount(z).tolist()); value(ver=VERSION, rel=rel, r=cc["旋轉矩陣忘記轉置"], s=cc["位移正負號相反"], c=cc["CTF 正負號相反"])
