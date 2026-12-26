"""用 RELION 擷取粒子，並核對背景正規化。"""
import tempfile
from pathlib import Path
import mrcfile
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE
from _movie import specimen
from _relion import relion, version

def normalize(box, radius):
    """以圓外像素為背景：扣掉擬合的斜面，再除以殘差標準差。"""
    n = len(box); g = np.arange(n) - n // 2; X, Y = np.meshgrid(g, g)
    bg = X ** 2 + Y ** 2 > radius ** 2
    A = np.stack([X, Y, np.ones_like(X)], -1).astype(float)
    ramp = A @ np.linalg.lstsq(A[bg], box[bg], rcond=None)[0]
    r = box - ramp
    return r / r[bg].std(), bg

# hide
rng = np.random.default_rng(5)
L, px, b, rad = 512, 2.0, 64, 24
clean, xy = specimen(L, 60, rng, pixel=px, ice=0.05)
xy = xy[np.all((xy >= b // 2) & (xy <= L - b // 2), 1)]
X, Y = np.meshgrid(np.arange(L) / L - .5, np.arange(L) / L - .5)
mic = (40 + 25 * X - 15 * Y + (3 + 2 * X) * (0.45 * clean + rng.normal(size=(L, L)))).astype(np.float32)   # 亮度與對比隨冰厚改變
with tempfile.TemporaryDirectory() as d:
    d = Path(d); ver = version(d); (d / "Micrographs").mkdir(); mrcfile.write(d / "Micrographs/m1.mrc", mic, voxel_size=px)
    (d / "mics.star").write_text("data_optics\n\nloop_\n_rlnOpticsGroupName\n_rlnOpticsGroup\n_rlnMicrographPixelSize\n_rlnVoltage\n_rlnSphericalAberration\n_rlnAmplitudeContrast\n"
                                 f"og1 1 {px} 300 2.7 0.1\n\ndata_micrographs\n\nloop_\n_rlnMicrographName\n_rlnOpticsGroup\nMicrographs/m1.mrc 1\n")
    (d / "Picks/Micrographs").mkdir(parents=True)
    (d / "Picks/Micrographs/m1_pick.star").write_text("data_\n\nloop_\n_rlnCoordinateX\n_rlnCoordinateY\n" + "".join(f"{x} {y}\n" for x, y in xy))
    relion("relion_preprocess", "--i", "mics.star", "--coord_dir", "Picks/", "--coord_suffix", "_pick.star", "--part_star", "Extract/particles.star", "--part_dir", "Extract/",
           "--extract", "--extract_size", b, "--norm", "--bg_radius", rad, cwd=d)
    stk = mrcfile.read(next((d / "Extract").rglob("*.mrcs")))
raw = np.stack([mic[y - b // 2:y + b // 2, x - b // 2:x + b // 2] for x, y in xy])
mine = np.stack([normalize(r, rad)[0] for r in raw]); bg = normalize(raw[0], rad)[1]
cc = [np.corrcoef(m.ravel(), s.ravel())[0, 1] for m, s in zip(mine, stk)]
print(f"RELION {ver}：擷取 {len(stk)} 顆，方框 {stk.shape[1]}×{stk.shape[2]}")
print(f"擷取前背景平均 {raw[:, bg].mean(1).min():.1f} 到 {raw[:, bg].mean(1).max():.1f}，標準差 {raw[:, bg].std(1).min():.2f} 到 {raw[:, bg].std(1).max():.2f}")
print(f"正規化後（RELION）背景平均的絕對值最大 {np.abs(stk[:, bg].mean(1)).max():.3f}，標準差 {stk[:, bg].std(1).min():.3f} 到 {stk[:, bg].std(1).max():.3f}")
print(f"與自寫版的像素差（均方根）{np.sqrt(np.mean((mine - stk) ** 2)):.4f}，相關係數最小 {min(cc):.5f}")
o = np.argsort(xy[:, 0]); pick = o[np.linspace(1, len(o) - 2, 4).astype(int)]
fig, ax = plt.subplots(2, 4, figsize=(8, 4.1))
for j, i in enumerate(pick):
    show(ax[0, j], raw[i], f"x = {xy[i, 0]}", vmin=raw.min(), vmax=raw.max()); show(ax[1, j], stk[i], "", vmin=-3.5, vmax=4)
ax[0, 0].set_ylabel("擷取"); ax[1, 0].set_ylabel("正規化")
save(fig, "relion_extract")
value(ver=ver, n=len(stk), m0=raw[:, bg].mean(1).min(), m1=raw[:, bg].mean(1).max(), s0=raw[:, bg].std(1).min(), s1=raw[:, bg].std(1).max(), diff=np.sqrt(np.mean((mine - stk) ** 2)), cc=min(cc))
