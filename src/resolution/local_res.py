"""局部解析度：移動視窗 FSC，並和 RELION 對照。"""
import os
import tempfile
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY
from _fsc import molecule, envelope, noise_with, shells, fsc, crossing
from _relion import relion, write_mrc, read_mrc

def local_resolution(A, B, centers, radius, edge, pixel, t=0.5):
    """每個中心套一顆柔邊球，算兩半的 FSC，回報掉到 t 以下的位置（Å）。"""
    L = A.shape[0]; s = shells(L); x = np.arange(L) - L // 2; out = []
    Z, Y, X = np.meshgrid(x, x, x, indexing="ij")
    for z, y, u in centers:
        r = np.sqrt((Z - z) ** 2 + (Y - y) ** 2 + (X - u) ** 2)
        w = .5 + .5 * np.cos(np.pi * np.clip((r - radius) / edge, 0, 1))
        out.append(L * pixel / crossing(fsc(A * w, B * w, s), t, 2))
    return np.array(out)

# hide
rng = np.random.default_rng(7); L, pix = 64, 1.5; V, _ = molecule(L, 700, rad=.32, anisotropy=(1, .75, .6)); x = np.arange(L) - L // 2
FV = np.fft.fftn(V); h = 1 / (1 + np.exp(-x / 2.0))[None, None, :]        # 左半清楚、右半模糊
bl = lambda B: np.fft.ifftn(FV * envelope(L, B)).real
S = bl(40) * (1 - h) + bl(260) * h; PN = np.full((L,) * 3, 260.0); A, B = S + noise_with(PN, rng), S + noise_with(PN, rng)
xs = np.arange(-20, 21, 5); cen = [(0, y, u) for y in (-4, 4) for u in xs]
loc = {R: local_resolution(A, B, cen, R, 5, pix).reshape(2, -1) for R in (4, 9)}
glob = L * pix / crossing(fsc(A, B), .5); std = {}
S2 = [local_resolution(S + noise_with(PN, rng), S + noise_with(PN, rng), [(0, 0, -12)], R, 5, pix)[0] for R in (4, 9) for _ in range(12)]; S2 = np.array(S2).reshape(2, 12)
with tempfile.TemporaryDirectory() as d:
    write_mrc(f"{d}/h1.mrc", A, pix); write_mrc(f"{d}/h2.mrc", B, pix); os.mkdir(f"{d}/o")
    relion("postprocess", d, i="h1.mrc", i2="h2.mrc", o="o/p", angpix=pix, locres=True, locres_sampling=15, locres_maskrad=13.5, locres_edgwidth=7.5, locres_randomize_at=12, locres_minres=30, adhoc_bfac=0)
    q = [f for f in os.listdir(f"{d}/o") if f.endswith("locres.mrc")]; R_ = read_mrc(f"{d}/o/{q[0]}")
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [.8, 1.05, 1.5], "wspace": .12})
show(ax[0], ((A + B) / 2)[L // 2], "平均圖的切面")
im = ax[1].imshow(np.where(bl(60)[L // 2] > .12 * bl(60).max(), R_[L // 2], np.nan), cmap="viridis_r", vmin=3.5, vmax=9); ax[1].set_axis_off(); ax[1].set_title("RELION 局部解析度（Å）"); fig.colorbar(im, ax=ax[1], shrink=.8)
for R, c in ((4, ORANGE), (9, BLUE)): ax[2].plot(xs * pix, loc[R].mean(0), "o-", color=c, label=f"視窗半徑 {R*pix:.0f} Å")
ax[2].axhline(glob, color=GRAY, ls="--", label="整體 FSC"); ax[2].set_xlabel("水平位置（Å）"); ax[2].set_title("自寫的移動視窗 FSC（Å，門檻 0.5）"); ax[2].legend(fontsize=9); ax[2].invert_yaxis()
save(fig, "local_res")
print("水平位置（Å）", xs * pix); print("視窗半徑 13.5 Å：", np.round(loc[9].mean(0), 1)); print("視窗半徑  6 Å：", np.round(loc[4].mean(0), 1))
print(f"整體 0.5 解析度 {glob:.1f} Å；同一位置重複 12 次的標準差：小視窗 {S2[0].std():.2f} Å，大視窗 {S2[1].std():.2f} Å")
pr = R_[L // 2, L // 2]; print("RELION 沿中線：", np.round(pr[xs + L // 2], 1))
value(glob=glob, left=loc[9].mean(0)[1], right=loc[9].mean(0)[-2], s4=S2[0].std(), s9=S2[1].std(), rl=pr[xs[1] + L // 2], rr=pr[xs[-2] + L // 2])
