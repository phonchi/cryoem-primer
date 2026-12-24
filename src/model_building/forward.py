"""用 gemmi 由原子座標算電子散射密度，和高斯近似比較。"""
import gemmi
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY
from _mol import chain, atoms, density, freq2, shells, radial, fsc, corr

L, pix, B = 64, 1.0, 40.0; rng = np.random.default_rng(1); x = atoms(chain(100, rng), rng); el = np.array(["C", "N", "O", "C"])[np.arange(len(x)) % 4]
st = gemmi.Structure(); st.cell = gemmi.UnitCell(*[L * pix] * 3, 90, 90, 90); st.spacegroup_hm = "P 1"
model, ch, r = gemmi.Model("1"), gemmi.Chain("A"), gemmi.Residue(); r.name = "UNK"
for i, p in enumerate(x):
    a = gemmi.Atom(); a.name, a.element, a.b_iso, a.occ = f"X{i}", gemmi.Element(el[i]), B, 1.0
    a.pos = gemmi.Position(*(p + L * pix / 2)); r.add_atom(a)               # gemmi 的原點在盒子角落
ch.add_residue(r); model.add_chain(ch); st.add_model(model)
dc = gemmi.DensityCalculatorE(); dc.d_min, dc.rate = 2.0 * pix, 1.0
dc.grid.set_size(L, L, L); dc.grid.set_unit_cell(st.cell); dc.set_refmac_compatible_blur(st[0]); dc.put_model_density_on_grid(st[0])
G = np.array(dc.grid, copy=True).transpose(2, 1, 0)                         # (x, y, z) 轉成 V[z, y, x]
G = np.fft.ifftn(np.fft.fftn(G) * np.exp(dc.blur * freq2(L, pix) / 4)).real if dc.blur else G
# hide
P = density(x, L, pix, B); P2 = density(x, L, pix, B + 25); s = shells(L); q = np.arange(1, L // 2) / (L * pix); FG, FP = np.fft.fftn(G), np.fft.fftn(P); c = fsc(FG, FP, s, L); lam = np.exp(-B * q ** 2 / 4)
AG, AP = (np.sqrt(radial(abs(F) ** 2, s, L)) for F in (FG, FP)); k = slice(1, L // 2); ratio = AG[k] / AP[k]; ratio /= ratio[0]; use = (q > .1) & (q < .35); extra = -4 * np.polyfit(q[use] ** 2, np.log(ratio[use]), 1)[0]
fig, ax = plt.subplots(1, 4, figsize=(12, 3), gridspec_kw={"width_ratios": [1, 1, 1.4, 1.4]}); show(ax[0], G[L // 2], "電子散射因子"); show(ax[1], P[L // 2], "常數散射因子"); ax[2].plot(q, ratio, color=BLUE); ax[2].set_title("振幅比（低頻設為 1）"); ax[2].set_xlabel("頻率（1/Å）"); ax[3].plot(q, c[1:], color=ORANGE); ax[3].set_ylim(.9, 1.005); ax[3].set_title("兩張圖的 FSC"); ax[3].set_xlabel("頻率（1/Å）")
save(fig, "forward"); print(f"gemmi {gemmi.__version__}；密度相關 {corr(G, P):.3f}，把高斯的 B 加上 25 之後 {corr(G, P2):.3f}"); print(f"散射因子的下降約等於再加 B = {extra:.0f} Å²；FSC 在 0.1–0.35 Å⁻¹ 最低 {c[1:][use].min():.3f}")
value(ver=gemmi.__version__, c=corr(G, P), c2=corr(G, P2), extra=extra, fmin=c[1:][use].min())
