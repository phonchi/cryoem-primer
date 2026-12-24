"""遮罩變緊的影響與相位隨機化校正：自寫版本對 RELION。"""
import os
import tempfile
import numpy as np
from _lab import plt, save, show, value, BLUE, ORANGE, GREEN, RED, GRAY
from _fsc import molecule, envelope, noise_with, shells, fsc, crossing
from _relion import relion, relion_version, write_mrc, read_mrc, star_table

def randomize_phases(X, s, start, rng):
    """第 start 殼以後換成隨機相位；取自實數雜訊的相位，所以仍滿足 Friedel 對稱。"""
    F, N = np.fft.fftn(X), np.fft.fftn(rng.normal(size=X.shape))
    return np.fft.ifftn(np.where(s >= start, abs(F) * N / abs(N), F)).real

def corrected_fsc(A, B, m, s, start, rng):
    masked = fsc(A * m, B * m, s)
    rand = fsc(randomize_phases(A, s, start, rng) * m, randomize_phases(B, s, start, rng) * m, s)
    true = np.where(np.arange(len(masked)) < start + 2, masked, (masked - rand) / np.maximum(1 - rand, 1e-9))
    return masked, rand, true

# hide
rng = np.random.default_rng(6); L, pix = 64, 1.5; s = shells(L)
V, _ = molecule(L, 500, rad=.25); S = np.fft.ifftn(np.fft.fftn(V) * envelope(L, 110)).real
PN = np.full((L,) * 3, 4.0 * L ** 3 * 1e-3); A, B = S + noise_with(PN, rng), S + noise_with(PN, rng)
r = np.arange(L // 2); k = r / (L * pix); raw = fsc(A, B, s); start = int(np.argmax(raw < .8))
PS = np.bincount(s.ravel(), (abs(np.fft.fftn(S)) ** 2).ravel())[: L // 2] / np.bincount(s.ravel())[: L // 2]
res = {}; txt = []
with tempfile.TemporaryDirectory() as d:
    write_mrc(f"{d}/half1.mrc", A, pix); write_mrc(f"{d}/half2.mrc", B, pix); lp = np.fft.ifftn(np.fft.fftn((A + B) / 2) * np.exp(-.5 * (s / 5.) ** 2)).real
    write_mrc(f"{d}/low.mrc", lp, pix); t = .12 * lp.max(); tight = 0.30 * lp.max()
    S8 = np.fft.ifftn(np.fft.fftn((A + B) / 2) * (s < start + 2)).real; write_mrc(f"{d}/sharpish.mrc", S8, pix)
    relion("mask_create", d, i="low.mrc", o="wide.mrc", ini_threshold=t, extend_inimask=3, width_soft_edge=6)
    relion("mask_create", d, i="sharpish.mrc", o="tight.mrc", ini_threshold=.22 * S8.max(), extend_inimask=0, width_soft_edge=0)
    for name in ("wide", "tight"):
        m = read_mrc(f"{d}/{name}.mrc")
        own = corrected_fsc(A, B, m, s, start, np.random.default_rng(1))
        os.mkdir(f"{d}/{name}"); log = relion("postprocess", d, i="half1.mrc", i2="half2.mrc", mask=f"{name}.mrc", o=f"{name}/post", angpix=pix, force_mask=True, randomize_at_A=L * pix / start, adhoc_bfac=0)
        t_ = star_table(f"{d}/{name}/post.star", "fsc"); g = star_table(f"{d}/{name}/post.star", "general")
        ideal = PS / (PS + PN.flat[0] * np.mean(m ** 2)); res[name] = (m, own, t_, g, ideal)
ver = relion_version()
fig, ax = plt.subplots(2, 3, figsize=(11, 6.2), gridspec_kw={"width_ratios": [.62, 1, 1]})
for i, (name, lab) in enumerate((("wide", "寬鬆柔邊"), ("tight", "緊貼硬邊"))):
    m, (fm, fr, ft), T, g, ideal = res[name]
    show(ax[i, 0], m[L // 2], f"{lab}遮罩（占 {m.mean():.1%}）")
    ax[i, 1].plot(k, raw, color=GRAY, label="未遮罩"); ax[i, 1].plot(k, fm, color=ORANGE, label="遮罩後"); ax[i, 1].plot(k[start:], fr[start:], color=RED, label="相位隨機化"); ax[i, 1].plot(k, ft, color=BLUE, label="校正後"); ax[i, 1].plot(k, ideal, "k:", lw=1.4, label="理想值"); ax[i, 1].set_title("自寫版本")
    ax[i, 2].plot(k, T["rlnFourierShellCorrelationMaskedMaps"][: L // 2], color=ORANGE); ax[i, 2].plot(k[start:], T["rlnCorrectedFourierShellCorrelationPhaseRandomizedMaskedMaps"][start: L // 2], color=RED); ax[i, 2].plot(k, T["rlnFourierShellCorrelationCorrected"][: L // 2], color=BLUE); ax[i, 2].plot(k, ideal, "k:", lw=1.4); ax[i, 2].set_title("RELION")
    for a in ax[i, 1:]: a.set_ylim(-.15, 1.05); a.axhline(.143, color=GRAY, lw=1, ls=":"); a.axvline(k[start], color=GRAY, lw=.7)
ax[0, 1].legend(fontsize=8); [a.set_xlabel("空間頻率（1/Å）") for a in ax[1, 1:]]
save(fig, "mask_relion")
print(f"RELION {ver}；從第 {start} 殼（{L*pix/start:.1f} Å）開始隨機化"); res_ = lambda c: L * pix / crossing(c, .143)
vals = dict(ver=ver, raw=res_(raw), start=L * pix / start)
for name in res:
    m, own, T, g, ideal = res[name]; rel = float(g["rlnFinalResolution"])
    print(f"{name}：0.143 解析度 遮罩後 {res_(own[0]):.2f} Å，校正後 {res_(own[2]):.2f} Å，RELION {rel:.2f} Å，理想 {res_(ideal):.2f} Å；隨機化 FSC 在 {start+3}–{start+8} 殼平均 {own[1][start+3:start+9].mean():.3f}")
    vals |= {f"{name}_m": res_(own[0]), f"{name}_c": res_(own[2]), f"{name}_r": rel, f"{name}_i": res_(ideal), f"{name}_n": own[1][start + 3:start + 9].mean(), f"{name}_v": m.mean()}
    q = np.abs(own[0] - T["rlnFourierShellCorrelationMaskedMaps"][: L // 2])[1:]; print(f"  遮罩後 FSC 自寫對 RELION 的最大差：{q.max():.4f}"); vals[f"{name}_d"] = q.max()
value(**vals)
