"""小型的 auto-refine：兩半獨立、由 FSC 決定收縮、先全域再局部。"""
import numpy as np
from _spa import random_rotations, volume
from _ops import angle, disc, fsc, ft2, images, molecule, register, shell_filter, so3_grid, solve
from _ab import Data, weights
from _ref import local_search
from _lab import plt, show, steps, value, BLUE, ORANGE, GREEN, GRAY

rng = np.random.default_rng(2)
L, n = 32, 1000; mol = molecule(); V = volume(L, *mol); R = random_rotations(n, rng); X = images(R, L, mol)
sigma = np.sqrt(X.var() / 0.5); y = X + rng.normal(scale=sigma, size=X.shape); Y = ft2(y) * disc(L)
data = Data(y, sigma, 11, 48); halves = [np.arange(0, n, 2), np.arange(1, n, 2)]
start = shell_filter(V, (np.arange(16) <= 3) * 1.0)                      # 初始模型：只留第 3 殼以內
D = 0.5 * n * L / (2 * np.maximum(np.arange(16), 0.5))                   # 一半資料的精度

def band_from_fsc(F, thr=0.143):
    """FSC 第一次低於門檻的殼；下一輪比對用到再多 2 殼。"""
    low = np.nonzero(F[1:] < thr)[0]; return int(low[0]) if len(low) else 15

# (方式, 角度間隔)：全域格點兩輪，之後局部搜尋逐輪縮小
schedule = [("global", 15)] * 2 + [("global", 7.5)] * 2 + [("local", s) for s in (4, 4, 2, 2, 1)]
refs, est, kmax, history = [start, start], np.zeros((n, 3, 3)), 4, []
for it, (mode, step) in enumerate(schedule):
    for h, idx in enumerate(halves):                                     # 兩半只用自己的參考
        if mode == "global":
            G = so3_grid(2 if step == 15 else 4, 48); w = weights(refs[h], data, idx, G, min(kmax, 11))
            est[idx] = G.reshape(-1, 3, 3)[w.reshape(len(idx), -1).argmax(1)]
        else:
            est[idx] = local_search(refs[h], Y[idx], est[idx], step, kmax)
    maps = [solve(Y[i], est[i], lam=1.0 * L, iters=20) for i in halves]
    F = np.clip(fsc(*maps), 1e-3, 0.999); snr = F / (1 - F)               # 一半資料的 SSNR
    refs = [shell_filter(m, snr / (snr + 1)) for m in maps]              # 等於以 τ² = SSNR·σ²/D 收縮
    kmax = min(band_from_fsc(F) + 2, 15)
    history.append((mode, step, kmax, est.copy(), F, maps))

# hide
truth = shell_filter(V, np.ones(16)); frames, errs, res = [], [], []
for it, (mode, step, km, E, F, maps) in enumerate(history):
    e = np.median(np.concatenate([angle(register(E[i], R[i])[0], R[i]) for i in halves])); errs.append(e); res.append(band_from_fsc(F)); m = 0.5 * (maps[0] + maps[1]); Ft = fsc(m, V)
    fig, ax = plt.subplots(1, 4, figsize=(11, 2.8), gridspec_kw={"width_ratios": [1, 1, 1.35, 1.35]})
    show(ax[0], truth[16], "真值", vmin=-.15 * truth.max(), vmax=truth[16].max()); Fc = np.clip(F, 0, 1); show(ax[1], shell_filter(m, 2 * Fc / (1 + Fc))[16], f"第 {it + 1} 輪", vmin=-.15 * truth.max(), vmax=truth[16].max())
    for (_, _, _, _, f, _) in history[:it]: ax[2].plot(range(1, 16), f[1:], color=GRAY, lw=.8, alpha=.5)
    ax[2].plot(range(1, 16), F[1:], color=BLUE, label="兩半之間"); ax[2].plot(range(1, 16), np.clip(Ft[1:], 0, 1) ** 2, ":", color=GREEN, label="與真值的 FSC²"); ax[2].axhline(.143, color=GRAY, lw=.8, ls="--"); ax[2].set_ylim(-.1, 1.05); ax[2].legend(fontsize=8); ax[2].set_xlabel("頻率殼層"); ax[2].set_title("FSC")
    ax[3].semilogy(range(1, it + 2), errs, "o-", color=ORANGE); ax[3].set_xlim(.5, len(history) + .5); ax[3].set_ylim(.8, 30); ax[3].set_title("角度誤差中位數（度）"); ax[3].set_xlabel("輪次"); ax[3].set_yticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    frames.append((fig, f"第 {it + 1} 輪：{'全域' if mode == 'global' else '局部'}搜尋，間隔 {step}°。角度誤差 {e:.1f}°，兩半的 FSC 在第 {res[-1]} 殼之後低於 0.143。", [2, 3] if mode == "global" else [4, 5]))
print("輪　方式　　間隔　誤差（度）　FSC 0.143 的殼"); [print(f"{i + 1:2d}　{h[0]:<6s}　{h[1]:>4}　　{e:5.2f}　　　{r}") for i, (h, e, r) in enumerate(zip(history, errs, res))]
value(e1=errs[0], e4=errs[3], e9=errs[-1], r1=res[0], r4=res[3], r9=res[-1])
steps("refine-steps", frames, """
    # Refine(影像, 初始模型, 門檻)
    把影像隨機分成兩半，之後互不交換資訊
    repeat
      對兩半分別：用自己的參考，全域搜尋或在目前角度附近局部搜尋
      間隔夠小時改用局部搜尋；進步停滯就把間隔減半
      對兩半分別：由目前角度重建
      SSNR ← FSC/(1−FSC)；參考 ← 重建 × SSNR/(SSNR+1)
      下一輪比對的最高頻率 ← FSC 降到門檻的殼 + 餘裕
    until 角度間隔已小於估計的角度誤差，且 FSC 不再改善
    合併兩半，做最後一次重建
    """)
