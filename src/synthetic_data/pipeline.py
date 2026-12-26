"""從 1,500 張影像走到兩張密度圖，每一步都和真值核對。"""
import numpy as np
from _data import PIX, L, make
from _lab import plt, save, show, steps, value, BLUE, ORANGE, GREEN, RED, GRAY
from _ops import fsc
from _pipe import angle, reconstruct, resolution
from _run import pipeline

d = make(); z, VT = d["z"], d["V"]; r = pipeline(d); keep, lab, good = r["keep"], r["lab"], z < 2
rec = lambda i, R=r["R"], t=r["t"]: reconstruct(r["Y"][i], r["H"][i], R[i], t[i])
half = [[rec((lab == c) & (r["half"] == h)) for h in (0, 1)] for c in (0, 1)]; full = [rec(lab == c) for c in (0, 1)]
ideal = [rec(z == c, d["R"], d["t"]) for c in (0, 1)]
fh = [fsc(*h) for h in half]; ft = [fsc(v, VT[c]) for c, v in enumerate(full)]; fi = [fsc(v, VT[c]) for c, v in enumerate(ideal)]
res = lambda c, lev: resolution(c, L, PIX, lev)
err = [(np.median(angle(R, d["R"])[good & keep]), np.sqrt(np.mean((t - d["t"])[good & keep] ** 2))) for R, t in r["log"]]
acc = np.mean(lab[good & keep] == z[good & keep])
# hide
mid = lambda V: V.sum(0); names = ("構形 A", "構形 B", "空框", "聚集體"); fr = []
def add(fig, s): fr.append((fig, s, [len(fr) + 1]))
f, a = plt.subplots(1, 4, figsize=(9, 2.6)); [show(a[j], d["y"][np.flatnonzero(z == j)[1]], names[j]) for j in range(4)]; add(f, f"輸入 {len(z)} 張影像。流程看不到上方的類別名稱。")
f, a = plt.subplots(figsize=(6, 3)); b = np.linspace(r["score"].min(), r["score"].max(), 50); [a.hist(r["score"][z == j], b, alpha=.6, color=c, label=names[j]) for j, c in enumerate((BLUE, GREEN, GRAY, RED))]; a.axvline(r["score"][keep].min(), color="k", ls=":"); a.set_xlabel("比對分數"); a.legend(fontsize=9); add(f, f"用初始模型算比對分數，兩成分混合決定門檻。留下 {keep.sum()} 張，好粒子保留 {keep[good].mean():.0%}，壞影像混入 {keep[~good].mean():.0%}。")
V1 = [rec(lab == c, r["R0"], r["t0"]) for c in (0, 1)]; f, a = plt.subplots(1, 4, figsize=(9, 2.6)); [show(a[2 * c], mid(V1[c]), f"第 {c+1} 類") for c in (0, 1)]; [show(a[2 * c + 1], mid(VT[c]), f"真值 {'AB'[c]}") for c in (0, 1)]; add(f, f"固定姿態做兩類 EM。好粒子的分類正確率 {acc:.0%}，此時的圖還很模糊。")
f, a = plt.subplots(1, 2, figsize=(8, 3)); a[0].plot([e[0] for e in err], "o-", color=BLUE); a[0].set_title("角度誤差中位數（度）"); a[1].plot([e[1] for e in err], "o-", color=ORANGE); a[1].set_title("位移誤差（像素）"); [x.set_xlabel("精修輪數") or x.set_ylim(0, None) or x.set_xticks(range(5)) for x in a]; add(f, f"兩半資料分開精修四輪，角度誤差由 {err[0][0]:.1f} 度降到 {err[-1][0]:.1f} 度。")
f, a = plt.subplots(1, 4, figsize=(9, 2.6)); [show(a[2 * c], mid(full[c]), f"第 {c+1} 類") for c in (0, 1)]; [show(a[2 * c + 1], mid(VT[c]), f"真值 {'AB'[c]}") for c in (0, 1)]; add(f, "用精修後的姿態合併兩半，得到兩張密度圖（沿一個方向投影）。")
steps("pipeline-steps", fr, """
讀入影像與 CTF；估雜訊頻譜並白化
用初始模型算比對分數，去掉空框與聚集體
姿態固定，兩類 EM
兩半分開：重建 → 局部搜尋姿態，重複四輪
合併兩半重建，計算 FSC""")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True); k = np.arange(L // 2)
for c in (0, 1): ax[c].plot(k[1:], fh[c][1:], color=BLUE, label="兩半之間"); ax[c].plot(k[1:], ft[c][1:], color=ORANGE, label="對真值"); ax[c].plot(k[1:], fi[c][1:], "--", color=GRAY, label="真姿態、真類別，對真值"); ax[c].axhline(.143, color="k", lw=.7, ls=":"); ax[c].axhline(.5, color="k", lw=.7, ls=":"); ax[c].set_title(f"構形 {'AB'[c]}"); ax[c].set_xlabel("殼層")
ax[0].legend(fontsize=9); save(fig, "pipeline")
print(f"影像 {len(z)} 張：留下 {keep.sum()}；好粒子保留 {keep[good].mean():.1%}，壞影像混入 {keep[~good].mean():.1%}；分類正確率 {acc:.1%}")
print("輪數　角度誤差（度）　位移誤差（像素）"); [print(f"{i:>3}　　{a:6.2f}　　　　　{b:6.2f}") for i, (a, b) in enumerate(err)]
print("解析度（Å）　兩半 0.143　對真值 0.5　真參數、對真值 0.5"); [print(f"  構形 {'AB'[c]}　　{res(fh[c], .143):6.1f}　　{res(ft[c], .5):6.1f}　　　{res(fi[c], .5):6.1f}") for c in (0, 1)]
value(n=len(z), kept=keep.sum(), tp=keep[good].mean(), fp=keep[~good].mean(), acc=acc, a0=err[0][0], a4=err[-1][0], t0=err[0][1], t4=err[-1][1], hA=res(fh[0], .143), hB=res(fh[1], .143), tA=res(ft[0], .5), tB=res(ft[1], .5), iA=res(fi[0], .5), iB=res(fi[1], .5), nyq=2 * PIX)
