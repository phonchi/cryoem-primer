"""寫成 STAR 與 MRCS 交給 RELION 重建，再和自己的重建比對；真值另存一個檔案。"""
import json
from pathlib import Path
import numpy as np
from _data import PIX, L, make
from _lab import plt, save, show, value, BLUE, ORANGE, GRAY
from _ops import fsc, ft2
from _pipe import phase, reconstruct, resolution
from _relion import matrix, read_mrc, read_star, relion, workdir, write_star

d = make(n=800, mix=(1, 0, 0, 0), color=False); Y = ft2(d["y"]) * phase(d["t"], L)        # 用已知位移置中
y = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(Y, axes=(1, 2))), axes=(1, 2)).real * L
y = -y                                                                       # RELION 的 CTF 和本站差一個負號，影像要先反相
with workdir() as w:
    w = Path(w); write_star(w, y, d["R"], d["df"], PIX)
    truth = [dict(index=i, rotation=np.round(d["R"][i], 6).tolist(), shift_px=d["t"][i].tolist(), defocus_um=float(d["df"][i]), state=int(d["z"][i])) for i in range(len(y))]
    (w / "ground_truth.jsonl").write_text("\n".join(map(json.dumps, truth)))
    s = read_star(w / "particles.star"); back = matrix(np.stack([s[f"Angle{k}"].astype(float) for k in ("Rot", "Tilt", "Psi")], 1))
    relion(w, "relion_reconstruct", "--i", "particles.star", "--o", "map.mrc", "--ctf", "--maxres", 2 * PIX, "--j", 2)
    size = {p.name: p.stat().st_size / 1e6 for p in w.iterdir()}; V1 = read_mrc(w / "map.mrc")
    s["AngleRot"], s["AnglePsi"] = s["AnglePsi"], s["AngleRot"]; bad = matrix(np.stack([s[f"Angle{k}"].astype(float) for k in ("Rot", "Tilt", "Psi")], 1))
    write_star(w, y, bad, d["df"], PIX); relion(w, "relion_reconstruct", "--i", "particles.star", "--o", "bad.mrc", "--ctf", "--maxres", 2 * PIX, "--j", 2); V2 = read_mrc(w / "bad.mrc")
V0 = reconstruct(ft2(d["y"]), d["H"], d["R"], d["t"]); T = d["V"][0]; f = {"RELION": fsc(V1, T), "本站": fsc(V0, T), "角度次序寫反": fsc(V2, T)}
# hide
fig, ax = plt.subplots(1, 5, figsize=(12.5, 2.8), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.6]}); [show(a, v.sum(0), n) for a, v, n in zip(ax, (T, V0, V1, V2), ("真值", "本站", "RELION", "角度次序寫反"))]
[ax[4].plot(np.arange(1, L // 2), c[1:], color=k, label=n, ls=l) for (n, c), k, l in zip(f.items(), (BLUE, ORANGE, GRAY), ("-", "--", "-"))]; ax[4].set_title("對真值的 FSC"); ax[4].set_xlabel("殼層"); ax[4].legend(fontsize=9); save(fig, "exchange")
print("檔案大小（MB）：", {k: round(v, 2) for k, v in size.items() if k in ("particles.mrcs", "particles.star", "ground_truth.jsonl")}); e = abs(back - d["R"]).max(); print(f"旋轉矩陣 → 三個角 → STAR → 旋轉矩陣，最大差 {e:.1e}")
[print(f"{n}：FSC = 0.5 在 {resolution(c, L, PIX, .5):.1f} Å") for n, c in f.items()]; c = fsc(V0, V1); print(f"兩個重建之間：第 5、10、15 殼的 FSC {c[5]:.3f}、{c[10]:.3f}、{c[15]:.3f}")
value(e=e, rel=resolution(f["RELION"], L, PIX, .5), own=resolution(f["本站"], L, PIX, .5), bad=resolution(f["角度次序寫反"], L, PIX, .5), c10=c[10], c15=c[15])
