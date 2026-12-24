"""把流程的某個輸出換成真值，看最後的解析度改善多少。"""
import itertools
import numpy as np
from _data import PIX, L, make
from _lab import plt, save, value, BLUE, GRAY
from _ops import fsc
from _pipe import reconstruct, resolution
from _run import pipeline

d = make(); z = d["z"]; r = pipeline(d); est = r["lab"]; junk = z >= 2
def final(select, label, pose):
    """三個旗標：True 表示用真值。回傳兩個構形對真值 FSC = 0.5 的平均殼層。"""
    lab = np.where(z < 2, z, est) if label else est.copy()                  # 好粒子的類別換成真值
    use = ~junk if select else r["keep"]
    if select: lab = np.where(use & (lab < 0), z, lab)                      # 被誤刪的好粒子補回來
    R, t = (np.where(junk[:, None, None], r["R"], d["R"]), np.where(junk[:, None], r["t"], d["t"])) if pose else (r["R"], r["t"])
    s = [L * PIX / resolution(fsc(reconstruct(r["Y"][i], r["H"][i], R[i], t[i]), d["V"][c]), L, PIX, .5) for c, i in ((c, use & (lab == c)) for c in (0, 1))]
    return np.mean(s)
names = ("挑選", "類別", "姿態"); S = {f: final(*f) for f in itertools.product((False, True), repeat=3)}
one = [S[tuple(j == i for j in range(3))] - S[(False,) * 3] for i in range(3)]        # 只換這一項
last = [S[(True,) * 3] - S[tuple(j != i for j in range(3))] for i in range(3)]        # 其他都已是真值，再換這一項
shap = [np.mean([S[tuple(j == i or j in set(p[:p.index(i)]) for j in range(3))] - S[tuple(j in set(p[:p.index(i)]) for j in range(3))] for p in itertools.permutations(range(3))]) for i in range(3)]
# hide
fig, ax = plt.subplots(figsize=(6.5, 3)); x = np.arange(3); [ax.bar(x + (j - 1) * .26, v, .24, color=c, label=l) for j, (v, c, l) in enumerate(((one, BLUE, "只換這一項"), (last, GRAY, "最後才換這一項"), (shap, "#d9730d", "所有次序的平均")))]
ax.set_xticks(x); ax.set_xticklabels(names); ax.axhline(0, color="k", lw=.8); ax.set_ylabel("增加的殼層數"); ax.legend(fontsize=9); save(fig, "budget")
print("挑選　類別　姿態　到達的殼層　解析度（Å）"); [print("　".join("真值" if a else "估計" for a in f), f"　{s:6.2f}　　　{L*PIX/s:5.1f}") for f, s in S.items()]
print("平均貢獻：", "，".join(f"{n} {v:+.2f}" for n, v in zip(names, shap)), f"；總差距 {S[(True,)*3]-S[(False,)*3]:.2f}")
value(s0=S[(False,) * 3], s1=S[(True,) * 3], gap=S[(True,) * 3] - S[(False,) * 3], one=one, last=last, shap=shap)
