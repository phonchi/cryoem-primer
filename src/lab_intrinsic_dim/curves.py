"""把目標函數拆成距離、集中度、位置三條曲線。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY
from _danco import load

DANCo = load()
rng = np.random.default_rng(3)
Q = np.linalg.qr(rng.normal(size=(40, 40)))[0][:, :20]
Z = rng.normal(size=(1000, 20)); g = rng.normal(size=(1000, 1))
data = {"振幅相同": Z @ Q.T, "振幅不齊 σ=0.5": np.exp(.5 * g) * Z @ Q.T}
full = DANCo(N=1000, k=10, random_state=0, version="DANCo")
prof = DANCo(N=1000, k=10, random_state=0, version="DANCo_nustrip")

parts = {}
for name, X in data.items():
    a, b = full.evaluate(X, maxDim=40)[1], prof.evaluate(X, maxDim=40)[1]
    dist, conc = np.ravel(a["kl_distance"]), np.ravel(b["kl_angle"])
    parts[name] = dist, conc, np.ravel(a["kl_angle"]) - conc          # 位置項 = 完整 − 集中度
# hide
m = np.arange(1, 41); s = slice(5, 40); fig, ax = plt.subplots(1, 2, figsize=(10, 3.8)); v = {}
print("各曲線最小值所在的維度（真值 20）\n資料              距離  集中度  位置  距離+集中度  全部相加")
for t, a, (name, (d, c, l)) in zip("ab", ax, parts.items()):
    for y, col, lab in ((d, BLUE, "距離"), (c, GREEN, "集中度"), (l, ORANGE, "位置"), (d + c + l, RED, "全部相加")): a.plot(m[s], y[s], color=col, label=lab)
    a.set_title(name); a.set_xlabel("候選維度 m"); a.set_ylabel("KL 散度"); a.axvline(20, color=GRAY, ls=":"); a.set_ylim(0, 1.05 * np.max((d + c + l)[10:40]))
    ks = [int(m[s][np.argmin(y[s])]) for y in (d, c, l, d + c, d + c + l)]
    print(f"{name:<12s}\t" + "".join(f"{x:7d}" for x in ks)); v |= {t + n: x for n, x in zip("dclpf", ks)}
ax[0].legend(fontsize=9); save(fig, "curves"); value(**v)
