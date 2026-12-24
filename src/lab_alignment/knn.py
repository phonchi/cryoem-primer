"""完整、固定近鄰與動態近鄰 γ-SUP 的準確度與時間"""
import time
import numpy as np
from sklearn.metrics import v_measure_score
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _gsup import gamma_sup, sqdist, weight
from _knn import knn_sup, merge, sample

F, z = sample(5000); W = weight(sqdist(F[:2000], F[:2000]) / 1.9 ** 2, .025)
print(f"第一輪權重大於 1e-6 的比例 {(W > 1e-6).mean():.3f}"); value(dense=float((W > 1e-6).mean()))
methods = {"完整": lambda F, t: merge(gamma_sup(F.astype(np.float32), t, iters=20) / t), "固定 k=50": lambda F, t: merge(knn_sup(F, t, k=50)), "動態 k=10+5j": lambda F, t: merge(knn_sup(F, t))}
taus = [1.5, 1.7, 1.9, 2.2, 2.6]; F2, z2 = F[:2000], z[:2000]; V = {}
print("\nτ（2,000 點）    " + "".join(f"{t:9.1f}" for t in taus))
for name, f in methods.items():
    lab = [f(F2, t) for t in taus]; V[name] = [v_measure_score(z2, l) for l in lab]
    print(f"{name:<14}" + "".join(f"{v:9.2f}" for v in V[name]) + "   群數 " + " ".join(f"{l.max() + 1:4d}" for l in lab))
ns = [500, 1000, 2000, 4000, 8000]; T = {k: [] for k in methods}
print("\n點數（秒，τ=1.9）" + "".join(f"{n:9d}" for n in ns))
for name, f in methods.items():
    for n in ns:
        if name == "完整" and n > 4000: T[name].append(np.nan); continue      # 記憶體
        G, _ = sample(n, seed=1); t = time.perf_counter(); f(G, 1.9); T[name].append(time.perf_counter() - t)
    print(f"{name:<14}" + "".join(f"{v:9.2f}" for v in T[name]))
# hide
for k, n in (("f", "完整"), ("k", "固定 k=50"), ("d", "動態 k=10+5j")): value(**{k + "best": max(V[n]), k + "t4000": T[n][3], k + "t8000": T[n][4] if T[n][4] == T[n][4] else 0.0, k + "slope": float(np.polyfit(np.log(ns[1:4]), np.log(T[n][1:4]), 1)[0])})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
for (n, v), c, m in zip(V.items(), (GRAY, ORANGE, BLUE), "so^"): ax[0].plot(taus, v, m + "-", color=c, label=n); ax[1].loglog(ns, T[n], m + "-", color=c, label=n)
ax[0].set_xlabel("τ"); ax[0].set_title("V-measure"); ax[0].legend(fontsize=9); ax[1].set_xlabel("點數"); ax[1].set_title("時間（秒）"); ax[0].set_ylim(0, 1.03)
save(fig, "knn")
