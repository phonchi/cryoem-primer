"""教學示範：特徵值間距能不能挑出估錯的姿態。"""
import numpy as np
from scipy.stats import spearmanr
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY
from _net import data, features, fit
from _rep import *

rng = np.random.default_rng(2)
q, R, X, sig = data(20000, 5., rng)
qt, Rt, Xt, _ = data(3000, 5., rng, sig)
bad = np.zeros(3000, bool); bad[:600] = True
Xt[bad] += rng.normal(scale=2 * sig, size=Xt[bad].shape)      # 兩成測試影像雜訊變異數變 5 倍
phi = features(X)
qh, lam = from_quad(fit(phi(X), to_quad(q))(phi(Xt)))         # A = I − M 的特徵值，由小到大
err = np.rad2deg(angle(quat_to_R(qh), Rt))
gap = lam[:, 1] - lam[:, 0]                                    # λ2 − λ1
trace = 3 * lam[:, 0] - lam[:, 1:].sum(1)                      # Cryo-forum 的 tr Λ
# hide
def keep(score, frac): return err[np.argsort(-score)[: int(frac * len(err))]]
fr = np.linspace(.3, 1, 15); fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
ax[0].semilogy(gap[~bad], err[~bad], ".", ms=3, color=BLUE, alpha=.5, label="一般影像"); ax[0].semilogy(gap[bad], err[bad], ".", ms=3, color=RED, alpha=.6, label="雜訊較大的影像")
ax[0].set_yticks([1, 10, 100], ["1", "10", "100"]); ax[0].set_xlabel("特徵值間距 $\\lambda_2-\\lambda_1$"); ax[0].set_ylabel("角度誤差（度）"); ax[0].legend(fontsize=9)
for s, l, c in ((gap, "依間距", BLUE), (-trace, "依 tr Λ", GREEN), (-err, "依真實誤差（理想）", GRAY)):
    ax[1].plot(fr, [np.mean(keep(s, f)) for f in fr], "o-", ms=4, color=c, label=l)
ax[1].set_xlabel("保留的影像比例"); ax[1].set_ylabel("平均誤差（度）"); ax[1].set_ylim(0); ax[1].legend(fontsize=9)
save(fig, "gap")
kg, kt = keep(gap, .75), keep(-trace, .75); cut = np.argsort(gap)[:750]
rg, rt = spearmanr(gap, err)[0], spearmanr(-trace, err)[0]; within = spearmanr(gap[~bad], err[~bad])[0]
print(f"間距與誤差的等級相關：全部 {rg:.2f}，只看一般影像 {within:.2f}；tr Λ 版本 {rt:.2f}")
print(f"平均誤差：全部 {err.mean():.2f} 度，依間距去掉 25% 後 {kg.mean():.2f}，依 tr Λ {kt.mean():.2f}")
print(f"中位數誤差：全部 {np.median(err):.2f}，去掉後 {np.median(kg):.2f}")
print(f"被去掉的 25% 裡，雜訊較大的占 {bad[cut].mean():.0%}（全體占 20%）")
value(rg=rg, rt=rt, rw=within, m0=err.mean(), mg=kg.mean(), mt=kt.mean(), d0=np.median(err), dg=np.median(kg), hit=bad[cut].mean())
