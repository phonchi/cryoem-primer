"""純雜訊上反覆做 EM：相位不動，振幅慢慢縮小。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY
from _mra import e_step, harden, m_step, signal

rng = np.random.default_rng(8); x0 = signal() * 0.25; d = len(x0); n = 20000
Y = rng.normal(size=(n, d))                                         # σ = 1，完全沒有訊號
def iterate(x, hard, T):
    out = [x]
    for _ in range(T):
        w, _ = e_step(Y, x, 1.0); x, _ = m_step(Y, harden(w) if hard else w); out.append(x)
    return np.array(out)
soft, hard = iterate(x0, False, 100), iterate(x0, True, 20)
cc = lambda X: X @ x0 / np.linalg.norm(X, axis=1) / np.linalg.norm(x0)
nr = lambda X: np.linalg.norm(X, axis=1)
print(f"EM 一輪後：範數比 {nr(soft)[1] / nr(soft)[0]:.3f}，與初始參考的相關 {cc(soft)[1]:.3f}")
print(f"EM 100 輪後：範數比 {nr(soft)[-1] / nr(soft)[0]:.3f}，相關 {cc(soft)[-1]:.3f}")
print(f"硬指派一輪後：範數 {nr(hard)[1]:.2f}（初始 {nr(hard)[0]:.2f}），相關 {cc(hard)[1]:.3f}；20 輪後範數 {nr(hard)[-1]:.2f}，相關 {cc(hard)[-1]:.3f}")
small = signal() * 0.05; w, _ = e_step(Y, small, 1.0); r = np.linalg.norm(m_step(Y, w)[0]) / np.linalg.norm(small)
print(f"參考很弱（範數 {np.linalg.norm(small):.2f}）時，EM 一輪後的範數比 {r:.3f}")
pc = lambda x, m=8: np.mean(np.cos(np.angle(np.fft.rfft(x)[1:m + 1]) - np.angle(np.fft.rfft(x0)[1:m + 1])))    # 最低 8 個頻率的相位一致度
print(f"最低 8 個頻率的相位一致度（1 為完全相同）：EM 10 輪 {pc(soft[10]):.3f}、100 輪 {pc(soft[-1]):.3f}；硬指派 20 輪 {pc(hard[-1]):.3f}")
# hide
fig, ax = plt.subplots(1, 3, figsize=(11, 3)); T = np.arange(101)
ax[0].plot(nr(soft), color=BLUE, label="EM"); ax[0].plot(nr(hard), color=ORANGE, label="硬指派"); ax[0].set_title("估計的範數（真值為 0）"); ax[0].set_xlabel("迭代"); ax[0].set_ylim(0); ax[0].legend(fontsize=9)
ax[1].plot(cc(soft), color=BLUE); ax[1].plot(cc(hard), color=ORANGE); ax[1].set_ylim(0, 1.03); ax[1].set_title("和初始參考的相關"); ax[1].set_xlabel("迭代")
u = lambda v: v / np.linalg.norm(v); ax[2].plot(u(x0), color="k", lw=1.2, label="初始參考"); ax[2].plot(u(soft[10]), color=BLUE, label="EM 10 輪"); ax[2].plot(u(hard[10]), color=ORANGE, label="硬指派 10 輪"); ax[2].set_title("形狀（範數調成 1）"); ax[2].legend(fontsize=8)
save(fig, "einstein_em"); value(r=r, p10=pc(soft[10]), p100=pc(soft[-1]), ph=pc(hard[-1]), n1=nr(soft)[1] / nr(soft)[0], c1=cc(soft)[1], n10=nr(soft)[10] / nr(soft)[0], c10=cc(soft)[10], n100=nr(soft)[-1] / nr(soft)[0], c100=cc(soft)[-1], h1=nr(hard)[1], h20=nr(hard)[-1], hc1=cc(hard)[1], hc20=cc(hard)[-1], x0=nr(soft)[0])
# show
