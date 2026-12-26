"""從 250 條候選序列找出片段屬於哪一條：硬指派、Viterbi 與前向的比較。"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, RED, GRAY
from _hmm import scan, background, predict, AA

rng = np.random.default_rng(4); q = background(); q = q / q.sum(); N, n, trials = 250, 120, 40
lib = rng.choice(20, (N, n), p=q); lens = (6, 10, 15, 22, 32); rate = {k: [] for k in ("hard", "viterbi", "forward")}; top1 = []
for m in lens:
    hit = dict.fromkeys(rate, 0)
    for t in range(trials):
        k = rng.integers(N); s = rng.integers(n - m - 2); true = lib[k, s:s + m + 1]
        true = np.delete(true, rng.integers(3, m - 2))                      # 建模時漏掉一個殘基
        E = predict(true, rng, 5.0, q); hard = E.argmax(1); top1.append(np.mean(hard == true))
        H = np.full((m, 20), .6 / 19); H[np.arange(m), hard] = .4           # 只留下最可能的字母，其餘平分
        for name, e, mode in (("hard", H, "viterbi"), ("viterbi", E, "viterbi"), ("forward", E, "forward")): hit[name] += scan(e, lib, q, mode=mode).argmax() == k
    for name in rate: rate[name].append(hit[name] / trials)
# hide
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6)); im = ax[0].imshow(E[:26].T, cmap="Blues", vmin=0, vmax=.8, aspect="auto"); ax[0].plot(np.arange(26), true[:26], "o", mfc="none", mec=ORANGE, ms=7, mew=1.6, label="真的字母"); ax[0].set_yticks(range(20)); ax[0].set_yticklabels(list(AA), fontsize=7.5); ax[0].set_xlabel("片段的殘基"); ax[0].set_title("預測機率"); ax[0].legend(fontsize=9, loc="lower right"); fig.colorbar(im, ax=ax[0], fraction=.04)
for name, l, c in (("hard", "只用最可能的字母", GRAY), ("viterbi", "完整機率，Viterbi", ORANGE), ("forward", "完整機率，前向", BLUE)): ax[1].errorbar(lens, rate[name], np.sqrt(np.array(rate[name]) * (1 - np.array(rate[name])) / trials), fmt="o-", color=c, label=l, capsize=2)
ax[1].set_xlabel("片段長度"); ax[1].set_ylabel("真序列排第一的比例"); ax[1].set_ylim(0, 1.05); ax[1].legend(fontsize=9)
save(fig, "hmm_search")
print(f"單一殘基猜對的比例 {np.mean(top1):.2f}；候選 {N} 條、每條 {n} 個殘基、每點 {trials} 次"); print("片段長度  ", *[f"{m:5d}" for m in lens])
for name in rate: print(f"{name:<10}", *[f"{r:5.2f}" for r in rate[name]])
value(top=np.mean(top1) * 100, h=[100 * v for v in rate["hard"]], v=[100 * v for v in rate["viterbi"]], f=[100 * v for v in rate["forward"]])
