"""逐步填 Viterbi 表，再回溯出對齊。"""
import numpy as np
from _lab import plt, steps, BLUE, ORANGE, GREEN, RED, GRAY
from _hmm import tables, traceback, encode, background, AA

q = background(); q = q / q.sum(); seq = "MKTAYWGLD"; x = encode(seq); frag = "TAWG"; m, n = len(frag), len(seq)
E = np.full((m, 20), .3 / 19); E[np.arange(m), encode(frag)] = .7; E[2] = .5 / 18; E[2, encode("WF")] = (.2, .3)     # 第三個殘基的 W 被看成 F
M, I, D = tables(E, x, q); path = traceback(E, x, q); S = np.log(E[:, x] / q[x]); frames = []
def panel(ax, T, title, upto=None, mark=(), cm="Blues"):
    A = T.copy(); A[~np.isfinite(A)] = np.nan
    if upto is not None: A[upto:] = np.nan
    ax.imshow(np.nan_to_num(A, nan=-12), cmap=cm, vmin=-9, vmax=6, aspect="auto")
    for (j, i), v in np.ndenumerate(A):
        if np.isfinite(v): ax.text(i, j, f"{v:.1f}", ha="center", va="center", fontsize=8, color="white" if v > 1.5 else "black")
    for j, i in mark: ax.add_patch(plt.Rectangle((i - .5, j - .5), 1, 1, fill=False, ec=ORANGE, lw=2.5))
    ax.set_xticks(range(n)); ax.set_xticklabels(list(seq)); ax.set_yticks(range(m)); ax.set_yticklabels([f"殘基 {j+1}" for j in range(m)]); ax.set_title(title, fontsize=11)
def frame(text, line, upto, mark=(), left=None):
    fig, ax = plt.subplots(1, 3, figsize=(12, 2.7), gridspec_kw={"wspace": .32}); panel(ax[0], S, "對數勝算", mark=left if left is not None else mark); panel(ax[1], M[1:, 1:], "配對 M", upto, mark); panel(ax[2], I[1:, 1:], "插入 I", upto); frames.append((fig, text, line))
P = [(j - 1, i - 1) for s, j, i in path if s == "M"]
frame("左邊是每個殘基對每個字母的對數勝算。第三個殘基真的是 W，但網路把較多機率給了 F。", [1], 0)
for j in range(1, m + 1):
    b = int(M[j, 1:].argmax()); on = [c for c in P if c[0] == j - 1]; txt = {1: "填第 1 列。每一格是這個字母的勝算加上起點的機率。", 2: "填第 2 列。最大值在 A，它接在上一列的 T 後面，中間沒有空隙。", 3: "填第 3 列。最大值在 Y：不開空隙，但字母不像。W 從插入狀態過來，付了空隙的代價，分數略低。兩個都先留著。", 4: "填第 4 列。G 接在 W 後面，整段最大的分數出現在這裡；上一列暫時領先的 Y 沒有好的下文。"}[j]
    frame(txt, [2, 3] if j == 1 else [3, 4, 5], j, sorted(set([(j - 1, b)] + on)))
frame("從最大值往回走，記下每一步是從哪個狀態來的。對齊結果是 T–A–（Y）–W–G，殘基 3 被改回 W。", [6, 7], m, P)
steps("viterbi-steps", frames, """
    # 輪廓 Viterbi(E, x, q)
    S[j, i] ← log(E[j, x_i] / q[x_i])
    M[1, i] ← S[1, i] − log n
    for j = 2, …, m；i = 1, …, n
      M[j, i] ← S[j, i] + max(M, I, D 在 (j−1, i−1) 的值 + 轉移)
      I[j, i] ← max(M[j, i−1] + 開啟, I[j, i−1] + 延伸)；D 同理往 j 走
    score ← 最後一列的最大值
    return score, 沿著取到最大值的來源回溯
    """)
print("最佳路徑：", " ".join(f"{s}{j}" + (f"-{seq[i-1]}" if s != "D" else "") for s, j, i in path)); print("分數", round(float(max(M[-1].max(), D[-1].max())), 2)); print("M 每列最大值的位置：", [seq[int(M[j, 1:].argmax())] for j in range(1, m + 1)])
