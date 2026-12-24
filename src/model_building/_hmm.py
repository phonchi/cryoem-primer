"""輪廓 HMM：把一段殘基的胺基酸機率，對到一條序列。三種狀態 M（配對）、D（跳過一個殘基）、I（序列多出一個字母）。"""
import numpy as np
from scipy.special import logsumexp
AA = "ACDEFGHIKLMNPQRSTVWY"
encode = lambda s: np.array([AA.index(c) for c in s])

def tables(E, x, q, open_=0.05, ext=0.4, mode="viterbi"):
    """E：(m, 20) 的發射機率；x：長度 n 的整數序列；q：背景頻率。回傳三張對數表。"""
    m, n = len(E), len(x); S = np.log(E[:, x] / q[x])                      # 對數勝算 (m, n)
    mm, go, ge, back = np.log(1 - 2 * open_), np.log(open_), np.log(ext), np.log(1 - ext)
    comb = (lambda v: max(v)) if mode == "viterbi" else logsumexp
    M, I, D = (np.full((m + 1, n + 1), -np.inf) for _ in range(3)); start = -np.log(n)   # 起點在 n 個位置中均勻
    for j in range(1, m + 1):
        for i in range(1, n + 1):
            prev = [start] if j == 1 else [M[j-1, i-1] + mm, I[j-1, i-1] + back, D[j-1, i-1] + back]
            M[j, i] = S[j-1, i-1] + comb(prev)
            if j < m: I[j, i] = comb([M[j, i-1] + go, I[j, i-1] + ge])      # 插入用背景發射，對數勝算為 0
            if j > 1: D[j, i] = comb([M[j-1, i] + go, D[j-1, i] + ge])
    return M, I, D

def score(E, x, q, mode="viterbi", **kw):
    M, _, D = tables(E, x, q, mode=mode, **kw); v = np.concatenate([M[-1], D[-1]])
    return v.max() if mode == "viterbi" else logsumexp(v)

def traceback(E, x, q, open_=0.05, ext=0.4):
    """回傳最佳路徑 [(狀態, 殘基 j, 序列位置 i), ...]，都從 1 開始數。"""
    M, I, D = tables(E, x, q, open_, ext); T = {"M": M, "I": I, "D": D}; m = len(E)
    mm, go, ge, back = np.log(1 - 2 * open_), np.log(open_), np.log(ext), np.log(1 - ext)
    s = "M" if M[m].max() >= D[m].max() else "D"; i = int(T[s][m].argmax()); j = m; path = []
    while True:
        path.append((s, j, i))
        if s == "M":
            if j == 1: break
            j, i = j - 1, i - 1; c = {"M": M[j, i] + mm, "I": I[j, i] + back, "D": D[j, i] + back}
        elif s == "D": j -= 1; c = {"M": M[j, i] + go, "D": D[j, i] + ge}
        else: i -= 1; c = {"M": M[j, i] + go, "I": I[j, i] + ge}
        s = max(c, key=c.get)
    return path[::-1]

def scan(E, X, q, open_=0.05, ext=0.4, mode="viterbi"):
    """同一段輪廓對很多條等長序列 X (B, n) 一次計分；I 的遞迴用 accumulate 展開。"""
    m, (B, n) = len(E), X.shape; op = np.maximum if mode == "viterbi" else np.logaddexp; k = np.arange(n + 1) * np.log(ext)
    mm, go, ge, back = np.log(1 - 2 * open_), np.log(open_), np.log(ext), np.log(1 - ext); inf = np.full((B, n + 1), -np.inf)
    sh = lambda a: np.concatenate([inf[:, :1], a[:, :-1]], 1)
    for j in range(m):
        S = np.concatenate([inf[:, :1], np.log(E[j][X] / q[X])], 1)
        if j == 0: M, D = S - np.log(n), inf.copy()
        else: M, D = S + op(op(sh(M) + mm, sh(I) + back), sh(D) + back), op(M + go, D + ge)
        I = sh(op.accumulate(M - k, axis=1) + k) + go
    v = np.concatenate([M, D], 1); return v.max(1) if mode == "viterbi" else logsumexp(v, axis=1)

def background():
    return np.array([.0825, .0138, .0546, .0672, .0386, .0707, .0227, .0591, .0580, .0965, .0241, .0406, .0474, .0393, .0553, .0663, .0535, .0686, .0110, .0292]) / 1.0000

def predict(true, rng, acc, q, conc=2.0):
    """假的神經網路輸出：有時把機率集中在錯的字母，但真的字母通常仍有一些機率。acc 控制清楚的程度。"""
    g = rng.gumbel(size=(len(true), 20)) * conc + np.log(q); g[np.arange(len(true)), true] += acc
    p = np.exp(g / 2.0 - (g / 2.0).max(1, keepdims=True)); return p / p.sum(1, keepdims=True)
