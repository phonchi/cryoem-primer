"""用窮舉路徑核對前向與 Viterbi，並驗證虛無序列的平均勝算不超過 1。"""
import numpy as np
from _lab import value
from _hmm import tables, score, scan, encode, background, predict

def enumerate_paths(E, x, q, open_=0.05, ext=0.4):
    """列出所有合法路徑的對數權重，不用動態規劃。"""
    m, n = len(E), len(x); S = np.log(E[:, x] / q[x]); L = np.log; out = []
    def go(s, j, i, w):
        if j == m and s != "I": out.append(w)                               # 走完整段輪廓就可以結束
        leave = L(1 - 2 * open_) if s == "M" else L(1 - ext)
        if j < m and i < n: go("M", j + 1, i + 1, w + leave + S[j, i])
        if j < m and s != "I": go("D", j + 1, i, w + L(open_ if s == "M" else ext))
        if j < m and i < n and s != "D": go("I", j, i + 1, w + L(open_ if s == "M" else ext))
    for i in range(n): go("M", 1, i + 1, -L(n) + S[0, i])
    return np.array(out)

rng = np.random.default_rng(0); q = background(); q = q / q.sum(); x = encode("MKVLWAG"); E = predict(encode("KVWA"), rng, 5.0, q)
w = enumerate_paths(E, x, q); v, f = score(E, x, q), score(E, x, q, "forward")
print(f"合法路徑 {len(w)} 條"); print(f"窮舉最大值 {w.max():.6f}，Viterbi {v:.6f}"); print(f"窮舉加總　 {np.log(np.exp(w).sum()):.6f}，前向　 {f:.6f}")
E = predict(rng.choice(20, 8, p=q), rng, 2.0, q); X = rng.choice(20, (60000, 60), p=q); f = scan(E, X, q, mode="forward"); o = np.exp(f)
print(f"6 萬條背景序列：平均勝算 {o.mean():.2f} ± {o.std()/np.sqrt(len(o)):.2f}")
for t in (2, 3, 4): print(f"  P(勝算 ≥ e^{t}) = {np.mean(f >= t):.5f}，上界 {np.exp(-t):.5f}")
value(n=len(w), mean=o.mean(), se=o.std() / np.sqrt(len(o)), p3=np.mean(f >= 3) * 100, b3=np.exp(-3) * 100)
