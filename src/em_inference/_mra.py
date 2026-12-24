"""一維多重參考對齊（MRA）的 EM：訊號受到隨機循環位移，再加白雜訊。"""
import numpy as np
from numpy.fft import irfft, rfft


def signal(d=64):
    """不對稱、含多種頻率的示範訊號，平均 0、變異數 1。"""
    g = np.arange(d)
    b = lambda c, w, a: a * np.exp(-((g - c * d) / (w * d)) ** 2 / 2)
    x = b(.30, .05, 1) + b(.46, .025, -1.0) + b(.60, .07, .8) + b(.70, .015, 1.2)
    return (x - x.mean()) / x.std()


def simulate(x, n, sigma, rng, shifts=None):
    d = len(x); t = rng.integers(d, size=n) if shifts is None else shifts
    return x[(np.arange(d) - t[:, None]) % d] + sigma * rng.normal(size=(n, d)), t


def e_step(Y, x, sigma, log_prior=0.0):
    """回傳事後權重 w[i,t] 與觀測資料的對數概似（略去常數）。"""
    n, d = Y.shape
    c = irfft(rfft(Y) * np.conj(rfft(x)), d)                        # c[i,t] = ⟨y_i, T_t x⟩
    a = c / sigma ** 2 + log_prior
    m = a.max(1, keepdims=True); w = np.exp(a - m); s = w.sum(1, keepdims=True)
    ll = (m + np.log(s)).sum() - n * (x @ x) / (2 * sigma ** 2) - (Y ** 2).sum() / (2 * sigma ** 2) - n * d * np.log(sigma) - n * np.log(d) * (np.ndim(log_prior) == 0)
    return w / s, ll


def m_step(Y, w):
    """把每張影像依權重移回去再平均；σ² 是加權殘差的平均。"""
    n, d = Y.shape
    x = irfft((rfft(Y) * np.conj(rfft(w))).mean(0), d)
    return x, np.sqrt(max((Y ** 2).sum() / n - x @ x, 1e-12) / d)


def harden(w):
    h = np.zeros_like(w); h[np.arange(len(w)), w.argmax(1)] = 1
    return h


def align_error(x, truth):
    """除去整體位移後的相對誤差。"""
    c = irfft(rfft(x) * np.conj(rfft(truth)), len(x)); k = c.argmax()
    return np.sqrt(((np.roll(x, -k) - truth) ** 2).sum() / (truth ** 2).sum()), np.roll(x, -k)
