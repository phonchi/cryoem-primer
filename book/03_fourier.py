# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: cryoem-book
# ---

# %% [markdown]
# # 傅立葉轉換、影像金字塔與特徵偵測
#
# 同一張影像可以用像素的位置與亮度描述，也可以用不同頻率的波描述。本章先從 10 Hz 的正弦波認識 DFT，再用 Gengar、Lucario、Pikachu 和 Dragonite 觀察影像頻譜，操作濾波、復原與去除週期干擾。最後回到影像空間，建立金字塔，找出角點與斑點。
#
# ## 從一個 10 Hz 正弦波開始


# %% [markdown]
# 先執行下列設定，再依章節順序操作。互動圖可直接在網頁調整，Python 圖則列出完整的比較結果。

# %% tags=["hide-input"]
from pathlib import Path
import sys
import math
import timeit

import matplotlib.pyplot as plt
import numpy as np
import skimage as ski
from scipy import fft as fp, signal
from scipy.signal import convolve2d as conv2
from IPython.display import Image, display

BOOK = Path('book') if Path('book').is_dir() else Path('.')
sys.path.insert(0, str(BOOK.resolve()))
from _support import image_path, show_images, lab

plt.rcParams['image.cmap'] = 'gray'


def read_rgb(name):
    image = ski.io.imread(image_path(name))
    if image.ndim == 2:
        return ski.color.gray2rgb(ski.util.img_as_float(image))
    if image.shape[-1] == 4:
        return ski.color.rgba2rgb(image)
    return ski.util.img_as_float(image)


def read_gray(name):
    return ski.color.rgb2gray(read_rgb(name))


def real_ifft2(coefficients):
    """確認共軛對稱與虛部殘差，再取實部。"""
    rows = (-np.arange(coefficients.shape[0])) % coefficients.shape[0]
    cols = (-np.arange(coefficients.shape[1])) % coefficients.shape[1]
    partner = np.conj(coefficients[np.ix_(rows, cols)])
    scale = max(1.0, float(np.max(np.abs(coefficients))))
    assert np.allclose(coefficients, partner, atol=1e-10 * scale, rtol=1e-10)
    result = fp.ifft2(coefficients)
    assert np.max(np.abs(result.imag)) < 1e-9 * max(1.0, np.max(np.abs(result.real)))
    return result.real


def frequency_indices(shape):
    """FFT儲存順序下各軸的有號整數頻率索引。"""
    return (np.rint(fp.fftfreq(shape[0]) * shape[0]).astype(int)[:, None],
            np.rint(fp.fftfreq(shape[1]) * shape[1]).astype(int)[None, :])


def square_lowpass(shape, cutoff):
    ky, kx = frequency_indices(shape)
    return (np.abs(ky) <= cutoff) & (np.abs(kx) <= cutoff)


def gaussian_psf(shape, std):
    """中心在整數像素 shape//2，ifftshift 後恰好落在 FFT 原點。"""
    y = np.arange(shape[0]) - shape[0] // 2
    x = np.arange(shape[1]) - shape[1] // 2
    psf = np.exp(-(y[:, None]**2 + x[None, :]**2) / (2 * std**2))
    return psf / psf.sum()


def coefficient_basis(n, kx, ky, amplitude=1.0, wave_type='cosine'):
    """amplitude是單一FFT係數大小，非空間波振幅。"""
    spectrum = np.zeros((n, n), dtype=complex)
    pos, neg = (ky % n, kx % n), ((-ky) % n, (-kx) % n)
    if pos == neg:
        spectrum[pos] = amplitude if wave_type == 'cosine' else 0.0
    else:
        value = amplitude if wave_type == 'cosine' else -1j * amplitude
        spectrum[pos], spectrum[neg] = value, np.conj(value)
    return spectrum, real_ifft2(spectrum)


def draw_spectrum_panels(image, title):
    coefficients = np.fft.fft2(image)
    reconstructed = np.fft.ifft2(coefficients).real
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    panels = [image, reconstructed,
              np.log1p(np.abs(np.fft.fftshift(coefficients))),
              np.angle(np.fft.fftshift(coefficients))]
    for ax, shown, name in zip(axes.flat, panels,
                              ['Original', 'IFFT reconstruction', 'Log magnitude', 'Phase']):
        ax.imshow(shown, cmap='twilight' if name == 'Phase' else 'gray')
        ax.set_title(f'{title}: {name}')
        ax.axis('off')
    fig.tight_layout()
    plt.show()
    assert np.allclose(reconstructed, image, atol=1e-12)
    return coefficients


def montage(images, titles, signed=False, ncols=4, figsize=(12, 18)):
    nrows = math.ceil(len(images) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    for ax, image, title in zip(axes.flat, images, titles):
        options = {}
        if signed:
            limit = max(1e-12, float(np.max(np.abs(image))))
            options = dict(cmap='RdBu_r', vmin=-limit, vmax=limit)
        ax.imshow(image, **options)
        ax.set_title(title)
        ax.axis('off')
    for ax in list(axes.flat)[len(images):]:
        ax.axis('off')
    fig.tight_layout()
    plt.show()


# %% [markdown]
# 以每秒 100 次的頻率取樣兩秒，得到 200 個取樣點。訊號 $h(t)=\sin(10\times2\pi t)$（程式中的 `x`，其 FFT 為 `X`，對應下文的 $h$ 與 $H$）每秒重複 10 次；先看它在時間軸上的樣子。

# %%
f = 10  # Frequency, in cycles per second, or Hertz
f_s = 100  # Sampling rate, or number of measurements per second

t = np.linspace(0, 2, 2*f_s, endpoint=False)
x = np.sin(f*2*np.pi*t)

fig, ax = plt.subplots()
ax.plot(t, x)
ax.set_xlabel('Time [s]')
ax.set_ylabel('Signal amplitude');

# %% [markdown]
# 這就是 10 Hz 正弦波在時間域（time domain）的樣子：每 0.1 秒重複一次。

# %% [markdown]
# DFT 將這 200 個數改寫成不同頻率的複數係數。某個係數的幅度大，表示對應的波在訊號中占有較大分量。對實數正弦波，正、負頻率需要成對出現。

# %% [markdown]
# ### 用波表示訊號
#
# 傅立葉級數以離散頻率描述週期函數；傅立葉轉換則以連續頻率描述表現良好（well-behaved）的非週期訊號。對電腦裡長度為 $N$ 的陣列，DFT 是一個可逆的線性座標轉換：使用 $N$ 個複指數基底，就能表示這 $N$ 個取樣值。這不表示原本的連續訊號已被完整量到，取樣與觀測時間仍會限制可恢復的資訊。
#
# ```{dropdown} 「表現良好（well-behaved）」的訊號是什麼意思？
#
# 這是非正式的說法：訊號要滿足某些條件，傅立葉表示才有明確的數學意義。條件多嚴，要看要求哪一種收斂。
#
# **逐點收斂：Dirichlet conditions。** 週期函數在一個週期內絕對可積、只有有限個極值、只有有限個跳躍不連續點時，傅立葉級數在每一點收斂到
#
# $$\frac{f(t^-)+f(t^+)}{2}.$$
#
# 連續點就收斂到 $f(t)$；跳躍點收斂到左右極限的平均。
#
# **均方收斂：$L^2$。** 只要 $\int_0^T|f(t)|^2\,dt<\infty$，前 $N$ 項部分和 $S_N$ 就滿足
#
# $$\lim_{N\to\infty}\int_0^T|f(t)-S_N(t)|^2\,dt=0.$$
#
# 這個條件允許訊號不連續、不可微。它保證整體誤差的能量趨近零，個別點的值仍可能有偏差，例如跳躍點附近的 Gibbs 振盪。影像是有限像素、有限值的陣列，DFT 一定存在而且可逆，所以這些條件只在理解連續理論時需要。
# ```
#
# ```{dropdown} 複數為什麼突然出現？訊號明明是實數
#
# 三角形式的傅立葉級數是
#
# $$h(t)=\frac{a_0}{2}+\sum_{n=1}^{\infty}\left[a_n\cos(n\omega_0t)+b_n\sin(n\omega_0t)\right].$$
#
# Euler's formula $e^{i\theta}=\cos\theta+i\sin\theta$ 給出
#
# $$\cos\theta=\frac{e^{i\theta}+e^{-i\theta}}{2},\qquad
# \sin\theta=\frac{e^{i\theta}-e^{-i\theta}}{2i}.$$
#
# 代入後，每一對 cosine／sine 項變成
#
# $$a_n\cos(n\omega_0t)+b_n\sin(n\omega_0t)
# =\underbrace{\frac{a_n-ib_n}{2}}_{c_n}e^{in\omega_0t}
# +\underbrace{\frac{a_n+ib_n}{2}}_{c_{-n}}e^{-in\omega_0t},$$
#
# 再令 $c_0=a_0/2$，就得到複數指數形式。複數只是換一種寫法，描述的仍是同一個訊號。
#
# 實數訊號的係數滿足 conjugate symmetry $c_{-n}=\overline{c_n}$，所以正負頻率兩項相加是 $2\operatorname{Re}(c_ne^{in\omega_0t})$，虛部互相抵消。這和 DFT 的 Hermitian symmetry $H[-k]=H[k]^*$ 是同一件事。
#
# 改用複數指數的好處是運算簡單：$\frac{d}{dt}e^{i\omega t}=i\omega e^{i\omega t}$，微分只要乘上 $i\omega$；平移只要乘上一個 phase factor；一個複數係數同時記下振幅與相位。
# ```
#
# ```{dropdown} 為什麼非週期訊號的加總會變成積分？
#
# 傅立葉級數的係數是
#
# $$c_n=\frac1T\int_{-T/2}^{T/2}h(s)e^{-i\omega_ns}\,ds,\qquad \omega_n=n\omega_0=\frac{2\pi n}{T}.$$
#
# 相鄰頻率的間隔是 $\Delta\omega=2\pi/T$，所以 $1/T=\Delta\omega/2\pi$。定義有限區間的頻譜 $H_T(\omega)=\int_{-T/2}^{T/2}h(s)e^{-i\omega s}\,ds$，級數可以改寫成
#
# $$h(t)=\frac1{2\pi}\sum_{n=-\infty}^{\infty}H_T(\omega_n)\,e^{i\omega_nt}\,\Delta\omega.$$
#
# 這正是黎曼和的形式。讓 $T\to\infty$：$\Delta\omega\to0$，頻率格點越來越密，$H_T\to H$，黎曼和收斂成積分，就得到連續的 inverse Fourier transform
#
# $$h(t)=\frac1{2\pi}\int_{-\infty}^{\infty}H(\omega)e^{i\omega t}\,d\omega.$$
#
# | | 傅立葉級數 | 傅立葉轉換 |
# |---|---|---|
# | 訊號 | 週期 | 一般非週期 |
# | 頻率 | 離散 $n\omega_0$ | 連續 $\omega$ |
# | 表示 | $\sum$ | $\int$ |
# | 頻率資訊 | 係數 $c_n$ | 頻譜函數 $H(\omega)$ |
#
# 極限成立仍需要適當的可積條件；純 cosine 這類無限延伸的訊號，其傅立葉轉換要用 Dirac delta 表示。
# ```

# %% [markdown]
# ```{dropdown} 從連續積分到 DFT 的取樣格點
# 以 $e^{i\omega t}$ 為基底，連續傅立葉轉換採負指數：
#
# $$H(\omega)=\int_{-\infty}^{\infty}h(t)e^{-i\omega t}\,dt.$$
#
# 以 $t=0$ 為觀測起點、長度 $T=N\Delta t$ 的有限觀測 $H_{[0,T]}(\omega)=\int_0^T h(t)e^{-i\omega t}\,dt$，在取樣夠密且適合數值積分時近似為
#
# $$H_{[0,T]}(\omega)\approx\Delta t\sum_{n=0}^{N-1}h[n]e^{-i\omega n\Delta t}.$$
#
# 上方收合區的 $H_T$ 積分區間是 $[-T/2,T/2]$；這裡的觀測從 $t=0$ 開始，所以換一個符號，避免混用。
#
# DFT 選用 $\omega_k=2\pi k/(N\Delta t)$ 這組正交格點，並省去共同的 $\Delta t$ 縮放，得到
#
# $$H[k]=\sum_{n=0}^{N-1}h[n]e^{-i2\pi kn/N},\qquad
# h[n]=\frac1N\sum_{k=0}^{N-1}H[k]e^{i2\pi kn/N}.$$
#
# 有限序列也可在其他頻率計算其 DTFT；DFT 的 $N$ 個格點已足以表示這個陣列。格點間距為 $1/T$；能否分辨鄰近真實頻率，還受觀測長度、窗函數與雜訊影響。
#
# 對實數 $h[n]$，實部是與 cosine 的內積，虛部是與 sine 內積的**負值**。係數幅度與相位分別是 $|H[k]|$、$\arg H[k]$；正負頻率滿足 $H[-k]=H[k]^*$，索引按 $N$ 取模。
# ```
#
# ```{dropdown} $\omega$ 要怎麼取？為什麼 DFT 只算 $\omega_k$？
#
# 在連續傅立葉轉換裡，$\omega$ 是自由變數，就像 $f(x)$ 的 $x$。每代入一個 $\omega$，就得到訊號在該角頻率的係數 $H(\omega)$。積分 $\int h(t)e^{-i\omega t}dt$ 量的是訊號和頻率 $\omega$ 的複數指數波有多相似：頻率吻合的分量乘上 $e^{-i\omega t}$ 後會留下一個不再振盪的常數項，積分時一路累積；頻率不同的分量相乘後仍在振盪，正負互相抵消。完整的頻譜就是所有 $\omega$ 的 $H(\omega)$。
#
# 實際計算時，訊號只有 $N$ 個取樣，間隔 $\Delta t=1/f_s$，總觀測時間 $T_{\text{total}}=N\Delta t$。DFT 把這段訊號當成週期 $T_{\text{total}}$ 的週期訊號，只檢查在觀測窗內恰好完成整數次振盪的頻率；基本頻率是 $f_0=1/T_{\text{total}}$：
#
# $$\omega_k=2\pi kf_0=\frac{2\pi k}{T_{\text{total}}}=\frac{2\pi k}{N\Delta t},\qquad
# f_k=\frac{k}{N\Delta t}=\frac{kf_s}{N}.$$
#
# 代入 $t_n=n\Delta t$：
#
# $$\omega_kt_n=\frac{2\pi k}{N\Delta t}\,n\Delta t=\frac{2\pi kn}{N}
# \quad\Longrightarrow\quad e^{-i\omega_kt_n}=e^{-i2\pi kn/N}.$$
#
# 所以 DFT 的指數項和連續轉換的 $e^{-i\omega t}$ 是同一回事，只是時間和頻率都離散化了：$t\to n$、$\omega\to k$。
#
# 例：$\Delta t=0.01$ s、$N=1000$，則 $T_{\text{total}}=10$ s，頻率間隔 $\Delta f=1/T_{\text{total}}=f_s/N=0.1$ Hz。$k=1$ 是 10 秒內振盪 1 次（0.1 Hz），$k=10$ 是 1 Hz。
#
# 兩個參數各管一件事：觀測時間 $T_{\text{total}}$ 決定頻率格點的間距，較長的觀測通常較能分開相近的頻率，但實際分辨能力還受窗函數與雜訊影響；取樣頻率 $f_s$ 決定可表示的最高頻率 $f_s/2$。FFT 則是一次算完全部 $N$ 個 $\omega_k$ 的快速方法，結果和逐一計算 DFT 相同。
# ```
#
# ```{dropdown} 為什麼 $k$ 和 $n$ 一樣長？
#
# DFT 是從 $\mathbb C^N$ 到 $\mathbb C^N$ 的線性轉換：$N$ 筆時間資料換成 $N$ 個頻率係數，每一個 $H[k]$ 都用到全部 $N$ 個 $h[n]$。$N=4$ 時寫成矩陣：
#
# $$\begin{bmatrix}H[0]\\H[1]\\H[2]\\H[3]\end{bmatrix}
# =\begin{bmatrix}1&1&1&1\\1&-i&-1&i\\1&-1&1&-1\\1&i&-1&-i\end{bmatrix}
# \begin{bmatrix}h[0]\\h[1]\\h[2]\\h[3]\end{bmatrix}.$$
#
# 這個矩陣可逆，四個係數就能完整還原四筆資料。換句話說，DFT 把同一個向量換到另一組座標表示。
#
# 剛好需要 $N$ 個頻率，原因有兩個。第一，$e^{i2\pi(k+N)n/N}=e^{i2\pi kn/N}$，索引超過 $N-1$ 只會重複既有的基底。第二，這 $N$ 個基底互相正交：
#
# $$\sum_{n=0}^{N-1}e^{i2\pi(k-\ell)n/N}=\begin{cases}N,&k=\ell\\0,&k\ne\ell\end{cases}
# \qquad(k,\ell\in\{0,\dots,N-1\}),$$
#
# 正好構成 $\mathbb C^N$ 的一組基底。
#
# 輸出長度也有和 $N$ 不同的情形：`np.fft.fft(x, n=2048)` 會先 zero-pad，輸出 2048 個係數，但只是同一段資料在更密的頻率上取樣，沒有增加獨立資訊；`rfft` 利用實數訊號的對稱性，只存 $\lfloor N/2\rfloor+1$ 個非負頻率係數，仍可完整還原。反過來，只保留部分係數（例如壓縮或濾波）通常就無法精確還原。
# ```

# %%
X = fp.fft(x)
freqs = fp.fftfreq(len(x), d=1/f_s) # d: Sample spacing (inverse of the sampling rate)
print(freqs, len(x), len(X))
# The first component is np.mean(x) * N
fig, ax = plt.subplots()

ax.stem(freqs, np.abs(X))
ax.set_xlabel('Frequency in Hertz [Hz]')
ax.set_ylabel('Frequency Domain (Spectrum) Magnitude')
ax.set_xlim(-f_s / 2, f_s / 2)
ax.set_ylim(-5, 110);

# %% [markdown]
# 頻譜在 +10 Hz 與 −10 Hz 各有一個峰。理想的數學結果只有這兩個非零係數；數值 FFT 還會留下浮點誤差尺度的小值。因為 forward DFT 沒有除以 $N$，振幅為 1 的 sine 在兩個峰上的係數幅度各是 $N/2=100$。
#
# ````{dropdown} 上面這段 FFT 程式每一行在做什麼？
#
# - `X = fp.fft(x)`：200 個取樣換成 200 個複數係數 `X[k]`，每個係數可寫成幅度與相位 $|X[k]|e^{i\phi_k}$。
# - `freqs = fp.fftfreq(len(x), d=1/f_s)`：`fft` 只回傳 $X[0],\dots,X[N-1]$，不知道每個索引是多少 Hz。`fftfreq` 依取樣間隔 `d` 算出對應頻率 $f_k=kf_s/N$，後半段是負頻率：
#
#   ```python
#   fp.fftfreq(8, d=1/8)
#   # array([ 0.,  1.,  2.,  3., -4., -3., -2., -1.])
#   ```
#
#   因為 $X[k+N]=X[k]$，索引 $k$ 和 $k-N$ 是同一個係數；$k>N/2$ 習慣解讀成負頻率 $k-N$。偶數 $N$ 的 $k=N/2$ 是 Nyquist bin，$+f_s/2$ 和 $-f_s/2$ 落在同一點，SciPy 與 NumPy 都標成 $-f_s/2$。
# - 註解 `The first component is np.mean(x) * N`：$k=0$ 時指數項是 1，$X[0]=\sum x[n]=N\bar x$。這個正弦波平均為 0，所以 $X[0]\approx0$。
# - `ax.stem(freqs, np.abs(X))`：DFT 只有離散的頻率點，所以畫成一根根直線。正負頻率高度相同，來自實數訊號的 $|X[-k]|=|X[k]|$。
# - `set_xlim(-f_s / 2, f_s / 2)` 顯示 $\pm$ Nyquist frequency 之間；`set_ylim(-5, 110)` 只調整顯示範圍，不改變計算結果。
# ````
#
# ```{dropdown} 為什麼峰值是 $NA/2$？怎麼還原振幅？
#
# 取 $x[n]=A\cos(2\pi k_0n/N)$，$k_0$ 是格點上的整數頻率，且非 DC、非 Nyquist。用 Euler's formula 拆成
#
# $$x[n]=\frac A2e^{i2\pi k_0n/N}+\frac A2e^{-i2\pi k_0n/N}.$$
#
# 代入 DFT 計算 $k=k_0$：
#
# $$H[k_0]=\frac A2\sum_{n=0}^{N-1}1+\frac A2\sum_{n=0}^{N-1}e^{-i4\pi k_0n/N}=\frac{NA}{2}+0.$$
#
# 第一項是 $N$ 個 $A/2$ 相加；第二項由正交性等於零。負頻率 $-k_0$ 同樣得到 $NA/2$。最小的例子是 $A=1$、$N=4$：$x=[1,0,-1,0]$ 的 FFT 是 $[0,2,0,2]$。
#
# 反過來，正頻率的實際振幅是 $A_k=2|H[k]|/N$。DC 只有一個頻率點，不乘 2：$H[0]/N=\bar x$ 就是帶正負號的平均值；偶數 $N$ 的 Nyquist bin 同理不乘 2。`H[0]` 是 $N\bar x$，平均值大的訊號（例如像素多為正的影像）DC 就特別大。
#
# 這個公式只在頻率剛好落在格點上時成立；落在格點之間時有 spectral leakage，峰值會變小並擴散到鄰近 bins（見下方「補充：實數 FFT、餘弦轉換與窗函數」與窗函數收合區）。下方程式驗證這些關係。
# ```

# %%
def single_sided_amplitude(signal_values):
    """以 rfft 計算單邊振幅；DC 與偶數長度的 Nyquist bin 不乘 2。"""
    signal_values = np.asarray(signal_values, dtype=float)
    length = signal_values.size
    amplitude = np.abs(np.fft.rfft(signal_values)) / length
    if length % 2 == 0:
        amplitude[1:-1] *= 2
    else:
        amplitude[1:] *= 2
    return amplitude


tiny_cosine = np.array([1.0, 0.0, -1.0, 0.0])
assert np.allclose(np.fft.fft(tiny_cosine), [0, 2, 0, 2])

tone_bin = 10
for amplitude_demo_length in (100, 101):  # 偶數與奇數長度
    amplitude_demo_index = np.arange(amplitude_demo_length)
    amplitude_demo = 0.5 + 3.0 * np.cos(2 * np.pi * tone_bin * amplitude_demo_index
                                        / amplitude_demo_length)
    amplitude_demo_spectrum = np.fft.fft(amplitude_demo)
    amplitudes = single_sided_amplitude(amplitude_demo)
    assert np.isclose(amplitude_demo_spectrum[0], amplitude_demo_length * amplitude_demo.mean())
    assert np.isclose(abs(amplitude_demo_spectrum[tone_bin]), amplitude_demo_length * 3.0 / 2)
    assert np.isclose(amplitudes[0], 0.5)
    assert np.isclose(amplitudes[tone_bin], 3.0)
print("peak of the 10 Hz sine above:", np.abs(X).max(), "= N/2 =", x.size / 2)
print("single-sided amplitude at 10 Hz:", single_sided_amplitude(x).max())

# %% [markdown]
# > 一維 DFT 的延伸資源：
#
# > [https://github.com/elegant-scipy/notebooks/blob/master/notebooks/ch4.ipynb](https://github.com/elegant-scipy/notebooks/blob/master/notebooks/ch4.ipynb)
#
# > [https://scipy-lectures.org/intro/scipy.html?highlight=fft#fast-fourier-transforms-scipy-fftpack](https://scipy-lectures.org/intro/scipy.html?highlight=fft#fast-fourier-transforms-scipy-fftpack)
#
# > [https://dsp.stackexchange.com/questions/23994/meaning-of-real-and-imaginary-part-of-fourier-transform-of-a-signal](https://dsp.stackexchange.com/questions/23994/meaning-of-real-and-imaginary-part-of-fourier-transform-of-a-signal)

# %% [markdown]
# 本章使用 [`scipy.fft`](https://docs.scipy.org/doc/scipy/reference/fft.html)：`fft`／`ifft` 處理一維，`fft2`／`ifft2` 處理二維，`fftn`／`ifftn` 處理多維。`fftfreq` 建立頻率軸，`fftshift` 與 `ifftshift` 在顯示順序和 FFT 儲存順序之間轉換。NumPy 的同名 FFT 函式採用相同的預設正規化。

# %% [markdown]
# ```{dropdown} 補充：實數 FFT、餘弦轉換與窗函數
# 實數訊號的頻譜具有共軛對稱性，`rfft` 只儲存非負頻率部分；反轉換使用 `irfft`，並指定原訊號長度。DCT／DST 分別以餘弦／正弦基底表示資料，反轉換是 `idct`／`idst`。JPEG 的轉換編碼使用 DCT，可把平滑區塊的主要變化集中在少數係數中。
#
# 有限長度的截取可能讓訊號兩端接合時產生跳躍，使能量散到其他頻率，稱為頻譜洩漏（spectral leakage）。`np.hanning`、`np.hamming`、`np.bartlett`、`np.blackman`、`np.kaiser` 等窗函數讓邊界逐漸衰減；代價是主瓣變寬，鄰近頻率較難分開。
#
# 舊版 `scipy.fftpack` 建立在 [FFTPACK](https://www.netlib.org/fftpack/) 上，屬於歷史背景；[FFTW](https://www.fftw.org/) 是另一套 FFT 函式庫。使用本章的 `scipy.fft` 時，請以其文件為準，勿把舊 `fftpack.rfft` 的儲存格式直接套用到新 API。
# ```
#
# ````{dropdown} NumPy 的各種窗函數差在哪裡？
#
# DFT 把觀測窗當成一個週期，首尾若接不上就有跳躍，跳躍需要大量頻率才能表示，能量便漏到遠處的 bins。窗函數 $w[n]$ 讓訊號兩端平順降到接近零，再做 FFT：
#
# $$X_w[k]=\sum_{n=0}^{N-1}x[n]\,w[n]\,e^{-i2\pi kn/N},\qquad
# w_{\text{Hann}}[n]=\frac12\left(1-\cos\frac{2\pi n}{N-1}\right).$$
#
# 每種窗都在 main lobe 寬度與 side lobe 高度之間取捨。下表是 64 點窗的數值（主瓣半寬以 bin 計，旁瓣相對主峰）：
#
# | 函數 | 主瓣半寬 | 最高旁瓣 | 特性 |
# |---|---:|---:|---|
# | 不加窗（rectangular） | 1 | −13 dB | 主瓣最窄，leakage 最嚴重 |
# | `np.bartlett` | 2 | −27 dB | 三角形，形式簡單 |
# | `np.hanning` | 2 | −31 dB | 遠端旁瓣衰減快，常用的起點 |
# | `np.hamming` | 2 | −42 dB | 第一旁瓣較低，遠端衰減較慢 |
# | `np.blackman` | 3 | −58 dB | 旁瓣最低，主瓣最寬 |
# | `np.kaiser(N, beta)` | 依 $\beta$ | 依 $\beta$ | $\beta$ 越大旁瓣越低、主瓣越寬 |
#
# 旁瓣低，弱訊號才不會被遠處強峰的 leakage 蓋過；主瓣寬，兩個相近頻率就較難分開。加窗也會降低峰值，要比較振幅時以窗的總和正規化：
#
# ```python
# window = np.hanning(len(x))
# X_windowed = np.fft.rfft(x * window)
# amplitude = 2 * np.abs(X_windowed) / window.sum()  # 非 DC、非 Nyquist
# ```
#
# 影像的 2D 版本是外積 `np.outer(np.hanning(M), np.hanning(N))`（$M$ 列、$N$ 欄）；讓影像邊緣平滑降到背景值的 soft mask 也是同樣的用途：減少邊界不連續造成的高頻假訊號。
# ````
#
# ```{dropdown} DCT 為什麼只用 cosine 就夠？
#
# DFT 的基底 $e^{-i\theta}=\cos\theta-i\sin\theta$ 同時含 cosine 與 sine。常用的 DCT-II（省略正規化係數）只用 cosine：
#
# $$C[k]=\sum_{n=0}^{N-1}x[n]\cos\!\left[\frac{\pi}{N}\left(n+\tfrac12\right)k\right],\qquad k=0,\dots,N-1.$$
#
# 差別在邊界怎麼延拓。DFT 隱含週期延拓，DCT 則隱含把資料沿邊界鏡射的**偶對稱延拓**。偶函數乘上奇函數仍是奇函數，$\int_{-L}^{L}f(t)\sin(\omega t)\,dt=0$，所以偶延拓後的訊號只剩 cosine 項。原始資料本身不必是偶函數；DCT 換了一組基底與邊界條件，用 $N$ 個 cosine 就能完整表示 $N$ 個實數，而且輸出全為實數。DCT 也能從偶延拓訊號的 DFT 推導出來，本身就屬於傅立葉分析。
#
# 鏡射延拓在邊界處連續，避免週期延拓首尾跳躍造成的 leakage。平滑的自然影像相鄰像素相近，DCT 能把大部分能量集中在少數低頻係數上（energy compaction）。JPEG 把影像切成 $8\times8$ 區塊做 2D DCT，高頻係數量化得較粗，以此壓縮。
#
# 怎麼選：要分析物理頻率、相位或做卷積、平移這類運算，用 DFT／FFT；要以少量係數表示或壓縮影像，DCT 通常較合適。DCT 和加窗都在處理有限長度的邊界：前者改變延拓方式，後者降低邊界附近的權重。
# ```

# %% [markdown]
# ### 頻率與其排序方式（Frequencies and their ordering）

# %% [markdown]
# FFT 的輸出先放零頻率，再放正頻率與負頻率。例如十個 1 組成的陣列沒有起伏，只有零頻率係數不為零。

# %% [markdown]
# (dft)=
#
# **DC 係數**是零頻率係數。依本章的正規化，
#
# $$H[0]=\sum_{n=0}^{N-1}h[n]=N\bar h.$$
#
# 它除以 $N$ 才是訊號平均值。

# %%
N = 10
print(fp.fft(np.ones(N)))

# %% [markdown]
# 接著用九個數觀察共軛對稱。對實數序列，正負頻率的實部相同、虛部符號相反；這裡的「對稱」指頻率 $k$ 與 $-k$，不是直接把未排序陣列左右對折。

# %%
x = np.array([1, 5, 12, 7, 3, 0, 4, 3, 2])
X = fp.fft(x)

with np.printoptions(precision=2):
    print("Real part:     ", X.real)
    print("Imaginary part:", X.imag)

# %% [markdown]
# `fftfreq` 列出每個係數實際對應的頻率：

# %%
print(fp.fftfreq(len(x), d=1))

# %%
# Sort the Fourier coefficients by frequency
freqs = fp.fftfreq(len(x), d=1)
sorted_indices = np.argsort(freqs)
sorted_X = X[sorted_indices]

# Display the sorted real and imaginary parts
with np.printoptions(precision=2):
    print("Real part sorted:     ", sorted_X.real)
    print("Imaginary part sorted:", sorted_X.imag)

# %%
# Use fftshift to Sort the Fourier coefficients by frequency
sorted_X = fp.fftshift(X)

# Display the sorted real and imaginary parts
with np.printoptions(precision=2):
    print("Real part sorted:     ", sorted_X.real)
    print("Imaginary part sorted:", sorted_X.imag)

# %% [markdown]
# 頻率索引會繞回來，是因為取樣後差 $f_s$ 整數倍的頻率完全分不開。
#
# ```{dropdown} $k$ 和 $k+N$ 是同一個頻率嗎？
#
# 在取樣點上無法區分，但對應的連續頻率不同。因為 $n$ 是整數，
#
# $$e^{i2\pi(k+N)n/N}=e^{i2\pi n}\,e^{i2\pi kn/N}=e^{i2\pi kn/N}.$$
#
# 取 $N=8$、$f_s=8$ Hz，則 $f_k=k$ Hz：$k=1$ 是 1 Hz，$k=N+1=9$ 是 9 Hz。兩者的取樣值
#
# $$\cos\!\left(2\pi\tfrac98n\right)=\cos\!\left(2\pi n+2\pi\tfrac18n\right)=\cos\!\left(2\pi\tfrac18n\right)$$
#
# 完全一樣，電腦只看這些樣本時，分不出原始波形是 1 Hz 還是 9 Hz（下圖）。這就是 Nyquist frequency $f_s/2$ 的來源：在帶限條件下，訊號的最高頻率要嚴格低於 $f_s/2$ 才能避免混疊。DFT 只需要 $N$ 個頻率索引，超過的索引只是重複已有的取樣基底。影像也一樣：pixel size $p$ 決定 Nyquist frequency $1/(2p)$，縮小影像前要先 low-pass（例如 `resize(..., anti_aliasing=True)`）。
# ```

# %%
alias_rate = 8
alias_samples = np.arange(alias_rate + 1)
alias_time_fine = np.linspace(0, 1, 801)
low_tone = np.cos(2 * np.pi * 1 * alias_samples / alias_rate)
high_tone = np.cos(2 * np.pi * 9 * alias_samples / alias_rate)
assert np.allclose(low_tone, high_tone)

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(alias_time_fine, np.cos(2 * np.pi * 1 * alias_time_fine), label="1 Hz")
ax.plot(alias_time_fine, np.cos(2 * np.pi * 9 * alias_time_fine), alpha=0.6, label="9 Hz")
ax.plot(alias_samples / alias_rate, low_tone, "o", color="tab:red", label="samples at 8 Hz")
ax.set_xlabel("time [s]")
ax.set_title("1 Hz and 9 Hz give identical samples")
ax.legend(loc="lower right")
fig.tight_layout()
plt.show()

# %% [markdown]
# `fftfreq` 的完整說明見 NumPy 文件：
# [https://numpy.org/doc/stable/reference/generated/numpy.fft.fftfreq.html](https://numpy.org/doc/stable/reference/generated/numpy.fft.fftfreq.html)

# %% [markdown]
# ### 從一維到二維：頻域能做什麼

# %% [markdown]
# 頻域表示有兩個直接用途。它能顯示影像有哪些尺度與方向的變化，也能把卷積改寫成頻譜的逐元素相乘。許多自然影像的低頻能量較強，但重要邊緣、紋理或小物件也可能出現在高頻；係數較小的成分仍可能對辨認特徵有用。

# %% [markdown]
# ## 二維 DFT：影像也是波的組合
#
# 影像的每一個像素值，可由不同方向、不同頻率的二維波加總而成。二維係數仍是複數，保留了幅度與相位。以下先操作單一基底，再看真實圖像的頻譜。

# %% [markdown]
# 對灰階影像使用 `fft2()` 與 `ifft2()`。它們等價於沿每一軸各做一次一維轉換；兩個軸的長度不必相同。

# %% [markdown]
# 二維的連續與離散轉換可對照下列三張原始示意圖。對 $M$ 列、$N$ 欄的影像，兩個軸各用自己的長度：
#
# $$H[k_y,k_x]=\sum_{y=0}^{M-1}\sum_{x=0}^{N-1}
# h[y,x]e^{-2\pi i(k_y y/M+k_x x/N)}.$$
#
# 反轉換使用正指數，並除以 $MN$。影像的 DC 係數為像素總和。第二張原始示意圖把 $1/(MN)$ 放在 forward 轉換，而且用 $M$ 表示 x 軸（欄）長度、$N$ 表示 y 軸（列）長度，與本章相反；係數會差 $MN$ 倍。本章的計算一律以上面的公式與 `scipy.fft` 的慣例為準。
#
# ```{dropdown} 將各個二維基底加回像素值
# 逆轉換為
#
# $$h[y,x]=\frac1{MN}\sum_{k_y=0}^{M-1}\sum_{k_x=0}^{N-1}
# H[k_y,k_x]e^{2\pi i(k_y y/M+k_x x/N)}.$$
#
# 每個 $H[k_y,k_x]$ 指定一個基底的係數。改變 $k_x,k_y$ 會改變波的頻率向量，條紋延伸方向與這個向量垂直。真實影像的頻譜滿足 $H[-k_y,-k_x]=H[k_y,k_x]^*$，所以一對共軛基底加總後的虛部抵消。
# ```
#
# 下面操作 128×128 的基底。控制項的 amplitude 表示**頻譜係數大小**：非自共軛頻率放入一對大小為 $a$ 的係數時，空間波的振幅是 $2a/128^2$。DC 只有一個獨立係數，cosine 產生常數 $a/128^2$，sine 在 DC 為零。

# %%
# 圖片來源： https://drive.google.com/uc?id=1ArBNhQHt4OHQX6fGRsQP80J9I8e8GpyI
display(Image(filename=str(image_path('ch03-cell28-1.png'))))

# %%
# 圖片來源： https://drive.google.com/uc?id=1AyaTNoPLbMAmpS3eruaZiA9JsiuQtQYk
display(Image(filename=str(image_path('ch03-cell28-2.png'))))

# %%
# 圖片來源： https://upload.wikimedia.org/wikipedia/commons/f/fa/2D_Fourier_Transform_and_Base_Images.png
display(Image(filename=str(image_path('ch03-cell28-3.png'))))

# %%
basis_spectrum, basis_image = coefficient_basis(128, 5, 2, 1.0, 'cosine')
show_images(fp.fftshift(np.abs(basis_spectrum)), basis_image,
            titles=['Two conjugate FFT coefficients', '128 x 128 cosine basis'])
for kind in ('cosine', 'sine'):
    _, dc_image = coefficient_basis(128, 0, 0, 1.0, kind)
    assert np.allclose(dc_image, 1 / 128**2 if kind == 'cosine' else 0)
lab('fourier_basis', n=128, kx=5, ky=2, amplitude=1.0)

# %% [markdown]
# 頻譜上成對的亮點來自實數影像的共軛對稱，cosine 和 sine 都會出現。只要正負頻率落在不同位置，兩者的 magnitude 就相同，差別只在相位。
#
# ```{dropdown} 換成 sine，頻譜的兩個亮點會改變嗎？
#
# 對原點的對稱性不同：cosine 是偶函數，$h(-y,-x)=h(y,x)$；sine 是奇函數，$h(-y,-x)=-h(y,x)$。這裡指 $y,x$ **同時**取負，和分別對兩軸鏡射是不同的操作。
#
# 兩者都拆成一對共軛頻率，所以頻譜在 $(k_y,k_x)$ 與 $(-k_y,-k_x)$ 都有亮點：
#
# $$\cos\theta=\frac{e^{i\theta}+e^{-i\theta}}{2},\qquad
# \sin\theta=\frac{e^{i\theta}-e^{-i\theta}}{2i}.$$
#
# 以正規化係數（未正規化 DFT 除以 $NM$）表示，振幅 $A$ 的光柵在兩個亮點上的係數是
#
# | | cosine | sine |
# |---|---|---|
# | $(k_y,k_x)$ | $A/2$ | $A/(2i)=-iA/2$ |
# | $(-k_y,-k_x)$ | $A/2$ | $+iA/2$ |
# | 係數性質 | 實數、偶對稱 | 純虛數、奇對稱 |
# | 相位 | $0$ | $\mp\pi/2$ |
#
# 所以 magnitude 圖完全相同，兩個非零係數的相位各差 $\pi/2$。這需要 $(k_y,k_x)$ 與 $(-k_y,-k_x)$ 按各軸長度取模後是不同位置；若兩者重合（DC，或各軸都在 0 或 Nyquist），sine 的取樣全為零，cosine 只剩一個實數係數，也就是上方基底程式檢查的 DC 情形。這也是任何實數影像都滿足 $H(-k)=\overline{H(k)}$、$|H(-k)|=|H(k)|$ 的特例。上方互動圖可以切換 cosine／sine 觀察；下方以 $(k_y,k_x)=(14,4)$ 的光柵驗證。
# ```

# %%
basis_shape = (64, 64)
basis_y, basis_x = np.mgrid[:basis_shape[0], :basis_shape[1]]
basis_k = (14, 4)
basis_argument = 2 * np.pi * (basis_k[0] * basis_y / basis_shape[0]
                              + basis_k[1] * basis_x / basis_shape[1])
cosine_spectrum = np.fft.fft2(np.cos(basis_argument))
sine_spectrum = np.fft.fft2(np.sin(basis_argument))
mirror_k = (-basis_k[0] % basis_shape[0], -basis_k[1] % basis_shape[1])

assert np.allclose(np.abs(cosine_spectrum), np.abs(sine_spectrum), atol=1e-9)
assert np.isclose(cosine_spectrum[basis_k], basis_y.size / 2)
assert np.isclose(sine_spectrum[basis_k], -0.5j * basis_y.size)
assert np.isclose(sine_spectrum[mirror_k], 0.5j * basis_y.size)
print("phase at (14, 4): cosine", np.angle(cosine_spectrum[basis_k]),
      "sine", np.angle(sine_spectrum[basis_k]))

# %% [markdown]
# ### Gengar：轉換後還能回到原圖嗎？
#
# 將 RGBA 圖片疊在白底上，轉成灰階，再計算 FFT 與 IFFT。比較重建誤差，確認改變表示方式並沒有刪掉資訊。

# %%
gengar = read_gray('gengar.png')
freq = fp.fft2(gengar)
gengar_reconstructed = real_ifft2(freq)
print('maximum reconstruction error:', np.max(np.abs(gengar_reconstructed - gengar)))
assert np.allclose(gengar, gengar_reconstructed, atol=1e-12)
show_images(gengar, gengar_reconstructed, titles=['Gengar', 'FFT then IFFT'])

# %% [markdown]
# 這裡先轉成灰階，只需要一次 2D FFT。彩色影像也能直接轉換，但要指定軸。
#
# ```{dropdown} 彩色（RGB）影像可以直接做 FFT 嗎？
#
# 可以，但每個色彩通道要各做一次 2D FFT。RGB 陣列的 shape 是 `(rows, cols, 3)`，而 `np.fft.fft2` 預設轉換**最後兩個軸**，也就是欄方向與色彩軸；空間頻譜要寫成 `np.fft.fft2(rgb, axes=(0, 1))`。下方程式檢查兩者的差異。
#
# 三個頻譜分別描述紅、綠、藍通道的亮度如何隨位置變化，代表的是空間頻率，與光的波長無關。傅立葉轉換是線性的，所以灰階 $Y=w_RR+w_GG+w_BB$ 的頻譜可以從三個**複數**頻譜加權得到：$F_Y=w_RF_R+w_GF_G+w_BF_B$。先取絕對值再加權就會算錯，因為各通道的相位不同。若想知道某個空間頻率在三通道的總強度，可以用 $|F_R|^2+|F_G|^2+|F_B|^2$。
#
# 分析紋理、邊緣與方向時，灰階通常已足夠也較好解釋；顏色本身有紋理時（例如亮度相近的紅綠條紋）才需要保留通道。JPEG 則先轉到 YCbCr，再對亮度與色度分別做 DCT。接下來的頻域濾波與復原範例都使用灰階；金字塔段落另外示範 RGB 多通道處理。
# ```

# %%
rgb_image = read_rgb('pikachu.png')
rgb_spectra = np.fft.fft2(rgb_image, axes=(0, 1))
wrong_axes_spectra = np.fft.fft2(rgb_image)  # 轉換的是 (cols, channel) 兩軸
assert not np.allclose(rgb_spectra, wrong_axes_spectra)
assert np.allclose(rgb_spectra[..., 1], np.fft.fft2(rgb_image[..., 1]))

luma_weights = np.array([0.2126, 0.7152, 0.0722])
luma_image = rgb_image @ luma_weights
luma_spectrum = np.fft.fft2(luma_image)
assert np.allclose(luma_spectrum, rgb_spectra @ luma_weights)
assert not np.allclose(np.abs(luma_spectrum), np.abs(rgb_spectra) @ luma_weights)

show_images(*(np.log1p(np.abs(np.fft.fftshift(rgb_spectra[..., channel])))
              for channel in range(3)),
            titles=['red spectrum', 'green spectrum', 'blue spectrum'])

# %% [markdown]
# #### 繪製頻率頻譜（Plotting the frequency spectrum）

# %% [markdown]
# 幅度圖顯示每個頻率係數的大小。DC 經常比其他係數大很多，直接用線性色階顯示時，較小的係數會看不清楚。

# %% [markdown]
# 使用 `log1p(abs(H))` 壓縮顯示範圍，再用 `fftshift` 把 DC 移到中心。取對數與位移只用於顯示；反轉換仍使用原本的複數係數。
#
# ```{dropdown} 為什麼 DC 係數通常最大？為什麼頻譜要取對數？
#
# $k_y=k_x=0$ 時指數項等於 1，所以 $H[0,0]=\sum h[y,x]=NM\bar h$。DC 是所有像素的總和，其他係數只描述相對於平均值的變化。一般影像的像素值多半為正，平均亮度又遠大於像素間的起伏，所以 DC 遠大於其他係數。例如 $4\times4$ 影像全為 100 時，$H[0,0]=1600$，其他係數全為 0；若四列依序是 $[100,101,100,99]$、$[99,100,101,100]$、$[100,99,100,101]$、$[101,100,99,100]$，平均仍是 100，$H[0,0]$ 仍是 1600，其他係數的絕對值最大只有 8。
#
# DC 很大是因為影像平均值很大，DFT 本身沒有這個性質。平均為零的 cosine 光柵 $H[0,0]=0$；先做 mean subtraction $h-\bar h$，DC 變成 0，其他係數完全不變。
#
# 頻譜的動態範圍因此很大，直接顯示時只看得到中央一個亮點。`np.log1p(np.abs(H))` 計算 $\log(1+|H|)$，壓縮動態範圍，也避免 $\log 0$：
#
# | 成分 | $\lvert H\rvert$ | $\log(1+\lvert H\rvert)$ |
# |---|---:|---:|
# | DC | 100000 | 11.51 |
# | 低頻 | 1000 | 6.91 |
# | 高頻 | 10 | 2.40 |
#
# 對數只改變顯示，計算濾波或復原時仍要用原始的複數頻譜。
# ```

# %%
show_images(np.log1p(np.abs(fp.fftshift(freq))), titles=['Gengar: centered log spectrum'])

# %% [markdown]
# ### Lucario 與 Pikachu：幅度、相位、重建
#
# 對另外兩張圖做相同操作，並排觀察原圖、重建、對數幅度與相位。這一段改用 `numpy.fft`，也可與 SciPy 的結果互相比對。

# %%
lucario = read_gray('lucario.png')
freq1 = draw_spectrum_panels(lucario, 'Lucario')

# %% [markdown]
# Lucario 的頻譜中，低頻通常較強；不同方向的紋理也會留下對應的頻率分布。相位圖雖然看起來雜亂，重建時仍需要它決定各頻率如何疊合。
#
# ```{dropdown} np.angle 怎麼算？為什麼 $H=|H|e^{i\phi}$？
#
# 把係數 $H=a+bi$ 看成複數平面上的點 $(a,b)$。長度 $|H|=\sqrt{a^2+b^2}$，與正實軸的夾角 $\phi$ 滿足 $a=|H|\cos\phi$、$b=|H|\sin\phi$，所以
#
# $$H=|H|(\cos\phi+i\sin\phi)=|H|e^{i\phi},$$
#
# 最後一步用的是 Euler's formula。這是任何非零複數都能寫成的極形式，和 DFT 沒有特別關係。對應的 NumPy 函式是
#
# $$\texttt{np.abs}(H)=|H|,\qquad \texttt{np.angle}(H)=\operatorname{atan2}(\operatorname{Im}H,\operatorname{Re}H)\in[-\pi,\pi].$$
#
# 使用 `atan2` 而非 $\arctan(b/a)$，是因為它能依 $a,b$ 的正負判斷象限；$a=0$ 時也能計算。例：$3+4i$ 的 `np.abs` 是 5，`np.angle` 是 0.9273 rad（約 $53.13^\circ$），`5 * np.exp(1j * 0.9273)` 回到 $3+4i$。
#
# `fftshift` 只搬動係數位置，不改相位值。$|H|=0$ 時相位沒有定義，NumPy 仍會依實部與虛部的符號回傳一個角度；振幅很小的頻率，相位值接近雜訊，不值得解讀。
# ```

# %% [markdown]
# 用同樣的色彩轉換與 FFT 流程處理 Pikachu，準備比較兩張圖的頻譜。

# %%
pikachu = read_gray('pikachu.png')
freq2 = draw_spectrum_panels(pikachu, 'Pikachu')

# %% [markdown]
# ### 交換幅度與相位
#
# 保留 Lucario 的幅度，換入 Pikachu 的相位，再反向交換一次。操作的是 $|H|$ 與 $\arg H$，不是實部與虛部。兩張圖必須有相同尺寸，才能逐係數組合。

# %%
assert lucario.shape == pikachu.shape, 'Phase exchange requires matching original image dimensions.'
combined = np.abs(freq1) * np.exp(1j * np.angle(freq2))
lucario_magnitude_pikachu_phase = real_ifft2(combined)
show_images(lucario_magnitude_pikachu_phase,
            titles=['Lucario magnitude + Pikachu phase'])

# %%
combined = np.abs(freq2) * np.exp(1j * np.angle(freq1))
pikachu_magnitude_lucario_phase = real_ifft2(combined)
show_images(pikachu_magnitude_lucario_phase,
            titles=['Pikachu magnitude + Lucario phase'])

# %% [markdown]
# 在這兩張圖上，交換後的輪廓明顯受到相位來源影響。相位控制各個波如何在空間中對齊；幅度仍保留尺度、方向與能量分布，也會改變重建結果。完整重建需要兩者。
#
# ```{dropdown} 為什麼整張圖平移後，幅度不變？
# 若將有限影像做整數像素的循環平移（`np.roll`），頻譜只多出隨頻率變化的相位因子，其絕對值為 1，因此幅度不變。平移若伴隨裁切或補零，邊界內容改變，幅度通常也會跟著變。這不表示幅度沒有空間資訊：例如水平與垂直條紋的幅度峰會落在不同方向。
# ```

# %% [markdown]
# (convolution)=
#
# ## 卷積定理：在頻域做 Gaussian 平滑

# %% [markdown]
# **卷積定理（convolution theorem）**：空間域的卷積，等於頻率域的逐元素相乘。以下沿用示意圖的符號，$f$ 是影像、$h$ 是核，頻譜分別寫成 $F$、$H$，則 $f*h\leftrightarrow FH$。前面以 $H$ 表示影像頻譜，從這裡起 $H$ 專指核的頻譜。原本要在每個像素加權加總的運算，換到頻率域只剩乘法。

# %%
# 圖片來源： https://drive.google.com/uc?id=1B5QZeuQ3NiujL7GZjN69DMWR7NoBwuXq
display(Image(filename=str(image_path('ch03-cell46-1.png'))))

# %% [markdown]
# 頻率域濾波的基本步驟如下圖：

# %%
# 圖片來源： https://drive.google.com/uc?id=1BAhUknFnpeQeRdqO8LaviZksTv7l_nQ-
display(Image(filename=str(image_path('ch03-cell47-1.png'))))

# %% [markdown]
# ### Dragonite：直接相乘兩個頻譜
#
# 建立與影像同尺寸、標準差為 1 的 Gaussian 核，先讓權重總和為 1，再把核中心移到 FFT 原點。影像頻譜與核頻譜逐元素相乘，IFFT 後得到平滑影像。這裡沒有擴大 FFT 陣列，對應週期邊界的 circular convolution。

# %%
dragonite = read_gray('dragonite.png')
gauss_kernel = gaussian_psf(dragonite.shape, std=1)
freq = fp.fft2(dragonite)
freq_kernel = fp.fft2(fp.ifftshift(gauss_kernel))
convolved = freq * freq_kernel
im1 = real_ifft2(convolved)
assert np.isclose(im1.mean(), dragonite.mean())
fig, axes = plt.subplots(2, 3, figsize=(13, 8))
for ax, image, title in zip(axes.flat,
        [dragonite, gauss_kernel, im1,
         np.log1p(np.abs(fp.fftshift(freq))),
         np.log1p(np.abs(fp.fftshift(freq_kernel))),
         np.log1p(np.abs(fp.fftshift(convolved)))],
        ['Dragonite', 'Normalized Gaussian: std=1', 'Circular convolution',
         'Image spectrum', 'Kernel spectrum', 'Output spectrum']):
    ax.imshow(image)
    ax.set_title(title)
    ax.axis('off')
fig.tight_layout()
plt.show()

# %% [markdown]
# ### Lucario：用 `fftconvolve` 計算線性卷積
#
# 改用 11×11、標準差為 1 的 Gaussian 核。`fftconvolve` 會處理足夠的 padding，計算線性卷積，再依 `mode="same"` 裁成輸入尺寸。它包含 FFT、頻譜逐元素相乘與 IFFT，並非只做一次乘法。

# %%
im = lucario
gauss_kernel = gaussian_psf((11, 11), std=1)
im_blurred = signal.fftconvolve(im, gauss_kernel, mode='same')
show_images(im, gauss_kernel, im_blurred,
            titles=['Lucario', '11 x 11 Gaussian: std=1', 'Linear FFT convolution'])

# %% [markdown]
# 比較原圖與模糊後的頻譜（spectrum）：Gaussian 核壓低高頻，外圍會明顯變暗。

# %%
show_images(np.log1p(np.abs(fp.fftshift(fp.fft2(im)))),
            np.log1p(np.abs(fp.fftshift(fp.fft2(im_blurred)))),
            titles=['Original spectrum', 'Blurred spectrum'])

# %% [markdown]
# ### 空間卷積與 FFT 卷積的時間比較
#
# 使用 Python 的 [`timeit`](https://docs.python.org/zh-tw/3/library/timeit.html) 量測執行時間。使用 3×3、標準差為 3 的核，每種方法量測 100 次。空間法明確指定 `method="direct"`，避免 `signal.convolve` 自動改選 FFT。先確認兩者輸出一致，再比較時間分布。小核的直接法未必比 FFT 慢；可在完成本例後自行改變核大小。

# %%
im = lucario
gauss_kernel = gaussian_psf((3, 3), std=3)
def direct_convolution():
    return signal.convolve(im, gauss_kernel, mode='same', method='direct')
def fft_convolution():
    return signal.fftconvolve(im, gauss_kernel, mode='same')
im_blurred1 = direct_convolution()
im_blurred2 = fft_convolution()
assert np.allclose(im_blurred1, im_blurred2, atol=1e-12)
times1 = timeit.repeat(direct_convolution, number=1, repeat=100)
times2 = timeit.repeat(fft_convolution, number=1, repeat=100)
show_images(im, im_blurred1, im_blurred2,
            titles=['Lucario', 'Direct convolution', 'FFT convolution'])

# %%
fig, ax = plt.subplots(figsize=(8, 5))
boxes = ax.boxplot([times1, times2], patch_artist=True,
                  tick_labels=['direct', 'FFT'])
for patch, color in zip(boxes['boxes'], ['#5aa9df', '#f2a65a']):
    patch.set_facecolor(color)
ax.set_ylabel('Time per call [s]')
ax.set_title('Same image, same normalized 3 x 3 kernel')
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 頻率域濾波：高通與低通

# %% [markdown]
# ### 高通濾波器（High-Pass Filter, HPF）

# %% [markdown]
# 高通濾波器移除低頻，保留較快速的空間變化，因此常顯示邊緣與細節，也會保留同頻帶的雜訊。以下使用 Gengar，將中心的一塊方形低頻區設為零。

# %% [markdown]
# 計算 `fft2` 後，用 `frequency_indices` 在 FFT 儲存順序上直接建立以零頻率為中心的方形遮罩（`square_lowpass`），相乘後以 `ifft2` 回到影像；`fftshift` 只在顯示遮罩與頻譜時使用。遮罩對 $\pm k$ 對稱，正負共軛頻率成對處理，才能得到實數輸出。

# %%
show_images(gengar, titles=['Gengar'])

# %%
gengar_fft = fp.fft2(gengar)
show_images(np.log1p(np.abs(fp.fftshift(gengar_fft))), titles=['Original spectrum'])

# %%
low_mask20 = square_lowpass(gengar.shape, 20)
high_mask20 = ~low_mask20
high_fft20 = gengar_fft * high_mask20
assert low_mask20.sum() == 41**2
show_images(fp.fftshift(high_mask20), np.log1p(np.abs(fp.fftshift(high_fft20))),
            titles=['High-pass mask: 41 x 41 center removed', 'Filtered spectrum'])

# %% [markdown]
# 高通結果含有正、負響應。使用以零為中心的對稱色階，就能同時看見邊緣兩側；把負值截成零會改變結果。

# %%
high20 = real_ifft2(high_fft20)
limit = np.max(np.abs(high20))
fig, ax = plt.subplots(figsize=(5, 5))
ax.imshow(high20, cmap='RdBu_r', vmin=-limit, vmax=limit)
ax.set_title('Signed high-pass output: K=20')
ax.axis('off')
plt.show()

# %% [markdown]
# ### 從截止索引 1 看到 24
#
# 用同一張圖逐步加大被移除的中央方形。$K$ 是各軸保留／排除的最大頻率索引，方形邊長為 $2K+1$，不是一個徑向截止頻率。下方完整列出 24 個高通結果。

# %%
cutoffs = list(range(1, 25))
lowpass_results = [real_ifft2(gengar_fft * square_lowpass(gengar.shape, f)) for f in cutoffs]
highpass_results = [real_ifft2(gengar_fft * ~square_lowpass(gengar.shape, f)) for f in cutoffs]
for low, high in zip(lowpass_results, highpass_results):
    assert np.allclose(low + high, gengar, atol=1e-12)
montage(highpass_results, [f'High-pass K={f}' for f in cutoffs], signed=True)

# %% [markdown]
# ### 低通濾波器（Low-Pass Filter, LPF）

# %% [markdown]
# 低通保留中央的低頻區，移除外圍高頻。它能保留較大尺度的輪廓，但細節與銳利邊緣會一起減少。

# %% [markdown]
# 對同一組 FFT 係數套上互補遮罩：高通排除的中央方形，就是低通保留的區域。

# %% [markdown]
# 先看 $K=20$ 的結果。中央區塊包含每一軸索引 −20 到 20，因此是 **41×41**。

# %%
low_fft20 = gengar_fft * low_mask20
low20 = real_ifft2(low_fft20)
show_images(low20, titles=['Low-pass K=20'])

# %% [markdown]
# 查看套過低通遮罩的頻譜，確認中心保留、外圍變成零。

# %%
show_images(np.log1p(np.abs(fp.fftshift(low_fft20))), titles=['Low-pass spectrum: K=20'])

# %% [markdown]
# 用相同的 24 個截止索引計算低通結果；與前面的高通形成一組互補比較。

# %%
montage(lowpass_results, [f'Low-pass K={f}' for f in cutoffs])

# %% [markdown]
# $K$ 愈大，低通保留的頻帶愈寬，影像細節逐漸增加。互動圖可以逐一切換截止索引，同時比較遮罩、低通和保留正負值的高通結果。

# %%
lab('filter_sweep', original=gengar, cutoffs=cutoffs,
    lowpass=lowpass_results, highpass=highpass_results,
    spectrum=np.log1p(np.abs(fp.fftshift(gengar_fft))))

# %% [markdown]
# ## 去卷積：已知模糊核時如何復原影像？

# %% [markdown]
# 先用標準差為 3 的 Gaussian 核模糊 Gengar，再使用同一個核的 Fourier transform 嘗試反演。這一次仍採同尺寸 FFT，模糊與復原使用一致的週期邊界。

# %%
im = gengar
gauss_kernel = gaussian_psf(im.shape, std=3)
freq_kernel = fp.fft2(fp.ifftshift(gauss_kernel))
im_blur = real_ifft2(fp.fft2(im) * freq_kernel)
show_images(im, gauss_kernel, im_blur,
            titles=['Gengar', 'Normalized Gaussian: std=3', 'Blurred image'])

# %% [markdown]
# ### 反濾波與差值圖
# 理想的無雜訊模型為 $G=HF$，在 $H\ne0$ 時可以除以 $H$。實際數值中，接近零的 $H$ 會放大捨入誤差；分母加上很小的 $\epsilon$，等於捨棄這些頻率。設定 $\epsilon=10^{-12}$，計算 $G/(H+\epsilon)$，並把重建與原圖的差值畫出來。

# %%
inverse_epsilon = 1e-12
inverse_transfer = 1 / (freq_kernel + inverse_epsilon)
im_restored = real_ifft2(fp.fft2(im_blur) * inverse_transfer)
inverse_difference = im_restored - im
print('inverse epsilon:', inverse_epsilon)
print('maximum absolute restoration error:', np.max(np.abs(inverse_difference)))
print('restoration MSE:', np.mean(inverse_difference**2))
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, image, title in zip(axes.flat,
        [im, im_blur, im_restored, inverse_difference],
        ['Gengar', 'Blurred', 'Approximate inverse', 'Restored minus original']):
    if title == 'Restored minus original':
        limit = max(1e-12, np.max(np.abs(image)))
        ax.imshow(image, cmap='RdBu_r', vmin=-limit, vmax=limit)
    else:
        ax.imshow(image)
    ax.set_title(title)
    ax.axis('off')
fig.tight_layout()
plt.show()

# %%
print('difference array shape:', inverse_difference.shape)
print(inverse_difference)

# %% [markdown]
# 差值主要來自分母加入 $\epsilon$ 後的偏差。標準差為 3 的 Gaussian 在超過一半的頻率上 $|H|<10^{-12}$，這些係數的 $H/(H+\epsilon)$ 接近 0，近似反演因此接近原圖的低通版本，最大差值出現在銳利邊緣（約 0.3）；浮點捨入的貢獻只在 $10^{-4}$ 等級。核響應較強、或 $\epsilon$ 選得較小時，差值會跟著變小；不能從這張差值圖推論每次無雜訊去卷積都必然丟失資訊。

# %% [markdown]
# ```{dropdown} 為什麼含雜訊時除以 $H$ 特別危險？
# 若 $G=HF+N$，直接反演得到 $G/H=F+N/H$。當 $|H|$ 很小，雜訊會被大幅放大。加入 $\epsilon$ 後，訊號項也改成 $H/(H+\epsilon)F$，所以這是帶偏差的近似；它不是適用於所有模糊核的最佳正則化。一般反濾波器也不能直接等同於高通濾波器。
# ```

# %% [markdown]
# ### 帶雜訊的影像：`unsupervised_wiener`

# %% [markdown]
# 改用 2×2 box PSF，以線性卷積產生模糊圖，再加入標準差為模糊圖標準差一半的 Gaussian 雜訊。`unsupervised_wiener` 會從模型與資料估計相關的精度參數。固定亂數種子方便比較，並觀察它恢復的輪廓與殘留誤差。
#
# [`scikit-image restoration 文件`](https://scikit-image.org/docs/stable/api/skimage.restoration.html#skimage.restoration.unsupervised_wiener)說明此函式的模型、回傳值與參數。產生影像的 `same` 線性卷積與復原器的頻域模型在邊界處可能不同，判讀邊界時要把這個差別算進去。

# %%
im = gengar
n = 2
psf = np.ones((n, n)) / n**2
im1 = conv2(im, psf, 'same')
rng = np.random.default_rng(42)
im1 = im1 + 0.5 * im1.std() * rng.standard_normal(im1.shape)
im2, chains = ski.restoration.unsupervised_wiener(im1, psf, rng=42)
show_images(im, im1, im2,
            titles=['Gengar', 'Noisy blurred image', 'Self-tuned restoration'])

# %% [markdown]
# ## Moon landing：去除週期性干擾

# %% [markdown]
# 登月影像有規律條紋。先看原圖與頻譜，再比較「直接縮窄頻帶」及「針對強峰抑制」兩種做法。這張 `moonlanding.png` 本身已有干擾，直接分析它的頻譜。

# %%
image = ski.io.imread(image_path('moonlanding.png'))
assert image.ndim == 2
M, N = image.shape
show_images(image, titles=['Moon landing: original image'])
print(image.shape, image.dtype)

# %% [markdown]
# 2D FFT 等於先對每一列做一維 FFT，再對每一欄做一次，順序可以對調。

# %%
F = fp.fft2(image)
F_magnitude = fp.fftshift(np.abs(F))

# %% [markdown]
# 顯示前同樣先取對數，壓縮數值範圍：

# %%
show_images(np.log1p(F_magnitude), titles=['Moon landing: log spectrum'], cmap='viridis')

# %%
keep_fraction = 0.1
ky_moon, kx_moon = frequency_indices(image.shape)
# Retain signed frequencies within 10% of each axis length; paired at both ends.
moon_low_mask = ((np.abs(ky_moon) < M * keep_fraction)
                 & (np.abs(kx_moon) < N * keep_fraction))
im_fft2 = F * moon_low_mask
show_images(fp.fftshift(moon_low_mask),
            np.log1p(np.abs(fp.fftshift(im_fft2))),
            titles=['Symmetric low-pass mask', 'Filtered spectrum'])

# %%
im_new = real_ifft2(im_fft2)
show_images(im_new, titles=['Moon landing: low-pass reconstruction'])

# %% [markdown]
# 低通會一起移除干擾與高頻細節。接著改用頻譜峰值找候選干擾：先保護中心低頻區，再將其餘幅度超過第 98 百分位的係數成對壓掉。強峰也可能來自真實紋理，因此要比較輸出影像，不能把所有高頻峰都當成雜訊。

# %%
F = fp.fft2(image)
K = 40
# Protect a symmetric 81 x 81 (|k| <= 40) low-frequency block before scoring peaks.
protected_center = square_lowpass(image.shape, K)
peak_scores = np.abs(F).copy()
peak_scores[protected_center] = 0
threshold98 = np.percentile(peak_scores, 98)
remove_peaks = (peak_scores >= threshold98) & ~protected_center
neg_rows = (-np.arange(M)) % M
neg_cols = (-np.arange(N)) % N
remove_peaks |= remove_peaks[np.ix_(neg_rows, neg_cols)]
F_dim = F * ~remove_peaks
image_filtered = real_ifft2(F_dim)
print('98th-percentile amplitude:', threshold98)
print('removed Fourier coefficients:', np.count_nonzero(remove_peaks))
show_images(np.log1p(np.abs(fp.fftshift(F_dim))),
            titles=['Spectrum after paired peak suppression'], cmap='viridis')
show_images(image, im_new, image_filtered,
            titles=['Original moon landing', 'Low-pass', 'Peak suppression'])

# %% [markdown]
# ## 影像金字塔：在多個尺度看同一張圖

# %% [markdown]
# 影像中的物件可能有不同大小。尋找人臉時，可以先建立一組由大到小的影像，在各尺度中搜尋；編輯影像時，也可以分開處理大尺度明暗與局部細節。這就是影像金字塔的用途。
#
# Gaussian pyramid 從原圖開始，每次先平滑，再取較少的像素，逐層得到較小的影像。下方第一張原始示意圖展示金字塔的層級與尺度；第二張是 Laplacian pyramid 的分解與重建流程，符號說明見其後的收合區。
#
# 可重建的 residual Laplacian pyramid 儲存「某一層 Gaussian image 減去下一個粗層放大後的影像」，再保留最粗層；重建時按同一個放大操作逐層加回差值。稍後呼叫的 scikit-image `pyramid_laplacian` 採用另一種每層高通定義，兩者的輸出不能直接混用。

# %%
# 圖片來源： https://drive.google.com/uc?id=1BLZ-Chch9k3r9EHNsnkbi75maq_a7n-y
display(Image(filename=str(image_path('ch03-cell101-1.png'))))

# %%
# 圖片來源： https://drive.google.com/uc?id=1BOq0GkhwEvPCRG6YGpZCClzvcVryP1RQ
display(Image(filename=str(image_path('ch03-cell101-2.png'))))

# %% [markdown]
# ```{dropdown} 第二張示意圖的 $L$、$I$、$Q$、$H_0$、$H_1$ 各是什麼？
#
# 這張圖是 Burt 與 Adelson 的 Laplacian pyramid：左半邊分解，右半邊重建。
#
# - 黃色的 $I$、$L_1$、$L_2$ 是 Gaussian pyramid。$L$ 是低通濾波器，$\downarrow2$ 每隔一個像素取一個，得到較粗的一層。
# - $\uparrow2$ 把粗層放大，白色小框的 $I$ 是插值濾波器（和左上角的輸入影像 $I$ 同名、意思不同），兩者合起來就是 expand。原圖減去 expand 後的粗層（黑點旁的 $-$），得到藍色的 $H_0$；$L_1$ 再做一次得到 $H_1$。
# - 藍色的 $H_0$、$H_1$ 就是 Laplacian pyramid 的 band-pass 影像，即相鄰兩個尺度之間少掉的細節：
#
#   $$H_0=I-\mathrm{expand}(L_1),\qquad H_1=L_1-\mathrm{expand}(L_2).$$
#
#   $H_0$、$H_1$ 與最粗層 $L_2$ 合起來，才能重建原圖。
# - $Q$ 是量化器（quantizer），用來壓縮：把係數除以間距 $\Delta$ 後四捨五入，只存整數等級。例如 $\Delta=4$ 時，$[-12.3,-5.8,0.7,6.2,13.9]$ 量化成 $[-3,-1,0,2,3]$，重建為 $[-12,-4,0,8,12]$。自然影像的 Laplacian 係數多半接近零，量化後有更多 0，後續編碼就更省空間；$\Delta$ 越大越省，失真也越大。
# - 右半邊由粗到細加回去：$L_2$ 經 expand 加上 $H_1$ 得到 $L_1$，再 expand 加上 $H_0$ 得到輸出 $O$。分解與重建使用同一個 expand、且沒有量化時，$O$ 與原圖完全相同；誤差全部來自 $Q$。
# ```
#
# ```{dropdown} Gaussian 與 Laplacian pyramid 各用在哪裡？
#
# Gaussian pyramid 讓我們看見不同尺度的影像，常用於：
#
# - 多尺度搜尋：同一個物件遠近大小不同，就在每一層用同尺寸的偵測器找一次。
# - 尺度空間特徵：SIFT 在相鄰 Gaussian 層相減得到的 DoG 中找極值，同時估計位置與大小（見本章的斑點偵測）。
# - 由粗到細估計：位移很大時，先在小圖估計大範圍運動或配準，再逐層放大修正，例如 pyramidal Lucas–Kanade optical flow。
#
# Laplacian pyramid 讓我們看見相鄰尺度之間少掉的細節，常用於：
#
# - 影像融合（multi-band blending）：低頻層用寬的過渡、高頻層用窄的過渡，接縫較不明顯（見下方「金字塔也能用來融合影像」）。
# - 壓縮：如上圖，量化各層細節後再編碼。
# - 分尺度增強：把第 $j$ 層乘上 $\alpha_j$ 再重建，$\alpha_j>1$ 強化該尺度的紋理，$\alpha_j<1$ 壓低該尺度的雜訊。
#
# 建立 Laplacian pyramid 本來就要先算 Gaussian pyramid，所以兩者常一起出現。
# ```

# %% [markdown]
# ### Pikachu 的 Gaussian pyramid
#
# `pyramid_gaussian(image, downscale=2, channel_axis=-1)` 每次先平滑，再縮小。保留各層尺寸與完整 montage，觀察細節如何隨尺度消失。

# %%
pikachu_rgb = read_rgb('pikachu.png')
image = pikachu_rgb
pyramid = tuple(ski.transform.pyramid_gaussian(image, downscale=2, channel_axis=-1))
show_images(*pyramid, titles=[f'{p.shape[0]} x {p.shape[1]}' for p in pyramid],
            figsize=(20, 4))
nrows, ncols = image.shape[:2]
right_height = sum(p.shape[0] for p in pyramid[1:])
right_width = max((p.shape[1] for p in pyramid[1:]), default=0)
composite_gaussian = np.zeros((max(nrows, right_height), ncols + right_width, 3))
composite_gaussian[:nrows, :ncols] = pyramid[0]
i_row = 0
for p in pyramid[1:]:
    nr, nc = p.shape[:2]
    composite_gaussian[i_row:i_row + nr, ncols:ncols + nc] = p
    i_row += nr
show_images(composite_gaussian, titles=['Pikachu: complete Gaussian pyramid'], figsize=(9, 8))

# %% [markdown]
# ### `pyramid_laplacian` 的各尺度細節
#
# 這個 API 的每層是「當層影像減去其平滑版本」，接著從平滑、縮小後的影像繼續計算。因此它會凸顯各尺度的細節，但不是本節開頭（Burt–Adelson 示意圖）所說的「相鄰 Gaussian 層－expand 粗層」residual 定義。本例只顯示各層與 montage，不拿這些回傳值套用另一套公式重建。

# %%
laplacian_pyramid = tuple(ski.transform.pyramid_laplacian(
    pikachu_rgb, downscale=2, channel_axis=-1))
laplacian_gray = [ski.color.rgb2gray(p) for p in laplacian_pyramid]
montage(laplacian_gray, [f'{p.shape[0]} x {p.shape[1]}' for p in laplacian_gray],
        signed=True, figsize=(12, 8))
nrows, ncols = laplacian_gray[0].shape
right_height = sum(p.shape[0] for p in laplacian_gray[1:])
right_width = max((p.shape[1] for p in laplacian_gray[1:]), default=0)
composite_laplacian = np.zeros((max(nrows, right_height), ncols + right_width))
composite_laplacian[:nrows, :ncols] = laplacian_gray[0]
i_row = 0
for p in laplacian_gray[1:]:
    nr, nc = p.shape
    composite_laplacian[i_row:i_row + nr, ncols:ncols + nc] = p
    i_row += nr
limit = max(1e-12, np.max(np.abs(composite_laplacian)))
fig, ax = plt.subplots(figsize=(9, 8))
ax.imshow(composite_laplacian, cmap='RdBu_r', vmin=-limit, vmax=limit)
ax.set_title('Pikachu: complete pyramid_laplacian output')
ax.axis('off')
plt.show()

# %% [markdown]
# Laplacian 層含正、負值，以零為中心顯示才能看清楚局部亮暗差異；Gaussian 層則保留平滑後的影像。兩者都保留空間位置，只是呈現的尺度與內容不同。

# %% [markdown]
# ### 金字塔也能用來融合影像
#
# 若直接把兩張圖各切一半接起來，接縫通常很明顯。多尺度融合讓低頻的過渡較寬，高頻的細節較局部；可沿著下列範例查看如何建立兩張圖與遮罩的金字塔。
#
# - [Image blending using Laplacian pyramids](https://becominghuman.ai/image-blending-using-laplacian-pyramids-2f8e9982077f)：查看不同層的融合與合成順序。
# - [OpenCV Image Pyramids](https://docs.opencv.org/4.x/dc/dff/tutorial_py_pyramids.html)：由 Gaussian pyramid 讀到 Laplacian pyramid 的融合範例。

# %% [markdown]
# ## 特徵偵測：角點與斑點

# %% [markdown]
# 前面用頻率與尺度描述整張影像；特徵偵測則選出值得注意的位置，例如角點或特定大小的斑點。這些位置可以供後續比對、辨識或量測使用。

# %% [markdown]
# ### Harris 角點：棋盤與足球

# %% [markdown]
# 邊緣主要沿一個方向有強烈變化；在角點附近，視窗往不同方向移動都會遇到明顯的強度變化。Harris response 就用這個差別找候選角點。設定 `k=0.001`，把超過最大 response 1% 的區域塗紅。這是 response 的閾值圖，還沒有用局部極大值抑制把每一區縮成一個點。
#
# [CS131 範例 notebook](https://github.com/mikucy/CS131/blob/master/hw3_release/hw3.ipynb) 提供角點與特徵比對的延伸練習。

# %% [markdown]
# ```{dropdown} Harris response $R$ 是怎麼來的？
#
# 把視窗平移 $(u,v)$，計算加權的平方差
#
# $$E(u,v)=\sum_{x,y}w(x,y)\,[I(x+u,y+v)-I(x,y)]^2,$$
#
# $w$ 通常是 Gaussian 視窗。位移很小時用一階 Taylor 展開 $I(x+u,y+v)\approx I+I_xu+I_yv$，得到
#
# $$E(u,v)\approx\begin{bmatrix}u&v\end{bmatrix}M\begin{bmatrix}u\\v\end{bmatrix},\qquad
# M=\sum_{x,y}w\begin{bmatrix}I_x^2&I_xI_y\\I_xI_y&I_y^2\end{bmatrix}.$$
#
# $M$ 稱為 structure tensor（second-moment matrix），是對稱半正定矩陣。兩個特徵值 $\lambda_1,\lambda_2$ 分別描述兩個主方向上的亮度變化：
#
# | $\lambda_1,\lambda_2$ | 區域 |
# |---|---|
# | 都很小 | 平坦區，往哪裡移都差不多 |
# | 一大一小 | 邊緣，只有跨過邊緣的方向變化大 |
# | 都很大 | 角點，往任何方向移都變化大 |
#
# 為了不在每個像素解特徵值，Harris 改用
#
# $$R=\det M-k\,(\operatorname{tr}M)^2=\lambda_1\lambda_2-k(\lambda_1+\lambda_2)^2.$$
#
# 角點的 $R$ 是大的正值，邊緣為負，平坦區接近 0。$k$ 常取 0.04 到 0.06，`corner_harris` 的預設是 0.05。$k$ 越小，$R$ 越接近 $\det M$，對邊緣的懲罰越輕；本例用 `k=0.001`，會有較多區域超過閾值。
#
# 閾值圖只是候選區域。要得到一個個角點，還要做 non-maximum suppression，例如 `ski.feature.corner_peaks(harris_response)`。Shi–Tomasi 把 $R$ 改成 $\min(\lambda_1,\lambda_2)$（`ski.feature.corner_shi_tomasi`），直接要求兩個方向都夠強。Harris 對旋轉不敏感，但沒有尺度不變性；要處理不同大小的角點，可在 Gaussian pyramid 的每一層各算一次，或改用 Harris–Laplace 這類多尺度方法。
# ```

# %%
image = read_rgb('chess_football.png')
image_gray = ski.color.rgb2gray(image)
harris_response = ski.feature.corner_harris(image_gray, k=0.001)
harris_regions = harris_response > 0.01 * harris_response.max()
harris_overlay = image.copy()
harris_overlay[harris_regions] = [1.0, 0.0, 0.0]
show_images(image, harris_response, harris_overlay,
            titles=['Chess and football', 'Harris response', 'Response above 1% of maximum'])

# %% [markdown]
# ### Hubble 影像：LoG、DoG 與 DoH 斑點偵測

# %% [markdown]
# 先看 DoG 的想法。Gaussian 模糊會把影像抹平：對比變化很小的區域，模糊程度不同的兩張圖看起來仍差不多，相減後接近零（黑色）；邊緣或斑點這類高對比區域受模糊程度影響大，相減後會留下明顯的值。

# %%
# 圖片來源： https://drive.google.com/uc?id=1C-bXNQH9ad1HNGMHvqh4XUJjHAoZ8FcZ
display(Image(filename=str(image_path('ch03-cell114-1.png'))))

# %%
# 圖片來源： https://drive.google.com/uc?id=1BPel1EjTj2gqHeHNlT2uz80CaXhd2vlr
display(Image(filename=str(image_path('ch03-cell114-2.png'))))

# %% [markdown]
# [CV for Busy Devs: Improving Features](https://medium.com/@vad710/cv-for-busy-devs-improving-features-df20c3aa5887)：以圖解說明 DoG 與斑點偵測。

# %% [markdown]
# ```{dropdown} LoG、DoG、DoH 怎麼找斑點？都是卷積嗎？
#
# 把亮度想成地形：亮斑是小山丘，暗斑是小山谷。三種方法都先用 Gaussian 相關的核卷積，量出局部的彎曲程度，再在位置與尺度上找極值。
#
# | 方法 | 卷積做法 | 直覺 |
# |---|---|---|
# | LoG | $\sigma^2\nabla^2G_\sigma * I$ | 平滑後看二階導數，量山丘或山谷有多彎 |
# | DoG | $(G_{k\sigma}-G_\sigma)*I$ | 比較兩種模糊程度；大小合適的斑點在兩張模糊圖之間差最多 |
# | DoH | $\sigma^4(I_{xx}I_{yy}-I_{xy}^2)$，其中 $I_{xx}=G_{\sigma,xx}*I$ 等 | 看兩個方向是否都彎；邊緣只有一個方向彎，行列式很小 |
#
# 細節：
#
# - LoG 乘上 $\sigma^2$ 做尺度正規化，不同 $\sigma$ 的響應才能互相比較。亮斑中心的 Laplacian 是負值，scikit-image 取負號後找極大值。半徑 $r$ 的圓盤在 $\sigma=r/\sqrt2$ 時響應最強，所以本章把 $\sigma$ 乘上 $\sqrt2$ 當半徑。
# - DoG 中的 $k>1$ 是相鄰兩個 Gaussian 的尺度比，對應 `blob_dog` 的 `sigma_ratio`（預設 1.6）。$k$ 接近 1 時，$G_{k\sigma}-G_\sigma\approx(k-1)\sigma^2\nabla^2G_\sigma$，是尺度正規化 LoG 的近似。`blob_dog` 實際計算 $(G_\sigma-G_{k\sigma})*I/(k-1)$，反向相減讓亮斑中心呈正響應，再找極大值。DoG 可直接重用 Gaussian pyramid，計算較省；SIFT 用的就是它。
# - DoH 的最後一步是行列式，屬於逐點運算；前面的二階導數仍是卷積。跨尺度比較時，每個二階導數各乘 $\sigma^2$，行列式因此乘上 $\sigma^4$。亮斑與暗斑的兩個曲率同號，行列式都是正值；鞍點為負。scikit-image 以積分影像近似，大斑點算得快，小於約 3 像素的斑點較不準。
#
# 三者都在一組 $\sigma$ 上重複計算，找出空間與尺度上的局部極值，因此同時得到斑點的中心與大小。Harris 找角點，這三種方法找斑點。
# ```

# %%
image = ski.data.hubble_deep_field()[0:500, 0:500]
image_gray = ski.color.rgb2gray(image)

blobs_log = ski.feature.blob_log(image_gray, max_sigma=30, num_sigma=10, threshold=.1)
# Compute radii in the 3rd column.
blobs_log[:, 2] = blobs_log[:, 2] * math.sqrt(2)

# blob_dog 的 sigma_ratio 控制相鄰 Gaussian 的尺度比，預設為 1.6。
blobs_dog = ski.feature.blob_dog(image_gray, max_sigma=30, threshold=.1)
blobs_dog[:, 2] = blobs_dog[:, 2] * math.sqrt(2)

blobs_doh = ski.feature.blob_doh(image_gray, max_sigma=30, threshold=.01)

blobs_list = [blobs_log, blobs_dog, blobs_doh]
colors = ['yellow', 'lime', 'red']
titles = ['Laplacian of Gaussian', 'Difference of Gaussian',
          'Determinant of Hessian']
sequence = zip(blobs_list, colors, titles)

fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharex=True, sharey=True)
ax = axes.ravel()

for idx, (blobs, color, title) in enumerate(sequence):
    ax[idx].set_title(title)
    ax[idx].imshow(image)
    for blob in blobs:
        y, x, r = blob
        c = plt.Circle((x, y), r, color=color, linewidth=2, fill=False)
        ax[idx].add_patch(c)
    ax[idx].set_axis_off()

plt.tight_layout()
plt.show();

# %% [markdown]
# 比較三種方法畫出的圓：中心與尺度是否相近？某些模糊小點是否只被一種方法找出？LoG／DoG 的二維半徑以 $\sqrt2\sigma$ 近似，DoH 的輸出尺度則直接當作半徑。三者閾值的意義不同，要將中心位置、尺度與實際物件一起比較，才能判斷結果。
#
# - [scikit-image feature API](https://scikit-image.org/docs/stable/api/skimage.feature.html)：查看三種 blob 函式的尺度與閾值定義。
# - [CS131 特徵實作](https://github.com/mikucy/CS131/blob/master/hw3_release/hw3.ipynb)：延伸到特徵描述與比對。

# %% [markdown]
# ## 延伸閱讀與參考資料

# %% [markdown]
# - [OpenCV Image Processing](https://docs.opencv.org/4.x/d2/d96/tutorial_py_table_of_contents_imgproc.html)：從濾波、頻域操作到影像金字塔，依本章單元對照實作。
# - [OpenCV Feature Detection and Description](https://docs.opencv.org/4.x/db/d27/tutorial_py_table_of_contents_feature2d.html)：從角點偵測接到描述子與影像匹配。
# - 課程指定教科書第 3.4、3.5 與 7.1 節：依課堂使用的版本查閱，對照濾波、金字塔與特徵偵測。
# - [Hands-On Image Processing with Python 原始碼](https://github.com/PacktPublishing/Hands-On-Image-Processing-with-Python)：本章 moonlanding、chess_football 影像與頻域實驗的來源之一。
# - [SciPy FFT 文件](https://docs.scipy.org/doc/scipy/reference/fft.html)：核對頻率排序、正規化與多維轉換。
# - [scikit-image 金字塔 API](https://scikit-image.org/docs/stable/api/skimage.transform.html#skimage.transform.pyramid_laplacian)：特別比較本章兩種 Laplacian 定義。
