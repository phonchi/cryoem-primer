"""原點在哪裡：奇偶邊長的中心、fftshift 與棋盤相位。"""
import numpy as np

for L in (6, 7):
    g = np.arange(L) - L // 2
    print(f"L = {L}：中心索引 {L // 2}，實空間座標 {g}，fftshift 後的頻率 {np.fft.fftshift(np.fft.fftfreq(L, 1 / L)).astype(int)}")
    x = np.zeros(L); x[L // 2] = 1                              # 放在中心的點
    print("   直接 FFT：", np.round(np.fft.fft(x).real, 2), " 先 ifftshift：", np.round(np.fft.fft(np.fft.ifftshift(x)).real, 2))
x = np.random.default_rng(0).normal(size=7)
print("奇數邊長 ifftshift(fftshift(x)) 還原：", np.allclose(np.fft.ifftshift(np.fft.fftshift(x)), x), "；fftshift 做兩次還原：", np.allclose(np.fft.fftshift(np.fft.fftshift(x)), x))
y = np.random.default_rng(0).normal(size=(8, 8)); F = np.fft.fft2(y)
print("翻轉 y 軸的影像：頻譜是 F(-ky, kx)：", np.allclose(np.fft.fft2(np.roll(y[::-1], 1, 0)), np.roll(F[::-1], 1, 0)))
print("實數影像 F(-k) = conj F(k)：", np.allclose(np.roll(F[::-1, ::-1], (1, 1), (0, 1)), F.conj()), "；rfft2 的形狀", np.fft.rfft2(y).shape)
