"""姿態網格要多細、要比對幾次？"""
import numpy as np
from _lab import plt, save, value, BLUE, ORANGE, GREEN, GRAY

def plan(D, res, n, shift_range=10.0):
    """D：粒子直徑（Å）；res：目標解析度（Å）；n：影像張數。"""
    pixel = res / 2                               # Nyquist 剛好等於目標解析度
    L = int(np.ceil(1.5 * D / pixel))             # 方框取直徑的 1.5 倍
    step = 2 * res / D                            # 角度間隔（弧度）：半徑 D/2 處移動 res
    n_rot = 8 * np.pi ** 2 / step ** 3            # SO(3) 體積 / 每格體積
    n_shift = (2 * shift_range / pixel + 1) ** 2
    return pixel, L, np.degrees(step), n_rot, n_shift, n * n_rot * n_shift * np.pi * (L / 2) ** 2

print("解析度  像素   方框  角度間隔   角度數     位移數  全部比對的乘法次數")
for res in (20, 10, 5, 3):
    px, L, deg, nr, ns, ops = plan(200, res, 1e5)
    print(f"{res:4d} Å {px:5.1f} {L:6d} {deg:8.2f}° {nr:10.2e} {ns:8.0f} {ops:14.1e}")
# hide
    value(**{f"deg{res}": deg, f"nr{res}": nr / 1e3, f"L{res}": L, f"ns{res}": ns, f"tera{res}": ops / 1e12, f"day{res}": ops / 1e12 / 86400})
# show
# hide
