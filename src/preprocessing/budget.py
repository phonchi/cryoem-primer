"""各種前處理誤差換算成同一把尺：訊號剩多少、要多幾倍粒子。"""
import numpy as np
from _lab import value

LAM = 0.019687                                           # 300 kV，Å
motion = lambda s, d: np.exp(-2 * np.pi ** 2 * s ** 2 / d ** 2)            # 每個方向標準差 s（Å）的殘餘位移
defocus = lambda s, d: np.exp(-(np.pi * LAM * s / d ** 2) ** 2 / 2)        # 標準差 s（Å）的離焦誤差
rows = {"殘餘位移 0.3 Å": lambda d: motion(0.3, d), "殘餘位移 0.6 Å": lambda d: motion(0.6, d),
        "離焦誤差 100 Å": lambda d: defocus(100, d), "離焦誤差 250 Å": lambda d: defocus(250, d)}
print("                 訊號振幅剩下的比例        需要的粒子數倍率")
print("                  6 Å   4 Å   3 Å   2 Å     6 Å   4 Å   3 Å     2 Å")
for n, f in rows.items():
    a = np.array([f(d) for d in (6, 4, 3, 2)])
    print(f"{n:<11s}" + "".join(f"{x:6.2f}" for x in a) + "  " + "".join(f"{x:6.1f}" for x in a[:3] ** -2.0) + (f"{a[3] ** -2.0:8.1f}" if a[3] > .03 else "  >1000"))
value(B3=8 * np.pi ** 2 * .3 ** 2, B6=8 * np.pi ** 2 * .6 ** 2, m63=motion(.6, 3), n63=motion(.6, 3) ** -2, d23=defocus(250, 3), nd23=defocus(250, 3) ** -2, d26=defocus(250, 6))
