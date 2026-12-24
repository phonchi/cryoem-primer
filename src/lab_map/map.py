"""研究地圖：每項工作放在分析流程的哪一步，以及方法之間的承接。"""
from matplotlib.patches import FancyBboxPatch
from _lab import BLUE, GRAY, GREEN, ORANGE, PURPLE, plt, save

cols = ["影像與粒子", "降維", "對齊與分類", "取向與重建", "異質性", "建模"]
box = {  # 名稱: (欄, 列, 年份, 顏色)
    "MPCA": (1, 5, "2012", BLUE), "2SDR": (1, 4, "2020", BLUE), "Pre-Pro": (2, 4, "2020", BLUE), "EM-2SDR": (4, 1, "2025", BLUE),
    "γ-SUP": (2, 6, "2014", ORANGE), "RE2DC": (2, 5, "2022 起", ORANGE), "Cryo-RALib": (2, 3, "2021", ORANGE), "rAMI": (2, 2, "2021", ORANGE),
    "網路分析": (4, 6, "2020 起", GREEN), "CLEAPA": (4, 5, "2023 起", GREEN), "本徵維度": (4, 4, "2026", GREEN),
    "動態重建 UQ": (3, 6, "2023", PURPLE), "Cryo-forum": (3, 5, "2024", PURPLE),
    "CRISP": (0, 6, "2024 起", GRAY), "主動學習": (0, 5, "2025 起", GRAY), "偽標籤": (0, 4, "2026", GRAY), "去雜訊": (0, 3, "2023 起", GRAY),
    "GMM 與流形": (4, 3, "2023 起", GREEN), "原子定位": (5, 6, "2026", GRAY), "銳化評估": (5, 5, "2025", GRAY)}
fig, ax = plt.subplots(figsize=(9.6, 5.6))
X, Y, W, H = 2.0, 1.0, 1.55, 0.62
for i, c in enumerate(cols):
    ax.add_patch(plt.Rectangle((i * X - 0.93, 0.45), 1.86, 6.6, color="#f4f7fb" if i % 2 == 0 else "#ffffff", zorder=0))
    ax.text(i * X, 6.75, c, ha="center", va="center", fontsize=13, weight="bold")
for n, (c, y, yr, col) in box.items():
    ax.add_patch(FancyBboxPatch((c * X - W / 2, y * Y - H / 2), W, H, boxstyle="round,pad=0.02,rounding_size=0.1", fc="white", ec=col, lw=1.8, zorder=3))
    ax.text(c * X, y + 0.11, n, ha="center", va="center", fontsize=12, zorder=4)
    ax.text(c * X, y - 0.17, yr, ha="center", va="center", fontsize=10, color="#5a6577", zorder=4)


def arrow(a, b, rad=0.0, side=None):
    (ca, ya, _, col), (cb, yb, _, _) = box[a], box[b]
    if side:
        p, q = (ca * X + side * W / 2, ya), (cb * X + side * W / 2, yb)
    elif ca == cb:
        p, q = (ca * X, ya - H / 2), (cb * X, yb + H / 2)
    else:
        s = 1 if cb > ca else -1
        p, q = (ca * X + s * W / 2, ya), (cb * X - s * W / 2, yb)
    ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, shrinkA=2, shrinkB=2, connectionstyle=f"arc3,rad={rad}"), zorder=2)


arrow("MPCA", "2SDR"), arrow("2SDR", "Pre-Pro"), arrow("2SDR", "RE2DC")
arrow("γ-SUP", "RE2DC")
ax.plot([X, X], [4 - H / 2, 1], color=BLUE, lw=1.6, zorder=2)
ax.annotate("", (4 * X - W / 2, 1), (X, 1), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6, shrinkA=0, shrinkB=2), zorder=2)
ax.set_xlim(-1, 11), ax.set_ylim(0.4, 7.1), ax.axis("off")
save(fig, "map")
