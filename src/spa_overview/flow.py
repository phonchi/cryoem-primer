"""單粒子分析的流程：每一步的輸入、輸出與在估什麼。"""
from _lab import plt, save, BLUE, ORANGE, GREEN, PURPLE, GRAY
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# hide
steps = [("原始影片", "每部數十格", None, GRAY),
         ("動作校正", "估每格的位移", "第 4 章", BLUE),
         ("CTF 估計", "估離焦、散光", "第 4 章", BLUE),
         ("挑粒子", "估粒子的座標", "第 5 章", BLUE),
         ("二維分類", "估類別與平面內對齊", "第 7–9 章", ORANGE),
         ("初始模型", "估低解析的 V", "第 11 章", GREEN),
         ("三維分類", "估每顆粒子的構形", "第 14、15 章", PURPLE),
         ("精修", "交替估姿態與 V", "第 10、12 章", GREEN),
         ("驗證與後處理", "估解析度、銳化", "第 13 章", GREEN),
         ("原子模型", "估原子座標", "第 16 章", GRAY)]
fig, ax = plt.subplots(figsize=(10.5, 5.0)); ax.set_xlim(0, 10.4); ax.set_ylim(-.15, 5.0); ax.axis("off")
W, Hh = 1.72, 1.3
pos = [(0.1 + 2.1 * i, 3.2) for i in range(5)] + [(0.1 + 2.1 * i, 0.75) for i in range(4, -1, -1)]
for (t, s, ch, c), (x, y) in zip(steps, pos):
    ax.add_patch(FancyBboxPatch((x, y), W, Hh, boxstyle="round,pad=0.02,rounding_size=0.1", fc="white", ec=c, lw=2))
    ax.text(x + W / 2, y + .98, t, ha="center", va="center", fontsize=13, color=c, weight="bold")
    ax.text(x + W / 2, y + .58, s, ha="center", va="center", fontsize=9.5, color="#333")
    if ch: ax.text(x + W / 2, y + .22, ch, ha="center", va="center", fontsize=9.5, color="#667")
arrow = lambda a, b, **k: ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=15, color=k.pop("color", "#667"), lw=1.6, **k))
for i in range(4):
    arrow((pos[i][0] + W + .04, 3.85), (pos[i + 1][0] - .04, 3.85))
arrow((pos[4][0] + W / 2, 3.16), (pos[5][0] + W / 2, 2.1))
for i in range(5, 9):
    arrow((pos[i][0] - .04, 1.4), (pos[i + 1][0] + W + .04, 1.4))
arrow((pos[7][0] + W * .35, .71), (pos[6][0] + W * .65, .71), connectionstyle="arc3,rad=.2", color=PURPLE)
ax.text((pos[7][0] + pos[6][0] + W) / 2, .02, "用新的姿態重新分類", ha="center", fontsize=9.5, color=PURPLE)
ax.text(.1, 4.72, "顯微照片層級：訊號與影像處理", color=BLUE, fontsize=11)
ax.text(.1, 2.3, "粒子層級：統計估計與最佳化", color=GREEN, fontsize=11)
save(fig, "flow")
