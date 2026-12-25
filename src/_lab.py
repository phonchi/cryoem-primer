"""各章模擬程式共用的輸出工具（學生 notebook 會附上同一份簡化版）。"""
import inspect
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

NAME = Path(sys.argv[0]).stem
STEM = Path(sys.argv[0]).resolve().parent.name
DIR = Path(os.environ.get("LAB_OUT", Path(__file__).resolve().parents[1] / "out")) / STEM
DIR.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREEN, PURPLE, RED, GRAY = "#1f5fbf", "#d9730d", "#0f7a55", "#7a3ea8", "#c0392b", "#8a94a6"
plt.rcParams.update({
    "font.family": ["Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans"], "axes.unicode_minus": False,
    "mathtext.fontset": "cm", "font.size": 11, "axes.titlesize": 12, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8a94a6", "axes.grid": False, "grid.color": "#e3e8ef", "lines.linewidth": 2,
    "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN, PURPLE, RED, GRAY]),
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 170, "image.cmap": "gray", "figure.constrained_layout.use": True,
})
_values = {}


def _box(figs):
    """標題若超出畫布上緣，就把存檔範圍往上延伸；沒超出時不變。"""
    top = 0
    for f in figs:
        f.canvas.draw()
        top = max(top, f.get_tightbbox().y1 - f.get_figheight())
    w, h = figs[0].get_size_inches()
    return Bbox([[0, 0], [w, h + top + 0.05]]) if top > 0 else None


def save(fig, name):
    """存成網頁用的圖。"""
    fig.savefig(DIR / f"{name}.webp", facecolor="white", bbox_inches=_box([fig]), pil_kwargs={"quality": 88})
    plt.close(fig)


def value(**kw):
    """記下要代入正文的數值。"""
    for k, v in kw.items():
        _values[k] = v.item() if isinstance(v, np.generic) else v
    (DIR / f"{NAME}.values.json").write_text(json.dumps(_values, ensure_ascii=False, indent=1))


def steps(name, frames, pseudo=""):
    """逐步動畫。frames = [(fig, 說明, [pseudocode 行號]), ...]"""
    out, box = [], _box([f[0] for f in frames])
    for i, (fig, text, line) in enumerate(frames):
        f = f"{name}-{i:02d}.webp"
        fig.savefig(DIR / f, facecolor="white", dpi=130, bbox_inches=box, pil_kwargs={"quality": 84})
        plt.close(fig)
        out.append({"img": f, "text": text, "line": line})
    (DIR / f"{name}.steps.json").write_text(json.dumps({"pseudo": inspect.cleandoc(pseudo), "frames": out}, ensure_ascii=False))


def show(ax, img, title="", **kw):
    ax.imshow(img, **kw)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title)
