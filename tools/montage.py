"""把一章的圖拼成一張，方便檢查：python tools/montage.py <頁名> <輸出.png>"""
import sys
from pathlib import Path
from PIL import Image
d = Path(__file__).resolve().parents[1] / "out" / sys.argv[1]
fs = [f for f in sorted(d.glob("*.webp")) if not f.stem[-3:-2] == "-" or f.stem.endswith(("-00", "-03"))]
ims = [Image.open(f).convert("RGB") for f in fs]
ims = [i.resize((900, int(i.height * 900 / i.width))) for i in ims]
pos, h = [], [0, 0]
for i in ims:
    k = h.index(min(h)); pos.append((i, k * 910, h[k])); h[k] += i.height + 12
W = Image.new("RGB", (1810, max(h)), "white")
for i, x, y in pos: W.paste(i, (x, y))
W.save(sys.argv[2]); print([f.stem for f in fs])
