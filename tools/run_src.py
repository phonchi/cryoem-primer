#!/usr/bin/env python3
"""依序執行 src/<頁>/*.py，把輸出放進 out/<頁>/，並組成該頁的 notebook。

python tools/run_src.py [頁名 ...] [--only 程式名] [--check]
--check：重跑到暫存目錄，和 out/ 的文字與數值比較。
"""
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "src", ROOT / "out"
ENV = {**os.environ, "PYTHONPATH": str(SRC), "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
       "MKL_NUM_THREADS": "2", "PYTHONDONTWRITEBYTECODE": "1"}
NB_HEAD = '''# 執行一次即可：畫圖設定與輸出工具
import numpy as np, matplotlib.pyplot as plt
BLUE, ORANGE, GREEN, PURPLE, RED, GRAY = "#1f5fbf", "#d9730d", "#0f7a55", "#7a3ea8", "#c0392b", "#8a94a6"
plt.rcParams.update({"font.family": ["Noto Sans CJK TC", "Microsoft JhengHei", "PingFang TC", "DejaVu Sans"],
                     "axes.unicode_minus": False, "image.cmap": "gray"})
def save(fig, name): plt.show()
def value(**kw): print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in kw.items()})
def steps(name, frames, pseudo=""): print(f"{name}：{len(frames)} 格"); plt.show()
def show(ax, img, title="", **kw):
    ax.imshow(img, **kw); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)'''


_ENVS = Path.home() / "miniconda3/envs"
ENV["PATH"] = os.pathsep.join([ENV.get("PATH", ""), str(_ENVS / "primer-relion/bin"), str(ROOT / "local/bin")])   # 外部套件只寫指令名


MEM = os.environ.get("PRIMER_MEM", "4G")       # 單支程式的記憶體上限，超過就由系統結束該程式


def available():
    """可用記憶體（GB）；不是 Linux 時回傳無限大。"""
    f = Path("/proc/meminfo")
    return int(re.search(r"MemAvailable:\s+(\d+)", f.read_text()).group(1)) / 2**20 if f.exists() else float("inf")


def slot():
    """整台機器同時只跑一支模擬，而且可用記憶體要有 6 GB。"""
    h = open(Path(tempfile.gettempdir()) / "cryoem-primer-slot.lock", "w")
    fcntl.flock(h, fcntl.LOCK_EX)
    while available() < 6:
        time.sleep(5)
    return h


def capped(cmd):
    if shutil.which("systemd-run"):
        return ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={MEM}", "-p", "MemorySwapMax=0", "-p", "CPUQuota=250%", *cmd]
    return cmd


def run(f, out):
    lock = slot()
    t = time.time()
    py = sys.executable
    if "import rsup_em" in f.read_text() or "from rsup_em" in f.read_text():       # 實驗室套件裝在獨立環境
        py = os.environ.get("RE2DC_PYTHON", str(ROOT / "local/venv-re2dc/bin/python"))
    r = subprocess.run(capped(["nice", "-n", "15", py, str(f)]), env={**ENV, "LAB_OUT": str(out)}, capture_output=True, text=True, timeout=600)
    lock.close()
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-4000:])
        raise SystemExit(f"失敗：{f.relative_to(ROOT)}")
    d = out / f.parent.name
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{f.stem}.txt").write_text(r.stdout)
    print(f"  {f.relative_to(SRC)}  {time.time() - t:.1f}s", flush=True)


def order(stem):
    """依正文第一次引用的順序排；沒引用的放最後。"""
    md = ROOT / "content" / f"{stem}.md"
    text = md.read_text() if md.exists() else ""
    files = sorted((SRC / stem).glob("[!_]*.py"))

    def key(f):
        names = {f.stem} | set(re.findall(r'(?:save\([^"]*|steps\()"([\w-]+)"', f.read_text()))
        pos = [m.start() for n in names for m in re.finditer(r"\{\{\w+ " + re.escape(n) + r"[\s.|}]", text)]
        return (min(pos) if pos else 10**9, f.name)
    return sorted(files, key=key)


PIP = {"aspire": "aspire", "mrcfile": "mrcfile", "gemmi": "gemmi", "finufft": "finufft", "healpy": "healpy", "umap": "umap-learn",
       "optuna": "optuna", "skdim": "scikit-dimension", "starfile": "starfile", "pywt": "PyWavelets", "nmslib": "nmslib-metabrainz"}


def helpers(stem, texts):
    """程式用到的共用模組（含模組之間的引用），回傳 {模組名: 內容}。"""
    found, todo = {}, list(texts)
    while todo:
        for m in re.findall(r"^\s*(?:from|import) (\w+)", todo.pop(), re.M):
            dirs = (SRC / stem, SRC) if m[0] == "_" else (SRC / stem,)
            f = next((d / f"{m}.py" for d in dirs if (d / f"{m}.py").exists()), None)
            if m != "_lab" and m not in found and f:
                found[m] = f.read_text().split("\n# hide\n")[0]       # 展示用的主程式不附進模組
                todo.append(found[m])
    return found


def needs(text):
    out = []
    if re.search(r"relion_\w+|import _relion|from _relion", text):
        out.append("RELION")
    if re.search(r"\be2\w+\.py", text):
        out.append("EMAN2")
    if "rsup_em" in text:
        out.append("實驗室的 RE2DC 套件")
    out += [f"{r} 儲存庫（環境變數 {v} 指向它的位置）" for v, r in (("CLEAPA_REPO", "tengyulin/energy_aware_pathfinding"), ("DANCO_REPO", "phonchi/componentwise-danco")) if v in text]
    return out


def notebook(stem):
    files = order(stem)
    if not files:
        return
    md = ROOT / "content" / f"{stem}.md"
    title = re.search(r"^title: *(.+)$", md.read_text(), re.M).group(1) if md.exists() else stem
    texts = {f: f.read_text() for f in files}
    mods = helpers(stem, texts.values())
    code = "\n".join([*texts.values(), *mods.values()])
    cells = [nbf.v4.new_markdown_cell(f"# {title}\n\n講解在 https://phonchi.github.io/cryoem-primer/{stem}.html 。每一格對應網頁中的一支程式。")]
    pip = [(m, p) for m, p in PIP.items() if re.search(rf"^\s*(?:from|import) {m}\b", code, re.M)]
    if pip:
        cells.append(nbf.v4.new_code_cell("# 缺少的套件會在這裡安裝\nimport importlib.util\n" + "\n".join(
            f'if importlib.util.find_spec("{m}") is None:\n    %pip install -q {p}' for m, p in pip)))
    cells.append(nbf.v4.new_code_cell(NB_HEAD))
    if mods:
        cells.append(nbf.v4.new_markdown_cell("## 共用模組\n\n下面幾格把本章共用的函式寫成檔案，後面的程式直接 `import`。"))
        if "from _lab" in "".join(mods.values()):
            cells.append(nbf.v4.new_code_cell("%%writefile _lab.py\n" + NB_HEAD))
        cells += [nbf.v4.new_code_cell(f"%%writefile {m}.py\n" + t.strip()) for m, t in mods.items()]
    for f, t in texts.items():
        ext = needs(t + "".join(helpers(stem, [t]).values()))
        doc = re.match(r'\s*"""(.*?)"""\n', t, re.S)
        if doc:
            t = t[doc.end():]
        note = f"\n\n這一格需要另外安裝 {'、'.join(ext)}。" if ext else ""
        if doc or note:
            cells.append(nbf.v4.new_markdown_cell(("## " + doc.group(1).strip() if doc else f"## {f.stem}") + note))
        t = re.sub(r"^[ \t]*from _lab import .*\n", "", t, flags=re.M)
        t = re.sub(r"^# (hide|show)\n", "", t, flags=re.M)
        cells.append(nbf.v4.new_code_cell(t.strip()))
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    for i, c in enumerate(nb.cells):
        c["id"] = f"c{i:03d}"
    nbf.write(nb, OUT / stem / f"{stem}.ipynb")


def main():
    args = sys.argv[1:]
    only = args[args.index("--only") + 1] if "--only" in args else None
    check = "--check" in args
    stems = [a for a in args if not a.startswith("--") and a != only] or sorted(d.name for d in SRC.iterdir() if d.is_dir() and not d.name.startswith("_"))
    bad = []
    for s in stems:
        out = Path(tempfile.mkdtemp()) if check else OUT
        for f in sorted((SRC / s).glob("[!_]*.py")):
            if only and f.stem != only:
                continue
            run(f, out)
            if check:
                for suf in (".txt", ".values.json"):
                    a, b = OUT / s / (f.stem + suf), out / s / (f.stem + suf)
                    if a.exists() != b.exists() or (a.exists() and a.read_text() != b.read_text()):
                        bad.append(f"{s}/{f.stem}{suf}")
        if not check:
            notebook(s)
    if check:
        print("不一致：" + "、".join(bad) if bad else "全部一致")
        raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
