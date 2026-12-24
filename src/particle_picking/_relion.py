"""呼叫 RELION 的小工具：在暫存資料夾執行，不把路徑或原始紀錄印出來。"""
import os
import shutil
import subprocess
from pathlib import Path

def relion(prog, *args, cwd):
    """在資料夾 cwd 裡執行一個 RELION 指令。"""
    if not shutil.which(prog):
        raise SystemExit(f"找不到 {prog}，請先安裝 RELION 並加進 PATH")
    e = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([prog, *map(str, args)], cwd=cwd, capture_output=True, text=True, env=e, timeout=280)
    if r.returncode:
        raise SystemExit(f"{prog} 執行失敗：" + r.stderr[-600:])
    return r.stdout

def version(cwd="."):
    return relion("relion_refine", "--version", cwd=cwd).split("RELION version:")[1].split()[0]

def read_star(path):
    """讀 STAR 檔，回傳 {區塊名: {欄名: [字串…]}}；只處理本頁用到的格式。"""
    out, cur, cols, loop = {}, None, [], False
    for ln in Path(path).read_text().splitlines():
        s = ln.split("#")[0].strip()
        if s.startswith("data_"):
            cur, cols, loop = out.setdefault(s[5:], {}), [], False
        elif s == "loop_":
            loop = True
        elif s.startswith("_") and cur is not None:
            p = s.split(None, 1); cols.append(p[0][1:]); cur[p[0][1:]] = [] if loop or len(p) < 2 else [p[1]]
        elif s and loop:
            for c, v in zip(cols, s.split()):
                cur[c].append(v)
    return out
