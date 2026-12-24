"""寫一組 MRCS 與 STAR，再只靠檔案內容讀回來。"""
import io
import tempfile
from pathlib import Path
import numpy as np
import mrcfile
from _spa import project, random_rotations

def read_star(path):
    """最小的 STAR 讀取器：{區塊名: {欄名: [字串…]}}，只處理 loop_ 表格。"""
    blocks, cur, cols = {}, None, []
    for line in Path(path).read_text().splitlines():
        line = line.split(" #")[0].strip()
        if not line or line.startswith("#"): continue
        if line.startswith("data_"): cur, cols = blocks.setdefault(line[5:], {}), []
        elif line == "loop_": cols = []
        elif line.startswith("_"): cols.append(line.split()[0]); cur[cols[-1]] = []
        else:
            for c, v in zip(cols, line.split()): cur[c].append(v)
    return blocks

rng = np.random.default_rng(0); R = random_rotations(4, rng); y = project(R, 32).astype(np.float32)
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    with mrcfile.new(d / "parts.mrcs") as m:
        m.set_data(y); m.set_image_stack(); m.voxel_size = 3.0
    (d / "parts.star").write_text("""data_optics

loop_
_rlnOpticsGroup #1
_rlnVoltage #2
_rlnImagePixelSize #3
1 300.0 3.0

data_particles

loop_
_rlnImageName #1
_rlnDefocusU #2
_rlnOriginXAngst #3
_rlnOpticsGroup #4
""" + "".join(f"{i + 1:06d}@parts.mrcs {12000 + 100 * i} {1.5 * i} 1\n" for i in range(4)))
    s = read_star(d / "parts.star"); name = s["particles"]["_rlnImageName"][2]; idx, f = name.split("@")
    with mrcfile.open(d / f, mode="r") as m:
        h = m.header
        print("nx, ny, nz =", int(h.nx), int(h.ny), int(h.nz), "| mz =", int(h.mz), "| mode =", int(h.mode), "| ispg =", int(h.ispg), "| mapc, mapr, maps =", int(h.mapc), int(h.mapr), int(h.maps))
        print("numpy 形狀", m.data.shape, "| 像素大小", m.voxel_size.x, "Å | cella.x =", float(h.cella.x), "Å")
        print(name, "→ 索引從 1 起算，取 data[2]：", np.array_equal(m.data[int(idx) - 1], y[2]))
        print("驗證格式：", mrcfile.validate(d / f, print_file=io.StringIO()))
    raw = (d / "parts.mrcs").read_bytes()
    print("檔案大小", len(raw), "= 1024 + 4 ×", y.size, "| 位元組 208–211：", raw[208:212])
