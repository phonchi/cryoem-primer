"""截圖與執行期檢查：python tools/shot.py <輸出資料夾> <頁名>... [--mobile] [--open]"""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
args = sys.argv[1:]; mob = "--mobile" in args; op = "--open" in args
args = [a for a in args if not a.startswith("--")]; out = Path(args[0]); out.mkdir(parents=True, exist_ok=True)
site = Path(__file__).resolve().parents[1] / "site"
with sync_playwright() as p:
    b = p.chromium.launch()
    for s in args[1:]:
        pg = b.new_page(viewport={"width": 390 if mob else 1320, "height": 900})
        err = []; pg.on("pageerror", lambda e: err.append(str(e))); pg.on("requestfailed", lambda r: err.append("失敗 " + r.url))
        pg.goto((site / f"{s}.html").as_uri(), wait_until="load")
        if op: pg.evaluate("document.querySelectorAll('details.fold').forEach(d=>d.open=true)")
        pg.evaluate("document.querySelectorAll('img').forEach(i=>i.loading='eager')")
        pg.wait_for_function("window.MathJax?.startup?.promise", timeout=30000); pg.evaluate("MathJax.startup.promise"); pg.wait_for_timeout(600)
        r = pg.evaluate("""()=>({merr:[...document.querySelectorAll('mjx-merror,[data-mjx-error]')].map(e=>e.getAttribute('data-mjx-error')||e.textContent).slice(0,8),
          n:document.querySelectorAll('mjx-container').length, over:document.documentElement.scrollWidth-innerWidth,
          img:[...document.images].filter(i=>!i.naturalWidth).map(i=>i.src),
          wide:[...document.querySelectorAll('.math-block')].filter(e=>e.scrollWidth>e.clientWidth+2).length, h:document.body.scrollHeight})""")
        print(s, r, err[:5])
        H = r["h"]; k = 0
        for y in range(0, H, 3600):
            pg.set_viewport_size({"width": 390 if mob else 1320, "height": 3600}); pg.evaluate(f"scrollTo(0,{y})"); pg.wait_for_timeout(120)
            pg.screenshot(path=str(out / f"{s}{'-m' if mob else ''}-{k:02d}.png")); k += 1
        pg.close()
    b.close()
