PY ?= python

.PHONY: site run verify check legacy-test

site:            ## 由 content/ 與 out/ 產生 site/
	$(PY) tools/build.py

run:             ## 執行 src/ 全部模擬並更新 out/（可加 PAGE=頁名）
	$(PY) tools/run_src.py $(PAGE)

verify:          ## 重跑模擬，確認輸出和 out/ 相同
	$(PY) tools/run_src.py $(PAGE) --check

check:           ## 檢查連結、錨點、圖片與文字
	$(PY) tools/check.py

legacy-test:     ## 影像處理四章的 notebook 測試
	$(PY) -m pytest -q
