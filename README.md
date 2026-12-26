# Cryo-EM 計算與統計自學

給專題生與碩士生的繁體中文教材，把單粒子低溫電子顯微鏡（cryo-EM）的分析流程寫成統計估計與計算問題。

**網站：https://phonchi.github.io/cryoem-primer/**

## 內容

| 部分 | 內容 |
|---|---|
| 先備知識 | 影像處理四章、統計與線性代數 |
| 單粒子分析 | 17 章：成像模型、概似、前處理、挑粒子、EM、對齊、降維、分類、重建、角度、精修、解析度、異質性、建模、合成資料 |
| 我們的研究 | 實驗室已公開的論文與歷年碩士論文 |
| 查閱 | 軟體與資料、座標慣例、名詞對照 |

每一章都有逐行推導、可執行的程式，以及由程式產生的圖和數字。

## 執行範例

最簡單的方式是在網頁上按「下載本章 notebook」或「在 Colab 開啟」。

要在自己的電腦重跑全部範例：

```bash
conda env create -f environment.yml
conda activate cryoem-book
python tools/run_src.py dimension_reduction   # 跑一章；不給名稱就跑全部
python tools/build.py                         # 產生 site/
python tools/check.py                         # 檢查連結與圖片
```

標明使用 RELION 或 EMAN2 的範例，要先另外安裝該套軟體，並讓 `relion_refine`、`e2proc2d.py` 等指令在 `PATH` 裡找得到。安裝方式見網站的「軟體與資料」頁。

## 檔案配置

| 路徑 | 用途 |
|---|---|
| `content/` | 各頁正文（Markdown）與書目 |
| `src/<頁名>/` | 該頁的模擬程式 |
| `out/<頁名>/` | 程式輸出的圖、文字與數值 |
| `tools/` | 建置、執行與檢查工具 |
| `site/` | 產生好的網站，推送到 `main` 後由 GitHub Actions 部署 |
| `book/` | 影像處理四章的 notebook 與先前的 Jupyter Book 版本 |

不要直接改 `site/`，請修改 `content/` 或 `src/` 後重新建置。

## 引用與版權

文字、程式與圖由本專案製作，參考文獻列在各頁文末。論文、教科書與資料集的權利屬於原作者及發布單位。
