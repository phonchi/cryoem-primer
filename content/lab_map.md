---
title: 研究地圖與閱讀順序
short: 研究地圖
subtitle: 我們的工作分布在流程的哪些步驟、方法之間怎麼承接，以及依興趣該從哪裡讀起。
card: 從 MPCA 到 RE2DC、從挑粒子到原子定位：每項工作回答的統計問題與閱讀順序。
---
單粒子分析的每一步都有同一組困難：影像很多、維度很高、訊號很弱，而且有一部分資料不屬於模型描述的對象。我們的工作大多從這四點之中的一兩點切入，用統計方法處理，再放回實際流程，換來更快的計算、更穩健的分類或更準的估計。

## 全部工作放在一張圖上 {#overview}

{{concept researchmap | 每張卡片都可以點進去。上半是延續最久的兩條方法主線，箭頭表示後面的方法直接用到前面的方法；下半依分析步驟排列。年份是論文或碩論的年份。}}

圖中有兩條承接關係最長的線，起點都是中央研究院統計科學研究所團隊與合作者的工作。

**第一條線是保留矩陣結構的降維。** 影像本來是矩陣，拉成向量後共變異數有 $d(d+1)/2$ 個參數，樣本數很快就不夠用。

1. MPCA 把影像當成矩陣，列方向與行方向各估一組投影，要估的參數從 $d$ 的量級降到 $\sqrt d$ 的量級。2012 年的論文建立它的漸近分布與效率 [@hung2012]。
2. 2SDR 先用 MPCA 投影，再對壓縮後的係數做 PCA。第一階段省參數，第二階段補回 MPCA 沒有處理的係數相關 [@chung2020]。
3. Pre-Pro 把 2SDR 放在二維分類前面當作前處理，檢查分類速度、可用粒子數與最後的解析度 [@prepro2020]。
4. EM-2SDR 把同一個結構用在三維：特徵密度圖以張量形式表示，再和投影模型一起用 EM 估計，直接從二維影像區分構形 [@em2sdr2025]。

**第二條線是穩健分群。** 對齊失敗的影像、冰汙染和誤挑的背景，都會把類別平均拉偏。

1. γ-SUP 用 q-高斯混合模型描述資料，以最小 γ-divergence 估計。距離太遠的點權重恰好是零，群數由資料決定 [@chen2014]。
2. RE2DC 把 2SDR 和動態版的 γ-SUP 放進二維對齊迴圈，讓整個二維分類都用穩健的權重 [@re2dc]。

## 每項工作回答的問題 {#questions}

| 頁面 | 問題 | 主要工具 | 先讀 |
|---|---|---|---|
| [[lab_mpca]] | 把影像當矩陣做 PCA，統計上能省多少樣本？怎麼算出來？ | 張量模型、漸近效率 | [[dimension_reduction]] |
| [[lab_2sdr]] | 怎樣用幾十個數描述一張影像，還讓資料自己決定維度？ | SURE、GIC | [[dimension_reduction]] |
| [[lab_gamma_sup]] | 不指定群數、又有離群影像時怎麼分群？ | γ-divergence、q-高斯、self-updating | [[em_inference]]、[[classification_2d]] |
| [[lab_alignment]] | 二維對齊與分類怎樣算得快又穩健？ | 極座標 FFT、GPU、慣性矩、動態近鄰 | [[alignment_2d]] |
| [[lab_network]] | 怎樣只看二維影像，就分出三維構形？ | 共同線距離、社群偵測 | [[orientation]] |
| [[lab_em2sdr]] | 怎樣直接從投影估計構形差異，並附上不確定性？ | 帶投影的 PPCA、張量降維、隱藏馬可夫模型 | [[heterogeneity_discrete]] |
| [[lab_cryoforum]] | 怎麼一次算出角度，還附上每張影像的可信度？ | 旋轉表示、對比學習 | [[orientation]] |
| [[lab_heterogeneity]] | 連續構形該用什麼模型表示、怎麼評估？ | 高斯混合、圖拉普拉斯、cryo-ET | [[heterogeneity_continuous]] |
| [[lab_cleapa]] | 高維潛在空間裡，兩個狀態之間最可能的路徑是哪一條？ | 密度估計、最短路徑 | [[heterogeneity_continuous]] |
| [[lab_picking]] | 標註很少時，怎麼得到準確的粒子位置與輪廓？ | 分割、條件隨機場、主動學習、偽標籤 | [[particle_picking]] |
| [[lab_denoise]] | 沒有乾淨影像怎麼訓練去雜訊？放在流程的哪一步最有用？ | 自監督學習、生成模型 | [[preprocessing]] |
| [[lab_modeling]] | 密度圖品質怎麼量？原子位置怎麼找？ | 指標分析、自適應分群 | [[model_building]] |
| [[lab_intrinsic_dim]] | 資料實際上有幾個自由度？ | 最近鄰距離與角度 | [[prereq_stats]] |

## 依興趣選路線 {#routes}

**想做統計理論。** 先讀[[prereq_stats]]和[[dimension_reduction]]，再讀[[lab_mpca]]與[[lab_2sdr]]。關鍵概念是隨機矩陣、有效參數個數與選秩準則。[[lab_intrinsic_dim]]處理相關的問題，但用的是局部幾何。

**想做演算法與計算。** 先讀[[alignment_2d]]和[[classification_2d]]，再讀[[lab_gamma_sup]]與[[lab_alignment]]。重點在複雜度從哪裡來，以及怎樣減少運算量又不犧牲穩健性。

**想做深度學習。** 影像這一側讀[[particle_picking]]、[[lab_picking]]與[[lab_denoise]]。三維這一側讀[[orientation]]、[[heterogeneity_continuous]]，再接[[lab_cryoforum]]、[[lab_heterogeneity]]與[[lab_cleapa]]。這兩側共同的問題是標籤少，以及怎麼讓模型說出自己有多確定。

**想做結構與建模。** 讀[[resolution]]、[[model_building]]，再讀[[lab_modeling]]。

## 歷年碩士論文 {#theses}

碩士論文通常比期刊論文多寫背景與嘗試的過程，適合接手前先讀。以下依主題整理，文末書目的題目連到公開典藏頁。

| 主題 | 論文 | 接到 |
|---|---|---|
| 挑粒子與分割 | [-@chou2024seg]、[-@li2025active]、[-@ruan2026active]、[-@liao2026pseudo] | [[lab_picking]] |
| 去雜訊 | [-@yang2023ssl]、[-@chiang2024denoise]、[-@zheng2025denoise] | [[lab_denoise]] |
| 二維分類 | [-@chien2023gammaem] | [[lab_gamma_sup]] |
| 異質性 | [-@wu2020network]、[-@tsai2023gmm]、[-@huang2024manifold]、[-@lin2024et] | [[lab_network]]、[[lab_heterogeneity]] |
| 構形路徑 | [-@lin2023path] | [[lab_cleapa]] |
| 銳化與建模 | [-@sun2025sharpen]、[-@fu2026atom] | [[lab_modeling]] |
| 本徵維度 | [-@huang2026id] | [[lab_intrinsic_dim]] |

## 綜述與應用 {#others}

實驗室也參與兩篇綜述：一篇從統計角度回顧整個領域，見[史丹佛技術報告](https://statistics.stanford.edu/technical-reports/cryo-em-breakthroughs-chemistry-structural-biology-and-statistical-underpinnings)；另一篇談結構多型性，也就是同一種分子的多種構形 [@poly2021]。與化學團隊合作的 pMMO 研究 [@pmmo2021] 則是密度圖與原子模型如何回答化學問題的例子，見[[lab_modeling]]。

選好方向之後，[[lab_next]]整理了各篇論文提出、可以接著做的題目。
