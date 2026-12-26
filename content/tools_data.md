---
title: 軟體、資料與讀物
short: 軟體與資料
subtitle: 依流程順序整理常用工具，說明每個工具背後是哪一種估計方法、什麼時候選用，以及到哪裡拿資料。
card: 各步驟的套件與選用時機、公開資料庫、評比資料集、安裝與執行的起點、課程與綜述。
---
這一頁從[Computational-CryoEM](https://github.com/phonchi/Computational-CryoEM)清單挑出和本站各章直接相關的項目。清單本身收錄更多方法，也持續更新，找最新的論文與程式碼時從那裡開始。

## 先認識幾個整合平台 {#platforms}

一條完整流程會用到十幾支程式。整合平台負責檔案格式、工作排程與圖形介面，多數人從其中一個開始。

| 平台 | 核心方法 | 適合的時候 |
|---|---|---|
| [RELION](https://relion.readthedocs.io/) | 經驗貝氏 EM，姿態邊際化 | 想看清楚每一步的參數；開放原始碼，方便修改與比較 |
| [CryoSPARC](https://guide.cryosparc.com/) | 概似模型配隨機梯度下降與分支界限 | 有 GPU、想快速跑完整個流程；學術使用免費但不開放原始碼 |
| [EMAN2](https://blake.bcm.edu/emanwiki/EMAN2) | 參考影像比對、神經網路、高斯混合表示 | 需要 Python 介面和大量小工具 |
| [cisTEM](https://cistem.org/) | 最大概似與加權反投影 | 想用輕量、單機就能跑的完整流程 |
| [Scipion](https://scipion.i2pc.es/) | 把各家程式包成同一套介面 | 要在同一專案混用 Xmipp、RELION 等套件，並保留處理紀錄 |
| [ASPIRE](https://github.com/ComputationalCryoEM/ASPIRE-Python) | steerable PCA、同步化、共變異數估計 | 研究演算法；Python 函式庫，每一步都能取出中間結果 |

學方法時建議從 ASPIRE 開始，因為模型與程式碼的對應最直接。處理真實資料時再換到 RELION 或 CryoSPARC。

### 本站用的版本

本站的模擬使用 ASPIRE-Python 0.14.3。標明 RELION 的例子使用 RELION 5.1，標明 EMAN2 的例子使用 EMAN2 2.99.86。三者都可以用套件管理工具安裝，不需要自己編譯：

```bash
# ASPIRE
pip install aspire==0.14.3

# RELION 與 EMAN2 各放一個獨立環境，避免相依套件互相牽動
conda create -n relion --override-channels -c conda-forge -c bioconda relion=5.1.1
conda create -n eman2  --override-channels -c cryoem -c conda-forge eman-dev=2.99.86=nogui_h2dcdcae_0
```

這樣裝的 RELION 可以執行本站所有小型例子。處理大型資料需要 GPU 版本，請依[官方文件](https://relion.readthedocs.io/)編譯。

## 依步驟選工具 {#steps}

### 位移校正與劑量加權

對應[[preprocessing]]。

| 工具 | 方法重點 | 選用時機 |
|---|---|---|
| Unblur [@grant2015] | 整張影格對齊，依劑量做頻率加權 | 漂移均勻、想要簡單可靠的基準 |
| MotionCor2 [@zheng2017] | 分區塊估計位移，再擬合隨空間與時間變化的多項式 | 大多數現代資料的預設選擇 |
| RELION 內建版本 [@zivanov2019] | 與 MotionCor2 同類的 CPU 實作 | 沒有 GPU，或之後要做 Bayesian polishing |
| Bayesian polishing [@zivanov2019] | 以高斯過程先驗估計每顆粒子的軌跡 | 已有不錯的三維參考，要再提高解析度 |

### CTF 估計

| 工具 | 方法重點 | 選用時機 |
|---|---|---|
| CTFFIND4 [@rohou2015] | 讓理論 CTF 與功率譜的相關最大 | 通用基準；[CTFFIND5](https://elifesciences.org/articles/97227) 另外估計傾斜與厚度 |
| Gctf [@zhang2016gctf] | GPU 加速，並可逐粒子估局部離焦 | 粒子高度不一、需要局部離焦 |

### 挑粒子

對應[[particle_picking]]，實驗室的方法在[[lab_picking]]。

| 工具 | 方法重點 | 選用時機 |
|---|---|---|
| LoG、DoG | 找特定大小的亮斑或暗斑 | 第一輪，還不知道粒子長什麼樣子 |
| 模板比對（RELION、CryoSPARC）[@scheres2015] | 與二維平均或三維投影做相關 | 已有可信的參考；要留意模板偏差 |
| APPLE picker [@heimowitz2018] | 自動取樣訓練支援向量機 | 不想標註 |
| KLT picker [@eldar2020] | 由資料估共變異數，用特徵函數做概似比檢定 | 想要有統計解釋的免標註方法 |
| Topaz [@bepler2019] | 只用正例與未標記資料學習 | 只標了少量粒子 |
| crYOLO [@wagner2019] | 物件偵測網路 | 要處理大量影像、有預訓練模型可用 |
| CryoSegNet [@gyawali2024] | U-Net 加上 SAM | 影像差異大、想用基礎模型 |
| [CRISP](https://github.com/phonchi/CryoParticleSegment) [@crisp2025] | 語意分割加條件隨機場 | 需要粒子輪廓，或要比較不同網路與損失 |

### 二維分類與降維

對應[[dimension_reduction]]與[[classification_2d]]。

| 工具 | 方法重點 | 選用時機 |
|---|---|---|
| RELION、CryoSPARC 二維分類 | 混合模型加姿態邊際化 | 一般流程 |
| CL2D [@sorzano2010] | 階層分裂，用相關熵（correntropy）取代平方距離 | 想要大量、大小相近的類別 |
| ISAC [@yang2012] | 等大小分群，反覆檢查穩定性 | 需要同質、可重現的類別平均 |
| γ-SUP [@chen2014] | 穩健散度，自動決定群數 | 有離群影像、類別大小懸殊，見[[lab_gamma_sup]] |
| Pre-Pro、RE2DC | 2SDR 降維後分群 | 見[[lab_2sdr]]與[[lab_alignment]] |
| ASPIRE `RIRClass2D` | 旋轉不變特徵找最近鄰再平均 | 想避開參考影像造成的偏差 |

### 初始模型與精修

對應[[orientation]]與[[refinement]]。

| 工具 | 方法重點 | 選用時機 |
|---|---|---|
| CryoSPARC ab initio [@punjani2017] | 隨機梯度下降，不需初始模型 | 多數情況的第一選擇 |
| RELION InitialModel | 同類的隨機梯度法 | 使用開放原始碼流程 |
| ASPIRE common lines | 共同線與同步化 | 研究初始模型的理論，或類別平均已經很乾淨 |
| RELION 3D auto-refine [@scheres2012bayes] | 兩半獨立的 MAP 精修 | 標準高解析度精修 |
| Non-uniform refinement [@punjani2020] | 以交叉驗證選局部濾波強度 | 膜蛋白或柔性區域造成局部過度擬合 |
| Blush [@kimanius2024] | 學到的先驗，用於正則化 | 小粒子、訊號很弱 |
| [Cryo-forum](https://github.com/phonchi/Cryo-forum) [@cryoforum2024] | 網路直接預測角度並估計不確定性 | 想篩掉角度不可靠的粒子，見[[lab_cryoforum]] |

### 異質性

對應[[heterogeneity_discrete]]與[[heterogeneity_continuous]]。

| 工具 | 方法重點 | 選用時機 |
|---|---|---|
| 三維分類 | 離散混合模型 | 狀態少而且分得開 |
| 3DVA [@punjani2021] | 帶投影模型的 PPCA | 想快速看到主要的線性變化 |
| [RECOVAR](https://github.com/ma-gilles/recovar) [@gilles2025] | 正則化的三維共變異數估計 | 想要可以分析誤差的線性方法 |
| [cryoDRGN](https://github.com/ml-struct-bio/cryodrgn) [@zhong2021] | 變分自編碼器加座標網路 | 變化大或非線性 |
| 3DFlex [@punjani2023]、[DynaMight](https://github.com/3dem/DynaMight) [@schwab2024] | 一個參考結構加上變形場 | 連續形變，想把所有粒子併入同一張高解析度圖 |
| e2gmm [@chen2021] | 高斯球表示 | 想直接看到局部位移 |
| [CLEAPA](https://github.com/tengyulin/energy_aware_pathfinding) [@cleapa2024] | 在潛在空間的能量地景找路徑 | 已有潛在座標，想描述構形轉換，見[[lab_cleapa]] |

### 後處理、建模與驗證

對應[[resolution]]與[[model_building]]。

| 工具 | 方法重點 | 選用時機 |
|---|---|---|
| RELION PostProcess | 遮罩校正 FSC、B-factor 銳化 | 每次精修後都要做 |
| ResMap [@kucukelbir2014]、blocres [@cardone2013] | 局部解析度 | 解析度在各區域差很多 |
| LocScale [@jakobi2017] | 以參考模型調整局部振幅 | 已有初步原子模型 |
| DeepEMhancer [@sanchezgarcia2021] | 網路後處理 | 輔助看圖與建模；量化分析仍用原始密度圖 |
| [ModelAngelo](https://github.com/3dem/model-angelo) [@jamali2024] | 圖神經網路加隱藏馬可夫模型 | 解析度約 4 Å 或更好、想自動建模或辨認未知蛋白 |
| Phenix [@afonine2018]、Coot | 模型精修與手動修正 | 完成並驗證原子模型 |
| Q-score [@pintilie2020] | 每個原子周圍的密度與理想高斯的相關 | 檢查局部是否真的看得到原子 |

## 公開資料 {#data}

| 資料庫 | 內容 | 適合用來 |
|---|---|---|
| [EMPIAR](https://www.ebi.ac.uk/empiar/) | 原始影片、顯微照片、粒子影像 | 重跑真實流程 |
| [EMDB](https://www.ebi.ac.uk/emdb/) | 三維密度圖、半圖、遮罩、FSC | 試做後處理與驗證；當作模擬的真值密度圖 |
| [PDB](https://www.rcsb.org/) | 原子模型 | 產生乾淨密度圖；檢查密度圖 |

下載前先看三件事：資料停在哪一步（影片、照片或粒子）、總大小（影片動輒數 TB）、像素大小與電壓等參數是否齊全。

### 有標準答案的評比資料

研究演算法時，有真值的資料比漂亮的真實資料更有用。

| 資料 | 真值 | 對應章節 |
|---|---|---|
| [CryoPPP](https://github.com/BioinfoMachineLearning/cryoppp) [@dhakal2023] | 專家標註的粒子座標 | [[particle_picking]] |
| [CryoBench](https://cryobench.cs.princeton.edu/) [@jeon2024] | 合成影像的構形、姿態 | [[heterogeneity_continuous]] |
| [cryoEM_synthetic_continua](https://github.com/evanseitz/cryoEM_synthetic_continua) | 已知連續構形的密度圖與投影 | [[heterogeneity_continuous]] |
| ASPIRE `Simulation` | 自訂密度圖、CTF、位移、角度與雜訊 | [[synthetic_data]] |

常拿來入門的真實資料有 EMPIAR-10028（80S 核糖體）、EMPIAR-10005（TRPV1）、EMPIAR-10025（T20S 蛋白酶體）。前兩組也出現在[[lab_alignment]]的實驗裡，讀論文時可以直接對照。

## 讀物 {#reading}

**先讀這幾篇綜述。** Cheng 等人的入門文章 [@cheng2015primer] 從樣品講到結構，沒有生物背景也讀得懂。Bendory 等人 [@bendory2020] 用訊號處理的語言寫整個問題。Singer 與 Sigworth [@singer2020] 對統計模型交代得最完整，適合當作本站主線的對照讀物。實驗室參與的綜述有兩篇：從統計角度回顧整個領域的[史丹佛技術報告](https://statistics.stanford.edu/technical-reports/cryo-em-breakthroughs-chemistry-structural-biology-and-statistical-underpinnings)，以及談結構多型性的 [-@poly2021]。

**再依問題讀原始論文。**

| 想弄懂的問題 | 起點 |
|---|---|
| 為什麼要對所有角度加權，而不是選一個 | [-@sigworth1998]、[-@scheres2005] |
| 正則化強度怎麼由資料決定 | [-@scheres2012bayes] |
| 低訊雜比下需要多少影像 | [-@perry2019]、[-@bandeira2020mra] |
| 分類怎樣才算穩定 | [-@yang2012]、[-@chen2014] |
| 高維資料的 PCA 哪裡會失效 | [-@johnstone2001]、[-@gavish2017] |
| 解析度數字代表什麼 | [-@rosenthal2003]、[-@sorzano2022] |
| 構形變化怎麼從投影估計 | [-@katsevich2015]、[-@punjani2021]、[-@zhong2021] |

**課程與手冊。** 加州理工學院的 [Getting Started in Cryo-EM](https://cryo-em-course.caltech.edu/) 有完整影片，光學與儀器的部分講得很仔細。[Cryo-EM 101](https://cryoem101.org/) 用動畫說明實驗步驟。[learn_cryoem_math](https://github.com/geoffwoollard/learn_cryoem_math) 用 notebook 推導成像與重建的數學。

**影像處理。** 先備四章主要參考 Szeliski [@szeliski2022]、Forsyth 與 Ponce [@forsyth2012]，以及 Howse 與 Minichino [@howse2020]。
