---
title: 名詞與縮寫對照
short: 名詞對照
subtitle: 依主題整理本站用到的中英文名詞，每一項用一句話說明，並連到主要章節。
card: 中英文名詞、縮寫與一句話說明。
---
同一個英文字在不同領域常有不同譯名。這裡列出本站採用的譯名，查文獻時可以對照英文。

## 樣品、影像與資料 {#data}

| 中文 | 英文 | 說明 | 章節 |
|---|---|---|---|
| 低溫電子顯微鏡（低溫電顯） | cryogenic electron microscopy, cryo-EM | 把含水樣品急速降溫，再用電子束成像 | [[spa_overview]] |
| 單粒子分析 | single-particle analysis, SPA | 用大量同種分子的二維投影估計三維結構 | [[spa_overview]] |
| 玻璃態冰 | vitreous ice | 急速降溫形成的非晶冰，保留分子在溶液中的樣子 | [[spa_overview]] |
| 影片、影格 | movie, frame | 一次曝光拆成多張短曝光影像 | [[preprocessing]] |
| 顯微照片 | micrograph | 影格經位移校正並平均後的大張影像 | [[preprocessing]] |
| 粒子 | particle | 顯微照片中一個分子的投影，以及裁切出來的小影像 | [[particle_picking]] |
| 像素大小 | pixel size | 一個像素對應的實際長度，單位 Å | [[conventions]] |
| 劑量 | dose, fluence | 單位面積通過的電子數，單位 e⁻/Å² | [[preprocessing]] |
| 訊雜比 | signal-to-noise ratio, SNR | 訊號變異數除以雜訊變異數 | [[image_formation]] |

## 成像 {#imaging}

| 中文 | 英文 | 說明 | 章節 |
|---|---|---|---|
| 投影 | projection | 沿電子束方向把密度積分成二維影像 | [[image_formation]] |
| 弱相位近似 | weak-phase approximation | 薄樣品只造成微小相位改變，成像因此接近線性 | [[image_formation]] |
| 對比轉換函數 | contrast transfer function, CTF | 顯微鏡如何改變各空間頻率成分的振幅與正負號 | [[image_formation]] |
| 點擴散函數 | point spread function, PSF | CTF 在實空間的對應 | [[image_formation]] |
| 離焦 | defocus | 刻意偏離焦點以產生低頻對比 | [[image_formation]] |
| 像散 | astigmatism | 離焦隨方向而變 | [[preprocessing]] |
| 包絡函數 | envelope function | 高頻訊號的衰減 | [[image_formation]] |
| Fourier 切片定理 | Fourier slice theorem | 投影的二維 Fourier 轉換，等於密度圖的三維 Fourier 轉換過原點的切面 | [[image_formation]] |

## 統計推論 {#inference}

| 中文 | 英文 | 說明 | 章節 |
|---|---|---|---|
| 概似 | likelihood | 把觀測資料固定，將它的機率密度看成參數的函數 | [[likelihood]] |
| 先驗、後驗 | prior, posterior | 看資料前與看資料後的機率分布 | [[likelihood]] |
| 邊際化 | marginalization | 對未知的姿態或類別積分 | [[likelihood]] |
| 干擾參數 | nuisance parameter | 必須處理但不是主要目標的參數，例如姿態 | [[likelihood]] |
| 白化 | whitening | 把有色雜訊轉成各頻率變異數相同的白雜訊 | [[likelihood]] |
| 最大後驗估計 | maximum a posteriori, MAP | 使後驗密度最大的參數 | [[em_inference]] |
| 期望最大化 | expectation–maximization, EM | 交替計算潛在變數的後驗權重與更新參數 | [[em_inference]] |
| 模型偏差 | model bias | 初始模板的特徵留在結果裡 | [[em_inference]] |
| 可識別性 | identifiability | 不同參數是否會產生相同的資料分布 | [[prereq_stats]] |

## 對齊、降維與分類 {#classification}

| 中文 | 英文 | 說明 | 章節 |
|---|---|---|---|
| 互相關 | cross-correlation | 一張影像平移後與另一張的內積 | [[alignment_2d]] |
| 多參考對齊 | multi-reference alignment, MRA | 從位移或角度未知的多筆觀測估計訊號；參考有多張時，還要同時決定類別 | [[classification_2d]] |
| 同步化 | synchronization | 由兩兩相對角度估計全部的絕對角度 | [[alignment_2d]] |
| 類別平均 | class average | 同一類影像對齊後的平均 | [[classification_2d]] |
| 主成分分析 | principal component analysis, PCA | 找變異最大的正交方向 | [[dimension_reduction]] |
| 可轉向主成分分析 | steerable PCA | 把每張影像的所有平面內旋轉都納入的 PCA | [[dimension_reduction]] |
| 多線性主成分分析 | multilinear PCA, MPCA | 分別找列方向與行方向的投影 | [[lab_mpca]] |
| 兩階段降維 | two-stage dimension reduction, 2SDR | 先 MPCA 再對係數做 PCA | [[lab_2sdr]] |
| 收縮 | shrinkage | 把特徵值或係數往零拉，以降低變異 | [[dimension_reduction]] |
| Stein 不偏風險估計 | Stein's unbiased risk estimate, SURE | 不需要真值就能估計去雜訊的均方誤差 | [[dimension_reduction]] |
| 廣義資訊準則 | generalized information criterion, GIC | 模型不必完全正確也能用的選模準則 | [[dimension_reduction]] |
| γ 散度 | γ-divergence | 對離群點穩健的分布差異度量 | [[lab_gamma_sup]] |
| 吸引效應 | attractor effect | 大類別的平均較乾淨，因而不斷吸走其他影像 | [[classification_2d]] |

## 三維重建與精修 {#reconstruction}

| 中文 | 英文 | 說明 | 章節 |
|---|---|---|---|
| 反投影 | backprojection | 投影算子的伴隨運算 | [[reconstruction]] |
| 網格化 | gridding | 把不在格點上的 Fourier 取樣放到規則網格 | [[reconstruction]] |
| 角度 | orientation | 分子相對於顯微鏡怎麼轉，用三個 Euler 角、旋轉矩陣 $R$ 或四元數表示 | [[orientation]] |
| 投影方向 | viewing direction | 電子束從哪個方向穿過分子，由前兩個 Euler 角決定 | [[image_formation]] |
| 平面內旋轉 | in-plane rotation | 投影方向固定後，影像在平面內轉的角度，也就是第三個 Euler 角 | [[alignment_2d]] |
| 姿態 | pose | 角度與平面位移合稱，$\phi_i=(R_i,t_i)$ | [[orientation]] |
| 共同線 | common line | 兩張投影的 Fourier 轉換共享的一條直線 | [[orientation]] |
| 初始模型 | ab initio model | 不依賴已知結構得到的低解析度密度圖 | [[orientation]] |
| 分支界限 | branch and bound | 用誤差的下界（或相似度的上界）排除不可能的姿態 | [[orientation]] |
| 投影比對 | projection matching | 與模型的投影比較以決定姿態 | [[refinement]] |
| 非均勻精修 | non-uniform refinement | 各區域使用不同的正則化強度 | [[refinement]] |
| 偏好方向 | preferred orientation | 分子在冰層裡傾向少數幾種方向，投影方向因此集中 | [[refinement]] |
| 手性 | handedness | 結構是左手還是右手；只看投影無法分辨 | [[orientation]] |

## 解析度與驗證 {#validation}

| 中文 | 英文 | 說明 | 章節 |
|---|---|---|---|
| 半圖 | half-map | 粒子隨機分成兩組，各自獨立重建的密度圖 | [[resolution]] |
| Fourier 殼層相關 | Fourier shell correlation, FSC | 兩張密度圖在各頻率殼層上的相關 | [[resolution]] |
| 頻譜訊雜比 | spectral signal-to-noise ratio, SSNR | 各頻率的訊號功率與雜訊功率比 | [[reconstruction]] |
| 黃金標準 | gold standard | 粒子分成兩組，各自獨立精修 | [[resolution]] |
| 相位隨機化 | phase randomization | 打亂高頻相位，估計遮罩造成的虛假相關 | [[resolution]] |
| 局部解析度 | local resolution | 各位置的可重現程度 | [[resolution]] |
| B 因子 | B-factor | 高頻振幅隨頻率平方指數衰減的係數 | [[resolution]] |
| 銳化 | sharpening | 放大高頻振幅，補償衰減 | [[resolution]] |

## 異質性與建模 {#heterogeneity}

| 中文 | 英文 | 說明 | 章節 |
|---|---|---|---|
| 異質性 | heterogeneity | 樣品中混有不同組成或構形 | [[heterogeneity_discrete]] |
| 構形 | conformation | 同一分子的不同立體形狀 | [[heterogeneity_continuous]] |
| 潛在空間 | latent space | 以少數座標描述每張影像構形的空間 | [[heterogeneity_continuous]] |
| 變分自編碼器 | variational autoencoder, VAE | 用網路近似後驗分布的潛在變數模型 | [[heterogeneity_continuous]] |
| 自由能地景 | free-energy landscape | 由構形出現的機率換算出的能量 | [[heterogeneity_continuous]] |
| 本徵維度 | intrinsic dimension | 描述資料局部變化所需的最少座標數 | [[lab_intrinsic_dim]] |
| 密度圖 | density map | 三維重建的結果 | [[model_building]] |
| 原子模型 | atomic model | 原子的種類與座標 | [[model_building]] |
| Q-score | Q-score | 原子周圍密度與理想高斯分布的相關 | [[model_building]] |

## 檔案與資料庫 {#files}

| 名稱 | 全名 | 說明 |
|---|---|---|
| MRC、MRCS | Medical Research Council 格式 | 存放影像、影像堆疊或密度圖的二進位檔 |
| STAR | Self-defining Text Archive and Retrieval | 文字表格，RELION 用來記錄粒子的參數 |
| EMPIAR | Electron Microscopy Public Image Archive | 原始影像資料庫 |
| EMDB | Electron Microscopy Data Bank | 密度圖資料庫 |
| PDB | Protein Data Bank | 原子模型資料庫 |

座標軸、角度與檔案的細節見[[conventions]]。
