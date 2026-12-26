---
title: 異質性 I：離散類別與線性變異
short: 異質性：分類與線性
subtitle: 同一批粒子裡可能混著好幾種結構。先假設類別有限，再假設變化是線性的，看看這兩種模型各能估到什麼、各在哪裡失效。
formula: $y_i=A_iV(z_i)+\varepsilon_i$
card: 三維分類的混合模型、訊號扣除、三維共變異數估計、3DVA 的 EM、旋轉運動在 PCA 中的彎曲，以及 multi-body。
---
前面幾章都假設每一顆粒子的結構相同，影像之間只差在姿態與成像條件。實際的分子會彎、會轉，複合體會少一塊或多接一個配體。把這些粒子全部平均，活動的部分就糊掉了。

本章把密度圖 $V$ 換成隨粒子改變的 $V(z_i)$，討論兩種最常用的假設：$z_i$ 只有 $K$ 種取值，或 $V$ 是 $z_i$ 的線性函數。非線性的模型留給[[heterogeneity_continuous]]。

## 模型與它的困難 {#model}

第 $i$ 張影像寫成

$$
y_i=A_iV(z_i)+\varepsilon_i,\qquad A_i=H_iT_{t_i}P_{R_i},\qquad \varepsilon_i\sim N(0,\sigma^2I) .
$$ (eq:model)

$z_i$ 描述第 $i$ 顆粒子的構形（conformation）或組成。它和姿態 $\phi_i=(R_i,t_i)$ 一樣沒有被觀測到。三種常見的假設是：

| 假設 | $V(z)$ | 待估的量 | 代表方法 |
|---|---|---|---|
| 離散 | $V_{z}$，$z\in\{1,\dots,K\}$ | $K$ 張密度圖、比例 $\pi_k$ | 三維分類 |
| 線性 | $V_0+\sum_{j\le r}z_jV_j$ | 平均、$r$ 個主成分 | 3DVA、共變異數估計、RECOVAR |
| 非線性 | $D_\theta(z)$ | 解碼器參數 $\theta$ | cryoDRGN、3DFlex、DynaMight |

三者的差別在於 $V(z)$ 這個集合的形狀：幾個孤立的點、一個平面，或一個彎曲的曲面。

{{concept hetmodels | 四種描述構形的方式，差別在 $z$ 是什麼。本章講前兩種，後兩種在[[heterogeneity_continuous]]。}}

### 全部平均會損失什麼

先看不處理異質性的代價。假設分子有一塊區域 $D$ 會移動，兩種狀態相差平移 $\delta$，比例是 $\beta$ 與 $1-\beta$。角度已知時，一起重建得到兩者的加權平均。平移在 Fourier 空間只改變相位，所以這一塊的 Fourier 係數變成

$$
\widehat D(k)\,\big[\beta+(1-\beta)e^{-2\pi i\,k\cdot\delta}\big] .
$$

$\beta=1/2$ 時中括號的絕對值是 $\lvert\cos(\pi k\cdot\delta)\rvert$。$\delta$ 長 5 Å，沿著 $\delta$ 的方向看，在 $1/20$ Å⁻¹ 剩 $\cos(\pi/4)=0.71$，到 $1/10$ Å⁻¹ 完全抵消，到 $1/5$ Å⁻¹ 又回到 1。兩個固定狀態造成的是振盪，不是單純的模糊。

連續運動則不同。若位移 $\delta\sim N(0,\sigma_\delta^2I)$，取期望值得到

$$
\E\big[e^{-2\pi i\,k\cdot\delta}\big]=\exp(-2\pi^2\sigma_\delta^2\lvert k\rvert^2),
$$

相當於額外乘上一個 B-factor $8\pi^2\sigma_\delta^2$。$\sigma_\delta=2$ Å 時，10 Å 的細節剩 $e^{-0.79}=0.45$，5 Å 的剩 $e^{-3.16}=0.04$。整體解析度很好、某個區域卻特別糊，往往就是這種情形。

## 二維的變異不等於三維的變異 {#confound}

最直接的想法是對影像做 PCA，看它們怎麼變。[[dimension_reduction]]已經提醒過，影像的變異大多來自投影方向。現在可以把這句話寫成式子。

設 $V$ 的平均為 $\mu$、共變異數為 $\Sigma_V$，並假設構形與姿態獨立。

::: proof 影像共變異數拆成三項
給定姿態（也就是給定 $A$），由式 [[eq:model]]

$$
\E[y\mid A]=A\mu,\qquad \Cov(y\mid A)=A\Sigma_VA\T+\sigma^2I .
$$

第一個等號用到 $V$ 與 $A$ 獨立：知道姿態不會改變 $V$ 的平均。全共變異數公式說

$$
\Cov(y)=\E_A\big[\Cov(y\mid A)\big]+\Cov_A\big(\E[y\mid A]\big) .
$$

代入上面兩式，

$$
\Cov(y)=\E_A\big[A\Sigma_VA\T\big]+\Cov_A(A\mu)+\sigma^2I .
$$
:::

$$
\Cov(y)=\underbrace{\E_A[A\Sigma_VA\T]}_{\text{構形}}+\underbrace{\Cov_A(A\mu)}_{\text{投影方向與 CTF}}+\underbrace{\sigma^2I}_{\text{雜訊}} .
$$ (eq:total)

{{concept variance | 影像變異的三個來源。}}

第二項和異質性無關。就算 $\Sigma_V=0$，它仍然存在，而且通常比第一項大得多。下面用六顆球組成一個分子，讓其中兩顆球擺動 $\pm34$ 度，從 400 個方向看，不加雜訊。

{{fig viewconf | 左：總變異中，方向占絕大部分。中：前 10 個二維主成分幾乎都在描述方向。右：固定投影方向之後，第一主成分才跟著真實轉角走。}}

構形只占總變異的 {{v viewconf.conf:.0%}}，前 10 個主成分裡沒有一個以構形為主。固定方向後，同一個分析立刻有用，第一主成分和轉角的相關是 {{v viewconf.rho:.2f}}。

{{run viewconf | 變異的拆解}}

所以有兩條路。一條是先把同一個方向的影像挑出來，在每個方向裡各做一次分析，再想辦法把不同方向的結果接起來，[[heterogeneity_continuous]]的流形方法起初就是這樣做。另一條是把 $A_i$ 放進模型，直接估三維的量。本章走第二條。

獨立這個假設也要留意。若某個構形比較容易以特定方向貼在氣水界面，$\E[y\mid A]$ 就不再是 $A\mu$，兩種來源會混在一起。這時若每個方向都還看得到各種構形，問題仍可解；若某個構形只出現在某些方向，單靠這些資料就無法區分影像的差異來自結構，還是來自投影方向。

## 離散模型：三維分類 {#classification}

假設只有 $K$ 種結構，$\Pr(z_i=k)=\pi_k$。把類別與姿態都當成潛在變數，一張影像的概似是

$$
p(y_i\mid\Theta)=\sum_{k=1}^K\pi_k\int p(\phi)\,(2\pi\sigma^2)^{-d/2}\exp\Big(-\frac{\|y_i-A_\phi V_k\|^2}{2\sigma^2}\Big)d\phi,
$$ (eq:mix)

$\Theta=\{V_k,\pi_k,\sigma^2\}$。這是[[em_inference]]的混合模型，潛在變數多了類別這一維 [@scheres2010heterogeneity]。

::: proof 三維分類的 E 步與 M 步
把姿態離散成格點 $\phi$，完整資料的對數概似是

$$
\ell_c=\sum_i\sum_{k,\phi}\mathbf 1[z_i=k,\phi_i=\phi]\Big\{\log\pi_k+\log p(\phi)-\frac d2\log(2\pi\sigma^2)-\frac{\|y_i-A_{i\phi}V_k\|^2}{2\sigma^2}\Big\} .
$$

$A_{i\phi}=H_iT_tP_R$，CTF 隨影像而異。

**E 步。** 指示變數的條件期望值就是後驗機率，由貝氏定理

$$
w_{ik\phi}=\frac{\pi_kp(\phi)\exp\big(-\|y_i-A_{i\phi}V_k\|^2/2\sigma^2\big)}{\sum_{k',\phi'}\pi_{k'}p(\phi')\exp\big(-\|y_i-A_{i\phi'}V_{k'}\|^2/2\sigma^2\big)} .
$$

分母對**類別與姿態一起**加總，所以 $\sum_{k,\phi}w_{ik\phi}=1$。

**M 步，比例。** 在 $\sum_k\pi_k=1$ 的限制下最大化 $\sum_{i,k,\phi}w_{ik\phi}\log\pi_k$。用 Lagrange 乘數，$\sum_{i,\phi}w_{ik\phi}/\pi_k=\eta$，對 $k$ 加總得 $\eta=n$，

$$
\pi_k=\frac1n\sum_{i,\phi}w_{ik\phi} .
$$

**M 步，密度圖。** 各類分開，每一類最小化 $\sum_{i,\phi}w_{ik\phi}\|y_i-A_{i\phi}V_k\|^2$。令梯度為 0，

$$
\Big(\sum_{i,\phi}w_{ik\phi}A_{i\phi}\T A_{i\phi}\Big)V_k=\sum_{i,\phi}w_{ik\phi}A_{i\phi}\T y_i .
$$

**M 步，雜訊。** 對 $\sigma^2$ 微分，$\dfrac{nd}{2\sigma^2}=\dfrac1{2\sigma^4}\sum w_{ik\phi}\|y_i-A_{i\phi}V_k\|^2$，所以

$$
\sigma^2=\frac1{nd}\sum_{i,k,\phi}w_{ik\phi}\|y_i-A_{i\phi}V_k\|^2 .
$$
:::

M 步的密度圖更新就是[[reconstruction]]的加權重建，做 $K$ 次而已。每顆粒子對各類別、各姿態的貢獻，由相應的後驗機率決定。計算量是單一結構精修的 $K$ 倍，記憶體也要放 $K$ 組參考投影。

實際軟體會再加上密度圖的先驗。RELION 假設每個 Fourier 係數 $\widehat V_k(\xi)\sim N(0,\tau_k^2(\lvert\xi\rvert))$ [@scheres2012bayes]，正規方程式的左邊就多一個隨頻率改變的對角項 $\sigma^2/\{T\,\tau_k^2(\lvert\xi\rvert)\}$，$T$ 是使用者可調的倍率。後面會看到這一項在分類時特別關鍵。

### 小型實作 {#toy}

三維的完整搜尋太慢，下面用二維物體的一維投影當縮小版：未知的是一張 $20\times20$ 的圖，每次觀測得到的是某個角度的一維投影。兩種結構只差一顆小球的位置，比例 35％ 與 65％，共 2,000 張。每張影像有一個來自共識精修的角度，誤差約 6 度，EM 在它附近重新對角度積分，對應軟體裡的局部角度搜尋。

{{steps em-steps | 兩類結構的 EM：從幾乎相同的起點開始}}

收斂後正確率是 {{v em_class.acc:.1%}}。如果真實結構與投影角度都已知，最好也只能做到 {{v em_class.oracle:.1%}}，剩下的錯誤來自雜訊，不是演算法。

這個上限可以算出來。已知姿態時，兩類的最佳判別只看投影之差 $\Delta_i=A_i(V_1-V_2)$。比例相等時錯誤率為

$$
\Pr(\text{分錯})=\Phi\Big(-\frac{\|\Delta_i\|}{2\sigma}\Big) .
$$ (eq:err)

::: proof 兩類已知時的錯誤率
設真類別是 1，$y=A V_1+\varepsilon$。判給 2 的條件是 $\|y-AV_1\|^2>\|y-AV_2\|^2$。代入 $y$，

$$
\|\varepsilon\|^2>\|\Delta+\varepsilon\|^2=\|\Delta\|^2+2\Delta\T\varepsilon+\|\varepsilon\|^2
\quad\Longleftrightarrow\quad
\Delta\T\varepsilon<-\tfrac12\|\Delta\|^2 .
$$

$\Delta\T\varepsilon\sim N(0,\sigma^2\|\Delta\|^2)$，標準化後右邊是 $-\|\Delta\|/(2\sigma)$。
:::

$\|\Delta_i\|$ 是**差異部分**投影後的範數，和整個分子有多大無關。差異集中在小區域時，錯誤率只看那一小塊；而且同一個差異從不同方向看，$\|\Delta_i\|$ 也不同，有些投影方向本來就分不出來。

### 起始值與對稱的陷阱

若 $K$ 個起始結構完全一樣，E 步給每一類相同的權重，M 步又得到相同的結構，各類永遠分不開。上面的程式試過這種起點，40 輪之後後驗機率和 0.5 的差距仍在 $10^{-15}$ 以下。所以起始值一定要打破對稱。常見的做法有三種：

- **隨機分組。** 把粒子隨機分成 $K$ 份，各做一次重建。每份都接近平均結構，差異只有雜訊，偏見最少。
- **加擾動。** 在共識圖上加低頻的隨機變化。上面的動畫用這個方法。
- **給不同的參考。** 用已知的結構或前一輪的結果。收斂快，但結果可能只是反映給定的差異。

起點不同，可能停在不同的局部極大值。

{{fig kselect | 同一批資料、不同類別數，每個 K 各試 4 個起點。左：最大概似一路上升。中：BIC 在 K=2 最低。右：不同起點給出的分組越來越不一致。}}

$K=2$ 的 4 個起點中，最差的一個對數概似只比 $K=1$ 高 {{v em_class.lbad:.0f}}，最好的高 {{v em_class.l2:.0f}}。所以同一個設定至少要跑幾次，看概似，也看分組是否相同。

### 類別數怎麼決定 {#choosek}

式 [[eq:mix]] 的最大值不會隨 $K$ 增加而下降：$K+1$ 類的模型令 $\pi_{K+1}=0$ 就退回 $K$ 類。因此只看最大概似，增加類別永遠不吃虧。上圖從 $K=2$ 增加到 4，對數概似又多了 {{v em_class.l4:.0f}} − {{v em_class.l2:.0f}}，真結構只有兩種，多出來的部分是在擬合雜訊。

BIC 加上參數個數的懲罰，在這個例子選對了 $K={{v em_class.bestK}}$。真實資料沒有這麼乾淨：雜訊模型、姿態與 CTF 都有誤差，類別也常是一段連續運動切出來的，「正確的 $K$」未必存在。比較務實的判斷是：

- 換起點、換一半的粒子之後，這一類還會出現嗎？
- 各類的差異集中在合理的區域，還是散布在整張密度圖？
- 各類的投影方向分布相近嗎？

最後一項針對一種常見的失敗。軟體若把不同方向的粒子分進不同類別，各類會在不同方向上出現拉長的條紋 [@scheres2016]。這時分開的是方向，不是結構。

Scheres 在 2016 年整理的經驗是，資料較少時每類平均至少 5,000 顆粒子，資料多時也很少用超過 8 到 10 類，主因是計算量 [@scheres2016]。這是當時的經驗，實際需要多少仍取決於式 [[eq:err]] 的訊號大小。

分類也不必一次做完。常見的做法是先分成少數幾類，丟掉明顯損壞的粒子，再把留下的合併，重新精修姿態，然後做第二次、範圍更小的分類。每一輪的差異來源變少，留下的訊號就更容易分辨。

### 類別為什麼會崩塌

分類時常看到某幾類吸走大部分粒子，其他類逐漸變空。這是 EM 的正回饋：一類的粒子變多，重建的雜訊變少，投影與影像更像，於是下一輪又分到更多。

::: proof 粒子少的類別為什麼吃虧
設兩類的真結構相同，第 $k$ 類的重建是 $\widehat V_k=V+e_k$，$e_k$ 是重建的誤差。一張**沒有參與重建**的影像 $y=AV+\varepsilon$，它的殘差期望值是

$$
\E\|y-A\widehat V_k\|^2=\E\|\varepsilon-Ae_k\|^2=d\sigma^2+\E\|Ae_k\|^2 .
$$

交叉項消失，因為 $\varepsilon$ 與 $e_k$ 獨立且平均為 0。用 $n_k$ 張影像重建 $p$ 個參數時，最小平方誤差的共變異數是 $\sigma^2(\sum_iA_i\T A_i)^{-1}$，平均每張影像的

$$
\E\|Ae_k\|^2=\tr\Big(A\T A\,\sigma^2\big(\textstyle\sum_iA_i\T A_i\big)^{-1}\Big)\approx\frac{\sigma^2p}{n_k} .
$$

兩類的對數概似差（第 2 類減第 1 類）約為 $\dfrac p2\Big(\dfrac1{n_1}-\dfrac1{n_2}\Big)$。$n_2<n_1$ 時，第 2 類平均而言會輸，下一輪 $n_2$ 更小。
:::

對參與重建的影像來說，情況正好相反：重建裡含有它自己的雜訊，殘差平均減少約 $\sigma^2p/n_k$，粒子越少的類別越「黏」住自己的成員。兩個效應都與 $p/n_k$ 成正比，$p$ 是有效參數的個數。正則化壓低高頻，就是在減少 $p$，兩種偏差同時變小。

### 用 RELION 跑一次，並和自己寫的對照 {#relion}

下面用三維資料：1,200 張 $32\times32$ 的影像，SNR 0.15，含 CTF，姿態已知。六成粒子有一顆配體，四成沒有。同一批影像、同樣的兩個起始密度圖，分別交給 `relion_refine`（`--K 2 --skip_align`）和自己寫的 EM。

{{fig relion_class | 切面通過配體。兩個程式找到的差異都集中在同一個位置。}}

{{out relion_class}}

RELION 的正確率是 {{v relion_class.acc2:.1%}}，自己寫的是 {{v relion_class.acc1:.1%}}，已知真結構的上限是 {{v relion_class.orc:.1%}}。兩者對 {{v relion_class.agree:.1%}} 的粒子給出相同的判斷。

輸出的第三行值得多看一眼。把隨頻率改變的 $\sigma^2/(T\tau^2)$ 換成一個固定的懲罰，其他都不變，正確率就掉到 {{v relion_class.flat:.1%}}，等於亂猜，而後驗機率的最大值平均是 {{v relion_class.pflat:.3f}}。高頻幾乎沒有訊號，固定的懲罰壓不住那裡的雜訊，每一類都記住了自己成員的雜訊。**後驗機率接近 1 只代表模型很有把握，不代表分對了。**

除了頻譜先驗，RELION 還多做了幾件事：第一輪用相關係數代替概似以避開灰階尺度的問題、把參考放大兩倍再切片以減少內插誤差、每輪依目前的解析度限制使用的頻率、把球外的溶劑設為 0。小例子裡看不出差別，真實資料少了任何一項都可能失敗。

{{run relion_class | 固定姿態的三維分類：自寫 EM 與 relion_refine}}

## 只看一個區域：遮罩與訊號扣除 {#focus}

配體很小，其他部分卻在大幅擺動時，整個分子一起分類會先把擺動分開，因為那裡的 $\|\Delta\|$ 最大。想問的是配體，就得把比較限制在它附近。

**focused classification** 只讓遮罩內的密度在各類之間不同。通常沿用共識精修的姿態，不再搜尋角度。這樣粒子不會靠轉動把想看的區域移出遮罩，計算也快得多 [@scheres2016]。

只遮參考還不夠。把密度圖分成遮罩內外兩塊，$V=V_{\rm in}+V_{\rm out}$，影像是

$$
y_i=A_iV_{{\rm in},z_i}+A_iV_{{\rm out},i}+\varepsilon_i .
$$

參考只有 $V_{{\rm in},k}$，兩類的殘差平方差是

$$
\begin{aligned}
&\|y_i-A_iV_{\rm in,1}\|^2-\|y_i-A_iV_{\rm in,2}\|^2\\
&\quad=-2(\varepsilon_i+A_iV_{{\rm in},z_i})\T\Delta_i+\|A_iV_{\rm in,1}\|^2-\|A_iV_{\rm in,2}\|^2\;-\;2\,(A_iV_{{\rm out},i})\T\Delta_i .
\end{aligned}
$$

最後一項是多出來的：外部密度的投影和配體的投影重疊時，它會隨方向改變，和類別無關，但會被當成證據。這一項沒有經過正規化，遮罩外的投影訊號越強，干擾就越大。

訊號扣除（partial signal subtraction）[@bai2015] 用共識圖預測外部的投影，先減掉：

$$
y_i^{\rm sub}=y_i-A_i\widehat V_{\rm out}\;\Rightarrow\;\text{剩下的干擾是}\;-2\big(A_i(V_{{\rm out},i}-\widehat V_{\rm out})\big)\T\Delta_i .
$$

干擾從整個外部密度縮小成外部密度的**誤差**。

{{concept subtract | 訊號扣除。灰色是圈外的密度，綠色是想看的配體，橘圈是遮罩。}}

{{fig focus | 有一個大臂連續擺動，另一角有一顆占有率 50% 的配體（橘圈內）。整個分子一起分類，分到的是臂；只遮參考時差異圖雜亂；扣掉外部訊號後才看得到配體。}}

{{out focus}}

只遮參考的正確率 {{v focus.ref:.2f}}，加上扣除後是 {{v focus.sub:.2f}}。和上限 {{v focus.orc:.2f}} 的差距來自臂本身在動，共識圖只能扣掉它的平均。

{{run focus | 三種做法的比較}}

::: detail 遮罩越小，統計上越難
遮罩縮小時，未知數減少，干擾也減少；但 $\|\Delta_i\|$ 不會因為遮罩縮小而增加。若整個可變區域的分子量太小，單張影像提供的證據就不夠，再好的演算法也只能停在式 [[eq:err]]。

要在遮罩內**重新估姿態**則更嚴格。Scheres 的經驗值是遮罩內至少 150–200 kDa，與單獨解一個同樣大小的分子差不多；更小的區域，改用固定姿態的分類。遮罩內的功率譜較低，RELION 的 $T$ 因此常從 4 調高到 10–40 [@scheres2016]。
:::

## 不分類，直接估三維共變異數 {#covariance}

類別數多或變化連續時，分類不再適合。換一個問題：不問有幾種結構，只問結構怎麼變，也就是估計 $V$ 的平均 $\mu$ 與共變異數 $\Sigma_V$。

若有 $K$ 種離散結構，$\Sigma_V=\sum_k\pi_k(V_k-\mu)(V_k-\mu)\T$ 的秩最多是 $K-1$，因為 $\sum_k\pi_k(V_k-\mu)=0$。不必先決定 $K$，特徵值的個數就給出線索 [@katsevich2015]。

### 從投影估計：正規方程式

我們看不到 $V_i$，只看得到 $y_i$。但給定姿態，$y_i$ 的共變異數是 $\Sigma_V$ 的線性函數：

$$
\E\big[(y_i-A_i\mu)(y_i-A_i\mu)\T\big]=A_i\Sigma_VA_i\T+\sigma^2I .
$$

用單張影像的殘差做外積，波動雖然很大，卻是這個矩陣的不偏估計，於是可以拿來做迴歸：

$$
\widehat\Sigma_V=\argmin_\Sigma\ \frac1n\sum_{i=1}^n\big\|(y_i-A_i\widehat\mu)(y_i-A_i\widehat\mu)\T-(A_i\Sigma A_i\T+\sigma^2I)\big\|_F^2 .
$$ (eq:covls)

::: proof 正規方程式
記 $E_i=(y_i-A_i\widehat\mu)(y_i-A_i\widehat\mu)\T-\sigma^2I$，目標函數是 $f(\Sigma)=\frac1n\sum_i\|E_i-A_i\Sigma A_i\T\|_F^2$。取任意對稱方向 $\Delta$，

$$
\begin{aligned}
f(\Sigma+t\Delta)-f(\Sigma)
&=-\frac{2t}n\sum_i\big\langle E_i-A_i\Sigma A_i\T,\ A_i\Delta A_i\T\big\rangle+O(t^2)\\
&=-\frac{2t}n\sum_i\tr\big\{(E_i-A_i\Sigma A_i\T)\T A_i\Delta A_i\T\big\}+O(t^2)\\
&=-\frac{2t}n\sum_i\big\langle A_i\T(E_i-A_i\Sigma A_i\T)A_i,\ \Delta\big\rangle+O(t^2) .
\end{aligned}
$$

第三行用到矩陣乘積的跡在循環置換下不變。要使目標函數最小，沿任意方向 $\Delta$ 的一階微分都必須等於 0，因此

$$
\frac1n\sum_iA_i\T A_i\,\Sigma\,A_i\T A_i=\frac1n\sum_iA_i\T E_iA_i .
$$

若 $\widehat\mu=\mu$，取期望值，右邊是 $\frac1n\sum_iA_i\T A_i\Sigma_VA_i\T A_i$，與左邊代入 $\Sigma=\Sigma_V$ 相同。所以只要左邊的線性算子可逆，$\E\widehat\Sigma_V=\Sigma_V$。用同一批資料估的 $\widehat\mu$ 只造成隨 $n$ 消失的偏差。
:::

$$
\mathcal L_n(\Sigma)=\frac1n\sum_iA_i\T A_i\,\Sigma\,A_i\T A_i=\frac1n\sum_iA_i\T\big[(y_i-A_i\widehat\mu)(y_i-A_i\widehat\mu)\T-\sigma^2I\big]A_i .
$$ (eq:normal)

右邊的意思很直接：把殘差反投影回三維，算外積的平均，再扣掉雜訊的貢獻。左邊的 $\mathcal L_n$ 修正每一對位置被看到的次數，角色和重建中的 ramp 濾波相同。注意整個推導沒有假設 $V$ 是常態，也沒有決定任何類別，只用到二階動差。

### 什麼時候估得出來 {#identify}

$\mathcal L_n$ 可逆才有唯一解。Fourier 切片定理把條件說得很清楚。$\Sigma_V$ 在 Fourier 空間的元素是兩個頻率 $\xi_1,\xi_2$ 之間的共變異數，要估它，$\xi_1$ 和 $\xi_2$ 必須**同時**出現在某一張影像裡。一張影像是通過原點的平面，兩個不共線的頻率加上原點剛好決定一個平面。所以每一個可能的切面都要有影像看到，投影方向要涵蓋整個球面（相反的兩個方向是同一個切面，算一個就好） [@anden2018]。

估平均只需要每個 $\xi$ 被某個切面通過，繞一根軸傾斜一圈就夠了。估共變異數的要求高得多。

::: proof 一對頻率被同時看到的密度
切面的法向量 $\nu$ 均勻分布在單位球面。$\xi_1,\xi_2$ 都在切面上等於 $\nu\cdot\xi_1=\nu\cdot\xi_2=0$。考慮映射 $\nu\mapsto(s_1,s_2)=(\nu\cdot\xi_1,\nu\cdot\xi_2)$ 在 $(0,0)$ 的密度。

滿足兩式的 $\nu$ 只有兩個：$\pm\nu_0$，$\nu_0=\xi_1\times\xi_2/\lvert\xi_1\times\xi_2\rvert$。在 $\nu_0$ 附近，球面的切平面正好是 $\xi_1,\xi_2$ 張成的平面。切平面上的小位移 $u$ 使 $(s_1,s_2)$ 改變 $(u\cdot\xi_1,u\cdot\xi_2)$，這個線性映射的行列式絕對值是 $\xi_1,\xi_2$ 所張平行四邊形的面積 $\lvert\xi_1\times\xi_2\rvert$。

球面的均勻密度是 $1/(4\pi)$，兩個點相加，

$$
K(\xi_1,\xi_2)=\frac{2}{4\pi\,\lvert\xi_1\times\xi_2\rvert}=\frac1{2\pi\,\lvert\xi_1\rvert\lvert\xi_2\rvert\sin\theta} .
$$
:::

密度與兩個頻率和原點圍成的三角形面積成反比。頻率越高、夾角越接近 90 度，被同時看到的機會越小。[-@katsevich2015] 把它的倒數稱為 triangular area filter，是 ramp 濾波在共變異數問題上的對應。

{{fig pairs | 頻率落在切面 {{v pairs.tol:.1f}}° 以內算被看到。左：單一頻率，三種角度分布最後都接近看完。中：成對的頻率，只有投影方向均勻時能看完。右：成對密度的模擬與 $1/(2\pi\sin\theta)$。}}

繞單一軸傾斜時，一萬張影像看到 {{v pairs.s1:.0%}} 的單一頻率，卻只看到 {{v pairs.s2:.0%}} 的頻率對，再拍也不會增加。投影方向集中在球面的一小塊區域時，頻率對的覆蓋率是 {{v pairs.c2:.0%}}。所以平均圖看起來沒問題，不代表共變異數估得出來。

這個條件還和維度有關：如果物體是二維、投影是一維，切片是通過原點的直線，任意兩個頻率通常不在同一條直線上，不論拍多少張都估不出完整的共變異數 [@katsevich2015]。三維剛好可以，是因為三個點決定一個平面。

{{run pairs | 單一頻率與成對頻率的覆蓋率}}

### 計算上的困難與解法

密度圖邊長 $L$，$V$ 有 $L^3$ 個元素，$\Sigma_V$ 有 $L^6$ 個。$L=128$ 時是 $4.4\times10^{12}$ 個，單精度約 17 TB [@gilles2025]。$\mathcal L_n$ 是作用在這個矩陣上的算子，直接寫出來會有 $L^{12}$ 個元素。各種方法的差別就在怎麼避開它：

| 做法 | 做了什麼 | 代價或限制 |
|---|---|---|
| Katsevich 等 [@katsevich2015] | 取極限算子 $\mathcal L$，選基底使它稀疏且分塊對角 | 假設投影方向均勻、沒有 CTF 差異 |
| Andén 與 Singer [@anden2018] | $\mathcal L_n$ 是六維卷積，用 FFT 加共軛梯度；特徵值收縮 | $O(nL^4+\sqrt\kappa\,L^6\log L)$，$\kappa$ 是預條件後的條件數，仍須存 $L^6$ |
| RECOVAR [@gilles2025] | 只估 $\Sigma_V$ 的一部分行，由低秩性質還原特徵向量 | 需要低秩假設 |
| PPCA／3DVA | 直接估 $\Sigma_V=WW\T$ 的因子 $W$ | 要迭代，要先給秩 |
| 重抽樣 [@penczek2006boot; @penczek2011] | 重建很多個子集，看重建之間的變異 | 重建次數多，低解析度 |

$\mathcal L_n$ 為什麼是卷積？[[reconstruction]]已經說明 $A_i\T A_i$ 對密度圖是（近似的）卷積，核是 $\kappa_i$。式 [[eq:normal]] 左右各乘一次，元素寫開是

$$
\mathcal L_n(\Sigma)[u,v]=\sum_{u',v'}\Big\{\frac1n\sum_i\kappa_i(u-u')\,\kappa_i(v-v')\Big\}\Sigma[u',v'] ,
$$

大括號只依賴差值 $(u-u',v-v')$，所以是六維的卷積。核只要算一次，之後每輪共軛梯度都不必再讀影像。

### 用 ASPIRE 估一次

ASPIRE 的 `CovarianceEstimator` 就是這個做法。核的大小是 $(2L)^6$，所以只能用很小的密度圖；下面取 $L=8$、1,024 張影像、三種結構、7 種離焦。另一邊把每張影像的 $A_i$ 寫成矩陣，自己用共軛梯度解式 [[eq:normal]]，兩邊用同一組基底。

{{fig aspire_cov | 左：兩個特徵值突出，對應三種結構。中：影像在前兩個特徵向量上的座標。右：兩個程式估出的共變異數逐元素相同。}}

{{out aspire_cov}}

兩個解的元素相關是 {{v aspire_cov.corr:.4f}}，方程式確實相同。前兩個特徵值是 {{v aspire_cov.e1:.2f}} 與 {{v aspire_cov.e2:.2f}}，真值 {{v aspire_cov.t1:.2f}} 與 {{v aspire_cov.t2:.2f}}；第三個應該是 0，估出來卻有 {{v aspire_cov.e3:.2f}}，這是有限張數的雜訊特徵值，和[[dimension_reduction]]看到的一樣。用前兩個座標分三群，正確率 {{v aspire_cov.acc:.1%}}。

{{run aspire_cov | ASPIRE 的共變異數估計與自解的正規方程式}}

RECOVAR 還多處理一件事：各元素的訊雜比差異極大，低頻之間估得準，高頻之間雜訊很大。它把粒子分兩半，各估一次共變異數，用兩份之間的相關決定每個元素該收縮多少，等於把 FSC 正則化推廣到共變異數 [@gilles2025]。

### 為什麼只估一部分行就夠 {#columns}

RECOVAR 能算到高解析度，靠的是低秩矩陣的一個基本性質：秩是 $r$ 的共變異數，知道其中幾行就能還原整個矩陣。數值線性代數稱為 Nyström 方法。

::: proof 由部分行還原低秩矩陣
設 $\Sigma=WW\T$，$W\in\R^{p\times r}$。挑出一組索引 $J$，把 $W$ 對應的列記作 $W_J$，並假設 $W_J$ 的秩是 $r$。從 $\Sigma$ 取出索引屬於 $J$ 的行，得到矩陣 $C$，再從 $C$ 取出索引屬於 $J$ 的列，得到子矩陣 $S$：

$$
C=\Sigma_{:,J}=WW_J\T,\qquad S=\Sigma_{J,J}=W_JW_J\T .
$$

考慮 $CS^{+}C\T=W\,\big[W_J\T(W_JW_J\T)^{+}W_J\big]\,W\T$。中括號是投影到 $W_J$ 列空間的正交投影。$W_J$ 的秩是 $r$，列空間就是整個 $\R^r$，所以中括號等於 $I_r$，

$$
CS^{+}C\T=WW\T=\Sigma .
$$

而且 $C=WW_J\T$ 的行空間等於 $W$ 的行空間，因此主成分所在的子空間，從 $C$ 的左奇異向量就能得到。
:::

一行 $\Sigma_{:,\xi}$ 是「所有頻率與固定頻率 $\xi$ 的共變異數」，大小和一張密度圖相同，估它的工作量也和一次重建相近。估幾百行只要幾百張密度圖的記憶體，不必碰 $L^6$。行要挑在訊雜比高的地方，通常是低頻。

真實的 $\Sigma_V$ 不會剛好低秩，被挑到的行如果對某種變化完全沒有反應，那種變化就會被漏掉。要節省計算量，就得假設選出的行足以反映主要的結構變化。

### 從座標回到結構

得到主成分 $U$ 與特徵值 $\Gamma$ 之後，每張影像的座標由高斯模型的後驗分布給出，形式和後面 PPCA 的 E 步相同，同時附帶一個共變異數 $\Sigma_{z_i}$。接著要把座標變回密度圖，有兩種做法。

第一種是線性組合 $\widehat V(z)=\widehat\mu+Uz$。它把沒有保留的主成分全部當成 0，截斷造成的平均平方誤差等於捨棄的特徵值總和。主成分和每顆粒子的座標也都是估出來的，所以還要加上估計誤差。

第二種是核迴歸：想知道 $z$ 附近的結構，就挑座標靠近 $z$ 的粒子，做一次加權重建，

$$
\widehat V_h(z)=\argmin_V\sum_iK_h(z_i,z)\,\|y_i-A_iV\|^2 .
$$

$K_h$ 是寬度 $h$ 的權重。$h$ 小，用到的粒子少，雜訊大；$h$ 大，混進不同構形，活動的部分變模糊。這是標準的偏差與變異取捨，而且最好的 $h$ 隨頻率與位置改變：核心不動，用全部粒子最好；末端在動，就只能用鄰近的粒子。RECOVAR 對同一個 $z$ 算 50 個不同寬度的重建，再分區、分頻率殼層用交叉驗證挑選後拼回去 [@gilles2025]。

核迴歸的解析度不受主成分個數限制，因為每張密度圖都直接由影像重建，座標只用來決定誰是鄰居。論文的合成資料裡，各狀態中解析度最好的一個，RECOVAR 得到 5.5 Å，cryoDRGN 是 7.3 Å，3DFlex 是 8.9 Å；粒子很少的狀態則是 3DFlex 較好 [@gilles2025]。後者很合理：粒子不夠時，較強的變形假設反而有利。

### 重抽樣為什麼能看出變異

Penczek 等人的做法不必解六維的系統 [@penczek2006boot]。從 $n$ 張影像中做有放回抽樣，共抽 $n$ 張，重建一次，重複 $B$ 次，計算每個體素在 $B$ 個重建之間的變異數。它和 $\Sigma_V$ 的關係可以這樣看。

::: proof 重建的重抽樣變異與結構變異
線性重建寫成 $\widehat V=M^{-1}\frac1n\sum_iA_i\T y_i$，$M=\frac1n\sum_iA_i\T A_i$。第 $b$ 次重抽時，第 $i$ 張被抽中 $m_i$ 次，把重抽後的解對 $m_i-1$ 展開到一階，

$$
\widehat V^{(b)}-\widehat V\approx M^{-1}\frac1n\sum_i(m_i-1)\,A_i\T(y_i-A_i\widehat V) .
$$

$m_i$ 的平均是 1、變異數約 1，不同 $i$ 之間的相關是 $O(1/n)$，略去。條件於資料，

$$
\Cov_*(\widehat V^{(b)})\approx M^{-1}\frac1{n^2}\sum_iA_i\T(y_i-A_i\widehat V)(y_i-A_i\widehat V)\T A_i\,M^{-1} .
$$

對資料取期望值，並用 $\Cov(y_i\mid A_i)=A_i\Sigma_VA_i\T+\sigma^2I$，

$$
n\,\E\,\Cov_*(\widehat V^{(b)})\approx M^{-1}\,\mathcal L_n(\Sigma_V)\,M^{-1}+\sigma^2M^{-1} .
$$
:::

結論有兩點。重抽樣變異乘上 $n$，減掉雜訊項 $\sigma^2M^{-1}$ 之後，得到的是 $M^{-1}\mathcal L_n(\Sigma_V)M^{-1}$，**不是** $\Sigma_V$ 本身：成對頻率的權重 $\mathcal L_n$ 還在裡面。它適合指出哪裡在變；要當成 $\Sigma_V$ 來做定量分析，還得解式 [[eq:normal]]。第二，雜訊項要另外估計，例如用分子外的溶劑區。

## 3DVA：帶投影的 PPCA {#ppca}

[[dimension_reduction]]推過 PPCA 的 EM，並處理了缺資料。三維變異分析（3D variability analysis，3DVA）[@punjani2021] 是同一個模型，只是「缺資料」換成投影與 CTF：

$$
y_i=A_i\Big(\mu+\sum_{j=1}^rz_{ij}w_j\Big)+\varepsilon_i=A_i\mu+A_iWz_i+\varepsilon_i,\qquad z_i\sim N(0,I_r) .
$$ (eq:ppca3d)

$W=[w_1,\dots,w_r]$，每一行是一張三維密度圖。邊際分布是 $y_i\sim N(A_i\mu,\ A_iWW\T A_i\T+\sigma^2I)$，和式 [[eq:covls]] 相同，只是 $\Sigma_V=WW\T$。

::: proof 三維 PPCA 的 E 步與 M 步
令 $r_i=y_i-A_i\mu$、$U_i=A_iW\in\R^{d\times r}$，也就是 $r$ 個主成分在第 $i$ 張影像的姿態與 CTF 下的投影。

**E 步。** 後驗的對數密度是

$$
\begin{aligned}
\log p(z_i\mid y_i)&=-\frac1{2\sigma^2}\|r_i-U_iz_i\|^2-\frac12\|z_i\|^2+\text{常數}\\
&=-\frac1{2\sigma^2}\Big\{z_i\T(U_i\T U_i+\sigma^2I)z_i-2z_i\T U_i\T r_i\Big\}+\text{常數} .
\end{aligned}
$$

配方，令 $G_i=U_i\T U_i+\sigma^2I_r$，

$$
\bar z_i=G_i^{-1}U_i\T r_i,\qquad \Cov(z_i\mid y_i)=\sigma^2G_i^{-1},\qquad
C_i=\E[z_iz_i\T\mid y_i]=\bar z_i\bar z_i\T+\sigma^2G_i^{-1} .
$$

**M 步。** 對 $W$ 最小化期望殘差

$$
\begin{aligned}
Q(W)&=\sum_i\E\|r_i-A_iWz_i\|^2\\
&=\sum_i\Big\{\|r_i\|^2-2r_i\T A_iW\bar z_i+\tr\big(A_i\T A_iWC_iW\T\big)\Big\} .
\end{aligned}
$$

微分用 $\partial_W\,r\T AW\bar z=A\T r\,\bar z\T$ 與 $\partial_W\tr(BWCW\T)=2BWC$（$B,C$ 對稱），令其為 0：

$$
\sum_iA_i\T A_i\,W\,C_i=\sum_iA_i\T r_i\,\bar z_i\T .
$$

寫成第 $j$ 行：$\displaystyle\sum_{l=1}^r\Big(\sum_iC_{i,jl}\,A_i\T A_i\Big)w_l=\sum_i\bar z_{ij}A_i\T r_i$。這是 $r$ 張密度圖耦合在一起的重建問題。
:::

M 步看起來有 $rL^3$ 個未知數。在 Fourier 空間，若把 $A_i\T A_i$ 近似為對角矩陣（每張影像只落在切面經過的格點，乘上 CTF 的平方），不同頻率就完全分開。每個頻率 $\xi$ 只剩一個 $r\times r$ 的系統：

$$
\Big[\sum_ia_i(\xi)\,C_i\Big]\begin{pmatrix}\widehat w_1(\xi)\\ \vdots\\ \widehat w_r(\xi)\end{pmatrix}=\sum_i\bar z_i\,\widehat{(A_i\T r_i)}(\xi),
$$

$a_i(\xi)$ 是第 $i$ 張影像在 $\xi$ 的權重。每輪掃一次資料，記憶體是 $O(r^2L^3)$，和重建 $r^2$ 張密度圖相當，比 $L^6$ 小得多。

```pseudo
# PPCA-3D(y[1..n], A[1..n], r, σ²)
μ ← 一般重建;  W ← r 張小的隨機密度圖
repeat
  for 每張影像 i:
    U ← A_i W                       投影 r 個主成分
    G ← U'U + σ² I
    z_i ← G⁻¹ U'(y_i − A_i μ)
    C_i ← z_i z_i' + σ² G⁻¹         3DVA：省略 σ² 的兩項
    把 C_i 與 z_i ⊗ (y_i − A_i μ) 反投影累加
  對每個三維頻率解 r×r 的系統，得到新的 W
  低通濾波；3DVA 再把 W 正交化
until W 不再改變
return μ, W, z
```

### 3DVA 省略了什麼

3DVA 取 $\sigma^2\to0$ 的極限。此時 $G_i=U_i\T U_i$，$C_i=\bar z_i\bar z_i\T$，兩步都在降低同一個最小平方目標函數的值

$$
\min_{W,\{\alpha_i,z_i\}}\ \frac12\sum_i\big\|y_i'-\alpha_iA_i'(\mu+Wz_i)\big\|^2 ,
$$

$y_i',A_i'$ 已白化，$\alpha_i$ 是每顆粒子的對比，也在迭代中更新 [@punjani2021]。作者的理由是，完整觀測時 PPCA 與 PCA 的主子空間相同，雜訊設成 0 不影響子空間，還能省下後驗共變異數。

Tagare 等人稍早的方法 [@tagare2015] 則保留完整的機率模型，一次求一個主成分，用共軛梯度做 M 步。

下面的例子把兩者放在一起：三維分子有一條臂在擺動 $\pm34$ 度，另有一顆占有率 50％ 的配體，影像 $16\times16$、SNR 為 1、{{v dva.m}} 個平滑基底係數。

{{fig dva | 左邊三行是主成分沿 z 方向的加總，上排是真值，下排由 2,000 張投影估計。右：估計座標對真實轉角，以及配體有無。}}

{{out dva}}

兩種做法的前 3 維子空間和真值的一致程度是 {{v dva.s_full:.2f}} 與 {{v dva.s_dva:.2f}}，差別很小。座標則不同：第一個座標的真實標準差是 {{v dva.sdt:.2f}}，PPCA 給 {{v dva.sd_full:.2f}}，3DVA 給 {{v dva.sd_dva:.2f}}。影像含有雜訊，PPCA 的後驗平均因此會往先驗平均 0 收縮；最小平方沒有先驗，座標的散布裡加進了估計誤差。所以 3DVA 座標的直方圖變寬，**不能**直接讀成構形分布變寬。

::: detail 座標的誤差有多大
給定 $W$，最小平方座標 $\tilde z_i=(U_i\T U_i)^{-1}U_i\T r_i=z_i+(U_i\T U_i)^{-1}U_i\T\varepsilon_i$，所以

$$
\Cov(\tilde z_i\mid z_i)=\sigma^2(U_i\T U_i)^{-1},\qquad
\Var(\tilde z)=\Var(z)+\sigma^2\,\E\big[(U_i\T U_i)^{-1}\big] .
$$

$U_i$ 是主成分的投影，隨方向改變。某個方向上兩個主成分投影後長得很像時，$U_i\T U_i$ 接近奇異，那些粒子的座標特別不準。畫座標散布圖時，值得依投影方向上色檢查一次。
:::

{{run dva | 帶投影的 PPCA 與 3DVA}}

起始值的問題比分類輕。完整觀測的 PPCA 有一個好性質：穩定的局部極大值就是全域極大值 [@tipping1999]，3DVA 的作者據此說明它對起始值不敏感 [@punjani2021]。有投影時並非完整觀測，定理的前提不完全成立，換幾個起點再比較子空間仍有必要。

## 線性子空間裡的真實運動 {#curve}

線性模型常被讀成「每個主成分是一種運動」。這個說法只在位移很小時成立。原因是：原子沿直線移動時，密度圖並不沿直線移動。把一顆球從甲處移到乙處，線性內插給的是甲處變淡、乙處變濃，中間不會有一顆球。

### 小角度：拋物線

設運動由一個參數 $\theta$ 描述，$V(\theta)$ 是把某個區域轉 $\theta$ 角之後的密度，$\theta$ 對 0 對稱分布，變異數 $s^2$。

::: proof 小範圍旋轉在 PCA 座標中的形狀
Taylor 展開到二階，$V(\theta)\approx V_0+\theta V'+\frac{\theta^2}2V''$。平均是 $V_0+\frac{s^2}2V''$，所以中心化後

$$
V(\theta)-\mu\approx\theta\,V'+\tfrac12(\theta^2-s^2)\,V'' .
$$

$\theta$ 對稱，$\E[\theta(\theta^2-s^2)]=0$，兩個係數不相關，

$$
\Sigma_V\approx s^2\,V'V'\T+\tfrac14\Var(\theta^2)\,V''V''\T .
$$

再看 $V'$ 與 $V''$ 是否正交。旋轉不改變 $L^2$ 長度，而 $V'(\theta)$ 就是 $V'(0)$ 轉了 $\theta$，所以 $\|V'(\theta)\|^2$ 是常數，微分得 $2\langle V',V''\rangle=0$。因此 $V'$ 與 $V''$ 就是前兩個主成分的方向，座標是

$$
z_1=\theta\|V'\|,\qquad z_2=\tfrac12(\theta^2-s^2)\|V''\| .
$$

消去 $\theta$，

$$
z_2=\frac{\|V''\|}{2\|V'\|^2}\,z_1^2-\frac{s^2}2\|V''\| .
$$
:::

一個自由度的運動，在前兩個主成分的平面上是一條**拋物線**。$V'$ 是密度沿運動方向的微分，一側正、一側負；$V''$ 是二次微分，中間與兩側異號。前面 3DVA 例子的第一與第三主成分正是這兩張圖，它們描述的是同一個運動。

彎曲有多嚴重？若 $\theta$ 在 $[-a,a]$ 均勻分布，$s^2=a^2/3$、$\Var(\theta^2)=4a^4/45$，

$$
\frac{\lambda_2}{\lambda_1}=\frac{\Var(\theta^2)\|V''\|^2}{4s^2\|V'\|^2}=\frac{a^2}{15}\,\frac{\|V''\|^2}{\|V'\|^2} .
$$

對半徑 $\rho$ 上、寬度 $w$ 的二維高斯球，沿切線方向 $\|V''\|^2/\|V'\|^2\approx3\rho^2/(2w^2)$，所以 $\lambda_2/\lambda_1\approx(\rho a)^2/(10w^2)$。決定線性近似好不好的，是**位移幅度 $\rho a$ 相對於特徵大小 $w$**。解析度越高，$w$ 越小，同樣的運動就越「非線性」。

### 整圈：成對的 Fourier 模態

::: proof 均勻旋轉一圈的主成分
把 $V(\theta)$ 對 $\theta$ 展開成 Fourier 級數，$V(\theta)=\sum_mc_me^{im\theta}$。在極座標中，轉 $\theta$ 等於把方位角 $\varphi$ 換成 $\varphi-\theta$，所以 $c_m(\rho,\varphi)=g_m(\rho)e^{-im\varphi}$，不同 $m$ 的 $c_m$ 彼此正交。

$\theta$ 在圓上均勻分布時 $\E[e^{im\theta}e^{-im'\theta}]=\mathbf 1[m=m']$，因此

$$
\Sigma_V=\sum_{m\ne0}c_mc_m^* ,
$$

這已經是特徵分解：特徵向量 $c_m/\|c_m\|$，特徵值 $\|c_m\|^2$。密度是實數，$c_{-m}=\overline{c_m}$，$\pm m$ 的特徵值相同，可以換成一組實的特徵向量 $a_m\propto\operatorname{Re}c_m$、$b_m\propto\operatorname{Im}c_m$，座標正比於 $\cos m\theta$ 與 $\sin m\theta$。
:::

特徵值隨 $m$ 遞減時，前兩個座標畫出來是一個圓，第三、四個座標繞兩圈，依此類推。

{{fig curve | 一顆球繞中心轉。上排：同一個一維運動在前兩個主成分平面上的樣子。下排：只沿第一主成分走到底，球被拉成一條；要用好幾個主成分才能回到真實構形。}}

{{out curve}}

$\pm6$ 度時第一主成分占 {{v curve.e0:.1%}}，拋物線擬合的 $R^2$ 是 {{v curve.par:.4f}}。上面的公式用 $\rho=14$、$w=3$、$a=0.105$ 算出 $\lambda_2/\lambda_1\approx0.024$，和模擬的 0.025 相符。$\pm45$ 度時第一主成分只剩 {{v curve.e1:.0%}}，8 個主成分才把誤差降到 {{v curve.left8:.2%}}。整圈需要 {{v curve.r2}} 個主成分才到 90％。

讀 3DVA 的結果時，這帶來三個提醒：

- **主成分個數不是運動的自由度。** 即使運動只有一個自由度，也可能需要很多個主成分才能描述。
- **不要把單一主成分的動畫當成運動路徑。** 沿 $z_1$ 走、令其他座標為 0，會離開資料所在的曲線，得到不存在的結構。沿著資料點的曲線走，或對附近的粒子重新重建，才有意義。
- **兩個獨立的運動不一定分在不同的主成分。** PCA 只保證座標不相關。RECOVAR 的模擬就觀察到每個運動橫跨所有主成分 [@gilles2025]。

線性子空間本身並沒有問題：取的維度夠多，彎曲的曲線也能裝進去。RECOVAR 的做法是把 PCA 當成換座標，算 4 到 20 個主成分，再用鄰近粒子做核迴歸重建密度圖，不靠線性組合產生結構 [@gilles2025]。

{{run curve | 旋轉運動的 PCA}}

## 幾個剛體一起動：multi-body {#multibody}

如果知道分子可以分成 $B$ 個內部不變形的塊，就不必用密度的線性組合去湊運動。multi-body refinement [@nakane2018] 直接把每一塊的姿態當成未知數：

$$
y_i=H_i\sum_{b=1}^BP_{\phi_{ib}}V_b+\varepsilon_i ,
$$

$\phi_{ib}$ 是第 $i$ 顆粒子中第 $b$ 塊的旋轉與位移，$V_b$ 是使用者用遮罩切出的塊。

同時搜尋 $B$ 組姿態的格點數是單塊的 $B$ 次方，所以改成一次處理一塊。固定其他塊，

$$
\widetilde y_{ib}=y_i-H_i\sum_{b'\ne b}P_{\widehat\phi_{ib'}}\widehat V_{b'},\qquad
w_{i\phi_b}\propto\exp\Big(-\frac{\|\widetilde y_{ib}-H_iP_{\phi_b}V_b\|^2}{2\sigma^2}\Big)\,p(\phi_b) ,
$$

這就是[[#focus]]的訊號扣除，差別在每輪都用更新過的各塊重做。先驗 $p(\phi_b)$ 是以共識姿態為中心的高斯，寬度由使用者給定；論文的核糖體例子用旋轉 10 度、位移 2 像素。每一塊再用自己的姿態權重重建，各塊輪流更新，直到不再改變。

{{flow multibody | multi-body refinement 的一輪。每次只處理一塊，其他塊先扣掉。}}

得到所有相對姿態之後，運動的分析換到一個小得多的空間：每顆粒子有 $6B$ 個數字，對它們做 PCA。這時直接對旋轉參數做分析。小角度下，這些參數的變化接近線性，所以[[#curve]]提到的彎曲問題大幅減輕。論文的核糖體資料中，前兩個特徵向量解釋約 30％ 的變異，對應小次單元的滾動與頭部的旋轉；大、小次單元的解析度各由 3.2、3.3 Å 進到 3.1、3.2 Å [@nakane2018]。

代價是假設比較強：塊的邊界要自己畫，每塊要大到能單獨對齊，而且塊與塊的交界處沒有正確的模型，那裡的密度不可靠。

## 粒子數與秩的取捨 {#rank}

秩 $r$ 太小，彎曲的運動裝不進去；$r$ 太大，每個方向都要從同一批粒子估，雜訊跟著進來。用前面 3DVA 的資料，改變 $r$ 與 $n$，計算每顆粒子的估計結構 $\mu+W\bar z_i$ 和真結構的差。

{{fig rank_n | 誤差以總變異為單位，等於 1 代表和完全不管異質性、直接用平均結構一樣。}}

150 張時最好的秩是 {{v dva.b150}}，誤差 {{v dva.e150:.2f}}；取到 6 反而變成 {{v dva.w150:.2f}}，比不分析還差。2,000 張時最好的秩是 {{v dva.b2000}}，誤差 {{v dva.e2000:.2f}}，多取幾個的代價也小。真共變異數的前三個特徵值占 {{v dva.ev3:.0%}}，第三個就是運動的二次項，要有足夠的粒子才值得放進來。

這可以用[[dimension_reduction]]的可見門檻理解：訊號變異低於 $\sigma^2\sqrt{d/n}$ 的方向，估出來的主成分和真方向幾乎無關。三維問題的 $d$ 是密度圖的有效參數個數，每張影像又只看到一個切面，所以影像張數相同時，三維問題能可靠估計的秩比二維問題低。真實資料沒有真值，只能用間接的證據：

- 看特徵值有沒有明顯的折點，並扣掉雜訊的貢獻。
- 把粒子分兩半各做一次，比較兩個**子空間**，不要逐一比較主成分。
- 降低解析度上限（增加 $w$、減少 $d$），看主要的運動是否還在。
- 用估出的座標挑出兩端的粒子，各自做一般的重建。差異若是真的，獨立的重建也會看到。

最後一項最有說服力，因為它把線性模型的假設拿掉了。

## 判讀與流程 {#practice}

| 問題 | 先用的工具 | 要檢查的事 |
|---|---|---|
| 混了雜質、壞粒子 | $K$ 稍大的三維分類 | 各類的方向分布與解析度 |
| 有沒有某個次單元或配體 | 訊號扣除加固定姿態的分類 | 占有率在不同起點間是否穩定 |
| 幾塊剛體的相對運動 | multi-body | 每塊夠不夠大、交界處的密度 |
| 不知道有什麼變化 | 3DVA 或 RECOVAR | 座標與離焦、方向、批次的關係 |
| 大範圍的連續運動 | 多取主成分，或用[[heterogeneity_continuous]]的方法 | 沿資料的曲線走，不沿單一主成分 |

常見的順序是：先用共識精修取得姿態，看局部解析度哪裡變差；做一次三維分類去掉壞粒子；再對乾淨的粒子做 3DVA 找出變化的位置；最後對有興趣的區域畫遮罩，做訊號扣除與局部分類。

### 姿態誤差會長出假的主成分 {#pose-error}

所有固定姿態的方法都依賴共識精修。姿態稍有誤差時，即使分子完全不變，線性模型也會找到「變異」，而且形狀可以預測。

::: proof 姿態誤差對應的主成分
設真姿態與估計姿態相差一個小的剛體運動，旋轉向量 $\omega_i$、位移 $s_i$，以分子座標表示。真影像是 $A_iT_i\mu+\varepsilon_i$，$A_i$ 用的是估計姿態，$T_i$ 是把密度圖做這個小運動的算子。對小運動做一階展開，

$$
(T_i\mu)(r)=\mu\big(r-\omega_i\times r-s_i\big)+O(2)\approx\mu(r)-(\omega_i\times r)\cdot\nabla\mu(r)-s_i\cdot\nabla\mu(r) .
$$

用 $(\omega\times r)\cdot\nabla\mu=\omega\cdot(r\times\nabla\mu)$，

$$
T_i\mu-\mu\approx-\sum_{a=1}^3\omega_{ia}\,(r\times\nabla\mu)_a-\sum_{a=1}^3s_{ia}\,\partial_a\mu .
$$

所以 $y_i\approx A_i(\mu+Gu_i)+\varepsilon_i$，$u_i=(\omega_i,s_i)\in\R^6$，$G$ 的 6 行是平均結構的三個旋轉微分與三個平移微分。這正是式 [[eq:ppca3d]] 的形式。
:::

姿態誤差在一階近似下等同於一個秩不超過 6 的線性變異模型，資料本身分不出兩者。沿光軸的位移不影響投影，因此每張影像實際上只有 5 個方向可以出錯。

好在這 6 個假主成分可以事先算出來：它們是平均結構的微分，在整個分子的邊緣同時出現正負相間的條紋，離中心越遠越強。若估出的主成分和它們的張成空間重疊很多，先懷疑姿態。真正的局部運動只會在活動的區域出現條紋，其餘部分接近 0。

處理的方法是重新做局部姿態精修，或在不動的核心上加遮罩對齊，再重跑一次變異分析。主成分若因此消失，就不是構形。

[[lab_em2sdr]]介紹實驗室如何把張量結構的降維放進 EM，由投影直接估計三維構形變化的方向，[[lab_heterogeneity]]整理連續異質性的相關論文。

::: key 這一章的重點
- 影像的變異等於構形、投影方向與雜訊三項相加。直接對影像做 PCA，看到的主要是方向。
- 三維分類是類別與姿態一起積分的混合模型。概似會一路贊成更多類別，起點不同結果就不同，後驗機率高也不代表正確。
- 小區域的分類要先扣掉外部訊號，否則外部密度會被當成類別的證據。
- 三維共變異數可以直接由投影估計，條件是每一對頻率都被同一張影像看過，投影方向涵蓋的要求比重建嚴格。
- 3DVA 是帶投影的 PPCA 取零雜訊極限。子空間估得差不多，座標的散布則包含估計誤差。
- 一個剛體運動在 PCA 空間是彎曲的線，會占用好幾個主成分。主成分不等於運動。
:::

[[heterogeneity_continuous]]改用彎曲的模型描述這條線，並討論潛在座標的密度能不能當成自由能。
