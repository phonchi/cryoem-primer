---
title: 單粒子分析總覽：把整條流程寫成一個反問題
short: 問題總覽
subtitle: 手上有幾十萬張幾乎全是雜訊的投影，每張的方向都不知道，要還原同一個分子的三維結構。這一章把未知、已知和看不出來的東西分清楚，後面各章才知道自己在估什麼。
formula: $y_i=H_iT_{t_i}P_{R_i}V+\varepsilon_i$
card: 觀測模型的每一項、哪些量估不出來、需要多少影像與計算、全流程圖，以及全站共用的模擬器。
---
冷凍電子顯微鏡（cryogenic electron microscopy，cryo-EM，簡稱冷凍電鏡）的單粒子分析（single-particle analysis，SPA）要回答一個問題：同一種分子的許多份複本，各自以未知的方向躺在冰裡，每一份只拍到一張很模糊的投影，怎麼算出它的三維結構？

全站都用同一個式子描述這件事：

$$
y_i=H_iT_{t_i}P_{R_i}V+\varepsilon_i,\qquad i=1,\dots,n .
$$ (eq:model)

$V$ 是想要的三維體積，$y_i$ 是第 $i$ 張觀測影像。中間三個算子依序把體積投影成影像、平移、再經過顯微鏡的調變，最後加上雜訊。給定 $V$ 算出 $y$ 叫正問題（forward problem）；由 $y$ 回推 $V$ 叫反問題（inverse problem）。

這一章先說明式子裡每一項從哪裡來，接著回答四個問題：姿態已知時有多容易、姿態未知時難在哪裡、有哪些量再多資料也估不出來、需要多少影像與計算。最後畫出整條流程，並介紹後面各章共用的模擬器。

## 影像從哪裡來 {#background}

### 樣品：很多份相同的分子，凍在薄冰裡

把純化過的蛋白質溶液滴在有小孔的金屬網上，吸掉多餘液體，只剩一層薄膜，再快速投入液態乙烷。冷得夠快，水分子來不及排成晶格，會形成玻璃態冰（vitreous ice）[@dubochet1988]。常見的液膜厚度是 200–600 Å [@singer2020]，一顆 1 MDa 的複合體直徑約 200 Å，所以冰只比分子厚一點。

這個步驟決定了三件和統計有關的事：

- **每顆粒子（particle）是一個樣本。** 同一張影像裡有幾百顆，彼此方向不同。晶體學靠晶格把上億個分子排整齊，這裡的「排整齊」要靠計算。
- **方向的分布不受控制。** 分子常會貼在氣液界面上，某些方向特別多。模型裡若假設方向均勻，這是第一個會被打破的假設。
- **分子不一定都相同。** 有的少了一個次單元，有的正在改變構形（conformation），還有壞掉的和不是蛋白質的東西。

### 曝光：電子不能多給

電子穿過樣品時，大多數沒有發生作用，少數被彈性散射，帶著結構的訊息；還有一些發生非彈性散射，把能量留在樣品裡，打斷化學鍵。照得越久，影像統計越好，分子也壞得越多。傳統的低劑量影像約用每 Å$^2$ 20 個電子 [@sigworth2016]，現在常用到數十個，分散在一段影片裡。

影片來自直接電子偵測器（direct electron detector，DED）。它讀得夠快，可以把一次曝光拆成數十格。電子束打上去時冰會移動，拆成影片後就能把每格對齊再加起來，這是[[preprocessing]]的第一步。

### 對比：蛋白質和冰差不多

電子感受到的是靜電位能。玻璃態冰的平均內電位約 5 V，蛋白質約 7.5 V [@singer2020]，影像裡看到的是這兩者的差。蛋白質又薄又輕，幾乎不吸收電子，只讓電子波的相位偏一點點。偵測器只記錄強度，量不到相位，所以要刻意讓鏡頭失焦，把相位差換成明暗。失焦的代價是不同尺度的對比忽正忽負，這個調變就是 $H_i$，[[image_formation]]會一步步推導。

::: info 三個層級的影像
**影片**（movie）是偵測器的原始輸出。對齊相加後得到一張**顯微照片**（micrograph），大小從幾千萬到一億像素。從照片上把每顆粒子裁出來，就是**粒子影像** $y_i$，邊長通常是 200–500 個像素。式 [[eq:model]] 描述的是最後這一層。
:::

一個實際的規模：PaaZ 蛋白的研究用了 502 張顯微照片，裁出 118,000 張粒子影像，最後拿 86,400 張算出 2.9 Å 的密度圖 [@singer2020]。有四分之一以上的粒子在途中被捨棄。

## 觀測模型的每一項 {#model}

把式 [[eq:model]] 從右往左讀。

**體積 $V$。** $V:\R^3\to\R$ 是靜電位能的分布，實作時存成 $L\times L\times L$ 的陣列。$L=200$ 就有八百萬個體素。

**投影 $P_{R_i}$。** 先把分子轉到取向 $R_i\in\SO(3)$，再沿光束方向積分：

$$
(P_RV)(x,y)=\int_{-\infty}^{\infty}V\big(R\T(x,y,z)\T\big)\,dz .
$$ (eq:proj)

$R$ 把結構的座標轉成影像的座標。結構上位於 $c$ 的一顆原子，會出現在影像的 $(Rc)_{1,2}$ 位置，因為 $R\T u=c$ 等價於 $u=Rc$。軟體之間 $R$ 與 $R\T$ 的用法不一致，對照表在[[conventions]]。

**平移 $T_{t_i}$。** $(T_tf)(u)=f(u-t)$。裁切粒子時中心抓不準，誤差通常是幾個像素。

**CTF $H_i$。** 對比轉移函數（contrast transfer function，CTF）把每個空間頻率乘上一個介於 $-1$ 與 $1$ 之間的數。同一張顯微照片上的粒子大致共用一組參數，其中最重要的是離焦（defocus）。

**雜訊 $\varepsilon_i$。** 本章先當成 $N(0,\sigma^2I_d)$，$d=L^2$ 是像素數。真實雜訊在低頻比較強，[[likelihood]]會處理。

把三個算子合起來，記作 $A_i=H_iT_{t_i}P_{R_i}$，模型就是 $y_i=A_iV+\varepsilon_i$。$A_i$ 對 $V$ 是線性的，這件事後面會一直用到。

::: proof $A_i$ 是線性算子
取兩個體積 $V,W$ 和實數 $a,b$。投影是積分：

$$
\begin{aligned}
P_R(aV+bW)(x,y)&=\int\big[aV(R\T(x,y,z)\T)+bW(R\T(x,y,z)\T)\big]dz\\
&=a\,(P_RV)(x,y)+b\,(P_RW)(x,y).
\end{aligned}
$$

平移只是換自變數，$T_t(af+bg)(u)=af(u-t)+bg(u-t)$。CTF 在 Fourier 域逐點相乘，$\widehat{Hf}(k)=H(k)\widehat f(k)$，對 $f$ 也是線性。線性算子的合成仍是線性：

$$
A_i(aV+bW)=aA_iV+bA_iW .
$$

但是 $A_i$ 對 $(R_i,t_i)$ 不是線性的。$P_{R}V$ 隨 $R$ 的變化要看 $V$ 長什麼樣子，兩個旋轉矩陣相加也不再是旋轉矩陣。
:::

{{fig forward | 三顆粒子的影像怎麼一步步產生。最後一欄只留低頻，勉強看得出粒子在哪裡，細節已經分不清楚。}}

圖中的粒子從第三欄開始變暗，那是 CTF 在低頻為負的結果，真實的顯微照片也是暗粒子配亮背景。

### 誰已知，誰未知 {#unknowns}

| 量 | 個數 | 狀態 | 在哪裡處理 |
|---|---|---|---|
| $V$，或 $K$ 個 $V_k$ | $L^3$ 或 $KL^3$ | 想估的目標 | [[reconstruction]]、[[refinement]] |
| 取向 $R_i$ | 每張 3 個 | 未知，干擾參數 | [[orientation]]、[[em_inference]] |
| 位移 $t_i$ | 每張 2 個 | 未知，干擾參數 | [[alignment_2d]]、[[em_inference]] |
| 類別或構形 $z_i$ | 每張 1 個以上 | 未知；有時本身就是目標 | [[heterogeneity_discrete]]、[[heterogeneity_continuous]] |
| 離焦、散光 | 每張照片 3 個 | 先估好，之後當成已知，也可再微調 | [[preprocessing]] |
| 電壓、球差、像素大小 | 全部共用 | 儀器給定 | [[image_formation]] |
| 雜訊功率譜 $\sigma^2(k)$ | 每組一條曲線 | 未知，邊做邊更新 | [[likelihood]] |

**干擾參數**（nuisance parameter）是指不關心它的值、但不處理就估不了目標的量。單粒子分析的特徵是干擾參數隨影像張數增加：多一張影像，就多五個未知數。

用數字感受一下。$n=10^5$ 張、$256\times256$ 的影像共有 $6.6\times10^9$ 個觀測值；未知數是 $200^3=8\times10^6$ 個體素加上 $5\times10^5$ 個姿態參數。觀測值看起來多了將近八百倍，問題出在每個觀測值幾乎都是雜訊。

## 雜訊有多大 {#snr}

訊雜比（signal-to-noise ratio，SNR）在本站一律定義成變異數的比：

$$
\mathrm{SNR}=\frac{\Var(\text{乾淨影像的像素值})}{\sigma^2} .
$$

它的大小可以從電子計數直接估出來。一個像素收到的電子數服從 Poisson 分布，平均值等於變異數。

::: proof 由電子劑量推出 SNR
設像素邊長 $a$（Å），劑量 $D_e$（電子/Å$^2$），沒有粒子的地方平均收到 $m=D_ea^2$ 個電子。粒子讓第 $j$ 個像素的期望值改變一個比例 $c_j$，$|c_j|\ll1$：

$$
N_j\sim\mathrm{Poisson}\big(m(1-c_j)\big),\qquad \E N_j=m(1-c_j),\qquad \Var N_j=m(1-c_j)\approx m .
$$

訊號是期望值相對於背景的起伏，$s_j=-mc_j$。單一像素的功率比為

$$
\frac{s_j^2}{\Var N_j}=\frac{m^2c_j^2}{m}=c_j^2\,m=c_j^2D_ea^2 .
$$

對整張影像，令 $\Var_j(c)$ 是 $c_j$ 在像素間的變異數，

$$
\mathrm{SNR}=\frac{m^2\Var_j(c)}{m}=D_ea^2\,\Var_j(c) .
$$

SNR 和劑量成正比，和對比的平方成正比。推導用到計數獨立，以及 $c_j$ 很小、變異數可當成常數。
:::

下圖取像素 3 Å，粒子最濃的地方對比 5%。

{{fig dose | 同一顆粒子在不同劑量下的電子計數。1,000 個電子/Å² 時才看得清楚，但分子早就被打壞了。}}

{{out dose}}

20 個電子/Å$^2$ 時，連最濃的那個像素，訊號功率也只有雜訊的 {{v dose.peak20:.2f}} 倍；把粒子外面的空白算進來，整張影像的 SNR 是 {{v dose.snr20:.4f}}。文獻常說粒子影像的 SNR 可以低到 0.01（$-20$ dB）[@bendory2020]，和這個粗估是同一個數量級。

這個計算也說明比較 SNR 前要先問定義。方框加大一倍，空白變多，$\Var_j(c)$ 就變小，資料沒變、數字卻變了。像素合併成兩倍大時 $a^2$ 變四倍，SNR 跟著上升，因為高頻的雜訊被丟掉了。

{{run dose | Poisson 計數的模擬}}

## 姿態已知時，這是線性問題 {#known}

先假設有人告訴我們每張影像的 $R_i$ 和 $t_i$。$A_i$ 全部已知，常態雜訊下的最大概似估計就是最小平方：

$$
\widehat V=\argmin_V\ \sum_{i=1}^n\|y_i-A_iV\|^2 .
$$

::: proof 正規方程式與估計的共變異數
目標函數對 $V$ 是二次式：

$$
\begin{aligned}
J(V)&=\sum_i\big(y_i\T y_i-2V\T A_i\T y_i+V\T A_i\T A_iV\big),\\
\nabla J(V)&=-2\sum_iA_i\T y_i+2\Big(\sum_iA_i\T A_i\Big)V .
\end{aligned}
$$

令梯度為 0，得到

$$
\underbrace{\Big(\sum_iA_i\T A_i\Big)}_{M}\widehat V=\sum_iA_i\T y_i .
$$

$M$ 可逆時解唯一。把 $y_i=A_iV+\varepsilon_i$ 代入，

$$
\widehat V=V+M^{-1}\sum_iA_i\T\varepsilon_i .
$$

雜訊平均為 0，所以 $\E\widehat V=V$。各張影像的雜訊獨立且 $\Var(\varepsilon_i)=\sigma^2I$，

$$
\Var(\widehat V)=M^{-1}\Big(\sum_iA_i\T\sigma^2A_i\Big)M^{-1}=\sigma^2M^{-1} .
$$

$M$ 是 $n$ 項的和。各張影像的取向與離焦從同一個分布抽出時，$M\approx n\,\E[A\T A]$，所以變異數以 $1/n$ 下降。
:::

$A_i\T$ 是反投影：把影像沿光束方向抹回三維。右邊是「所有影像抹回去相加」，左邊的 $M$ 記錄每個地方被看過幾次。

### 看得少的地方，雜訊會被放大 {#illposed}

$M$ 可逆不代表問題好解。若有某個方向幾乎沒有影像看過，$M$ 在那個方向的特徵值就很小，$\sigma^2M^{-1}$ 很大。這種反問題稱為**病態**（ill-conditioned）。單粒子分析有兩個主要來源：CTF 在某些頻率等於 0，那些頻率在這張影像裡完全沒有訊號；取向分布不均時，三維 Fourier 空間會有一塊區域沒有切片經過。

常用的補救是加進先驗。用一個頻率上的純量問題就能看清楚它做了什麼。

::: proof 加入先驗之後，估計值會往 0 縮
只看一個頻率上的係數 $v$（當成實數，複數的實部與虛部各做一次）。有 $n$ 張影像看到它，$y_i=h_iv+\varepsilon_i$，$\varepsilon_i\sim N(0,\sigma^2)$，$h_i$ 是 CTF 的值。令 $m=\sum_ih_i^2$。最小平方估計是

$$
\widehat v_{\rm LS}=\frac{\sum_ih_iy_i}{m},\qquad \Var(\widehat v_{\rm LS})=\frac{\sum_ih_i^2\sigma^2}{m^2}=\frac{\sigma^2}{m} .
$$

$m\to0$ 時變異數發散。改假設 $v\sim N(0,\tau^2)$，取事後機率的負對數：

$$
-\log p(v\mid y)=\frac1{2\sigma^2}\sum_i(y_i-h_iv)^2+\frac{v^2}{2\tau^2}+\text{常數} .
$$

微分設為 0：

$$
-\frac1{\sigma^2}\sum_ih_i(y_i-h_iv)+\frac v{\tau^2}=0
\ \Rightarrow\
\widehat v=\frac{\sum_ih_iy_i}{m+\sigma^2/\tau^2}=\frac{m}{m+\sigma^2/\tau^2}\,\widehat v_{\rm LS} .
$$

前面的倍率介於 0 與 1。資料多時 $m\gg\sigma^2/\tau^2$，倍率接近 1，先驗沒有影響；資料少時倍率接近 0，估計值退回先驗的平均，不會爆掉。均方誤差可以分成兩部分，令 $\lambda=\sigma^2/\tau^2$：

$$
\E(\widehat v-v)^2=\underbrace{\frac{\lambda^2v^2}{(m+\lambda)^2}}_{\text{偏差平方}}+\underbrace{\frac{m\sigma^2}{(m+\lambda)^2}}_{\text{變異數}} .
$$

對 $v\sim N(0,\tau^2)$ 再取平均，得到 $\sigma^2/(m+\lambda)$，永遠小於最小平方的 $\sigma^2/m$。
:::

這就是訊號處理的 Wiener 濾波，也是 RELION 重建公式的骨架，差別在 $\tau^2$ 與 $\sigma^2$ 都是從資料估出來、隨頻率改變的 [@scheres2012bayes]。估計 $\tau^2$ 若被雜訊騙了，縮得不夠，雜訊就會留在結構裡；[[refinement]]會談怎麼避免。

### 在 Fourier 域重建

換到 Fourier 域，計算會簡單很多。Fourier 切片定理說，投影 $P_RV$ 的二維 Fourier 轉換，等於 $V$ 的三維 Fourier 轉換在一個通過原點的平面上的值（證明見[[image_formation]]）。所以每張影像提供一個平面的資料，重建就是把平面放回三維格點，落在同一格的取平均。下面的動畫逐張加入影像，為了單純，影像沒有位移也沒有 CTF。

{{steps slice-steps | 姿態已知的重建：把一張張投影的頻譜放回三維}}

{{out slices}}

相關係數計算前先扣掉球對稱的部分，免得「中間亮、外面暗」這種任何重建都有的特徵灌水。1,000 張影像、姿態正確時是 {{v slices.c1000:.2f}}；同一批影像配上隨機的姿態，掉到 {{v slices.cw:.2f}}。

{{run slices | 把切片放回三維的重建}}

這個實驗把困難的所在講清楚了：影像本身的訊息夠用，缺的是姿態。同樣的雜訊、同樣的張數，只因為方向給錯，每個切片放進了不該放的位置，相加之後互相抵消，只剩球對稱的平均。

### 和電腦斷層、X 光晶體學比較

醫院的電腦斷層（computed tomography，CT）也是從投影還原三維，差別在每個投影角度都由機器控制，雜訊也小得多。那是「姿態已知」的版本，濾波反投影等工具可以直接借來用。

X 光晶體學的情形相反。分子在晶格裡排得很整齊，方向一致，不需要估姿態；但是偵測器只記錄繞射強度，Fourier 係數的相位全部遺失，難題是找回相位。電子顯微鏡用鏡頭直接成像，相位留在影像裡，代價是要自己找出每顆粒子的方向。

| | 未知的干擾參數 | 量到什麼 | 主要難處 |
|---|---|---|---|
| 電腦斷層 | 幾乎沒有 | 已知角度的投影 | 角度數與劑量 |
| X 光晶體學 | 每個繞射點的相位 | 繞射強度 | 相位問題、長晶體 |
| 單粒子分析 | 每張影像的方向與位移 | 未知角度的投影 | 雜訊大、姿態未知 |

## 姿態未知時，難在哪裡 {#nuisance}

最直接的做法是輪流估計：先用目前的 $V$ 替每張影像找最像的姿態，再用這些姿態重建 $V$。這叫投影匹配（projection matching）。它把 $(R_i,t_i)$ 當成一般參數，和 $V$ 一起最大化概似。

### 一張影像能把角度估多準

::: proof 單張影像的角度誤差下界
設 $V$ 已知，只有一個角度 $\theta$ 未知，$y=x(\theta)+\varepsilon$，$\varepsilon\sim N(0,\sigma^2I)$。對數概似與它的導數是

$$
\begin{aligned}
\ell(\theta)&=-\frac1{2\sigma^2}\|y-x(\theta)\|^2+\text{常數},\\
\ell'(\theta)&=\frac1{\sigma^2}\,\Big\langle\frac{\partial x}{\partial\theta},\,y-x(\theta)\Big\rangle .
\end{aligned}
$$

在真值處 $y-x(\theta)=\varepsilon$，Fisher 訊息量為

$$
I(\theta)=\E[\ell'(\theta)^2]
=\frac1{\sigma^4}\Big(\frac{\partial x}{\partial\theta}\Big)\T\E[\varepsilon\varepsilon\T]\Big(\frac{\partial x}{\partial\theta}\Big)
=\frac1{\sigma^2}\Big\|\frac{\partial x}{\partial\theta}\Big\|^2 .
$$

Cramér–Rao 不等式給出任何無偏估計的下界

$$
\Var(\widehat\theta)\ge\frac{\sigma^2}{\|\partial x/\partial\theta\|^2} .
$$
:::

式子裡沒有 $n$。再收十萬張別的影像，也不會讓這一張的角度估得更準 [@bendory2020]。粒子越大、細節越多，$\|\partial x/\partial\theta\|$ 越大，所以大分子好對，小分子難對。

角度要多準才夠？離中心 $r$ 的地方，角度誤差 $\delta$ 造成 $r\delta$ 的位移。$r=50$ Å、$\delta=1°$（0.0175 弧度）時是 0.87 Å。若每張影像的位移誤差是標準差 $\sigma_t$ 的常態分布，平均之後相當於多了 $B=8\pi^2\sigma_t^2$ 的衰減（推導見[[image_formation]]），0.87 Å 對應約 60 Å$^2$，和影像本身的 $B$ 一樣大。所以姿態差一度，外圍的高頻就會明顯變弱，中心則不受影響。這也是局部解析度常由內往外變差的原因之一。

### 參數跟著資料一起長

一般的最大概似理論假設參數個數固定、資料無限增加。這裡每張影像都帶來新的參數，理論就不適用。Neyman 與 Scott 用一個很短的例子說明後果 [@neyman1948]。

::: proof 干擾參數太多時，最大概似會收斂到錯的地方
每個 $i$ 有兩個獨立觀測 $y_{i1},y_{i2}\sim N(\mu_i,\sigma^2)$，$\mu_i$ 各不相同。想估共同的 $\sigma^2$。固定 $\sigma^2$ 時 $\widehat\mu_i=(y_{i1}+y_{i2})/2$，殘差平方和是

$$
(y_{i1}-\widehat\mu_i)^2+(y_{i2}-\widehat\mu_i)^2=\tfrac12(y_{i1}-y_{i2})^2 .
$$

全部有 $2n$ 個觀測，代回後對 $\sigma^2$ 最大化，

$$
\widehat\sigma^2=\frac1{2n}\sum_{i=1}^n\tfrac12(y_{i1}-y_{i2})^2 .
$$

$y_{i1}-y_{i2}\sim N(0,2\sigma^2)$，所以 $\E(y_{i1}-y_{i2})^2=2\sigma^2$，由大數法則

$$
\widehat\sigma^2\ \to\ \frac12\cdot\frac12\cdot2\sigma^2=\frac{\sigma^2}2 .
$$

$n\to\infty$ 也只估到一半。原因是每個 $\widehat\mu_i$ 都用掉一部分雜訊去貼合資料，而且這個貼合不會隨 $n$ 消失。
:::

單粒子分析有同樣的結構：替每張影像挑「最像」的姿態，等於讓雜訊也參與投票，選出來的姿態會偏向目前的 $V$。做到極端，純雜訊影像對齊到一張參考圖再平均，會長出那張參考圖 [@henderson2013]。

另一條路是不替姿態選一個值，而是把所有可能的姿態依機率加總：

$$
p(y_i\mid V)=\int p(y_i\mid\phi,V)\,p(\phi)\,d\phi,\qquad \phi=(R,t) .
$$ (eq:marg)

干擾參數被積分掉，剩下的參數只有 $V$ 和少數共用的量，個數不再隨 $n$ 增加。這叫邊際概似，[[likelihood]]和[[em_inference]]會完整說明怎麼算、怎麼最大化。RELION 的精修走的是這條路線 [@scheres2012bayes]。

### 兩種做法實際差多少

用一維的例子看。「結構」是 32 個數，每次觀測被循環平移一個未知的量，再加上雜訊，SNR 是 0.2。兩種做法都從真正的結構出發，輪流更新位移與結構，差別只在位移是選一個還是加權。

{{fig pose_avg | 左：選一個最像的，誤差停在固定的水準。右：停下來的地方，尖峰被拉高，平坦處長出起伏。}}

{{out pose_avg}}

影像從 1,000 張加到 100,000 張，「選一個」的誤差從 {{v pose_avg.a3:.2f}} 只降到 {{v pose_avg.a:.2f}}，加權則從 {{v pose_avg.m3:.2f}} 降到 {{v pose_avg.m:.3f}}。位移已知時是 {{v pose_avg.k:.3f}}，加權和它的差距是「不知道姿態」必須付的代價，可以用更多影像補回來；「選一個」的差距補不回來。SNR 提高時，每張影像的位移都選得對，兩種做法就會一致，所以大粒子用投影匹配也能得到好結果。

{{run pose_avg | 選一個位移，或依機率加權}}

## 哪些量估不出來 {#ident}

如果兩組不同的參數給出一模一樣的資料分布，再多資料也分不出來，這叫**不可識別**（non-identifiable）。單粒子分析有好幾個這樣的對稱。先知道它們，才不會去解釋影像無法決定的東西，也才知道怎麼和真值比較。

### 整體旋轉

把體積轉 $Q\in\SO(3)$，定義 $V^Q(r)=V(Q\T r)$。

::: proof $(V^Q,\,RQ\T)$ 與 $(V,\,R)$ 給出相同的投影
直接代入式 [[eq:proj]]：

$$
\begin{aligned}
(P_{RQ\T}V^Q)(x,y)
&=\int V^Q\big((RQ\T)\T(x,y,z)\T\big)\,dz\\
&=\int V^Q\big(QR\T(x,y,z)\T\big)\,dz\\
&=\int V\big(Q\T QR\T(x,y,z)\T\big)\,dz\\
&=\int V\big(R\T(x,y,z)\T\big)\,dz=(P_RV)(x,y).
\end{aligned}
$$

第三行用 $V^Q$ 的定義，第四行用 $Q\T Q=I$。把每張影像的 $R_i$ 都換成 $R_iQ\T$，所有 $A_iV$ 不變，概似也不變。

在邊際概似 [[eq:marg]] 裡還需要先驗的對稱性。若取向的先驗是均勻（Haar）的，$R$ 與 $RQ\T$ 的分布相同，$p(y\mid V^Q)=p(y\mid V)$。若先驗的密度是 $\rho(R)$，則 $V^Q$ 要搭配 $\rho(RQ)$ 才不可分辨，而 $\rho$ 通常也未知。
:::

所以結構只能確定到「差一個整體旋轉」。兩次獨立的重建要先對齊才能相減；拿估計的姿態和真值比較時，也要先找出最好的共同 $Q$。

### 鏡像

沿 $z$ 方向做鏡射 $J=\diag(1,1,-1)$，$\det J=-1$，它不是旋轉。令 $V^J(r)=V(Jr)$，也就是左右手互換的分子。

::: proof $(V^J,\,JRJ)$ 與 $(V,\,R)$ 給出相同的投影
先確認 $\widetilde R=JRJ$ 仍是旋轉：$\widetilde R\T\widetilde R=JR\T JJRJ=JR\T RJ=J^2=I$，$\det\widetilde R=(-1)\cdot1\cdot(-1)=1$。接著

$$
\begin{aligned}
(P_{\widetilde R}V^J)(x,y)
&=\int V^J\big(JR\T J\,(x,y,z)\T\big)\,dz\\
&=\int V\big(J\,JR\T J\,(x,y,z)\T\big)\,dz\\
&=\int V\big(R\T(x,y,-z)\T\big)\,dz\\
&=\int V\big(R\T(x,y,z')\T\big)\,dz'=(P_RV)(x,y).
\end{aligned}
$$

第三行用 $J^2=I$ 與 $J(x,y,z)\T=(x,y,-z)\T$，最後一行換變數 $z'=-z$，積分範圍是整條直線，所以值不變。
:::

{{fig ident | 上排是原結構與四個方向的投影，下排是鏡像結構配上對應的方向。六顆球的空間排列不同，投影完全一樣。}}

{{out ident}}

鏡像結構配上 $JRJ$，影像一模一樣；只鏡射結構而不改方向，影像就對不上。這代表手性（handedness）無法從投影決定。天然蛋白質由 L 型胺基酸組成，α 螺旋是右手螺旋，所以解析度夠高、看得到螺旋時就能判斷；解析度不夠時，可以把樣品傾斜一個已知角度再拍一次 [@rosenthal2003]。推導用到「投影是整條直線的積分」。解析度很高時電子波的曲率不能忽略，這個對稱會被打破，[[image_formation]]會說明。

{{run ident | 旋轉、鏡像與平移的核對}}

### 整體平移與尺度

把結構平移 $a\in\R^3$，$V^a(r)=V(r-a)$。取向 $R_i$ 之下，投影平移 $(R_ia)_{1,2}$，可以被 $t_i$ 完全吸收：$t_i\to t_i-(R_ia)_{1,2}$。所以重建的中心在哪裡是人為約定。軟體通常把質心放在方框中央，並對位移加上以 0 為中心的先驗。

亮度也一樣。若每張影像容許一個未知的倍率 $s_i$，$(V,s_i)$ 與 $(cV,s_i/c)$ 無法區分。密度圖的數值單位因此沒有絕對意義，比較兩張圖要先調整尺度。

### 類別的編號

設資料來自 $K$ 個結構，占比 $\pi_k$：

$$
p(y_i\mid\Theta)=\sum_{k=1}^K\pi_k\,p(y_i\mid V_k),\qquad \Theta=\{(\pi_k,V_k)\}_{k=1}^K .
$$

對任何排列 $\tau$，把 $(\pi_k,V_k)$ 換成 $(\pi_{\tau(k)},V_{\tau(k)})$，加總的項目相同，只是順序不同：

$$
\sum_{k=1}^K\pi_{\tau(k)}\,p(y_i\mid V_{\tau(k)})=\sum_{l=1}^K\pi_l\,p(y_i\mid V_l),\qquad l=\tau(k) .
$$

所以「第 2 類」在兩次執行之間沒有對應關係。每一類的結構又可以各自旋轉、各自鏡射。比較兩次分類結果時，應該看哪些影像被分在一起，不要看編號。

### 潛座標的刻度

結構連續變化時，常寫成 $V_i=D(z_i)$，$z_i\in\R^q$ 是潛座標（latent coordinate），$D$ 是把座標變成體積的函數。取任何可逆函數 $g$，令 $\widetilde z_i=g(z_i)$、$\widetilde D=D\circ g^{-1}$，則

$$
\widetilde D(\widetilde z_i)=D\big(g^{-1}(g(z_i))\big)=D(z_i) .
$$

影像的分布完全相同。假如 $z_i$ 的先驗密度是 $p_z$，而且 $g$ 可微，變換後的密度依變數變換公式是

$$
p_{\widetilde z}(\widetilde z)=p_z\big(g^{-1}(\widetilde z)\big)\,\big|\det\nabla g^{-1}(\widetilde z)\big| .
$$

這個 Jacobian 很重要。有人會把 $-\log p(z)$ 當成自由能，但換一個 $g$，密度的高低就會改變。座標圖上哪裡粒子多、哪裡是谷，會隨參數化而變；沿著路徑看到的體積 $D(z)$ 才不受影響。[[heterogeneity_continuous]]會再回到這一點。

### 整理

| 對稱 | 參數怎麼換 | 如何固定 |
|---|---|---|
| 整體旋轉 $Q$ | $V^Q$，$R_iQ\T$ | 對齊到參考結構，或依對稱軸擺放 |
| 鏡像 $J$ | $V^J$，$JR_iJ$ | α 螺旋的方向、傾斜實驗 |
| 平移 $a$ | $V^a$，$t_i-(R_ia)_{1,2}$ | 質心置中 |
| 倍率 $c$ | $cV$，$s_i/c$ | 正規化 |
| 類別排列 $\tau$ | $(\pi_{\tau(k)},V_{\tau(k)})$ | 比較分群，不比編號 |
| 潛座標 $g$ | $g(z_i)$，$D\circ g^{-1}$ | 看體積，不看座標密度 |

## 需要多少影像 {#samples}

### 對齊之後的平均

姿態已知、看同一個方向的 $n$ 張影像平均後，訊號不變，雜訊變異從 $\sigma^2$ 變成 $\sigma^2/n$，SNR 乘上 $n$。單張 SNR 是 0.01，平均 1,000 張就到 10。這是單粒子分析可行的根本原因。

但不同頻率的處境不同。影像中的細節會因為殘留的移動、輻射損傷、電子束不完全同調而衰減，通常用高斯函數 $e^{-B|k|^2/4}$ 描述振幅，$B$ 的單位是 Å$^2$，稱為 B 因子。品質好的影像約在 60–100 Å$^2$ [@singer2020]。

::: proof 張數與解析度的指數關係
在空間頻率 $|k|=1/d$，訊號振幅衰減為 $e^{-B/(4d^2)}$，功率衰減為 $e^{-B/(2d^2)}$。設沒有衰減時單張影像每個頻率的訊號雜訊功率比是 $\rho_0$，$n$ 張平均後

$$
\mathrm{SSNR}_n(d)=n\,\rho_0\,e^{-B/(2d^2)} .
$$

規定功率比達到門檻 $\tau$ 才算「看得到」，則

$$
n\,\rho_0\,e^{-B/(2d^2)}=\tau
\ \Rightarrow\
\ln n=\frac B2\cdot\frac1{d^2}+\ln\frac\tau{\rho_0} .
$$

$\ln n$ 對 $1/d^2$ 是一條直線，斜率 $B/2$。

三維重建要再考慮切片的疏密。直徑 $D$ 的粒子，頻率相距 $1/D$ 以上的點可視為獨立。一張影像在半徑 $|k|$ 處覆蓋面積 $2\pi|k|\,d|k|$、厚度 $1/D$，球殼體積是 $4\pi|k|^2d|k|$，所以 $n$ 張均勻分布的影像讓球殼上每一點平均被看到

$$
\frac{n\cdot2\pi|k|\cdot(1/D)}{4\pi|k|^2}=\frac{n}{2|k|D}=\frac{nd}{2D}
$$

次。把上面的 $n$ 換成 $nd/(2D)$，得到 $n=\dfrac{2D}{d}\cdot\dfrac\tau{\rho_0}\,e^{B/(2d^2)}$。多了一個溫和的 $1/d$，指數項仍然主導。
:::

這個關係由 Rosenthal 與 Henderson 拿來估計資料的 B 因子 [@rosenthal2003]。下圖用頻譜平坦的測試影像模擬：把 $n$ 張已對齊的影像分成兩半各自平均，算兩個平均在每個頻率的相關，以低於 0.143 的位置當作解析度（這個門檻的來由見[[resolution]]）。

{{fig bfactor | 左：影像越多，兩個半組一致的範圍越往高頻延伸。右：張數取對數後，對 $1/d^2$ 是直線。}}

模擬的斜率是 {{v bfactor.slope:.1f}}，理論值 $B/2$ 是 60。指數裡的 $1/d^2$ 讓最後幾埃非常昂貴。$B=120$ Å$^2$ 時，從 4 Å 進步到 3 Å，影像要多 $e^{60(1/9-1/16)}$ 倍，約 {{v bfactor.r43:.0f}} 倍；從 3 Å 到 2 Å 要 $e^{60(1/4-1/9)}$ 倍，約 {{v bfactor.r32:,.0f}} 倍。把 $B$ 降低一點，比多收幾倍資料更有效，這是影片對齊、劑量加權和改善樣品受重視的原因。

{{run bfactor | 張數、解析度與 B 因子}}

### 連姿態都看不出來時

上面假設姿態已知。SNR 低到單張影像的姿態估不出來時，需要的張數會以更快的速度增加。用最簡單的例子看：只有一個數 $x$，每次觀測被乘上隨機的正負號，$y_i=s_ix+\varepsilon_i$，$s_i=\pm1$ 各半。這個 $s_i$ 扮演姿態的角色，$x$ 只能確定到差一個負號，所以估 $x^2$。

::: proof 正負號未知時，張數要多到 $1/\mathrm{SNR}^2$
記 $\mathrm{SNR}=x^2/\sigma^2$。

**正負號已知。** $\bar y=\frac1n\sum s_iy_i\sim N(x,\sigma^2/n)$。用 $\bar y^2-\sigma^2/n$ 估 $x^2$，當 $n\,\mathrm{SNR}\gg1$ 時主要的變異是 $4x^2\sigma^2/n$，相對變異

$$
\frac{4x^2\sigma^2/n}{x^4}=\frac4{n\,\mathrm{SNR}} .
$$

**正負號未知。** $\E y_i=0$，一階動差沒有任何訊息。二階動差有：$\E y_i^2=x^2+\sigma^2$，所以用 $\frac1n\sum y_i^2-\sigma^2$。因為 $y_i^2=x^2+2s_ix\varepsilon_i+\varepsilon_i^2$，而且 $\Cov(s_i\varepsilon_i,\varepsilon_i^2)=0$，

$$
\Var(y_i^2)=4x^2\sigma^2+2\sigma^4 .
$$

相對變異是

$$
\frac{4x^2\sigma^2+2\sigma^4}{n\,x^4}=\frac1n\Big(\frac4{\mathrm{SNR}}+\frac2{\mathrm{SNR}^2}\Big) .
$$

$\mathrm{SNR}\ll1$ 時第二項主導，要維持固定精度，$n$ 必須和 $1/\mathrm{SNR}^2$ 成正比。
:::

{{out signflip}}

固定 $n=100/\mathrm{SNR}$，正負號已知時相對誤差一直是 {{v signflip.k1:.1f}}；未知時，SNR 降到 0.01 誤差就升到 {{v signflip.u1:.1f}}，估計值已經沒有用。要追回相同精度，資料得有 {{v signflip.m1:.0f}} 倍。

一般的規律是：需要的張數由「第一個能分辨不同訊號的動差」決定，若是第 $q$ 階，張數和 $1/\mathrm{SNR}^q$ 成正比 [@perry2019; @bendory2020]。在沒有 CTF、挑粒子完美的理想化模型下，取向均勻時要到三階動差，$n\propto1/\mathrm{SNR}^3$；取向不均勻的一般情形二階就夠，$n\propto1/\mathrm{SNR}^2$ [@bendory2020]。這些是 SNR 趨近 0 的漸近結果。實際資料常介於兩種情況之間：大略的取向看得出來，精細的角度看不出來。

{{run signflip | 正負號已知與未知的比較}}

## 需要多少計算 {#cost}

### 取向要試幾個

設粒子直徑 $D$，目標解析度 $d$。取向差 $\delta$ 弧度時，粒子最外緣移動 $\delta D/2$。希望它不超過 $d$，角度步距就要取 $\delta\le 2d/D$。

取向空間有三個維度。用 ZYZ Euler 角 $(\alpha,\beta,\gamma)$ 描述，體積元素是 $\sin\beta\,d\alpha\,d\beta\,d\gamma$，總體積

$$
\int_0^{2\pi}\!\!\int_0^\pi\!\!\int_0^{2\pi}\sin\beta\,d\alpha\,d\beta\,d\gamma=2\pi\cdot2\cdot2\pi=8\pi^2 .
$$

每格約占 $\delta^3$，所以

$$
N_{\rm rot}\approx\frac{8\pi^2}{\delta^3}=\pi^2\Big(\frac Dd\Big)^3 .
$$

解析度提高一倍，取向數變八倍。位移是二維，步距取一個像素；像素大小取 $d/2$（Nyquist 條件），搜尋範圍固定時位移數大致和 $1/d^2$ 成正比。每次比對要算過影像的所有 Fourier 係數，約 $\pi(L/2)^2$ 個，也和 $1/d^2$ 成正比。全部乘起來：

$$
n\times\underbrace{d^{-3}}_{\text{取向}}\times\underbrace{d^{-2}}_{\text{位移}}\times\underbrace{d^{-2}}_{\text{係數}}\ \propto\ n\,d^{-7} .
$$

{{out cost}}

表中 $n=10^5$、$D=200$ Å、位移範圍 $\pm10$ Å。假設每秒能做 $10^{12}$ 次乘法，20 Å 時掃一輪要 {{v cost.tera20:.0f}} 秒，3 Å 時要 {{v cost.day3:.0f}} 天，而且精修要重複很多輪。這張表說明了省計算的方向：

- **由粗到細**：先用低解析度和大步距，排除絕大多數取向，再只在附近加密。
- **分支定界**（branch and bound）：證明某一區的取向不可能是最佳解，整區跳過 [@punjani2017]。
- **共用計算**：同一個觀看方向的平面內旋轉可以用 FFT 一次算完。這樣一輪比對的成本約 $O(nL^4\log L)$，還沒算位移 [@singer2020]，見[[alignment_2d]]。
- **攤提推論**（amortized inference）：訓練一個網路直接從影像預測姿態，見[[orientation]]。
- **降維**：先把影像壓到幾十維再比較，見[[dimension_reduction]]。

{{run cost | 姿態網格與計算量估算}}

### 記憶體與讀寫

$10^5$ 張 $256\times256$ 的單精度影像是 26 GB，原始影片則可達數 TB [@bendory2020]。所以演算法的實際限制常在讀寫：能不能一批一批讀、需要掃過資料幾次、能不能平行。各章討論複雜度時，除了乘法次數，也會說明要掃幾次資料。

## 整條流程 {#pipeline}

沒有人直接對式 [[eq:model]] 求解。實際流程把它拆成一串較小的估計問題，每一步的輸出當成下一步的已知量。

{{fig flow | 單粒子分析的主要步驟。藍色在整張顯微照片上進行，其餘在粒子影像與體積上進行。}}

| 步驟 | 輸入 → 輸出 | 估的是什麼 | 這一步出錯，後面會怎樣 |
|---|---|---|---|
| 動作校正 | 影片 → 顯微照片 | 每格的位移場 | 高頻變糊，等於 $B$ 變大 |
| CTF 估計 | 照片的功率譜 → 離焦、散光 | $H_i$ 的參數 | 高頻的正負號弄反，影像互相抵消 |
| 挑粒子 | 照片 → 座標、粒子影像 | 粒子的位置 | 混入冰塊與碎片，或漏掉少見的方向 |
| 二維分類 | 粒子影像 → 類平均、篩選 | 類別與平面內姿態 | 好粒子被當成壞粒子丟掉 |
| 初始模型 | 粒子影像 → 低解析 $V$ | 大致的取向 | 精修卡在錯誤的局部解 |
| 三維分類 | 粒子影像、$V$ → 多個 $V_k$ | $z_i$ | 不同構形被平均成模糊的一團 |
| 精修 | 粒子影像、初始 $V$ → 高解析 $V$ | $V$ 與姿態，交替更新 | 過度配適，雜訊看起來像細節 |
| 驗證與後處理 | 兩個半組的 $V$ → 解析度、銳化圖 | 各頻率的可信度 | 把雜訊銳化成假的側鏈 |
| 建模 | 銳化圖、序列 → 原子座標 | 原子的位置 | 結論建立在不可靠的密度上 |

有兩點值得先知道。

**前一步的不確定性多半沒有往後傳。** CTF 估好之後，後面的步驟通常把它當成真值。最後報告的解析度，因此沒有完整反映前面每一步的估計誤差。

**流程會繞圈。** 有了好的 $V$，可以回頭改善前面的步驟：用 $V$ 的投影重新估每顆粒子的離焦與移動、重新挑粒子、重新分類。每繞一次，資料都被 $V$ 看過一次，所以驗證要在精修一開始就把資料分成兩半，全程不混用（見[[resolution]]）。

### 每一步的資料縮了多少

用整數估一次。假設 5,000 段影片，每段 40 格，每格 $4{,}096\times4{,}096$ 像素：

- 影片：$5{,}000\times40\times1.7\times10^7\approx3.4\times10^{12}$ 個像素，每像素一個位元組就是 3.4 TB。
- 顯微照片：40 格合成 1 張，剩 $8.4\times10^{10}$ 個像素，單精度約 340 GB。
- 粒子影像：每張照片 200 顆，共 $10^6$ 顆，裁成 $256\times256$，約 260 GB。
- 二維分類挑掉一半以上，並把影像縮成 $64\times64$ 先做初步分析，不到 10 GB。
- 最後的結果：一個 $256^3$ 的體積，67 MB。

從頭到尾縮了約五萬倍。前半段的瓶頸是讀寫，適合逐張平行；後半段的瓶頸是姿態搜尋，適合 GPU。分析時常先用縮小的影像把分類與初始模型做完，最後才回到原始像素做精修，因為前面看到，計算量對解析度是七次方。

### 常見的失敗，在模型裡是什麼

| 看到的現象 | 模型裡哪裡出了問題 |
|---|---|
| 類平均很清楚，但和起始模板一模一樣 | 對齊時雜訊跟著模板走，姿態的偏差累積進 $V$ |
| 體積在某個方向被拉長 | 取向分布缺了一塊，$M$ 在那些頻率上接近 0 |
| 解析度數字很好，圖上看不到對應的細節 | 兩個半組不獨立，或遮罩讓雜訊看起來一致 |
| 局部特別模糊 | 那一段在動，$V$ 應該隨影像改變，卻只用了一個 |
| 螺旋的旋向相反 | 收斂到鏡像解，手性要翻過來 |
| 影像加倍，解析度不動 | 受限的可能是 $B$、像素大小或異質性，與張數無關 |

這張表的用處是反過來查：看到現象，先問式 [[eq:model]] 的哪個假設不成立，再決定要收資料、改模型，還是換演算法。

### 有哪些軟體

沒有哪個套件的演算法完全相同，但介面上的步驟大致對應上面的流程表。

| 套件 | 核心做法 | 取得方式 |
|---|---|---|
| RELION | 把姿態積分掉的 EM，配上隨頻率估計的先驗 [@scheres2012bayes; @scheres2012relion] | 開放原始碼 |
| cryoSPARC | 隨機梯度下降做初始模型，分支定界加速姿態搜尋 [@punjani2017] | 商業軟體，學術可申請免費授權 |
| cisTEM | 最大概似分類與加權的精修 [@grant2018] | 開放原始碼 |
| EMAN2 | 投影匹配、多變量統計與神經網路工具 | 開放原始碼 |
| Xmipp | 影像處理工具集，常經由 Scipion 平台串接 | 開放原始碼 |
| ASPIRE | 旋轉不變表示、共同線、共變異數估計等演算法的研究平台 | 開放原始碼 |

本站的程式先用短的 numpy 版本把演算法寫清楚，再用 ASPIRE、RELION 或 EMAN2 跑同一筆資料對照。Xmipp 只介紹做法，沒有實際執行。

### 精修迴圈長什麼樣子

精修的骨架可以寫成下面的迴圈，後面一半的章節都在說明其中某一行怎麼做得更好或更快。

```pseudo
# 精修(影像 y, 初始體積 V)
split images into two halves     // 兩半全程分開，第 13 章
repeat
  for each half h:
    for each image i in half h:
      for each candidate pose phi:
        r = y_i - A(phi) V_h      // 預測影像與殘差，第 2 章
        w[i, phi] = exp(-|r|^2 / (2 sigma^2)) * prior(phi)      // 第 3、6 章
      normalize w[i, :]
    V_h = weighted reconstruction from all (y_i, phi, w)      // 第 10 章
  compare V_1 and V_2 in each frequency shell      // 第 13 章
  update sigma^2(k) and the regularization of V      // 第 12 章
until poses and resolution stop changing
return V_1, V_2
```

## 共用的假體與模擬器 {#simulator}

演算法對不對，要有真值才驗得出來。真實資料沒有真值，所以全站的例子大多用同一個小型模擬器 `_spa.py`。它的假體（phantom）是六顆三維高斯球：

$$
V(r)=\sum_{j=1}^6a_j\exp\Big(-\frac{\|r-c_j\|^2}{2w_j^2}\Big) .
$$

選高斯球是因為投影有公式，不必內插，也就沒有數值誤差混進來。

::: proof 高斯球的投影
旋轉只移動球心：$V(R\T u)$ 的指數是 $\|R\T u-c_j\|^2=\|u-Rc_j\|^2$，因為 $R$ 保持長度。令 $q_j=Rc_j$，$u=(x,y,z)$，

$$
\begin{aligned}
(P_RV)(x,y)&=\sum_ja_j\int\exp\Big(-\frac{(x-q_{j1})^2+(y-q_{j2})^2+(z-q_{j3})^2}{2w_j^2}\Big)dz\\
&=\sum_ja_j\exp\Big(-\frac{(x-q_{j1})^2+(y-q_{j2})^2}{2w_j^2}\Big)\int e^{-s^2/(2w_j^2)}\,ds\\
&=\sum_ja_j\sqrt{2\pi}\,w_j\exp\Big(-\frac{(x-q_{j1})^2+(y-q_{j2})^2}{2w_j^2}\Big).
\end{aligned}
$$

球心轉過去、丟掉 $z$ 座標、畫一個二維高斯，就是投影。位移只要加在球心上。
:::

六顆球的位置刻意不對稱，也不共面，所以鏡像和原結構無法靠旋轉重合。

| 函數 | 做什麼 |
|---|---|
| `random_rotations(n, rng)` | 在 $\SO(3)$ 上均勻抽 $n$ 個旋轉：四個標準常態數正規化成單位四元數 |
| `project(R, L, shifts, centers)` | 解析投影，含位移；`centers` 可以每張不同，用來模擬構形變化 |
| `volume(L)` | 產生體素陣列 $V[z,y,x]$ |
| `ctf(L, defocus, pixel)` | 二維 CTF，頻率排列和 `np.fft.fft2` 相同，欠焦為正 |
| `apply_ctf(img, H)` | 在 Fourier 域相乘 |
| `add_noise(img, snr, rng)` | 依 SNR 加白雜訊，並回傳 $\sigma$ |

::: detail 為什麼正規化的常態向量給出均勻的旋轉
$q\sim N(0,I_4)$ 的密度只和 $\|q\|$ 有關，所以 $q/\|q\|$ 在四維單位球面上均勻。把 $q$ 左乘任一單位四元數 $p$，對 $\R^4$ 來說是一個正交變換，分布不變。對應到旋轉，就是 $R$ 與 $R_pR$ 同分布，這正是 $\SO(3)$ 上均勻（Haar）分布的定義。若改成三個 Euler 角各自均勻抽樣，兩極附近的方向會太多，因為體積元素裡有 $\sin\beta$。
:::

產生一批完整資料只要十幾行：

{{code forward}}

{{out forward}}

這批資料帶著全部真值：取向、位移、離焦、乾淨影像。藏起其中幾項，就對應到某一章的問題。

| 要測試的方法 | 給演算法什麼 | 藏起來什麼 |
|---|---|---|
| 去雜訊、降維 | $y$、$H$ | 乾淨影像 |
| 二維分類 | 只取幾個方向、各轉不同角度的 $y$ | 方向的編號與平面內角度 |
| 重建 | $y$、$H$、$R$、$t$ | $V$ |
| 取向估計 | $y$、$H$、$V$ | $R$、$t$ |
| 初始模型、精修 | $y$、$H$ | $V$、$R$、$t$ |
| 異質性 | 每張用不同 `centers` 的 $y$ | 每張的構形 |

### 和公開套件對照 {#aspire}

自己寫的模擬器可能錯得很一致，所以拿公開套件核對。[ASPIRE](https://github.com/ComputationalCryoEM/ASPIRE-Python) 是開放原始碼的 Python 套件，`Simulation` 類別可以從體素陣列產生同樣的資料。這裡用 0.14.3 版。

{{code aspire_sim}}

{{fig aspire_sim | 同樣的結構、姿態、位移與離焦。上排由 ASPIRE 產生，下排是共用模擬器。}}

{{out aspire_sim}}

兩邊的算法不同：ASPIRE 從體素陣列用非均勻 FFT 取切片，這裡用解析公式。乾淨影像的相對誤差只有十萬分之幾，代表兩套程式描述的是同一個模型。對起來之前要先處理三個約定：

1. ASPIRE 的旋轉矩陣是本站 $R$ 的轉置。用錯的話，影像仍然像一顆合理的粒子，只是方向全錯，和正確影像的相關剩 {{v aspire_sim.wrong:.2f}}。
2. ASPIRE 的 `offsets` 是把粒子**移回**中心的量，和 $t_i$ 差一個負號。
3. ASPIRE 的投影多除以 $L$。

SNR 的定義也不同。ASPIRE 的 `from_snr` 用影像內切圓裡的平均平方當訊號功率，本站用整張影像的變異數。設定同樣是 0.1，依本站的定義量出來是 {{v aspire_sim.snr:.3f}}。比較不同論文的 SNR 時，這種差異很常見。

ASPIRE 適合需要真實密度圖、有色雜訊或大量影像的實驗；共用模擬器適合看清楚每一步。更接近真實資料的模擬見[[synthetic_data]]。

## 各章在講什麼，可以怎麼讀 {#routes}

| 章 | 從式 [[eq:model]] 看，在處理什麼 |
|---|---|
| [[image_formation]] 成像模型 | $P_R$、$T_t$、$H$、$\varepsilon$ 從哪裡來，怎麼算 |
| [[likelihood]] 概似 | 給定參數，資料出現的機率；雜訊有色時怎麼辦 |
| [[preprocessing]] 前處理 | 從影片得到可用的影像與 $H_i$ |
| [[particle_picking]] 挑粒子 | 找出 $y_i$ 在照片上的位置 |
| [[em_inference]] EM 與 MAP | 把姿態積分掉，再最大化 |
| [[alignment_2d]] 二維對齊 | 只估平面內的角度與位移 |
| [[dimension_reduction]] 降維 | 影像住在低維空間，先擋掉雜訊 |
| [[classification_2d]] 二維分類 | 把方向相同的影像找出來 |
| [[reconstruction]] 重建 | 姿態已知，解線性問題 |
| [[orientation]] 取向與初始模型 | 沒有 $V$，怎麼開始 |
| [[refinement]] 精修 | 交替更新姿態與 $V$，避免過度配適 |
| [[resolution]] 解析度 | 每個頻率可信到什麼程度 |
| [[heterogeneity_discrete]]、[[heterogeneity_continuous]] | $V$ 隨影像改變：有限種，或連續變化 |
| [[model_building]] 建模 | 從 $V$ 到原子 |
| [[synthetic_data]] 合成資料 | 產生更真實、帶真值的資料 |

依目的可以選三條路線。

**先看懂流程。** 讀這一章，再讀[[image_formation]]、[[preprocessing]]、[[classification_2d]]、[[reconstruction]]、[[resolution]]。推導可以先不展開，把每一步的輸入、輸出和失敗的樣子弄清楚。讀完能看懂論文方法段的流程圖。

**專攻分類與降維。** [[image_formation]]的投影與 CTF 部分 → [[likelihood]] → [[em_inference]] → [[alignment_2d]] → [[dimension_reduction]] → [[classification_2d]]，接著看「我們的研究」裡的[[lab_mpca|MPCA]]、[[lab_2sdr|2SDR]] 與 [[lab_gamma_sup|γ-SUP]]。這條路線的問題都在二維，小電腦就能跑，統計背景的讀者最容易上手。

**專攻異質性與重建。** [[image_formation]]全章 → [[likelihood]] → [[em_inference]] → [[reconstruction]] → [[orientation]] → [[refinement]] → [[resolution]] → [[heterogeneity_discrete]] → [[heterogeneity_continuous]]。這條路線最長，三維 Fourier 空間的幾何要先熟悉，切片定理是關鍵。

統計或線性代數的工具不熟，隨時回[[prereq_stats]]查；遇到不認得的詞，看[[glossary]]；要把資料在軟體之間搬動，看[[conventions]]。

::: key 這一章的重點
- 單粒子分析是一個反問題：$y_i=H_iT_{t_i}P_{R_i}V+\varepsilon_i$。姿態已知時對 $V$ 是線性的，最小平方就能解；困難來自每張影像都多五個未知的姿態參數。
- 雜訊大是電子劑量受限的直接結果。SNR 約等於劑量乘上像素面積、再乘上對比的變異數，常在 0.01 上下。
- 一張影像的姿態誤差有下界，和影像總數無關。替每張影像選一個最佳姿態會帶來偏差，把姿態積分掉可以避免參數隨資料增加。
- 整體旋轉、鏡像、平移、尺度、類別編號與潛座標的刻度都無法從影像決定。比較結果前要先固定它們。
- 姿態已知時，張數的對數和 $1/d^2$ 成線性關係，斜率 $B/2$；姿態看不出來時，需要的張數以 $1/\mathrm{SNR}^2$ 或更快的速度增加。
- 直接搜尋所有姿態的成本約和 $d^{-7}$ 成正比，後面許多演算法都在設法繞過它。
:::

下一章把 $A_i$ 打開，從電子波開始推導投影、CTF 與雜訊，並說明怎麼在電腦上算。
