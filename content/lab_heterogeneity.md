---
title: 連續異質性：高斯混合、圖拉普拉斯與傾斜影像系列
short: 連續異質性
subtitle: 三本碩士論文從三個方向處理會連續變形的分子：用高斯混合描述結構，用流形學習整理構形，再到低溫電子斷層掃描做定量比較。
formula: $V_i=\sum_{l<r}\alpha_l\,\varphi_l(i),\qquad \alpha=\argmin\sum_i\|y_i-A_iV_i\|^2$
card: 高斯與 q-高斯的投影、spectral volumes 的最小平方、密度權重的極限算子、傾斜影像系列的精度相加，以及 purity 與 F1 量的是什麼。
---
分子若會連續變形，每張影像背後都是一個不同的密度圖 $V_i$。未知數的個數和影像一樣多，不加假設就解不出來。常用的假設是：所有 $V_i$ 都由少數幾個潛在變數決定。

[[heterogeneity_discrete]]與[[heterogeneity_continuous]]介紹主要的模型與軟體。這一頁跟著三本碩士論文，看三個具體的問題：

- **蔡羽涵** [-@tsai2023gmm] 用自編碼器加三維高斯混合，找出分群效果最好的超參數組合。
- **黃聖勛** [-@huang2024manifold] 沿用 Laplacian spectral volumes 的兩階段流程，把第一階段的主成分分析（principal component analysis，PCA）換成機率主成分分析（probabilistic PCA，PPCA），並依密度重新定義圖的權重。
- **林暐庭** [-@lin2024et] 把問題搬到低溫電子斷層掃描（cryo-electron tomography，cryo-ET），比較 tomoDRGN 與 cryoDRGN-ET。

論文的內容依公開摘要與目次整理，方法的推導來自原始文獻。頁中的模擬都是**教學示範**，用自己產生的小資料，和論文的實驗無關。

::: win 核心優勢
三個方向都有具體的收穫：調整後的自編碼器搭配三維 q-高斯，分群表現最好；PPCA 不必建共變異數，頻率 0.2 處的 FSC 相關係數提升 0.04，時間與記憶體都減少；再加上密度權重，得到所有估計方法中最好的結果。
:::

## 共同的模型 {#model}

第 $i$ 張影像是

$$
y_i=A_iV(z_i)+\varepsilon_i,\qquad A_i=H_iT_{t_i}P_{R_i},\quad \varepsilon_i\sim N(0,\sigma^2I),
$$ (eq:model)

$z_i\in\R^q$ 是潛在變數，$V(\cdot)$ 把潛在變數變成密度圖。姿態先由同質重建估好，這裡當成已知。三本論文的差別在於怎麼寫 $V(\cdot)$，以及怎麼由影像得到 $z_i$：

| | $V(z)$ 的形式 | $z_i$ 怎麼來 |
|---|---|---|
| 高斯混合 | 高斯的位置、振幅、寬度是 $z$ 的神經網路函數 | 編碼器一次算出 |
| spectral volumes | 圖拉普拉斯特徵向量的線性組合 | 先求低維座標，再建圖 |
| tomoDRGN、cryoDRGN-ET | 座標神經網路 | 編碼器合併同一粒子的多張傾斜影像 |

## 用高斯混合寫密度圖 {#gmm}

[-@chen2021] 把密度圖寫成 $N$ 顆高斯的和，

$$
V(r)=\sum_{j=1}^Na_j\exp\Big(-\frac{\|r-c_j\|^2}{2w_j^2}\Big),
$$ (eq:gmm)

每顆有 5 個參數：三個座標、振幅、寬度。解碼器把 $z$ 映到這 $5N$ 個數字，編碼器把影像映到 $z$，損失函數是投影和影像的 Fourier 環相關（Fourier ring correlation，FRC）。編碼器的輸入不是影像本身，而是這個損失對中性結構（neutral structure，所有粒子共用的參考結構）高斯參數的梯度。梯度算在結構的座標系裡，所以不受粒子的旋轉與位移影響。

和體素相比，這種寫法有兩個好處。結構移動時只要改座標，不必讓一整片體素此消彼長；投影有閉式，不需要內插。

::: proof 高斯的投影仍是高斯
投影方向是 $R$，影像座標為 $u=(u_1,u_2)$，投影是沿旋轉後的第三軸積分：

$$
(P_RV)(u)=\int V\big(R\T(u_1,u_2,s)\T\big)\,ds .
$$

$R$ 是正交矩陣，$\|R\T(u,s)-c_j\|=\|(u,s)-Rc_j\|$。令 $p_j=(Rc_j)_{1:2}$、$h_j=(Rc_j)_3$，

$$
\begin{aligned}
\int\exp\Big(-\frac{\|u-p_j\|^2+(s-h_j)^2}{2w_j^2}\Big)ds
&=\exp\Big(-\frac{\|u-p_j\|^2}{2w_j^2}\Big)\int\exp\Big(-\frac{(s-h_j)^2}{2w_j^2}\Big)ds\\
&=\sqrt{2\pi}\,w_j\exp\Big(-\frac{\|u-p_j\|^2}{2w_j^2}\Big).
\end{aligned}
$$

這就是常態分布的邊際化：指數裡的平方和可以拆成兩個因子，深度 $h_j$ 被積掉。
:::

令 $g_j(u)=\sqrt{2\pi}\,w_ja_j\exp(-\|u-p_j\|^2/2w_j^2)$，影像是 $\sum_jg_j$。對參數的導數都是 $g_j$ 乘上簡單的多項式：

$$
\begin{aligned}
\frac{\partial g_j}{\partial a_j}&=\frac{g_j}{a_j},\qquad
\frac{\partial g_j}{\partial w_j}=g_j\Big(\frac1{w_j}+\frac{\|u-p_j\|^2}{w_j^3}\Big),\\
\frac{\partial g_j}{\partial c_j}&=R_{1:2}\T\,\frac{u-p_j}{w_j^2}\,g_j ,
\end{aligned}
$$ (eq:grad)

$R_{1:2}$ 是 $R$ 的前兩列。最後一式說明兩件事。單張影像對 $c_j$ 的梯度永遠落在影像平面內，深度方向的資訊要靠其他投影方向的影像來補。梯度大小正比於 $\frac{\|u-p_j\|}{w_j}g_j$，在距離 $w_j$ 處最大，更遠就指數衰減。高斯離目標超過幾個 $w_j$，幾乎不會被拉過去，所以寬度與初始位置都影響訓練。

{{steps gmm-steps | 由投影學出運動方向與潛在變數}}

動畫用最簡單的線性解碼器 $c_j(z)=c_{j0}+zd_j$，400 張 SNR 為 0.1 的投影，兩顆高斯繞著鉸鏈轉動。資料本身沒有標明是誰在動。12 輪之後，潛在變數與真實轉角的相關是 {{v gmm_fit.corr:.2f}}，學到的方向與真實方向夾角的餘弦是 {{v gmm_fit.cos:.2f}}。$z$ 與所有 $d_j$ 同時變號不改變影像，所以圖中先對齊了正負號。

實際的程式用編碼器取代逐張更新：$z_i=\mathrm{Enc}(\cdot)$ 一次前向計算就得到。代價是所有影像共用同一組編碼器權重，$z_i$ 不再是每張影像各自的最佳解。

### 換成 q-高斯 {#qgauss}

[-@tsai2023gmm] 後期的實驗把高斯換成 q-高斯。令

$$
e_q(u)=\big[1+(1-q)u\big]_+^{1/(1-q)},\qquad G_q(r)=e_q\big(-\beta\|r-c\|^2\big),
$$ (eq:qg)

$q\to1$ 時 $e_q(u)\to e^u$。它來自 Tsallis 的廣義熵 [@tsallis1988]，在[[lab_gamma_sup]]也會遇到。論文採用哪一種參數化，摘要沒有說明，這裡用最常見的寫法。

- $q<1$：$\|r-c\|^2\ge\frac1{(1-q)\beta}$ 時恰為零，稱為緊支撐。
- $q>1$：遠處像 $\|r-c\|^{-2/(q-1)}$，尾巴比高斯重。

::: proof q-高斯投影後仍是 q-高斯，但 q 變了
先看 $q<1$，令 $p=1/(1-q)$、$b=\beta/p$，$G_q=(1-b\|r\|^2)_+^p$（取 $c=0$）。固定 $\rho=\|u\|$，令 $A=1-b\rho^2>0$，沿深度積分並代換 $s=\sqrt{A/b}\,t$：

$$
\begin{aligned}
\int(A-bs^2)_+^p\,ds
&=\sqrt{\frac Ab}\int_{-1}^1(A-At^2)^p\,dt\\
&=b^{-1/2}\,B\big(\tfrac12,p+1\big)\,A^{p+1/2} .
\end{aligned}
$$

$B$ 是 Beta 函數。結果是 $(1-b\rho^2)^{p+1/2}$，仍是 q-高斯，指數由 $p$ 變成 $p+\frac12$。

$q>1$ 時令 $s_0=1/(q-1)$，$G_q=(1+b\|r\|^2)^{-s_0}$，同樣的代換給出 $A^{-s_0+1/2}$，條件是 $s_0>\frac12$，即 $q<3$，否則積分發散。兩種情形合寫成

$$
\frac1{1-q'}=\frac1{1-q}+\frac12 .
$$ (eq:qproj)

:::

只有 $q=1$ 時 $q'=q$。例如三維的 $q=0.9$ 投影後是 $q'={{v qgauss.q9:.3f}}$，$q=1.5$ 變成 $q'={{v qgauss.q15:.2f}}$。因此，直接在二維影像上畫同一個 $q$ 的 q-高斯，等於假設了另一種三維剖面；要維持投影模型一致，就得用式 [[eq:qproj]]。

{{fig qgauss | 左：三維剖面，$\beta=1/2$。中：影像對中心位置的梯度大小隨距離的變化。右：投影之後的剖面，除以中心值。}}

中圖是選擇 $q$ 的關鍵。因為 $e_q'(u)=e_q(u)^q$，$q<1$ 的梯度在支撐外恰為零：計算可以只做局部，但離得太遠的高斯完全收不到訊號。$q>1$ 的梯度傳得遠，代價是每顆高斯都會影響整張影像。

{{run qgauss | 閉式與數值積分的核對}}

## 兩階段流程：先座標，再流形 {#spectral}

[-@moscovich2020] 的想法是把「估計每張影像在哪裡」和「估計密度圖」分開：

```pseudo
# SpectralVolumes(y[1..n], 姿態, r)
估計平均密度圖 μ
由低解析度共變異數求 q 個主成分，得到每張影像的座標 β_i
用 β_i 建 k 近鄰圖，權重矩陣 W，度數 D_ii = Σ_j W_ij
L ← I − D^(−1/2) W D^(−1/2)
φ_0, …, φ_(r−1) ← L 最小的 r 個特徵向量，長度 √n
解最小平方：min Σ_i ‖ y_i − A_i Σ_l φ_l(i) α_l ‖²
return V_i = Σ_l φ_l(i) α_l
```

{{flow spectral | 兩階段流程：先用低維座標認出鄰居，再沿著流形解出每張影像的密度圖。}}

### 為什麼是拉普拉斯的特徵向量

構形若沿著一條曲線或曲面變化，$V$ 的每個體素都是流形上的平滑函數。要用少數基底表示平滑函數，最自然的是變化最慢的那些。

::: proof 特徵向量是最平滑的正交基底
對圖上的函數 $f\in\R^n$，用相鄰點的差來衡量平滑程度：

$$
\frac12\sum_{i,j}W_{ij}(f_i-f_j)^2=\sum_if_i^2D_{ii}-\sum_{i,j}W_{ij}f_if_j=f\T(D-W)f .
$$

令 $f=D^{-1/2}\varphi$，右邊變成 $\varphi\T L\varphi$，$L=I-D^{-1/2}WD^{-1/2}$。在 $\varphi$ 互相正交且長度固定的條件下，依[[dimension_reduction]]的 Rayleigh 商推導，最小值由 $L$ 最小特徵值的特徵向量依序達到。第一個是 $\varphi_0\propto D^{1/2}\mathbf 1$，對應常數函數。
:::

這就是 Laplacian eigenmaps [@belkin2003]。在一段區間上，特徵函數是餘弦波，所以 spectral volumes 可以看成把 Fourier 級數搬到構形空間。

### 解 spectral volumes

密度圖先寫成 $V_i=\sum_l\varphi_l(i)\alpha_l$，每個 $\alpha_l$ 都是一張完整解析度的密度圖。

::: proof 正規方程式
目標函數是 $J=\sum_i\|y_i-\sum_m\varphi_m(i)A_i\alpha_m\|^2$。對 $\alpha_l$ 微分並令其為零：

$$
\begin{aligned}
\frac{\partial J}{\partial\alpha_l}&=-2\sum_i\varphi_l(i)A_i\T\Big(y_i-\sum_m\varphi_m(i)A_i\alpha_m\Big)=0\\
\Rightarrow\quad\sum_m\underbrace{\Big[\sum_i\varphi_l(i)\varphi_m(i)A_i\T A_i\Big]}_{K_{lm}}\alpha_m&=\underbrace{\sum_i\varphi_l(i)A_i\T y_i}_{b_l}.
\end{aligned}
$$

$r=1$、$\varphi_0=1$ 時就是一般的最小平方重建。若 $A_i=I$ 且 $\sum_i\varphi_l(i)\varphi_m(i)=n\,\mathbf1\{l=m\}$，則 $\alpha_l=\frac1n\sum_i\varphi_l(i)y_i$，也就是把影像依特徵向量加權平均。
:::

計算量是一次重建的 $r^2$ 倍左右，因為有 $r^2$ 個區塊；每塊都是卷積，可以用[[reconstruction]]的方法處理。$r$ 的選擇是偏差與變異數的取捨：$r$ 太小，快速變化的構形會被抹平；$r$ 太大，每個 $\alpha_l$ 分到的影像不夠。

### 第一階段換成 PPCA {#ppca}

低解析度共變異數 $\Sigma$ 有 $\check N^3\times\check N^3$ 個元素（$\check N$ 是邊長）。$\check N=32$ 時約有 $10^9$ 個，所以只能把影像縮得很小。PPCA 直接估計 $W\in\R^{N^3\times q}$：

$$
y_i=A_i(\mu+Wz_i)+\varepsilon_i,\qquad z_i\sim N(0,I_q),
$$

元素只有 $qN^3$ 個。EM 的推導見[[dimension_reduction]]，三維版本見[[heterogeneity_continuous]]。和二維 PPCA 相比，加入投影後有兩處不同：

$$
\Cov(z_i\mid y_i)=\big(I+\sigma^{-2}W\T A_i\T A_iW\big)^{-1},
$$ (eq:post)

$$
\sum_m\Big[\sum_i\E[z_{il}z_{im}\mid y_i]\,A_i\T A_i\Big]W_m=\sum_i\E[z_{il}\mid y_i]\,A_i\T(y_i-A_i\mu).
$$

第一，每張影像的不確定性不同，從某些方向看不到運動，$W\T A_i\T A_iW$ 就很小。第二，M 步不能再逐像素解，而要解一個和 spectral volumes 形式相同的線性系統，只是把 $\varphi_l(i)\varphi_m(i)$ 換成後驗二階動差。

若沒有投影、直接觀測到密度圖，而且張數夠多，兩種做法會得到同樣的子空間。有投影時它們是不同的估計量，差別主要在解析度與記憶體。

{{fig manifold | 三維的小分子：主體固定，一支臂在 200 度範圍內轉動，2,000 張投影來自 120 個方向。左上：相對誤差，1 表示每個構形都猜平均。右上：第一階段的座標，顏色是真實轉角。下：SNR 0.3 時兩個構形的重建，沿一個方向投影。}}

{{out manifold}}

低解析度 PCA 用 {{v manifold.nlo}} 個寬間距的高斯基底，PPCA 用 {{v manifold.nhi}} 個。最後一欄讓 PCA 也用同樣細的基底，用來分開「估計方法」與「解析度」兩個因素。

先看直接重建。SNR 0.3 時，PPCA 的誤差是 {{v manifold.e1_2:.2f}}，低解析度 PCA 是 {{v manifold.e0_2:.2f}}；PCA 換成細基底後是 {{v manifold.e2_2:.2f}}，和 PPCA 很接近。所以 PPCA 的好處幾乎都來自解析度：它不必存整個共變異數，才能用解析度較高的基底。SNR 更低時，PPCA 才在同樣的基底下也比較穩，SNR 0.1 是 {{v manifold.e1_1:.2f}} 對 {{v manifold.e2_1:.2f}}。

再看接上圖拉普拉斯。臂轉動時走的是一條彎曲的路徑，任何 3 維線性子空間的誤差都不會低於 {{v manifold.lin3:.2f}}。同樣從三個座標出發，圖拉普拉斯用 8 個特徵函數描述這條路徑，SNR 1 時把 PPCA 的誤差從 {{v manifold.e1_3:.2f}} 降到 {{v manifold.e4_3:.2f}}，低解析度 PCA 從 {{v manifold.e0_3:.2f}} 降到 {{v manifold.e3_3:.2f}}。第一階段的座標即使粗略，只要鄰居關係大致正確，第二階段就能補回細節。

所以可以依訊號強弱選做法。SNR 0.3 以上，接上圖拉普拉斯最好。SNR 0.1 時，直接用 PPCA 的 {{v manifold.e1_1:.2f}} 最準，接圖拉普拉斯會升到 {{v manifold.e4_1:.2f}}；到了 SNR 0.03，三種第一階段接圖拉普拉斯的誤差都超過 1，要先靠更多影像或更好的第一階段，把座標估得更準。

{{run manifold | 兩階段流程}}

## 圖的權重：密度的影響 {#density}

[-@huang2024manifold] 的另一項修改，是依每個節點的密度定義權重。摘要沒有給出公式；目次中的方法名稱是 DensKNN。這裡不猜測它的形式，改用文獻裡有完整理論的一族權重，說明密度為什麼重要。

假設座標 $\beta_1,\dots,\beta_n$ 由密度 $p$ 抽出。先用高斯核 $k_\epsilon$ 估計每點的密度 $\rho_i=\sum_jk_\epsilon(\beta_i,\beta_j)$，再把權重改成

$$
W_{ij}^{(\alpha)}=\frac{k_\epsilon(\beta_i,\beta_j)}{(\rho_i\rho_j)^\alpha} .
$$ (eq:alpha)

這是 diffusion maps 的 $\alpha$ 族 [@coifman2006]。$\alpha=0$ 不修正，$\alpha=1$ 把密度完全除掉。令 $M=D^{-1}W^{(\alpha)}$ 是列和為 1 的矩陣，$\epsilon\to0$、$n\to\infty$ 時 [@nadler2006]

$$
\frac{M-I}{\epsilon}\psi\ \longrightarrow\ \text{常數}\times\Big[\Delta\psi+2(1-\alpha)\,\nabla\log p\cdot\nabla\psi\Big].
$$ (eq:limit)

::: proof 極限算子的推導
以一維、內部的點為例，取 $k_\epsilon(x,y)=\exp(-(x-y)^2/2\epsilon)$。對平滑函數 $g$ 做 Taylor 展開，奇次項因對稱而消失：

$$
\int k_\epsilon(x,y)g(y)\,dy=\sqrt{2\pi\epsilon}\,\Big[g(x)+\frac\epsilon2g''(x)+O(\epsilon^2)\Big].
$$ (eq:taylor)

取 $g=p$，$\rho(x)\propto p(x)+O(\epsilon)$。所以 $W^{(\alpha)}$ 對資料加總，等於用 $p\cdot\rho^{-\alpha}\approx p^{1-\alpha}$ 加權積分。$\rho$ 的 $O(\epsilon)$ 修正只把下面的 $m$ 換成 $m(1+O(\epsilon))$，影響在更高階。記 $m=p^{1-\alpha}$，

$$
\begin{aligned}
(M\psi)(x)&=\frac{\int k_\epsilon(x,y)\psi(y)m(y)\,dy}{\int k_\epsilon(x,y)m(y)\,dy}
=\frac{\psi m+\frac\epsilon2(\psi m)''}{m+\frac\epsilon2m''}+O(\epsilon^2)\\
&=\psi+\frac\epsilon2\Big[\frac{(\psi m)''}{m}-\psi\frac{m''}{m}\Big]+O(\epsilon^2)\\
&=\psi+\frac\epsilon2\Big[\psi''+2\frac{m'}{m}\psi'\Big]+O(\epsilon^2).
\end{aligned}
$$

$m'/m=(1-\alpha)(\log p)'$，代入即得。流形有曲率時，曲率項同樣在分子分母抵消。
:::

$\alpha=1$ 時第二項消失，只剩流形本身的幾何；$\alpha=0$ 時多了一個朝高密度區的漂移，特徵函數在密集處幾乎不動，在稀疏處急速變化。$M$ 與 $L$ 的特徵向量只差一個因子：$\psi=D^{-1/2}\varphi$。

{{fig density | 左：構形座標的密度，中間很稀疏。中：第一個非常數特徵向量，實線由 1,800 個點算出，圓點是極限算子的數值解。右：用前 6 個特徵向量迴歸平滑函數的平方誤差。}}

{{out density}}

三種 $\alpha$ 的特徵向量都和極限算子吻合（相關 {{v density.c0:.3f}}、{{v density.c5:.3f}}、{{v density.c10:.3f}}）。差別要到下一步估計密度圖時才顯現：每張影像給同樣大小的雜訊，用前 6 個特徵向量做迴歸，稀疏區的平方誤差由 $\alpha=0$ 的 {{v density.lo0:.3f}} 降到 $\alpha=1$ 的 {{v density.lo10:.3f}}。由式 [[eq:limit]]，$\alpha=0$ 的低階特徵函數在密集區幾乎不動、在稀疏區急速變化（中圖），只用 6 個就比較難描述沿座標平滑變化的函數。

這個結果取決於要迴歸的是哪一種函數。這裡要迴歸的是沿構形座標平滑、和密度無關的函數；若關心的是分出兩個密集狀態，$\alpha=0$ 反而比較合適。

另一類常見做法是讓核的寬度隨密度改變，例如自調尺度 $W_{ij}=\exp(-d_{ij}^2/\sigma_i\sigma_j)$，$\sigma_i$ 是到第 $k$ 個鄰居的距離 [@zelnik2004]。二元的 $k$ 近鄰圖也有類似效果，因為稀疏處的鄰居自然比較遠。它們不屬於式 [[eq:alpha]] 這一族，極限算子不同，但目的一致：不讓稀疏的過渡區和其他部分斷開。

{{run density | 三種權重與極限算子}}

## 低溫電子斷層掃描：多張影像共用一個潛在變數 {#et}

單粒子分析的每張影像來自不同分子。Cryo-ET 把樣品轉到一系列傾角各拍一張，同一顆粒子出現在 $J$ 張影像裡：

$$
y_{ij}=A_{ij}V(z_i)+\varepsilon_{ij},\qquad j=1,\dots,J,\qquad \varepsilon_{ij}\sim N(0,\sigma_j^2I).
$$ (eq:tilt)

潛在變數只有下標 $i$。旋轉 $R_{ij}=R^{\rm tilt}_jR_i$ 由傾斜的旋轉與粒子的旋轉合成。$\sigma_j^2$ 隨傾角與累積劑量增加：傾斜後冰變厚，後拍的影像輻射損傷較重。

::: proof 精度相加
取線性模型 $V(z)=\mu+Wz$，$z_i\sim N(0,I)$，給定 $z_i$ 時各張影像的雜訊獨立，概似相乘。令 $\widetilde y_{ij}=y_{ij}-A_{ij}\mu$、$B_{ij}=A_{ij}W$：

$$
\begin{aligned}
\log p(z_i\mid y_{i1},\dots,y_{iJ})
&=-\frac12\|z_i\|^2-\sum_j\frac1{2\sigma_j^2}\|\widetilde y_{ij}-B_{ij}z_i\|^2+\text{常數}\\
&=-\frac12z_i\T\Big(I+\sum_j\frac{B_{ij}\T B_{ij}}{\sigma_j^2}\Big)z_i+z_i\T\sum_j\frac{B_{ij}\T\widetilde y_{ij}}{\sigma_j^2}+\text{常數}.
\end{aligned}
$$

配方後，

$$
\Cov(z_i\mid y_i)^{-1}=I+\sum_{j=1}^J\frac{B_{ij}\T B_{ij}}{\sigma_j^2},\qquad
\E[z_i\mid y_i]=\Cov(z_i\mid y_i)\sum_{j=1}^J\frac{B_{ij}\T\widetilde y_{ij}}{\sigma_j^2}.
$$

每張傾斜影像貢獻一個非負定的資訊矩陣，直接加總；雜訊大的影像自動得到小權重。
:::

把每張傾斜影像當成不同粒子，就只用到一項，還會讓同一顆粒子得到 $J$ 個互相矛盾的 $z$。[-@tomodrgn2024] 因此把編碼器分成兩段：A 段逐張處理傾斜影像，B 段把它們合併成一個 $z$。cryoDRGN-ET [@cryodrgnet2024] 用多視角編碼器做同一件事，並把劑量造成的高頻衰減寫進 CTF。兩者都由 cryoDRGN [@zhong2021] 延伸而來。

### 劑量固定時，多拍幾張有用嗎

總劑量有上限，$J$ 張各分到 $1/J$ 的劑量，每張的 $\sigma_j^2$ 變成 $J$ 倍。取一維 $z$，令 $I_j$ 是把全部劑量給第 $j$ 個方向時的資訊量，則

$$
\Var(z\mid y)=\frac1{1+\frac1J\sum_jI_j}\ \le\ \frac1J\sum_j\frac1{1+I_j},
$$

因為 $t\mapsto1/(1+t)$ 是凸函數（Jensen 不等式）。右邊是「隨機挑一個方向，把劑量全給它」的平均變異數。多傾角的好處在這裡：不增加總資訊，但避免剛好選到看不出運動的方向。

{{fig tilt | 800 顆粒子、單軸傾斜 $\pm60^\circ$。左：點是模擬，線是公式。右：總劑量固定時，各粒子的後驗標準差分布。}}

{{out tilt}}

每張劑量固定時，1 張的誤差是 {{v tilt.d1:.2f}}，41 張降到 {{v tilt.d41:.2f}}。總劑量固定時，平均誤差從 3 張以後就幾乎不變；差別在最差的那些粒子，標準差的第 95 百分位由 1 張的 {{v tilt.w1:.2f}} 降到 3 張的 {{v tilt.w3:.2f}}，再增加張數沒有更好。

{{run tilt | 傾斜影像系列的後驗分布}}

這個計算把姿態當成已知，並忽略影像之間的對齊誤差。劑量太低時，傾斜影像本身對不準，張數多反而吃虧。[-@cryodrgnet2024] 的做法是只用每顆粒子前 10 張傾斜影像訓練，因為先拍的影像累積劑量較少，品質最好。

## 評估指標各自量什麼 {#metrics}

連續異質性沒有現成的標準答案可以直接比對。三本論文各用一種指標，先弄清楚它們量的是什麼。

**purity** 把每一群的多數類別當成答案，算答對的比例。設群為 $C_k$、真類別為 $L_c$，

$$
\mathrm{purity}=\frac1n\sum_k\max_c|C_k\cap L_c| .
$$

把一群再切開，purity 只會不變或上升；每群只有一張時恆為 1。因此只能在群數相同時比較，最好同時看調整後 Rand 指數（adjusted Rand index，ARI）[@hubert1985]。[-@tsai2023gmm] 以 purity 與 impurity 的平均值作為指標，impurity 的定義摘要沒有寫。

**加權 F1** 先為每一類算 precision $P_c$ 與 recall $R_c$ 的調和平均，再依類別大小 $n_c$ 加權：

$$
F_1^{\rm w}=\sum_c\frac{n_c}n\,\frac{2P_cR_c}{P_c+R_c} .
$$

它需要類別，所以連續構形必須先切成有限個狀態。分到隔壁一格和分到最遠一格，扣分相同。

::: proof 狀態切得越密，分數必然下降
設構形座標 $u$ 在 $[0,1]$ 均勻，估計值 $\widehat u=u+s\,\xi$，$\xi\sim N(0,1)$，切成 $M$ 個等寬的類別，每格寬 $1/M$，且 $s\ll1/M$。越過某一條內部邊界的機率是

$$
\int_0^\infty\Pr(s\,|\xi|>t,\ \xi\text{ 朝向邊界})\,dt\times2=2s\int_0^\infty\Pr(\xi>t)\,dt=2s\,\E[\xi_+]=s\sqrt{\frac2\pi} .
$$

第一個積分把點到邊界的距離 $t$ 積掉，乘 2 是因為邊界兩側都有點。內部邊界有 $M-1$ 條，所以

$$
\Pr(\text{分錯})\approx(M-1)\,s\sqrt{\frac2\pi} .
$$

各類大小相近時，加權 F1 約等於正確率，也就是 $1-(M-1)s\sqrt{2/\pi}$。估計的準確度 $s$ 完全沒變，分數卻隨 $M$ 線性下降。
:::

{{fig metrics | 左：四個真類別的資料切成不同群數。右：同一組連續座標估計，切成不同類別數後的加權 F1。}}

左圖中，把標籤隨機打亂、分成 512 群，purity 仍有 {{v metrics.q512:.2f}}，4 群時是 {{v metrics.q4:.2f}}。右圖的估計從頭到尾都一樣，等級相關是 {{v metrics.rho:.3f}}，加權 F1 卻從 4 類的 {{v metrics.f4:.2f}} 降到 64 類的 {{v metrics.f64:.2f}}。

**逐構形的 Fourier 殼層相關**（Fourier shell correlation，FSC）直接比較每個 $\widehat V_i$ 與真密度圖，見[[resolution]]。[-@huang2024manifold] 取頻率 0.2 處的相關係數。它量的是重建品質，不管潛在變數排得好不好；但主體不動、只有小部分移動時，整張密度圖的 FSC 會被主體主導，看不太出構形對不對。

| 指標 | 量什麼 | 容易誤讀的地方 |
|---|---|---|
| purity | 每群是否單純 | 把群再切細時只升不降 |
| 加權 F1 | 分到正確狀態的比例 | 隨狀態切得多細而變；不分遠近 |
| 等級相關 | 連續座標的次序 | 只適合一維；看不到密度圖 |
| 逐構形 FSC | 密度圖的相似程度 | 不動的部分占多數時不靈敏 |

{{run metrics | 指標的模擬}}

## 三本論文的結果 {#thesis}

### 高斯混合的超參數

[-@tsai2023gmm] 在三組資料上比較：70S 核糖體的合成資料、cryoDRGN 核糖體的合成資料，以及真實資料 EMPIAR-10076（大腸桿菌核糖體大次單元的組裝中間體 [@davis2016]）。調整的項目包括高斯的位置、振幅與標準差，網路層數、學習率、是否用卷積、池化、激勵函數與初始化，以及最後分群前是否用 UMAP [@umap2018] 降維。後期再加入變分自編碼器、學習率排程與 q-高斯。

摘要的結論是，調整後的自編碼器搭配三維 q-高斯與 One Cycle AdamW 排程，分群表現最好，合成與真實資料都能依類別分開。附錄的目次顯示作者另外試過 $q=0.9$ 與截斷高斯。

[[#qgauss]]說明了 $q$ 會改變梯度傳得多遠，這裡的結果顯示它確實幫得上忙。最佳的 $q$ 會和寬度、初始化、學習率互相影響，所以論文把它們放在一起調。

### PPCA 與密度權重

[-@huang2024manifold] 建了包含 1,089 個構形的模擬資料，以頻率 0.2 處的 FSC 相關係數為指標。摘要報告三件事：

- 把 PCA 換成 PPCA，指標提升 0.04，運算時間與記憶體用量也明顯減少。
- 再加入密度權重，相關係數達 0.40，是所有估計方法中最好的。
- 不使用流形學習，直接用 PCA 或 PPCA 重建，指標遠低於其他方法。

第三點和[[#spectral]]的觀念一致：線性子空間要用很多維才裝得下彎曲的構形路徑。0.40 是固定頻率處的相關係數，和解析度門檻是兩回事。

### Cryo-ET 的敏感度

[-@lin2024et] 先設計產生連續構形粒子的流程，再以加權 F1 比較 tomoDRGN 與 cryoDRGN-ET。摘要的結論是：

- 影像乾淨、沒有雜訊時，兩者的異質性分析效果都良好，對傾角數量與投影方向數量不敏感。
- 加入雜訊後，效果明顯下降。
- 連續構形越多樣、彼此越接近，效果越差。

前兩點可以用精度相加來理解。沒有雜訊時 $\sigma_j\to0$，一張影像的資訊就已足夠，多幾張看不出差別；有雜訊時，資訊量才成為限制。第三點則混合了兩個原因：構形接近時，影像的差異確實變小；同時，由上一節的推導，狀態切得越密，即使座標估得一樣準，加權 F1 也會下降。搭配不依賴切法的指標（例如等級相關），就能把兩者分開。

## 未來方向 {#limits}

- **姿態與構形一起估。** 本頁的模擬把姿態當成已知。實際上兩者互相影響，把它們放進同一個模型是整個領域正在努力的方向，見[[heterogeneity_continuous]]。
- **更強的第一階段。** 流形方法在訊號足夠時明顯較準。影像更多、第一階段更準，就能把它的優勢延伸到更低的 SNR。
- **cryo-ET 的雜訊。** 林暐庭的實驗指出雜訊是主要瓶頸。由精度相加的公式，可以算出需要多少傾角與粒子，再據此設計實驗。
- **共同的評比。** CryoBench [@jeon2024] 提供已知構形與統一的指標，三種方法可以放在同一組資料上比較。

論文的部分依公開摘要與目次整理。

::: key 這一頁的重點
- 高斯混合的投影有閉式，梯度只在幾個寬度之內有效。q-高斯投影後 $q$ 會改變，$q<1$ 的梯度在支撐外為零。
- Spectral volumes 把密度圖寫成圖拉普拉斯特徵向量的組合，解的是 $r^2$ 個區塊的最小平方。
- PPCA 只存 $qN^3$ 個數字，不必建共變異數，因此第一階段可以用較高的解析度。
- 圖權重決定極限算子。$\alpha=0$ 的特徵函數受密度影響，$\alpha=1$ 只看幾何。
- 傾斜影像系列共用潛在變數，精度直接相加；總劑量固定時，好處來自避開看不到運動的方向。
- 把群切細時 purity 不會下降，加權 F1 則隨狀態數增加而下降。先固定切法，再比較方法。
:::

離散與連續異質性的完整介紹在[[heterogeneity_discrete]]和[[heterogeneity_continuous]]。
