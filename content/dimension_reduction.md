---
title: 高維影像的降維：PCA、收縮與矩陣結構
short: 高維降維
subtitle: 一張粒子影像有上萬個像素，真正反覆出現的變化卻只有幾十種。這一章說明怎麼把它們找出來，以及雜訊會怎麼騙人。
formula: $\widehat X_i=\bar X+\sum_{j\le r}w_j\,\langle X_i-\bar X,u_j\rangle\,u_j$
card: PCA 的三種推導、隨機矩陣的可見門檻、特徵值收縮、CTF 下的共變異數、steerable PCA、MPCA 與選秩。
---
[[alignment_2d]]討論怎麼把同一個方向的影像疊起來。疊之前得先知道哪些影像彼此相似，而相似與否要靠距離判斷。粒子影像的距離幾乎全是雜訊，所以在分類、對齊和異質性分析之前，常會先改用較少的座標來表示影像。

這一步叫降維（dimension reduction）。它同時做兩件事：把計算量降下來，以及把雜訊擋掉。兩件事都仰賴同一個前提：乾淨影像雖然是上萬維空間裡的點，實際上只在少數方向上變化。

本章用的觀測模型是

$$
y_i=x_i+\varepsilon_i,\qquad \varepsilon_i\sim N(0,\sigma^2I_d),\qquad i=1,\dots,n, 
$$ (eq:model)

其中 $x_i\in\R^d$ 是排成向量的乾淨影像，$d$ 是像素數。有色雜訊先依[[likelihood]]的方法白化；CTF 的影響在[[#ctf]]放回來。

## 雜訊怎麼淹沒距離 {#distance}

取兩張影像，乾淨訊號相差 $\delta=x_i-x_j$。觀測差是 $y_i-y_j=\delta+e$，其中 $e=\varepsilon_i-\varepsilon_j\sim N(0,2\sigma^2I_d)$。平方距離展開成

$$
\|y_i-y_j\|^2=\|\delta\|^2+2\delta\T e+\|e\|^2 .
$$

第一項是想要的，後兩項來自雜訊。它們的期望值與變異數可以直接算出來。

::: proof 平方距離的期望值與變異數
$2\delta\T e$ 是常態變數，平均為 0，變異數為 $4\delta\T(2\sigma^2I)\delta=8\sigma^2\|\delta\|^2$。

$\|e\|^2/(2\sigma^2)$ 服從自由度 $d$ 的卡方分布，平均為 $d$，變異數為 $2d$，所以

$$
\E\|e\|^2=2d\sigma^2,\qquad \Var\|e\|^2=(2\sigma^2)^2\cdot 2d=8d\sigma^4 .
$$

兩者的共變異數是 $\Cov(2\delta\T e,\|e\|^2)=2\sum_j\delta_j\E[e_j\|e\|^2]$。每一項都是 $e$ 的奇次動差，對稱分布下等於 0。合起來得到

$$
\begin{aligned}
\E\|y_i-y_j\|^2&=\|\delta\|^2+2d\sigma^2,\\
\Var\|y_i-y_j\|^2&=8d\sigma^4+8\sigma^2\|\delta\|^2 .
\end{aligned}
$$
:::

$$
\E\|y_i-y_j\|^2=\|\delta\|^2+2d\sigma^2,\qquad
\Var\|y_i-y_j\|^2=8d\sigma^4+8\sigma^2\|\delta\|^2 .
$$ (eq:dist)

平均值多了 $2d\sigma^2$ 不要緊，因為每一對影像都多出一樣的量。麻煩的是標準差。訊號差距 $\|\delta\|^2$ 固定時，標準差以 $\sqrt{8d}\,\sigma^2$ 的速度隨像素數增加，「同一類」和「不同類」的分布就會疊在一起。用兩個分布的平均差除以標準差來量可分性：

$$
d'=\frac{\|\delta\|^2}{\sqrt{8d\sigma^4+4\sigma^2\|\delta\|^2}} ,
$$

分母是兩個分布的變異數取平均，再開根號。下圖固定 $\|\delta\|^2=60$、$\sigma=1$，只改像素數。

{{fig distance | 訊號差距相同，像素數從 100 增加到 16,900。兩個分布的中心一直相差 60，寬度卻越來越大。}}

{{out distance}}

模擬得到的 $d'$ 是 {{v distance.dp100:.2f}}、{{v distance.dp1024:.2f}}、{{v distance.dp16900:.2f}}，公式給的是 {{v distance.th100:.2f}}、{{v distance.th1024:.2f}}、{{v distance.th16900:.2f}}。$130\times130$ 的影像正好是 16,900 個像素，這時單看一對影像的距離，幾乎猜不出它們是不是同一類。

假設已經知道訊號差 $\delta$ 落在某個 $r$ 維子空間，把影像投影過去，$\|\delta\|^2$ 不變，式 [[eq:dist]] 裡的 $d$ 換成 $r$。從 16,900 維降到 50 維，同類影像的距離平方，標準差縮小約 $\sqrt{16900/50}\approx18$ 倍；$d'$ 的分母還有 $\|\delta\|^2$ 那一項，所以 $d'$ 提高約 14.5 倍。降維能幫上分類，原因就在這裡。接下來的問題是：子空間不是已知的，得從同一批含雜訊的影像估計。

{{run distance | 產生上圖的模擬}}

## 主成分分析的三種推導 {#pca}

主成分分析（principal component analysis，PCA）可以從三個不同的問題推出來。三種推導給同一組方向，但各自說明了一件事。

令 $\bar y=\frac1n\sum_iy_i$，樣本共變異數

$$
S=\frac1n\sum_{i=1}^n(y_i-\bar y)(y_i-\bar y)\T ,
$$

特徵值由大到小為 $\lambda_1\ge\cdots\ge\lambda_d$，對應的單位特徵向量是 $u_1,\dots,u_d$，並記 $U_r=[u_1,\dots,u_r]$。

### 一、投影後變異最大

找單位向量 $u$，使投影係數 $u\T(y_i-\bar y)$ 的樣本變異數最大：

$$
\max_{\|u\|=1}u\T Su .
$$

用 Lagrange 乘數，$\nabla_u\{u\T Su-\lambda(u\T u-1)\}=2Su-2\lambda u=0$，所以 $Su=\lambda u$，此時目標值就是 $\lambda$，最大值在 $u_1$。加上與 $u_1$ 正交的限制，再做一次會得到 $u_2$，依此類推。

這個推導告訴我們，特徵值 $\lambda_j$ 就是第 $j$ 個座標的樣本變異數。它量的是**觀測影像**的變異，裡面有訊號，也有雜訊。

兩個像素的例子可以手算。設

$$
S=\begin{pmatrix}5&4\\4&5\end{pmatrix},\qquad
\det(S-\lambda I)=(5-\lambda)^2-16=0\ \Rightarrow\ \lambda=9,\ 1 .
$$

$\lambda=9$ 對應 $(1,1)/\sqrt2$，兩個像素一起變亮或變暗；$\lambda=1$ 對應 $(1,-1)/\sqrt2$，一個變亮時另一個變暗。第一個方向占總變異的 $9/(9+1)=90\%$。若這是母體的共變異數，而兩個像素的雜訊獨立、變異 $\sigma^2$ 正好是 1，第二個方向就完全是雜訊，第一個方向的 9 裡面也有 1 來自雜訊，訊號變異是 8。

### 二、重建誤差最小

找 $r$ 維子空間，讓投影之後損失最少：

$$
\min_{U\T U=I_r}\ \frac1n\sum_i\big\|(y_i-\bar y)-UU\T(y_i-\bar y)\big\|^2 .
$$

::: proof 最小重建誤差等於丟掉的特徵值總和
令 $z_i=y_i-\bar y$、$P=UU\T$。$P$ 是正交投影，$P\T=P=P^2$，所以

$$
\begin{aligned}
\frac1n\sum_i\|(I-P)z_i\|^2
&=\frac1n\sum_iz_i\T(I-P)z_i\\
&=\tr\Big((I-P)\frac1n\sum_iz_iz_i\T\Big)\\
&=\tr(S)-\tr(U\T SU).
\end{aligned}
$$

第一項與 $U$ 無關，問題變成最大化 $\tr(U\T SU)$。把 $U$ 用 $S$ 的特徵向量展開，令 $c_j=\|U\T u_j\|^2$，則

$$
\tr(U\T SU)=\sum_{j=1}^d\lambda_jc_j,\qquad 0\le c_j\le1,\qquad \sum_{j=1}^dc_j=r .
$$

權重總和固定為 $r$、每個最多為 1，最好的分配是把 1 給前 $r$ 個特徵值。取 $U=U_r$ 就能達到，最小誤差為

$$
\sum_{j>r}\lambda_j .
$$
:::

把中心化影像逐列排成 $Y\in\R^{n\times d}$，奇異值分解（singular value decomposition，SVD）為 $Y=LDU\T$。因為 $S=Y\T Y/n=U(D^2/n)U\T$，右奇異向量就是主成分方向，而 $L_rD_rU_r\T$ 是所有秩不超過 $r$ 的矩陣中離 $Y$ 最近的一個 [@eckart1936]。所以 PCA 也可以看成低秩矩陣近似，本章後半會用這個角度處理秩的選擇。

{{concept pca | 變異最大與誤差最小是同一件事。}}

### 三、機率模型的最大概似

前兩種推導只談資料的幾何，沒有說雜訊是什麼。機率主成分分析（probabilistic PCA，PPCA）[@tipping1999] 直接寫下生成模型：

$$
y_i=\mu+Wa_i+\varepsilon_i,\qquad a_i\sim N(0,I_r),\qquad \varepsilon_i\sim N(0,\sigma^2I_d),
$$

把 $a_i$ 積分掉，$y_i\sim N(\mu,\,C)$，$C=WW\T+\sigma^2I_d$。只要剩下的特徵值不全為 0，最大概似的解是

$$
\widehat W=U_r(\Lambda_r-\widehat\sigma^2I_r)^{1/2}Q,\qquad
\widehat\sigma^2=\frac1{d-r}\sum_{j>r}\lambda_j ,
$$ (eq:ppca)

$Q$ 是任意 $r\times r$ 正交矩陣。

::: proof PPCA 的最大概似解
母體平均向量的最大概似估計是 $\bar y$。代入後，平均每張影像的負對數概似（略去常數）是

$$
\ell(C)=\tfrac12\big\{\log\det C+\tr(C^{-1}S)\big\}.
$$

$C$ 的特徵值是 $r$ 個 $c_j=\ell_j+\sigma^2$（$\ell_j$ 是 $WW\T$ 的非零特徵值）和 $d-r$ 個 $\sigma^2$。給定這組特徵值，$\tr(C^{-1}S)$ 在 $C$ 與 $S$ 共用特徵向量、且大的配大的時候最小（von Neumann 跡不等式）。於是

$$
2\ell=\sum_{j\le r}\Big(\log c_j+\frac{\lambda_j}{c_j}\Big)+(d-r)\log\sigma^2+\frac1{\sigma^2}\sum_{j>r}\lambda_j .
$$

對 $c_j$ 微分：

$$
\frac1{c_j}-\frac{\lambda_j}{c_j^2}=0\ \Rightarrow\ c_j=\lambda_j .
$$

對 $\sigma^2$ 微分：

$$
\frac{d-r}{\sigma^2}-\frac1{\sigma^4}\sum_{j>r}\lambda_j=0\ \Rightarrow\ \widehat\sigma^2=\frac1{d-r}\sum_{j>r}\lambda_j .
$$

所以 $WW\T=U_r(\Lambda_r-\widehat\sigma^2I)U_r\T$。$W$ 右乘任何正交矩陣都不改變 $WW\T$，因此有 $Q$ 的自由度。
:::

這個模型多給了兩樣東西。第一，$a_i$ 的後驗平均不是單純的投影，而是

$$
\E[a_i\mid y_i]=(W\T W+\sigma^2I_r)^{-1}W\T(y_i-\mu) .
$$

代入式 [[eq:ppca]]，再乘回 $W$ 得到去雜訊的影像 $W\,\E[a_i\mid y_i]$，第 $j$ 個主成分上的投影會乘上 $\dfrac{\lambda_j-\widehat\sigma^2}{\lambda_j}$，也就是估計的訊號變異占總變異的比例（$a_i$ 本身的係數則是 $\sqrt{\lambda_j-\widehat\sigma^2}/\lambda_j$）。變異越接近雜訊水準，就收縮越多。第二，$Q$ 告訴我們個別的 $a_i$ 座標沒有唯一意義，有意義的是整個子空間。[[heterogeneity_continuous]]的三維變異分析用的正是同一個模型，只是多了投影和 CTF。

### 用 EM 求 PPCA

式 [[eq:ppca]] 是閉式解，為什麼還需要迭代？因為只要觀測模型稍微複雜，閉式解就沒了。例如每張影像有一部分像素被遮住，或者每張影像乘上不同的 CTF。這時把 $a_i$ 當成潛在變數，用期望值最大化（expectation–maximization，EM，見[[em_inference]]）反而簡單。

令 $\Omega_i$ 是第 $i$ 張影像觀測到的像素，$W_{\Omega_i}$ 是 $W$ 對應的列，$\widetilde y_i=y_i-\mu$。

::: proof E 步與 M 步
給定目前的 $W,\mu,\sigma^2$，$a_i$ 的先驗與概似都是常態，後驗分布也是常態。把指數部分整理成 $a_i$ 的二次式：

$$
\begin{aligned}
\log p(a_i\mid y_i)
&=-\frac1{2\sigma^2}\|\widetilde y_{i,\Omega_i}-W_{\Omega_i}a_i\|^2-\frac12\|a_i\|^2+\text{常數}\\
&=-\frac1{2\sigma^2}\Big\{a_i\T G_ia_i-2a_i\T W_{\Omega_i}\T\widetilde y_{i,\Omega_i}\Big\}+\text{常數},\qquad
G_i=W_{\Omega_i}\T W_{\Omega_i}+\sigma^2I_r .
\end{aligned}
$$

配方得到 E 步需要的兩個動差：

$$
\bar a_i=G_i^{-1}W_{\Omega_i}\T\widetilde y_{i,\Omega_i},\qquad
C_i=\E[a_ia_i\T\mid y_i]=\sigma^2G_i^{-1}+\bar a_i\bar a_i\T .
$$

M 步最大化 $\E[\log p(y_i,a_i)]$。$W$ 的每一列 $w_j$ 對應一個像素，可以分開求。令 $m_{ij}=1$ 表示第 $i$ 張看得到像素 $j$，

$$
\begin{aligned}
&\min_{w_j}\ \sum_im_{ij}\big\{-2\widetilde y_{ij}\,w_j\T\bar a_i+w_j\T C_iw_j\big\}\\
\Rightarrow\quad &w_j=\Big(\sum_im_{ij}C_i\Big)^{-1}\sum_im_{ij}\,\widetilde y_{ij}\,\bar a_i .
\end{aligned}
$$

這是以 $\bar a_i$ 為解釋變數的迴歸，只是把 $\bar a_i\bar a_i\T$ 換成 $C_i$，把 $a_i$ 的不確定性算進去。$\sigma^2$ 則是所有觀測像素的期望殘差平方平均。
:::

每輪的 E 步要解 $n$ 個線性系統，M 步要解 $d$ 個，每個系統的係數矩陣都是 $r\times r$，計算量約 $O(ndr^2)$，從頭到尾不必建 $d\times d$ 的矩陣。把「遮罩後的 $W$」換成「投影、再乘上 CTF 的 $W$」，同樣交替解兩組最小平方，就是[[heterogeneity_continuous]]的 3DVA。遮罩只有 0 與 1，平方不變；CTF 不是，所以左邊的矩陣要用 CTF 的平方，右邊用一次方。

{{fig ppca_em | 觀測資料的對數概似離最終值的差距。資料完整與隨機遮住一半像素，EM 都穩定上升。}}

{{out ppca_em}}

資料完整時，EM 收斂到和直接特徵分解相同的特徵值與 $\sigma^2$。遮住一半的像素後，子空間仍有 {{v ppca_em.s50:.2f}} 的一致程度。

{{run ppca_em | 可處理缺資料的 PPCA-EM}}

::: key 三種推導各自說了什麼
最大變異說明特徵值的意義；最小重建誤差把 PCA 連到低秩近似；機率模型說明雜訊從哪裡扣掉。三者都假設樣本共變異數 $S$ 夠可靠，[[#rmt]]會看到，影像張數和像素數差不多時，這個假設會失效。
:::

## 把它算出來 {#compute}

$d=16{,}900$ 時，共變異數矩陣有 $2.9\times10^8$ 個元素，雙精度要 2.3 GB。幾乎沒有理由真的把它建出來。

| 做法 | 主要計算量 | 適合的時候 |
|---|---|---|
| 建 $S$ 再做特徵分解 | $O(nd^2+d^3)$ | $d$ 小，例如先縮到 $64\times64$ |
| 對 $n\times n$ 的 $YY\T$ 做特徵分解 | $O(n^2d+n^3)$ | 影像張數比像素少 |
| 完整 thin SVD | $O(nd\min(n,d))$ | 需要全部奇異值 |
| 隨機化 SVD | $O(nd\,r\,q)$ | 只要前 $r$ 個方向，$q$ 是掃資料的次數 |

第二列用的是一個小技巧。若 $YY\T v=n\lambda v$，左乘 $Y\T$ 得

$$
Y\T Y(Y\T v)=n\lambda(Y\T v),
$$

所以 $Y\T v/\sqrt{n\lambda}$ 就是 $S$ 的單位特徵向量。人臉辨識的 eigenface [@turk1991] 和電子顯微鏡早期的多變量統計分析 [@vanheel1981] 面對的都是同樣的矩陣，後者把主成分叫 eigenimage。

隨機化 SVD [@halko2011] 的想法是：用少數幾個隨機向量 $\Omega\in\R^{d\times(r+k)}$ 去乘資料，$Y\Omega$ 的每一行都是影像座標的隨機組合。奇異值較大的方向在這些組合中所占的比重較高，所以 $Y\Omega$ 張成的空間會偏向主子空間。多乘幾次 $YY\T$ 可以把這個偏向放大，因為

$$
(YY\T)^qY=L\,D^{2q+1}U\T ,
$$

奇異值的比例從 $s_{r+1}/s_r$ 變成它的 $2q+1$ 次方。低訊雜比影像的奇異值譜很平，這幾次額外的相乘不能省。

{{code rsvd}}

{{out rsvd}}

前 10 個主成分方向有 {{v rsvd.cap:.1%}} 落在近似出來的 20 維子空間裡，奇異值的誤差則還有百分之幾。訊號方向找得準，後段和雜訊糾纏的方向找得不準，而後者本來就不該拿來解釋。

這個演算法只需要「資料乘上一個矩陣」，所以影像可以分批從硬碟讀進來，GPU 也很容易加速。軟體裡的 PCA 大多採用這類做法，或用 EM 迭代求解 PPCA。

## 影像不夠多時，PCA 會看到什麼 {#rmt}

教科書的 PCA 理論讓 $n\to\infty$、$d$ 固定，這時 $S$ 會趨近母體共變異數。粒子影像不是這樣：一類可能只有幾千張，像素也是幾千到幾萬個。該讓兩者一起變大，固定比例

$$
\gamma=\frac dn .
$$

### 純雜訊也有大小不一的特徵值

假設完全沒有訊號，$y_i\sim N(0,I_d)$。母體特徵值全都是 1，樣本特徵值卻會散開。Marchenko–Pastur 定律 [@marchenko1967] 指出，$\gamma\le1$ 時特徵值的分布趨近

$$
f(\lambda)=\frac{\sqrt{(\lambda_+-\lambda)(\lambda-\lambda_-)}}{2\pi\gamma\lambda},\qquad
\lambda_\pm=(1\pm\sqrt\gamma)^2 .
$$ (eq:mp)

$\gamma=0.5$ 時，純雜訊的特徵值會從 0.09 一路排到 {{v bbp.edge:.2f}}。碎石圖（scree plot）最前面幾個特徵值比較大，不代表那裡有訊號。

### 訊號要多強才看得見

現在放進一個真正的方向。尖峰模型（spiked model）[@johnstone2001] 假設

$$
\Sigma=I_d+\ell\,uu\T ,
$$

$\ell$ 是訊號變異相對於雜訊變異的倍數。$n$ 與 $d$ 一起變大時，最大樣本特徵值 $\widehat\lambda_1$ 與它的特徵向量 $\widehat u_1$ 滿足 [@baik2005; @baik2006]

$$
\widehat\lambda_1\to
\begin{cases}
(1+\ell)\Big(1+\dfrac\gamma\ell\Big), & \ell>\sqrt\gamma,\\[2mm]
(1+\sqrt\gamma)^2, & \ell\le\sqrt\gamma,
\end{cases}
\qquad
\langle\widehat u_1,u\rangle^2\to
\begin{cases}
\dfrac{1-\gamma/\ell^2}{1+\gamma/\ell}, & \ell>\sqrt\gamma,\\[2mm]
0, & \ell\le\sqrt\gamma .
\end{cases}
$$ (eq:bbp)

門檻 $\ell=\sqrt\gamma$ 稱為 BBP 相變（Baik–Ben Arous–Péché）。低於門檻時，最大特徵值和純雜訊沒有差別，算出來的第一主成分與真方向漸近正交。PCA 仍然會交出一個方向，只是和訊號無關。

::: proof 尖峰特徵值的位置
取 $u=e_1$（雜訊旋轉不變，不失一般性）。把資料寫成 $Y=[\sqrt{1+\ell}\,g,\ Z]$，$g\in\R^n$ 是第一個座標，$Z\in\R^{n\times(d-1)}$ 是其餘座標，元素都是獨立的 $N(0,1)$。樣本共變異數分塊為

$$
S=\frac1n\begin{pmatrix}(1+\ell)\,g\T g&\sqrt{1+\ell}\,g\T Z\\ \sqrt{1+\ell}\,Z\T g&Z\T Z\end{pmatrix}.
$$

設 $\lambda$ 是 $S$ 的特徵值，但不是 $Z\T Z/n$ 的特徵值。由 Schur 補，

$$
\lambda=\frac{1+\ell}n\,g\T\Big[I_n+Z\big(n\lambda I-Z\T Z\big)^{-1}Z\T\Big]g .
$$

令 $M=ZZ\T/n$。由恆等式 $Z(n\lambda I-Z\T Z)^{-1}Z\T=(\lambda I-M)^{-1}M$，括號內等於 $\lambda(\lambda I-M)^{-1}$，兩邊消去 $\lambda$：

$$
1=(1+\ell)\,\frac1n\,g\T(\lambda I-M)^{-1}g .
$$

$g$ 與 $M$ 獨立，二次型會集中在跡上：

$$
\frac1n\,g\T(\lambda I-M)^{-1}g\ \to\ h(\lambda)=\lim\frac1n\tr(\lambda I-M)^{-1}.
$$

$h$ 是 $M$ 的極限譜的 Stieltjes 轉換，在 $\lambda>(1+\sqrt\gamma)^2$ 時滿足 Marchenko–Pastur 方程

$$
\lambda=\frac1h+\frac{\gamma}{1-h} .
$$

代入 $h=1/(1+\ell)$，$1-h=\ell/(1+\ell)$，

$$
\lambda=(1+\ell)+\frac{\gamma(1+\ell)}{\ell}=(1+\ell)\Big(1+\frac\gamma\ell\Big).
$$

這個解要落在雜訊範圍之外。對 $\ell$ 微分，$\lambda'(\ell)=1-\gamma/\ell^2$，在 $\ell=\sqrt\gamma$ 時 $\lambda$ 降到最低點 $(1+\sqrt\gamma)^2$，剛好是雜訊上緣。$\ell<\sqrt\gamma$ 代進去也會得到大於上緣的 $\lambda$，但那是假的解：在上緣以外，$h$ 從 $1/(1+\sqrt\gamma)$ 開始，隨 $\lambda$ 增加遞減到 0，所以 $h=1/(1+\ell)<1/(1+\sqrt\gamma)$，也就是 $\ell>\sqrt\gamma$。
:::

{{fig bbp | 每張資料 $n=1000$、$d=500$，門檻在紅色虛線 $\sqrt\gamma=0.71$。左：樣本特徵值的分布，訊號造成的特徵值掉在雜訊範圍外。中：最大特徵值，橘線是它的母體值。右：第一主成分與真方向的一致程度。}}

$\ell=1$ 時訊號變異和雜訊變異一樣大，已經超過門檻，但第一主成分與真方向的 $\cos^2$ 只有 {{v bbp.cos1:.2f}}（理論值 {{v bbp.tc1:.2f}}）。樣本特徵值也高估了母體值：理論上是 {{v bbp.tl1:.1f}}，母體值是 2。

式 [[eq:bbp]] 有兩個直接的用處：

- **估計需要多少影像。** 要讓強度 $\ell$ 的變化看得見，至少需要 $n>d/\ell^2$。強度減半，需要的影像變成四倍。
- **修正特徵值。** 樣本特徵值有系統性的高估，而且高估多少可以算出來，下一節就用它來收縮。

{{run bbp | 掃描尖峰強度的模擬}}

::: warn 門檻與上緣是兩個不同的量
$\sqrt\gamma$ 是**母體**訊號強度 $\ell$ 的門檻；$(1+\sqrt\gamma)^2$ 是**樣本**特徵值的雜訊上緣。拿樣本特徵值去和 $\sqrt\gamma$ 比，或拿母體強度去和 $(1+\sqrt\gamma)^2$ 比，都會得到錯誤的秩。兩者也都以雜訊變異 $\sigma^2=1$ 為單位，實際資料要先除以 $\sigma^2$。
:::

## 雜訊要先處理好 {#noise}

[[#rmt]]的門檻有一個前提：雜訊是白的，而且知道 $\sigma^2$。實際影像兩個條件都不成立。

### 有色雜訊會冒充主成分

冰與背景造成的雜訊在低頻比較強，相鄰像素的雜訊因此相關。設雜訊共變異數是 $\Sigma_\varepsilon$，純雜訊影像的母體主成分就是 $\Sigma_\varepsilon$ 的特徵向量。平移不變的雜訊，特徵向量是正弦與餘弦波，最強的是低頻波。於是 PCA 的前幾個主成分會是一片大尺度的明暗起伏，看起來很像真的結構變化。

解法是先估雜訊的功率譜 $\widehat S_\varepsilon(k)$，再把每個頻率除以 $\sqrt{\widehat S_\varepsilon(k)}$，稱為白化（whitening）。$\widehat S_\varepsilon$ 可以從沒有粒子的背景小圖估計，取它們週期圖的平均。

{{fig noise | 每張圖都是 2,500 張 $32\times32$ 影像的前 120 個樣本特徵值，紅線是白雜訊的上緣。左：純粹的有色雜訊。中：加上粒子。右：白化之後。}}

左圖完全沒有訊號，卻有 {{v noise.k0}} 個特徵值超過上緣。加入粒子之後變成 {{v noise.k1}} 個，光看這張圖分不出哪些是訊號。白化之後剩 {{v noise.k2}} 個，和雜訊之間有明顯的折點。

白化也會改變訊號：低頻被壓低，高頻被放大。主成分是在白化後的座標求得的，要看原本的樣子得乘回 $\sqrt{\widehat S_\varepsilon(k)}$。若影像已做 CTF 校正，雜訊也跟著改變，所以通常先白化再處理 CTF。

### 怎麼估 $\sigma^2$

式 [[eq:ppca]] 用尾端特徵值的平均估 $\sigma^2$。這在 $n\gg d$ 時沒問題，$\gamma$ 不小的時候會偏低，因為取的是散開之後比較小的那一端。

::: proof 用中位數修正
大部分特徵值來自雜訊，少數來自訊號。少數很大的值會拉高平均數，但幾乎不影響中位數。雜訊特徵值除以 $\sigma^2$ 之後服從式 [[eq:mp]]，設該分布的中位數為 $m_\gamma$，則

$$
\operatorname{median}(\lambda_1,\dots,\lambda_d)\approx\sigma^2m_\gamma
\quad\Rightarrow\quad
\widehat\sigma^2=\frac{\operatorname{median}(\lambda_j)}{m_\gamma} .
$$

$m_\gamma$ 沒有簡單的閉式，數值積分一次就能查到。張數少於維度時，樣本共變異數有一部分特徵值恰好是 0；$\gamma\ge2$ 時超過一半是 0，中位數失去作用，要改用非零特徵值的中位數。
:::

{{out noise}}

真值是 1。把最小的那八分之一特徵值取平均，得到 {{v noise.tail:.2f}}，把後半的特徵值取平均，得到 {{v noise.half:.2f}}，用 Marchenko–Pastur 分布的中位數修正後是 {{v noise.mp:.2f}}。$\sigma^2$ 低估一半，雜訊上緣也跟著低一半，會有上百個雜訊方向被當成訊號留下來。

有背景小圖的話，直接用背景像素的變異數最簡單。特徵值的估法可以用來核對：兩個數字差很多，往往代表白化沒做好，或影像裡還有沒考慮到的變化。

{{run noise | 有色雜訊、白化與 $\sigma^2$ 的估計}}

## 收縮：留下來的方向也要打折 {#shrink}

### 多留一個方向的代價

先假設子空間已知。把 $y=x+\varepsilon$ 投影到 $r$ 維子空間 $P_r$，

$$
\E\|P_ry-x\|^2=\underbrace{\|(I-P_r)x\|^2}_{\text{丟掉的訊號}}+\underbrace{r\sigma^2}_{\text{留下的雜訊}} .
$$ (eq:biasvar)

設訊號在四個方向上的能量是 $(9,4,0.2,0)$，$\sigma^2=1$。保留 1 到 4 個方向，誤差依序是 $5.2$、$2.2$、$3$、$4$。第三個方向確實有訊號，但能量 0.2 抵不過多帶進來的 1 單位雜訊，最好的秩是 2，不是 3。

所以「資料真正的秩」和「誤差最小的秩」是兩個不同的問題。前者問結構，後者問估計。

### 不必只在留與不留之間選

截斷對每個方向只給 0 或 1 的權重。允許權重是連續的，會更好。把訊號與雜訊寫成矩陣 $Y=X+\sigma E$，$Y=\sum_js_j\,l_ju_j\T$，考慮

$$
\widehat X=\sum_j\eta(s_j)\,l_ju_j\T .
$$

[-@gavish2017] 對平方損失求出最佳的 $\eta$。以 $\sqrt n\,\sigma$ 為單位，$\gamma=d/n$，

$$
\eta^*(s)=
\begin{cases}
\dfrac1s\sqrt{(s^2-\gamma-1)^2-4\gamma}, & s>1+\sqrt\gamma,\\
0, & s\le1+\sqrt\gamma .
\end{cases}
$$ (eq:shrink)

::: proof 最佳收縮函數從哪裡來
看單一訊號 $X=\theta\,ab\T$（$a,b$ 為單位向量），估計為 $\eta\,lu\T$。平方損失是

$$
\|\eta\,lu\T-\theta\,ab\T\|_F^2=\eta^2-2\eta\theta\,\langle l,a\rangle\langle u,b\rangle+\theta^2 .
$$

對 $\eta$ 最小化，$\eta^*=\theta\,\langle l,a\rangle\langle u,b\rangle$。奇異值估得再準也不夠，還要乘上兩側方向的準確度。

令 $\ell=\theta^2$。由式 [[eq:bbp]] 的對應結果，$\theta^4>\gamma$ 時

$$
s^2=(1+\theta^2)\Big(1+\frac{\gamma}{\theta^2}\Big),\quad
\langle u,b\rangle^2=\frac{\theta^4-\gamma}{\theta^4+\gamma\theta^2},\quad
\langle l,a\rangle^2=\frac{\theta^4-\gamma}{\theta^4+\theta^2}.
$$

所以

$$
\begin{aligned}
(\eta^*)^2&=\theta^2\cdot\frac{(\theta^4-\gamma)^2}{\theta^4(\theta^2+\gamma)(\theta^2+1)}\\
&=\frac{(\theta^4-\gamma)^2}{\theta^2(\theta^2+\gamma)(\theta^2+1)} .
\end{aligned}
$$

由 $s^2$ 的式子，$(1+\theta^2)(\theta^2+\gamma)=\theta^2s^2$，因此 $(\eta^*)^2=(\theta^4-\gamma)^2/(\theta^4s^2)$，即

$$
\eta^*=\frac1s\Big(\theta^2-\frac\gamma{\theta^2}\Big).
$$

再把 $\theta$ 換掉。由 $s^2-1-\gamma=\theta^2+\gamma/\theta^2$，平方後減去 $4\gamma$ 得 $(\theta^2-\gamma/\theta^2)^2$，開根號代入就是式 [[eq:shrink]]。多個訊號時，不同方向的交叉項在極限下消失，每個奇異值可以分開處理。
:::

{{fig shrink | 左：截斷與最佳收縮的差別，灰線是雜訊上緣 $1+\sqrt\gamma$。右：五個訊號方向的資料，比較不同做法的平方誤差。收縮的結果和已知真值的最佳權重幾乎重合。}}

資料的真秩是 5，截斷做得最好的卻是秩 {{v shrink.best}}，誤差 {{v shrink.hbest:.2f}}；硬留到秩 5，誤差反而升到 {{v shrink.hr:.2f}}。收縮不必選秩，誤差是 {{v shrink.sh:.2f}}，比最好的截斷再少 {{v shrink.gain:.0f}}%，而且離「知道真值才能算出的最佳權重」（{{v shrink.orc:.2f}}）很近。

::: detail 一定要截斷的話，切在哪裡
有時後續步驟需要固定的維度。[-@gavish2014] 指出，用同樣的平方損失，最佳的硬截斷點不是雜訊上緣 $1+\sqrt\gamma$，而要再高一些：

$$
s_\star(\gamma)=\sqrt{2(\gamma+1)+\frac{8\gamma}{(\gamma+1)+\sqrt{\gamma^2+14\gamma+1}}} .
$$

$\gamma=1$ 時，$s_\star=4/\sqrt3\approx2.31$，雜訊上緣則是 2。落在兩者之間的方向測得到訊號，但方向估得太差，整個留下來仍然得不償失。
:::

{{run shrink | 截斷與收縮的比較}}

## 降維幫了分類多少 {#cluster}

[[#distance]]說降維可以把距離公式裡的 $d$ 換成 $r$，現在可以驗證了。若影像來自 $K$ 個類別，平均影像是 $\mu_1,\dots,\mu_K$，比例是 $\pi_k$，那麼

$$
\Cov(y)=\sum_{k=1}^K\pi_k(\mu_k-\bar\mu)(\mu_k-\bar\mu)\T+\sigma^2I,\qquad \bar\mu=\sum_k\pi_k\mu_k .
$$

第一項的秩最多是 $K-1$，因為 $\sum_k\pi_k(\mu_k-\bar\mu)=0$。所有分類需要的資訊都落在前 $K-1$ 個母體主成分裡，其餘方向只有雜訊。

{{fig cluster | 五個類別、1,500 張 $48\times48$ 影像，先降到 $r$ 維再做 $k$-means。虛線是直接用全部 2,304 個像素。四次重複的平均。}}

SNR 為 0.15 時，用全部像素的正確率是 {{v cluster.all0_15:.2f}}，留 4 個主成分以上就到 {{v cluster.best0_15:.2f}}。五個類別正好需要 $K-1=4$ 維。只留 1 維會丟掉分類需要的資訊，正確率降到 {{v cluster.r10_15:.2f}}。

SNR 降到 0.06，最好的正確率只有 {{v cluster.best0_06:.2f}}，而且出現在 $r=2$，因為第 3、4 個方向已經弱到估不準。留太多維又會把雜訊放回來，$r=256$ 時已經接近不降維的結果。

這個實驗的影像都已經對齊。平面內旋轉與位移還沒處理時，每個類別會散成一整片，需要的維度遠大於 $K-1$，所以對齊、降維與分類通常要交替進行，見[[classification_2d]]。

{{run cluster | 主成分個數與分群正確率}}

## 把 CTF 放回來 {#ctf}

到目前為止，每張影像都直接觀測到 $x_i$。真實影像在 Fourier 空間乘上各自的 CTF（見[[image_formation]]）：

$$
y_i=h_i\circ x_i+\varepsilon_i ,
$$

這裡所有量都在 Fourier 空間，$\circ$ 是逐元素相乘。離焦不同的影像，在不同頻率丟失資訊。直接對 $y_i$ 做 PCA，前幾個主成分會反映 CTF 的差異。先逐張校正再做 PCA 也不理想，因為在 CTF 的零點附近，訊號已經不見，除回去只會放大雜訊。

可以改問：哪一個共變異數 $\Sigma$ 最能解釋所有影像？第 $i$ 張影像的殘差 $r_i=y_i-h_i\circ\mu$ 滿足

$$
\E[r_ir_i^*]=(h_ih_i\T)\circ\Sigma+\sigma^2I .
$$

對所有影像做最小平方：

$$
\widehat\Sigma=\argmin_\Sigma\ \sum_i\big\|r_ir_i^*-(h_ih_i\T)\circ\Sigma-\sigma^2I\big\|_F^2 .
$$

::: proof 逐元素求解
目標函數對 $\Sigma$ 的每個元素是分開的。看第 $(k,l)$ 個元素，記 $w_i=h_{ik}h_{il}$、$g_i=(r_ir_i^*-\sigma^2I)_{kl}$，問題是

$$
\min_{\Sigma_{kl}}\ \sum_i|g_i-w_i\Sigma_{kl}|^2 .
$$

這是沒有截距的簡單線性迴歸，正規方程式為 $\sum_iw_i(g_i-w_i\Sigma_{kl})=0$，所以

$$
\widehat\Sigma_{kl}=\frac{\sum_iw_ig_i}{\sum_iw_i^2}
=\frac{\sum_ih_{ik}h_{il}\,(r_ir_i^*-\sigma^2I)_{kl}}{\sum_ih_{ik}^2h_{il}^2} .
$$
:::

$$
\widehat\Sigma_{kl}=\frac{\sum_ih_{ik}h_{il}\,(r_ir_i^*-\sigma^2I)_{kl}}{\sum_ih_{ik}^2h_{il}^2} .
$$ (eq:covctf)

分子把每張影像的殘差外積扣掉雜訊共變異數，乘上兩個頻率的 CTF 再相加，看得清楚的影像權重大；分母是這些權重的平方和，補回總共看到多少。只要每一對頻率都有某些離焦看得到，$\Sigma_{kl}$ 就估得出來。

有了 $\widehat\Sigma$，每張影像的最佳線性估計是

$$
\widehat x_i=\mu+\widehat\Sigma H_i\big(H_i\widehat\Sigma H_i+\sigma^2I\big)^{-1}(y_i-H_i\mu),\qquad H_i=\diag(h_i).
$$

這就是共變異數 Wiener 濾波（covariance Wiener filtering，CWF）[@bhamre2016]。它和一般 Wiener 濾波的差別在於 $\widehat\Sigma$ 不是對角的：某個頻率被 CTF 抹掉時，可以用和它相關的其他頻率補回來。

式 [[eq:covctf]] 也是從有限張影像估出來的高維共變異數，[[#rmt]]的問題同樣會出現。它每個元素的分母不同，又減掉了雜訊項，不再是標準的樣本共變異數，所以下面的修正是近似：先把分子換到雜訊變成白雜訊的座標，丟掉落在 Marchenko–Pastur 上緣以內的特徵值，其餘的由式 [[eq:bbp]] 反推 $\ell$，再換回來。

{{fig cwf | 6,000 張影像、12 種離焦，乘上 CTF 後的訊號平均平方是雜訊變異的 0.4 倍。每一列是一張影像。未收縮的共變異數把雜訊當成訊號放大；收縮之後，結果接近使用真共變異數。}}

{{out cwf}}

表中的誤差以「全部猜平均影像」為 1。可以看出幾件事：

- 未收縮的共變異數在三種設定下，誤差都超過 1，比什麼都不做還糟。
- 資料少、雜訊大的時候（第一列），收縮後的共變異數（{{v cwf.s0:.2f}}）和只看功率譜的 Wiener 濾波（{{v cwf.d0:.2f}}）打成平手。多估計幾十萬個非對角元素，換不到好處。
- 影像變多、雜訊變小之後，差距才拉開（{{v cwf.s2:.2f}} 對 {{v cwf.d2:.2f}}）。

越複雜的模型需要越多資料才划算，這個取捨在後面的三維重建與異質性分析會一再出現。

{{run cwf | 共變異數估計、收縮與 Wiener 濾波}}

## 用旋轉對稱省下參數：steerable PCA {#steerable}

粒子落在冰上時，平面內的旋轉角是隨機的。某張影像出現的機率，和它轉了任意角度之後一樣。這個性質可以直接寫進 PCA：把每張影像的**所有**旋轉版本都當成資料。

這樣做看似讓資料多出無限倍，計算量也跟著爆增，但結構反而變簡單了。把影像寫成極座標的角向 Fourier 級數

$$
x(\rho,\theta)=\sum_{k=-\infty}^{\infty}c_k(\rho)\,e^{ik\theta} .
$$

::: proof 不同角頻率之間的共變異數為零
把影像轉 $\alpha$，$x(\rho,\theta-\alpha)$ 的係數變成 $c_k(\rho)e^{-ik\alpha}$。對 $\alpha\in[0,2\pi)$ 均勻平均，$k\ne0$ 的平均影像係數為 0，而共變異數是

$$
\begin{aligned}
\Cov\big(c_k(\rho),c_m(\rho')\big)
&=\frac1{2\pi}\int_0^{2\pi}\E\big[c_k(\rho)\overline{c_m(\rho')}\big]e^{-i(k-m)\alpha}\,d\alpha\\
&=\E\big[c_k(\rho)\overline{c_m(\rho')}\big]\,\mathbf 1\{k=m\} .
\end{aligned}
$$

所以共變異數算子依角頻率 $k$ 拆成一塊一塊，每塊只和半徑有關。第 $k$ 塊的特徵函數若是 $f(\rho)$，整張影像上的主成分就是 $f(\rho)e^{ik\theta}$。（$k=0$ 那一塊要先扣掉平均影像；其餘的平均在旋轉後是 0。）影像是實數，$k$ 與 $-k$ 的特徵值相同，合起來取 $f(\rho)e^{ik\theta}$ 的實部與虛部，得到一對實數主成分；$f$ 是實數時就是 $f(\rho)\cos k\theta$ 與 $f(\rho)\sin k\theta$。
:::

{{fig steerable | 300 張投影影像，各轉 36 個角度後的前 12 個主成分。$k$ 是角頻率，$\lambda$ 是特徵值。除了 $k=0$，主成分成對出現，兩張互為旋轉。}}

圖中的配對正是推導預測的樣子，每一對的特徵值相同。這帶來三個好處：

1. **旋轉不必內插。** 影像轉 $\alpha$，只要把第 $k$ 組係數乘上 $e^{-ik\alpha}$。
2. **計算量大減。** 一個 $L^2\times L^2$ 的特徵問題，換成約 $L$ 個 $L\times L$ 的小問題，複雜度由 $O(nL^4+L^6)$ 降到 $O(nL^3+L^4)$ [@zhao2016]。
3. **可以做旋轉不變的比較。** $|c_k|^2$ 不受旋轉影響，但丟掉了相位；雙頻譜（bispectrum）$c_{k_1}c_{k_2}\overline{c_{k_1+k_2}}$ 同樣不受旋轉影響，而且留住相對相位。[[classification_2d]]會用它找相近的影像。

實作時不會真的產生旋轉後的影像，而是把影像展開到 Fourier–Bessel 或類似的基底，直接在每個 $k$ 上做小型 PCA [@zhao2013]。每一塊各有自己的有效維度，所以 Marchenko–Pastur 上緣要逐塊計算。

{{run steerable | 旋轉增補資料的 PCA}}

### 用 ASPIRE 實跑

ASPIRE 把這一節和[[#ctf]]合在一起：影像先展開到 Fourier–Bessel 基底，再對每個角頻率解式 [[eq:covctf]] 的正規方程式，最後做 CWF。下面用它處理 2,000 張有 CTF 的影像，SNR 為 0.2。

{{code aspire_cwf}}

{{out aspire_cwf}}

{{fig aspire_cwf | ASPIRE 的 CWF。七種離焦，每一列是一張影像；乾淨影像沒有 CTF，兩種估計都已把 CTF 復原。}}

這裡不收縮的誤差是 {{v aspire_cwf.raw:.3f}}，收縮後是 {{v aspire_cwf.shr:.3f}}，幾乎一樣。[[#ctf]]的例子裡，不收縮卻讓誤差超過 1。主要的差別應該在有效的 $\gamma$（兩個例子的估計程序也不完全相同）：那個例子一次估 $576\times576$ 的共變異數，$\gamma\approx0.1$ 到 $0.2$；這裡 {{v aspire_cwf.count}} 個係數拆成 {{v aspire_cwf.blocks}} 塊，最大的一塊只有 {{v aspire_cwf.big}} 維，每塊的 $\gamma_k$ 都不到 0.01，樣本共變異數本來就準。旋轉對稱省下的參數，直接換成了估計的穩定度。

ASPIRE 的 `frobenius_norm` 收縮和前面自己寫的有一點不同。它除了由式 [[eq:bbp]] 反推 $\ell$，還乘上 $\langle\widehat u,u\rangle^2$，也就是把方向估不準的部分一起折扣掉；自己寫的版本只反推 $\ell$，相當於它的 `operator_norm`。

## 用矩陣結構省下參數：MPCA {#mpca}

另一種省參數的方式，是記得影像本來是矩陣。把影像拉成向量之後，模型就不知道哪些像素同列、同行；PCA 的一個方向有 $pq$ 個自由係數，得全部從資料學。

多線性主成分分析（multilinear PCA，MPCA）用兩組共用基底描述整批影像 [@ye2005; @hung2012]：

$$
X_i=M+AZ_iB\T+E_i,\qquad A\in\R^{p\times p_0},\ B\in\R^{q\times q_0},\ A\T A=I,\ B\T B=I .
$$ (eq:mpca)

$A$ 管影像的列方向，$B$ 管行方向，$Z_i\in\R^{p_0\times q_0}$ 是壓縮後的小影像。用 $\vec(AZB\T)=(B\otimes A)\vec(Z)$，MPCA 相當於在 PCA 中限制子空間必須長成 $B\otimes A$ 的樣子。

### 交替更新

最小化 $\sum_i\|X_i-\bar X-AZ_iB\T\|_F^2$。固定 $A,B$，最佳的 $Z_i=A\T(X_i-\bar X)B$。代回去，問題變成最大化

$$
\Phi(A,B)=\sum_i\|A\T(X_i-\bar X)B\|_F^2 .
$$

::: proof 固定一邊，另一邊是特徵值問題
令 $\widetilde X_i=X_i-\bar X$。固定 $B$，

$$
\begin{aligned}
\Phi(A,B)&=\sum_i\tr\big(A\T\widetilde X_iBB\T\widetilde X_i\T A\big)\\
&=\tr\Big(A\T\Big[\sum_i\widetilde X_iBB\T\widetilde X_i\T\Big]A\Big).
\end{aligned}
$$

這和[[#pca]]的第二種推導相同，最佳的 $A$ 是中括號內 $p\times p$ 矩陣的前 $p_0$ 個特徵向量。固定 $A$ 時同理，$B$ 是 $\sum_i\widetilde X_i\T AA\T\widetilde X_i$ 的前 $q_0$ 個特徵向量。

每一步都在固定另一邊的情況下取到最大值，所以 $\Phi$ 不會下降；$\Phi$ 又不超過 $\sum_i\|\widetilde X_i\|_F^2$，因此函數值收斂。這只保證收斂到駐點，不保證全域最佳。實務上從不加權的列、行共變異數出發，通常幾輪就穩定。
:::

{{steps mpca-steps | MPCA 的交替更新：60 張 $24\times24$ 影像，從隨機的 $B$ 開始}}

動畫裡，第一輪更新 $A$ 時用的是隨機的 $B$，所以列子空間還不準；但只要 $A$ 帶有一點訊號，接著更新的 $B$ 就明顯變好，第二輪回頭修正 $A$。

### 參數少了多少，代價是什麼

$k$ 維空間中的 $r$ 維子空間有 $r(k-r)$ 個自由參數。以模擬的設定 $p=q=24$、$p_0=q_0=4$、訊號秩 6 來算：

| 做法 | 自由參數 | 數量 |
|---|---|---|
| PCA，秩 6 | $r(pq-r)$ | {{v mpca.npar_pca}} |
| MPCA 後再做一次 PCA | $p_0(p-p_0)+q_0(q-q_0)+r(p_0q_0-r)$ | {{v mpca.npar_two}} |

MPCA 單獨使用時，保留的維度是 $p_0q_0=16$，比真正的秩 6 多，會多留雜訊。在小影像 $Z_i$ 上再做一次 PCA，可以把多餘的方向去掉。這就是[[lab_2sdr|兩階段降維（2SDR）]] [@chung2020] 的骨架。

{{fig mpca | 不同影像張數下的去雜訊誤差。灰色虛線是已知真子空間、直接投影時的誤差。}}

60 張影像時，兩階段的誤差是 {{v mpca.two60:.3f}}，PCA 是 {{v mpca.pca60:.3f}}，差 {{v mpca.ratio60:.1f}} 倍。影像增加之後，PCA 逐漸追上；MPCA 單獨使用則停在較高的水準，因為多留的 10 個方向一直帶著雜訊。

這個模擬的訊號完全符合式 [[eq:mpca]]，省參數的好處全部發揮出來。真實影像的主成分若像上一節那樣繞著圓轉，需要較多「列 × 行」的乘積才能表示，這時把 $p_0,q_0$ 取大一些，就能保住訊號。steerable PCA 與 MPCA 是兩種不同的結構假設，哪一種合適要看影像。MPCA 估計量的漸近分布與維度檢定，見[[lab_mpca]]。

{{run mpca | MPCA、PCA 與兩階段的比較}}

## 怎麼選秩 {#rank}

訓練殘差一定隨秩增加而下降，不能拿來選秩。常用的想法有三類。

### 用隨機矩陣理論判斷

把特徵值和雜訊上緣比較，超過的才留。這需要知道 $\sigma^2$。估法見[[#noise]]。

### 估計風險：SURE

想最小化的是 $\E\|\widehat x-x\|^2$，但 $x$ 未知。Stein 不偏風險估計（Stein's unbiased risk estimate，SURE）[@stein1981] 只用資料就能算出它：

$$
\operatorname{SURE}=\|f(y)-y\|^2+2\sigma^2\operatorname{div}f(y)-d\sigma^2,\qquad
\operatorname{div}f=\sum_{j=1}^d\frac{\partial f_j}{\partial y_j} .
$$ (eq:sure)

::: proof SURE 為什麼不偏
先看一維的 Stein 恆等式。設 $y\sim N(x,\sigma^2)$，密度 $\phi$ 滿足 $\phi'(y)=-\frac{y-x}{\sigma^2}\phi(y)$。分部積分，

$$
\begin{aligned}
\E[(y-x)f(y)]&=\int(y-x)f(y)\phi(y)\,dy\\
&=-\sigma^2\int f(y)\phi'(y)\,dy\\
&=\sigma^2\int f'(y)\phi(y)\,dy=\sigma^2\E[f'(y)] .
\end{aligned}
$$

多維時逐座標套用，$\E\langle y-x,f(y)\rangle=\sigma^2\E[\operatorname{div}f(y)]$。接著拆開風險：

$$
\begin{aligned}
\|f(y)-x\|^2&=\|f(y)-y\|^2+2\langle f(y)-y,\,y-x\rangle+\|y-x\|^2 .
\end{aligned}
$$

取期望值，

$$
\begin{aligned}
\E\langle f(y)-y,\,y-x\rangle&=\sigma^2\E[\operatorname{div}f(y)]-d\sigma^2,\\
\E\|y-x\|^2&=d\sigma^2 .
\end{aligned}
$$

合併後 $\E\|f(y)-x\|^2=\E\|f(y)-y\|^2+2\sigma^2\E[\operatorname{div}f(y)]-d\sigma^2$。這個推導要求 $f$ 弱可微且相關期望值有限。
:::

$\operatorname{div}f$ 可以想成自由度：$y$ 動一點，估計值跟著動多少。固定投影 $f(y)=Py$ 的散度是 $\tr(P)=r$。PCA 的投影由資料決定，$y$ 一動，子空間也跟著轉，自由度要多算這一部分。

對 $m\times n$ 資料矩陣的截斷 SVD，奇異值為 $s_1>s_2>\cdots$，且 $m\ge n$，散度有閉式解 [@candes2013]：

$$
\operatorname{div}f_r=(m-n)r+r^2+2\sum_{i=1}^r\sum_{j=r+1}^{n}\frac{s_i^2}{s_i^2-s_j^2} .
$$ (eq:df)

最後一項在保留與丟掉的奇異值很接近時會變得很大。這時資料稍微一動，子空間就大幅轉向，自由度自然高。

::: detail 和參數計數的關係
若 $s_i\gg s_j$，最後一項的每個分式趨近 1，總和趨近 $2r(n-r)$，於是

$$
\operatorname{div}f_r\to(m-n)r+r^2+2r(n-r)=r(m+n-r),
$$

正好是秩 $r$ 的 $m\times n$ 矩陣的參數個數。訊號與雜訊分得很開時，自由度等於參數個數；分不開時，自由度更大。每個分式都大於 1，所以參數計數永遠低估自由度。
:::

{{fig sure | $200\times60$ 的資料矩陣，真秩 4，60 次重複的平均。SURE 與真實損失幾乎重合；拿參數計數代替自由度，過了真秩以後就低估風險。}}

在秩 4，公式給的自由度是 {{v sure.df:.0f}}，用隨機方向的數值微分算出 {{v sure.num:.0f}}，參數計數則是 {{v sure.cnt}}。平均真實損失 {{v sure.r4:.0f}}，平均 SURE {{v sure.s4:.0f}}。

不偏指的是平均。單次資料的 SURE 與當次損失的差，標準差約 {{v sure.sd:.0f}}；訊號夠強時，各個秩之間的差距遠大於這個波動，60 次全都選到秩 4。訊號變弱以後，選到的秩會跟著晃動。

{{run sure | SURE 的公式、數值微分與真實損失}}

MPCA 的自由度也有類似的公式，2SDR 的第一階段就用它選 $(p_0,q_0)$ [@tu2019; @chung2020]。

### 比較模型：資訊準則

把 PPCA 看成一組候選模型，可以用 AIC 或 BIC 比較，罰項是參數個數。這要求模型寫對。真實影像的雜訊特徵值不會剛好全部相等，廣義資訊準則（generalized information criterion，GIC）[@konishi1996] 改用在模型寫錯時仍成立的罰項，[-@hung2022gic] 推導出它在高維 PCA 的形式。2SDR 的第二階段用的就是這個準則，細節見[[lab_2sdr]]。

::: detail GIC 的罰項長什麼樣子
設樣本特徵值為 $\widehat\delta_1>\widehat\delta_2>\cdots>\widehat\delta_m$。秩 $r$ 的模型把後面 $m-r$ 個特徵值換成平均，

$$
\log|\widehat\Sigma_r|=\sum_{j\le r}\log\widehat\delta_j+(m-r)\log\Big(\frac1{m-r}\sum_{j>r}\widehat\delta_j\Big),
$$

準則是 $\log|\widehat\Sigma_r|+\dfrac{\log n}{n}\,b_r$。一般 BIC 的 $b_r$ 是參數個數 $\binom r2+r(m-r)+r+1$。GIC 的 $b_r$ 改由資料決定：

$$
b_r=\binom r2+\sum_{j\le r}\sum_{l>r}\frac{\widehat\delta_l(\widehat\delta_j-\widehat\delta_r)}{\widehat\delta_r(\widehat\delta_j-\widehat\delta_l)}+r+\frac{\frac1{m-r}\sum_{l>r}\widehat\delta_l^2}{\big(\frac1{m-r}\sum_{l>r}\widehat\delta_l\big)^2} .
$$

這是 2SDR 論文的式 (1.9)，作者對原式的第二項做了小幅修改。最後一項由 Cauchy–Schwarz 不等式恆大於或等於 1，只有尾端特徵值全部相等時才等於 1，剛好回到「只有一個 $\sigma^2$」的簡單模型。
:::

| 方法 | 回答的問題 | 需要知道 |
|---|---|---|
| 雜訊上緣 | 哪些方向不像純雜訊 | $\sigma^2$、白雜訊 |
| SURE | 哪個秩的去雜訊誤差最小 | $\sigma^2$、常態雜訊 |
| AIC／BIC／GIC | 哪個模型最接近資料分布 | 概似函數 |
| 最佳收縮 | 不選秩，直接給權重 | $\sigma^2$、白雜訊 |

它們回答的問題不同，給出不同的秩並不矛盾。要去雜訊，用 SURE 或收縮；要談資料有幾個變化方向，用上緣或資訊準則。

## 找到的方向可靠嗎 {#stability}

選好秩之後，還要知道每個方向估得多準。兩個相近的特徵值特別麻煩。Davis–Kahan 定理給出上界：設 $\widehat\Sigma=\Sigma+\Delta$，$\Sigma$ 的第 $r$ 與第 $r+1$ 個特徵值有間距，則前 $r$ 維子空間的最大夾角滿足

$$
\sin\theta_{\max}(\widehat U_r,U_r)\le\frac{2\|\Delta\|_{\rm op}}{\lambda_r-\lambda_{r+1}} .
$$

分母是特徵值的間距。間距很小時，資料換一批，這兩個方向就會互相混合。steerable PCA 的成對主成分是極端的例子：特徵值相同，個別的方向沒有意義，有意義的是這兩個方向張成的平面。所以比較主成分時要比**子空間**，不要逐一比對向量。

::: proof 夾角的界從哪裡來
看 $r=1$。設 $\Sigma u=\lambda_1u$，$\widehat\Sigma\widehat u=\widehat\lambda_1\widehat u$，$P_\perp=I-uu\T$。對 $\widehat\Sigma\widehat u=\widehat\lambda_1\widehat u$ 左乘 $P_\perp$，用 $P_\perp\Sigma=\Sigma P_\perp$：

$$
\begin{aligned}
\Sigma P_\perp\widehat u+P_\perp\Delta\widehat u&=\widehat\lambda_1P_\perp\widehat u\\
(\widehat\lambda_1I-\Sigma)P_\perp\widehat u&=P_\perp\Delta\widehat u .
\end{aligned}
$$

在 $u$ 的正交補上，$\Sigma$ 的特徵值不超過 $\lambda_2$，所以當 $\widehat\lambda_1>\lambda_2$，

$$
(\widehat\lambda_1-\lambda_2)\,\|P_\perp\widehat u\|\le\|\Delta\|_{\rm op} .
$$

$\|P_\perp\widehat u\|=\sin\theta$。由 Weyl 不等式 $\widehat\lambda_1\ge\lambda_1-\|\Delta\|_{\rm op}$，

$$
\sin\theta\le\frac{\|\Delta\|_{\rm op}}{\lambda_1-\lambda_2-\|\Delta\|_{\rm op}} .
$$

最後這一式要求 $\|\Delta\|_{\rm op}<\lambda_1-\lambda_2$。若 $\|\Delta\|_{\rm op}\le(\lambda_1-\lambda_2)/2$，分母至少是間距的一半，得到 $\sin\theta\le2\|\Delta\|_{\rm op}/(\lambda_1-\lambda_2)$；若大於一半，右邊至少是 1，不等式自動成立。
:::

真實資料不知道 $\Sigma$，可以改用分半檢查：把影像隨機分兩半，各做一次 PCA，看第一半的第 $j$ 個方向有多少落在第二半的子空間裡。

{{fig split | 4,000 張影像分兩半，SNR 為 0.3。藍線不需要真值就能算；橘線是和乾淨影像的 60 維主子空間相比。}}

第 1 個主成分的分半一致程度是 {{v split.h1:.2f}}，第 10 個是 {{v split.h10:.2f}}，第 25 個是 {{v split.h25:.2f}}，和隨機方向的期望值 {{v split.rand:.2f}} 差不多。橘線需要真值，實際上看不到，但藍線降下來的位置和它相近，而且藍線比較低，因為兩半都有誤差。分半檢查因此偏保守，適合用來決定哪些主成分可以拿來解釋。

這個方法檢查的是隨機誤差。兩半影像若有相同的系統誤差，例如都沒校正離焦，錯誤的方向也會在兩半都出現。

{{run split | 分半檢查}}

## 主成分是什麼意思 {#meaning}

PCA 找到的是變異最大的方向，不管變異從哪裡來。粒子影像裡至少有這些來源：投影方向、平面內旋轉、位移、離焦、亮度、冰的厚度，最後才是構形。

位移特別容易認錯。影像移動一點點 $\delta=(\delta_1,\delta_2)$，

$$
x(r-\delta)\approx x(r)-\delta_1\frac{\partial x}{\partial r_1}(r)-\delta_2\frac{\partial x}{\partial r_2}(r) .
$$

右邊是平均影像加上兩個方向的線性組合。所以對不準的位移會產生兩個主成分，形狀是影像的偏微分：粒子一側亮、另一側暗。平面內旋轉同理，會產生對角度的偏微分。

下圖用同一個分子、同一個投影方向，每次只放進一種變化，再加上雜訊（SNR 0.2）。

{{fig images | 結構完全相同的影像，前兩個主成分反映的是位移、旋轉或離焦。右欄是主成分係數和真實參數的關係。}}

三種情況下，分子的構形都沒有改變，主成分卻清楚得很，前兩個係數與參數的相關係數（取絕對值較大的一個）是 {{v images.c0:.2f}}、{{v images.c1:.2f}} 和 {{v images.c2:.2f}}。位移的相關較低，是因為兩個主成分是水平與垂直位移的混合，每個係數各分到一部分。

因此，看到主成分之後先做這幾件事：

- 把係數對離焦、角度、位移、拍攝時間與所屬的顯微照片畫散布圖。相關很高的話，先從成像條件找原因。
- 看主成分影像像不像平均影像的偏微分。像的話，可能是還沒對齊。
- 做分半檢查，只在一半出現的方向不拿來解釋。

{{run images | 三種干擾來源的 PCA}}

::: info 二維影像的變異與三維結構的變異
對粒子影像做 PCA，得到的是二維影像的變化，投影方向通常占最大份。想知道分子本身怎麼動，要把投影算子放進模型，估計三維共變異數或三維主成分，見[[heterogeneity_continuous]]。
:::

## 非線性嵌入只適合拿來看 {#tsne}

降到幾十維之後，常會再用 t-SNE（t-distributed stochastic neighbor embedding）[@vandermaaten2008] 畫成平面圖。它先把高維距離轉成鄰居機率，

$$
p_{j\mid i}=\frac{\exp(-\|a_i-a_j\|^2/2\sigma_i^2)}{\sum_{k\ne i}\exp(-\|a_i-a_k\|^2/2\sigma_i^2)},\qquad p_{ij}=\frac{p_{j\mid i}+p_{i\mid j}}{2n},
$$

$\sigma_i$ 逐點調整，讓每個點的有效鄰居數等於使用者指定的 perplexity。平面座標 $b_i$ 也定義一組機率，用尾巴較重的 $t$ 分布，

$$
q_{ij}=\frac{(1+\|b_i-b_j\|^2)^{-1}}{\sum_{k\ne l}(1+\|b_k-b_l\|^2)^{-1}},
$$

再找 $b$ 使 $\mathrm{KL}(p\,\|\,q)=\sum_{i\ne j}p_{ij}\log(p_{ij}/q_{ij})$ 最小。

::: proof t-SNE 的梯度與它忽略的東西
令 $d_{ij}=\|b_i-b_j\|$、$w_{ij}=(1+d_{ij}^2)^{-1}$、$Z=\sum_{k\ne l}w_{kl}$，所以 $q_{ij}=w_{ij}/Z$。目標函數中和 $b$ 有關的部分是

$$
J=-\sum_{i\ne j}p_{ij}\log w_{ij}+\log Z .
$$

對平方距離微分，$\partial w_{ij}/\partial d_{ij}^2=-w_{ij}^2$，

$$
\frac{\partial J}{\partial d_{ij}^2}=p_{ij}w_{ij}-\frac{w_{ij}^2}{Z}=(p_{ij}-q_{ij})\,w_{ij} .
$$

每一對 $(i,j)$ 在總和中出現兩次，且 $\partial d_{ij}^2/\partial b_i=2(b_i-b_j)$，

$$
\frac{\partial J}{\partial b_i}=4\sum_j(p_{ij}-q_{ij})\,w_{ij}\,(b_i-b_j) .
$$

高維中離得遠的兩點，不論距離是 10 還是 100，$p_{ij}$ 都幾乎是 0，梯度看不出差別。遠距離的資訊在第一步就被丟掉了。
:::

{{fig tsne | 左邊兩張：同一批 40 維純雜訊，perplexity 不同，圖就不同。右邊兩張：三群資料中，綠色離得比橘色遠五倍；t-SNE 的圖看不出來，前兩個主成分看得出來。}}

由此可以知道哪些東西不能從圖上讀：

- **小團塊不一定是群。** perplexity 太小時，純雜訊也會聚成一小團一小團。
- **群與群的距離沒有意義。** 遠近五倍的差別在圖上消失了。
- **群的大小與疏密沒有意義。** $\sigma_i$ 會逐點調整，把密的地方拉開、疏的地方縮緊。

看到分開的小群，回到原本的係數空間量一次距離，換幾個 perplexity 和亂數種子重做，再去看那一群粒子的平均影像和離焦。分群也應該在降維後的係數上做，不要在 t-SNE 的平面座標上做。UMAP 的目標函數不同，但同樣以近鄰關係為主，讀圖時要有一樣的保留。

{{run tsne | t-SNE 的三種誤讀}}

## 接到軟體與後續章節 {#practice}

各套件把降維放在不同的位置：

- **EMAN2、SPIDER、IMAGIC**：多變量統計分析（multivariate statistical analysis，MSA），先做主成分，再用階層式分群或 $k$-means。
- **ASPIRE**：steerable PCA、CWF，以及用雙頻譜做的旋轉不變分類，用法見[[#steerable]]。
- **CryoSPARC、RELION**：二維分類本身不先做 PCA；三維變異分析則是帶投影模型的 PPCA。
- **AlignPCA-2D** [@alignpca2026]：先用 PCA 壓縮影像，再用歐氏距離對齊與分類。
- **2SDR／Pre-Pro**：用 MPCA 加 PCA 當前處理，見[[lab_2sdr]]。

常見的使用順序是：估背景雜訊並白化、處理 CTF、粗略置中、降維、選秩或收縮，再把係數交給分群。每一步的估計誤差都會帶到下一步。

{{flow dimred | 從影像到係數。白化與置中要在降維之前做，三種 PCA 的差別在用了哪一種結構。}}

::: key 這一章的重點
- 高維距離平方的標準差隨 $\sqrt d$ 增加。降維能幫忙分類，是因為把 $d$ 換成了 $r$。
- PCA 之前先白化。有色雜訊會產生看起來很真的主成分。
- 影像張數與像素數相當時，樣本特徵值有系統性的偏差，弱於 $\sqrt\gamma$ 的訊號完全看不見。
- 留下來的方向也要收縮，因為方向本身估得不準。
- 旋轉對稱（steerable PCA）與矩陣結構（MPCA）用不同的假設減少參數。假設符合影像時，少量資料就有好的估計。
- PCA 找的是變異，不是構形。位移、離焦與旋轉都會產生清楚的主成分。
:::

[[classification_2d]]會在這些座標上分群，並把還沒估準的平面內角度當成潛在變數一起處理。
