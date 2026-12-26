---
title: 統計、線代與最佳化工具箱
short: 統計與線代
subtitle: 這一頁只收後面真的會用到的工具。每一項給定義、一段推導、一個小例子，並標明用在哪一章。
formula: $p(\theta\mid y)\propto p(y\mid\theta)\,p(\theta)$
card: SVD、常態分布、概似與 Fisher 資訊、貝氏、KL、混合模型、高維現象、多重檢定、穩健統計、旋轉的均勻分布、最佳化，以及全站符號表。
---
低溫電顯的計算看起來很雜，背後的數學工具其實不多。影像是高維向量，投影是線性算子，雜訊是常態分布，姿態是旋轉群的元素，結構由最佳化求得。

第一次讀可以只看每節開頭，遇到後面章節引用時再回來看推導。頁尾的[[#symbols|符號表]]是全站共用的。

| 工具 | 主要用在 |
|---|---|
| SVD、投影、Kronecker 積 | [[dimension_reduction]]、[[reconstruction]]、[[lab_mpca]]、[[lab_2sdr]] |
| 多變量常態、貝氏 | [[likelihood]]、[[em_inference]]、[[refinement]] |
| 概似與 Fisher 資訊 | [[likelihood]]、[[preprocessing]] |
| 最小平方與脊迴歸 | [[reconstruction]]、[[refinement]] |
| KL、混合模型 | [[em_inference]]、[[classification_2d]]、[[heterogeneity_discrete]] |
| 集中與高維 | [[alignment_2d]]、[[dimension_reduction]]、[[resolution]] |
| 多重檢定 | [[particle_picking]]、[[resolution]] |
| 散度與穩健統計 | [[classification_2d]]、[[lab_gamma_sup]] |
| 旋轉與 Haar 分布 | [[orientation]]、[[alignment_2d]] |
| 最佳化 | [[reconstruction]]、[[refinement]]、[[heterogeneity_continuous]] |

## 矩陣：特徵分解、SVD 與投影 {#svd}

對稱矩陣 $S\in\R^{d\times d}$ 可以寫成 $S=U\Lambda U\T$，$U$ 的各行是互相垂直的特徵向量，$\Lambda$ 是實數特徵值構成的對角矩陣。共變異數矩陣的特徵值都不小於 0，因為 $u\T\Sigma u=\Var(u\T x)\ge0$。

任意矩陣 $X\in\R^{n\times d}$ 都有奇異值分解（singular value decomposition，SVD）：

$$
X=U D W\T=\sum_{j=1}^{r}s_j\,u_jw_j\T,\qquad s_1\ge s_2\ge\dots\ge s_r>0 .
$$ (eq:svd)

$u_j$ 互相正交，$w_j$ 也是。兩種分解的關係來自 $X\T X=WD^2W\T$：$w_j$ 是 $X\T X$ 的特徵向量，特徵值是 $s_j^2$。若 $X$ 的每一列是一張減過平均的影像，$X\T X/n$ 就是樣本共變異數，SVD 直接給出主成分分析（principal component analysis，PCA）。

### 正交投影

$Q\in\R^{d\times r}$ 的各行單範正交，$Q\T Q=I_r$。把 $x$ 投影到 $Q$ 張成的子空間，結果是 $P x=QQ\T x$。

::: proof 投影是最近點
子空間裡的點寫成 $Qc$。

$$
\begin{aligned}
\|x-Qc\|^2&=\|x\|^2-2c\T Q\T x+c\T Q\T Qc\\
&=\|x\|^2-2c\T Q\T x+\|c\|^2\\
&=\|x\|^2-\|Q\T x\|^2+\|c-Q\T x\|^2 .
\end{aligned}
$$

只有最後一項含 $c$，取 $c=Q\T x$ 時為 0。同時得到 $\|x\|^2=\|QQ\T x\|^2+\|x-QQ\T x\|^2$，也就是畢氏定理。
:::

由定義可檢查 $P^2=P$、$P\T=P$。這兩條性質合起來就是正交投影的特徵。數學上的投影和電顯的投影（沿射線積分）是兩回事：後者不是冪等的，連輸入與輸出的維度都不同。

### 低秩近似

Eckart–Young 定理 [@eckart1936]：在所有秩不超過 $r$ 的矩陣中，離 $X$ 最近的是只留前 $r$ 個奇異值的 $X_r$，誤差是捨去的部分，

$$
\min_{\rank(M)\le r}\|X-M\|_F^2=\|X-X_r\|_F^2=\sum_{j>r}s_j^2 .
$$ (eq:ey)

::: proof 為什麼是前 r 個
固定列空間的正交基底 $Q\in\R^{d\times r}$。每一列獨立地取最近點，所以最佳的 $M$ 是 $XQQ\T$，誤差是

$$
\|X-XQQ\T\|_F^2=\|X\|_F^2-\|XQ\|_F^2 .
$$

要讓 $\|XQ\|_F^2$ 最大。代入 SVD，

$$
\|XQ\|_F^2=\tr(Q\T WD^2W\T Q)=\sum_js_j^2\,a_j,\qquad a_j=\|Q\T w_j\|^2 .
$$

$a_j$ 是單位向量投影後的長度平方，所以 $0\le a_j\le1$；把 $w_j$ 補成 $\R^d$ 的完整基底，$\sum_ja_j=\|Q\|_F^2=r$。在這兩個限制下，最好是把權重 1 放在最大的 $r$ 個 $s_j^2$ 上，也就是 $Q=(w_1,\dots,w_r)$。最大值是 $\sum_{j\le r}s_j^2$，誤差是其餘的和。
:::

{{fig svd | 600 張 32×32 的乾淨投影影像。左：樣本特徵值，注意縱軸是對數。右：同一張影像用 5、20、60 個方向重建。}}

{{out svd}}

影像有 1,024 個像素，只用 60 個方向，誤差就降到總變異的 {{v svd.e60:.2%}}。這是能夠降維的原因：同一個分子的投影彼此高度相關。加入雜訊之後該留幾個方向，是[[dimension_reduction]]的主題。

{{run svd | 低秩近似與 vec 恆等式}}

### Kronecker 積與 vec

影像本來是矩陣，拉直成向量會丟掉列與行的結構。$\operatorname{vec}(M)$ 把 $M$ 的各行由左到右疊成一個長向量。$B\otimes A$ 是把 $B$ 的每個元素 $b_{ij}$ 換成區塊 $b_{ij}A$。兩者由一條恆等式連在一起：

$$
\operatorname{vec}(AMB\T)=(B\otimes A)\operatorname{vec}(M) .
$$ (eq:kron)

::: proof 逐行檢查
$AMB\T$ 的第 $j$ 行是 $AM$ 乘上 $B\T$ 的第 $j$ 行，後者是 $B$ 的第 $j$ 列轉置：

$$
(AMB\T)_{:,j}=AM(B_{j,:})\T=\sum_lb_{jl}\,A\,M_{:,l} .
$$

右邊正是區塊矩陣 $[b_{j1}A,\,b_{j2}A,\dots]$ 乘上 $\operatorname{vec}(M)$，也就是 $B\otimes A$ 的第 $j$ 個區塊列。對所有 $j$ 疊起來即得。
:::

常用的推論是 $(B\otimes A)(D\otimes C)=(BD)\otimes(AC)$，只要尺寸相容。若 $A,B$ 對稱，特徵向量分別是 $u_i,v_j$，那麼 $v_j\otimes u_i$ 是 $B\otimes A$ 的特徵向量，特徵值相乘。

算一次大小就知道它有什麼用。$64\times64$ 的影像拉直後有 4,096 維，對稱的共變異數有約 839 萬個自由參數。若假設 $\Sigma=\Sigma_2\otimes\Sigma_1$，兩個 $64\times64$ 的矩陣總共只有 4,160 個。[[lab_mpca]]與[[lab_2sdr]]用這個結構節省參數，代價是假設列方向與行方向的變動可以分離。

## 多變量常態分布 {#normal}

$\Sigma$ 正定時，$y\sim N(\mu,\Sigma)$ 的密度是

$$
p(y)=(2\pi)^{-d/2}|\Sigma|^{-1/2}\exp\Big\{-\tfrac12(y-\mu)\T\Sigma^{-1}(y-\mu)\Big\} .
$$ (eq:mvn)

線性變換後仍是常態：$Ay+b\sim N(A\mu+b,A\Sigma A\T)$。因此任何一部分座標的**邊際**分布也是常態，只要取出對應的平均與共變異數區塊即可。不相關的聯合常態變數也互相獨立，因為共變異數為 0 時密度會分解成乘積。

**條件**分布需要多算一步。把向量分成兩段，

$$
\begin{pmatrix}x\\y\end{pmatrix}\sim N\Big(\begin{pmatrix}\mu_x\\\mu_y\end{pmatrix},\begin{pmatrix}\Sigma_{xx}&\Sigma_{xy}\\\Sigma_{yx}&\Sigma_{yy}\end{pmatrix}\Big),
$$

看到 $y$ 之後，

$$
x\mid y\ \sim\ N\big(\mu_x+\Sigma_{xy}\Sigma_{yy}^{-1}(y-\mu_y),\ \ \Sigma_{xx}-\Sigma_{xy}\Sigma_{yy}^{-1}\Sigma_{yx}\big) .
$$ (eq:cond)

::: proof 減去能被 y 解釋的部分
令 $B=\Sigma_{xy}\Sigma_{yy}^{-1}$，$e=x-By$。

$$
\Cov(e,y)=\Sigma_{xy}-B\Sigma_{yy}=0 .
$$

$(e,y)$ 是聯合常態，不相關就獨立。所以已知 $y$ 時，$e$ 的分布不變：平均是 $\mu_x-B\mu_y$，共變異數是

$$
\begin{aligned}
\Cov(e)&=\Sigma_{xx}-B\Sigma_{yx}-\Sigma_{xy}B\T+B\Sigma_{yy}B\T\\
&=\Sigma_{xx}-\Sigma_{xy}\Sigma_{yy}^{-1}\Sigma_{yx} ,
\end{aligned}
$$

後三項大小相同，兩負一正。最後 $x=e+By$，$y$ 已知時 $By$ 是常數，加回平均即得。
:::

公式假設 $\Sigma_{yy}$ 可逆。條件平均是 $y$ 的一次函數，條件共變異數與 $y$ 的值無關。套用到 $y=x+\varepsilon$，$x\sim N(0,\tau^2)$ 與 $\varepsilon\sim N(0,\sigma^2)$ 互相獨立：$\Sigma_{xy}=\tau^2$、$\Sigma_{yy}=\tau^2+\sigma^2$，

$$
\E[x\mid y]=\frac{\tau^2}{\tau^2+\sigma^2}\,y,\qquad\Var(x\mid y)=\frac{\tau^2\sigma^2}{\tau^2+\sigma^2} .
$$ (eq:shrink)

這就是一個頻率上的 Wiener 濾波。觀測值要往 0 縮，縮多少由訊號與雜訊的比例決定。

{{fig condnorm | 左：$(x,y)$ 的樣本，橫線是觀測到 $y=1.5$，虛線是條件平均。右：看到 $y$ 之前與之後的分布，直方圖是 $y$ 接近 1.5 的樣本。}}

{{out condnorm}}

{{run condnorm | 條件分布的公式與抽樣}}

## 概似與 Fisher 資訊 {#fisher}

資料 $y_1,\dots,y_n$ 獨立，密度是 $p(y\mid\theta)$。把資料固定，看成 $\theta$ 的函數，$\ell(\theta)=\sum_i\log p(y_i\mid\theta)$ 就是對數概似，讓它最大的 $\theta$ 就是最大概似估計（maximum likelihood estimator，MLE）。

對數概似的斜率叫分數函數（score），$u(\theta)=\nabla_\theta\log p(y\mid\theta)$。

::: proof 分數函數的平均是 0，變異數等於曲率
假設可以把微分移進積分，且密度的支撐集不隨 $\theta$ 改變。對 $\int p(y\mid\theta)\,dy=1$ 微分，

$$
0=\int\nabla p\,dy=\int(\nabla\log p)\,p\,dy=\E_\theta[u] .
$$

再微分一次，

$$
0=\int(\nabla^2\log p)\,p\,dy+\int(\nabla\log p)(\nabla\log p)\T p\,dy .
$$

所以 $\E_\theta[uu\T]=-\E_\theta[\nabla^2\log p]$。
:::

這個矩陣叫 Fisher 資訊，

$$
I(\theta)=\Cov_\theta(u)=-\E_\theta[\nabla_\theta^2\log p(y\mid\theta)] .
$$ (eq:info)

$n$ 筆獨立資料的資訊是 $nI(\theta)$。概似曲線越尖，資訊越大，參數也越容易估計。這個直覺有一個精確版本。

::: thm Cramér–Rao 下界
在上述正則條件下，任何不偏估計量 $\widehat\theta$ 都滿足 $\Cov(\widehat\theta)\succeq\frac1nI(\theta)^{-1}$。
:::

::: proof 由 Cauchy–Schwarz 得到
先看純量。令 $U=\nabla_\theta\ell(\theta)$，$\E U=0$、$\Var U=nI$。不偏表示 $\int\widehat\theta(y)\,p(y\mid\theta)\,dy=\theta$，兩邊對 $\theta$ 微分，

$$
1=\int\widehat\theta\,(\nabla\log p)\,p\,dy=\E[\widehat\theta\,U]=\Cov(\widehat\theta,U) .
$$

Cauchy–Schwarz 給出 $1=\Cov(\widehat\theta,U)^2\le\Var(\widehat\theta)\cdot nI$。

多維時，對任意向量 $a$，用 $a\T\widehat\theta$ 與 $b\T U$ 重做一次，$\Cov(a\T\widehat\theta,b\T U)=a\T b$，因此 $(a\T b)^2\le a\T\Cov(\widehat\theta)a\cdot b\T(nI)b$。取 $b=(nI)^{-1}a$，得到 $a\T\Cov(\widehat\theta)a\ge a\T(nI)^{-1}a$。
:::

模型正確、參數可識別、Fisher 資訊可逆，而且概似夠平滑時，MLE 在大樣本下達到這個下界：共變異數約為 $I(\theta)^{-1}/n$。下面拿兩種資料比較三種位置估計量。

{{fig fisher | 左：常態資料的對數概似，樣本數變成四倍，曲率也變成四倍。右：40 筆資料時，三種估計的變異數乘上 $n$，虛線是下界。}}

{{out fisher}}

常態資料的平均數恰好達到下界。中位數的變異數大約多一半，樣本很大時的理論值是 $\pi/2$ 倍。換成厚尾的 $t(3)$ 分布，乘上筆數 $n$ 之後的變異數，平均數是 {{v fisher.tm:.2f}}，中位數反而只有 {{v fisher.td:.2f}}。沒有哪個統計量永遠最好，要看雜訊的分布。

{{run fisher | 三種估計量與下界}}

[[likelihood]]用 Fisher 資訊計算角度與位移的精度極限，[[preprocessing]]用它說明離焦能估得多準。

### 可識別性

有時候問題更根本：不同的參數產生完全相同的資料分布，再多資料也分不出來。這叫**不可識別**（non-identifiable）。若參數可以連續地移動而分布不變，Fisher 資訊會是奇異的，下界無限大；若只有幾個分開的參數值互相混淆，例如鏡像，每一點附近的 Fisher 資訊仍然正常，從下界看不出問題。低溫電顯有兩個無法避免的例子。

::: proof 整體旋轉與鏡像無法識別
投影定義為 $(P_RV)(x,y)=\int V(R\T(x,y,z)\T)\,dz$。

**整體旋轉。** 取任意旋轉 $Q$，令 $V'(r)=V(Q\T r)$，$R'=RQ\T$。則

$$
V'(R'^{\mathsf T}r)=V(Q\T QR\T r)=V(R\T r) ,
$$

兩組 $(V,R)$ 與 $(V',R')$ 的投影完全相同。

**鏡像。** 取 $J=\operatorname{diag}(1,1,-1)$，$V'(r)=V(Jr)$，$R'=JRJ$，它仍是行列式為 1 的旋轉。則

$$
V'(R'^{\mathsf T}r)=V(J\,JR\T J\,r)=V(R\T Jr) .
$$

$Jr$ 只把 $z$ 變號，沿 $z$ 積分後結果不變。
:::

所以由投影影像得到的結構，方向是任意的，左右手性也無法只靠投影決定。這也表示比較兩個重建結果之前，必須先對齊。

## 貝氏定理與共軛先驗 {#bayes}

把參數也當成隨機變數，先驗是 $p(\theta)$。看到資料後，

$$
p(\theta\mid y)=\frac{p(y\mid\theta)\,p(\theta)}{p(y)}\ \propto\ \text{概似}\times\text{先驗} .
$$ (eq:bayes)

分母與 $\theta$ 無關，只負責讓總和為 1，但它就是邊際概似，比較模型時很重要。

若後驗分布與先驗屬於同一族，稱為共軛（conjugate），更新只需要改參數。

::: proof 常態平均的後驗分布
$y_i\mid\theta\sim N(\theta,\sigma^2)$，$\theta\sim N(m_0,\tau^2)$。取對數，只留下含 $\theta$ 的項：

$$
\begin{aligned}
\log p(\theta\mid y)&=-\frac1{2\sigma^2}\sum_i(y_i-\theta)^2-\frac1{2\tau^2}(\theta-m_0)^2+c\\
&=-\frac12\Big(\frac n{\sigma^2}+\frac1{\tau^2}\Big)\theta^2+\Big(\frac{n\bar y}{\sigma^2}+\frac{m_0}{\tau^2}\Big)\theta+c' .
\end{aligned}
$$

這是 $\theta$ 的二次式，所以後驗是常態。二次項係數給出精度（變異數的倒數），一次項除以精度給出平均：

$$
\frac1{v_n}=\frac n{\sigma^2}+\frac1{\tau^2},\qquad
m_n=v_n\Big(\frac{n\bar y}{\sigma^2}+\frac{m_0}{\tau^2}\Big) .
$$
:::

**精度相加，平均用精度加權。** 這句話涵蓋了 Wiener 濾波、三維重建的分母，以及 RELION 的 $1/\tau^2$ 項。取 $\sigma^2=4$、$\tau^2=1$、$m_0=0$，觀測 4 筆平均為 3。資料的精度是 $4/4=1$，先驗的精度也是 1，後驗平均是 1.5，變異數是 0.5。

其他用得到的共軛組合：

| 資料 | 參數的先驗 | 後驗 |
|---|---|---|
| 各類別的次數 $n_k$ | $\pi\sim\mathrm{Dirichlet}(\alpha_k)$ | $\mathrm{Dirichlet}(\alpha_k+n_k)$ |
| 平均已知的常態，殘差平方和 $s$ | $\sigma^2\sim\mathrm{InvGamma}(a,b)$ | $\mathrm{InvGamma}(a+\frac n2,\,b+\frac s2)$ |

Dirichlet 的 $\alpha_k$ 像是「事先看過幾筆」，可以防止小類別的比例變成 0。

報告後驗分布的方式有兩種。後驗平均讓平方誤差的期望值最小；最大後驗機率（maximum a posteriori，MAP）是後驗密度的最高點。常態時兩者相同，多峰時可能差很遠。

## 最小平方與脊迴歸 {#ridge}

線性模型 $y=A\beta+\varepsilon$，$\varepsilon\sim N(0,\sigma^2I)$。MLE 就是最小平方解。展開 $\|y-A\beta\|^2$ 並微分，得到正規方程式 $A\T A\beta=A\T y$，$A$ 的各行線性獨立時

$$
\widehat\beta=(A\T A)^{-1}A\T y,\qquad\Cov(\widehat\beta)=\sigma^2(A\T A)^{-1} .
$$

用 SVD $A=UDW\T$ 看，$\widehat\beta=\sum_j\frac{u_j\T y}{s_j}w_j$，每個方向的變異數是 $\sigma^2/s_j^2$。奇異值小的方向，雜訊被放大。CTF 的零點、缺少的投影方向與高頻都屬於這種情形。

脊迴歸（ridge regression）[@hoerl1970] 加上懲罰 $\lambda\|\beta\|^2$：

$$
\widehat\beta_\lambda=(A\T A+\lambda I)^{-1}A\T y=\sum_j\frac{s_j^2}{s_j^2+\lambda}\cdot\frac{u_j\T y}{s_j}\,w_j .
$$ (eq:ridge)

多出來的係數介於 0 與 1：奇異值大的方向幾乎不變，小的方向被壓低。

::: proof 偏差、變異數與最佳的 λ
令 $\beta_j=w_j\T\beta$，$u_j\T y=s_j\beta_j+\eta_j$，$\eta_j\sim N(0,\sigma^2)$。第 $j$ 個座標的估計是 $\frac{s_j}{s_j^2+\lambda}(s_j\beta_j+\eta_j)$，誤差是

$$
\frac{s_j^2\beta_j+s_j\eta_j}{s_j^2+\lambda}-\beta_j=\frac{-\lambda\beta_j+s_j\eta_j}{s_j^2+\lambda} .
$$

取平方的期望值，

$$
\mathrm{MSE}_j(\lambda)=\underbrace{\frac{\lambda^2\beta_j^2}{(s_j^2+\lambda)^2}}_{\text{偏差平方}}+\underbrace{\frac{\sigma^2s_j^2}{(s_j^2+\lambda)^2}}_{\text{變異數}} .
$$

對 $\lambda$ 微分，

$$
\frac{d}{d\lambda}\mathrm{MSE}_j=\frac{2s_j^2(\lambda\beta_j^2-\sigma^2)}{(s_j^2+\lambda)^3} ,
$$

在 $\lambda=\sigma^2/\beta_j^2$ 時為 0。懲罰的大小應該是雜訊變異數除以訊號的功率。
:::

從貝氏的角度，脊迴歸就是先驗 $\beta\sim N(0,\tau^2I)$ 的 MAP，$\lambda=\sigma^2/\tau^2$。若每個方向的訊號功率不同，就讓 $\lambda$ 隨方向改變，這正是[[em_inference]]中隨頻率改變的 $\tau^2$。

{{fig ridge | 去模糊的例子：每個觀測是真值的局部加權平均。左：誤差隨 $\lambda$ 的變化。右：同一筆資料用三種 $\lambda$ 還原。}}

{{out ridge}}

矩陣可逆，最小平方解在數學上存在，但期望誤差高達數百萬，真值本身的平方和只有 {{v ridge.b0:.1f}}。加上適當的 $\lambda$，誤差降到 {{v ridge.mse:.2f}}。這個最佳 $\lambda$ 用到了真值；實際上要用交叉驗證或先驗估計。

{{run ridge | 脊迴歸與 scikit-learn 對照}}

## KL 散度與 Jensen 不等式 {#kl}

兩個分布的差異常用 Kullback–Leibler 散度 [@kullback1951] 衡量：

$$
\mathrm{KL}(p\,\|\,q)=\E_p\Big[\log\frac{p(x)}{q(x)}\Big] .
$$ (eq:kl)

::: proof KL 散度不小於 0
Jensen 不等式說，凹函數 $\varphi$ 滿足 $\E\varphi(X)\le\varphi(\E X)$。理由是凹函數在 $\E X$ 處的切線在函數上方：$\varphi(x)\le\varphi(\E X)+c\,(x-\E X)$，兩邊取期望值即得。

對數是凹函數，

$$
-\mathrm{KL}(p\,\|\,q)=\E_p\log\frac qp\le\log\E_p\frac qp=\log\int_{p>0}q\,dx\le\log1=0 .
$$

對數是嚴格凹的，等號只在 $q/p$ 為常數時成立，也就是 $p=q$。
:::

三個常用的事實：

- **最大概似就是最小化 KL。** $\frac1n\ell(\theta)\to\E_p\log q_\theta=-\mathrm{KL}(p\|q_\theta)+\text{常數}$。模型錯誤時，只要最近的模型存在而且唯一、上面的收斂對 $\theta$ 是均勻的，MLE 就會收斂到 KL 意義下最近的模型。
- **共變異數相同的兩個常態**，$\mathrm{KL}=\frac12(\mu_1-\mu_2)\T\Sigma^{-1}(\mu_1-\mu_2)$。兩個結構能不能由影像分辨，看的就是白化後的距離平方，另外再乘上影像張數。
- **它不對稱。** $\mathrm{KL}(p\|q)$ 在 $p$ 有質量而 $q$ 沒有的地方代價極大，所以 $q$ 會攤開蓋住整個 $p$；反過來 $\mathrm{KL}(q\|p)$ 讓 $q$ 縮進某一個峰。

{{fig kl | 用一個常態分布近似雙峰分布，兩個方向的 KL 得到不同答案。}}

{{out kl}}

EM 與變分推論最佳化的是後一種方向，見[[em_inference]]。姿態或構形的後驗分布有兩個峰時，單一常態的變分近似可能只報告其中一個，而且顯得很有把握。

{{run kl | 兩個方向的 KL}}

## 混合模型與 k-means {#mixture}

混合模型假設每筆資料先抽類別 $z_i$，再由該類別產生：

$$
p(y)=\sum_{k=1}^K\pi_k\,N(y;\mu_k,\Sigma_k),\qquad\sum_k\pi_k=1 .
$$ (eq:gmm)

看到 $y$ 之後，它屬於第 $k$ 類的機率由貝氏定理得到，$w_k(y)=\pi_kN(y;\mu_k,\Sigma_k)/p(y)$。

$k$-means [@lloyd1982] 沒有機率模型，只最小化 $\sum_i\|y_i-\mu_{z_i}\|^2$，交替做兩件事：把每筆資料分給最近的中心，把中心改成該群的平均。兩步都不會讓目標變大，而分法只有有限種，所以一定會停，但可能停在局部最小值。

::: proof k-means 是混合模型的極限
令 $\Sigma_k=\sigma^2I$。

$$
w_k(y)=\frac{\pi_ke^{-\|y-\mu_k\|^2/2\sigma^2}}{\sum_j\pi_je^{-\|y-\mu_j\|^2/2\sigma^2}} .
$$

設 $k^*$ 是最近的中心，而且只有一個。分子分母同除以第 $k^*$ 項，其餘各項是 $\frac{\pi_j}{\pi_{k^*}}\exp\{-(\|y-\mu_j\|^2-\|y-\mu_{k^*}\|^2)/2\sigma^2\}$，$\sigma\to0$ 時趨近 0。所以 $w_{k^*}\to1$，比例也不再有影響。
:::

由此看出 $k$-means 隱含的假設：各群是球形、變異數相同，而且分派時不管各群的比例。所以群的大小懸殊時，它常把大群切開、把小群併掉。

{{fig mixture | 同一批資料分成兩群。標題的數字是和真實類別的調整後 Rand 指數（adjusted Rand index，ARI），1 是完全一致，隨機約為 0。}}

{{out mixture}}

一大一小時，高斯混合好得多，因為它能學到每群的大小與比例。細長的例子則兩者都失敗，一致度是 0。

第二個失敗不是模型的問題。scikit-learn 預設用 $k$-means 的結果當起點，而 $k$-means 把長條攔腰切開，EM 就停在那個局部最大值。改用隨機起點 20 次、取概似最高的解，每筆的平均對數概似由 {{v mixture.la:.2f}} 升到 {{v mixture.lb:.2f}}，一致度變成 {{v mixture.gb:.2f}}。概似能指出哪一個解比較好，前提是真的試過好的起點。

高斯混合的代價是參數：$d$ 維的完整共變異數每群有 $d(d+1)/2$ 個，影像資料不可能直接估計，要先降維或限制 $\Sigma_k$ 的形狀。

{{run mixture | scikit-learn 的兩種分群}}

EM 的完整推導與局部最大的問題見[[em_inference]]，實際的二維分類見[[classification_2d]]。

## 大數法則與集中不等式 {#concentration}

$X_1,\dots,X_n$ 獨立同分布，平均 $\mu$，變異數 $\sigma^2$。樣本平均的變異數是 $\sigma^2/n$。由 Chebyshev 不等式，

$$
P(|\bar X-\mu|>t)\le\frac{\sigma^2}{nt^2}\to0 .
$$

這就是弱大數法則，也是平均能壓低雜訊的理由。10,000 張影像平均，雜訊的標準差降為 1/100，前提是影像已經對齊。

Chebyshev 太鬆。常態變數的尾巴小得多：

::: proof 指數型的尾機率
$Z\sim N(0,\sigma^2/n)$。對任何 $\lambda>0$，由 Markov 不等式，

$$
P(Z>t)=P(e^{\lambda Z}>e^{\lambda t})\le e^{-\lambda t}\E e^{\lambda Z}=\exp\Big\{-\lambda t+\frac{\lambda^2\sigma^2}{2n}\Big\} .
$$

指數對 $\lambda$ 是二次式，最小值在 $\lambda=nt/\sigma^2$，代回去得到 $P(Z>t)\le e^{-nt^2/2\sigma^2}$。
:::

有界的變數也有同樣形式的界。它的用處在於同時考慮很多個事件。$m$ 個標準常態變數中有任何一個超過 $t$ 的機率，不大於 $m\,e^{-t^2/2}$；要讓它小於 $\alpha$，取 $t=\sqrt{2\log(m/\alpha)}$。搜尋一百萬個位置，取 $\alpha=0.05$，門檻只從單一位置的約 2.4 提高到約 5.8。門檻隨 $\sqrt{\log m}$ 增加，這是模板比對還可行的原因。

## 高維空間的直覺 {#highdim}

影像是幾千到幾萬維的點，二維、三維的直覺在這裡常常不對。令 $\varepsilon\sim N(0,I_d)$。

- **長度幾乎固定。** $\|\varepsilon\|^2$ 的平均是 $d$，標準差是 $\sqrt{2d}$，相對起伏是 $\sqrt{2/d}$。點集中在半徑 $\sqrt d$ 的薄殼上，而不是中心附近。
- **獨立的方向幾乎垂直。** 兩個獨立向量的夾角餘弦約是 $N(0,1/d)$。
- **所有距離都差不多。** $\|\varepsilon_1-\varepsilon_2\|^2$ 集中在 $2d$，最近的鄰居不比最遠的近多少。

{{fig highdim | 左、中：不同維度的長度與夾角，縱軸是對數。右：真共變異數是單位矩陣，樣本特徵值卻散開。}}

{{out highdim}}

這些現象不表示高維資料分不開，要看拿什麼來比。

::: proof 和中心比，還是和另一張影像比
兩個類別的中心相差 $\delta$，$y=\mu_1+\sigma\varepsilon$。

**和已知的中心比。** 令 $v=\mu_2-\mu_1$，$\|v\|=\delta$，

$$
\|y-\mu_2\|^2-\|y-\mu_1\|^2=\|\sigma\varepsilon-v\|^2-\|\sigma\varepsilon\|^2=\delta^2-2\sigma\langle\varepsilon,v\rangle\ \sim\ N(\delta^2,4\sigma^2\delta^2) .
$$

判斷正確的機率是 $\Phi(\delta/2\sigma)$，和維度無關。

**和另一張雜訊影像比。** 同類的兩張影像 $\|y-y'\|^2=\sigma^2\|\varepsilon-\varepsilon'\|^2$，平均 $2d\sigma^2$，標準差 $\sigma^2\sqrt{8d}$。不同類的平均多了 $\delta^2$。要看出這個差距，需要 $\delta^2/\sigma^2$ 至少和 $\sqrt{8d}$ 同一個量級。
:::

$d=4096$、$\delta/\sigma=5$ 時，前者的正確率是 {{v highdim.a1:.3f}}，後者只有 {{v highdim.a2:.3f}}，接近猜測。所以單張影像直接找最近鄰居很難成功，先平均出類中心，或先降到訊號所在的低維空間，效果會好很多。

右圖是另一個現象。$d/n=0.5$ 時，真特徵值全是 1，樣本特徵值卻從 {{v highdim.lo:.2f}} 分布到 {{v highdim.hi:.2f}}。資料張數和維度同量級時，特徵值譜的第一個大值不一定是訊號。這個分布的公式、訊號要多強才看得見，以及怎樣修正，都在[[dimension_reduction]]。

{{run highdim | 高維的長度、夾角、距離與特徵值}}

## 多重檢定與偽發現率 {#fdr}

一次檢定的顯著水準是 $\alpha$，同時做 $m$ 次，平均會有 $m_0\alpha$ 個偽陽性，$m_0$ 是實際上沒有訊號的檢定個數。一張照片有百萬個候選位置，不校正的話，$\alpha=0.01$ 也會產生一萬個偽陽性。

兩種控制目標：

- **整體錯誤率**（familywise error rate，FWER）：至少一個偽陽性的機率。Bonferroni 用 $\alpha/m$ 當門檻，由機率的聯集上界就能保證。
- **偽發現率**（false discovery rate，FDR）：令 $R$ 是拒絕的個數，$F$ 是其中錯的個數，$\mathrm{FDR}=\E[F/\max(R,1)]$。它允許有錯，只控制比例。

Benjamini–Hochberg（BH）程序 [@benjamini1995]：把 p 值排序 $p_{(1)}\le\dots\le p_{(m)}$，找最大的 $k$ 使 $p_{(k)}\le\alpha k/m$，拒絕前 $k$ 個。

::: proof 獨立時 BH 控制 FDR
設所有 p 值獨立，虛無假設成立者均勻分布，$\mathcal H_0$ 是這些編號的集合。

$$
\mathrm{FDR}=\sum_{i\in\mathcal H_0}\sum_{k=1}^m\frac1k\,P\big(p_i\le\tfrac{\alpha k}m,\,R=k\big) .
$$

把 $p_i$ 換成 0，重跑一次程序，拒絕個數記為 $R_i$。當 $p_i\le\alpha k/m$ 時，$R=k$ 與 $R_i=k$ 是同一件事，因為第 $i$ 個已經在被拒絕的那一側，它的確切大小不影響結果。$R_i$ 只由其他 p 值決定，與 $p_i$ 獨立，所以

$$
\mathrm{FDR}=\sum_{i\in\mathcal H_0}\sum_{k=1}^m\frac1k\cdot\frac{\alpha k}m\,P(R_i=k)=\sum_{i\in\mathcal H_0}\frac\alpha m\sum_{k=1}^mP(R_i=k)=\frac{m_0}m\alpha .
$$

最後一步用到 $R_i\ge1$，機率總和為 1。
:::

{{fig fdr | 2,000 個檢定，其中 200 個有訊號（藍點）。BH 找出 p 值最後一次低於斜線的位置，拒絕它左邊的全部；Bonferroni 只拒絕虛線以下的點。}}

{{out fdr}}

BH 的偽發現率是 {{v fdr.fdr:.3f}}，理論值是 {{v fdr.th:.3f}}；它找到 {{v fdr.pw:.0%}} 的訊號，Bonferroni 只有 {{v fdr.bpw:.0%}}。

p 值不獨立時要小心。低溫電顯相鄰像素的分數高度相關；正相關的情形 BH 通常仍然有效 [@benjamini2001]，任意相關時需要更保守的門檻。[[particle_picking]]用它挑粒子，[[resolution]]用它決定密度圖中哪些體素可信 [@beckers2019]。

{{run fdr | 兩種校正方法}}

## 穩健統計：換一個散度 {#robust}

最大概似對離群值很敏感。常態模型下，一筆離中心很遠的資料，影響力和距離成正比。低溫電顯的資料一定有離群值：冰晶、碎片、挑錯的背景。

前面說過，最大概似就是最小化 KL 散度。換一個散度，就得到另一種估計。令 $f$ 是資料的分布，$g$ 是模型。$\gamma$-散度 [@fujisawa2008] 由下面的交叉項定義，$\gamma>0$：

$$
C_\gamma(f\,\|\,g)=-\frac1{\gamma(\gamma+1)}\int\frac{g(x)^\gamma}{\|g\|_{\gamma+1}^\gamma}\,f(x)\,dx,\qquad
\|g\|_{\gamma+1}=\Big(\int g^{\gamma+1}dx\Big)^{\frac1{\gamma+1}} .
$$ (eq:gdiv)

散度是 $D_\gamma(f\|g)=C_\gamma(f\|g)-C_\gamma(f\|f)$，$\gamma\to0$ 時回到 KL。和 KL 相比，$\log g$ 換成了 $g^\gamma$。在模型認為幾乎不可能的點，$\log g\to-\infty$，會主導整個目標；換成 $g^\gamma$ 則趨近 0，幾乎沒有影響。

::: proof 常態位置模型的估計式
$g=N(\mu,\sigma^2I_p)$，$\sigma$ 固定。$\|g\|_{\gamma+1}$ 與 $\mu$ 無關，所以把 $f$ 換成樣本之後，最小化 $C_\gamma$ 等於最大化

$$
\sum_ig(x_i)^\gamma\ \propto\ \sum_i\exp\Big\{-\frac{\gamma\|x_i-\mu\|^2}{2\sigma^2}\Big\} .
$$

對 $\mu$ 微分並令為 0，

$$
\sum_iw_i\,(x_i-\mu)=0,\qquad w_i=\exp\Big\{-\frac{\gamma\|x_i-\mu\|^2}{2\sigma^2}\Big\}\ \Rightarrow\ \mu=\frac{\sum_iw_ix_i}{\sum_iw_i} .
$$
:::

結果是加權平均，越遠的點權重越小。權重又依賴 $\mu$，所以要迭代。$\gamma=0$ 時權重全是 1，回到普通平均。

### q-高斯（q-Gaussian）：讓權重真的變成 0

常態模型的權重只會很小，不會是 0。把指數函數換成 $q$-指數 [@tsallis1988]，

$$
\exp_q(u)=\{1+(1-q)u\}_+^{1/(1-q)},\qquad q\to1\text{ 時 }\exp_q(u)\to e^u ,
$$ (eq:qexp)

$\{\cdot\}_+$ 是負值取 0。模型改成 $g(x)\propto\exp_q(-\|x-\mu\|^2/2\sigma^2)$。$q<1$ 時，$\|x-\mu\|^2\ge2\sigma^2/(1-q)$ 的地方密度恰好是 0；$q$ 稍大於 1 時是厚尾的 $t$ 分布。

::: proof q-高斯 的權重
先算導數。令 $h=1+(1-q)u>0$，

$$
\frac{d}{du}\exp_q(u)=\frac1{1-q}h^{\frac1{1-q}-1}(1-q)=h^{\frac q{1-q}}=\{\exp_q(u)\}^q .
$$

目標是最大化 $\sum_i\{\exp_q(u_i)\}^\gamma$，$u_i=-\|x_i-\mu\|^2/2\sigma^2$，$\nabla_\mu u_i=(x_i-\mu)/\sigma^2$。微分得到

$$
\sum_i\gamma\{\exp_q(u_i)\}^{\gamma-1}\{\exp_q(u_i)\}^q\,\frac{x_i-\mu}{\sigma^2}=0 ,
$$

所以

$$
w_i=\{\exp_q(u_i)\}^{\gamma-(1-q)} .
$$
:::

有兩個參數：$q$ 決定影響範圍的半徑，$\gamma$ 決定範圍內權重下降的速度；範圍以外權重定為 0。這裡取 $q<1$、$\gamma\ge1-q$。$\gamma=1-q$ 時指數為 0，範圍內的權重全相同；$\gamma$ 更大時，權重隨距離下降。若 $\gamma<1-q$，指數變成負的，越遠的點反而權重越大，不能使用。

{{fig robust | 左：三種設定的權重。右：200 筆資料，部分平移 6 個標準差，位置估計的誤差。}}

{{out robust}}

離群值占 20% 時，平均數的誤差是 {{v robust.m2:.2f}}，中位數 {{v robust.d2:.2f}}，$\gamma=0.5$ 是 {{v robust.g2:.2f}}。沒有離群值時，$\gamma=0.5$ 的誤差是 {{v robust.g0:.3f}}，平均數是 {{v robust.m0:.3f}}：穩健的代價是資料乾淨時效率略低。

{{run robust | 散度與加權平均}}

[[lab_gamma_sup]]把這種權重用在分群 [@chen2014]：每張影像移往鄰居的加權平均，太遠的影像權重為 0，離群影像自然不會被拉進任何一類，也不必先決定類別數。

::: warn 兩個不同的 γ
這裡的 $\gamma$ 是散度的參數。[[dimension_reduction]]的 $\gamma=d/n$ 是維度與樣本數的比例。兩者沒有關係，只是文獻各自用了同一個字母。
:::

## 旋轉與均勻分布 {#so3}

三維旋轉的集合記為 $\SO(3)$，元素是滿足 $R\T R=I$、$\det R=1$ 的 $3\times3$ 矩陣。它對乘法封閉，有單位元素與反元素，所以是一個群。乘法不能交換次序，先繞 $x$ 軸轉再繞 $z$ 軸轉，結果和反過來不同。二維的 $\SO(2)$ 才可以交換，這是二維對齊比三維簡單的原因之一。

「旋轉均勻分布」的意思是：分布不會因為整體轉一下而改變。滿足 $QR$ 與 $R$ 同分布（對每個固定的 $Q$）的機率分布只有一個，叫 Haar 分布。它**不是**三個 Euler 角各自均勻。用 $ZYZ$ 角 $(\alpha,\beta,\gamma)$ 表示，密度是

$$
dR=\frac1{8\pi^2}\sin\beta\,d\alpha\,d\beta\,d\gamma .
$$ (eq:haar)

$\sin\beta$ 就是球面的面積元素：靠近兩極的緯度圈比較短，機率要按比例減少。

最簡單的抽樣方法是用單位四元數。取四維標準常態向量，除以長度，就是三維球面 $S^3$ 上的均勻點，再轉成旋轉矩陣。四維常態分布在旋轉下不變，而旋轉的合成對應到四元數的乘法，也是 $\R^4$ 的正交變換，所以得到的分布滿足不變性。

::: proof 隨機旋轉的轉角分布
轉角 $\theta\in[0,\pi]$ 的四元數第一個分量是 $\cos(\theta/2)$，$q$ 與 $-q$ 代表同一個旋轉，所以取 $\cos(\theta/2)\ge0$。

$S^3$ 上與北極夾角為 $a$ 的點，構成半徑 $\sin a$ 的二維球面，面積與 $\sin^2a$ 成正比。令 $a=\theta/2$，

$$
p(\theta)\propto\sin^2\frac\theta2=\frac{1-\cos\theta}2 .
$$

由 $\int_0^\pi(1-\cos\theta)\,d\theta=\pi$ 得到

$$
p(\theta)=\frac{1-\cos\theta}\pi,\qquad P(\text{轉角}\le\theta)=\frac{\theta-\sin\theta}\pi .
$$
:::

[-@miles1965] 有這個分布的完整討論。$\theta$ 小時，機率約是 $\theta^3/6\pi$。隨機猜一組角度，落在真值 10° 以內的機會只有約 {{v haar.inv:.0f}} 分之一。角度精度要求提高一倍，格點就要 8 倍，見[[em_inference]]的計算量。

{{fig haar | 投影方向在半球上的分布，由側面看。Euler 角各自均勻時，兩極（上下端）明顯過密。右：隨機旋轉的轉角分布。}}

{{out haar}}

離兩極 20° 以內本來只占 {{v haar.cap:.1%}}，錯誤的抽法變成 {{v haar.c3:.1%}}。這種模擬資料會讓人誤以為投影方向嚴重不均。

{{run haar | 均勻旋轉的抽樣}}

各軟體的 Euler 角定義與四元數換算見[[conventions]]。

## 最佳化：梯度、共軛梯度與隨機梯度 {#optim}

要最小化 $F(x)$。梯度下降（gradient descent，GD）沿最陡的方向走，$x_{t+1}=x_t-\eta\nabla F(x_t)$。先看二次函數 $F(x)=\frac12x\T Ax-b\T x$，$A$ 對稱正定。三維重建的 M 步就是這個形式，$A$ 是所有影像的 $A_i\T A_i$ 加總。

::: proof 梯度下降的收斂速度由條件數決定
$\nabla F=Ax-b$，最小值 $x^*$ 滿足 $Ax^*=b$。誤差 $e_t=x_t-x^*$ 滿足

$$
e_{t+1}=e_t-\eta Ae_t=(I-\eta A)e_t .
$$

在特徵向量 $j$ 的方向，每步乘上 $1-\eta\lambda_j$。最慢的方向決定速度。$\eta=2/(\lambda_{\max}+\lambda_{\min})$ 讓兩端的倍率大小相等，

$$
|1-\eta\lambda|\le\frac{\kappa-1}{\kappa+1},\qquad\kappa=\frac{\lambda_{\max}}{\lambda_{\min}} .
$$
:::

$\kappa$ 是條件數。$\kappa=100$ 時每步只縮小 2%。條件數大表示等高線是細長的橢圓，梯度方向在谷底兩側來回。

共軛梯度法（conjugate gradient，CG）[@hestenes1952] 不只看當下的梯度，還讓新方向與所有舊方向 $A$-正交：$p_i\T Ap_j=0$。沿每個方向走到最低點之後，後面的步驟不會破壞已經完成的部分，所以 $m$ 維問題在理論上最多 $m$ 步到達解。令 $\rho=(\sqrt\kappa-1)/(\sqrt\kappa+1)$，第 $t$ 步的誤差（用 $A$-範數量）至多是起始誤差的 $2\rho^t$ 倍；$\kappa=100$ 時 $\rho\approx0.82$。這是整段路程的上界，個別一步可能縮得比較少。它只需要計算 $A$ 乘向量，不必把 $A$ 存下來，這對密度圖有百萬個體素的問題是必要的。

{{steps cg-steps | 條件數為 9 的二維問題}}

### 資料很多時：隨機梯度

目標是 $F(x)=\frac1n\sum_iF_i(x)$，每次算完整梯度要讀過全部影像。隨機梯度下降（stochastic gradient descent，SGD）[@robbins1951] 每次抽一小批 $B$ 張，用它們的平均梯度代替。每一步都獨立、均勻地抽，這個估計就不偏，計算量只有 $B/n$。實際程式多半是每輪把資料洗牌一次再依序分批，本頁的例子也是。

::: proof 固定步長會停在一個雜訊球裡
看一維 $F(x)=\frac h2x^2$，隨機梯度是 $hx_t+\xi_t$，$\E\xi_t=0$、$\Var\xi_t=s^2/B$，$\xi_t$ 與 $x_t$ 不相關，步長滿足 $0<\eta h<2$。

$$
x_{t+1}=(1-\eta h)x_t-\eta\xi_t .
$$

穩定後變異數 $v$ 不再改變，

$$
v=(1-\eta h)^2v+\eta^2\frac{s^2}B
\ \Rightarrow\ v=\frac{\eta^2s^2/B}{1-(1-\eta h)^2}=\frac{\eta\,s^2/B}{h\,(2-\eta h)} .
$$

$v$ 約與 $\eta/B$ 成正比，要更準就必須縮小步長或加大批次。
:::

Robbins 與 Monro 的條件是 $\sum_t\eta_t=\infty$、$\sum_t\eta_t^2<\infty$：步長總和要夠大，才走得到；平方和要有限，雜訊才會消失。$\eta_t\propto1/t$ 是典型的選擇。

{{fig optim | 5,000 筆資料、50 個參數的最小平方問題。橫軸是讀過幾遍資料，SGD 每遍更新 100 次。}}

{{out optim}}

SGD 讀完第一遍資料就遠遠領先，因為它已經更新了 100 次，其他方法只更新一次。之後固定步長停在 {{v optim.s40:.2f}} 附近。共軛梯度起步較慢，但 {{v optim.cgn}} 次之後已經低於 $10^{-4}$，再往後遠勝其他方法。

這解釋了軟體的分工。從頭建立初始模型時，準確度要求低、起點差，用 SGD；最後的重建是二次問題，用共軛梯度或直接解。神經網路的訓練幾乎都用 SGD 的變形，例如 Adam。結構與姿態一起估計時，目標函數不是凸的，以上的收斂保證都不適用。目標夠平滑、步長夠小時，可以保證走到梯度接近 0 的地方，但不保證是最低點。

{{run optim | 三種最佳化方法}}

## 全站符號表 {#symbols}

全站共用的觀測模型是 $y_i=H_iT_{t_i}P_{R_i}V+\varepsilon_i$。

| 符號 | 意義 |
|---|---|
| $V$ | 三維密度圖，也就是靜電位密度圖；向量化後仍寫 $V$ |
| $x_i$，$y_i$ | 第 $i$ 張乾淨影像、觀測影像，$i=1,\dots,n$ |
| $L$，$d$ | 影像邊長（像素）、像素總數，$d=L^2$ |
| $R_i\in\SO(3)$，$t_i\in\R^2$ | 旋轉（三個 Euler 角，正文通稱角度）、平面位移 |
| $\phi_i=(R_i,t_i)$ | 姿態 |
| $P_R$，$T_t$，$H_i$ | 投影、平移、CTF 算子 |
| $A_i=H_iT_{t_i}P_{R_i}$ | 由密度圖到影像的完整線性算子 |
| $\varepsilon_i$，$\sigma^2$ | 雜訊；白雜訊的每像素變異數 |
| $\Sigma_\varepsilon$，$\sigma^2(k)$ | 有色雜訊的共變異數、功率譜 |
| $k$，$\lvert k\rvert$ | 空間頻率向量與大小，單位 1/Å |
| $\widehat f$ 或大寫 $Y,X$ | Fourier 轉換；統計段落的 $\widehat\theta$ 表示估計值 |
| $K$，$\pi_k$，$\mu_k$，$z_i$ | 類別數、比例、類別平均、類別標籤或連續潛在變數 |
| $w_{i\phi}$，$w_{ik}$ | 影像 $i$ 屬於姿態 $\phi$ 或類別 $k$ 的後驗機率 |
| $\tau^2(k)$ | 結構在頻率 $k$ 的先驗變異數 |
| $\ell(\theta)$，$I(\theta)$ | 對數概似、Fisher 資訊 |
| SNR | 訊號變異數除以雜訊變異數，除非另外說明，以每像素計算 |
| $\mathsf T$（上標），$\tr$，$\rank$ | 轉置、跡、秩 |
| $\Vert\cdot\Vert$，$\Vert\cdot\Vert_F$ | 向量長度、矩陣的 Frobenius 範數 |
| $\otimes$，$\operatorname{vec}$ | Kronecker 積、把矩陣逐行拉成向量 |

有些字母在不同地方有不同意思，看到時先確認上下文：

| 字母 | 可能的意思 |
|---|---|
| $\gamma$ | [[dimension_reduction]]是 $d/n$；穩健統計與[[lab_gamma_sup]]是散度參數；Euler 角的第三個角 |
| $T$ | 平移算子 $T_t$；RELION 的 $\tau^2$ 倍率；矩陣轉置只用直立的上標 |
| $k$ | 空間頻率；類別編號；排序的位置 |
| $K$ | 類別數；少數地方是核函數 |
| $P$ | 投影算子；正交投影矩陣；機率 |
| $\pi$ | 圓周率；帶下標的 $\pi_k$ 是類別比例 |
| $\phi$，$\Phi$ | 姿態；標準常態的累積分布函數 |

::: key 這一章的重點
- SVD 給出最佳的低秩近似，誤差就是捨去的奇異值平方和。
- 常態模型中，精度相加、平均用精度加權；Wiener 濾波、脊迴歸與 RELION 的先驗都是同一件事。
- Fisher 資訊是概似的曲率，它的倒數是估計精度的極限；整體旋轉與鏡像則完全無法由投影識別。
- 高維雜訊的長度幾乎固定，兩個獨立雜訊幾乎互相垂直。和乾淨的平均比較，遠比兩張雜訊影像互相比較可靠。
- 檢定很多次就要校正。偽發現率控制錯的比例，比 Bonferroni 找到更多訊號。
- 換掉 KL 散度就能得到穩健的估計，它是加權平均，遠處的點權重小或為 0。
- 均勻旋轉不等於 Euler 角各自均勻，要用四元數或加上 $\sin\beta$ 的權重。
:::

[[spa_overview]]用這些工具，把單粒子分析的整條流程寫成一個統計問題。
