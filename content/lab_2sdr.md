---
title: 2SDR：先壓列與行，再壓主成分
short: 2SDR
subtitle: 兩階段降維把 MPCA 與 PCA 接起來。這一頁推導它的模型與兩個選維度的準則，並用合成粒子影像展示它怎麼在低訊噪比下把訊號找回來。
formula: $\vec(X)=\vec(M)+(B\otimes A)(G\nu+\varepsilon)+\vec(E)$
card: H_MPCA 模型、SURE 的自由度、GIC、一致性條件 $c>\sigma^2$，以及 Pre-Pro 前處理流程。
---
[[lab_mpca]]之後還能再往前走兩步。第一，多線性主成分分析（multilinear principal component analysis，MPCA）用 $p_0\times q_0$ 個係數描述一張影像，但真正有變化的方向往往少得多，多出來的係數只裝著雜訊。第二，低訊噪比時，需要比解釋變異比例更可靠的選維度方法。

兩階段降維（two-stage dimension reduction，2SDR）[@chung2020] 處理這兩件事。它先用 MPCA 把影像縮成小矩陣，再對小矩陣做主成分分析（principal component analysis，PCA），兩個階段各有自動選維度的方法。[-@prepro2020] 把它用在冷凍電顯的二維分類之前，當作前處理。

::: win 核心優勢
一張 $130\times130$ 的影像只用 33 到 53 個數表示，維度由資料自動決定。論文的合成 70S 實驗中，三種訊噪比的重建誤差都是五種方法裡最小的，比 PCA 低 36% 到 45%。
:::

## 模型：在小矩陣上再放一層 PCA {#model}

2SDR 的模型叫 H_MPCA（hybrid MPCA and PCA）。第一層是 MPCA，

$$
X_i=M+A\,U_iB\T+E_i,\qquad \Cov(\vec E_i)=\sigma^2I_{pq},
$$

其中 $A\in\R^{p\times p_0}$、$B\in\R^{q\times q_0}$ 的行互相正交，$U_i\in\R^{p_0\times q_0}$。第二層是 $U_i$ 自己的 PCA 模型，

$$
\vec(U_i)=G\nu_i+\varepsilon_i,\qquad G\T G=I_r,\quad \Cov(\varepsilon_i)=c\,I_{p_0q_0}.
$$ (eq:hmpca)

合起來，每張影像由 $r$ 個分數 $\nu_i$ 決定，$r$ 個主成分影像是 $(B\otimes A)G$ 的各行。

::: proof 影像共變異數只有三層特徵值
設 $\Cov(\nu)=\diag(\delta_1,\dots,\delta_r)$，與 $\varepsilon$ 獨立。補上 $g_{r+1},\dots,g_{p_0q_0}$ 使它們成為正交基底，

$$
\Cov(\vec U)=\sum_{j\le r}(\delta_j+c)\,g_jg_j\T+c\sum_{j>r}g_jg_j\T .
$$

令 $\kappa_j=\delta_j+c$。再代入第一層，$P=(B\otimes A)(B\otimes A)\T$：

$$
\begin{aligned}
\Cov(\vec X)&=(B\otimes A)\Cov(\vec U)(B\otimes A)\T+\sigma^2I_{pq}\\
&=\sum_{j\le r}(\kappa_j+\sigma^2)h_jh_j\T+(c+\sigma^2)\sum_{r<j\le p_0q_0}h_jh_j\T+\sigma^2(I-P),
\end{aligned}
$$

其中 $h_j=(B\otimes A)g_j$ 是單位向量。
:::

特徵值分成三層：

$$
\underbrace{\kappa_1+\sigma^2,\dots,\kappa_r+\sigma^2}_{r\text{ 個，訊號}},\quad
\underbrace{c+\sigma^2,\dots,c+\sigma^2}_{p_0q_0-r\text{ 個，包絡裡的其餘變化}},\quad
\underbrace{\sigma^2,\dots,\sigma^2}_{pq-p_0q_0\text{ 個，白雜訊}} .
$$ (eq:levels)

$c$ 是中間那一層的高度。它代表侷限在 $A,B$ 張成的空間內、但沒有明顯主方向的變化。第一階段要把前兩層和第三層分開，第二階段要把第一層和第二層分開。$c$ 和 $\sigma^2$ 的相對大小決定第一階段有多難，後面的定理就是在說這件事。

## 四個步驟 {#steps}

```pseudo
# 2SDR(X[1..n], pu, qu)
X ← X − 平均影像
步驟 1　Au, Bu ← MPCA(X, pu, qu)                  // pu, qu 取寬鬆的上限
步驟 2　σ² ← 由雜訊特徵值估計
　　　　(p0, q0) ← 使 SURE 最小的一組，p0 ≤ pu、q0 ≤ qu
　　　　A, B ← Au 的前 p0 行、Bu 的前 q0 行
步驟 3　U_i ← A' X_i B；對 vec(U_i) 做 PCA，得到特徵值與特徵向量
步驟 4　r ← 使 GIC 最小的秩；G ← 前 r 個特徵向量
return 分數 G' vec(U_i)，重建影像 = 平均 + A mat(G G' vec(U_i)) B'
```

以下是 1,000 張 $64\times64$ 粒子影像走一遍的過程。影像由 ASPIRE 0.14.3 的 `Simulation` 產生，30 個觀看方向，乘上七種離焦的對比轉移函數（contrast transfer function，CTF），再加白雜訊。

{{flow sdr | 2SDR 的兩個階段。先利用矩陣結構縮小問題，再從小矩陣找出真正需要的方向。}}

{{steps sdr-steps | 2SDR 的四個步驟。訊噪比 0.09，第一階段的上限是 (16,16)。}}

步驟 1 的係數裡，雜訊還很多，相對誤差 {{v steps.e1:.2f}}。第一階段選到 $({{v steps.p0}},{{v steps.q0}})$ 後降到 {{v steps.e2:.2f}}，第二階段只留 {{v steps.r}} 個主成分，再降到 {{v steps.e3:.2f}}。相對誤差是均方誤差除以乾淨影像的變異數。

這兩次下降可以直接從模型估計。保留一個純雜訊係數，就多出 $\sigma^2$ 的誤差。每張影像留 $p_uq_u=256$ 個係數時，雜訊誤差是 $256\sigma^2$；留 {{v steps.r}} 個時，約是 ${{v steps.r}}\sigma^2$，加上估計子空間的誤差。

### 為什麼先取大的 $p_u,q_u$

每一組 $(p_0,q_0)$ 都重做一次 MPCA，要做 $p_uq_u$ 次。2SDR 只做一次大的，再從 $\widehat A_u,\widehat B_u$ 取前幾行。這樣做有兩個根據：

1. [[lab_mpca]]說明過，$p_u\ge p_0^*$、$q_u\ge q_0^*$ 時，母體解一定包住真實子空間，而且前 $p_0^*$、$q_0^*$ 行就張成它。星號代表真值。
2. 配適誤差可以從係數直接累加，不必重建影像。

::: proof 整張誤差表只要一次累加
$\widehat A_u,\widehat B_u$ 的行正交，取前 $p_0,q_0$ 行的投影滿足

$$
\|X_i-\widehat A\widehat A\T X_i\widehat B\widehat B\T\|_F^2=\|X_i\|_F^2-\sum_{s\le p_0}\sum_{t\le q_0}\big(\widehat a_s\T X_i\widehat b_t\big)^2 .
$$

令 $C_{st}=n^{-1}\sum_i(\widehat a_s\T X_i\widehat b_t)^2$，這是一張 $p_u\times q_u$ 的表。對它做二維累加，就同時得到所有 $(p_0,q_0)$ 的誤差，計算量 $O(p_uq_u)$。
:::

上限 $p_u,q_u$ 要自己給。太小會排除真實維度，太大則浪費時間，也讓後面說的自由度估計偏高。論文在實驗影像上取解釋變異 35% 所需的維度，低訊噪比時這已經很寬鬆，因為總變異大半是雜訊。實務上可以看 SURE 的最小點：如果落在上限的邊界，就把上限加大重做。

樣本上這是近似：$(p_u,q_u)$ 的解和直接在 $(p_0,q_0)$ 求的解不完全相同。後面與套件對照時會量這個差別。

::: detail 共用程式
{{code _sdr}}
:::

## 第一階段選維度：SURE {#sure}

[[dimension_reduction]]推導過 Stein 無偏風險估計（Stein's unbiased risk estimate，SURE）。套到 MPCA，準則是

$$
\operatorname{SURE}(p_0,q_0)=\frac1n\sum_{i=1}^n\|X_i-\bar X-\widehat A\widehat U_i\widehat B\T\|_F^2+\frac{2\sigma^2}{n}\,\mathrm{df}(p_0,q_0)-pq\,\sigma^2 .
$$ (eq:sure)

困難在自由度 $\mathrm{df}$，也就是 $\sum_i\tr(\partial\widehat X_i/\partial X_i)$。$\widehat A,\widehat B$ 都由資料估計，改動一個像素，兩個子空間都會跟著轉。[-@tu2019] 證明，當工作維度等於真實維度時，

$$
\mathrm{df}=pq+(n-1)p_0q_0+\sum_{i=1}^{p_0}\sum_{\ell=p_0+1}^{p}\frac{\widehat\lambda_i+\widehat\lambda_\ell}{\widehat\lambda_i-\widehat\lambda_\ell}+\sum_{j=1}^{q_0}\sum_{\ell=q_0+1}^{q}\frac{\widehat\xi_j+\widehat\xi_\ell}{\widehat\xi_j-\widehat\xi_\ell},
$$ (eq:df)

$\widehat\lambda$、$\widehat\xi$ 分別是 $n^{-1}\sum X_i\widehat B\widehat B\T X_i\T$ 與 $n^{-1}\sum X_i\T\widehat A\widehat A\T X_i$ 的特徵值。前兩項是平均影像與每張影像的係數，後兩項是估計列、行子空間的代價。

::: proof 特徵值分式從哪裡來
先中心化，不計平均。$\widehat X_k=P_AX_kP_B$。微小變動 $dX_k$ 有三個效果：

$$
d\widehat X_k=P_A\,dX_k\,P_B+dP_A\,X_kP_B+P_AX_k\,dP_B .
$$

**第一項。** 對 $dX_k$ 的所有方向取跡，得到 $\tr(P_B\otimes P_A)=p_0q_0$，$n$ 張影像共 $np_0q_0$。扣掉平均用去的一張，再加上平均自己的 $pq$，就是式 [[eq:df]] 的前兩項。

**第二項。** 取完整的正交基底 $\{a_s\}$、$\{b_t\}$，讓 $dX_k=\varepsilon\,a_sb_t\T$。$P_B$ 固定時，只有 $t\le q_0$ 會改變 $\widehat\Sigma_B=n^{-1}\sum X_kP_BX_k\T$。令 $x_{kt}=X_kb_t$，

$$
d\widehat\Sigma_B=\frac{\varepsilon}{n}\big(a_sx_{kt}\T+x_{kt}a_s\T\big).
$$

由特徵向量的一階擾動，

$$
dP_A=\sum_{i\le p_0}\sum_{\ell>p_0}\frac{a_\ell\T d\widehat\Sigma_B\,a_i}{\lambda_i-\lambda_\ell}\,(a_\ell a_i\T+a_ia_\ell\T).
$$

要取的對角元素是 $a_s\T dP_A\,x_{kt}/\varepsilon$。代入後，$s=\ell$ 時得到 $n^{-1}(a_i\T x_{kt})^2/(\lambda_i-\lambda_\ell)$，$s=i$ 時得到 $n^{-1}(a_\ell\T x_{kt})^2/(\lambda_i-\lambda_\ell)$。對 $s$ 加總，

$$
\frac1n\cdot\frac{(a_i\T x_{kt})^2+(a_\ell\T x_{kt})^2}{\lambda_i-\lambda_\ell} .
$$

最後對 $k$ 與 $t\le q_0$ 加總，用 $n^{-1}\sum_{k,t}(a_i\T X_kb_t)^2=a_i\T\widehat\Sigma_Ba_i=\lambda_i$，分子變成 $\lambda_i+\lambda_\ell$。

**第三項**把列與行交換即得。

這裡沒有計入 $P_B$ 的變動再影響 $\widehat\Sigma_B$ 的部分。[[lab_mpca]]證明過，維度正確時這個交互影響的一階項為零；維度不正確時沒有這個保證。
:::

分式都大於 1，所以估計子空間的代價一定大於 $p_0(p-p_0)+q_0(q-q_0)$，也就是參數個數。訊號與雜訊的特徵值靠得越近，代價越高。用真正的自由度取代參數個數，正是 SURE 和一般資訊準則不同的地方。

### 用數值微分核對

自由度的定義是導數，所以可以直接測：給資料加上微小的隨機擾動，看重建影像改變多少。

{{fig df | 估計子空間用掉的自由度，已扣掉 $pq+(n-1)p_0q_0$。$n=60$，影像 $10\times9$，真實維度 $(3,3)$。}}

{{out df}}

在真實維度 $(3,3)$，數值微分是 ${{v df.num3:.1f}}\pm{{v df.se3:.1f}}$，公式是 {{v df.f3:.1f}}，吻合；參數個數 {{v df.c3}} 明顯偏低。維度給太多時，公式低估了實際的自由度，和推導中略去的交互影響一致。橘色虛線是 2SDR 的做法，用大維度那一次的特徵值代入，結果偏高。偏高會讓準則稍微偏向較小的維度，方向上比較保守。

::: detail 程式：自由度的數值微分
{{code df}}
:::

### 雜訊變異數

SURE 需要 $\sigma^2$。[-@tu2019] 的估計法利用影像很多這一點：把影像的第 $i$ 列收集成 $n\times q$ 的矩陣，它的樣本共變異數大多數特徵值來自純雜訊，分布應該接近 Marchenko–Pastur（MP）分布 [@marchenko1967]。步驟是：

1. 取特徵值的某個分位數，除以變異數為 1 的 MP 分布的同一分位數，得到初步的 $\widehat\sigma^2$。
2. 丟掉超過雜訊上緣 $\widehat\sigma^2(1+\sqrt{q/n})^2$ 的特徵值，它們含有訊號。
3. 對剩下的重算一次，最後對 $p$ 列取平均。

分位數取小的那一端，受訊號影響較少，本頁用 $1/4$。合成粒子的真值是 1，三個訊噪比下的估計值是 {{v compare.s9:.4f}}、{{v compare.s6:.4f}} 與 {{v compare.s3:.4f}}，誤差都在 1% 以內。

## 第二階段選秩：GIC {#gic}

第二階段的資料是 $m=p_0q_0$ 維的向量 $\vec(\widehat U_i)$。要從特徵值 $\widehat\delta_1\ge\dots\ge\widehat\delta_m$ 判斷前幾個是訊號。

貝氏資訊準則（Bayesian information criterion，BIC）的懲罰是參數個數乘上 $\log n/n$。這個公式假設資料真的是常態。廣義資訊準則（generalized information criterion，GIC）[@konishi1996] 放寬這個假設：模型只當作近似，懲罰改成 $\tr(H^{-1}J)$，$H$ 是負的期望二階導數，$J$ 是分數函數的共變異數。模型正確時 $H=J$，$\tr(H^{-1}J)$ 就是參數個數。

[-@hung2022gic] 對 PCA 的秩算出這個跡，2SDR 採用的版本是

$$
\widehat r=\argmin_{r}\Big\{\log\lvert\widehat\Sigma_r\rvert+\frac{\log n}{n}\,\widehat b_r\Big\},
$$ (eq:gic)

$$
\widehat b_r=\binom r2+\sum_{j=1}^{r}\sum_{\ell=r+1}^{m}\frac{\widehat\delta_\ell(\widehat\delta_j-\widehat\delta_r)}{\widehat\delta_r(\widehat\delta_j-\widehat\delta_\ell)}+r+\frac{(m-r)^{-1}\sum_{\ell>r}\widehat\delta_\ell^2}{\big\{(m-r)^{-1}\sum_{\ell>r}\widehat\delta_\ell\big\}^2} .
$$ (eq:br)

$\widehat\Sigma_r$ 是秩為 $r$ 的模型共變異數：前 $r$ 個特徵值照用，其餘換成它們的平均。

::: proof $\log\lvert\widehat\Sigma_r\rvert$ 與四個懲罰項的意義
$\widehat\Sigma_r$ 的特徵值是 $\widehat\delta_1,\dots,\widehat\delta_r$ 與 $m-r$ 個 $\bar\delta_r=(m-r)^{-1}\sum_{\ell>r}\widehat\delta_\ell$，所以

$$
\log\lvert\widehat\Sigma_r\rvert=\sum_{j\le r}\log\widehat\delta_j+(m-r)\log\bar\delta_r .
$$

常態概似的另一項是 $\tr(\widehat\Sigma_r^{-1}\widehat\Sigma)=r+(m-r)=m$，與 $r$ 無關，因此可以省略。

懲罰項依參數分組：

- **$r$ 個特徵值**，每個貢獻 1。
- **雜訊變異數**。真正的尾端特徵值若是 $\delta_\ell$ 而不是同一個常數，貢獻是平均平方除以平方平均。尾端全相等時等於 1，不相等時大於 1。
- **前 $r$ 個方向之間的旋轉**，每一對貢獻 1，共 $\binom r2$。
- **訊號方向轉進尾端方向**，每一對 $(j,\ell)$ 是一個旋轉參數。[-@hung2022gic] 的原始推導中，它的貢獻是

$$
\frac{\delta_\ell(\delta_j-\sigma_r^2)}{\sigma_r^2(\delta_j-\delta_\ell)},
$$

$\sigma_r^2$ 是尾端平均。$\delta_\ell=\sigma_r^2$ 時等於 1，四項加起來是 $\binom r2+r(m-r)+r+1$，恰是 PCA 模型的參數個數（不計平均）。

2SDR 論文把這一項的 $\sigma_r^2$ 換成 $\widehat\delta_r$，並把權重由 $2/n$ 換成 $\log n/n$。前者是論文所稱的小幅修改，後者讓準則在 $n$ 變大時不會選太多。
:::

論文的 Table 2 說明了 GIC 的用處。資料是常態時，BIC 與 GIC 都是百分之百選對。雜訊改成自由度 5 的 $t$ 分布，訊噪比 0.5 時，赤池資訊準則（Akaike information criterion，AIC）從來沒選對，BIC 是 0.85，GIC 是 0.97；訊噪比 0.1 時分別是 0.00、0.82 與 0.93。

## 一致性：為什麼需要 $c>\sigma^2$ {#consistency}

::: thm 第一階段的一致性 [@chung2020]
若 MPCA 模型成立、$c>\sigma^2$，而且上限夠大（$p_0^*\le p_u$、$q_0^*\le q_u$），則 $n\to\infty$ 時，SURE 選到 $(p_0^*,q_0^*)$ 的機率趨近 1。若 H_MPCA 模型也成立，GIC 選到 $r^*$ 的機率同樣趨近 1。
:::

::: proof 比較「丟掉訊號」與「多留雜訊」
$n\to\infty$ 時，$\mathrm{df}$ 只有 $(n-1)p_0q_0$ 這一項跟著 $n$ 變大，除以 $n$ 後剩下 $p_0q_0$。設工作子空間為 $P_0$，$\Sigma_U=\Cov(\vec U)$，$T=(B\otimes A)\Sigma_U(B\otimes A)\T$。式 [[eq:sure]] 的極限是

$$
\begin{aligned}
S_\infty(p_0,q_0)&=\tr\{(I-P_0)(T+\sigma^2I)\}+2\sigma^2p_0q_0-pq\,\sigma^2\\
&=\underbrace{\tr\{(I-P_0)T\}}_{\text{丟掉的訊號}}+\underbrace{\sigma^2p_0q_0}_{\text{留下的雜訊}} .
\end{aligned}
$$

真實維度的值是 $S_\infty(p_0^*,q_0^*)=\sigma^2p_0^*q_0^*$，因為訊號一點也沒丟。

記 $h=\min(p_0,p_0^*)\cdot\min(q_0,q_0^*)$，也就是工作子空間與真實包絡重疊的維度。$\Sigma_U$ 的特徵值都不小於 $c$，沒有重疊到的方向有 $p_0^*q_0^*-h$ 個，所以丟掉的訊號至少是 $c\,(p_0^*q_0^*-h)$。相減：

$$
\begin{aligned}
S_\infty(p_0,q_0)-S_\infty(p_0^*,q_0^*)
&\ge c\,(p_0^*q_0^*-h)+\sigma^2(p_0q_0-p_0^*q_0^*)\\
&=(c-\sigma^2)(p_0^*q_0^*-h)+\sigma^2(p_0q_0-h) .
\end{aligned}
$$

兩項都不為負。維度給少時 $h<p_0^*q_0^*$，第一項為正，這裡用到 $c>\sigma^2$。維度給多時 $h<p_0q_0$，第二項為正。所以真實維度是唯一的最小點。候選的組數有限，樣本準則又收斂到 $S_\infty$，機率因此趨近 1。
:::

條件的意思很直接。一個方向的訊號變異數是 $c$，留著它的代價是雜訊 $\sigma^2$。$c<\sigma^2$ 時，丟掉它反而讓重建誤差變小。SURE 估的是重建風險，這時選較小的維度並沒有錯，只是答案不再是「真實維度」。

用最小的例子算一次。令真實包絡是 $2\times2$，$\sigma^2=1$，$r=1$，唯一的大主成分在第 1 列第 1 行，其餘三個方向的變異數都是 $c$。比較四種維度的 $S_\infty$，也就是丟掉的訊號加上留下的雜訊：

| 維度 | 丟掉的訊號 | 留下的雜訊 | $c=0.5$ | $c=2$ |
|---|---|---|---|---|
| (1,1) | $3c$ | 1 | **2.5** | 7 |
| (1,2) | $2c$ | 2 | 3 | 6 |
| (2,2) | 0 | 4 | 4 | **4** |
| (3,3) | 0 | 9 | 9 | 9 |

$c=2$ 時真實維度最小；$c=0.5$ 時 $(1,1)$ 較小，SURE 會把三個弱方向一起丟掉。

這個例子也說明 $c>\sigma^2$ 是充分條件，不是必要條件。把大主成分改成對角線 $\diag(1,1)/\sqrt2$，丟掉第 2 列就會丟掉它一半的變異。只要 $\kappa_1$ 夠大，$c=0.5$ 也會選到 $(2,2)$。

### 重做論文的模擬

論文的 Table 1(b) 用 $p=q=50$、$p_0^*=q_0^*=8$、$r^*=8$、$c=1.001\sigma^2$，也就是剛好過門檻。我們依相同設定重做。

{{fig table1 | 左：H_MPCA 資料的重建誤差，三種方法都給定真實維度。右：改變 $c/\sigma^2$，SURE 選對 $(4,4)$ 的比例；虛線是定理的門檻。}}

{{out table1}}

| $n$ | $\sigma^2$ | 論文 PCA / MPCA / 2SDR | 本頁重做 |
|---|---|---|---|
| 1000 | 1.1 | 0.0174 / 0.0578 / 0.0089 | {{v table1.p1:.4f}} / {{v table1.m1:.4f}} / {{v table1.t1:.4f}} |
| 1000 | 5.6 | 0.0937 / 0.2947 / 0.0457 | {{v table1.p2:.4f}} / {{v table1.m2:.4f}} / {{v table1.t2:.4f}} |
| 100 | 1.1 | 0.1105 / 0.0705 / 0.0255 | {{v table1.p3:.4f}} / {{v table1.m3:.4f}} / {{v table1.t3:.4f}} |
| 100 | 5.6 | 0.6150 / 0.3662 / 0.1363 | {{v table1.p4:.4f}} / {{v table1.m4:.4f}} / {{v table1.t4:.4f}} |

論文是 100 次平均，這裡是 4 次，差異都在幾個百分點內。讀這張表時注意兩點：

- **誰贏過誰，取決於影像數。** $n=1000$ 時 MPCA 最差，因為它留下 64 個係數，每個都帶雜訊，影像再多也不會改善。$n=100$ 時 PCA 最差，因為 2,500 維的主成分方向估不準。2SDR 的兩階段各補一個弱點。
- **「真實影像」不含 $\varepsilon$。** 要這樣定義才會重現論文的數字，所以 MPCA 保留的中間層也算誤差。

右圖中，$c/\sigma^2=1$ 時選對的比例隨 $n$ 上升，1.5 時幾乎都對；0.4 以下則從來沒選對。

如果資料不是 H_MPCA，結果就不同。論文的 Table 1(a) 用一般的隨機主成分影像產生資料，主成分沒有列與行的結構。SURE 在 100 次中都選 $(1,1)$，改用指定的 $(10,10)$ 後，$n=1000$、$c=4$ 時 2SDR 的誤差是 1.8070，PCA 只有 0.1831。只有在 $n=100$、$c=20$ 時，2SDR 的 3.1972 才低於 PCA 的 6.8777。

::: detail 程式：重做 Table 1(b) 與門檻實驗
{{code table1}}
:::

## 計算量 {#cost}

論文給的計算量，在秩已知時是

$$
\text{2SDR：}\ O(p^2p_0+q^2q_0)+O\big((p_0q_0)^2r\big),\qquad \text{PCA：}\ O(p^2q^2r) .
$$

這只算特徵分解，不含組成共變異數矩陣。$p=q=128$、$p_0=q_0=15$、$r=50$ 時，2SDR 約 $3\times10^6$，PCA 約 $1.3\times10^{10}$。

但 PCA 不一定要組成 $d\times d$ 的共變異數。$n<d$ 時可以改用 $n\times n$ 的內積矩陣；只要前幾個主成分時，可以用隨機化奇異值分解。公平的比較要把它們放進來。

{{fig timing | 1,000 張影像、10 個主成分、$p_0=q_0=8$。灰線只算到 $48^2$。時間依機器而異，看相對關係即可。}}

{{out timing}}

2SDR 比 $d\times d$ 的 PCA 快很多，但比隨機化奇異值分解慢一些。所以它的主要價值在統計上：估計的參數少，誤差較小。計算上的好處是矩陣一直很小，影像多、像素多時記憶體不會爆掉。論文用 105,247 張 $360\times360$ 的 80S 核糖體影像示範這一點，當時的標準 PCA 程式在 512 GB 記憶體的伺服器上無法完成。

::: detail 程式：計時
{{code timing}}
:::

## 在合成粒子影像上比較 {#experiment}

以下用 1,000 張 $64\times64$ 的 ASPIRE 合成影像，30 個觀看方向，每個方向約重複 33 次，同一方向的影像朝向一致。這和論文的合成資料同一種設計。2SDR 全部自動選維度，上限 $(24,24)$。比較的對象：

- **PCA**：用 2SDR 選出的同一個 $r$。
- **PCA\***：對照乾淨影像，挑誤差最小的秩。實際做不到，這是 PCA 能達到的最好結果。
- **MPCA**：用同一組 $(p_0,q_0)$，不做第二階段。
- **套件**：以實驗室的 RE2DC 套件（`rsup_em` 0.2.0）執行 2SDR，給它同樣的 $(p_0,q_0,r)$。

{{fig compare | 同一張影像在三個訊噪比下的重建結果。各列的灰階範圍依乾淨影像設定。}}

{{out compare}}

**重建誤差。** 三個訊噪比都是 2SDR 最小。訊噪比 0.09 時，2SDR 是 {{v compare.e9t:.3f}}，最好的 PCA 是 {{v compare.e9b:.3f}}。圖中 PCA 的重建帶有整片的細碎雜訊，因為它的每個主成分有 4,096 個像素要估；2SDR 的主成分影像只由少數平滑的列、行基底組成，背景乾淨。

**同樣的秩，為什麼 PCA 差這麼多。** 誤差由兩部分組成：沒有包含進來的訊號，以及包含進來的雜訊。$r$ 相同時，兩種方法每張影像留下的雜訊量差不多，差別在方向估得準不準。PCA 的一個主成分要避開 4,000 多個雜訊方向，1,000 張影像不夠，於是每個主成分影像都混進雜訊，連帶漏掉訊號。這也說明 PCA\* 為什麼選較小的秩：後面的主成分幾乎都是雜訊，加進來只會變差。訊噪比 0.03 時，它最好的選擇是只留 {{v compare.b3}} 個主成分，結果和直接用平均影像（{{v compare.e3z:.2f}}）差不多。

**第二階段再把誤差往下壓。** 訊噪比 0.09 時，2SDR 把 MPCA 的誤差由 {{v compare.e9m:.3f}} 降到 {{v compare.e9t:.3f}}；0.03 時由 {{v compare.e3m:.3f}} 降到 {{v compare.e3t:.3f}}，這時第一階段已經把影像縮到 $3\times3=9$ 維。

**維度會隨資料調整。** 雜訊越大，值得保留的方向越少，SURE 與 GIC 就選得越小。它們反映的是這批資料能支持幾個方向，所以同一種蛋白換一批影像，維度可以不同。訊噪比 0.03 時，2SDR 仍保住粒子的大致輪廓。

**分類。** 用 $K$ 平均法（給定正確的 $K=30$）對分數分群，以調整蘭德指數（adjusted Rand index，ARI）和真正的方向比較。訊噪比 0.09 時四種方法都在 0.9 以上，沒有實質差別。0.03 時，PCA 是 {{v compare.a3p:.2f}}，MPCA 與 2SDR 是 {{v compare.a3m:.2f}} 與 {{v compare.a3t:.2f}}。兩個階段各有分工：第一階段讓各群分得更開，第二階段用更少的維度得到更準的重建，同時保住分群的結果。

{{fig tsne | 訊噪比 0.03 時，三種分數的 t-SNE。顏色是真正的觀看方向，方法看不到。}}

圖中 PCA 的各群混得較多，MPCA 與 2SDR 較分開。t-SNE 的群間距離與群的大小沒有意義，這裡只用來看同色的點是否聚在一起，數字以 ARI 為準。

**與套件對照。** 教學版和套件的重建影像相差 {{v compare.g9:.0%}}、{{v compare.g6:.0%}} 與 {{v compare.g3:.0%}}。差異來自第一階段的做法：套件直接在 $(p_0,q_0)$ 做交替更新，教學版則從 $(24,24)$ 的解取前幾行。把教學版也改成直接配適後，前兩個訊噪比的相差降到萬分之一左右，0.03 時是 {{v compare.h3:.0%}}。重新配適的誤差略小，所以選好維度後值得再做一次 MPCA。

::: detail 程式：粒子影像的比較，含套件
{{code compare}}
:::

## 論文的核糖體結果 {#results}

### 合成 70S 核糖體

論文由 70S 核糖體的密度圖投影出 50 張 $130\times130$ 的影像，其中 10 張各重複 400 次、40 張各重複 25 次，共 5,000 張，模擬偏好取向。再隨機乘上 50 組 CTF，加白雜訊，重複 100 次。均方誤差（$\times10^{-3}$）如下：

| 訊噪比 | PCA | MPCA | 2SDR | 小波 | BM3D | $(p_0,q_0)$，$r$ |
|---|---|---|---|---|---|---|
| 0.09 | 1.1435 | 1.2040 | 0.7268 | 1.1825 | 1.2669 | (15,15)，53 |
| 0.06 | 1.7109 | 1.5484 | 0.9402 | 1.3703 | 1.6493 | (14,14)，48 |
| 0.03 | 2.6263 | 2.3199 | 1.6331 | 1.7182 | 2.5267 | (11,11)，33 |

小波與 BM3D 一次只看一張影像，2SDR 則借用其他 4,999 張。選到的維度也呈現和本頁相同的趨勢：雜訊越大，選到的維度越小。

訊噪比 0.03 時，論文的 t-SNE 圖中 MPCA 與 2SDR 可以分開 50 群，PCA 有些小群併在一起。設計上有 40 個方向各只有 25 張影像，它們對總變異的貢獻小，不容易進入前幾個主成分，這是一個合理的解釋，論文沒有逐群分析。

### 實驗影像

- **70S 核糖體**，前 5,000 張，對齊後處理。上限 $(p_u,q_u)$ 取解釋變異 35% 的維度，選到 $(25,25)$ 與 $r=60$。這裡沒有乾淨影像可對照，論文比較的是重建外觀、t-SNE，以及用 [[lab_gamma_sup|γ-SUP]] 分群後得到的類別平均數量。
- **80S 核糖體**，選到 $(26,26)$ 與 $r=152$。每張影像由 129,600 個像素變成 152 個數。
- **三維密度圖**。論文也把 2SDR 推廣到三個方向：把五種構形的 9,453 張粒子影像重抽樣，重建出 11,000 個 $75^3$ 的密度圖，再比較 PCA 與 2SDR 的特徵體積。以 $k$ 平均法分五群，2SDR 的不純度與反向不純度都是 0.01，PCA 是 0.1995 與 0.2413。這裡的秩是用解釋變異 80% 與陡坡圖決定的，沒有用 SURE 與 GIC。

## Pre-Pro：把去雜訊放在分類之前 {#prepro}

二維分類一開始要從粒子裡挑參考影像，再把其他影像對齊上去。粒子雜訊大，最像的那一張可能根本不是同一個方向，對齊參數也跟著錯。[-@prepro2020] 用 2SDR 改善這個起點。

直接拿去雜訊的影像做分類並不可靠，因為低秩重建會丟掉高解析度的訊號。論文的做法是**只借用去雜訊影像的對齊參數**：

1. 用 2SDR 對所有粒子去雜訊。
2. 在去雜訊的影像上做免參考對齊，三次迭代，得到每張影像的旋轉角與位移。
3. 把這些參數套用到**原始影像**。
4. 以原始影像再對齊兩次。
5. 把重新擺放的原始影像交給 RELION 或 ISAC 做二維分類。

這個流程的第一階段用高階奇異值分解（higher-order singular value decomposition，HOSVD）[@delathauwer2000] 代替交替更新，並固定 $(p_0,q_0)=(25,25)$、$r=50$，兩者都是為了速度。

論文先用模擬影像測試：為每個參考找最像的影像，看它們是否真的來自同一個方向。訊噪比 0.01 時，去雜訊使正確率由 3.5% 升到 11.2%；訊噪比 0.05 時，由 61.5% 升到 94.4%。離焦較小、對比較差時，是 51.3% 對 93.7%。

### 小實驗：影像越多，幫助越大

2SDR 靠很多張相似的影像互相平均。以下用 $48\times48$ 的影像、20 個方向，看去雜訊之後，最像的另一張影像是不是來自同一個方向。左圖固定 600 張、改變訊噪比；右圖固定訊噪比 0.1、把張數由 300 加到 4,800，並比較同方向的影像朝向一致，或每張再隨機旋轉。比對時都搜尋所有平面內旋轉角。

{{fig prepro | 最像的另一張影像來自同一觀看方向的比例。灰線是隨便猜的 1/20。}}

{{out prepro}}

**朝向一致時，效果很明顯。** 600 張、訊噪比 0.1 時，正確比例由 {{v prepro.n10r:.2f}} 升到 {{v prepro.n10f:.2f}}（固定秩）；訊噪比 0.2 時由 {{v prepro.n20r:.2f}} 升到 {{v prepro.n20f:.2f}}。

**張數越多，2SDR 進步越多。** 直接比對兩張含雜訊影像，張數由 300 加到 4,800，正確比例只由 {{v prepro.g300r:.2f}} 變成 {{v prepro.g4800r:.2f}}；先去雜訊則由 {{v prepro.g300f:.2f}} 升到 {{v prepro.g4800f:.2f}}。影像多了，子空間估得更準，每一張都受益。

**每張隨機旋轉時，需要更多影像。** 旋轉讓 20 種影像變成連續的一大族，低秩子空間要裝的東西多得多。4,800 張時，正確比例由 {{v prepro.s4800r:.2f}} 升到 {{v prepro.s4800f:.2f}}，而且還在隨張數增加。所以先粗略對齊、再做 2SDR，效果最好。

SURE 與 GIC 求的是平均重建誤差最小，在這裡選的維度很小；要比對影像時，固定較大的秩通常更好。Pre-Pro 也用較大的固定秩，論文給的理由是速度。

::: detail 程式：比對實驗（全部跑完約三分半鐘）
{{code prepro}}
:::

### 對 RELION 與 ISAC 的影響

論文在同一批粒子上比較加與不加前處理：

| 資料 | 程式 | 指標 | 不加 | 加 |
|---|---|---|---|---|
| 70S 核糖體 | RELION | 良好類別數 | 18 | 24 |
| β-半乳糖苷酶 | RELION | 良好類別數 | 9 | 13 |
| 70S 核糖體 | ISAC | 時間（小時） | 2.85 | 1.89 |
| β-半乳糖苷酶 | ISAC | 時間（小時） | 1.58 | 1.14 |
| 80S 核糖體 | ISAC | 時間（小時） | 124.5 | 105.35 |

80S 核糖體的前處理本身不到一小時。最終解析度方面，膜蛋白 TRPV1 的八組比較全部進步，幅度是 0.06 到 0.22 Å；80S 本來就有 3.10 Å，加上前處理後維持 3.10 Å，分類時間少了約 19 小時。

留下來的粒子也變多。ISAC 加上前處理後，70S 的保留比例由 78% 升到 88%，β-半乳糖苷酶由 58% 升到 67%；小型資料的二維分類時間省下三到四成。

改善從哪裡來，可以分三點說明：

- 改善的是起點。RELION 與 ISAC 看到的仍是原始影像，高解析度的訊號一點也沒少。
- 分類的概似函數有很多局部極大值，好的起點會落在較好的那一個，也收斂得較快。這和[[em_inference]]談的初始值問題相同。
- 良好類別變多，留下的粒子就變多，解析度也跟著受益。

## 適用設定與未來方向 {#limits}

照下面的順序準備資料，2SDR 的效果最好：

- **先白化與正規化。** SURE 直接用到 $\sigma^2$，各張顯微照片的雜訊強度要先調成一致。
- **先對齊。** 同方向的影像朝向一致時，列與行的結構最清楚。RE2DC 把對齊和 2SDR 放進同一個迴圈，見[[lab_alignment]]。影像還沒對齊時，也可以用[[dimension_reduction]]介紹的可轉向 PCA。
- **先校正 CTF 的相位。** 不同離焦的影像才能放在一起找共同的方向。
- **依用途選維度。** 要重建影像就用 SURE 與 GIC；要比對或分類，可以像 Pre-Pro 那樣固定較大的秩，把變異小但能分辨類別的方向也留下來。

論文已經示範兩個延伸：把兩階段降維推廣到三維密度圖，以及放進二維分類之前當前處理。接著往下走，就是[[lab_em2sdr]]：不重建大量密度圖，直接由二維投影估計三維的變化。

## 接到主線 {#links}

2SDR 的輸出是每張影像幾十個分數，後面可以接任何分群方法，見[[classification_2d]]。對齊的方法在[[alignment_2d]]。[[lab_gamma_sup]]介紹不必指定類別數的分群，RE2DC [@re2dc] 把 2SDR 與它接成完整的二維分類流程。

::: key 這一頁的重點
- H_MPCA 的共變異數有三層特徵值：訊號、包絡內的其餘變化、白雜訊。兩個階段各切開一層。
- SURE 用真正的自由度當懲罰。估計子空間的代價由特徵值的分式給出，比參數個數大。
- 只做一次大維度的 MPCA 就能算出所有候選維度的 SURE；選好之後重新配適會再準一點。
- $c>\sigma^2$ 的意思是每個方向的訊號要大於保留它的雜訊代價，SURE 才會選到真實維度。
- 影像有列與行的結構，2SDR 正好用上它：合成粒子與論文的 70S 資料，三種訊噪比的重建誤差都比 PCA 小。
- Pre-Pro 用去雜訊影像求對齊參數，分類仍用原始影像。起點變好，留下的粒子變多，分類也更快；影像越多，效果越明顯。
:::

下一頁[[lab_gamma_sup]]處理降維之後的問題：不知道有幾類、又有很多雜亂影像時，怎麼分群。
