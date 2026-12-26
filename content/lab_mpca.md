---
title: MPCA 的統計理論：Kronecker 包絡、漸近分布與維度檢定
short: MPCA 理論
subtitle: 影像本來是矩陣。這一頁說明多線性主成分分析在母體上找的是什麼、樣本估計有多準，以及為什麼它比另外兩種 PCA 需要的樣本少。
formula: $\vec(X)=\vec(M)+(B_0\otimes A_0)\vec(U)+\vec(E)$
card: Kronecker 包絡模型、母體解、漸近變異數的逐行推導、效率比較與解釋變異的檢定，附蒙地卡羅核對。
---
[[dimension_reduction]]介紹過多線性主成分分析（multilinear principal component analysis，MPCA）的交替更新，也看到它在影像很少時比主成分分析（principal component analysis，PCA）準。那裡留下兩個沒有回答的問題：它估計的母體量到底是什麼？準多少，能不能算出來？

本頁依 [-@hung2012] 發表在 *Biometrika* 的論文回答這兩個問題。演算法本身由 [-@ye2005] 提出，這篇論文補上統計理論：模型、母體解、漸近分布、效率比較與維度檢定。

::: win 核心優勢
估計的參數從 $pq$ 的量級降到 $p+q$ 的量級，而且省多少有公式可以算。$64\times64$ 的影像、訊雜比 0.1 時，要把子空間誤差壓到 5%，MPCA 只要 {{v plan.a0:.0f}} 張影像，向量化 PCA 要 {{v plan.a2:,.0f}} 張。
:::

## 模型：包住主成分的最小矩陣子空間 {#model}

令 $X\in\R^{p\times q}$ 是一張影像，像素數 $d=pq$。向量化 PCA 的模型是

$$
\vec(X-M)=\Gamma\nu+\vec(E),\qquad \Gamma\T\Gamma=I_{r_0},\quad \E\nu=0,\quad \Cov(\vec E)=\sigma^2I_{pq},
$$ (eq:pcamodel)

$\Gamma$ 的每一行 $g_j$ 是一張長度 $pq$ 的主成分影像，$\nu\in\R^{r_0}$ 是係數，與雜訊 $E$ 獨立。這個模型沒有用到影像是矩陣這件事。

現在把每個 $g_j$ 摺回 $p\times q$ 的矩陣 $G_j$，並尋找兩組共用基底 $A_0\in\R^{p\times p_0}$、$B_0\in\R^{q\times q_0}$，使所有主成分影像都能寫成 $G_j=A_0W_jB_0\T$。用 $\vec(A_0W_jB_0\T)=(B_0\otimes A_0)\vec(W_j)$，這等於要求

$$
\operatorname{span}(\Gamma)\subseteq\operatorname{span}(B_0\otimes A_0).
$$

符合條件的子空間很多，最小的那一個叫 $\Gamma$ 的 **Kronecker 包絡**（Kronecker envelope）[@li2010folding]。

::: proof 最小包絡存在而且唯一
$G_j=A_0W_jB_0\T$ 對某個 $W_j$ 成立，若且唯若 $G_j$ 的行空間落在 $\operatorname{span}(A_0)$，且 $G_j\T$ 的行空間落在 $\operatorname{span}(B_0)$。

必要性直接由式子看出。充分性：若兩個包含關係都成立，$A_0A_0\T G_j=G_j$ 且 $G_jB_0B_0\T=G_j$，所以

$$
G_j=A_0A_0\T G_jB_0B_0\T=A_0\,(A_0\T G_jB_0)\,B_0\T,
$$

取 $W_j=A_0\T G_jB_0$ 即可。

因此 $A_0$ 必須包含所有 $G_j$ 的行空間，$B_0$ 必須包含所有 $G_j\T$ 的行空間。最小的選擇是

$$
\operatorname{span}(A_0)=\operatorname{span}[G_1,\dots,G_{r_0}],\qquad
\operatorname{span}(B_0)=\operatorname{span}[G_1\T,\dots,G_{r_0}\T] .
$$

兩個空間都由 $\operatorname{span}(\Gamma)$ 唯一決定，換一組 $\Gamma$ 的基底只是重新組合 $G_j$，不改變這兩個空間。
:::

寫成 $\Gamma=(B_0\otimes A_0)G$，$G\in\R^{p_0q_0\times r_0}$，並令 $\vec(U)=G\nu$，式 [[eq:pcamodel]] 就變成

$$
X=M+A_0UB_0\T+E,\qquad U\in\R^{p_0\times q_0} .
$$ (eq:mpcamodel)

{{concept kron | 兩種模型要估的東西。MPCA 把一大塊長基底換成兩組短基底。}}

所以 MPCA 模型不是額外的限制。任何 PCA 模型都有一個 Kronecker 包絡，差別只在它夠不夠小。最壞的情形是 $p_0=p$、$q_0=q$，這時摺成矩陣沒有任何好處。

### 有效維度與 Kronecker 維度

這裡有兩種維度。$r_0$ 叫有效維度，是訊號真正變化的方向數；$(p_0,q_0)$ 叫 Kronecker 維度，是包住它需要的列、行基底數。兩者滿足 $r_0\le p_0q_0$。

用兩個極端例子就能看出差別。設主成分影像只有一張，$r_0=1$：

- $G_1=ab\T$，秩為 1。包絡是 $1\times1$，沒有浪費。
- $G_1=I_p/\sqrt p$，一條對角線。行空間與列空間都是整個 $\R^p$，包絡是 $p\times p$，要用 $p^2$ 維去包住 1 維的變化。

兩張主成分影像的例子可以手算。取 $3\times3$ 影像，

$$
G_1=\begin{pmatrix}1&0&0\\0&0&0\\0&0&0\end{pmatrix},\qquad
G_2=\begin{pmatrix}0&0&0\\0&1&0\\0&0&0\end{pmatrix}.
$$

$G_1$ 只用到第 1 列第 1 行，$G_2$ 只用到第 2 列第 2 行。合起來的行空間是前兩個座標，列空間也是，所以 $p_0=q_0=2$，包絡有 4 維。多出來的兩維是第 1 列第 2 行與第 2 列第 1 行，那裡沒有訊號。這是 Kronecker 結構的代價：只要某一列和某一行都用得到，它們的交叉位置就必須一起留下。

對角線並不比水平線複雜，只是它不順著像素的列與行。以下用 ASPIRE 的 `Simulation` 產生沒有雜訊的投影影像，看兩種方法保留 95% 變異各需要幾維。

{{fig envelope | 左邊三張是三組資料各取一例。右圖比較達到 95% 變異時，兩種子空間各有多少自由參數；縱軸是對數。}}

{{out envelope}}

所有投影方向混在一起時，PCA 要 {{v envelope.r_view}} 維，MPCA 要 $5\times5={{v envelope.m_view}}$ 維，維度多了，要估計的參數卻只有 PCA 的 $1/{{v envelope.ratio_view:.0f}}$。只有平面內旋轉的那一組，維度的差距更明顯（{{v envelope.r_spin}} 對 {{v envelope.m_spin}}）。

包絡比主成分空間大，多出來的 $p_0q_0-r_0$ 個方向只有雜訊。論文指出這時還可以再做一次降維，這個想法後來發展成[[lab_2sdr|兩階段降維]]。

::: detail 程式：用 ASPIRE 影像比較兩種維度
{{code envelope}}
:::

## 母體解：MPCA 找的是什麼 {#population}

令 $\Sigma=\Cov(\vec X)$。給定工作維度 $(\tilde p,\tilde q)$，MPCA 的母體問題是

$$
\max_{A\T A=I_{\tilde p},\ B\T B=I_{\tilde q}}\ \E\|A\T(X-M)B\|_F^2
=\max_{A,B}\ \tr\{(B\otimes A)\T\Sigma(B\otimes A)\} .
$$ (eq:pop)

目標函數連續，可行集合是緊緻的，所以最大值一定達得到。接著要問最大值在哪裡，特別是 $(\tilde p,\tilde q)$ 選錯的時候。

論文假設 $\E(UU\T)$ 與 $\E(U\T U)$ 都可逆，而且各自的特徵值互不相同。可逆保證每個列、行方向真的有訊號；特徵值相異讓個別的 $a_i$、$b_j$ 有明確定義。只關心子空間時，後者可以放寬。

::: thm 母體解與真實子空間的關係
在模型 [[eq:mpcamodel]] 與上述條件下，母體解 $(A,B)$ 滿足：

- 維度給夠（$\tilde p\ge p_0$、$\tilde q\ge q_0$）：$\operatorname{span}(A)\supseteq\operatorname{span}(A_0)$，$\operatorname{span}(B)\supseteq\operatorname{span}(B_0)$。
- 維度給少，而且母體解唯一時：不足的那一側落在真實子空間裡面，是它的真子空間；給夠的那一側仍然包住真實子空間。

所以 $(\tilde p,\tilde q)=(p_0,q_0)$ 時，MPCA 找到的正是 Kronecker 包絡。
:::

::: proof 代入模型，逐項展開
把 $X-M=A_0UB_0\T+E$ 代入。$U$ 與 $E$ 獨立，$\E E=0$，交叉項為零：

$$
\begin{aligned}
\E\|A\T(X-M)B\|_F^2
&=\E\|A\T A_0UB_0\T B\|_F^2+\E\|A\T EB\|_F^2\\
&=\E\tr\big(A\T A_0\,U\,[B_0\T BB\T B_0]\,U\T A_0\T A\big)+\tilde p\tilde q\,\sigma^2 .
\end{aligned}
$$

第二項與 $A,B$ 無關，因為 $\tr\{(B\otimes A)\T\sigma^2I(B\otimes A)\}=\sigma^2\tilde p\tilde q$。

中括號裡的矩陣滿足 $B_0\T BB\T B_0\preceq I_{q_0}$，等號成立若且唯若 $\operatorname{span}(B_0)\subseteq\operatorname{span}(B)$。

**$\tilde q\ge q_0$ 時**，等號做得到，而且不論 $A$ 是什麼，取等號都不會更差。剩下的問題是

$$
\max_A\ \tr\{A\T A_0\,\E(UU\T)\,A_0\T A\} .
$$

$A_0\E(UU\T)A_0\T$ 恰有 $p_0$ 個非零特徵值，特徵向量在 $\operatorname{span}(A_0)$ 內。$\tilde p\ge p_0$ 時，最佳的 $A$ 包含全部 $p_0$ 個；$\tilde p<p_0$ 時，最佳的 $A$ 是前 $\tilde p$ 個，仍在 $\operatorname{span}(A_0)$ 內。

**兩側都不足時**，$A$ 若有一部分落在 $A_0$ 的正交補，那一部分對第一項沒有貢獻。把它換成 $\operatorname{span}(A_0)$ 內還沒用到的方向，目標不會變小；$\E(UU\T)$ 可逆時可以嚴格變大。$B$ 同理。
:::

維度給夠時一定包得住，這個性質很實用：可以先用寬鬆的維度算一次，再從裡面挑。2SDR 的選秩程序就靠它。

### 和另外兩種方法的母體關係

(2D)²PCA [@zhang2005] 直接對 $\E\{(X-M)(X-M)\T\}$ 與 $\E\{(X-M)\T(X-M)\}$ 做特徵分解，不迭代。代入模型，並記 $P_B=BB\T$：

$$
\begin{aligned}
\text{(2D)²PCA：}\quad&\E\{(X-M)(X-M)\T\}=A_0\E(UU\T)A_0\T+q\,\sigma^2I_p,\\
\text{MPCA：}\quad&\E\{(X-M)P_{B}(X-M)\T\}=A_0\E(UU\T)A_0\T+\tilde q\,\sigma^2I_p\qquad(\tilde q\ge q_0).
\end{aligned}
$$ (eq:noisefloor)

兩個矩陣的特徵向量相同，特徵值只差常數 $(q-\tilde q)\sigma^2$。所以在母體上，兩種方法的答案一樣。差別在雜訊底：(2D)²PCA 把 $q$ 行的雜訊全部加進來，MPCA 只加 $\tilde q$ 行。有限樣本下，雜訊底越高，特徵向量的估計變異越大。後面的漸近分布一節把這句話變成公式。

向量化 PCA 瞄準的則是比較小的 $\operatorname{span}(\Gamma)$。只有 $r_0=p_0q_0$ 時，三種方法才瞄準同一個子空間。

### 在含雜訊的影像上看雜訊底

式 [[eq:noisefloor]] 可以直接在影像上看到。以下用 ASPIRE 產生 150 張 $48\times48$ 的投影影像，加入白雜訊，訊雜比 0.05，然後比較兩種列方向矩陣的特徵值。

{{fig floor | 左：列方向矩陣的特徵值，除以 $\sigma^2$；虛線是理論雜訊底 48 與 6。右：每個估計出來的列方向，有多少落在乾淨影像的 6 維列子空間裡。}}

左圖中，(2D)²PCA 的特徵值散在 48 附近，前幾個只比其他的高一點，訊號幾乎淹沒在雜訊的起伏裡。MPCA 先把每列的 48 個像素壓成 6 個數，雜訊底降到 6，同樣的訊號就突出來了。右圖是結果：第三個列方向的準確度差很多，整個 6 維子空間的一致程度由 {{v floor.a1:.2f}} 提高到 {{v floor.a:.2f}}。

第五、六個方向兩種方法都估不好。這兩個方向的訊號太弱，150 張影像不夠。左圖的第六與第七個特徵值之間雖有一個落差，但不能據此認定有六個訊號方向：$\widehat B$ 是配合 6 維的 $\widehat A$ 挑出來的，這六個方向上的雜訊也一起被放大了。

{{run floor | 比較兩種雜訊底}}

### 主成分之間沒有共同的排序

PCA 的主成分按特徵值排序，MPCA 的 $a_i$ 與 $b_j$ 也各自排序，兩種順序不能直接互換。設 $U$ 的元素互不相關，變異數排成矩陣

$$
C=\begin{pmatrix}4&4\\7&0.5\end{pmatrix},\qquad C_{ij}=\Var(U_{ij}).
$$

此時兩種方法的特徵向量相同，都是 $b_j\otimes a_i$。PCA 按 $C_{ij}+\sigma^2$ 排，第一主成分是最大的 $C_{21}=7$，也就是 $b_1\otimes a_2$。MPCA 的列方向按列和排：第一列 $4+4=8$，第二列 $7+0.5=7.5$，所以 $a_1$ 排在前面；行方向按行和排，$11$ 對 $4.5$，$b_1$ 在前。排在最前面的配對是 $b_1\otimes a_1$，變異數只有 4，不是最大的那個。

所以不能拿「MPCA 的第一個基底」和「第一主成分」對照，也不能假設 $(\tilde p,\tilde q)$ 取小一點，留下的就是變異最大的幾個方向。

## 演算法與計算量 {#algorithm}

母體解沒有閉式解，因為 $A$ 的方程式裡有 $B$，$B$ 的方程式裡有 $A$。實作採用 Ye 的交替最小平方：固定一邊，另一邊就是普通的特徵值問題。

```pseudo
# MPCA(X[1..n], p0, q0)
Xbar ← X 的平均；每張影像減去 Xbar
A, B ← 列、行共變異數的前 p0、q0 個特徵向量    // (2D)²PCA 當起點
repeat
  A ← Σ X_k B B' X_k' 的前 p0 個特徵向量
  B ← Σ X_k' A A' X_k 的前 q0 個特徵向量
until ‖B B' − 上一輪的 B B'‖ 夠小
return A, B, U_k = A' X_k B
```

論文從隨機的 $A$ 開始，並建議多試幾個起點。這裡改用 (2D)²PCA 的解，因為上一節說明過，維度給夠時它在母體上就是正確答案，通常離解不遠。

每一輪的計算量分三部分：

- 算 $X_kB$：$O(npq\,q_0)$。
- 組成 $p\times p$ 的矩陣：$O(np^2q_0)$。
- 特徵分解：$O(p^3)$。

另一側對稱。$p=q$ 時每輪約 $O(np^2(p_0+q_0)+p^3)$，也就是對像素數線性、對影像張數線性，外加一個小矩陣的特徵分解。向量化 PCA 若把共變異數建出來，矩陣是 $p^2\times p^2$，光儲存就要 $p^4$ 個數。$p=q=256$ 時，前者的矩陣有 6.6 萬個元素，後者有 43 億個。

以下是本頁各個模擬共用的程式。`two_d_pca` 是起點，也是比較的對象。

::: detail 共用程式
{{code _mpca}}
:::

## 漸近分布 {#asymptotic}

以下設 $(\tilde p,\tilde q)=(p_0,q_0)$。論證分三層：樣本共變異數有中央極限定理；$\widehat A,\widehat B$ 是它的函數，所以可以線性化；線性化之後，漸近變異數就是導數乘上樣本共變異數的變異數。

樣本共變異數滿足 $\sqrt n\,\vec(S_n-\Sigma)\to N(0,\Sigma_N)$，這只需要有限的四階動差。$\widehat A,\widehat B$ 是 $S_n$ 的平滑函數，所以由 delta 法，$\widehat A,\widehat B$ 與投影矩陣 $P_{\widehat B\otimes\widehat A}$ 都是 $\sqrt n$ 一致，而且漸近常態。需要算的只有導數。平滑這一點需要特徵值相異的條件：兩個特徵值重合時，資料稍微變動，特徵向量就可能轉很大的角度，導數不存在。此時個別的 $\widehat a_i$ 沒有漸近常態，但它們張成的子空間仍然有。

論文把導數寫成 $m^2$ 維的矩陣（$m=pq$），適合證明，不容易看出大小。以下用同一個擾動論證 [@sibson1979]，但改算每一個夾角，會得到很短的式子。

### 第一步：另一側的誤差沒有一階影響

$\widehat A$ 是 $n^{-1}\sum_k(X_k-\bar X)P_{\widehat B}(X_k-\bar X)\T$ 的特徵向量，裡面有估計出來的 $\widehat B$。看起來 $\widehat B$ 的誤差會傳過來，實際上一階項為零。

::: proof $\dot B$ 對列方向的一階影響為零
設 $B$ 有微小變動 $\dot B$。由 $B\T B=I$ 微分，$\dot B\T B+B\T\dot B=0$。列方向矩陣的變動是

$$
\begin{aligned}
&\E\{(X-M)(\dot BB\T+B\dot B\T)(X-M)\T\}\\
&\quad=A_0\,\E\{U\,B_0\T(\dot BB\T+B\dot B\T)B_0\,U\T\}A_0\T+\sigma^2\tr(\dot BB\T+B\dot B\T)\,I_p .
\end{aligned}
$$

維度正確時 $\operatorname{span}(B)=\operatorname{span}(B_0)$，可以寫 $B_0=B\eta$，$\eta$ 是正交矩陣。於是

$$
B_0\T(\dot BB\T+B\dot B\T)B_0=\eta\T(B\T\dot B+\dot B\T B)\eta=0,
$$

第二項的跡是 $2\tr(B\T\dot B)=0$。兩項都消失。
:::

所以在一階近似下，可以把 $\widehat B$ 當成已知的 $B$，只看

$$
\widehat\Sigma_B=\frac1n\sum_kX_kP_BX_k\T .
$$

（以下不失一般性設 $M=0$。）這一步要求維度正確；$\tilde q\ne q_0$ 時，上面的 $\eta$ 不再是正交方陣，論證不成立。

### 第二步：一個夾角的變異數

令 $\E(UU\T)$ 的特徵值為 $d_1>\cdots>d_{p_0}$，由式 [[eq:noisefloor]]，$\E(XP_BX\T)$ 的特徵值是

$$
\lambda_i=d_i+q_0\sigma^2\ (i\le p_0),\qquad \lambda_\ell=q_0\sigma^2\ (\ell>p_0).
$$

::: proof 夾角 $a_\ell\T\widehat a_i$ 的漸近變異數
對稱矩陣的一階擾動公式給出，$\ell>p_0\ge i$ 時

$$
a_\ell\T\widehat a_i\approx\frac{a_\ell\T\widehat\Sigma_B\,a_i}{\lambda_i-\lambda_\ell}=\frac{a_\ell\T\widehat\Sigma_Ba_i}{d_i} .
$$

看分子。$a_\ell$ 與 $A_0$ 正交，所以 $a_\ell\T X_k$ 只剩雜訊。令 $e_{kj}=a_\ell\T E_kb_j$，它服從 $N(0,\sigma^2)$，並令 $w_{kj}=a_i\T X_kb_j$，

$$
a_\ell\T\widehat\Sigma_Ba_i=\frac1n\sum_{k=1}^n\sum_{j=1}^{q_0}e_{kj}\,w_{kj} .
$$

雜訊是白的而且常態，不同方向的分量互相獨立，因此 $e_{kj}$ 與 $w_{kj}$ 獨立，不同 $j$ 的 $e_{kj}$ 也獨立。平均為零，變異數為

$$
\begin{aligned}
\Var\Big(\sum_je_{kj}w_{kj}\Big)&=\sum_j\E(e_{kj}^2)\,\E(w_{kj}^2)\\
&=\sigma^2\,\E\sum_j(a_i\T X_kb_j)^2\\
&=\sigma^2\,a_i\T\E(XP_BX\T)a_i=\sigma^2\lambda_i .
\end{aligned}
$$

除以 $d_i^2$，再用中央極限定理。
:::

$$
\sqrt n\;a_\ell\T\widehat a_i\ \to\ N\Big(0,\ \frac{\sigma^2(d_i+q_0\sigma^2)}{d_i^2}\Big),\qquad \ell>p_0\ge i .
$$ (eq:angle)

分子有兩項。$\sigma^2d_i$ 來自雜訊乘訊號，$q_0\sigma^4$ 來自雜訊乘雜訊。訊雜比低的時候第二項主導，它的係數正是投影後剩下的行數 $q_0$。推導沒有要求 $U$ 是常態，只用到雜訊是白的常態雜訊。

代入數字會比較有感覺。取 $p=q=64$、$p_0=q_0=8$、$\sigma^2=1$，並設 $\Cov(\vec U)=T=\tau I$，訊雜比 0.1 對應 $\tau=0.1\times4096/64=6.4$，所以 $d_i=8\tau=51.2$。$n=100$ 張影像時：

- MPCA 的每個夾角，變異數是 $(51.2+8)/51.2^2/100\approx0.00023$。與 $A_0$ 正交的方向有 56 個，加總後 $\widehat a_i$ 偏離子空間的 $\sin^2$ 約 0.0126，也就是大約 $6.5^\circ$。
- 把 $q_0=8$ 換成 $q=64$（下一節的 (2D)²PCA），$\sin^2$ 約 0.0246，大約 $9^\circ$。
- 向量化 PCA 沒有加總帶來的訊號增強，間距只有 $\tau=6.4$，正交方向卻有 4,032 個。同樣的算式得到約 7.3，超過 $\sin^2$ 的上限 1。這表示一階展開不成立，100 張影像不足以定出這些主成分。

MPCA 的好處在這裡看得很清楚：間距 $d_i=q_0\tau$ 是 $q_0$ 行訊號加起來的，每張影像等於提供了 $q_0$ 個樣本。

### 第三步：整個子空間的誤差

子空間的誤差用投影矩陣的 Frobenius 距離量。

::: proof 投影矩陣的漸近均方誤差
$P_{\widehat A}$ 的一階變動是 $\dot P_A=\sum_{i\le p_0}\sum_{\ell>p_0}(a_\ell a_i\T+a_ia_\ell\T)(a_\ell\T\widehat a_i)$，各項彼此正交，所以

$$
\|\dot P_A\|_F^2=2\sum_{i\le p_0}\sum_{\ell>p_0}(a_\ell\T\widehat a_i)^2 .
$$

Kronecker 積的變動是 $\dot P=\dot P_B\otimes P_A+P_B\otimes\dot P_A$。取平方時用 $\|C\otimes D\|_F^2=\|C\|_F^2\|D\|_F^2$，交叉項是 $2\tr(\dot P_BP_B)\tr(P_A\dot P_A)$。$\dot P_A$ 只連接子空間與它的正交補，$\tr(P_A\dot P_A)=0$。因此

$$
\|\dot P\|_F^2=p_0\|\dot P_B\|_F^2+q_0\|\dot P_A\|_F^2 .
$$

代入式 [[eq:angle]]，$\ell$ 有 $p-p_0$ 個選擇；行方向把 $d_i$ 換成 $\E(U\T U)$ 的特徵值 $e_j$，$q_0$ 換成 $p_0$。
:::

$$
\begin{aligned}
n\,\E\|P_{\widehat B\otimes\widehat A}-P_{B_0\otimes A_0}\|_F^2\to{}&
2q_0(p-p_0)\sum_{i\le p_0}\frac{\sigma^2(d_i+q_0\sigma^2)}{d_i^2}\\
&+2p_0(q-q_0)\sum_{j\le q_0}\frac{\sigma^2(e_j+p_0\sigma^2)}{e_j^2} .
\end{aligned}
$$ (eq:mse)

$p$ 與 $q$ 以相加的方式出現，不是相乘。這是把影像當矩陣看待的主要收穫。

## 和另外兩種 PCA 比效率 {#efficiency}

### (2D)²PCA

(2D)²PCA 的列方向矩陣用 $I_q$ 代替 $P_B$。重複第二步，$j$ 的加總從 $q_0$ 行變成 $q$ 行，$\lambda_i^*=d_i+q\sigma^2$，間距 $d_i$ 不變。漸近變異數變成 $\sigma^2(d_i+q\sigma^2)/d_i^2$，比 MPCA 多了

$$
\frac{\sigma^2(d_i+q\sigma^2)}{d_i^2}-\frac{\sigma^2(d_i+q_0\sigma^2)}{d_i^2}=\frac{(q-q_0)\,\sigma^4}{d_i^2} .
$$ (eq:extra)

論文證明的是更強的矩陣版本：在 $\vec(X)$ 為常態時，兩個投影矩陣的漸近共變異數相減是半正定的，只有 $(p_0,q_0)=(p,q)$ 時才相等。多出來的部分正是那 $q-q_0$ 行純雜訊造成的。多做幾次迭代，就能把它們排除。

### 向量化 PCA

設 $\Cov(\vec U)=T$ 滿秩，這樣三種方法瞄準同一個 $p_0q_0$ 維子空間。令 $T$ 的特徵值為 $\kappa_1,\dots,\kappa_{p_0q_0}$。同樣的一階論證 [@anderson1963] 給出

$$
n\,\E\|\widehat P_{\rm PCA}-P\|_F^2\to2(pq-p_0q_0)\sum_{j=1}^{p_0q_0}\frac{\sigma^2(\kappa_j+\sigma^2)}{\kappa_j^2} .
$$ (eq:pcamse)

::: proof 向量化 PCA 的漸近誤差
令 $\gamma_j$（$j\le p_0q_0$）是訊號方向，$\gamma_\ell$ 是正交補的方向，$x_k=\vec(X_k)$。同樣用一階擾動，

$$
\gamma_\ell\T\widehat\gamma_j\approx\frac{\gamma_\ell\T S_n\gamma_j}{\kappa_j}
=\frac1{\kappa_j}\cdot\frac1n\sum_k(\gamma_\ell\T x_k)(\gamma_j\T x_k) .
$$

分母是特徵值間距 $(\kappa_j+\sigma^2)-\sigma^2=\kappa_j$。$\gamma_\ell\T x_k$ 是純雜訊，變異數 $\sigma^2$，與 $\gamma_j\T x_k$ 獨立，後者的二階動差是 $\kappa_j+\sigma^2$。所以

$$
n\,\E(\gamma_\ell\T\widehat\gamma_j)^2\to\frac{\sigma^2(\kappa_j+\sigma^2)}{\kappa_j^2} .
$$

對 $p_0q_0$ 個 $j$ 與 $pq-p_0q_0$ 個 $\ell$ 加總，再乘上投影矩陣距離的係數 2。
:::

每個 $\gamma_j$ 要避開的方向有 $pq-p_0q_0$ 個，這是向量化 PCA 誤差大的來源。

取 $T=\tau I$ 可以把三者放在同一條式子裡比較。這時 $d_i=q_0\tau$、$e_j=p_0\tau$，式 [[eq:mse]] 與 [[eq:pcamse]] 相除，$\tau$ 與 $\sigma^2$ 完全消掉：

$$
\frac{\text{PCA 的誤差}}{\text{MPCA 的誤差}}=\frac{p_0q_0(pq-p_0q_0)}{p_0(p-p_0)+q_0(q-q_0)} .
$$

右邊就是兩種子空間的自由參數個數之比。參數少幾倍，誤差就小幾倍，和訊雜比無關。以 $p=q=64$、$p_0=q_0=8$ 為例，比值是 $64\times4032/896=288$。

列方向對 (2D)²PCA 的比值則是

$$
\frac{\tau+(q/q_0)\,\sigma^2}{\tau+\sigma^2},
$$

訊號強時接近 1，雜訊主導時接近 $q/q_0$。這兩個比值是由上面的展開直接得到的特例，論文只以參數個數比較 PCA，沒有列出這兩個式子。

### 換算成需要的影像張數

誤差以 $1/n$ 下降，所以漸近公式可以反過來用：先決定能接受的誤差，再算要幾張影像。把 $\|\widehat P-P\|_F^2$ 除以它的上限 $2p_0q_0$，要求不超過 5%。設定同上，$p=q=64$、$p_0=q_0=8$、$T=\tau I$，訊雜比定義為 $\tau p_0q_0/(pq\sigma^2)$。

{{fig plan | 把子空間誤差壓到 5% 需要的影像張數，由式 [[eq:mse]] 與 [[eq:pcamse]] 反推。兩軸都是對數。}}

{{out plan}}

訊雜比 0.1 時，MPCA 只要 {{v plan.a0:.0f}} 張，PCA 要 {{v plan.a2:.0f}} 張。訊雜比降到 0.01，MPCA 要 {{v plan.b0:.0f}} 張，(2D)²PCA 要 {{v plan.b1:.0f}} 張，差 {{v plan.r:.1f}} 倍；PCA 則要三十多萬張。曲線的斜率介於 $-1$ 與 $-2$ 之間，訊雜比越低越陡；圖中訊雜比最低處，MPCA 的斜率約為 $-1.7$。

這張表的設定是 Kronecker 模型成立、$p_0,q_0$ 已知。訊號有一部分落在包絡之外時，把 $(p_0,q_0)$ 取大一些就能減少截斷偏差，參數仍遠少於向量化 PCA。

::: detail 程式：由公式反推張數
{{code plan}}
:::

### 蒙地卡羅核對

{{fig asymp | 左、中：$n=400$ 時兩個夾角的分布，橘線是式 [[eq:angle]]。右：三種方法的子空間誤差乘上 $n$，虛線是理論極限。$14\times12$ 影像，$(p_0,q_0)=(3,2)$，$\sigma^2=2$。}}

{{out asymp}}

夾角的標準差，理論是 {{v asymp.sd1:.3f}} 與 {{v asymp.sd3:.3f}}，模擬得到 {{v asymp.mc1:.3f}} 與 {{v asymp.mc3:.3f}}。右圖中，MPCA 與 (2D)²PCA 的點在 $n=50$ 就已經貼著虛線，前者的誤差約是後者的一半。

PCA 的理論值是 MPCA 的 {{v asymp.rP:.0f}} 倍。影像少的時候，它的點落在虛線下方，不代表它比理論準：投影矩陣的距離有上限 $2p_0q_0=12$，$n=50$ 時 PCA 的誤差是 {{v asymp.p50:.1f}}，已經接近上限的三分之二，一階展開不適用。漸近理論要多少影像才生效，本身也和參數個數有關。

::: detail 程式：漸近分布與效率的模擬
{{code asymp}}
:::

## 解釋變異與維度檢定 {#test}

### 檢定統計量

維度給定後，MPCA 留下的變異占總變異的比例是

$$
\rho(\tilde p,\tilde q)=\frac{\Phi(\tilde p,\tilde q)}{\Phi(p,q)},\qquad
\Phi(\tilde p,\tilde q)=\max_{A,B}\tr(P_{B\otimes A}\Sigma),\quad \Phi(p,q)=\tr\Sigma .
$$

樣本版 $\widehat\rho$ 把 $\Sigma$ 換成 $S_n$。論文檢定

$$
H_0:\rho(\tilde p,\tilde q)\le\rho_0\qquad\text{對}\qquad H_1:\rho(\tilde p,\tilde q)>\rho_0 .
$$

拒絕 $H_0$ 表示有足夠證據說這個維度已經達到要求的解釋比例 $\rho_0$。做法是從小的維度開始依序檢定，第一個拒絕 $H_0$ 的維度就是選出的維度。

::: proof $\widehat\rho$ 的漸近分布
先求 $\Phi$ 對 $\Sigma$ 的導數。$\Phi$ 是一族線性函數 $\tr(P\Sigma)$ 的最大值。$\Sigma$ 變動 $\dot\Sigma$ 時，

$$
\dot\Phi=\tr(P_{B\otimes A}\dot\Sigma)+\tr(\dot P\,\Sigma) .
$$

$(A,B)$ 是最大值點，沿可行方向的一階變化為零，第二項消失。所以估計 $A,B$ 的誤差不影響 $\widehat\Phi$ 的一階行為。

把 $P=P_{B\otimes A}$ 當成固定，令 $u_k=\|A\T(X_k-M)B\|_F^2$、$t_k=\|X_k-M\|_F^2$，則 $\widehat\Phi(\tilde p,\tilde q)\approx\bar u$、$\widehat\Phi(p,q)\approx\bar t$，

$$
\begin{aligned}
\widehat\rho-\rho&=\frac{\bar u}{\bar t}-\rho=\frac{\bar u-\rho\,\bar t}{\bar t}\\
&\approx\frac1{\Phi(p,q)}\cdot\frac1n\sum_{k=1}^n(u_k-\rho\,t_k) .
\end{aligned}
$$

$\E(u_k-\rho t_k)=0$，由中央極限定理，

$$
\sqrt n(\widehat\rho-\rho)\to N\Big(0,\ \frac{\Var(u_k-\rho\,t_k)}{\Phi(p,q)^2}\Big) .
$$
:::

$$
\text{拒絕 }H_0\ \Longleftrightarrow\ \widehat\rho(\tilde p,\tilde q)>\rho_0+\frac{z_\alpha\,\widehat\sigma_\rho}{\sqrt n},\qquad
\widehat\sigma_\rho^2=\frac{\widehat{\Var}(u_k-\widehat\rho\,t_k)}{\widehat\Phi(p,q)^2} .
$$ (eq:test)

$\widehat\sigma_\rho$ 有兩種估法。直接取 $u_k-\widehat\rho\,t_k$ 的樣本變異數，不必假設分布。若 $\vec(X)$ 是常態，$u_k-\rho t_k$ 是二次型 $x\T(P-\rho I)x$，變異數為 $2\tr[\{(P-\rho I)\Sigma\}^2]$，展開後是

$$
\frac{2}{\Phi(p,q)^2}\Big\{\tr[(P\Sigma)^2]-2\rho\,\tr(P\Sigma^2)+\rho^2\tr(\Sigma^2)\Big\} .
$$

::: proof 二次型的變異數
設 $x\sim N(0,\Sigma)$、$M$ 對稱。寫 $x=\Sigma^{1/2}z$，並把 $\Sigma^{1/2}M\Sigma^{1/2}$ 對角化為 $Q\diag(c_i)Q\T$，則

$$
x\T Mx=z\T\Sigma^{1/2}M\Sigma^{1/2}z=\sum_ic_i\tilde z_i^2,\qquad \tilde z=Q\T z\sim N(0,I) .
$$

$\tilde z_i^2$ 互相獨立，變異數都是 2，所以

$$
\Var(x\T Mx)=2\sum_ic_i^2=2\tr[(M\Sigma)^2] .
$$

代入 $M=P-\rho I$：

$$
\begin{aligned}
\tr[\{(P-\rho I)\Sigma\}^2]&=\tr(P\Sigma P\Sigma)-\rho\tr(P\Sigma\Sigma)-\rho\tr(\Sigma P\Sigma)+\rho^2\tr(\Sigma^2)\\
&=\tr[(P\Sigma)^2]-2\rho\tr(P\Sigma^2)+\rho^2\tr(\Sigma^2) .
\end{aligned}
$$
:::

這和論文列出的兩個估計式相同，只是寫法較短。定理假設 $\tilde p\le p_0$、$\tilde q\le q_0$，因為超過之後特徵值重複，個別的主成分不唯一。

### 第一類錯誤與檢定力

模擬用 $16\times16$ 影像、$(p_0,q_0)=(4,4)$，在 $(\tilde p,\tilde q)=(3,3)$ 檢定。把 $\rho_0$ 設成真正的 $\rho(3,3)={{v dimtest.true:.3f}}$，是最容易誤拒的情形。

{{fig dimtest | 左：$\rho$ 恰好等於 $\rho_0$ 時的拒絕率，灰線是名目水準 0.05。右：真實 $\rho$ 超過 $\rho_0$ 多少時，檢定有多少機會發現。}}

{{out dimtest}}

$n=50$ 時，名目 0.05 的檢定實際有 {{v dimtest.e50:.2f}} 的機率誤拒，$n=800$ 降到 {{v dimtest.e800:.2f}}。原因在表的第二欄：$A,B$ 是在同一批資料上挑出來的最大值，$\widehat\rho$ 會偏高。$n=50$ 時偏差 {{v dimtest.b50:.3f}}，和標準誤 {{v dimtest.se50:.3f}} 差不多大。偏差以 $1/n$ 縮小，標準誤以 $1/\sqrt n$ 縮小，所以影像夠多之後偏差才可以忽略。

兩種 $\widehat\sigma_\rho$ 的結果接近，因為模擬資料本來就是常態。實際影像的係數常有厚尾或分群，常態公式可能低估變異，這時用不假設分布的版本比較穩妥，計算上也只是多取一次樣本變異數。

檢定力方面，真實比例比門檻高 0.03 時，$n=100$ 有 {{v dimtest.pw100:.2f}} 的機會拒絕，$n=400$ 則是 {{v dimtest.pw400:.2f}}。

檢定力也可以事先估計。真實比例比門檻高 $\Delta$ 時，要以機率 $1-\beta$ 拒絕，需要

$$
n\approx\Big(\frac{(z_\alpha+z_\beta)\,\sigma_\rho}{\Delta}\Big)^2 .
$$

這裡 $\sigma_\rho\approx{{v dimtest.sr:.3f}}$，取 $\Delta=0.03$、$1-\beta=0.9$，算出 $n\approx{{v dimtest.plan:.0f}}$。模擬中 $n=100$ 與 200 的檢定力是 {{v dimtest.pw100:.2f}} 與 {{v dimtest.pw200:.2f}}，與公式相符；影像少的時候實際值略高，因為 $\widehat\rho$ 本來就偏高。

::: detail 程式：檢定的模擬
{{code dimtest}}
:::

### 依序檢定要注意什麼

由小到大逐一檢定，等於做了很多次檢定。真正達到門檻的維度是 $k_0$ 時，所有 $k<k_0$ 的 $H_0$ 都成立，任何一次誤拒都會讓程序停得太早。所以整個程序選得太小的機率，可以超過單次的 $\alpha$。

不過這個問題比看起來小。$\rho(k,k)$ 隨 $k$ 增加，離門檻還遠的維度幾乎不可能被拒絕，真正有風險的只有 $k_0$ 前面一兩個。相鄰維度的 $\widehat\rho$ 又高度相關，錯誤不會各自獨立累積。實務上可以看 $\widehat\rho$ 與臨界值的整張表，而不是只看停在哪裡：若前後幾個維度都貼著臨界值，選大一點或小一點對後續分析應該沒有影響；若有影響，問題就不在選維度。

::: warn 解釋比例包含雜訊
$\Phi(p,q)=\tr T+pq\sigma^2$，雜訊也算在總變異裡。維度完全正確時，

$$
\rho(p_0,q_0)=\frac{\tr T+p_0q_0\sigma^2}{\tr T+pq\sigma^2}=\frac{s+p_0q_0/(pq)}{s+1},\qquad s=\frac{\tr T}{pq\sigma^2},
$$

$s$ 是訊雜比。低溫電顯影像的 $s$ 常在 0.1 以下，$p_0q_0/(pq)$ 又很小，$\rho$ 連 0.2 都不到，設 $\rho_0=0.95$ 只會把雜訊全部留下。這個檢定適合人臉這類雜訊小的影像。低訊雜比的情形改用風險準則選維度，見[[lab_2sdr]]。
:::

## Olivetti 人臉：100 張影像學出 576 個基底 {#olivetti}

論文用 Olivetti 人臉資料示範：400 張 $64\times64$ 的灰階影像。先以 $\alpha=0.05$、$\rho_0=0.95$ 依序檢定，選出 $(24,24)$。再隨機取 100 張訓練、300 張測試，比較 MPCA 的 $24\times24=576$ 個基底與 PCA 的 576 個主成分，重複 500 次。

資料可以由 scikit-learn 下載，我們重算了一次。

{{out olivetti}}

檢定表和論文的 Table 1 到小數第四位都相同，$(24,24)$ 是第一個 $\widehat\rho$ 超過臨界值的維度（{{v olivetti.r24:.4f}} 對 {{v olivetti.c24:.4f}}）。這個結果要用全部 400 張影像計算才會重現。

重建誤差的部分，論文報告的平均測試誤差是 MPCA $452\pm4$、PCA $2870\pm43$。我們的重算是 MPCA {{v olivetti.m24:.0f}}、PCA {{v olivetti.pca:.0f}}，而只用平均臉就是 {{v olivetti.mean:.0f}}。MPCA 的數字接近，MPCA 較好這一點也一致；PCA 的數字差很多。投影到正交基底不會比只用平均臉更差，論文的 PCA 誤差卻比平均臉還大，所以這裡以重算的 {{v olivetti.ratio:.1f}} 倍差距來解讀，不用原文的六倍。

{{fig olivetti | 100 張訓練、300 張測試，六次隨機分割的平均。橫軸是基底影像的個數，PCA 在 99 個之後就沒有新的方向可用。}}

圖上有兩件事：

1. **基底個數相同而且不多時，PCA 比較好。** 64 個基底時，PCA 的誤差是 {{v olivetti.p8:.0f}}，MPCA 是 {{v olivetti.m8:.0f}}。這很合理：PCA 的基底不受 Kronecker 結構限制，每一個都能表達更多。
2. **PCA 停在 99 個。** 100 張影像扣掉平均，樣本共變異數的秩最多 99。再多的主成分對應零特徵值，方向是任意的。MPCA 的 576 個基底只用到 $2\times24\times40=1920$ 個自由參數，100 張影像各有 64 列、64 行，足夠估計它們，誤差可以繼續下降。

所以 MPCA 的優勢是能用更多基底而不過度擬合。論文把這個現象描述為 MPCA 將資訊分散到較多的基底，有利於局部修正。

::: detail 程式：檢定與重建誤差的重算
{{code olivetti}}
:::

## 適用設定與未來方向 {#limits}

使用 MPCA 時，下面幾件事能讓它發揮得最好：

- **幾十張影像就能用。** 每張影像對列方向提供 $q_0$ 行資料，所以模擬中 $n$ 只有幾十，MPCA 就已接近 $n\to\infty$ 的理論。
- **先白化。** 雜訊是白的，式 [[eq:noisefloor]] 的雜訊項才是單位矩陣的倍數，不改變特徵向量。
- **特徵值接近時，看子空間。** $d_1\approx d_2$ 時，$\widehat a_1$ 與 $\widehat a_2$ 會互相混合，兩者張成的平面仍然穩定，因為式 [[eq:mse]] 只牽涉訊號與雜訊之間的間距 $d_i$。
- **從 (2D)²PCA 出發。** 交替更新只保證收斂到駐點，而 (2D)²PCA 在母體上已經是正確答案，是現成的好起點。
- **每個維度各擬合一次。** 樣本的 $(5,5)$ 解不保證包含 $(4,4)$ 解，換維度時重新擬合即可。

接下來可以往兩個方向延伸。一是**很弱的方向**：$d_i$ 很小時，式 [[eq:angle]] 的分母 $d_i^2$ 會讓變異數變大，低訊雜比下怎麼選維度是下一個問題，[[lab_2sdr]]給了一個答案。二是**包絡很大的訊號**：影像有平面內旋轉、或訊號沿對角線變化時，$(p_0,q_0)$ 會接近 $(p,q)$，在包絡裡再做一次降維就能把多餘的方向去掉，這也是 2SDR 的第二階段。

## 接到主線 {#links}

這一頁補的是[[dimension_reduction]]的理論：那裡看到 MPCA 用較少影像就能估準子空間，這裡算出準多少、需要幾張。

- 降維後的係數可以當成分群的輸入，見[[classification_2d]]。分群看的是影像在子空間裡的相對位置，子空間估得準，類別之間的距離才可信。
- 雜訊的白化與正規化在[[preprocessing]]，那是式 [[eq:pcamodel]] 的雜訊假設能成立的前提。
- 三維密度圖有三個方向，同樣的想法可以多加一組基底，[[lab_em2sdr]]用它描述構形的變化。

::: key 這一頁的重點
- MPCA 估計的是主成分子空間的 Kronecker 包絡。它包含所有訊號方向，也可能多帶一些純雜訊方向。
- 維度給夠時，母體解一定包住真實子空間；維度給少時，解落在真實子空間裡面。
- 夾角的漸近變異數是 $\sigma^2(d_i+q_0\sigma^2)/d_i^2$。(2D)²PCA 把 $q_0$ 換成 $q$，雜訊大時差很多。
- 對向量化 PCA 的優勢來自參數個數：要避開的方向由 $pq$ 的量級降到 $p+q$ 的量級。
- 解釋變異的檢定很容易算，適合訊號強、影像夠多的資料；粒子影像的訊雜比低，改用[[lab_2sdr]]的 SURE 選維度。
:::

下一頁[[lab_2sdr]]接著處理這裡留下的兩件事：包絡裡多餘的方向，以及低訊雜比下怎麼選維度。
