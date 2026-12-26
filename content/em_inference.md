---
title: 潛在變數、EM 與 MAP
short: EM 與 MAP
subtitle: 結構和姿態都未知，估計其中一個時，又要用到另一個。EM 讓每張影像同時支持許多姿態，再用整批資料更新結構；它解決了一種偏差，也留下另一種。
formula: $V^{(m+1)}=\argmax_V\sum_i\sum_\phi w_{i\phi}^{(m)}\log p(y_i,\phi\mid V)+\log p(V)$
card: 邊際概似、EM 的推導與單調性、軟硬指派、MAP 與 Wiener 更新、Einstein from noise、姿態搜尋的計算量。
---
[[likelihood]]假設模板已知，只需要替每張影像找姿態。實際上結構才是我們想要的東西，姿態反而是不得不處理的麻煩。知道結構就能找姿態，知道姿態就能重建結構，兩者都不知道時，只好輪流猜。

輪流猜的方法有兩種。一種是每張影像選一個最好的姿態，當成真的來用；另一種是保留所有姿態，依機率加權。第二種做法就是期望值最大化（expectation–maximization，EM）[@dempster1977]。Sigworth 把它用在二維影像對齊 [@sigworth1998]，後來推廣到多個類別的二維分類 [@scheres2005] 與三維精修 [@scheres2012bayes]，是目前精修軟體的共同骨架。

這一章先推導 EM，在一維訊號上實作一次，再加入先驗得到 Wiener 型的更新。接著看它的限制：局部最大值、模型偏差與計算量。

## 姿態是潛在變數 {#hidden}

全站的觀測模型是

$$
y_i=H_iT_{t_i}P_{R_i}V+\varepsilon_i=A_{i\phi_i}V+\varepsilon_i,\qquad\varepsilon_i\sim N(0,\sigma^2I_d),\qquad i=1,\dots,n .
$$ (eq:model)

未知的東西分成兩類。

- **共同參數** $\theta=(V,\sigma^2,\dots)$。所有影像共用，資料越多估得越準。
- **潛在變數** $\phi_i=(R_i,t_i)$。每張影像各有一個，影像增加，它們也跟著增加。

有類別時，類別標籤 $z_i$ 也是潛在變數。這一章為了書寫方便，把姿態寫成離散的格點，$\sum_\phi$ 代表對格點加總；連續的情形把加總換成對均勻測度的積分。

[[likelihood]]最後的例子顯示，把每張影像最好的 $\phi_i$ 當成參數一起最大化，會留下不隨 $n$ 消失的偏差。比較好的做法是給 $\phi_i$ 一個先驗 $p(\phi\mid\theta)$，把它加總掉。這個量叫邊際概似（marginal likelihood）或觀測資料概似：

$$
\ell(\theta)=\sum_{i=1}^n\log\sum_\phi p(y_i\mid\phi,\theta)\,p(\phi\mid\theta) .
$$ (eq:marg)

{{concept plate | 這個模型裡誰決定誰。後面各章換掉的只是虛線圓裡的內容。}}

它回答的問題是：「不管這張影像是什麼姿態，這個結構產生它的機會多大？」現在參數的個數固定，影像越多，估計越準。

困難在於對數裡面有加總。若姿態已知，$\log p(y_i,\phi_i\mid\theta)$ 是 $V$ 的二次函數，解線性方程式就好。加總放進對數之後，每個姿態的貢獻互相糾纏，沒有閉式解。

不同章節的潛在變數不同，但結構一樣：

| 問題 | 共同參數 | 潛在變數 | M 步是什麼 |
|---|---|---|---|
| 高斯混合分群 | 群中心、比例 | 類別 | 加權平均 |
| 二維分類 | 類別平均、比例、$\sigma^2$ | 類別、平面內旋轉、位移 | 對齊後加權平均 |
| 三維精修 | $V$、$\sigma^2(k)$、$\tau^2(k)$ | 角度、位移 | 加權重建 |
| 三維分類 | $V_1,\dots,V_K$ | 類別、角度、位移 | 每類各一次加權重建 |
| 機率 PCA | $W,\mu,\sigma^2$ | 低維座標 | 迴歸 |

## 推導 EM {#em}

### 用一個分布換掉對數裡的加總

替每張影像任選一個機率分布 $q_i(\phi)$，定義

$$
\mathcal L(q,\theta)=\sum_i\sum_\phi q_i(\phi)\log\frac{p(y_i,\phi\mid\theta)}{q_i(\phi)} .
$$ (eq:elbo)

對數已經移到加總裡面，每個姿態分開了。它和邊際概似的關係是一條恆等式。

::: proof 對數概似等於下界加 KL 散度
由乘法法則 $p(y_i,\phi\mid\theta)=p(\phi\mid y_i,\theta)\,p(y_i\mid\theta)$，

$$
\begin{aligned}
\sum_\phi q_i(\phi)\log\frac{p(y_i,\phi\mid\theta)}{q_i(\phi)}
&=\sum_\phi q_i(\phi)\log\frac{p(\phi\mid y_i,\theta)\,p(y_i\mid\theta)}{q_i(\phi)}\\
&=\log p(y_i\mid\theta)\sum_\phi q_i(\phi)-\sum_\phi q_i(\phi)\log\frac{q_i(\phi)}{p(\phi\mid y_i,\theta)}\\
&=\log p(y_i\mid\theta)-\mathrm{KL}\big(q_i\,\|\,p(\cdot\mid y_i,\theta)\big) .
\end{aligned}
$$

第二行到第三行用到 $\sum_\phi q_i(\phi)=1$。對 $i$ 加總即得。
:::

$$
\ell(\theta)=\mathcal L(q,\theta)+\sum_i\mathrm{KL}\big(q_i\,\|\,p(\cdot\mid y_i,\theta)\big) .
$$ (eq:decomp)

KL 散度不會是負的，所以 $\mathcal L\le\ell$，是對數概似的下界。等號只在 $q_i$ 等於後驗分布時成立。EM 就是對 $\mathcal L$ 做座標上升，輪流固定一邊 [@neal1998]：

- **E 步**：固定 $\theta^{(m)}$，選 $q$ 讓下界最高。答案是後驗機率 $w_{i\phi}=p(\phi\mid y_i,\theta^{(m)})$。
- **M 步**：固定 $q$，選 $\theta$ 讓下界最高。$q$ 的熵與 $\theta$ 無關，剩下的是

$$
\theta^{(m+1)}=\argmax_\theta Q(\theta\mid\theta^{(m)}),\qquad
Q(\theta\mid\theta^{(m)})=\sum_i\sum_\phi w_{i\phi}\log p(y_i,\phi\mid\theta) .
$$ (eq:q)

::: thm EM 的單調性
每一輪 EM 都滿足 $\ell(\theta^{(m+1)})\ge\ell(\theta^{(m)})$。
:::

::: proof 單調性
令 $q^{(m)}$ 是 E 步得到的後驗分布，此時 KL 項為 0。

$$
\begin{aligned}
\ell(\theta^{(m)})&=\mathcal L(q^{(m)},\theta^{(m)})&&\text{（E 步後等號成立）}\\
&\le\mathcal L(q^{(m)},\theta^{(m+1)})&&\text{（M 步提高下界）}\\
&\le\ell(\theta^{(m+1)})&&\text{（下界不超過概似）} .
\end{aligned}
$$

中間那一步只需要 $\mathcal L$ 不下降，不必真的到最大值。所以 M 步用幾次共軛梯度代替精確求解，單調性仍然成立，這叫廣義 EM。
:::

{{fig bound | 兩群平均為 $\pm m$ 的混合模型，只有一個參數。圓點是目前的參數，下界在那裡碰到概似曲線；三角形是下界的最高點，也就是下一輪的參數。}}

圖上看得出 EM 為什麼不必選步長。下界永遠在曲線下方，又在目前的位置與曲線相切，往下界的最高點走，曲線只會更高。

單調性保證的比看起來少。對數概似有上界時，函數值會收斂；在一般的正則條件下，極限點是駐點 [@wu1983]，可能是局部最大值，也可能是鞍點。它不保證找到全域最大值，也不保證每個應用都有上界：高斯混合模型若讓每群有自己的變異數，某一群可以縮到單一資料點，概似會發散。

### 四個數字手算一次

取資料 $0,1,3,4$，兩群的變異數固定為 1，初始平均是 0 與 4，比例各半。第一輪 E 步，$x=1$ 屬於第一群的機率是

$$
\frac{e^{-1/2}}{e^{-1/2}+e^{-9/2}}=\frac1{1+e^{-4}}=0.982 .
$$

M 步用這些機率做加權平均。新的第一群中心是

$$
\frac{0.9997\times0+0.9820\times1+0.0180\times3+0.0003\times4}{0.9997+0.9820+0.0180+0.0003}=0.519 .
$$

硬指派會給 0.5。軟指派因為 3 和 4 也貢獻了一點，結果略往中間靠。

{{out toy}}

{{run toy | 四個數字的 EM 與下界的圖}}

### EM 其實是一種梯度法

對觀測資料概似微分，

$$
\begin{aligned}
\nabla_\theta\log p(y_i\mid\theta)&=\frac{\sum_\phi\nabla_\theta p(y_i,\phi\mid\theta)}{p(y_i\mid\theta)}\\
&=\sum_\phi\frac{p(y_i,\phi\mid\theta)}{p(y_i\mid\theta)}\,\nabla_\theta\log p(y_i,\phi\mid\theta)\\
&=\sum_\phi w_{i\phi}\,\nabla_\theta\log p(y_i,\phi\mid\theta) .
\end{aligned}
$$ (eq:fisherid)

觀測資料的梯度，等於完整資料梯度的後驗平均。這條恆等式說明兩件事。第一，$\nabla Q$ 在 $\theta^{(m)}$ 處等於 $\nabla\ell$，EM 的不動點就是概似的駐點。第二，E 步算出來的權重也可以拿來做隨機梯度下降（stochastic gradient descent，SGD）：每次只取一小批影像算梯度，走一小步。CryoSPARC 用這個方法從隨機的初始密度圖建立低解析度結構 [@punjani2017]，見[[orientation]]。

## 對齊問題的 EM {#mra}

把公式代入一個最小但不失關鍵的例子。訊號 $x\in\R^d$ 受到隨機的循環位移，

$$
y_i=T_{t_i}x+\varepsilon_i,\qquad t_i\in\{0,\dots,d-1\}\ \text{均勻},\qquad\varepsilon_i\sim N(0,\sigma^2I_d) .
$$ (eq:mra)

這叫多參考對齊（multi-reference alignment，MRA）。它保留了「共同結構＋每張影像不同的未知變換＋雜訊」，去掉了投影與 CTF。二維影像的平面內旋轉在極座標上也是循環位移，所以同一套公式適用。

::: proof MRA 的 E 步與 M 步
**E 步。** 位移不改變範數，$\|T_tx\|=\|x\|$，所以

$$
\begin{aligned}
w_{it}&\propto\exp\Big\{-\frac{\|y_i-T_tx\|^2}{2\sigma^2}\Big\}\\
&=\exp\Big\{-\frac{\|y_i\|^2+\|x\|^2}{2\sigma^2}\Big\}\exp\Big\{\frac{\langle y_i,T_tx\rangle}{\sigma^2}\Big\}
\ \propto\ \exp\Big\{\frac{\langle y_i,T_tx\rangle}{\sigma^2}\Big\} .
\end{aligned}
$$

**M 步，更新 $x$。** $Q$ 中與 $x$ 有關的部分是

$$
-\frac1{2\sigma^2}\sum_i\sum_tw_{it}\|y_i-T_tx\|^2=-\frac1{2\sigma^2}\sum_i\sum_tw_{it}\|T_t^{-1}y_i-x\|^2 ,
$$

等號用到 $T_t$ 是正交矩陣。對 $x$ 微分，

$$
\sum_i\sum_tw_{it}(T_t^{-1}y_i-x)=0\ \Rightarrow\ x^{\rm new}=\frac1n\sum_i\sum_tw_{it}T_t^{-1}y_i ,
$$

用到 $\sum_tw_{it}=1$。

**M 步，更新 $\sigma^2$。** 含 $\sigma^2$ 的部分是 $-\frac{nd}2\log\sigma^2-\frac1{2\sigma^2}\sum_{i,t}w_{it}\|T_t^{-1}y_i-x^{\rm new}\|^2$，微分後

$$
\sigma^2_{\rm new}=\frac1{nd}\sum_i\sum_tw_{it}\|T_t^{-1}y_i-x^{\rm new}\|^2=\frac1{nd}\Big(\sum_i\|y_i\|^2-n\|x^{\rm new}\|^2\Big) .
$$

最後一個等號把平方展開，交叉項是 $-2\langle\sum_{i,t}w_{it}T_t^{-1}y_i,\,x^{\rm new}\rangle=-2n\|x^{\rm new}\|^2$。
:::

$$
w_{it}=\frac{e^{\langle y_i,T_tx\rangle/\sigma^2}}{\sum_{t'}e^{\langle y_i,T_{t'}x\rangle/\sigma^2}},\qquad
x^{\rm new}=\frac1n\sum_i\sum_tw_{it}T_t^{-1}y_i .
$$ (eq:mraem)

新的參考是所有影像在**所有**位移下的加權平均。E 步的內積對所有 $t$ 是一次互相關，M 步的加權移回也是一次互相關，都能用 FFT 計算，一輪的計算量是 $O(nd\log d)$。

{{steps mra-steps | 一維 MRA 的 EM：600 筆長度 64 的訊號，SNR 約 0.4}}

{{code _mra}}

### 更新 $\sigma^2$ 與位移的先驗

$\sigma^2$ 決定權重有多集中。它不只是一個要報告的數字，而是控制整個演算法的「溫度」。初始參考很差時，殘差大，估到的 $\sigma^2$ 也大，權重自動變得分散；參考變好之後，$\sigma^2$ 下降，權重跟著集中。手動把 $\sigma^2$ 設得太小，等於在還沒有把握的時候就下定論。

位移也可以有不均勻的先驗。挑粒子已經大致置中，所以常設 $p(t)\propto\exp(-\|t\|^2/2s^2)$，E 步的指數多一項 $-\|t\|^2/2s^2$。$s$ 同樣由 M 步估計，

$$
s^2_{\rm new}=\frac1{2n}\sum_i\sum_tw_{it}\|t\|^2 ,
$$

分母的 2 來自位移有兩個分量。Sigworth 的原始方法已經包含這兩個更新 [@sigworth1998]。比起硬性規定「位移不超過五個像素」，這種先驗讓遠一點的位移仍有機會，只是需要更強的證據。

{{flow em | EM 的一輪。姿態不押在一個答案上，每個候選都用自己的機率貢獻一點。}}

### 有好幾個類別時

二維分類有 $K$ 個參考 $x_1,\dots,x_K$ 與比例 $\pi_1,\dots,\pi_K$，潛在變數是一對 $(z_i,t_i)$。各類的範數不同，E 步不能再省略 $\|x_k\|^2$：

$$
w_{ikt}\propto\pi_k\exp\Big\{\frac{\langle y_i,T_tx_k\rangle-\frac12\|x_k\|^2}{\sigma^2}\Big\} .
$$

漏掉這一項，影像就容易被錯分到較亮的類別。M 步中，每一類的平均改為除以該類的有效張數。

::: proof 類別平均與比例的更新
$Q$ 中含 $x_k$ 的部分是 $-\frac1{2\sigma^2}\sum_i\sum_tw_{ikt}\|T_t^{-1}y_i-x_k\|^2$。微分後，

$$
x_k^{\rm new}=\frac1{n_k}\sum_i\sum_tw_{ikt}T_t^{-1}y_i,\qquad n_k=\sum_i\sum_tw_{ikt} .
$$

含 $\pi$ 的部分是 $\sum_kn_k\log\pi_k$，限制是 $\sum_k\pi_k=1$。用 Lagrange 乘數，

$$
\frac{\partial}{\partial\pi_k}\Big\{\sum_jn_j\log\pi_j-\lambda\Big(\sum_j\pi_j-1\Big)\Big\}=\frac{n_k}{\pi_k}-\lambda=0\ \Rightarrow\ \pi_k=\frac{n_k}\lambda .
$$

對 $k$ 加總，$1=\sum_kn_k/\lambda=n/\lambda$，所以 $\lambda=n$，$\pi_k^{\rm new}=n_k/n$。
:::

$n_k$ 不是整數，它是「相當於幾張影像」。若某一類的 $n_k$ 掉到接近 0，它的平均只剩雜訊，下一輪更難吸引影像，類別就會消失。

## 軟指派與硬指派 {#hardsoft}

若把 E 步的權重換成「最大的設為 1，其餘設為 0」，就是傳統的做法：逐張找互相關最大的姿態，對齊，平均，再重複。這和 $k$-means 是同一個演算法，只是「群」換成了「姿態」。

::: proof 硬指派在最大化什麼
令 $\widehat t_i=\argmax_t\langle y_i,T_tx\rangle$，更新 $x=\frac1n\sum_iT_{\widehat t_i}^{-1}y_i$。兩步都在降低同一個目標函數

$$
J(x,t_1,\dots,t_n)=\sum_i\|y_i-T_{t_i}x\|^2 .
$$

第一步固定 $x$，分別找出使殘差平方和最小的 $t_i$；第二步固定 $t_i$，平均數是最小平方解。所以硬指派是對 $(x,t_1,\dots,t_n)$ **聯合**最大概似，把 $t_i$ 當成參數。

EM 最大化的是把 $t_i$ 加總掉的概似。兩者在 $\sigma\to0$ 時相同：令 $\Delta_{it}=\langle y_i,T_{\widehat t_i}x\rangle-\langle y_i,T_tx\rangle\ge0$，

$$
w_{it}=\frac{e^{-\Delta_{it}/\sigma^2}}{\sum_{t'}e^{-\Delta_{it'}/\sigma^2}}\ \xrightarrow{\ \sigma\to0\ }\ \mathbf 1\{t=\widehat t_i\} .
$$

其中假設最大值唯一。
:::

雜訊小時，兩者沒有差別。雜訊大時，硬指派會選到讓雜訊「碰巧像參考」的位移，平均之後，這些巧合就留在結果裡。

{{concept hardsoft | 調整雜訊，看後驗權重怎麼從一根尖峰攤平。數值由 E 步的公式即時計算，雜訊由固定種子產生。}}

{{fig mra_em | 左：4,000 筆訊號，兩種方法從同一個低頻的初始值出發。灰線是位移已知時的誤差。右：SNR 為 0.1 的估計。}}

{{out mra_em}}

SNR 0.8 以上，兩者幾乎一樣。SNR 0.2 時，EM 的誤差是 {{v mra_em.soft20:.2f}}，硬指派是 {{v mra_em.hard20:.2f}}。SNR 0.1 時，硬指派估到的訊號範數是真值的 {{v mra_em.hardn10:.2f}} 倍，右圖可以看到平坦區域長出了起伏，這是雜訊被對齊的結果；EM 的範數是 {{v mra_em.softn10:.2f}} 倍。

EM 仍要付出兩種代價。第一，不知道位移就會損失資訊。SNR 越低，EM 的誤差曲線離「位移已知」的灰線越遠；要維持同樣的精度，所需的影像張數上升得比 $1/\mathrm{SNR}$ 更快，見[[alignment_2d]]。第二，EM 會收斂得更慢。[-@balanov2025em] 證明在低 SNR 的 MRA，EM 在真值附近分兩個階段收斂，後一階段的誤差以 $\exp(-c\,\mathrm{SNR}^2m)$ 下降，$m$ 是迭代次數。SNR 降為十分之一，迭代次數就要約一百倍。

::: detail 收斂速度由遺失的資訊決定
把 EM 一輪寫成映射 $\theta^{(m+1)}=M(\theta^{(m)})$，在不動點 $\theta^*$ 附近線性化，$\theta^{(m+1)}-\theta^*\approx DM\,(\theta^{(m)}-\theta^*)$。

M 步的條件是 $\nabla_\theta Q(\theta\mid\theta')\big|_{\theta=M(\theta')}=0$。對 $\theta'$ 微分，

$$
\nabla^{20}Q\cdot DM+\nabla^{11}Q=0 .
$$

令完整資料的資訊 $I_c=-\nabla^{20}Q$，觀測資料的資訊 $I_o=-\nabla^2\ell$。式 [[eq:decomp]] 對 $\theta$ 微分兩次可得 $I_o=I_c-I_m$，$I_m$ 是潛在變數帶走的資訊；由式 [[eq:fisherid]]，$\nabla\ell(\theta)=\nabla^{10}Q(\theta\mid\theta)$，再微分一次得 $-I_o=\nabla^{20}Q+\nabla^{11}Q$，所以 $\nabla^{11}Q=I_c-I_o=I_m$。代回去，

$$
DM=I_c^{-1}I_m=I-I_c^{-1}I_o .
$$

$DM$ 的最大特徵值就是線性收斂的速率。潛在變數完全確定時 $I_m=0$，一步到位；幾乎猜不到姿態時 $I_m\approx I_c$，速率接近 1，每輪只前進一點點。
:::

{{run mra_em | EM、硬指派與逐步動畫}}

## 加入先驗：從 MAP 到 Wiener 濾波 {#map}

三維重建常有某些頻率資料不足：CTF 接近零、那個方向的影像很少，或是頻率太高，訊號已經被雜訊淹沒。最大概似在這些地方會把雜訊當成訊號。

解法是給結構一個先驗，改求最大後驗機率（maximum a posteriori，MAP）：

$$
\widehat V=\argmax_V\{\ell(V)+\log p(V)\} .
$$

EM 只需要改 M 步，在 $Q$ 後面加上 $\log p(V)$。單調性的證明照樣成立，把 $\ell$ 換成 $\ell+\log p$ 即可。

### 每個頻率一個常態先驗

[-@scheres2012bayes] 假設結構的 Fourier 係數互相獨立，$V_l\sim N(0,\tau_l^2)$。高頻的 $\tau_l^2$ 小，等於說高頻的訊號應該很弱，也就是平滑。影像 $i$ 在姿態 $\phi$ 下，用 $P^\phi_{jl}$ 把密度圖的第 $l$ 個係數對應到影像的第 $j$ 個係數。

::: proof 常態先驗下的 M 步
目標函數（略去與 $V$ 無關的項，變異數用每個實係數的變異數表示）是

$$
-\sum_i\sum_\phi w_{i\phi}\sum_j\frac{\big|Y_{ij}-H_{ij}\sum_lP^\phi_{jl}V_l\big|^2}{2\sigma_{ij}^2}-\sum_l\frac{|V_l|^2}{2\tau_l^2} .
$$

先看切片與網格對齊的情形，每個 $j$ 只對應一個 $l$，$P^\phi_{jl}\in\{0,1\}$。對 $\overline{V_l}$ 微分並令為 0，

$$
\begin{aligned}
\sum_i\sum_\phi w_{i\phi}\sum_jP^\phi_{jl}\frac{H_{ij}(Y_{ij}-H_{ij}V_l)}{\sigma_{ij}^2}-\frac{V_l}{\tau_l^2}&=0\\
\Big[\sum_i\sum_\phi w_{i\phi}\sum_jP^\phi_{jl}\frac{H_{ij}^2}{\sigma_{ij}^2}+\frac1{\tau_l^2}\Big]V_l&=\sum_i\sum_\phi w_{i\phi}\sum_jP^\phi_{jl}\frac{H_{ij}Y_{ij}}{\sigma_{ij}^2} .
\end{aligned}
$$

兩邊同除以中括號的係數即得。實際上切片落在網格點之間，要用內插，中括號變成不完全對角的矩陣；軟體以加權校正或共軛梯度處理，見[[reconstruction]]。
:::

$$
V_l^{\rm new}=\frac{\displaystyle\sum_i\sum_\phi w_{i\phi}\sum_jP^\phi_{jl}\,H_{ij}Y_{ij}/\sigma_{ij}^2}{\displaystyle\sum_i\sum_\phi w_{i\phi}\sum_jP^\phi_{jl}\,H_{ij}^2/\sigma_{ij}^2+1/\tau_l^2} .
$$ (eq:wiener)

分子把每張影像乘上自己的 CTF 再放回三維；分母第一項是這個頻率累積了多少證據，第二項是先驗的精度。這就是三維的 Wiener 濾波。證據多的時候，$1/\tau_l^2$ 可以忽略；證據少的時候，$V_l$ 被拉向 0。同一個公式同時處理了 CTF 校正、加權平均與低通濾波。

單一係數最容易看清楚。設 $y=hx+\varepsilon$，$h=0.1$，$\sigma^2/\tau^2=0.04$。直接除以 $h$，雜訊放大 10 倍；MAP 的增益是 $h/(h^2+\sigma^2/\tau^2)=0.1/0.05=2$。估計值偏小，但沒有被雜訊淹沒。

### 先驗的大小從哪裡來

$\tau_l^2$ 是未知的。[-@scheres2012bayes] 從資料估計它，這種做法叫經驗貝氏（empirical Bayes）。每輪迭代同時更新

$$
\sigma_{ij}^{2,\rm new}=\tfrac12\sum_\phi w_{i\phi}\Big|Y_{ij}-H_{ij}\sum_lP^\phi_{jl}V_l\Big|^2,\qquad
\tau_l^{2,\rm new}=\tfrac12|V_l^{\rm new}|^2 .
$$ (eq:tau)

$\frac12$ 是因為複數係數有實部與虛部，$\sigma^2,\tau^2$ 定義成每個分量的變異數。實作時兩者都對頻率殼層或影像群組平均。於是濾波器不必由使用者指定，隨著結構估得越來越準，低通濾波的截止頻率也會自動提高。

論文同時指出，直接用式 [[eq:tau]] 會低估訊號的功率，造成過度平滑。文中把原因歸於 Fourier 係數其實不獨立，因為分子只占方框的一部分，並用一個常數 $T=4$ 乘上 $\tau_l^2$ 補償。這就是 RELION 介面上的 `tau2_fudge`。

用一個簡化的情形可以看出，就算係數真的獨立，式 [[eq:tau]] 也會低估。以下是本頁的分析，不是論文的論證。設某一殼有許多係數，平均後的觀測是 $\bar y=x+e$，$x$ 的變異數是 $S$，$e$ 的變異數是 $\nu$，令 $P=S+\nu$ 為 $\bar y$ 的平均功率。

::: proof 三種更新規則的不動點
M 步是 $\widehat x=w\bar y$，$w=\tau^2/(\tau^2+\nu)$。這一殼 $\widehat x$ 的平均功率是 $w^2P$。

**規則一：$\tau^2\leftarrow T\,w^2P$。** 不動點滿足

$$
\begin{aligned}
w=\frac{Tw^2P}{Tw^2P+\nu}
&\ \Rightarrow\ Tw^2P+\nu=TwP\qquad(w\ne0)\\
&\ \Rightarrow\ w=\frac12\Big(1\pm\sqrt{1-\frac{4\nu}{TP}}\Big) .
\end{aligned}
$$

實數解要求 $TP\ge4\nu$。$T=1$ 時就是 $S/\nu\ge3$，否則唯一的不動點是 $w=0$，這一殼會被完全歸零。$T=4$ 時條件變成 $P\ge\nu$，永遠成立；$S>0$ 時穩定的不動點有兩個：$w=0$ 與 $w=\frac12(1+\sqrt{1-\nu/P})$。起始權重大於 $\frac12(1-\sqrt{1-\nu/P})$ 時收斂到後者，比它小時這一殼仍會歸零。

**規則二：加上後驗變異數。** $x$ 的後驗分布平均為 $w\bar y$、變異數為 $w\nu$，因為 $(1/\tau^2+1/\nu)^{-1}=w\nu$。若把 $x$ 當成潛在變數，對 $\tau^2$ 做正規的 EM，

$$
\tau^2\leftarrow\E[x^2\mid\bar y]\text{ 的平均}=w^2P+w\nu .
$$

代入 $P=\tau^2+\nu$ 檢查：$w^2P+w\nu=w(\tau^2+\nu)=\tau^2$，所以 $\tau^2=P-\nu=S$ 是不動點，$w=S/(S+\nu)$ 正是最佳的 Wiener 權重。
:::

差別在於式 [[eq:tau]] 用點估計的平方代替平方的期望值，漏掉了後驗變異數 $w\nu$。訊號強時漏掉的很少；訊號與雜訊相當時，每輪都低估一點，越縮越小。

{{fig tau | 左：三種規則收斂後的權重。灰色粗線是最佳值。右：功率譜遞減的模擬資料，由低頻往高頻累積的平方誤差，200 次平均。}}

{{out tau}}

$T=1$ 時，$S/\nu$ 低於 3 的頻率全部歸零。$T=4$ 在每個頻率都收縮得比最佳值少，避免丟失中等強度的訊號，代價是純雜訊的頻率仍留下約一半的權重（從不收縮的結果開始迭代時）。加上後驗變異數的規則和最佳權重幾乎重合，總誤差 {{v tau.pv:.0f}}，最佳值是 {{v tau.opt:.0f}}，$T=1$ 是 {{v tau.t1:.0f}}，$T=4$ 是 {{v tau.t4:.0f}}，不收縮是 {{v tau.raw:.0f}}。這個模擬的 $\nu$ 已知，也沒有姿態誤差；真實資料的雜訊會隨姿態指派進入結構，$P-\nu$ 會高估訊號，需要下一節的分半方法。

{{run tau | 先驗變異數的三種更新規則}}

### 先驗不等於保險

常態先驗只會把係數縮小，不改變相位。先驗的中心是 0，不是某個已知結構，所以它不會把特定的形狀帶進來。真正帶進形狀的是初始參考與姿態指派，先驗管不到。

近年的方法用更豐富的先驗，例如由神經網路從大量已知結構學到的去雜訊器 [@kimanius2021]。先驗越強，資料不足時補上的細節越多，越需要分清楚哪些來自資料。這些方法見[[refinement]]。

## 起點不同，終點不同 {#init}

$\ell(\theta)$ 不是凹函數。EM 每一步都往上，會停在哪個山頂由起點決定。

單一訊號的 MRA 在 SNR 夠高時對起點並不敏感。加入類別之後，局部最大值就很常見：兩個不同的類別併成一類，另一個類別被拆成兩半。要修正這種狀態，得先讓概似下降，EM 做不到。

{{fig init | 四個類別、400 筆資料、位移未知，30 個隨機起點。左：每個起點最後的概似與分類一致度。右：普通 EM 最差的一個解，最下面一類大致正確，其餘三類和真值有明顯出入。}}

{{out init}}

這裡把「接近最佳解」定為概似相差不到 50。普通 EM 有 {{v init.plain_ok}} 個起點做到，其餘停在概似低了幾百的地方，分類一致度只有約 0.6。圖上可以看到兩群分得很開，中間沒有別的解。從真值開始得到的一致度是 {{v init.ref:.2f}}，這是雜訊造成的上限。

常用的對策有三種。

- **多個起點，選概似最高的。** 概似可以比較，因為模型與資料都相同。改了類別數或遮罩就不能直接比。
- **退火（annealing）。** 把權重改成 $w\propto\exp\{\langle y_i,T_tx\rangle/(\beta\sigma^2)\}$，$\beta$ 從大於 1 逐漸降到 1。溫度高時，每筆資料都屬於所有類別，目標函數平滑，只剩少數幾個大的結構；再慢慢降溫 [@ueda1998]。這個例子中，退火的 {{v init.anneal_ok}} 個起點全部接近最佳解。它的好處是避開特別差的解，不是更常找到最高點：若把標準收緊到概似相差 1 以內，兩種方法都只有不到三分之一的起點達到。我們也試過彼此更相似的四個類別，結果退火反而比較差，可能是高溫時相似的類別併在一起，降溫後沒有再分開。所以退火不保證有幫助。它也可能錯過比例很小的類別，而且降溫速度要自己決定。
- **由低頻到高頻。** 一開始只用低解析度的資訊比對，等姿態穩定再加入高頻。這是低溫電顯最普遍的退火方式：精修從低通濾波後的初始密度圖開始，經由 $\tau^2$ 自動放寬頻率範圍。

小批次的 SGD 也有類似的效果。每次只看一部分資料，梯度帶有雜訊，不容易卡在淺的局部最大值，而且走一步的計算量少得多。

{{run init | 起點與退火的比較}}

## Einstein from noise {#einstein}

現在做一個極端的實驗。資料裡完全沒有粒子，全是白雜訊；參考用一張照片。把每張雜訊移到和照片互相關最大的位置，再平均。

{{fig einstein | 輸入的 20,000 張影像都是純白雜訊。對齊到參考後平均，參考的內容就出現了。最右：平均影像與參考的 Fourier 相位差，依頻率環分組；黑色點線的斜率是 $-1$。}}

{{out einstein}}

20,000 張的平均與參考的相關係數是 {{v einstein.c20000:.2f}}。[-@henderson2013] 用 Einstein 的照片說明這個現象，並用它提醒讀者，低 SNR 的影像對齊到參考之後得到的「結構」可能完全來自參考。名稱 Einstein from noise 由此流傳開來。

### 為什麼會出現參考的相位

資料是 $n_i\sim N(0,\sigma^2I_d)$，參考是 $x$，估計值是

$$
\widehat x=\frac1M\sum_{i=1}^MT_{\widehat t_i}^{-1}n_i,\qquad\widehat t_i=\argmax_t\langle n_i,T_tx\rangle .
$$

若 $\widehat t_i$ 與 $n_i$ 無關，平均會趨近 0。但 $\widehat t_i$ 是由 $n_i$ 挑出來的。

::: thm 對齊後的純雜訊保留參考的相位
令 $X_k,\widehat X_k$ 是參考與估計值的 DFT 係數，$X_k\ne0$。$M\to\infty$ 時，

$$
\widehat X_k\to\alpha_k\,\frac{X_k}{|X_k|},
$$

其中 $\alpha_k$ 是非負實數。
:::

::: proof 用對稱性與凸性證明
**第一步，把參考的相位提出來。** 取單位化的 DFT。位移 $t$ 讓第 $k$ 個係數乘上 $e^{-2\pi ikt/d}$，

$$
\langle n,T_tx\rangle=\sum_kN_k\overline{X_k}e^{2\pi ikt/d}=\sum_k|X_k|\,Z_k\,e^{2\pi ikt/d},\qquad Z_k=N_k\frac{\overline{X_k}}{|X_k|} .
$$

$Z_k$ 只是把 $N_k$ 轉了一個固定角度。白雜訊的 Fourier 係數相位均勻，所以 $(Z_k)$ 與 $(N_k)$ 同分布，並保持共軛對稱。$\widehat t$ 只透過 $Z$ 與 $|X|$ 決定。估計值的極限是

$$
\E\big[N_ke^{2\pi ik\widehat t/d}\big]=\frac{X_k}{|X_k|}\,\alpha_k,\qquad\alpha_k=\E\big[Z_ke^{2\pi ik\widehat t(Z)/d}\big] .
$$

**第二步，$\alpha_k$ 是實數。** 把 $Z$ 換成 $\overline Z$，分布不變。內積是實數，所以 $\sum_k|X_k|\overline{Z_k}e^{2\pi ikt/d}$ 等於原式在 $-t$ 的值，最大值的位置由 $\widehat t$ 變成 $-\widehat t$。因此

$$
\alpha_k=\E\big[\overline{Z_k}e^{-2\pi ik\widehat t/d}\big]=\overline{\alpha_k} .
$$

**第三步，$\alpha_k\ge0$。** 定義 $m(r)=\E\max_t\sum_kr_k\operatorname{Re}(Z_ke^{2\pi ikt/d})$，$r_k=r_{-k}$ 是實數。它是線性函數取最大再取期望，所以是凸函數。把某個 $r_k$ 變號等於把 $Z_k$ 變號，分布不變，所以 $m$ 對 $r_k$ 是偶函數。凸的偶函數在 $r_k>0$ 的導數非負。最大值處可以直接對 $r_k$ 微分（最大值以機率 1 唯一），導數正比於 $\E\operatorname{Re}(Z_ke^{2\pi ik\widehat t/d})=\alpha_k$，因此 $\alpha_k\ge0$。
:::

影像的輪廓主要由相位決定，所以平均看起來就像參考，雖然每個頻率的振幅不同。[-@balanov2026] 進一步證明 $\alpha_k>0$，並給出收斂速度：相位的均方誤差以 $1/M$ 下降；維度很高時，速度和參考在該頻率的功率成正比。圖的最右邊正是這個樣子：低頻的參考訊號強，相位先到位，張數增加之後才輪到高頻。低頻的曲線大致和斜率 $-1$ 的點線平行；最高頻圈在 20,000 張時還沒有進入這個階段。

這也打破一個常見的誤解：「影像越多，雜訊平均掉，所以結果越可信。」這裡影像越多，假結構反而越清楚，因為它是系統性偏差，不是隨機誤差。

### 假結構有多強

把估計值往參考的方向投影，

$$
\Big\langle\widehat x,\frac x{\|x\|}\Big\rangle=\frac1M\sum_i\max_t\Big\langle n_i,\frac{T_tx}{\|x\|}\Big\rangle\ \to\ \E\max_t\zeta_t,\qquad\zeta_t\sim N(0,\sigma^2) .
$$

右邊是[[likelihood]]算過的雜訊最大值，上界是 $\sigma\sqrt{2\log d}$。模擬得到 {{v einstein.amp:.2f}}$\,\sigma$，低於上界 {{v einstein.lim:.2f}}$\,\sigma$，因為相鄰位移的分數相關。

這個值與參考的亮度無關。真正的粒子平均後在同一方向的強度是 $\|x_{\rm true}\|=\sigma\rho$。所以單張影像的 $\rho$ 只有 3 左右時，真訊號和假結構一樣強，光看平均影像分不出來。搜尋的姿態越多，$\E\max$ 越大，假結構也越強。

{{run einstein | 純雜訊對齊到照片}}

### 邊際化減輕了多少

EM 不選單一位移，是否就沒有這個問題？對一輪 EM 可以直接展開。

::: proof 一輪 EM 在純雜訊上的輸出
令 $c_t=\langle n,T_tx\rangle$，$\bar c=\frac1d\sum_tc_t$。$\|x\|/\sigma$ 小時，把權重展開到一階：

$$
w_t=\frac{e^{c_t/\sigma^2}}{\sum_{t'}e^{c_{t'}/\sigma^2}}\approx\frac1d\Big(1+\frac{c_t-\bar c}{\sigma^2}\Big) .
$$

更新是

$$
\sum_tw_tT_t^{-1}n\approx\frac1d\sum_tT_t^{-1}n+\frac1{d\sigma^2}\sum_t(c_t-\bar c)\,T_t^{-1}n .
$$

取期望值。第一項為 0。第二項中，$T_t^{-1}n$ 與 $n$ 同分布，且 $c_t=\langle T_t^{-1}n,x\rangle$，所以

$$
\E[c_t\,T_t^{-1}n]=\E[nn\T]\,x=\sigma^2x .
$$

$\bar c=\langle n,\frac1d\sum_tT_tx\rangle=\bar x\,\langle n,\mathbf 1\rangle$，因此 $\E[\bar c\,T_t^{-1}n]=\sigma^2\bar x\mathbf 1$。合起來，

$$
\E\,x^{\rm new}\approx\frac1{d\sigma^2}\sum_t\sigma^2(x-\bar x\mathbf 1)=x-\bar x\mathbf 1 .
$$
:::

結果有點出人意料：參考很弱時，一輪 EM 平均而言會把參考**原封不動**地還回來，只去掉平均值。$\sigma$ 在一階近似中完全消掉。資料沒有任何訊號，演算法卻沒有發現。

和硬指派相比仍有重要差別。硬指派在參考方向的輸出強度是 $\E\max_t\zeta_t$，和 $\sigma$ 成正比，參考再弱都會被放大到這個水準。EM 不會放大，而且二階以上的效應會讓振幅逐輪縮小。[-@balanov2025em] 證明在無限多張純雜訊、維度固定時，EM 每一輪都保留各頻率的相位，只把振幅乘上一個介於 0 與 1 的係數；振幅縮小得很慢，約為 $(1+m)^{-1/2}$，$m$ 是迭代次數。

{{fig einstein_em | 20,000 筆長度 64 的純雜訊，$\sigma=1$，初始參考的範數是 2。}}

{{out einstein_em}}

參考的範數是 0.4 時，一輪之後剩 {{v einstein_em.r:.2f}} 倍，和一階展開相符。範數是 2 時，一輪剩 {{v einstein_em.n1:.2f}} 倍，十輪剩 {{v einstein_em.n10:.2f}} 倍，一百輪剩 {{v einstein_em.n100:.2f}} 倍，最低 8 個頻率的相位一致度仍有 {{v einstein_em.p100:.3f}}。硬指派的範數則從 2 升到 {{v einstein_em.h20:.2f}} 後停住。

與初始參考的相關係數下降，是因為各頻率縮小的速度不同，而且有限樣本的雜訊會慢慢累積。它不表示相位錯了。

所以邊際化**減輕**但不**消除**模型偏差：

- EM 收斂到底，純雜訊的估計會趨近 0；硬指派收斂到一個假結構。
- 沒有人會跑到底。固定十幾輪就停，初始參考的相位仍留在裡面。
- 邊際化解決的是「選一個姿態」的偏差，沒有解決「初始參考決定走向」的偏差。

{{run einstein_em | 純雜訊上的 EM 與硬指派}}

## 用 RELION 對照一次 {#relion}

自己寫的程式容易理解，實際分析則用套件。下面把 500 張 $32\times32$ 的影像交給 RELION 的 `relion_refine` 做 $K=1$ 的二維分類，並和自寫的二維 EM（36 個角度、49 個位移）比較。兩者讀同一批資料、從同一個參考出發，各跑 10 輪。上排的影像有粒子，初始參考是模糊的圓；下排是純雜訊，初始參考是真正的粒子。

{{fig relion_em | 上排：有粒子的資料，兩個程式都由模糊的圓得到正確的形狀。下排：純雜訊資料。同一列的灰階相同（單張影像除外）。}}

{{out relion_em}}

有粒子時，兩個結果與真值的相關是 {{v relion_em.c1:.2f}} 與 {{v relion_em.c2:.2f}}，彼此的相關是 {{v relion_em.c12:.2f}}。RELION 多做的事包括：兩階段的姿態搜尋、每輪重估隨頻率變化的 $\sigma^2$ 與 $\tau^2$、在參考與影像上套圓形遮罩，以及隨機擾動角度網格。

純雜訊的結果比較有意思。自寫 EM 十輪後只剩初始範數的 {{v relion_em.en:.0%}}，`relion_refine` 卻留下 {{v relion_em.rn:.0%}}，和硬指派的 {{v relion_em.hn:.0%}} 相近。每張影像取最大的後驗機率，再對所有影像平均，`relion_refine` 是 {{v relion_em.pn:.2f}}，自寫 EM 則接近 0：同樣是純雜訊，`relion_refine` 對姿態的把握大得多。

遮罩是其中一個原因。`--zero_mask` 把圓外的像素設為 0，圓內的雜訊沒有變。

::: proof 遮罩外補零會讓雜訊變異數被低估多少
圓內占全部像素的比例是 $f$，圓內每個像素的雜訊變異數是 $\sigma^2$，圓外是 0。把殘差平均到整張影像，

$$
\widehat\sigma^2=\frac1d\big(fd\,\sigma^2+(1-f)d\cdot0\big)=f\sigma^2,\qquad\widehat\sigma=\sqrt f\,\sigma .
$$

參考只在圓內有值，所以內積 $\langle y,T_tx\rangle$ 幾乎不受遮罩影響，但它在 E 步除以的是 $f\sigma^2$。指數被放大 $1/f$ 倍，權重因此過度集中，效果和降低溫度相同。
:::

這裡的圓占 {{v relion_em.frac:.0%}}，預測 $\widehat\sigma$ 降為 {{v relion_em.sf:.2f}}。在自寫 EM 中先套同樣的遮罩，得到 {{v relion_em.ms:.2f}}，平均最大後驗機率升到 {{v relion_em.mp:.2f}}，留下的範數變成 {{v relion_em.mn:.0%}}。

不過遮罩不能解釋全部。`relion_refine` 若不加 `--zero_mask`，圓外會改填隨機雜訊；重跑之後，最大後驗機率由 {{v relion_em.pn:.2f}} 降到 {{v relion_em.pf:.2f}}，留下的範數由 {{v relion_em.rn:.0%}} 降到 {{v relion_em.rf:.0%}}，仍比自寫 EM 高得多。剩下的差距可能來自隨頻率變化的 $\sigma^2$ 與 $\tau^2$、網格擾動或 99.9% 的截斷，這裡沒有逐一拆開。

可以確定的是，「用了邊際概似」不保證權重是軟的。任何讓 $\sigma^2$ 被低估的步驟，都會把 EM 推向硬指派。遮罩在真實資料上仍常用，因為它去掉了鄰近粒子與背景；這裡只是讓它的副作用單獨現形。

::: detail 執行的指令
完整的檔案產生程式在 notebook 中。核心指令是

```text
relion_refine --i p.star --o out/r --ref ref.mrcs --K 1 --iter 10
  --tau2_fudge 2 --particle_diameter 80 --zero_mask --flatten_solvent
  --psi_step 10 --oversampling 1 --offset_range 4 --offset_step 2
  --pad 2 --pool 10 --j 2 --random_seed 1 --dont_check_norm
```

角度間隔 10 度，過取樣一次後是 5 度。影像沒有乘 CTF，所以不加 `--ctf`。
:::

{{run relion_em | relion_refine 與自寫 EM 的對照}}

## 怎麼發現自己被參考騙了 {#guard}

純雜訊的例子提醒我們，結果像參考不是證據。可行的檢查都利用同一個原則：**找一個參考沒有告訴程式的東西，看資料會不會自己說出來。**

- **把參考低通濾波。** 初始密度圖只留 40 或 60 Å 的資訊。最後的結構若出現 $\alpha$ 螺旋與側鏈，這些細節不可能來自參考。反過來，如果最後的解析度停在參考的截止頻率附近，就該警覺。
- **換起點。** 從不同的參考、隨機起點或別的分子出發，看會不會到達同一個結構。
- **分半，而且從頭到尾分開。** 把影像隨機分成兩半，各自精修，最後比較兩張圖每個頻率的相關。雜訊在兩半之間獨立，只有訊號會一致。

最後一種叫黃金標準（gold standard）做法 [@scheres2012gold]。它有一個前提：兩半不能共用高頻的參考。若兩半每一輪都對齊到同一張圖，它們會得到同樣的假結構，相關很高，卻什麼也沒證明。若初始參考只有低頻，兩半共享的偏差就只限於低頻。

分半也修正了上一節的 $\tau^2$。RELION 後來的實作 [@scheres2012relion] 不再用 $|V_l|^2$ 估計訊號功率，而是用兩半的 Fourier 殼層相關（Fourier shell correlation，FSC）。

::: proof 由分半相關估計訊號功率
某個頻率殼層上，兩半的估計是 $a=x+e_1$、$b=x+e_2$，$e_1,e_2$ 獨立且與 $x$ 獨立，變異數都是 $\nu$，$x$ 的功率是 $S$。樣本數夠大時，

$$
\mathrm{FSC}=\frac{\E[a\bar b]}{\sqrt{\E|a|^2\,\E|b|^2}}=\frac S{S+\nu} .
$$

解出訊雜比，

$$
\frac S\nu=\frac{\mathrm{FSC}}{1-\mathrm{FSC}} .
$$

所以 $\tau^2=\nu\cdot\mathrm{FSC}/(1-\mathrm{FSC})$，其中 $\nu$ 是式 [[eq:wiener]] 分母第一項的倒數。純雜訊的殼上 FSC 約為 0，$\tau^2$ 就趨近 0，不需要自由調整的常數。
:::

單一結構累積的雜訊會讓 $|V_l|^2$ 變大，被誤認為訊號；兩半的雜訊不相關，不會進到分子。FSC 的統計性質、遮罩的影響與門檻的選擇，見[[resolution]]。

分半有它看不見的東西。兩半若有相同的系統誤差，例如同一批錯誤的粒子、同樣估錯的 CTF 或共同的低頻參考，結果會一起錯。[-@sorzano2022] 討論了這類偏差，並建議比較多個獨立演算法或獨立執行的姿態估計，在合成三維圖之前就找出不一致的粒子。

### 吸引效應

類別之間也有一種偏差。某一類的影像較多，類別平均的雜訊就較小，和任何影像的平方距離也較小，於是吸引更多影像。

::: proof 雜訊較少的類別平均看起來比較近
設第 $k$ 類的平均是 $\widehat\mu_k=\mu_k+\eta_k$，由 $n_k$ 張影像平均而成，$\eta_k\sim N(0,\frac{\sigma^2}{n_k}I_d)$。新的影像 $y=\mu+\varepsilon$ 與它的平方距離，期望值是

$$
\E\|y-\widehat\mu_k\|^2=\|\mu-\mu_k\|^2+d\sigma^2\Big(1+\frac1{n_k}\Big) .
$$

即使兩類同樣遠，$n_k$ 較大的類別平均少了 $d\sigma^2(1/n_j-1/n_k)$。$d=10^4$、$\sigma=1$、$n_j=100$、$n_k=1000$ 時，差距是 90，可能比兩類真正的訊號差距還大。
:::

[-@sorzano2010] 把它稱為吸引效應，並為二維分類設計了不同的比較準則。用 EM 時，常態先驗會把小類別的平均縮得更多，部分抵消這個效應，但不會完全消除。二維分類各方法怎麼處理它，見[[classification_2d]]。

## 計算：姿態空間很大 {#compute}

E 步要對每張影像、每個姿態、每個頻率算一次殘差，計算量是 $O(n\cdot N_\phi\cdot d)$，$N_\phi$ 是姿態格點數。角度的格點常用 HEALPix [@gorski2005]，把球面分成 $12\times4^h$ 個等面積的區塊，再配上平面內角度。

| HEALPix 階數 $h$ | 角度間隔 | 投影方向 | 平面內角度 | 角度總數（方向 × 平面內） |
|---|---|---|---|---|
| 2 | 約 15° | 192 | 24 | 4,608 |
| 3 | 約 7.5° | 768 | 48 | 36,864 |
| 4 | 約 3.7° | 3,072 | 96 | 294,912 |
| 5 | 約 1.8° | 12,288 | 192 | 2,359,296 |

角度間隔減半，旋轉格點數就變成 8 倍。位移在兩個方向的格點間隔也減半，位移格點數就變成 4 倍。合起來，姿態格點數變成 32 倍。10 萬張影像、每張 $10^4$ 個頻率、以階數 3 配 49 個位移做一輪，需要約 $1.8\times10^{15}$ 次複數乘加。所有加速方法都在回答：哪些姿態不必算？

**兩階段搜尋。** 後驗機率通常集中在少數姿態。先在粗網格算完全部權重，只留下加起來占 99.9% 機率的格點，再到細網格計算這些格點的子格 [@scheres2012relion]。這個做法稱為自適應 EM，由 [-@tagare2010] 提出。理想情況下，計算量可以降到接近原來的 1/32；後驗分布越分散，省得越少。它是近似：粗網格若太粗，把真正的高峰漏在兩個格點之間，後面就找不回來。

**局部搜尋。** 後期假設姿態離上一輪不遠，只在附近計算。統計上等於給姿態一個以上一輪結果為中心的先驗，也因此繼承了上一輪的錯誤。

**分支界限（branch and bound）。** 用便宜的計算得到每個姿態成本的**下界**。下界已經比目前最好的成本還高的姿態，不可能是答案，可以刪掉。

::: proof 用低頻計算高頻的下界
白化後，姿態 $\phi$ 的成本是 $E(\phi)=\frac12\sum_k|Y_k-S_{\phi,k}|^2$。以半徑 $r$ 切成低頻 $E_A$ 與高頻 $E_B$。低頻的係數少，直接算。高頻展開成

$$
E_B(\phi)=\tfrac12\|Y_B\|^2+\tfrac12\|S_{\phi,B}\|^2-\operatorname{Re}\langle S_{\phi,B},Y_B\rangle .
$$

假設影像符合模型，$Y_B=S_{\phi^*,B}+\varepsilon_B$，$\phi^*$ 是真正的姿態。由 Cauchy–Schwarz，

$$
\operatorname{Re}\langle S_{\phi,B},Y_B\rangle\le\|S_{\phi,B}\|\,\|S_{\phi^*,B}\|+\operatorname{Re}\langle S_{\phi,B},\varepsilon_B\rangle .
$$

對任何實數 $a,b$，$\frac12a^2-ab\ge-\frac12b^2$。取 $a=\|S_{\phi,B}\|$、$b=\|S_{\phi^*,B}\|$，

$$
E_B(\phi)\ge\tfrac12\|Y_B\|^2-\tfrac12\|S_{\phi^*,B}\|^2-\operatorname{Re}\langle S_{\phi,B},\varepsilon_B\rangle .
$$

$\phi^*$ 未知，用所有姿態中最大的高頻能量 $G=\max_\phi\|S_{\phi,B}\|^2$ 代替。最後一項是平均 0、標準差不超過 $\sqrt G$ 的常態變數，以四個標準差為界：

$$
E(\phi)\ \ge\ E_A(\phi)+\tfrac12\|Y_B\|^2-\tfrac12G-4\sqrt G\qquad\text{（以很高的機率）} .
$$

右邊只有 $E_A(\phi)$ 隨姿態改變，$G$ 可以事先算好。
:::

這是 CryoSPARC 的做法 [@punjani2017]。它依賴一個事實：高頻的訊號能量有限，低頻已經差很多的姿態，高頻救不回來。模型的高頻越弱，下界越緊。

{{fig search | 左：分支界限中，剩下的候選隨頻率半徑增加而減少。右：一張影像對角度的成本（位移取最佳），以及只用低頻算出的下界。下界高於 0 的角度可以刪除。}}

{{out search}}

在 {{v search.npose:,}} 個姿態的二維例子裡，分支界限每次都找到與窮舉相同的答案，計算量是 {{v search.bb:.1%}}。兩階段搜尋是 {{v search.ts:.1%}}，保留了 {{v search.ts_mass:.1%}} 的後驗機率。

兩者的目的不同。分支界限找單一的最佳姿態，兩階段搜尋保留整個後驗分布的主要部分。前者快，但回到了硬指派。SNR 高、姿態確定的精修後期，差別很小；初期或小分子，差別就是[[#hardsoft]]看到的那樣。

{{run search | 窮舉、分支界限與兩階段搜尋}}

**硬體。** E 步的每個姿態、每張影像彼此獨立，適合 GPU 平行；RELION 從第 2 版開始支援 [@kimanius2016]。瓶頸常在記憶體：參考的 Fourier 密度圖、投影與權重都要放進顯示卡。殘差可以用單精度計算，權重要先減去最大的指數再取 `exp`，否則幾千的指數會直接溢位或全部變成 0。

```pseudo
# MAP_EM精修(影像 y, CTF H, 低通後的初始密度圖 V)
把影像隨機分成兩半，以下各自執行，只在算 FSC 時互相比較
重複：
    # E 步
    對每張影像 i：
        在粗網格計算 a[φ] = -Σ_k |Y_ik - H_ik·切片(V, φ)_k|² / (2σ²_k) + log 先驗(φ)
        a = a - max(a)；w = exp(a)；w = w / 總和(w)
        只留下合計 99.9% 的 φ，在細網格重算 w
        分子[l] += Σ_φ w[φ] · H·Y / σ²        （放回三維網格）
        分母[l] += Σ_φ w[φ] · H² / σ²
        殘差[k] += Σ_φ w[φ] · |Y - H·切片(V, φ)|²
    # M 步
    每個頻率殼層：FSC = 兩半的相關；τ² = FSC/(1-FSC) / 平均(分母)
    V = 分子 / (分母 + 1/τ²)
    σ² = 殘差 / (2 · 影像數)
    由 FSC 決定下一輪的頻率範圍與角度間隔
直到解析度與姿態都不再改善
```

## 換一種近似：變分推論與攤銷推論 {#vi}

式 [[eq:decomp]] 還有另一種用法。E 步要求 $q_i$ 等於精確的後驗分布，潛在變數是高維或連續時，常常算不出來。變分推論（variational inference）退一步，只在一個容易計算的分布族中找最好的 $q_i$。這時 KL 項不為 0，最大化的是下界 $\mathcal L$ 本身，稱為證據下界（evidence lower bound，ELBO）：

$$
\mathcal L=\sum_i\Big\{\E_{q_i}\log p(y_i\mid z_i,\theta)-\mathrm{KL}\big(q_i(z_i)\,\|\,p(z_i)\big)\Big\} .
$$ (eq:vae)

第一項要求能還原影像，第二項要求不離先驗太遠。由式 [[eq:elbo]] 把 $p(y,z)$ 拆成 $p(y\mid z)p(z)$ 就得到這個形式。

還有一個計算問題：每張影像有自己的 $q_i$，影像幾百萬張，就有幾百萬組參數要最佳化。攤銷推論（amortized inference）改用一個神經網路 $q_\psi(z\mid y)$，輸入影像，直接輸出分布的參數。所有影像共用 $\psi$，新影像只要前向計算一次。變分自編碼器 [@kingma2013] 就是這個組合。

| 方法 | 後驗分布 | 每張影像的工作 | 主要誤差 |
|---|---|---|---|
| 硬指派 | 一個點 | 找最大值 | 忽略不確定性 |
| EM | 網格上精確 | 算遍網格 | 網格與搜尋範圍 |
| 變分推論 | 限定的分布族 | 逐張最佳化 | 分布族太窄 |
| 攤銷推論 | 網路輸出 | 一次前向計算 | 分布族太窄，加上網路擬合不足 |

cryoDRGN [@zhong2021] 混用了兩者：構形的潛在變數由網路輸出，姿態仍用搜尋。異質性的模型見[[heterogeneity_continuous]]，用網路估計姿態見[[orientation]]。

不管近似方法是什麼，本章的偏差分析都還適用。下界提高，不代表結構正確；它只代表在這個模型、這個近似與這個起點之下，資料被解釋得更好。

::: key 這一章的重點
- 姿態的個數隨影像增加，應該對所有可能的姿態加總，不要當成參數一起估。
- EM 輪流讓下界碰到概似、再提高下界，所以對數概似不會下降；它只保證走到駐點。
- $\sigma^2$ 控制權重的集中程度。$\sigma^2$ 低估時，EM 會退化成硬指派，補零的遮罩就會低估它。
- 常態先驗給出 Wiener 型的更新。直接用估計值的平方當訊號功率會低估，可以用後驗變異數或分半相關修正。
- 純雜訊對齊到參考再平均，會收斂到帶有參考相位的影像，而且張數越多越清楚。
- 邊際化不會放大弱參考，但初始參考的相位會保留很多輪。低通濾波的起點加上全程分開的兩半，才能檢查偏差。
- 姿態間隔減半，五維搜尋的格點變成 32 倍；兩階段搜尋與分支界限用不同方式省下大部分計算。
:::

[[alignment_2d]]回到二維影像，處理互相關的快速計算、不需要參考的對齊，以及低 SNR 時到底需要多少影像。
