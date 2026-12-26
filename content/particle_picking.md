---
title: 挑粒子：從匹配濾波到偵測網路
short: 挑粒子
subtitle: 一張顯微照片有幾百萬個可能的位置，只有幾百個是粒子。這一章把挑粒子寫成大量檢定的問題，說明各種方法各自假設了什麼，以及它們會怎麼出錯。
formula: $S(r)=\max_{q}\ \mathrm{NCC}(y,\tau_q)(r),\qquad \widehat R_{\rm pu}=\pi\widehat R_p^++\max\{0,\widehat R_u^--\pi\widehat R_p^-\}$
card: LoG、快速正規化互相關、門檻與 FDR、模板偏差、KLT 概似比、PU learning 的風險推導、分割損失與 CRF、評估指標的偏差。
---
[[preprocessing]]把影片變成乾淨的顯微照片。下一步要找出粒子在哪裡，裁成一張張影像。後面的分類與重建都把這批影像當成模型 $y_i=H_iT_{t_i}P_{R_i}V+\varepsilon_i$ 的樣本，但挑進來的東西不一定符合這個模型：可能是冰塊、碳膜邊緣、碎片，或純粹的雜訊。

挑錯有兩種代價。漏掉粒子，能用來重建的訊號就變少；若漏掉的剛好都來自某個投影方向，重建就缺了那個方向的資訊。誤把雜訊或碎片當成粒子，會稀釋訊號；若是用模板挑的，就算全是雜訊，平均之後也會出現模板的樣子。

## 把挑粒子寫成偵測問題 {#problem}

令 $y$ 是整張顯微照片，$r$ 是候選的中心。每個位置問同一個問題：

$$
\begin{aligned}
H_0(r):&\quad y(r+\cdot)=\varepsilon,\\
H_1(r):&\quad y(r+\cdot)=a\,\tau+\varepsilon,\quad \tau\in\mathcal T,
\end{aligned}
$$ (eq:detect)

$\tau$ 是一顆粒子（乘上 CTF 之後）的樣子，$a>0$ 是對比，$\mathcal T$ 是所有可能的投影。[[likelihood]]已經推導：$\tau$ 已知、雜訊是白的，最好的統計量是匹配濾波 $\langle y,\tau\rangle/(\sigma\|\tau\|)$，檢定力只由 $a\|\tau\|/\sigma$ 決定。實際挑粒子時，還會遇到以下困難：

- **$\tau$ 不知道。** 要嘛猜一個形狀（LoG）、要嘛拿參考的投影（模板比對）、要嘛從資料估計（KLT、神經網路）。
- **位置太多。** 四千像素見方的影像有一千六百萬個位置，每個位置再試幾百組角度，極端值一定會出現。
- **$H_0$ 不成立。** 背景有明暗變化，還有不是粒子但也不是雜訊的東西。
- **沒有標準答案。** 人的標記不完整，兩個專家也不會完全一致。

所有方法都有同樣的三段：算一張分數圖 $S(r)$；設門檻；把擠在一起的候選合併成一個。差別幾乎都在第一段。

{{flow pick | 挑粒子的三段。分數可以來自形狀、模板或資料，之後的門檻與合併大多相同。}}

## 不用模板：找對的大小 {#log}

最弱的假設是「粒子是一團比背景亮的東西，直徑大約知道」。對應的濾波器是高斯的拉普拉斯（Laplacian of Gaussian，LoG）。令 $G_\sigma$ 是標準差 $\sigma$ 的二維高斯，尺度正規化的分數 [@lindeberg1998] 為

$$
S_\sigma(r)=-\sigma^2\,(\nabla^2G_\sigma*y)(r).
$$ (eq:log)

::: proof 半徑 $\rho$ 的圓盤，最佳尺度是 $\sigma=\rho/\sqrt2$
設 $y$ 是半徑 $\rho$、高度 1 的圓盤，看圓心的分數。卷積在圓心等於把核在圓盤內積分，再用散度定理換成邊界積分：

$$
\begin{aligned}
S_\sigma(0)&=-\sigma^2\int_{\lvert u\rvert<\rho}\nabla^2G_\sigma(u)\,du
=-\sigma^2\cdot2\pi\rho\,\frac{\partial G_\sigma}{\partial\lvert u\rvert}\bigg\rvert_{\lvert u\rvert=\rho}.
\end{aligned}
$$

$G_\sigma(u)=\frac1{2\pi\sigma^2}e^{-\lvert u\rvert^2/2\sigma^2}$，徑向導數是 $-\frac{\lvert u\rvert}{\sigma^2}G_\sigma$，所以

$$
S_\sigma(0)=2\pi\rho^2G_\sigma(\rho)=\frac{\rho^2}{\sigma^2}e^{-\rho^2/2\sigma^2}=2ue^{-u},\qquad u=\frac{\rho^2}{2\sigma^2}.
$$

對 $u$ 微分得 $2(1-u)e^{-u}=0$，$u=1$，即 $\sigma=\rho/\sqrt2$。最大值 $2/e$ 和 $\rho$ 無關，所以不同大小的圓盤可以公平比較。這是前面要乘 $\sigma^2$ 的原因。
:::

LoG 的積分是 0，均勻的背景不會產生分數，緩慢的斜坡也不會。粒子直徑只知道範圍時，取幾個尺度的最大值。

高斯差（difference of Gaussians，DoG）是它的近似。由 $\partial G_\sigma/\partial\sigma=\sigma\nabla^2G_\sigma$，

$$
G_{\kappa\sigma}-G_\sigma\approx(\kappa-1)\sigma\,\frac{\partial G_\sigma}{\partial\sigma}=(\kappa-1)\sigma^2\nabla^2G_\sigma .
$$

所以用窄的高斯濾波減寬的，就得到和 $S_\sigma$ 同號的分數。DoG Picker [@voss2009] 用的就是這個方法。它不需要參考結構，所以常拿來挑第一批粒子，做出二維類別平均，再當作下一輪的模板。

下面的顯微照片有 {{v blob.n}} 顆粒子與 12 塊汙染，自寫的 LoG 和 RELION 的 `relion_autopick --LoG` 用同樣的直徑範圍。

{{fig blob | 綠圈是正確、紅圈是錯誤。左：低通後的影像。中：LoG 分數與自寫版的結果。右：RELION 依分數取同樣個數的結果。}}

{{out blob}}

自寫版的門檻是「分數的中位數加 3 倍穩健標準差」，在這張影像得到 precision {{v blob.p:.2f}}、recall {{v blob.r:.2f}}。RELION 用預設門檻挑了 {{v blob.n0}} 個，precision 只有 {{v blob.P0:.2f}}；把 `--LoG_adjust_threshold` 調成 1，precision 升到 {{v blob.P1:.2f}}、recall 是 {{v blob.R1:.2f}}。這個參數調到 2，就漏掉一大半。兩邊用同一組直徑時，對結果影響最大的是門檻，所以換一批資料就要先在幾張影像上重調。

LoG 分不清粒子和大小相近的冰塊，因為它只看大小。圖中的紅圈有一部分就是汙染。

{{run blob | 多尺度 LoG 與 RELION}}

## 用模板：正規化互相關與它的快速計算 {#ncc}

有參考結構時，先沿不同方向做投影，再把各張投影在平面內旋轉不同角度，最後乘上 CTF，得到模板 $\tau_1,\dots,\tau_Q$。直接用互相關 $\langle y,\tau_q\rangle$ 會遇到一個問題：模板的總和若是正的，背景亮的地方分數一律偏高。局部正規化互相關（normalized cross-correlation，NCC）[@roseman2003] 在每個位置先扣掉視窗內的平均，再除以視窗內的標準差。

令 $m(u)\in\{0,1\}$ 是圓形遮罩，$M=\sum_um(u)$，$y_r(u)=y(r+u)$，

$$
\mathrm{NCC}(r)=\frac{\sum_um(u)\,[y_r(u)-\bar y_r]\,[\tau(u)-\bar\tau]}{\sqrt{\sum_um\,[y_r-\bar y_r]^2}\ \sqrt{\sum_um\,[\tau-\bar\tau]^2}},\qquad
\bar y_r=\frac1M\sum_um(u)y_r(u).
$$ (eq:ncc)

它就是遮罩內的樣本相關係數，介於 $-1$ 與 1 之間。照定義算，$N$ 個位置、每個 $M$ 次運算，一共 $NMQ$。

::: proof NCC 可以全部用 FFT 計算
先把模板處理好：$\widetilde\tau(u)=m(u)(\tau(u)-\bar\tau)\big/\sqrt{\sum_um(\tau-\bar\tau)^2}$，它在遮罩外是 0，總和為 0，長度為 1。

分子。因為 $\sum_u\widetilde\tau(u)=0$，減去 $\bar y_r$ 不影響結果：

$$
\sum_u[y_r(u)-\bar y_r]\,\widetilde\tau(u)=\sum_uy(r+u)\widetilde\tau(u)-\bar y_r\cdot0=(y\star\widetilde\tau)(r),
$$

$\star$ 是互相關，一次 FFT 乘法。

分母。把平方展開：

$$
\begin{aligned}
\sum_um\,[y_r-\bar y_r]^2&=\sum_um\,y_r^2-2\bar y_r\sum_um\,y_r+M\bar y_r^2\\
&=(y^2\star m)(r)-\frac1M\big[(y\star m)(r)\big]^2 .
\end{aligned}
$$

$y^2\star m$ 與 $y\star m$ 只和影像與遮罩有關，和模板無關，整張影像只要各算一次。
:::

$$
\mathrm{NCC}(r)=\frac{(y\star\widetilde\tau)(r)}{\sqrt{(y^2\star m)(r)-\frac1M[(y\star m)(r)]^2}} .
$$ (eq:fast)

成本降到 $O((Q+2)N\log N)$。平面內旋轉改變 $\widetilde\tau$，圓形遮罩不變，所以分母可以共用。這是遮罩取圓形的實際理由。

{{code _ncc}}

{{fig ncc | 背景由左到右變亮，右側有一塊起伏特別大的碳膜。圈出分數最高的 60 個位置，綠色正確、紅色錯誤。}}

{{out ncc}}

快速計算和定義式的差距在 $10^{-15}$ 的量級。有亮度梯度和幾塊冰、還沒有碳膜時，直接互相關對了 {{v ncc.cc0}} 個，全部擠在亮的那一側；模板先扣掉平均，就對了 {{v ncc.cc00}} 個，和局部正規化的 {{v ncc.ncc0}} 個一樣。所以對付亮度，去平均就夠了。

加上碳膜之後，三種分數都失敗：去平均的互相關剩 {{v ncc.cc01}} 個，局部正規化也只有 {{v ncc.ncc1}} 個。除以局部標準差，可以消掉起伏的**強度**，由圖中看得出碳膜與冰的分數已經在同一個量級。它消不掉起伏的**形狀**：碳膜的雜訊在相鄰像素之間相關，成團的明暗和模板的低頻部分很像，遮罩裡獨立的像素變少，相關係數的波動就比 $1/\sqrt M$ 大得多。要處理它，得先依局部的功率譜白化，或直接把碳膜區域遮掉。局部正規化還有一個反向的代價：很平的區域標準差小，一點點起伏也會得到偏高的分數。

{{run ncc | 快速 NCC 與定義式核對}}

### 用概似比取代相關係數

RELION 的模板比對 [@scheres2015] 換了一個分數。設背景的平均與標準差是 $\mu,\sigma$，對每個位置計算「有粒子」與「沒有粒子」兩個模型的概似比，對角度積分：

$$
R(r)=\sum_{q}w_q\,\frac{p(y_r\mid\tau_q)}{p(y_r\mid0)},\qquad
\frac{p(y_r\mid\tau)}{p(y_r\mid0)}=\exp\Big(\langle z_r,\tau\rangle-\frac{\|\tau\|^2}2\Big),\quad z_r=\frac{y_r-\mu}\sigma ,
$$

$\tau$ 以雜訊標準差為單位，$w_q$ 是各角度的先驗權重。這是[[likelihood]]的邊際化。概似比的尺度隨粒子大小劇烈變化，門檻不好設，所以再除以「真的有粒子時的期望值」，讓粒子的分數平均為 1。這個分布很偏，多數粒子的分數其實遠小於 1，所以論文建議先用小部分影像調門檻，再套用到全部。

## 一步一步挑出來 {#steps}

{{steps picksteps | 模板比對到非極大值抑制}}

非極大值抑制（non-maximum suppression，NMS）是一個貪婪演算法：依分數由高到低，只要和已選的點夠遠就收下。半徑 $R$ 設得比粒子直徑略小。太小，一顆粒子會被挑兩次，兩份影像共用同樣的雜訊，後面的分半驗證就不再獨立；太大，密集處的真粒子會被刪掉。

::: detail 挑到的中心偏了一點，要緊嗎
分數圖的峰值有誤差，粒子不會剛好置中。這個偏移就是模型裡的 $t_i$，後面的對齊會估計它，所以偏幾個像素沒有關係。要注意的是上限：偏移大過對齊的搜尋範圍，這顆粒子就永遠對不好。常見的補救是二維分類之後，用估到的位移重新置中、重新裁切。
:::

## 門檻與多重檢定 {#threshold}

NCC 在純雜訊中服從什麼分布？遮罩內 $M$ 個獨立同分布的常態像素和一個固定模板的樣本相關係數，平均為 0，標準差約 $1/\sqrt M$。這裡的遮罩有 797 個像素，標準差是 {{v threshold.sd:.3f}}。單看一個位置、一個模板，門檻 0.2 的偽陽性機率只有 {{v threshold.one20:.1e}}。

::: proof 最大值的上界，以及它為什麼太保守
令 $S(r)=\max_{q\le Q}\mathrm{NCC}_q(r)$。由聯集上界，

$$
P\big(S(r)\ge c\big)\le\sum_{q=1}^QP(\mathrm{NCC}_q(r)\ge c)\approx Q\,\overline\Phi(c\sqrt M),
$$

$\overline\Phi$ 是標準常態的右尾機率。每張影像有 $N$ 個位置，偽陽性位置數的期望值

$$
\E\,\#\{r:S(r)\ge c\}\le NQ\,\overline\Phi(c\sqrt M).
$$

期望值的線性不需要獨立，所以位置之間相關也沒有影響；唯一的近似是用 $\overline\Phi$ 代替精確的尾機率。這個上界太保守，有兩個原因：相近角度的模板高度相關，把 $Q$ 個機率直接相加會高估；一團過門檻的像素經過 NMS 只算一個。
:::

實務上更好的做法是直接校準：產生（或從影像的空白區取得）沒有粒子的資料，跑同一套流程，數每張影像出現幾個峰。

{{fig threshold | 左：純雜訊中一個位置過門檻的機率。中：純雜訊影像與真實粒子的峰值分布。右：BH 程序設定的比例與實際結果，12 張影像的平均。}}

{{out threshold}}

門檻 0.2 時，每張影像平均出現 {{v threshold.fp20:.1f}} 個假峰；0.25 時是 {{v threshold.fp25:.2f}} 個。左圖中，藍線夾在灰線與 Bonferroni 上界之間，120 個模板並不等於 120 個獨立的檢定。

### 控制錯誤的比例

挑粒子可以容忍一些錯誤，後面的二維分類會再篩一次。所以要控制的不是「一個錯都沒有」的機率，而是挑出的候選中錯誤比例的期望值，也就是偽發現率（false discovery rate，FDR）。Benjamini–Hochberg 程序 [@benjamini1995] 的做法是：把 $m$ 個候選的 p 值由小到大排成 $p_{(1)}\le\dots\le p_{(m)}$，找最大的 $k$ 使

$$
p_{(k)}\le\frac{q\,k}{m},
$$ (eq:bh)

接受前 $k$ 個。檢定獨立時，期望的錯誤比例不超過 $q\,m_0/m$，$m_0$ 是真正沒有粒子的候選數。

這裡的候選是 NMS 之後的峰，p 值用純雜訊影像的峰值分布計算。設 $q=0.1$，實際的錯誤比例是 {{v threshold.f10:.2f}}，recall 是 {{v threshold.r10:.2f}}；$q=0.2$ 時是 {{v threshold.f20:.2f}} 與 {{v threshold.r20:.2f}}。

{{run threshold | 校準與 Benjamini–Hochberg}}

這組模擬的錯誤比例都在設定值附近或以下。理論上的保證還需要 p 值有效、彼此的相關符合條件，NMS 選出的峰是否符合這些條件，並沒有證明。就算滿足，保證也只對「雜訊」有效。冰塊不是從 $H_0$ 抽出來的，它的 p 值會非常小，程序會把它當成發現。FDR 回答的是「有沒有東西」，不是「是不是粒子」。

## 模板偏差：雜訊裡的愛因斯坦 {#bias}

照著模板去找，一定會找到像模板的東西。在完全沒有粒子的影像上也一樣。

::: proof 挑出來的雜訊，平均是模板的倍數
設視窗 $w\sim N(0,I_d)$ 是純雜訊，$\tau$ 是長度為 1 的模板，分數 $z=\langle w,\tau\rangle$，挑選規則是 $z\ge c$。把 $w$ 拆成沿 $\tau$ 與垂直 $\tau$ 的兩部分：

$$
w=z\tau+w_\perp,\qquad w_\perp=(I-\tau\tau\T)w .
$$

$\Cov(z,w_\perp)=\tau\T(I-\tau\tau\T)=0$，兩者聯合常態，所以獨立。挑選只看 $z$，$\E[w_\perp\mid z\ge c]=\E w_\perp=0$。於是

$$
\E[w\mid z\ge c]=\E[z\mid z\ge c]\,\tau .
$$

截尾常態的平均：$\int_c^\infty z\varphi(z)dz=\varphi(c)$（因為 $\varphi'(z)=-z\varphi(z)$），除以 $\overline\Phi(c)$，

$$
\E[w\mid z\ge c]=\frac{\varphi(c)}{\overline\Phi(c)}\,\tau .
$$

平均 $n$ 個獨立的視窗，隨機起伏以 $1/\sqrt n$ 縮小，但沿 $\tau$ 的平均分量不變。
:::

$$
\E[\text{平均影像}]=\frac{\varphi(c)}{\overline\Phi(c)}\,\tau,\qquad \frac{\varphi(c)}{\overline\Phi(c)}>c .
$$ (eq:efn)

門檻越嚴格，每個假粒子越像模板。這和直覺相反：提高門檻會減少假粒子的數量，卻不會減輕剩下那些的偏差。[-@balanov2026] 分析了先對齊再平均的版本，證明平均影像的 Fourier 相位會收斂到模板的相位。

{{fig einstein | 全部是純雜訊。同一批雜訊用模板 A 挑，平均起來是 A；用模板 B 挑，平均起來是 B。最右：把模板先低通到虛線處，更高頻率就不再出現模板的特徵。}}

{{out einstein}}

用模板 A 挑到 {{v einstein.nA}} 個視窗，平均影像和 A 的相關係數是 {{v einstein.cA:.2f}}。單一視窗裡什麼都看不出來。只看門檻的理論值是 {{v einstein.mills:.2f}}σ，模擬得到 {{v einstein.aA:.2f}}σ。模擬略高，因為我們還取了局部極大值，等於在附近的位置裡再挑一次最大的。

{{run einstein | 純雜訊中的模板偏差}}

最麻煩的是一般的檢查抓不到它。把挑到的假粒子交錯分成兩半各自平均，兩個平均影像的相關仍有 {{v einstein.half:.2f}}，因為兩半的偏差來自同一個模板。[-@henderson2013] 就是在討論這類錯誤。有效的防範是：

- **模板低通。** 模板裡沒有的頻率，偏差會小很多。上圖把模板低通之後，高頻的相關從 {{v einstein.hiA:.2f}} 掉到 {{v einstein.hiL:.2f}}。沒有降到 0，因為低通之後又乘了遮罩，邊緣會帶回一些高頻。最後的結構若在模板沒有的頻率上出現清楚、合理的細節，它們就不太可能是模板給的。RELION 的說明文字也把模板的低通標為避免這種偏差的手段。
- **換一個方法再挑。** 用不需要三維參考的方法（LoG，或拿二維類別平均當模板）挑同一批資料，看結論是否相同。
- **在空白處跑一次。** 同樣的門檻在沒有粒子的影像挑到多少，就是假粒子的底線。

## 從資料學模板：KLT 與概似比 {#klt}

不給模板，也可以不用猜形狀。KLT picker [@eldar2020] 假設粒子的投影是一個隨機場，從顯微照片估計它的共變異數，再對每個位置做概似比檢定。

$H_0$ 是 $y\sim N(0,\sigma^2I)$，$H_1$ 是 $y\sim N(0,\Sigma)$，

$$
\Sigma=\Psi\Lambda\Psi\T+\sigma^2I ,
$$

$\Psi=(\psi_1,\dots,\psi_J)$ 是訊號共變異數的特徵向量，$\Lambda=\diag(\lambda_j)$。影像用它自己的共變異數特徵基底展開，叫 Karhunen–Loève 轉換（KLT），和主成分分析是同一件事，只是這裡的共變異數來自模型。

::: proof 概似比是加權的能量
兩個平均為 0 的常態的對數概似比：

$$
\ell(y)=\log\frac{p_1(y)}{p_0(y)}=\frac12y\T(\sigma^{-2}I-\Sigma^{-1})y-\frac12\log\frac{\det\Sigma}{\sigma^{2d}} .
$$

$\Sigma$ 的特徵向量是 $\psi_j$（特徵值 $\lambda_j+\sigma^2$）以及和它們垂直的方向（特徵值 $\sigma^2$）。垂直方向上 $\sigma^{-2}-\sigma^{-2}=0$，不貢獻。沿 $\psi_j$，

$$
\frac1{\sigma^2}-\frac1{\lambda_j+\sigma^2}=\frac{\lambda_j}{\sigma^2(\lambda_j+\sigma^2)},\qquad
\frac{\det\Sigma}{\sigma^{2d}}=\prod_j\Big(1+\frac{\lambda_j}{\sigma^2}\Big).
$$

代入即得下式。
:::

$$
\ell(y)=\frac12\sum_{j=1}^J\left[\frac{\lambda_j}{\sigma^2(\lambda_j+\sigma^2)}\langle\psi_j,y\rangle^2-\log\Big(1+\frac{\lambda_j}{\sigma^2}\Big)\right].
$$ (eq:lrt)

每個 $\langle\psi_j,y\rangle$ 都是一張互相關圖，所以整張分數圖只要 $J$ 次 FFT。和模板比對相比，它測的是「在粒子常見的那幾個方向上，能量夠不夠大」，不需要知道角度。若兩種假設的先驗機率與誤判代價都相同，門檻就是概似比 1（$\ell>0$）。粒子通常比背景少，把先驗比與代價乘進去，門檻會提高。

剩下的問題是 $\Lambda,\Psi$ 從哪裡來。投影方向與平面內旋轉角度都均勻分布時，共變異數在旋轉下不變；再假設粒子內部是平穩的，它就由一條徑向功率譜 $G(\rho)$ 決定。這時特徵函數可以分離變數：

$$
\psi_{m,k}(r,\theta)=\frac1{\sqrt{2\pi}}R_{m,k}(r)\,e^{im\theta},
$$

$R_{m,k}$ 是一維積分方程的解，核函數由 $G$ 與 Bessel 函數組成。原論文把每個小塊的功率譜寫成 $S_i\approx\nu+\alpha_i\gamma$：共同的雜訊譜 $\nu$，加上這一塊含有多少粒子 $\alpha_i$ 乘粒子的譜 $\gamma$，用非負矩陣分解求解。$\alpha_i$ 接近 0 的塊是背景。

{{fig klt | 從 6 張顯微照片估計。左：訊號譜與雜訊譜的比。中：前 12 個特徵函數與一張分數圖。右：三種方法的 precision–recall。}}

{{out klt}}

這是簡化版：把低頻變異最小的一半小塊當背景、最大的 5% 當粒子，沒有做矩陣分解，特徵函數用數值方法求。平均 precision（AP）分別是 KLT {{v klt.klt:.2f}}、模板 NCC {{v klt.ncc:.2f}}、LoG {{v klt.log:.2f}}。模板來自真正的結構，KLT 則完全沒看過它。這個差距可能有兩個來源。模板只比對粒子的形狀；KLT 的 {{v klt.rank}} 個特徵函數張成的空間大得多，任何能量偏高的區域都會得分，雜訊的起伏也算在內。另外，共變異數只從 6 張影像估計，粒子的小塊裡還混著背景。

用理論門檻 $\ell>0$，precision 是 {{v klt.zp:.2f}}，recall 是 {{v klt.zr:.2f}}。理論門檻的前提是兩個模型都正確；共變異數估得不準時，分數整體偏移，門檻仍要用空白影像校準。原論文用了更多資料與更仔細的估計，這裡的數字只反映簡化版。

{{run klt | 共變異數估計、KLT 與概似比}}

## 讓資料自己提供訓練樣本：APPLE {#apple}

APPLE picker [@heimowitz2018] 的想法是：不知道哪裡有粒子，但可以找出**很可能**有粒子和**很可能**沒有的地方，拿這兩群訓練分類器，再判斷中間地帶。

1. 把影像分成許多小區（container），每區各找幾個代表視窗：平均最亮、最暗的，變異最大、最小的。這些參考視窗裡有粒子也有雜訊。
2. 每個候選視窗和所有參考視窗做 NCC。數一數有幾個反應高於門檻 $t$，這個計數 $k$ 就是分數。粒子之間彼此相似，所以會和很多參考視窗有高反應；雜訊和誰都不像。
3. $k$ 最高的 $\tau_1$ 部分當作粒子，$\tau_2$ 之外的當作雜訊，用視窗的平均與標準差兩個特徵訓練支援向量機（support vector machine，SVM）。
4. 用 SVM 判斷每個視窗，得到分割圖，依大小去掉過大過小的連通區。

ASPIRE 內建這個方法。預設參數針對約四千像素見方的影像，小影像要自己指定區塊大小與訓練比例。

{{fig apple_pick | 左：低通後的顯微照片。右：APPLE 的結果，綠圈正確、紅圈錯誤。}}

{{out apple_pick}}

把 $k$ 最高的 3% 視窗當粒子、最低的 70% 當雜訊來訓練，precision {{v apple_pick.p3:.2f}}、recall {{v apple_pick.r3:.2f}}；改成 8% 與 50%，recall 升到 {{v apple_pick.r:.2f}}，precision 是 {{v apple_pick.p:.2f}}。這張影像的對比偏高（粒子振幅 4.0，KLT 的例子是 2.6），兩個例子的數字不能直接比較方法的好壞。

第 3 步其實是偽標籤（pseudo-label）：用一個粗糙的規則產生標記，再訓練一個分類器。它能不能成功，看第 2 步的極端值夠不夠純。

{{run apple_pick | 用 ASPIRE 執行 APPLE}}

## 只有正例的標記：PU learning {#pu}

人工標記有個特徵：圈起來的多半是粒子，沒圈的卻不代表不是。圈滿一張影像很花時間，所以常常只圈幾十顆。這種資料叫正例與未標記資料（positive–unlabeled，PU）。

把沒圈的都當負例，會發生什麼事？

::: proof 未標記當負例，學到的機率差一個常數
令 $o\in\{0,1\}$ 表示有沒有被標記。假設只有正例會被標記，而且標記的機率 $c=P(o=1\mid y=1)$ 和外觀 $x$ 無關（完全隨機選取）。則

$$
\begin{aligned}
P(o=1\mid x)&=P(o=1\mid y=1,x)\,P(y=1\mid x)\\
&=c\,P(y=1\mid x).
\end{aligned}
$$

用 $o$ 當答案訓練，再好的分類器也只會學到 $c\,P(y=1\mid x)$ [@elkan2008]。
:::

所以排序不變，估出的機率卻只是真實機率的 $c$ 倍。門檻還放在 0.5，就會漏掉大量粒子。這是理論上的說法，前提是模型能學好機率。實際訓練時，未標記的粒子被當成「很有把握的負例」，網路夠大就會把它們背下來。

### 不偏的風險

令 $g(x)$ 是分類器的分數，$\ell(z)$ 是損失，$\pi=P(y=1)$ 是粒子的比例。想最小化的風險是

$$
R(g)=\pi\,\E_p[\ell(g(x))]+(1-\pi)\,\E_n[\ell(-g(x))] .
$$ (eq:pn)

第二項需要負例的分布 $p_n$，手上沒有。

::: proof 用未標記資料改寫負例的風險
以下改用另一種抽樣設計：標記的正例獨立抽自 $p_p$，未標記的資料直接抽自母體的混合分布 $p_u(x)=\pi p_p(x)+(1-\pi)p_n(x)$，移項得

$$
(1-\pi)p_n(x)=p_u(x)-\pi p_p(x).
$$

兩邊乘 $\ell(-g(x))$ 再積分：

$$
(1-\pi)\,\E_n[\ell(-g)]=\E_u[\ell(-g)]-\pi\,\E_p[\ell(-g)] .
$$

代入式 [[eq:pn]]，每一項都能用手上的資料估計：

$$
R(g)=\pi\,\E_p[\ell(g)]+\E_u[\ell(-g)]-\pi\,\E_p[\ell(-g)] .
$$

把期望值換成樣本平均，對任何固定的 $g$ 都是不偏的。
:::

$$
\widehat R_{\rm uPU}(g)=\pi\widehat R_p^+(g)+\widehat R_u^-(g)-\pi\widehat R_p^-(g),
$$ (eq:upu)

$\widehat R_p^\pm$ 是標記正例上 $\ell(\pm g)$ 的平均，$\widehat R_u^-$ 是未標記資料上 $\ell(-g)$ 的平均。

「不偏」只對固定的 $g$ 成立。$g$ 是由同一批資料選出來的，就會鑽漏洞：後兩項的差在理論上是 $(1-\pi)\E_n[\ell(-g)]\ge0$，但樣本版可以是負的。模型夠大時，只要把那幾十個標記正例的分數推到很高，$-\pi\widehat R_p^-$ 就會越來越負，訓練風險一路下降，測試表現卻變差。非負版本 [@kiryo2017] 直接把這個不可能發生的情況擋掉：

$$
\widehat R_{\rm nnPU}(g)=\pi\widehat R_p^+(g)+\max\big\{0,\ \widehat R_u^-(g)-\pi\widehat R_p^-(g)\big\} .
$$ (eq:nnpu)

::: proof 非負版本有偏，但偏差只往上，而且會消失
令 $X=\widehat R_u^--\pi\widehat R_p^-$，$\mu=\E X=(1-\pi)\E_n[\ell(-g)]\ge0$。因為 $\max\{0,X\}\ge X$，

$$
\E\widehat R_{\rm nnPU}\ge\E\widehat R_{\rm uPU}=R(g).
$$

偏差是 $\E[\max\{0,X\}-X]=\E[(-X)\mathbf 1_{X<0}]$，只有 $X<0$ 時才有。設 $0\le\ell\le C$，則 $\lvert X\rvert\le C$，偏差不超過 $C\cdot P(X<0)$。$X$ 是兩個獨立平均的組合，換掉一筆未標記資料最多改變 $C/n_u$，換掉一筆正例最多改變 $\pi C/n_p$。$\mu>0$ 時，由 McDiarmid 不等式，

$$
P(X<0)=P(X-\mu<-\mu)\le\exp\Big(-\frac{2\mu^2}{C^2(1/n_u+\pi^2/n_p)}\Big).
$$

樣本增加時，偏差以指數速度消失。
:::

訓練時的細節也重要。$X<0$ 時 $\max$ 的那一項梯度是 0，等於不處理；Kiryo 等人的演算法改成沿著讓 $X$ 變大的方向更新，也就是主動退回去，減輕過度擬合。

### Topaz 的做法：對粒子的數量加限制

Topaz [@bepler2019] 走另一條路。它不改寫風險，而是用 $\operatorname{Binomial}(N,\pi)$ 的對數機率，懲罰一個批次裡不合理的正例數，讓總數靠近 $N\pi$，也讓每個預測更確定。

::: proof GE-binomial 罰則與它的近似閉式
批次有 $N$ 個未標記視窗，分類器給每個的機率是 $s_i=\sigma(g(x_i))$。若各自獨立地決定標記，正例數 $k$ 服從 Poisson–binomial 分布，論文用常態近似

$$
q(k)\approx N(\mu,v),\qquad \mu=\sum_is_i,\quad v=\sum_is_i(1-s_i) .
$$

目標分布 $p(k)=\operatorname{Binom}(k;N,\pi)$。罰則是交叉熵 $-\sum_kq(k)\log p(k)$，整體目標

$$
\min_g\ \E_p[\ell(g)]-\lambda\sum_{k=0}^Nq(k)\log p(k).
$$

把 $p$ 也用常態近似，令 $V=N\pi(1-\pi)$，$-\log p(k)\approx\frac{(k-N\pi)^2}{2V}+\text{常數}$。對 $k\sim q$ 取期望，

$$
-\sum_kq(k)\log p(k)\approx\frac{\E_q(k-N\pi)^2}{2V}+\text{常數}
=\frac{(\mu-N\pi)^2+v}{2V}+\text{常數}.
$$
:::

$$
\text{罰則}\approx\frac{(\mu-N\pi)^2+v}{2N\pi(1-\pi)} .
$$ (eq:ge)

第一項要求平均的正例數等於 $N\pi$。第二項懲罰 $\sum s_i(1-s_i)$，要求每個視窗的機率靠近 0 或 1。「哪些視窗是正例」由標記正例上的損失決定，「總共多少」由罰則決定。

不管哪一種做法，$\pi$ 都要由使用者給。它是未標記視窗中心落在粒子上的比例，大約等於「每張的粒子數乘上每顆算作正例的視窗數，除以總視窗數」。

### 小模擬

模擬資料是 10 維特徵，粒子有兩類外觀，背景有 5% 的汙染；標記正例 60 個、未標記 2,000 個、$\pi=0.1$，分類器是 400 個隨機特徵上的線性模型。

{{out pu}}

先看第一行，它是另外一個檢查：分類器固定，每次重抽 60 個正例與 400 個未標記，uPU 的平均是 {{v pu.e1:.4f}}，真實風險 {{v pu.true:.4f}}，差距在標準誤 {{v pu.se:.4f}} 的範圍內；未標記當負例則偏到 {{v pu.e3:.4f}}。

{{fig pu | 左：訓練時的風險估計（實線，都用沒有截斷的 uPU 公式計算）與測試風險（虛線）。中、右：8 次重複，橫線是平均。}}

左圖說明「不偏」的漏洞。uPU 的訓練風險一路降到 0，測試風險卻停在 0.09 左右，訓練風險已經不能反映真實表現。nnPU 的訓練風險在 0.03 到 0.05 之間就不再下降，測試風險也略低。

右邊兩張圖比較結果。全部標記時平均 precision 是 {{v pu.PNap:.2f}}，拿來當比較的基準。未標記當負例只有 {{v pu.naiveap:.2f}}，而且把門檻設為 0 時，只把 {{v pu.naiveh:.1%}} 的視窗判為粒子，遠低於真實的 10%，F1 只剩 {{v pu.naivef:.2f}}。前面證明了理想情況下排序不受影響，這裡排序也變差。一個可能的原因是這裡用的 sigmoid 損失並不估計機率：它只在乎決策邊界，而最佳邊界落在 $P(y=1\mid x)>0.9$ 的地方，邊界以外的順序沒有直接受到限制。uPU 提高到 {{v pu.uPUap:.2f}}，nnPU 與 GE-binomial 則是 {{v pu.nnPUap:.2f}} 與 {{v pu.GEap:.2f}}，兩者的差距在重複之間的波動以內。

只用 60 個標記，就能追回大部分的差距。前提是 $\pi$ 給得對，而且標記的粒子要能代表全部。若人工只圈最明顯的那幾顆，「完全隨機選取」不成立，三種修正都會偏向容易的粒子。

{{run pu | 四種目標函數}}

## 偵測網路與分割網路 {#nets}

標記夠多時，可以直接訓練深度網路。輸出有兩種形式，對應兩種損失。

**偵測**：把影像分成格子，每格預測「有沒有物體、中心在哪、框多大」。crYOLO [@wagner2019] 用的是 YOLO [@yolo2016] 架構，整張影像一次算完，也能利用周圍的背景與汙染資訊。論文移除 80% 的訓練標記（1,100 個減到 205 個），precision–recall 曲線下面積從 0.95 降到 0.88。

Warp 內建的 BoxNet [@tegunov2019] 則是 72 層的全卷積網路，除了粒子也學著遮掉高對比的汙染。

**分割**：每個像素預測屬於粒子的機率，再由連通區或圓形偵測得到中心。常用 U-Net [@unet2015]：編碼器縮小影像取得大範圍的資訊，解碼器放大回原尺寸，中間用跳接把細節帶過去。

### 類別不平衡與損失函數

粒子像素可能只占影像的幾個百分點，視窗分類時更少。令 $s_i\in(0,1)$ 是預測機率，$y_i\in\{0,1\}$ 是標記，$z_i$ 是 sigmoid 之前的分數。

交叉熵對 $z_i$ 的導數是 $s_i-y_i$。每個像素各算各的，大量簡單的背景像素每個只貢獻一點點，加起來仍然壓過前景。focal loss [@focal2017] 把已經分得很好的像素降權，$p_t$ 是正確類別的機率：

$$
\mathrm{FL}=-(1-p_t)^\gamma\log p_t .
$$

Dice loss [@vnet2016] 直接最佳化重疊的比例：

$$
D=\frac{2\sum_is_iy_i}{\sum_is_i+\sum_iy_i},\qquad
\frac{\partial D}{\partial s_i}=\frac{2y_i-D}{\sum_js_j+\sum_jy_j} .
$$ (eq:dice)

::: proof Dice 的導數，以及最佳門檻是 $D^*/2$
令 $I=\sum_is_iy_i$、$W=\sum_is_i+\sum_iy_i$，$D=2I/W$。由商的微分，

$$
\frac{\partial D}{\partial s_i}=\frac{2y_iW-2I}{W^2}=\frac{2y_i-D}{W}.
$$

前景像素的導數正比於 $2-D$，背景像素正比於 $-D$。模型還很差（$D\approx0$）時，單一前景像素的導數遠大於單一背景像素。整體的更新還要看兩者的像素數，但類別不平衡的影響已經小得多。

再看怎麼把機率變成硬分割。設 $p_i$ 是像素 $i$ 為前景的真實機率，選集合 $A$ 當作前景。像素很多時，分子分母都接近期望值，

$$
D(A)\approx\frac{2\sum_{i\in A}p_i}{\lvert A\rvert+\sum_ip_i}=\frac{a}{b} .
$$

把一個像素 $j$ 加進 $A$，比值變成 $\frac{a+2p_j}{b+1}$。它大於 $\frac ab$ 若且唯若 $2p_j>\frac ab=D$。所以取所有 $p_j>D^*/2$ 的像素，就是最佳的 $A$。
:::

$D^*\le1$，所以最佳門檻永遠不超過 0.5。訓練完把門檻固定在 0.5，通常會漏掉邊界與較暗的粒子。門檻應該在驗證資料上選。

{{fig losses | 左：梯度大小隨 $p_t$ 的變化。中：門檻對 Dice 與像素正確率的影響，模擬 40 萬個校準過的像素。右：所有像素都輸出 0.1 時，前景像素占全部梯度的比例。}}

{{out losses}}

右圖是訓練初期的情況。前景占 1% 時，前景像素在交叉熵中只有 {{v losses.ce1:.0%}} 的梯度，在 Dice 中有 {{v losses.di1:.0%}}。中圖的最佳門檻在 {{v losses.t:.2f}}，和 $D^*/2={{v losses.D:.3f}}/2$ 一致；同一批機率用 0.5 當門檻，Dice 只有 {{v losses.d5:.2f}}。

{{run losses | 三種損失與最佳門檻}}

### 用條件隨機場整理分割結果

逐像素的預測常有零星的破洞與雜點。條件隨機場（conditional random field，CRF）加上「鄰近像素應該同類」的偏好。令 $x_i$ 是像素 $i$ 的標記，

$$
p(x)=\frac1Z\exp\{-E(x)\},\qquad
E(x)=\sum_iU_i(x_i)+\sum_{i<j}w_{ij}\mathbf 1[x_i\ne x_j] .
$$ (eq:crf)

$U_i(l)=-\log s_i(l)$ 來自網路，$w_{ij}\ge0$ 隨距離（以及灰階差）遞減。要對 $2^n$ 種標記加總才能得到邊際機率，算不出來。平均場（mean field）用互相獨立的分布 $q(x)=\prod_iq_i(x_i)$ 去逼近。

::: proof 平均場的更新式
最小化 $\mathrm{KL}(q\Vert p)=\sum_xq(x)\log\frac{q(x)}{p(x)}$。代入 $\log p(x)=-E(x)-\log Z$，

$$
\mathrm{KL}(q\Vert p)=\underbrace{\sum_i\sum_lq_i(l)\log q_i(l)+\E_q[E(x)]}_{F(q)}+\log Z .
$$

$\log Z$ 和 $q$ 無關，所以最小化 $F$。在 $q$ 之下不同像素獨立，

$$
\E_q[E]=\sum_i\sum_lq_i(l)U_i(l)+\sum_{i<j}w_{ij}\Big(1-\sum_lq_i(l)q_j(l)\Big).
$$

固定其他像素，只看 $q_i$。利用 $\sum_lq_i(l)=1$，把 $1-\sum_lq_i(l)q_j(l)$ 寫成 $\sum_lq_i(l)(1-q_j(l))$，和 $q_i$ 有關的部分是

$$
F_i=\sum_lq_i(l)\big[\log q_i(l)+e_i(l)\big],\qquad
e_i(l)=U_i(l)+\sum_{j\ne i}w_{ij}\,(1-q_j(l)).
$$

加上限制 $\sum_lq_i(l)=1$ 的乘數 $\eta$，對 $q_i(l)$ 微分：

$$
\log q_i(l)+1+e_i(l)+\eta=0\ \Rightarrow\ q_i(l)\propto e^{-e_i(l)} .
$$

$F_i$ 對 $q_i$ 是嚴格凸的，所以這是唯一的最小值。逐點更新，$F$ 每一步都不會上升。
:::

$$
q_i(l)=\frac{\exp\{-U_i(l)-\sum_{j\ne i}w_{ij}(1-q_j(l))\}}{\sum_{l'}\exp\{-U_i(l')-\sum_{j\ne i}w_{ij}(1-q_j(l'))\}} .
$$ (eq:mf)

讀法是：鄰居越不像標記 $l$，選 $l$ 的代價越高。$w_{ij}$ 是高斯核時，對 $j$ 的加總就是一次高斯濾波，所有像素可以平行更新，這是全連接 CRF 能算得動的原因 [@densecrf2011]。平行更新不保證 $F$ 下降，但實務上多半收斂。把固定次數的更新展開成網路的層，就能和 U-Net 一起訓練 [@crfrnn2015]。

{{fig crf | 每五個物件有一個特別小。由左到右：真實標記、逐點判斷、最佳耦合、過強的耦合，以及 Dice 與小物件的像素 recall 隨耦合強度的變化。}}

{{out crf}}

小格子可以窮舉，拿來檢查近似的品質：每個小格子取九個像素中最大的邊際機率誤差，再對 40 個格子平均。耦合弱（$w=0.1$）時平均 {{v crf.e1:.3f}}；$w=0.8$ 時平均 {{v crf.e8:.2f}}、最大 {{v crf.m8:.2f}}。平均場忽略像素之間的相關，耦合越強，錯得越多，而且通常過度自信。

大影像上，CRF 把 Dice 從 {{v crf.D0:.2f}} 提高到 {{v crf.Db:.2f}}。耦合太強時，小物件先消失。粒子的側面投影若比較小，CRF 就會系統性地刪掉某些方向，這是要特別檢查的地方。

{{run crf | 平均場更新、窮舉核對與分割}}

### 以大型分割模型為底

Segment Anything（SAM）[@sam2023] 是用大量自然影像訓練的分割模型，給它提示就能切出物件。直接用在顯微照片上，雜訊太強，效果不好。CryoSegNet [@gyawali2024] 的做法是串接：先用在 CryoPPP 上訓練的 U-Net（帶注意力閘）把顯微照片變成乾淨的分割圖，再交給 SAM 的自動遮罩產生器切出一個個物件，最後依大小過濾。論文在 7 種測試蛋白上的平均如下，三種方法都用同一批資料。

| 方法 | precision | recall | F1 | Dice |
|---|---|---|---|---|
| CryoSegNet | 0.792 | 0.747 | 0.761 | 0.719 |
| crYOLO | 0.744 | 0.768 | 0.751 | 0.698 |
| Topaz | 0.704 | 0.802 | 0.729 | 0.683 |

三者的差距不大。下一節會說明這種表格該怎麼讀。

## 評估：分數怎麼算，能信多少 {#eval}

### 指標

把挑到的點和標記做一對一配對，距離不超過容差才算對（一對一很重要，否則一顆粒子挑兩次會算兩次對）。令 $\mathrm{TP}$ 是配對成功的數目：

$$
\text{precision}=\frac{\mathrm{TP}}{\text{挑出的數目}},\qquad
\text{recall}=\frac{\mathrm{TP}}{\text{標記的數目}},\qquad
F_1=\frac{2PR}{P+R} .
$$

$F_1$ 是 $P$ 與 $R$ 的調和平均，也等於 $2\mathrm{TP}/(\text{挑出}+\text{標記})$，和二元遮罩的 Dice 是同一條公式。計算這個分數時，必須先選定一個門檻。平均 precision（average precision，AP）掃過所有門檻，是 precision–recall 曲線下的面積，只看排序好不好。

用框的方法以交集聯集比（intersection over union，IoU）判定對錯。兩個邊長 $b$ 的方框錯開 $(\Delta_x,\Delta_y)$，

$$
\mathrm{IoU}=\frac{J}{2b^2-J},\qquad J=(b-\lvert\Delta_x\rvert)_+\,(b-\lvert\Delta_y\rvert)_+ .
$$

$\mathrm{IoU}>0.6$ 等價於 $J>0.75b^2$：只往一個方向偏時，偏移要小於 $0.25b$。所以門檻的鬆緊和框的大小有關，不同論文的 precision 不能直接並排比較。

### 標記不完整時，分數偏向哪裡

::: proof 隨機漏標只壓低 precision
設真粒子中只有比例 $\rho$ 有標記，而且有沒有標記和會不會被挑到無關。挑出 $m$ 個，其中 $t$ 個是真粒子，真粒子共 $n$ 顆。挑中的真粒子各以機率 $\rho$ 有標記，所以

$$
\E[\mathrm{TP}_{\rm obs}]=\rho t .
$$

$$
P_{\rm obs}\approx\frac{\rho t}m=\rho P,\qquad
R_{\rm obs}\approx\frac{\rho t}{\rho n}=R .
$$

$F_1$ 介於中間：$F_{1,\rm obs}\approx2\rho PR/(\rho P+R)$。
:::

漏標若和外觀有關，情況就不同。人眼容易漏掉暗的粒子，演算法也是。

{{fig labels | 固定一組挑選結果，只改變標記。左：隨機漏標。中：只漏掉較暗的粒子。右：完整標記下，分數隨容差改變。}}

{{out labels}}

標記只剩七成時，precision 從 {{v labels.P:.2f}} 掉到 {{v labels.rp7:.2f}}（隨機漏標），挑選結果完全沒變。若漏掉的都是較暗的粒子，recall 反而從 {{v labels.R:.2f}} 升到 {{v labels.hr7:.2f}}，因為難的粒子從分母消失了。結論是：一個方法找到標記者漏掉的真粒子，會被扣分；和標記者有同樣盲點的方法，會被加分。

{{run labels | 標記不完整的影響}}

CryoPPP [@dhakal2023] 是目前常用的公開標記資料，有 34 種蛋白質、9,893 張顯微照片，由專家標記，並用二維與三維的結果檢查。即使如此，標記也經過某套挑選流程，不能直接當成真值。比較方法時還要注意：訓練與測試要按**蛋白質**分開，同一種蛋白質的不同照片太相似，混在一起會高估推廣能力。

### 最後要看的是下游

挑粒子的目的不是和標記一致，而是得到好的重建。兩者可能分歧。CryoSegNet 的論文用各方法挑的粒子重建，粒子數最多的方法不一定得到最好的解析度。crYOLO 在 NOMPC 資料上挑的粒子比原作者少（226,289 對 337,716）[@wagner2019]。

原因可以從[[likelihood]]的角度理解。後面的重建會對角度與類別做加權，混入的少量雜訊或碎片會在二維分類時被歸到其他類別，再一起剔除，所以 **recall 通常比 precision 值錢**。但有兩種錯誤下游救不回來：系統性漏掉某個方向（重建缺角），以及照著模板挑出來的雜訊（看起來就像好粒子）。

合理的評估順序是：

1. 有標記時，看 precision–recall 曲線，並註明容差與標記來源。
2. 看二維類別平均：有沒有不同方向，垃圾類占多少。
3. 用同樣的後續流程做重建，比較解析度與角度分布，見[[refinement]]與[[resolution]]。

## 標記的成本：主動學習與偽標籤 {#active}

標記是這個問題的瓶頸。除了 PU learning，還有兩個一般的方向。

{{flow active | 少標一點的兩條路。一條挑最該請人標的影像，另一條讓模型替自己標。}}

**主動學習**（active learning）[@settles2012]：讓模型選下一批要標什麼。最簡單的選法是標最不確定的，例如機率最接近 0.5、或熵最大的影像。問題是「不確定」有兩種來源：影像本身就模糊，標了也沒用；模型沒看過這種影像，標了很有用。令 $\omega$ 是模型參數，兩者可以分開：

$$
\underbrace{\mathcal H\big[\E_\omega p(y\mid x,\omega)\big]}_{\text{總不確定性}}
=\underbrace{\E_\omega\mathcal H\big[p(y\mid x,\omega)\big]}_{\text{影像本身}}
+\underbrace{I(y;\omega\mid x)}_{\text{模型不知道}} .
$$ (eq:bald)

$\mathcal H$ 是熵，$I$ 是互資訊。這是互資訊的定義 $I(y;\omega\mid x)=\mathcal H(y\mid x)-\E_\omega\mathcal H(y\mid x,\omega)$ 移項的結果。實作上用多個模型或 dropout 抽樣來近似 $\E_\omega$ [@gal2017]：幾個模型各自很有把握、但彼此意見不同的地方，最值得標。

**偽標籤**：用目前的模型替未標記影像產生標記，再拿來訓練。只收有把握的預測，並要求影像做過擾動後答案不變 [@fixmatch2020]。它的風險和模板偏差相同：模型在自己的輸出上訓練，錯誤會自我強化。需要一小批人工標記當作外部的檢查。

實驗室已有碩士論文探討這兩個方向，見[[lab_picking]]：U-Net 加 CRF 的流程 [@chou2024seg]、不確定性度量的比較 [@li2025active]、基於位置不確定性的主動學習 [@ruan2026active]，以及兩階段的偽標籤 [@liao2026pseudo]。

## 選哪一個工具 {#tools}

| 情況 | 可以先試 | 要注意 |
|---|---|---|
| 新樣品，沒有任何結構 | LoG（RELION）、DoG Picker、crYOLO 或 Topaz 的通用模型 | 大小相近的汙染會進來 |
| 沒有結構，也不想標記 | APPLE（ASPIRE）、KLT picker | 粒子要夠明顯，參數依影像大小調整 |
| 有低解析度結構或類別平均 | 模板比對（RELION） | 模板要低通；在空白處檢查偽陽性 |
| 可以標幾十到幾百顆 | Topaz（PU learning） | $\pi$ 要給對，用保留的標記選 |
| 可以標完整的幾張影像 | crYOLO、U-Net 類 | 漏標會被當成負例 |
| 想用現成的分割模型 | CryoSegNet | 確認訓練資料沒有包含同一種蛋白質 |

這一章實際執行的是自寫程式、RELION 與 ASPIRE；Topaz、crYOLO、CryoSegNet 與 DoG Picker 沒有執行，內容來自論文。

實際的流程很少一次到位。典型的做法是：先用不需要參考的方法挑幾千顆，做二維分類，留下好的類別平均當模板或訓練標記，再對整批資料挑第二次。每繞一圈，前一圈的偏好就會傳下去，所以第一輪漏掉的方向要特別留意。

{{flow pickloop | 沒有現成結構時的兩輪挑選。第一輪的類別平均成為第二輪的參考。}}

::: key 這一章的重點
- 多數方法都是「分數圖、門檻、非極大值抑制」，差別在分數用了多少關於粒子形狀的知識。
- NCC 的分子分母都能寫成互相關，成本是每個模板一次 FFT。去平均與局部正規化能對付亮度與強度的變化，對付不了和模板形狀相近的背景。
- 門檻要用沒有粒子的資料校準。FDR 控制的是雜訊造成的錯誤，管不到冰塊。
- 用模板在雜訊裡挑，平均會得到模板，分半驗證看不出來。模板低通是最簡單的防範。
- 標記不完整時，未標記不等於負例。不偏的 PU 風險要加上非負限制，才能配合大模型使用。
- precision 會被漏標壓低，recall 會被「漏掉難的」抬高。最後的依據是角度分布與重建。
:::

挑好、裁好的粒子影像，每一張的角度、位移與類別都還是未知數。[[em_inference]]處理怎麼在這些未知數之下估計結構。
