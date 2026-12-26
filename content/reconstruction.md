---
title: 已知姿態的三維重建：從投影解回密度圖
short: 三維重建
subtitle: 假設每張影像的方向和位置都已經知道，剩下的是一個很大、但結構很好的線性反問題。這一章把它推導出來並實際解一次。
formula: $\widehat V=\Big(\sum_iA_i^*A_i+\Lambda\Big)^{-1}\sum_iA_i^*y_i$
card: 正規方程式、反投影與密度補償、Fourier 內插、CTF 聯合反演、SSNR 與正則化、Crowther 條件、Toeplitz 與共軛梯度、重建的變異數。
---
單粒子分析的三維部分有兩組未知數：密度圖 $V$，以及每張影像的姿態 $\phi_i=(R_i,t_i)$。這一章先假設姿態已知，只求 $V$。這個假設在實際資料上不成立，但把它獨立出來有兩個理由。第一，[[em_inference]]的每一次 M 步都在做這件事，只是多了後驗權重。第二，姿態固定之後問題變成線性，能用線性代數完整分析：解是否唯一、誤差多大、要多少影像、怎麼算得快。[[orientation]]和[[refinement]]再把姿態放回未知數。

實際的處理流程也確實有這個步驟。精修結束後用最後的姿態重算兩張半圖，或是把同一組姿態套到沒有縮小的影像上，做的都是已知姿態的重建。

## 線性模型與正規方程式 {#model}

第 $i$ 張影像的模型是

$$
y_i=A_iV+\varepsilon_i,\qquad A_i=H_iT_{t_i}P_{R_i},\qquad \varepsilon_i\sim N(0,\sigma^2I_d),
$$ (eq:model)

$P_{R_i}$ 先把密度圖轉到第 $i$ 個方向再沿 $z$ 積分，$T_{t_i}$ 平移，$H_i$ 乘上 CTF。三者對 $V$ 都是線性的，所以 $A_i$ 是線性算子。平移在 Fourier 空間只是乘一個已知相位，可以先從影像移掉，以下就不再寫 $T_{t_i}$。

把 $n$ 張影像疊成一個長向量 $y$，算子疊成 $A$，負對數概似除了常數之外是

$$
\mathcal L(V)=\frac1{2\sigma^2}\|y-AV\|^2=\frac1{2\sigma^2}\sum_{i=1}^n\|y_i-A_iV\|^2 .
$$

::: proof 正規方程式
對任意方向 $U$ 與實數 $s$，

$$
\|y-A(V+sU)\|^2=\|y-AV\|^2-2s\,\langle AU,\,y-AV\rangle+s^2\|AU\|^2 .
$$

$V$ 讓目標函數最小的必要條件，是一次項對每個 $U$ 都等於 0。用伴隨的定義 $\langle AU,w\rangle=\langle U,A^*w\rangle$ 改寫一次項：

$$
\langle U,\,A^*(y-AV)\rangle=0\quad\text{對所有 }U .
$$

所以 $A^*(y-AV)=0$，也就是

$$
A^*A\,V=A^*y .
$$

二次項 $s^2\|AU\|^2\ge0$，因此滿足這個方程的 $V$ 一定讓目標函數最小。解唯一的條件是 $AU=0$ 只有 $U=0$ 一個解，意思是沒有任何非零的密度圖會在所有投影裡都消失。
:::

$$
\Big(\sum_{i=1}^nA_i^*A_i\Big)V=\sum_{i=1}^nA_i^*y_i .
$$ (eq:normal)

右邊是把每張影像反投影後加總。左邊的 $A^*A$ 描述每個 Fourier 係數被量了幾次、量得多準。解這個方程，就是把反投影造成的重複計數除掉。

不要想把 $A$ 當成矩陣存下來。$L=32$、$n=600$ 時，$A$ 有 $600\times32^2\approx6.1\times10^5$ 列、$32^3=32768$ 行，用雙精度存要約 160 GB。真正的資料邊長是 300 到 500 像素，差距更大。所以本章的每個方法都只需要兩件事：會算 $AV$，也會算 $A^*w$。

### 伴隨算子長什麼樣

[[image_formation]]已經證明過投影的伴隨是反投影。這裡需要它的 Fourier 版本，因為計算都在那裡做。

令 $\widehat V$ 是密度圖的三維 Fourier 轉換，$k=(k_x,k_y)$ 是影像的頻率。中央切片定理說

$$
\widehat{(P_RV)}(k)=\widehat V\big(R\T(k_x,k_y,0)\T\big).
$$ (eq:slice)

本站的投影定義是 $(P_RV)(x,y)=\int V(R\T(x,y,z)\T)\,dz$，所以切片上出現 $R\T$。共同線的文獻常用 $V(Rr)$，切片就落在 $\widehat V(Rk)$。讀不同論文時先看這一點，否則旋轉會差一個轉置。

::: proof 投影與 CTF 合起來的伴隨
設影像 $w$ 的 Fourier 轉換是 $\widehat w$，CTF 是實數函數 $H$。由 Parseval 等式，再把式 [[eq:slice]] 代進去：

$$
\begin{aligned}
\langle HP_RV,\,w\rangle
&=\int H(k)\,\widehat V\big(R\T(k,0)\big)\,\overline{\widehat w(k)}\,dk\\
&=\int\!\!\int \widehat V\big(R\T(k,k_z)\big)\,\delta(k_z)\,H(k)\,\overline{\widehat w(k)}\,dk\,dk_z .
\end{aligned}
$$

換變數 $\xi=R\T(k,k_z)$。旋轉的 Jacobian 是 1，$(k,k_z)=R\xi$：

$$
=\int\widehat V(\xi)\;\overline{\delta\big((R\xi)_z\big)\,H\big((R\xi)_{xy}\big)\,\widehat w\big((R\xi)_{xy}\big)}\;d\xi .
$$

依定義，跟 $\widehat V$ 做內積的那個函數就是 $(HP_R)^*w$ 的 Fourier 轉換。
:::

$$
\widehat{(A_i^*y_i)}(\xi)=H_i\,\widehat y_i\big|_{(R_i\xi)_{xy}}\;\delta\big((R_i\xi)_z\big).
$$ (eq:adjoint)

伴隨做的事情很具體：先把影像的每個頻率乘上 CTF，再把整張 Fourier 平面放回三維空間中它原來的位置。乘 CTF 是最小平方自己推出來的，不是額外的校正。CTF 接近 0 的頻率幾乎沒有訊號，乘上去之後它在加總裡的份量也就接近 0。

寫程式時最常出錯的地方是 $A$ 和 $A^*$ 不是一對。檢查方法是隨機產生 $U$ 和 $Z$，看 $\langle Z,AU\rangle$ 和 $\langle A^*Z,U\rangle$ 差多少。

{{code adjoint}}

{{out adjoint}}

第一行是離散密度圖切片和閉式投影的差，來自密度圖在格點上取樣與截斷。第二行接近雙精度的極限，伴隨是對的。第三行檢查的是 $A^*A$ 的卷積結構，在[[#cg]]推導。

這裡的 `A` 和 `At` 用非均勻快速 Fourier 轉換（nonuniform fast Fourier transform，NUFFT）計算，誤差設在 $10^{-9}$，等於把內插誤差排除在外。內插怎麼做，在[[#dfi]]說明。

平移的處理值得補一句。實際的影像沒有置中，平移量是 $t_i$ 時，$\widehat{(T_{t_i}x)}(k)=e^{-2\pi ik\cdot t_i}\widehat x(k)$。它的伴隨是乘上共軛的相位，也就是把影像移回去。因為相位的絕對值是 1，$T_{t_i}^*T_{t_i}=I$，平移不會改變 $A^*A$，只出現在 $A^*y$ 裡。這就是一開始可以先把它移掉的理由。CTF 則不同，$H_i^*H_i=H_i^2$ 不是 1，所以兩邊都有它。用內插在實空間移動影像會造成額外的模糊，乘相位在帶限、週期的影像上是精確的，非整數像素的平移也一樣。邊長是偶數時，Nyquist 頻率的係數必須是實數，不能乘上任意相位，通常把它設成 0。

## 反投影、加權反投影與密度補償 {#backprojection}

最直接的想法是把每張影像沿著它的投影方向抹回去再加總，也就是只算 $A^*y$。結果會很模糊。原因可以精確算出來。

{{concept adjoint | 投影、它的伴隨，以及很多方向的反投影相加。}}

::: proof 投影方向均勻時 $A^*A$ 的取樣密度
在 Fourier 空間，$A^*A$ 把 $\widehat V(\xi)$ 乘上通過 $\xi$ 的切片數（先不管 CTF）。一張影像對 $\xi$ 的貢獻是 $\delta((R\xi)_z)$。

$(R\xi)_z=\xi\T(R\T e_3)$，而 $\nu=R\T e_3$ 是投影方向。投影方向均勻時，$\nu$ 在單位球面上均勻分布，$\xi\T\nu=|\xi|\cos\theta$，其中 $\cos\theta$ 在 $[-1,1]$ 上均勻（Archimedes 的球面面積定理）。所以 $u=(R\xi)_z$ 在 $[-|\xi|,|\xi|]$ 上均勻，密度是 $1/(2|\xi|)$。於是

$$
\E\,\delta\big((R\xi)_z\big)=\int_{-|\xi|}^{|\xi|}\delta(u)\,\frac{du}{2|\xi|}=\frac1{2|\xi|} .
$$

$n$ 張影像加起來，期望的取樣密度是 $n/(2|\xi|)$。
:::

$$
\E\,\widehat{(A^*AV)}(\xi)=\frac{n}{2|\xi|}\,\widehat V(\xi).
$$ (eq:density)

低頻在每張影像裡都出現，所以被重複加了很多次；高頻的殼層面積大，每個位置分到的切片少。反投影因此等於把真正的密度圖乘上 $1/|\xi|$，看起來就是一團霧。補救方法是除掉這個密度：

$$
\widehat V_{\mathrm{WBP}}(\xi)=\frac{2|\xi|}{n}\,\widehat{(A^*y)}(\xi).
$$ (eq:wbp)

這叫加權反投影（weighted back-projection，WBP），權重 $|\xi|$ 就是斜坡濾波。[[prereq_stats]]裡的精度（變異數的倒數）與這裡的取樣密度扮演同樣的角色，除以它是在求加權平均。

式 [[eq:wbp]] 依賴投影方向均勻。投影方向不均勻時，每個位置的實際密度不同，通用的做法是替每個取樣點找一個權重 $w_j$，使

$$
\sum_jw_j\,\varphi(\xi-\xi_j)\approx1,\qquad |\xi|\le k_{\max},
$$

$\varphi$ 是內插核。直觀的意思是：擠在一起的點每個分少一點，孤立的點分多一點。這叫密度補償（density compensation）。它求的是一組對角權重，拿來近似 $(A^*A)^{-1}$。真正的 $(A^*A)^{-1}$ 不是對角的，所以密度補償仍然是近似；直接解式 [[eq:normal]] 才是最小平方解 [@penczek2010]。

{{fig backproj | 600 張 $32\times32$ 影像、SNR 為 2、姿態已知。右圖是重建在每一殼的振幅除以真值；反投影沿著 $1/(2|k|)$ 下降，另外兩種維持在 1，直到雜訊開始超過訊號。}}

{{run backproj | 三種重建的比較}}

反投影縮放到最佳倍率後，相對誤差仍有 {{v backproj.ebp:.2f}}，加權反投影降到 {{v backproj.ewbp:.2f}}，最小平方是 {{v backproj.els:.2f}}。

三種做法在第 12 殼的 Fourier 殼層相關（Fourier shell correlation，FSC）是 {{v backproj.f12bp:.2f}}、{{v backproj.f12wbp:.2f}}、{{v backproj.f12ls:.2f}}，前兩個完全相同。FSC 在每一殼內做正規化，逐殼乘上一個正的常數不會改變它。所以 FSC 可以判斷每一殼的訊號和雜訊的比例，卻看不出各殼之間的振幅對不對。振幅錯了，密度圖照樣是糊的。

把影像一張一張放進 Fourier 空間，可以看到密度怎麼累積起來。

{{steps insert-steps | 影像逐張進入三維 Fourier 空間，每一格都用目前的影像重新求解}}

覆蓋率也能預測。以體素邊長為單位，切片碰到 $\xi$ 所在體素的條件大約是 $|(R\xi)_z|\le\tfrac12$。前面算過 $(R\xi)_z$ 在 $[-|\xi|,|\xi|]$ 上均勻，所以一張影像碰到它的機率約 $1/(2|\xi|)$，$n$ 張之後至少碰到一次的機率是

$$
1-\Big(1-\frac1{2|\xi|}\Big)^n .
$$

第 12 殼的 $1/(2|\xi|)=1/24$。$n=8$ 時公式給 0.29，$n=64$ 時給 0.93；模擬裡實際數到 {{v insert.cov8:.2f}} 和 {{v insert.cov64:.2f}}。覆蓋率到 1 只代表每個位置都有資料，不代表資料夠準。圖中從 64 張到 256 張，覆蓋率只增加一點，誤差仍從 {{v insert.err64:.2f}} 降到 {{v insert.err256:.2f}}，這時增加的是每個位置的重複次數。

## 直接 Fourier 反演與內插 {#dfi}

式 [[eq:adjoint]] 要把二維平面上的規則格點放到三維的任意位置，三維格點和它們對不上，需要內插。這就是直接 Fourier 反演（direct Fourier inversion）的主要誤差來源。以一維說明就夠了，三維用各方向的乘積。

密度圖 $V$ 的支撐在 $|x|\le L/2$，想求 $\widehat V$ 在非格點頻率 $\kappa$ 的值。做法有三步：把 $V$ 補零到長度 $P$（過取樣倍率 $\alpha=P/L$），做快速 Fourier 轉換（fast Fourier transform，FFT）得到間隔 $1/P$ 的格點值，再用核 $\varphi$ 加權平均附近幾個格點：

$$
\widetilde V(\kappa)=\sum_{m\in\mathbb Z}\varphi(P\kappa-m)\,\widehat V(m/P).
$$

::: proof 內插誤差由核的 Fourier 轉換決定
把 $\widehat V(m/P)=\sum_xV(x)e^{-2\pi imx/P}$ 代入並交換加總順序：

$$
\widetilde V(\kappa)=\sum_xV(x)\sum_m\varphi(P\kappa-m)e^{-2\pi imx/P}.
$$

對內層用 Poisson 求和公式。令 $g(m)=\varphi(P\kappa-m)e^{-2\pi imx/P}$，它的 Fourier 轉換在整數 $j$ 的值是

$$
\widehat g(j)=\int\varphi(P\kappa-u)e^{-2\pi iu(x/P+j)}du
=\widehat\varphi\Big(\frac xP+j\Big)e^{-2\pi iP\kappa(x/P+j)},
$$

其中用了 $u\to P\kappa-u$ 與 $\varphi$ 是偶函數。$\sum_mg(m)=\sum_j\widehat g(j)$，所以

$$
\widetilde V(\kappa)=\sum_xV(x)\Big\{\widehat\varphi\Big(\frac xP\Big)e^{-2\pi i\kappa x}+\sum_{j\ne0}\widehat\varphi\Big(\frac xP+j\Big)e^{-2\pi i\kappa(x+jP)}\Big\}.
$$

第一項是想要的轉換，只是 $V(x)$ 多乘了 $\widehat\varphi(x/P)$。這個因子已知，事先用 $V(x)/\widehat\varphi(x/P)$ 取代 $V(x)$ 就能消掉。剩下的是混疊項，消不掉，相對大小是

$$
\epsilon(x)=\sum_{j\ne0}\frac{|\widehat\varphi(x/P+j)|}{|\widehat\varphi(x/P)|},\qquad |x|\le\frac L2 .
$$
:::

$$
\epsilon=\max_{|x|\le L/2}\ \sum_{j\ne0}\frac{|\widehat\varphi(x/P+j)|}{|\widehat\varphi(x/P)|}.
$$ (eq:alias)

這個式子說明了三件事。

第一，除以 $\widehat\varphi(x/P)$ 的動作不能省。它叫實空間校正（gridding correction），不做的話，密度圖邊緣會變暗。

第二，過取樣有效。$|x|/P\le1/(2\alpha)$，倍率越大，物體占的範圍離 $\widehat\varphi$ 在整數附近的旁瓣越遠。線性內插的 $\widehat\varphi(s)=\mathrm{sinc}^2(s)$，兩倍過取樣時最壞的位置在 $x/P=1/4$，最大的一項是

$$
\Big(\frac{\mathrm{sinc}(3/4)}{\mathrm{sinc}(1/4)}\Big)^2=\Big(\frac{1}{3}\Big)^2\approx0.11 .
$$

第三，核可以挑。想要支撐窄（省計算）、又想要 $\widehat\varphi$ 在 $|s|>1-1/(2\alpha)$ 之外很小，兩者互相牽制。Kaiser–Bessel 核在這個取捨上接近最好，參數有現成公式 [@beatty2005]。

{{fig gridding | 左：三種核的 Fourier 轉換，綠色是兩倍過取樣時物體占的範圍，混疊來自往左右平移 1 的位置。右：密度圖填滿整個球時，切片相對於精確 NUFFT 的誤差。}}

{{out gridding}}

測試用的密度圖是填滿整個球的白雜訊，這對內插最不利，因為物體一直延伸到邊緣。線性內插、不過取樣的誤差是 {{v gridding.lin1:.2f}}，兩倍過取樣加上校正降到 {{v gridding.lin2:.3f}}，不校正則是 {{v gridding.lin2n:.2f}}。寬度 6 的 Kaiser–Bessel 在兩倍過取樣下是 $6\times10^{-6}$，代價是每個點要讀 $6^3=216$ 個格點，線性內插只要 8 個。

{{run gridding | 核、過取樣與實空間校正}}

「先校正、再補零、FFT、核內插」這套流程就是 NUFFT。把它的步驟反過來做，得到的是伴隨。有誤差界的現成函式庫很多 [@greengard2004; @fessler2003; @barnett2019finufft]，本章用 FINUFFT。

要不要這麼準，看雜訊。重建裡每個體素的雜訊誤差如果有 10%，把內插誤差從 1% 降到 0.0001% 沒有幫助。RELION 的投影用兩倍補零加三線性內插 [@scheres2012relion]，就是這個考量。但低頻的 SNR 很高，內插的系統誤差在那裡可能比雜訊大，而且對同一組角度的所有影像都一樣，不會平均掉。

## CTF 聯合反演 {#ctf}

加回 CTF 之後，正規方程式的每個頻率變得更有意思。先看理想情況：某個三維頻率 $\xi$ 被 $m$ 張影像量到，它們的 CTF 值是 $h_1,\dots,h_m$，影像係數是

$$
Y_j=h_jV+E_j,\qquad E_j\ \text{獨立，平均 }0,\ \text{變異數 }\sigma^2 ,
$$

這裡 $V$ 指該頻率的未知係數。

::: proof 逐頻率的最小平方與 Wiener 解
**最小平方。** 對 $\sum_j|Y_j-h_jV|^2$ 微分，$-2\sum_jh_j(Y_j-h_jV)=0$，得

$$
\widehat V_{\mathrm{LS}}=\frac{\sum_jh_jY_j}{\sum_jh_j^2},\qquad
\E\widehat V_{\mathrm{LS}}=V,\qquad
\Var\widehat V_{\mathrm{LS}}=\frac{\sum_jh_j^2\sigma^2}{(\sum_jh_j^2)^2}=\frac{\sigma^2}{\sum_jh_j^2}.
$$

**加上先驗。** 設 $V\sim N(0,\tau^2)$，負對數後驗除了常數是

$$
\frac1{2\sigma^2}\sum_j|Y_j-h_jV|^2+\frac1{2\tau^2}|V|^2 .
$$

微分為 0：$\big(\sum_jh_j^2/\sigma^2+1/\tau^2\big)V=\sum_jh_jY_j/\sigma^2$，兩邊乘 $\sigma^2$：

$$
\widehat V_{\mathrm{MAP}}=\frac{\sum_jh_jY_j}{\sum_jh_j^2+\sigma^2/\tau^2}=\gamma\,\widehat V_{\mathrm{LS}},\qquad
\gamma=\frac{\sum_jh_j^2}{\sum_jh_j^2+\sigma^2/\tau^2}.
$$

**均方誤差。** 固定 $V$，偏差是 $(\gamma-1)V$，變異數是 $\gamma^2\sigma^2/D$，$D=\sum_jh_j^2$。對先驗取平均：

$$
\mathrm{MSE}(\gamma)=(1-\gamma)^2\tau^2+\gamma^2\frac{\sigma^2}D .
$$

對 $\gamma$ 微分，$-2(1-\gamma)\tau^2+2\gamma\sigma^2/D=0$，解出 $\gamma=\tau^2/(\tau^2+\sigma^2/D)=D/(D+\sigma^2/\tau^2)$，和 MAP 的收縮係數相同。即使 $V$ 不是常態分布，只要 $\tau^2=\E|V|^2$，這個 $\gamma$ 仍是最好的線性收縮。
:::

$$
\widehat V(\xi)=\frac{\sum_jh_jY_j}{\sum_jh_j^2+\sigma^2/\tau^2(\xi)} .
$$ (eq:wiener)

這是 Wiener 濾波，也是每一殼各有一個參數的 Tikhonov 正則化。算一個小例子：$h=(0.9,\,0.2,\,-0.6)$、$\sigma^2=1$、$\tau^2=1$。$D=0.81+0.04+0.36=1.21$。最小平方的均方誤差是 $1/1.21=0.83$。Wiener 解的 $\gamma=1.21/2.21=0.55$，偏差平方是 $0.45^2=0.20$，變異數是 $0.55^2/1.21=0.25$，合計 0.45，差不多減半。

由式 [[eq:wiener]] 可以讀出幾個實務上的結論：

- **負的 CTF 不會抵消。** 分子裡 $h_jY_j$ 的訊號部分是 $h_j^2V$，永遠同號。直接平均 $Y_j$ 才會抵消。
- **只翻相位也能用，但不是最佳。** 把 $Y_j$ 乘上 $\mathrm{sign}(h_j)$ 再平均，訊號不抵消，可是沒有替 $|h_j|$ 小的影像降低權重，也沒有把振幅還原。
- **離焦要有變化。** 只有一種離焦時，CTF 的零點全部落在同一個頻率，那裡 $D=0$，沒有資料。離焦分散，零點錯開，$D$ 才會到處大於 0。

{{fig wiener | 800 張影像，上排全部用同一個離焦，下排分散在八個離焦。每張圖底下是和真值的相對誤差。不管 CTF 的重建黑白相反，因為欠焦影像的低頻 CTF 是負的。}}

{{out wiener}}

單一離焦時，翻相位的 FSC 在 CTF 接近 0 的幾殼明顯凹下去。聯合反演也受同一個零點影響，凹洞卻淺得多，原因有二。一個殼有一像素的厚度，CTF 只在其中一個很薄的球面上剛好是 0，聯合反演會自動偏重同一殼裡 $|h|$ 較大的頻率，翻相位則一視同仁。另外，物體大小有限使相鄰頻率互相關聯，正規方程式會把鄰近的資訊帶進來。零點附近的雜訊仍然比較大，只是沒有完全失去資料。

聯合反演不收縮的誤差是 {{v wiener.many2:.2f}}，MAP 是 {{v wiener.many3:.2f}}，但兩者的 FSC 曲線幾乎重合。收縮是逐殼進行，所以主要改變的是各殼的振幅：把雜訊多的殼壓低，實空間的誤差因此大幅下降，每一殼內的訊雜比沒有變。

{{run wiener | 離焦與 CTF 處理方式}}

## 訊雜比與正則化參數 {#ssnr}

式 [[eq:wiener]] 需要 $\sigma^2$ 和 $\tau^2$。$\sigma^2$ 可以從影像的背景估計，$\tau^2(|\xi|)$ 是未知密度圖的功率譜。RELION 的做法是從資料估它 [@scheres2012bayes; @scheres2012relion]，屬於經驗貝氏。

先定義頻譜訊雜比（spectral signal-to-noise ratio，SSNR）。在第 $s$ 殼，最小平方解的訊號功率是 $\tau_s^2$。假設殼內每個位置的資料精度 $\sum h^2$ 差不多，都是 $D_s$，雜訊功率就是 $\sigma^2/D_s$，所以

$$
\mathrm{SSNR}_s=\frac{\tau_s^2}{\sigma^2/D_s}=\frac{\tau_s^2D_s}{\sigma^2} .
$$ (eq:ssnr)

用它改寫收縮係數，得到 $\gamma=\mathrm{SSNR}/(\mathrm{SSNR}+1)$。要估 SSNR，把資料隨機分成兩半各自重建，比較兩張半圖就行。FSC 的統計性質、門檻與常見誤用在[[resolution]]完整討論，這裡只需要定義和期望值：

$$
F_s=\frac{\mathrm{Re}\sum_{\xi\in s}\widehat V_1(\xi)\overline{\widehat V_2(\xi)}}{\sqrt{\sum_{\xi\in s}|\widehat V_1(\xi)|^2\,\sum_{\xi\in s}|\widehat V_2(\xi)|^2}} .
$$

::: proof 由半圖的 FSC 求 SSNR
兩張半圖各用一半資料，精度是 $D_s/2$，寫成

$$
\widehat V_1=S+N_1,\qquad \widehat V_2=S+N_2,\qquad \E|S|^2=\tau_s^2,\quad \E|N_1|^2=\E|N_2|^2=\frac{2\sigma^2}{D_s} .
$$

假設 $N_1$、$N_2$ 互相獨立，也和 $S$ 不相關，殼裡的係數夠多，平均可以換成期望值。分子的期望是 $\tau_s^2$，因為三個交叉項都是 0。分母的兩個功率都是 $\tau_s^2+2\sigma^2/D_s$。所以

$$
F_s\approx\frac{\tau_s^2}{\tau_s^2+2\sigma^2/D_s}=\frac{\mathrm{SSNR}_s/2}{\mathrm{SSNR}_s/2+1} .
$$

解出 $\mathrm{SSNR}_s/2=F_s/(1-F_s)$，這是一半資料的訊雜比，全部資料是兩倍。

**和真值的相關。** 全部資料的重建是 $\widehat V=S+N$，雜訊功率 $\sigma^2/D_s$，它和 $S$ 的相關是

$$
C_s=\frac{\tau_s^2}{\sqrt{\tau_s^2(\tau_s^2+\sigma^2/D_s)}}=\sqrt{\frac{\mathrm{SSNR}_s}{1+\mathrm{SSNR}_s}}=\sqrt{\frac{2F_s}{1+F_s}} .
$$

最後一步代入 $\mathrm{SSNR}_s=2F_s/(1-F_s)$。
:::

$$
\mathrm{SSNR}_s=\frac{2F_s}{1-F_s},\qquad
\widehat\tau_s^2=\mathrm{SSNR}_s\,\frac{\sigma^2}{D_s} .
$$ (eq:tau)

RELION 讓兩半各自精修，每半用的是一半資料的 $F_s/(1-F_s)$ [@scheres2012relion]，和這裡的公式差一個 2，因為那裡的 $D_s$ 也只有一半。推導的關鍵假設是 $N_1$ 與 $N_2$ 獨立。本章的姿態是已知的，假設成立；姿態也要從資料估時就不一定了，[[refinement]]會看到它怎麼出錯。

{{fig ssnr | 1,000 張影像、10 種離焦。左：半圖的 FSC 和公式的預測。中：由式 [[eq:tau]] 估到的訊號功率。右：把 $\sigma^2/\widehat\tau^2$ 整個乘上一個倍數時的重建誤差。}}

{{out ssnr}}

FSC 和公式的預測很接近，前 8 殼的 $\widehat\tau^2$ 是真的訊號功率的 0.57 到 1.04 倍。偏差最大的是最低的幾殼：那裡的係數很少，$D_s$ 在殼內變化又大，用一個平均值代表並不準。好在 SSNR 上百時，$\tau^2$ 差一倍也幾乎不改變收縮。過了第 10 殼，FSC 只剩抽樣誤差，$\widehat\tau^2$ 也就沒有意義了。這對重建影響不大：SSNR 只有 0.05 時收縮係數也約 0.05，估成兩倍或一半都一樣接近 0。

右圖回答一個實際問題：這樣選的參數好不好？把整條 $\sigma^2/\tau^2$ 乘上 0.03 到 30 倍，誤差最低點出現在 {{v ssnr.best:.0f}} 倍。用估計的 $\tau^2$ 重建，誤差是 {{v ssnr.efsc:.3f}}，用真值重建則是 {{v ssnr.etrue:.3f}}。每個頻率用同一個常數，就算挑到最好的常數也有 {{v ssnr.eflat:.2f}}，完全不收縮是 {{v ssnr.e0:.2f}}。訊號功率從第 1 殼到第 15 殼掉了五個數量級，一個常數不可能同時適合所有頻率。

{{run ssnr | 由半圖估訊號功率並檢查正則化參數}}

RELION 另外留了一個可調的倍數 $T$（指令選項 `--tau2_fudge`），把收縮係數改成 $D_s/(D_s+\sigma^2/(T\tau_s^2))$。$T>1$ 等於相信訊號比估到的更強，收縮較少。理由是式 [[eq:wiener]] 假設同一殼的係數互相獨立，而真實的密度圖有相關，資料實際能支持的比這個模型說的更多。原始論文以經驗取 $T=4$ [@scheres2012bayes]，目前三維分類也常用這個值。上圖右邊的橫軸就是 $1/T$。在這個模擬裡 $T=1$ 最好，調到 $T\approx3$ 誤差只略微增加。$T$ 沒有理論上的正確值；調大之後看到的細節變多，不能當作資料變好的證據。

這個先驗也有代價。它假設同一殼內的係數彼此獨立，且變異數相同。真正的蛋白質不是這樣：溶劑區是平的，密度集中在分子內部。所以用同樣的資料可以做得更好，[[refinement]]會談利用這些資訊的方法。

## 要多少個角度：Crowther 條件 {#crowther}

沒有雜訊時，多少張影像才夠？這是取樣問題，經典答案是 Crowther 條件 [@crowther1970]。它最早針對單軸傾斜：物體繞一個軸等間隔轉，取 $N$ 個角度。

::: proof Crowther 條件
物體在一個直徑為 $D$ 的圓內。寫成 $V(x)=V(x)\,\mathbf 1(|x|\le D/2)$，由卷積定理

$$
\widehat V=\widehat V*\widehat{\mathbf 1}_D .
$$

$\widehat{\mathbf 1}_D$ 的主瓣寬度大約是 $1/D$，所以 $\widehat V$ 在 $1/D$ 的距離內變化不大。依照取樣定理，支撐長度為 $D$ 的函數，它的 Fourier 轉換以間隔不超過 $1/D$ 取樣就能完整決定。

在垂直於轉軸的平面上，資料落在 $N$ 條通過原點的直線，相鄰夾角 $\Delta\theta=\pi/N$（180° 之後開始重複，因為實數影像的 Fourier 轉換共軛對稱）。半徑 $k$ 處，相鄰兩條線的弧長是 $k\Delta\theta$。要求它不超過 $1/D$：

$$
k\,\frac\pi N\le\frac1D\quad\Longrightarrow\quad k\le\frac N{\pi D} .
$$

以解析度 $d=1/k$ 表示就是 $N\ge\pi D/d$。
:::

$$
k_{\max}=\frac N{\pi D},\qquad N\ge\frac{\pi D}{d} .
$$ (eq:crowther)

{{concept crowther | 拖曳角度數與物體直徑，看補得起來的頻率範圍。這是單軸傾斜的二維圖，數值由式 [[eq:crowther]] 即時計算。}}

{{fig crowther | 直徑 40 像素的圓內填滿隨機紋理，讓每個頻率都有訊號，再用等間隔的角度重建，沒有雜訊。虛線是式 [[eq:crowther]] 的上限。}}

{{out crowther}}

誤差都在虛線之後才開始上升，而且多撐了一段。原因是重建用了「物體在圓內」這個條件，它可以從兩側的線外插出中間的值。離虛線越遠，外插越靠不住。

單粒子的角度是隨機的，情況不同。用前面的覆蓋機率，一張影像碰到 $|\xi|=k$ 附近（厚度 $1/D$）的機率約是 $1/(2kD)$。直徑 $D=150$ Å、解析度 3 Å，$kD=50$，平均每 100 張影像就有一張碰到指定的體素。幾千張影像就足以填滿整個球殼。實際收集幾萬到幾百萬張，不是為了填滿 Fourier 空間，是為了壓低雜訊：變異數是 $\sigma^2/D(\xi)$，SNR 只有 0.01 時每個位置要重複幾百次以上才看得清楚。

這個比較可以寫成公式。它把影像張數和每一殼的 SSNR 連起來，之後談粒子數與解析度時會一直用到。

::: proof SSNR 與影像張數
設投影方向均勻，影像在頻率 $k$ 的雜訊功率是 $\sigma^2$，CTF 平方的平均是 $\overline{H^2}$，密度圖在第 $k$ 殼的功率是 $\tau^2(k)$。

一張影像碰到某個三維頻率的機率正比於 $1/(2k)$，所以 $n$ 張影像在那裡累積的資料精度是

$$
D(k)=c\,\frac{n\,\overline{H^2}(k)}{2k},
$$

$c$ 只和離散化的單位有關（本章的么正轉換下 $c=L$）。代入式 [[eq:ssnr]]：

$$
\mathrm{SSNR}(k)=\frac{\tau^2(k)}{\sigma^2}\cdot\frac{c\,n\,\overline{H^2}(k)}{2k} .
$$

固定要求 $\mathrm{SSNR}(k)=1$，解出

$$
n(k)=\frac{2k\,\sigma^2}{c\,\overline{H^2}(k)\,\tau^2(k)} .
$$

若高頻的訊號以 $\tau^2(k)=\tau_0^2e^{-Bk^2/2}$ 衰減（振幅是 $e^{-Bk^2/4}$，平方後是 $e^{-Bk^2/2}$），取對數得

$$
\log n(k)=\text{常數}+\log\frac{k}{\overline{H^2}(k)}+\frac B2k^2 .
$$
:::

最後一式的主要項是 $Bk^2/2$：想把解析度往前推，影像張數要指數增加 [@rosenthal2003]。從 4 Å 推到 3 Å，$k^2$ 由 $1/16$ 變成 $1/9$，$B=100$ Å² 時需要 $e^{50(1/9-1/16)}\approx11$ 倍的影像，再乘上 $k$ 的比例 $4/3$，大約 15 倍。[[refinement]]會用這個關係從資料估 $B$，並討論它什麼時候失效。

所以在單粒子分析中，Crowther 條件通常不是瓶頸，但有兩個例外：投影方向集中在少數方向時，某些區域再多影像也填不到；斷層掃描的傾斜範圍有限，缺口是固定的。前者在[[refinement]]討論。


## 共軛梯度、Toeplitz 結構與預條件 {#cg}

把先驗放進來，要解的方程是

$$
MV=b,\qquad M=A^*A+\Lambda=S^*WS+\Lambda,\qquad b=A^*y=S^*(H\,y),
$$ (eq:linear)

這裡把 $A$ 拆成 $A=HS$：$S$ 是不含 CTF 的切片算子，$H$ 是 CTF，$W=\mathrm{diag}(H_i^2)$。$\Lambda$ 在第 $s$ 殼乘上 $\sigma^2/\tau_s^2$。$M$ 對稱、正定，邊長是 $L^3$，沒辦法直接分解。共軛梯度（conjugate gradient，CG）只需要反覆計算 $Mp$。

### $S^*WS$ 是卷積

直接算 $S^*WSp$ 要對所有影像做一次投影和一次反投影，$n$ 有幾十萬時每次迭代都很貴。幸好它有特殊結構。

::: proof $S^*WS$ 的 Toeplitz 結構
把所有影像的所有頻率點編號為 $j$，三維位置是 $\xi_j$，權重是 $W_j$。離散的切片運算是 $(SV)_j=\sum_{r'}V(r')e^{-2\pi i\,\xi_j\cdot r'}$，伴隨是 $(S^*w)(r)=\sum_jw_je^{2\pi i\,\xi_j\cdot r}$。合起來

$$
\begin{aligned}
(S^*WSV)(r)&=\sum_jW_je^{2\pi i\,\xi_j\cdot r}\sum_{r'}V(r')e^{-2\pi i\,\xi_j\cdot r'}\\
&=\sum_{r'}V(r')\underbrace{\sum_jW_je^{2\pi i\,\xi_j\cdot(r-r')}}_{K(r-r')} .
\end{aligned}
$$

係數只和 $r-r'$ 有關，所以 $S^*WS$ 是和 $K$ 的卷積。$r$ 與 $r'$ 每個座標都在 $L$ 個整數上變動，差在 $-(L-1)$ 到 $L-1$ 之間，因此 $K$ 只需要在邊長 $2L$ 的格點上知道。
:::

$$
S^*WS\,V=K*V,\qquad K(r)=\sum_jW_j\,e^{2\pi i\,\xi_j\cdot r}.
$$ (eq:toeplitz)

這種只和位置差有關的矩陣叫 Toeplitz 矩陣。把 $V$ 補零到 $(2L)^3$，做 FFT、乘上 $\widehat K$、反轉換、再裁回 $L^3$，就得到精確結果，沒有近似。核 $K$ 用一次 NUFFT 算好存起來，之後每次迭代的成本是 $O(L^3\log L)$，**和影像張數無關** [@wang2013firm]。前面的 `adjoint` 程式比較了兩種計算方式，相對差是 $8\times10^{-10}$，剛好是 NUFFT 的精度。

$K$ 本身也有意義。它是點擴散函數（point spread function，PSF）：若真值是一個點，不加權的反投影會得到 $K$。角度分布的一切影響都在 $K$ 裡面。

### 共軛梯度在做什麼

解 $MV=b$ 等於最小化 $f(V)=\tfrac12V\T MV-b\T V$。負梯度就是殘差 $r=b-MV$。最陡下降每步沿著 $r$ 走，方向會來回重複。CG 改成每步都和先前的方向 $M$-共軛，也就是 $p_i\T Mp_j=0$。

::: proof 共軛方向為什麼一次就到位
設 $p_0,\dots,p_{m-1}$ 兩兩 $M$-共軛，$V=\sum_ja_jp_j$（從 $V_0=0$ 出發）。代入 $f$：

$$
f\Big(\sum_ja_jp_j\Big)=\sum_j\Big(\tfrac12a_j^2\,p_j\T Mp_j-a_j\,b\T p_j\Big),
$$

交叉項全部消失，每個 $a_j$ 可以分開最小化，$a_j=b\T p_j/p_j\T Mp_j$。所以沿 $p_j$ 走過一次之後，以後不必再修正這個方向。

$p_j$ 由 $r_0,\dots,r_j$ 做共軛化得到，前 $m$ 步搜尋過的空間是 $\mathcal K_m=\mathrm{span}\{b,Mb,\dots,M^{m-1}b\}$。因此第 $m$ 步的解是 $\mathcal K_m$ 裡讓 $f$ 最小的那個。令 $V_\star=M^{-1}b$，$f(V)-f(V_\star)=\tfrac12\|V-V_\star\|_M^2$，其中 $\|u\|_M^2=u\T Mu$。$\mathcal K_m$ 的元素可以寫成 $q(M)b=q(M)MV_\star$，$q$ 是 $m-1$ 次多項式，於是 $V_\star-V_m=p(M)V_\star$，$p(\lambda)=1-\lambda q(\lambda)$ 滿足 $p(0)=1$。所以

$$
\|V_m-V_\star\|_M\le\min_{p(0)=1,\ \deg p\le m}\ \max_{\lambda\in\mathrm{spec}(M)}|p(\lambda)|\;\|V_\star\|_M .
$$

取 Chebyshev 多項式，右邊不超過 $2\Big(\dfrac{\sqrt\kappa-1}{\sqrt\kappa+1}\Big)^m\|V_\star\|_M$，$\kappa$ 是 $M$ 的條件數。
:::

收斂速度由特徵值的分布決定。投影方向均勻時，式 [[eq:density]] 告訴我們 $A^*A$ 的特徵值大約是 $n/(2|\xi|)$，最大和最小相差約 $L$ 倍。這立刻給了一個好的預條件（preconditioner）：用對角的 $C=D_s+\sigma^2/\tau_s^2$ 近似 $M$，改解 $C^{-1}MV=C^{-1}b$，特徵值就集中到 1 附近。沒有 CTF、投影方向均勻、不加正則化時，$C^{-1}=2|\xi|/n$，正是加權反投影用的斜坡權重。換句話說，加權反投影等於近似地求一次反矩陣，預條件 CG 是從它出發反覆修正到精確。

{{flow cg | 共軛梯度解正規方程式。影像只在一開始讀一次，之後每一輪都是一次卷積。}}

{{steps cg-steps | 共軛梯度逐次逼近最小平方解（投影方向均勻，沒有預條件）}}

{{fig cg | 左：殘差。右：和真值的誤差。投影方向均勻時，預條件讓收斂快一倍；角度只在 50° 圓錐內時，有一塊 Fourier 區域完全沒有資料，殘差停在千分之一附近。}}

投影方向均勻時，殘差降到 $10^{-4}$ 需要 {{v cg.u0}} 次迭代，加了預條件是 {{v cg.u1}} 次。右圖有個重要的現象：**殘差一直下降，和真值的誤差卻先降後升**。沒有預條件的曲線在第 4、5 次迭代最好，之後回升到最小平方解的水準。原因可以從上面的多項式看出來：特徵值大的低頻先收斂，那裡訊號強；特徵值小的高頻後收斂，那裡以雜訊為主。提早停止等於一種正則化，這叫半收斂（semi-convergence）。

投影方向沒有涵蓋整個球面時，這個現象更嚴重。預條件 CG 的誤差在第 {{v cg.cat}} 次最低，為 {{v cg.cmin:.2f}}，到第 40 次升到 {{v cg.cend:.2f}}。迭代在努力填補沒有資料的區域，填進去的是放大的雜訊。靠迭代次數控制雜訊很難重現，因為最佳次數隨 SNR、角度和預條件而變。把正則化明確寫進 $\Lambda$，再解到收斂，結果才只取決於模型。

{{run cg | 共軛梯度與預條件}}

### 唯一性與沒有資料的方向

$M$ 可不可逆，取決於有沒有非零的 $U$ 使 $AU=0$ 且 $\Lambda U=0$。理論上，物體的支撐有限，它的 Fourier 轉換是解析函數，只要知道一小塊區域就能決定全部，所以只要切片蓋到三維 Fourier 空間的一小塊體積，無雜訊的連續問題就有唯一解。投影方向要真的在變；只繞 $z$ 軸做平面內旋轉，切片永遠是同一個平面，就不算。這個結論在實務上用不到。解析延拓極不穩定，缺少資料的區域離已知的切片越遠，$A^*A$ 的特徵值下降得越快，指數般接近 0。前面 50° 圓錐的例子就是如此：方程有唯一解，可是解裡放大的雜訊比訊號還大。

所以判斷資料夠不夠，看的是 $A^*A$ 的特徵值相對於 $\sigma^2/\tau^2$ 的大小，不是問方程有沒有唯一解。特徵值遠大於 $\sigma^2/\tau^2$ 的方向由資料決定，遠小於的由先驗決定。式 [[eq:toeplitz]] 的 $\widehat K$ 近似地列出了這些特徵值，因此可以在重建之前，只用姿態和 CTF 就算出哪些方向不可靠。

## 稀疏與全變差 {#tv}

式 [[eq:wiener]] 的先驗對每個 Fourier 係數分開處理。另一類先驗直接描述實空間：密度圖大片是平的，變化集中在邊界。全變差（total variation，TV）[@rudin1992] 懲罰梯度的大小：

$$
\min_V\ \tfrac12\|y-AV\|^2+\mu\sum_r\|(\nabla V)(r)\|_2 .
$$ (eq:tv)

第二項不可微，不能直接用 CG。交替方向乘數法（alternating direction method of multipliers，ADMM）[@boyd2011admm] 引進 $p=\nabla V$，把難的部分拆開。

::: proof TV 重建的 ADMM 更新式
改寫成有限制的問題：最小化 $\tfrac12\|y-AV\|^2+\mu\sum_r\|p(r)\|$，限制 $p=\nabla V$。擴增 Lagrange 函數（用縮放後的乘數 $u$）是

$$
\tfrac12\|y-AV\|^2+\mu\sum_r\|p(r)\|+\frac\rho2\|\nabla V-p+u\|^2-\frac\rho2\|u\|^2 .
$$

**固定 $p,u$，更新 $V$。** 對 $V$ 是二次式，微分為 0：

$$
(A^*A+\rho\nabla\T\nabla)V=A^*y+\rho\nabla\T(p-u) .
$$

左邊仍是卷積，用 CG 解。

**固定 $V,u$，更新 $p$。** 每個體素分開。令 $q=\nabla V(r)+u(r)$，要最小化 $\mu\|p\|+\frac\rho2\|p-q\|^2$。固定 $\|p\|=s$ 時，$p$ 和 $q$ 同向最好，剩下 $\mu s+\frac\rho2(s-\|q\|)^2$，$s\ge0$。微分得 $s=\|q\|-\mu/\rho$，小於 0 時取 0：

$$
p(r)=\max\Big(1-\frac{\mu}{\rho\|q\|},\,0\Big)\,q .
$$

**更新乘數。** $u\leftarrow u+\nabla V-p$。
:::

第二步叫軟門檻：梯度小於 $\mu/\rho$ 的地方直接變成 0，原本只有微小起伏的區域就會變平。

{{fig tv | 60 張影像、SNR 為 1。Tikhonov 每個頻率用同一個參數，逐殼先驗用真的訊號功率，TV 用 ADMM 做 30 次外迴圈。Tikhonov 和 TV 的參數都用真值挑到最好，這裡比的是各種先驗的極限。}}

{{out tv}}

單一參數的 Tikhonov 最低誤差是 {{v tv.tik:.2f}}，逐殼先驗是 {{v tv.shell:.2f}}，TV 是 {{v tv.tv:.2f}}。TV 贏的原因是它知道外面的溶劑區是平的，逐殼先驗不知道。這也是它的弱點：測試分子是孤立的平滑小球，和 TV 的假設很合；真實密度圖有連續的側鏈細節，TV 會把弱的細節壓平、讓密度呈階梯狀。更麻煩的是輸出不再是資料的線性函數，雜訊的性質變得複雜，之後拿來算 FSC 要格外小心。主流軟體的最後重建因此仍用線性的 Wiener 形式，實空間的先驗多半只用在精修過程中的參考密度圖，見[[refinement]]。

{{run tv | 三種先驗的比較}}

## 對稱性 {#symmetry}

很多複合體有點群對稱。設 $G$ 是有 $g$ 個元素的旋轉群，$V(q r)=V(r)$ 對所有 $q\in G$ 成立。

::: proof 一張影像對應 $g$ 個角度
令 $R'=Rq\T$。由投影的定義，$R'\T=qR\T$，

$$
(P_{R'}V)(x,y)=\int V\big(qR\T(x,y,z)\T\big)dz=\int V\big(R\T(x,y,z)\T\big)dz=(P_RV)(x,y).
$$

所以同一張影像也是旋轉 $Rq\T$ 的投影，$q\in G$ 都成立。資料項可以寫成 $\frac1g\sum_{q}\|y_i-HP_{R_iq\T}V\|^2$，在對稱的 $V$ 上數值不變。它的正規方程式是

$$
\frac1g\sum_{q\in G}\sum_iP_{R_iq\T}^*H^2P_{R_iq\T}V=\frac1g\sum_{q\in G}\sum_iP_{R_iq\T}^*Hy_i .
$$

兩邊對 $G$ 都不變。解唯一時，它自己也滿足對稱。做法是先把左右兩邊各自對 $G$ 平均，再解方程。

這和「先做一般的重建，再把結果對 $G$ 平均」不同。用兩個互相對稱的係數來看：資料精度是 1 和 4，右邊是 1 和 0。先解再平均得到 $(1+0)/2=0.5$；先平均再解，則是 $(1+0)/(1+4)=0.2$，精度高的那一筆影響較大。只有兩邊精度相同時，兩種做法才一樣。
:::

好處來自未知數變少。$g$ 個互相對稱的 Fourier 位置現在共用同一個未知數，原本分散在這些位置的量測可以合併。它們大多來自不同的影像像素，雜訊獨立，所以精度約變成 $g$ 倍，雜訊變異數約為 $1/g$。資料本身沒有增加：同一個像素的 $g$ 個複本帶著完全相同的雜訊，在對稱軸上重合的位置就得不到這個好處。二十面體病毒有 60 個對稱操作，這就是早期結構以病毒為主的原因 [@crowther1971virus]。

{{fig symmetry | C4 對稱的假分子。左：150 張加 C4 和 600 張不加對稱的 FSC 幾乎重合。右邊兩張的分子在一個次單元上多掛了一個配體，硬加 C4 後配體變成四個淡影。}}

{{out symmetry}}

對稱加錯，損失也很明確。配體處的密度原本是 {{v symmetry.lt:.2f}}，不加對稱重建得到 {{v symmetry.l1:.2f}}，加了 C4 變成 {{v symmetry.l4:.2f}}，大約是四分之一，同時在另外三個位置出現假的密度。這時半圖 FSC 依然很高，因為兩半都做了同樣的錯事。所以實務上先用 C1 重建，確認對稱真的存在，再加上去；懷疑局部不對稱時，可以把每張影像展開成 $g$ 組角度，再用遮罩內的分類檢查，見[[heterogeneity_discrete]]。

{{run symmetry | 對稱的好處與代價}}

## 重建的變異數與共變異數 {#variance}

估計量 $\widehat V=M^{-1}A^*y$ 是 $y$ 的線性函數，誤差可以直接算。

::: proof 重建的偏差與共變異數
CTF 已經含在 $A$ 裡，$b=A^*y$，$M=A^*A+\Lambda$，$y=AV+\varepsilon$。

$$
\widehat V=M^{-1}A^*(AV+\varepsilon)=M^{-1}(M-\Lambda)V+M^{-1}A^*\varepsilon=V-M^{-1}\Lambda V+M^{-1}A^*\varepsilon .
$$

取期望，偏差是 $-M^{-1}\Lambda V$。隨機的部分是 $M^{-1}A^*\varepsilon$，$\Cov(\varepsilon)=\sigma^2I$，所以

$$
\Cov(\widehat V)=M^{-1}A^*(\sigma^2I)AM^{-1}=\sigma^2M^{-1}A^*AM^{-1} .
$$

若 $V$ 的先驗是 $N(0,\sigma^2\Lambda^{-1})$，後驗共變異數是另一個量，$\Cov(V\mid y)=\sigma^2M^{-1}$。兩者的差是 $\sigma^2M^{-1}-\sigma^2M^{-1}A^*AM^{-1}=\sigma^2M^{-1}\Lambda M^{-1}$，正好是把偏差平方對先驗取平均。
:::

$$
\Cov(\widehat V)=\sigma^2M^{-1}A^*AM^{-1},\qquad
\text{投影方向均勻、逐殼近似：}\ \ \Var\widehat V(\xi)\approx\frac{\sigma^2D_s}{(D_s+\lambda_s)^2} .
$$ (eq:cov)

{{fig variance | 用純雜訊重建 40 次。左：每一殼的雜訊功率，圓點和方塊是模擬，線是公式。中：實空間的變異數切面。右：角度偏向 $z$ 軸時，雜訊功率在 $k_x$–$k_z$ 平面的分布。}}

{{out variance}}

Tikhonov 解和公式吻合。最小平方解的模擬值比 $\sigma^2/D_s$ 高了一到四成。公式把一殼內的取樣密度當成常數，實際上，用 300 張投影方向隨機的影像重建時，各處的取樣密度有高有低，而 $\E[1/D]\ge1/\E[D]$（Jensen 不等式），密度低的地方把平均拉高。加了 $\lambda$ 之後，密度低的位置被收縮壓住，差異就消失了。

右邊兩張圖說明投影方向不均時的雜訊。投影方向集中在 $z$ 軸附近，切片都接近 $k_z=0$ 平面，$k_z$ 軸附近沒有資料。那裡的雜訊功率反而是最小的，不到 $k_x$ 方向的 1%。原因不是那裡估得準，而是正則化把沒有資料的地方設成 0。**變異數小不代表誤差小**，偏差 $-M^{-1}\Lambda V$ 不會出現在變異數圖上，也不會出現在兩張半圖的差異裡。

只看對角線還不夠。式 [[eq:cov]] 是 $L^3\times L^3$ 的矩陣，非對角項描述不同位置的誤差如何一起變動。投影方向均勻時它在 Fourier 空間近似對角，回到實空間，意思是雜訊是平穩的：變異數到處一樣（圖中間的切面沒有結構），相鄰體素相關，相關長度由 $D_s$ 決定。投影方向不均勻，或粒子本身有不同構形時，共變異數就不再這麼簡單。常見的估法有三種：半圖相減、對粒子做拔靴重抽再重建 [@penczek2006boot]，以及直接估計整個共變異數或它的主成分 [@tagare2015; @katsevich2015; @anden2018]。最後一種的目的是找構形變化，屬於[[heterogeneity_continuous]]的內容。

{{run variance | 變異數公式的檢查}}

## 計算量與記憶體 {#compute}

設影像 $n$ 張、邊長 $L$、內插帶寬 $w$、過取樣倍率 $\alpha$、CG 迭代 $m$ 次。

| 步驟 | 計算量 | 說明 |
|---|---|---|
| 所有影像做 FFT | $O(nL^2\log L)$ | 可逐批處理 |
| 放進三維格點 | $O(nL^2w^3)$ | 記憶體存取不連續，通常最慢 |
| 三維 FFT 與校正 | $O(\alpha^3L^3\log L)$ | 只做幾次 |
| Toeplitz CG | $O(m\,L^3\log L)$ | 每次對 $(2L)^3$ 做兩個 FFT |

張數多時，成本幾乎都在前兩步，和 $n$ 成正比，而且影像之間互相獨立。每張影像只貢獻兩個量：分子 $\sum H_iY_i$ 和分母 $\sum H_i^2$。所以可以把資料切給很多處理器，各自累加，最後相加。這兩個累加的陣列也是充分統計量：改變正則化參數不必重讀影像。

記憶體由三維陣列決定。$L=400$、兩倍過取樣是 $800^3$，利用共軛對稱只存一半，單精度複數約 2.1 GB，分母再加 1.0 GB；兩張半圖就是兩倍。$L=800$ 時是八倍。這也是精修多半先把影像縮小的原因：解析度還在 8 Å 時，用 1 Å 的像素只是浪費，縮到 3 Å 的像素能讓三維陣列小 27 倍。

比較精細的計算也不一定更慢。直接反演只掃過資料一次；CG 也只掃過一次（算 $b$ 和 $K$），後面的迭代都在 $(2L)^3$ 的格點上。投影方向均勻、SNR 低時，兩者的差別小於雜訊；投影方向分布很不均勻或影像張數很少時，CG 值得多花那幾十次 FFT。

## 模型沒寫進去的東西 {#extensions}

到這裡為止，模型是投影、CTF 加上白雜訊。實際資料有幾處要修改，但方程的形式不變，只改 $A$ 或權重。

**有色雜訊。** 實際的 $\sigma^2(k)$ 隨頻率變化，不同顯微照片也不一樣。把每張影像的資料項除以各自的 $\sigma_i^2(k)$，式 [[eq:wiener]] 變成

$$
\widehat V(\xi)=\frac{\sum_iH_iY_i/\sigma_i^2}{\sum_iH_i^2/\sigma_i^2+1/\tau^2} .
$$ (eq:weighted)

雜訊大的影像自動降低權重。這等於先白化再套用本章的結果，見[[likelihood]]。

**每張影像的品質不同。** 冰比較厚、曝光比較晚、位置沒對齊的影像，高頻訊號比較弱。常見做法是在 $H_i$ 裡多乘一個衰減因子 $s_ie^{-B_ik^2/4}$，$s_i$ 是對比尺度。它同時出現在分子和分母，所以是用模型決定的權重，不是任意的篩選。直接刪掉影像是它的極端情況，相當於令 $s_i=0$。

**姿態有誤差。** 角度若有標準差 $\delta$（弧度）的隨機誤差，半徑 $r$ 處的密度會左右晃動約 $r\delta$，平均起來像乘上一個隨頻率衰減的包絡。解析度 $d$ 要求晃動遠小於 $d$。半徑 75 Å 的粒子、誤差 1° 時，邊緣晃動約 1.3 Å，對 3 Å 的重建已經有影響。姿態誤差也不是與雜訊獨立的，因為姿態是從同一張影像估來的，這會造成另一種偏差，是[[refinement]]的主題。

**Ewald 球。** 式 [[eq:slice]] 說資料落在平面上，這是高能極限。電子波長 $\lambda$ 有限時，資料落在半徑 $1/\lambda$ 的球面上，離平面的距離約 $\lambda k^2/2$。物體厚度 $t$ 時，這個偏離大到 $1/(2t)$ 左右才會影響結果，也就是 $k^2\approx1/(\lambda t)$。300 kV 的 $\lambda=0.0197$ Å，$t=300$ Å 的病毒對應 $1/k\approx\sqrt{0.0197\times300}\approx2.4$ Å。所以只有大粒子做到高解析度時才需要修正。RELION 的 `relion_reconstruct` 有 `--ewald` 選項處理它。

**重建之後。** 式 [[eq:weighted]] 給的是收縮過的密度，高頻振幅偏低。看圖之前通常會用全域 B-factor 把振幅提回來，並依 FSC 加權 [@rosenthal2003]。這一步只改變各殼的權重，不增加資訊，也不影響 FSC，但很影響目視的印象。[[resolution]]與[[model_building]]會討論怎麼避免過度銳化。

## 用公開套件做同一件事 {#software}

以上的短程式是為了看清楚每一步。實際工作應該用維護良好的套件。這一節用兩個套件重做一次，並檢查結果和自寫的版本是否一致。

### ASPIRE 的 `MeanEstimator`

ASPIRE-Python 是以數學方法為主的公開套件。它的 `MeanEstimator` 解的正是式 [[eq:linear]]：用 NUFFT 算 Toeplitz 核，再做帶循環預條件的 CG。

{{code aspire_mean}}

{{out aspire_mean}}

兩個版本和真值的誤差是 {{v aspire_mean.e1:.3f}} 與 {{v aspire_mean.e2:.3f}}，彼此只差 {{v aspire_mean.d:.3f}}。剩下的差異來自角落頻率的處理：自寫版只用半徑 $L/2$ 內的頻率，ASPIRE 用整個方形。

對照時花最多時間的是慣例，不是演算法。這個例子裡就有四個：旋轉矩陣差一個轉置；投影的正規化差 $L$ 倍；正則化參數差 $nL^2$ 倍；CTF 的包絡參數 $B$ 用 nm² 為單位，而且指數裡沒有除以 4。最後一項沒換算時，高頻的 CTF 幾乎全是 0，重建看起來就像演算法壞掉。換套件時，先拿一張沒有雜訊的投影逐像素比對，可以省下很多時間。

### RELION 的 `relion_reconstruct`

RELION 的 `relion_reconstruct` 讀進含有姿態與 CTF 參數的 STAR 檔，直接做一次重建，不估計姿態。核心指令只有一行：

```text
relion_reconstruct --i particles.star --o rec.mrc --ctf --pad 2
```

下面把同一批模擬影像寫成 RELION 的格式，呼叫它，再和自寫的 CG 比較。

{{code relion_rec}}

{{fig relion_rec | 1,000 張 $32\times32$ 影像，隨機離焦、SNR 0.5。兩種重建和真值的 FSC，以及兩者之間的 FSC。}}

{{out relion_rec}}

低頻兩者幾乎相同，第 9 殼的 FSC 是 {{v relion_rec.f1:.2f}} 和 {{v relion_rec.f2:.2f}}。RELION 較高，但這不是反演比較準：它輸出前會把半徑 $L/2$ 以外的體素設為 0，等於多用了「角落沒有東西」這個資訊。自寫版做同樣的遮罩之後是 {{v relion_rec.f3:.2f}}，換成 CG 略高。這個例子也說明遮罩會改變 FSC，比較兩個程式時要先讓它們用同一個遮罩，[[resolution]]會仔細談。

還有一個慣例要注意。RELION 預期粒子是亮的、低頻的 CTF 是正的；本站的模型保留欠焦影像原本的負 CTF，粒子是暗的。所以寫檔前要把影像乘上 $-1$，否則重建會黑白相反，FSC 接近 $-1$。實際資料在 RELION 擷取粒子時勾選「反轉對比」，做的是同一件事。

Xmipp 也有 Fourier 空間的重建程式，CryoSPARC 有「homogeneous reconstruction only」這類工作。它們解的方程相同，差別在內插核、CTF 的處理與硬體最佳化。本頁沒有執行這兩個軟體。

::: key 這一章的重點
- 姿態已知時，重建是線性最小平方問題。伴隨 $A^*$ 把影像乘上 CTF、放回 Fourier 空間的切片位置；正規方程式再除掉重複的取樣。
- 投影方向均勻的取樣密度是 $n/(2|\xi|)$。只做反投影會模糊，除以密度就是加權反投影，解到底就是 CG。
- 內插誤差由核的 Fourier 轉換決定，過取樣加實空間校正可以把它壓到雜訊以下。
- CTF 聯合反演的每個頻率是 $\sum hY/(\sum h^2+\sigma^2/\tau^2)$。$\tau^2$ 可以從兩張半圖的 FSC 估計，接近最佳值，前提是兩半的雜訊獨立。
- $A^*WA$ 是卷積，核算好之後，每次迭代的成本和影像張數無關。殘差變小不代表誤差變小。
- 變異數只反映資料的雜訊。沒有資料的方向由正則化填成 0，看起來很乾淨，誤差卻最大。
:::

這一章把姿態當成已知。[[orientation]]處理相反的情況：只有影像，沒有密度圖，也不知道任何一張的方向。
