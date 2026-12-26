---
title: 解析度與驗證：FSC 量到什麼、門檻在問什麼
short: 解析度與驗證
subtitle: 沒有真值的時候，只能拿兩份獨立的結果互相比較。這一章推導這個比較能告訴我們什麼、誤差多大，以及哪些錯誤它看不見。
formula: $\mathrm{FSC}=\dfrac{\mathrm{SSNR}}{1+\mathrm{SSNR}}$
card: FSC 與訊雜比的關係、0.143 與半位元門檻、信賴區間、資料洩漏、遮罩校正、局部與方向解析度、FDR 控制。
---
[[refinement]]結束時，手上有一張三維密度圖。接下來的問題是：圖上的細節有多少是真的？

一般的統計問題可以拿估計值和真值比，或拿預測和新資料比。這裡沒有真值，也很少有第二批資料。通用的做法是把粒子隨機分成兩半，各自走完整條流程，得到兩張半圖（half-map），再看它們在每個空間頻率上像不像。這條曲線叫 Fourier 殼層相關（Fourier shell correlation，FSC）。

本章先把 FSC 寫成訊雜比的函數，再依序處理四個實際的問題：門檻該放哪裡、曲線本身有多少誤差、兩半不獨立時會怎樣、套上遮罩（mask）之後又會怎樣。最後談局部解析度、方向解析度，以及用假設檢定取代固定門檻的方法。

## FSC 與訊雜比 {#fsc}

把兩張半圖做三維 Fourier 轉換，得到係數 $A(k)$ 與 $B(k)$。取半徑約為 $s$ 的所有係數，稱為一個殼層（shell），記作 $\mathcal S_s$。定義

$$
\mathrm{FSC}(s)=\frac{\sum_{k\in\mathcal S_s}A(k)\,\overline{B(k)}}{\sqrt{\sum_{k\in\mathcal S_s}\lvert A(k)\rvert^2\ \sum_{k\in\mathcal S_s}\lvert B(k)\rvert^2}} .
$$ (eq:fsc)

密度是實數，所以 $A(-k)=\overline{A(k)}$。每個 $k$ 和 $-k$ 的貢獻互為共軛，加起來沒有虛部，FSC 是實數，落在 $-1$ 和 $1$ 之間。它就是一般的相關係數，只是樣本換成同一個殼層裡的 Fourier 係數。二維影像用同樣的式子，殼層換成圓環，稱為 FRC（Fourier ring correlation）。

下面的動畫從內往外逐殼計算。中間那格把同一個係數在兩張半圖裡的值畫成一個點。點雲越貼近對角線，相關越高。

{{steps shell-steps | 逐殼計算 FSC：$48^3$ 的合成密度圖，兩張半圖帶獨立雜訊}}

### 期望值

假設兩張半圖是同一個訊號加上各自的雜訊：

$$
A(k)=S(k)+N_1(k),\qquad B(k)=S(k)+N_2(k).
$$ (eq:halfmodel)

用到的條件有四個：兩邊的 $S$ 相同；雜訊平均為零；$N_1$、$N_2$ 彼此不相關，也和 $S$ 不相關；兩邊的雜訊功率相同。記殼層內的平均訊號功率為 $P_S$，單張半圖的雜訊功率為 $P_N$，係數個數為 $n$。

::: proof 半圖 FSC 的母體值
分子展開成四項：

$$
\sum_kA\overline B=\sum_k\lvert S\rvert^2+\sum_kS\overline{N_2}+\sum_kN_1\overline S+\sum_kN_1\overline{N_2}.
$$

取期望值。後三項各含一個平均為零、且與另一個因子不相關的雜訊，所以

$$
\E\sum_kA\overline B=nP_S .
$$

分母的兩個和有相同的期望值：

$$
\begin{aligned}
\E\sum_k\lvert A\rvert^2&=\sum_k\lvert S\rvert^2+2\operatorname{Re}\sum_kS\,\E\overline{N_1}+\sum_k\E\lvert N_1\rvert^2\\
&=nP_S+0+nP_N .
\end{aligned}
$$

係數夠多時，分子與分母除以 $n$ 之後各自集中到期望值，比值趨近

$$
\rho(s)=\frac{P_S}{P_S+P_N}.
$$

交叉項的**期望值**是零，但單次資料裡它們不是零。除以 $n$ 之後，訊號乘雜訊的項大小約為 $\sqrt{P_SP_N/n}$，兩份雜訊相乘的項約為 $P_N/\sqrt n$，低 SNR 時以後者為主。這些項決定 FSC 的波動，[[#sampling]]會算它。
:::

令半圖的頻譜訊雜比（spectral signal-to-noise ratio，SSNR）為 $\mathrm{SSNR}_{\rm half}=P_S/P_N$，則

$$
\rho=\frac{\mathrm{SSNR}_{\rm half}}{1+\mathrm{SSNR}_{\rm half}},\qquad
\mathrm{SSNR}_{\rm half}=\frac{\rho}{1-\rho}.
$$ (eq:ssnr)

FSC 因此可以讀成「觀測功率中，訊號占多少比例」。這個關係在文獻中有完整的整理 [@penczek2010resolution]。

### 從半圖換到全圖

最後要解讀的是用全部粒子算出的全圖，不是半圖。全圖的品質不能直接量，但可以從半圖推過去。

::: proof 全圖的訊雜比，以及它和真值的相關
把兩張半圖平均，

$$
F=\tfrac12(A+B)=S+\tfrac12(N_1+N_2).
$$

雜訊不相關，功率相加後乘上 $\frac14$：

$$
\E\big\lvert\tfrac12(N_1+N_2)\big\rvert^2=\tfrac14(P_N+P_N)=\tfrac12P_N .
$$

所以全圖的訊雜比是半圖的兩倍：

$$
\mathrm{SSNR}_{\rm full}=\frac{P_S}{P_N/2}=\frac{2\rho}{1-\rho}.
$$

再算全圖 $F$ 和真訊號 $S$ 的相關。分子的期望值是 $nP_S$，分母是 $\sqrt{n(P_S+P_N/2)\cdot nP_S}$，

$$
\begin{aligned}
C_{\rm ref}&=\frac{P_S}{\sqrt{(P_S+P_N/2)P_S}}
=\sqrt{\frac{P_S}{P_S+P_N/2}}\\
&=\sqrt{\frac{\mathrm{SSNR}_{\rm full}}{1+\mathrm{SSNR}_{\rm full}}} .
\end{aligned}
$$

代入 $\mathrm{SSNR}_{\rm full}=2\rho/(1-\rho)$，$1+\mathrm{SSNR}_{\rm full}=(1+\rho)/(1-\rho)$，得

$$
C_{\rm ref}=\sqrt{\frac{2\rho}{1+\rho}} .
$$
:::

$$
\mathrm{SSNR}_{\rm full}=\frac{2\rho}{1-\rho},\qquad C_{\rm ref}=\sqrt{\frac{2\rho}{1+\rho}} .
$$ (eq:cref)

$C_{\rm ref}$ 是 [-@rosenthal2003] 提出的量。它把看得到的東西（兩張半圖的相關）換成想知道的東西（全圖和真值的相關）。

用合成資料可以直接檢查，因為真值是已知的。下面的程式放一個 $64^3$ 的假分子，加上獨立雜訊做成兩張半圖。

{{code fsc_basic}}

{{fig fsc_basic | 左：半圖 FSC 與由已知功率算出的理論值。右：全圖對真值的相關（需要真值），以及由半圖換算的 $C_{\rm ref}$（不需要真值）。虛線在高頻亂跳，是因為 FSC 接近零時開根號放大了波動。}}

{{out fsc_basic}}

$C_{\rm ref}=0.5$ 的交點在 {{v fsc_basic.ctrue:.2f}} Å，半圖 FSC 的 0.143 交點在 {{v fsc_basic.mine:.2f}} Å，兩者吻合。

同一組半圖也交給 ASPIRE（{{v fsc_basic.ver}} 版）的 `FourierShellCorrelation` 計算。逐殼的數字最多差 {{v fsc_basic.maxd:.3f}}，原因在殼層怎麼切：邊長是偶數時，這個版本的 ASPIRE 把半徑的原點放在離零頻率半個格點的位置，每一殼收進的係數因此略有不同。把密度圖裁成奇數邊長，兩者的差只剩 {{v fsc_basic.odd:.0e}}。另外，ASPIRE 回報的解析度是第一個低於門檻的格點，沒有內插，所以得到 {{v fsc_basic.asp:.2f}} Å。

EMAN2 的 `e2proc3d.py --calcfsc` 用四捨五入的整數半徑分殼，和自寫版本逐殼只差 {{v fsc_basic.eman:.0e}}，是單精度存檔的捨入誤差。

這種差異很常見。殼層寬度、是否內插、交點取第一次還是最後一次，都會讓「解析度」改變一兩個殼層。方框邊長 $L$、像素大小 $a$ 時，第 $j$ 殼對應 $La/j$ Å，相鄰兩殼差約 $d^2/(La)$。在 3 Å、方框 300 Å 的情況下，差一殼就是 0.03 Å。報告 3.02 Å 和 3.05 Å 的差別沒有意義。

### 整條曲線比單一數字有用

解析度只是曲線上的一個點。整條曲線還可以直接當成濾波器。想從全圖 $F=S+N$ 估計 $S$，在每一殼乘上一個係數 $w$，使平方誤差最小：

$$
\min_w\ \E\lvert wF-S\rvert^2=\min_w\ \Big\{(1-w)^2P_S+w^2\tfrac{P_N}2\Big\}.
$$

對 $w$ 微分，$-2(1-w)P_S+wP_N=0$，解得

$$
w^*=\frac{P_S}{P_S+P_N/2}=\frac{\mathrm{SSNR}_{\rm full}}{1+\mathrm{SSNR}_{\rm full}}=\frac{2\rho}{1+\rho}=C_{\rm ref}^2 .
$$

這就是 Wiener 濾波。它在訊號強的殼層接近 1，在雜訊為主的殼層平滑地降到 0，不需要在某個「解析度」一刀切斷。這是合併兩半之後的權重。[[refinement]]途中兩半各自更新，每張半圖的雜訊功率是全圖的兩倍，同樣的推導給出 $\mathrm{SSNR}_{\rm half}/(1+\mathrm{SSNR}_{\rm half})=\rho$，所以那裡乘的是 FSC 本身。[[model_building]]的銳化則用 $C_{\rm ref}$ 當權重。兩張圖的 0.143 交點相同，中頻的曲線仍可能差很多，中頻較高的那一張通常比較好解讀。

FSC 能這樣用，是因為它在每一殼各自正規化。這也是它的限制：它不包含振幅隨頻率衰減的資訊，所以光看 FSC 不知道這張圖需要多少銳化。

## 門檻各自在問什麼 {#thresholds}

FSC 是一條曲線，要報告單一數字就得選一個門檻，把曲線穿過門檻的頻率倒數稱為解析度。常見的門檻有好幾個，它們回答不同的問題。

{{concept fscruler | 同一條直線上的四個數值是等價的。半位元與 3σ 門檻會隨殼內的係數個數改變，畫不進這把尺。}}

### 0.143：全圖和真值的相關是 0.5

在式 [[eq:cref]] 令 $C_{\rm ref}=\frac12$：

$$
\frac{2\rho}{1+\rho}=\frac14\ \Rightarrow\ 8\rho=1+\rho\ \Rightarrow\ \rho=\frac17\approx0.143 .
$$

為什麼選 $C_{\rm ref}=0.5$？[-@rosenthal2003] 給了兩個理由。第一個是和晶體學對照。把相關寫成振幅與相位差，

$$
C_{\rm ref}=\frac{\sum\lvert F\rvert\lvert S\rvert\cos\Delta\varphi}{\sqrt{\sum\lvert F\rvert^2\sum\lvert S\rvert^2}},
$$

振幅成比例時，它就是以振幅平方加權的平均 $\cos\Delta\varphi$，相當於晶體學的優值（figure of merit）。優值 0.5 的電子密度圖通常已經可以解讀。文獻常把它說成「相位誤差 60°」，因為 $\cos60°=0.5$；嚴格說，平均餘弦是 0.5，不表示平均角度是 60°。第二個理由是，在振幅正確的假設下，殼層和真值的相關至少有 0.5 時，把它加進密度圖一定能提高整張圖與真值的相關。

::: proof 相關至少 0.5 的殼層一定有幫助
設目前納入的係數有 $X=\sum\operatorname{Re}(F\overline S)$、$Y=\sum\lvert F\rvert^2$，整張圖與真值的相關是 $X/\sqrt{YZ}$，$Z=\sum\lvert S\rvert^2$ 對所有頻率加總，是固定的。沿用原文的假設，振幅沒有誤差，$\lvert F\rvert=\lvert S\rvert$，所以 $X\le Y$。

加入一個新殼層，功率為 $y$，與真值的相關為 $c$，則分子增加 $cy$，分母的 $Y$ 增加 $y$。相關提高的條件是

$$
\frac{X+cy}{\sqrt{Y+y}}>\frac X{\sqrt Y}
\iff X+cy>X\sqrt{1+\frac yY}.
$$

由 $\sqrt{1+t}<1+t/2$（$t>0$），只要

$$
X+cy\ge X+\frac{Xy}{2Y}\iff c\ge\frac X{2Y}
$$

就成立。$X/Y\le1$，所以 $c\ge\frac12$ 是充分條件。它不是必要條件：目前的圖越差（$X/Y$ 越小），越弱的殼層也能帶來改善。
:::

所以 0.143 是對**全圖品質**的要求，只是換算成半圖的尺度來讀。它成立的前提就是式 [[eq:halfmodel]] 的四個條件。兩半若共用參考做精修，0.143 沒有任何意義。

### 0.5：用在什麼地方

半圖 FSC 等於 0.5 時，$\mathrm{SSNR}_{\rm half}=1$，$\mathrm{SSNR}_{\rm full}=2$。早期常用這個門檻，對獨立的半圖來說偏嚴。

0.5 現在主要用在另一種曲線：全圖對原子模型的 FSC。模型沒有雜訊，若它又完整而正確，這條曲線量的就是 $C_{\rm ref}$（模型不完整時會更低，見[[#mapmodel]]），對應的門檻本來就是 0.5。看到 0.5 時要先確認縱軸是哪兩張圖的相關。

### 半位元：每個係數累積了多少資訊

[-@vanheel2005] 換一個問法：平均每個 Fourier 係數，已經收集到多少位元的資訊？高斯通道的容量是 $\log_2(1+\mathrm{SNR})$，要求半個位元，就是要求全圖的 SNR 達到 $\sqrt2-1\approx0.414$。

::: proof 半位元門檻曲線
令 $q$ 為半圖的訊雜比。要求全圖有 $b$ 位元，即 $\log_2(1+2q)=b$，

$$
q=\tfrac12(2^b-1),\qquad b=\tfrac12:\ q=0.2071 .
$$

若殼層內係數無限多，門檻就是 $q/(1+q)$。係數有限時，展開式的交叉項不為零。以 $\sqrt{P_S}$、$\sqrt{P_N}$ 為振幅，把每個交叉項取成它的典型大小，也就是乘積除以 $\sqrt n$：

$$
\text{分子}:\ P_S+\frac{2\sqrt{P_SP_N}}{\sqrt n}+\frac{P_N}{\sqrt n},\qquad
\text{分母}:\ P_S+P_N+\frac{2\sqrt{P_SP_N}}{\sqrt n}.
$$

分母只有訊號與雜訊的交叉項，因為分母是 $\lvert S+N\rvert^2$，沒有兩份雜訊相乘。上下同除以 $P_N$，

$$
T_b(n)=\frac{q+(2\sqrt q+1)/\sqrt n}{q+1+2\sqrt q/\sqrt n}.
$$

$b=\frac12$ 時 $2\sqrt q=0.9102$，得到

$$
T_{1/2}(n)=\frac{0.2071+1.9102/\sqrt n}{1.2071+0.9102/\sqrt n}.
$$

$n\to\infty$ 時趨近 $0.2071/1.2071=0.1716$。
:::

這條門檻會隨殼層大小改變：低頻殼層只有幾十個係數，波動大，門檻就高一點。從資訊量看，0.143 對應 $\log_2(1+\frac13)={{v thresholds.bit143:.3f}}$ 位元，和半位元相去不遠。兩個陣營爭論多年 [@vanheel2017]，在係數很多的殼層，實際差別通常只有一兩個格點。真正的分歧在於 $n$ 小的時候要不要把波動算進門檻，例如小分子、局部解析度與高對稱的結構。

算 $n$ 時還要考慮對稱與方框。以 $D_7$ 對稱的分子為例，有 14 個不對稱單元，第 20 殼的 5,027 個係數只相當於約 359 個獨立係數，半位元門檻從 0.192 升到約 0.245。方框也有影響：分子直徑是方框邊長的一半時，方框裡有很多空白，相鄰的 Fourier 係數高度相關，獨立係數的個數大約只由分子所占的體積決定。同一個分子改用邊長為原來兩倍的方框，殼層變密、每殼的係數變多，但資訊沒有增加。直接用格點數代入，會得到太寬鬆的門檻。

### 3σ：和純雜訊有沒有差別

如果兩張半圖完全沒有共同訊號，FSC 的標準差約為 $1/\sqrt n$（下一節推導）。$3/\sqrt n$ 是「超過純雜訊會出現的範圍」。它問的是有沒有訊號，不是訊號夠不夠用。係數很多時，極弱的訊號就能顯著，所以 3σ 給的數字最樂觀。

{{fig thresholds | 門檻隨殼層半徑的變化，假設立方箱、沒有對稱、沒有遮罩。}}

{{out thresholds}}

| 門檻 | 問題 | 適用的曲線 |
|---|---|---|
| $1/7$ | 全圖和真值的相關有沒有 0.5 | 獨立半圖 |
| 0.5 | 圖和模型的相關有沒有 0.5 | 全圖對模型 |
| 半位元 | 每個係數有沒有半位元資訊 | 獨立半圖，$n$ 要算對 |
| $3/\sqrt n$ | 訊號是否存在 | 獨立半圖，$n$ 要算對 |

{{run thresholds | 門檻曲線}}

## FSC 本身有多少誤差 {#sampling}

FSC 是由有限個係數算出的樣本相關，換一批資料就會變。先問：一個殼層裡有幾個獨立的樣本？

半徑為 $j$ 的殼層約有 $n=4\pi j^2$ 個係數，但 $k$ 與 $-k$ 是同一份資訊，獨立的複數係數只有 $n/2$ 個。每個複數係數有實部與虛部，各算一對實數觀測。所以獨立的實數對有 $2\times n/2=n$ 個。兩個因子剛好抵消，但寫程式時很容易漏掉其中一個，使算出的標準差與正確值相差 $\sqrt2$ 倍。

::: proof 沒有共同訊號時的變異數
設 $A,B$ 獨立，殼層內的係數是變異數為 $\sigma^2$ 的圓對稱複常態。把獨立的一半寫成實部與虛部 $a_l,b_l\sim N(0,\sigma^2/2)$，$l=1,\dots,n$。分子是

$$
\sum_{k\in\mathcal S}A\overline B=2\sum_{k\in\mathcal S^+}\operatorname{Re}(A\overline B)=2\sum_{l=1}^na_lb_l .
$$

每一項的平均為 0，變異數為 $\E a_l^2\,\E b_l^2=\sigma^4/4$，所以

$$
\Var\Big(2\sum_la_lb_l\Big)=4n\cdot\frac{\sigma^4}4=n\sigma^4 .
$$

分母集中在 $n\sigma^2$。相除之後

$$
\Var(\mathrm{FSC})\approx\frac{n\sigma^4}{n^2\sigma^4}=\frac1n .
$$
:::

### 信賴區間

把一殼的係數當成 $n$ 對聯合常態的樣本，相關係數 $r$ 的變異數約為 $(1-\rho^2)^2/n$，隨未知的 $\rho$ 改變，而且分布偏斜。Fisher 的 $z$ 轉換可以同時處理這兩件事。

::: proof 為什麼用 arctanh
找一個函數 $g$，使 $g(r)$ 的變異數不隨 $\rho$ 改變。一階展開 $g(r)\approx g(\rho)+g'(\rho)(r-\rho)$，

$$
\Var g(r)\approx g'(\rho)^2\,\frac{(1-\rho^2)^2}{n}.
$$

要它等於 $1/n$，需要

$$
g'(\rho)=\frac1{1-\rho^2}
\ \Rightarrow\ g(\rho)=\int\frac{d\rho}{1-\rho^2}=\frac12\log\frac{1+\rho}{1-\rho}=\operatorname{arctanh}\rho .
$$

對一般的樣本相關係數，更精確的展開會把 $1/n$ 修正為 $1/(n-3)$，文獻沿用到 FSC。$n$ 有幾百以上時，這個差別可以忽略。
:::

$$
\operatorname{arctanh}(\mathrm{FSC})\ \dot\sim\ N\Big(\operatorname{arctanh}\rho,\ \frac1{n-3}\Big),
$$ (eq:fisher)

所以 95% 信賴區間是 $\tanh\big(\operatorname{arctanh}(\mathrm{FSC})\pm1.96/\sqrt{n-3}\big)$ [@penczek2010resolution]。

這個變異數把訊號也當成隨機的。若把真結構看成固定，只有雜訊在變，一階展開得到的是 $(1-\rho)^2(1+2\rho-\rho^2)/n$，和上面相比是 $(1+2\rho-\rho^2)/(1+\rho)^2$ 倍。$\rho=1/7$ 時是 0.97，$\rho=0.8$ 時是 0.60。所以在門檻附近兩者幾乎相同，在低頻則是 Fisher 區間偏寬。

有點群對稱時，對稱相關的係數不是獨立樣本，$n$ 要除以對稱操作的個數。

算一個具體的例子。第 12 殼有 {{v sampling.n12}} 個係數，沒有遮罩、沒有對稱時，$1/\sqrt n={{v sampling.th12:.3f}}$。若量到 FSC 為 0.143，$\operatorname{arctanh}0.143=0.144$，區間是 $0.144\pm0.046$，轉回來約為 $[0.10,\ 0.19]$。這個殼層的母體值是否真的超過 $1/7$，單憑一次資料無法決定。

解析度的誤差也可以從這裡推出來，因為 FSC 的抽樣誤差會讓曲線與門檻的交點移動。設曲線在交點附近每過一個殼層下降 $\beta$，FSC 的標準誤為 $\sigma_F$，把這一段曲線當成直線，交點位置的標準誤就是 $\sigma_F/\beta$ 個殼層。曲線下降得快，交點就很準；曲線在門檻附近很平緩時，$\beta$ 很小，交點可以差好幾個殼層。這時報告一個區間，比只給一個數字更能反映估計的不確定性。

抽樣誤差只是其中一種誤差。隨機分半本身也有任意性：同一批粒子換一種分法，兩張半圖就不同。重複分半幾次，看交點散開多少，可以把這一項量出來。只是每次都重跑精修的話成本很高，常見的折衷做法是固定角度，只重新計算密度圖。這樣會低估變異，因為沒有把重新估計角度時的誤差算進去。

### 遮罩讓有效樣本變少

套上遮罩後，Fourier 係數之間會產生相關，$n$ 個係數不再抵得上 $n$ 個獨立樣本。

::: proof 遮罩之後的有效係數個數
設 $a(r),b(r)$ 是獨立的白雜訊，變異數為 $\sigma^2$，遮罩為 $m(r)$。$A=\F(ma)$ 的共變異數是

$$
\begin{aligned}
\E[A(k)\overline{A(k')}]&=\sum_{r,r'}m(r)m(r')\E[a(r)a(r')]e^{-2\pi i(k\cdot r-k'\cdot r')}\\
&=\sigma^2\sum_rm(r)^2e^{-2\pi i(k-k')\cdot r}=\sigma^2M(k-k'),
\end{aligned}
$$

其中 $M=\F(m^2)$。$B$ 相同。殼層的交叉和 $T=\sum_{k}A\overline B$ 是實數，平均為 0。用 $A$ 與 $B$ 獨立，

$$
\begin{aligned}
\Var(T)=\E[T\overline T]
&=\sum_{k,k'\in\mathcal S}\E[A(k)\overline{A(k')}]\ \E[\overline{B(k)}B(k')]\\
&=\sigma^4\sum_{k,k'\in\mathcal S}\lvert M(k-k')\rvert^2 .
\end{aligned}
$$

分母集中在 $n\sigma^2M(0)$，因此

$$
\Var(\mathrm{FSC})\approx\frac{\sum_{k,k'\in\mathcal S}\lvert M(k-k')\rvert^2}{n^2M(0)^2}\equiv\frac1{n_{\rm eff}},\qquad
\frac{n_{\rm eff}}n=\frac{n\,M(0)^2}{\sum_{k,k'\in\mathcal S}\lvert M(k-k')\rvert^2}.
$$

沒有遮罩時 $M(k)=0$（$k\ne0$），分母只剩 $nM(0)^2$，比值為 1。
:::

雙重加總不必真的做。殼層指標函數的自相關告訴我們每個頻率差 $k-k'$ 在殼內出現幾次，用兩次 FFT 就能算完。

{{code sampling}}

若把加總放寬到整個 Fourier 空間，由 Parseval 等式會得到更簡單的下界 $n_{\rm eff}/n\ge(\sum m^2)^2/(L^3\sum m^4)$。對硬邊遮罩，右邊就是遮罩占方框的體積比例。

{{fig sampling | 左：400 次重複中，第 6 殼的 $\operatorname{arctanh}(\mathrm{FSC})$，曲線是式 [[eq:fisher]]。中：一次資料的信賴區間。右：純雜訊半圖套上遮罩後 FSC 的標準差，點是模擬，線是上面的公式。}}

{{out sampling}}

區間的平均涵蓋率是 {{v sampling.cov:.3f}}，接近名目的 0.95。遮罩的影響很明顯：半徑 6 的球只剩 {{v sampling.nf6:.1%}} 的有效係數，和模擬反推的 {{v sampling.em6:.1%}} 相符。單純用體積比會得到 {{v sampling.cr6:.1%}}，太悲觀，因為相關有一部分落在別的殼層。

注意遮罩之後，純雜訊 FSC 的**平均值**仍是零（半徑 6 時為 {{v sampling.m6:+.4f}}）。固定的遮罩套在獨立雜訊上，不會憑空製造相關，只會讓波動變大。遮罩真正抬高 FSC 的機制在[[#mask]]，那需要兩張半圖有共同的訊號。

## 兩半必須獨立 {#leakage}

式 [[eq:halfmodel]] 裡最容易被破壞的條件，是 $N_1$ 與 $N_2$ 不相關。只要兩半共用了某些由資料決定的東西，雜訊就會帶有共同成分。

::: proof 雜訊相關時，FSC 的下限
設兩半的雜訊有相關 $c$，即 $\E[N_1\overline{N_2}]=cP_N$。重做[[#fsc]]的計算，分子多出一項：

$$
\rho_{\rm obs}=\frac{P_S+cP_N}{P_S+P_N}=\rho+c\,(1-\rho).
$$

高頻沒有訊號時 $P_S=0$，$\rho_{\rm obs}=c$。曲線不會降到零，而是停在 $c$。
:::

$$
\rho_{\rm obs}=\rho+c(1-\rho).
$$ (eq:leak)

若高頻各殼的 $c$ 都大於 $1/7$，FSC 的母體值就不會低於 0.143。單次的曲線可能因為波動碰到門檻，但報告的解析度往往一路衝到 Nyquist 附近。以下三種情況各有自己的 $c$。

**共用參考。** 把純雜訊影像對齊到同一張參考圖，每張影像都選了「最像參考」的位移，平均之後參考的樣子就長出來。這是著名的「雜訊中的愛因斯坦」[@henderson2013]。兩半都對齊到同一張參考，長出來的是同一個東西，FSC 自然很高。

{{flow leakage | 同樣的影像，差別只在兩半有沒有共用參考。}}

{{fig leakage_img | 輸入全是純雜訊，每一半 1,500 張。每張平移到和參考最相關的位置再平均，兩半都浮現參考的影像。}}

**重複粒子。** 同一顆粒子被挑到兩次，一次進第一半，一次進第二半。若兩半各有 $n_p$ 顆粒子，其中 $f n_p$ 顆相同，雜訊平均的共變異數是 $f n_p\sigma^2/n_p^2$，變異數是 $\sigma^2/n_p$，所以 $c=f$。

**每張影像都有同一個圖樣。** 例如沒校正乾淨的偵測器增益。設圖樣功率為 $\tau^2$，平均 $n_p$ 張之後雜訊降到 $\sigma^2/n_p$，圖樣卻不會減弱，

$$
c=\frac{\tau^2}{\sigma^2/n_p+\tau^2}=\frac{n_p\tau^2}{\sigma^2+n_p\tau^2}\ \longrightarrow\ 1 .
$$

{{fig leakage | 左：純雜訊影像對齊之後的 FRC。中：每張影像都帶有功率為雜訊 0.2% 的固定圖樣，影像越多，FRC 越高。右：兩半重複 20% 的粒子，高頻不歸零，停在 0.25 左右；理論值是 0.2，其餘來自對齊造成的少量正相關。}}

{{out leakage}}

共用參考時，純雜訊的平均 FRC 是 {{v leakage.a:.2f}}。兩半各自從不同的隨機圖開始、各做三輪，降到 {{v leakage.b:.2f}}。它沒有完全等於零，因為比較之前得先把兩張平均圖對齊，而從上千個位移中挑最像的一個，本身就會帶來一點正相關。固定圖樣的例子最值得留意：功率只有雜訊的 0.2%，每半 1,500 張時 FRC 已到 {{v leakage.p1500:.2f}}。

{{run leakage | 三種資料洩漏的模擬}}

### gold standard 做了什麼

[-@scheres2012gold] 提出的做法，是從精修的第一輪就把資料分成兩半，兩半各有自己的參考圖，從頭到尾不交換高頻資訊。每一輪用兩張參考圖的 FSC 估計 SSNR，再決定下一輪的 Wiener 濾波，見[[refinement]]。這個流程通稱 gold-standard FSC。

傳統做法是全部粒子對同一張參考圖精修，最後才隨機分半算 FSC。每一輪的參考圖都含有上一輪留下的雜訊，粒子又往那些雜訊對齊，形成正回饋。[-@scheres2012gold] 用三組資料比較，兩種做法得到的密度圖與晶體結構的吻合程度相近，有些資料則是獨立精修的結果更好，但傳統做法報告的解析度偏高。

實務上，兩半會共用一些東西。可以共用與不可以共用的界線是頻率：

| 共用的東西 | 是否安全 |
|---|---|
| 低通濾波過的初始模型（例如 40 Å） | 只影響低頻，通常可以 |
| 兩半在低頻段互相對齊，避免漂移 | 可以，頻率要低於兩半已經一致的範圍 |
| 由全圖高頻細節做出的遮罩 | 有風險，需要[[#mask]]的校正 |
| 由另一半的高頻資訊決定的角度 | 不可以 |
| 對稱展開後，同一顆粒子的副本分在兩半 | 不可以，副本要留在同一半 |
| 同一顆粒子重複挑選 | 不可以，先依座標去除重複的粒子 |

### 共同的偏差看不見

式 [[eq:halfmodel]] 的 $S$ 只被要求「兩半相同」，沒有要求它是真的結構。若兩半有相同的系統誤差 $b$，

$$
A=S+b+N_1,\qquad B=S+b+N_2,
$$

FSC 量到的是 $S+b$ 的訊雜比。用錯對稱性、兩半都從同一個錯的初始模型出發、混入同一類壞粒子，都屬於這種情況。[-@sorzano2022] 因此主張 gold standard 對排除偏差既不充分，也不必要。FSC 高代表結果可以重現，不代表結果正確。要抓偏差，得換初始模型、換方法，或拿外部證據來比。

## 遮罩與相位隨機化 {#mask}

方框裡大部分體積是溶劑，只有雜訊。套上包住分子的遮罩，雜訊功率乘上約 $\overline{m^2}$（遮罩平方的平均），訊號幾乎不變，

$$
\mathrm{SSNR}_{\rm masked}\approx\frac{P_S}{\overline{m^2}\,P_N}.
$$ (eq:masked)

這是真的改善，因為我們關心的本來就是分子所在的區域。但遮罩還有第二個效果。

### 頻率會混在一起

實空間相乘等於 Fourier 空間卷積：

$$
\F(m\,V)(k)=\frac1{L^3}\sum_{k'}\widehat m(k-k')\,\widehat V(k').
$$

高頻殼層的係數會混進一部分低頻係數。低頻訊號強，而且兩張半圖幾乎相同，所以高頻殼層就有了共同成分。混進多少要看 $\widehat m$ 有多寬：硬邊或形狀曲折的遮罩，$\widehat m$ 的尾巴很長，影響也大。

### 用隨機相位量出混進多少

[-@chen2013] 的想法是做一個對照組：把超過某個頻率 $k_r$ 的相位全部換成隨機值，振幅不動。這樣高頻就確定沒有共同訊號。再套上同一個遮罩算 FSC，此時高頻剩下的相關全部來自混頻。記原本的為 $\mathrm{FSC}_t$，隨機化之後的為 $\mathrm{FSC}_n$。

::: proof 校正公式
把遮罩後某個高頻殼層的功率拆成三份：真正的高頻訊號 $P_S$、混頻造成的共同成分 $P_O$、各半獨立的雜訊 $P_R$。令總功率 $W=P_S+P_O+P_R$。隨機化只換相位，不改變功率：$P_S$ 還在，只是兩半的相位各自隨機，變成不相關的成分。假設混頻的量 $P_O$ 也不變，原始資料與對照組就是

$$
\mathrm{FSC}_t=\frac{P_S+P_O}W,\qquad
\mathrm{FSC}_n=\frac{P_O}W .
$$

想要的是拿掉混頻之後的 FSC：

$$
\mathrm{FSC}_{\rm true}=\frac{P_S}{P_S+P_R}.
$$

由上面兩式，

$$
\mathrm{FSC}_t-\mathrm{FSC}_n=\frac{P_S}W,\qquad
1-\mathrm{FSC}_n=\frac{P_S+P_R}W .
$$

兩式相除，$W$ 消掉，

$$
\frac{\mathrm{FSC}_t-\mathrm{FSC}_n}{1-\mathrm{FSC}_n}=\frac{P_S}{P_S+P_R}=\mathrm{FSC}_{\rm true}.
$$
:::

$$
\mathrm{FSC}_{\rm true}=\frac{\mathrm{FSC}_t-\mathrm{FSC}_n}{1-\mathrm{FSC}_n}.
$$ (eq:fsctrue)

和式 [[eq:leak]] 對照，$\mathrm{FSC}_n$ 就是那裡的 $c$，校正公式只是把它反解出來。

{{flow phaserand | 用對照組量出遮罩的影響。兩邊套的是同一個遮罩，差別只在高頻有沒有真訊號。}}

核心程式很短。隨機相位取自一張實數雜訊圖的相位，Friedel 對稱就自動滿足。

{{code mask_relion}}

{{fig mask_relion | 同一組半圖、兩種遮罩。左欄是遮罩切面，中欄是自寫版本，右欄是 RELION 的 `relion_postprocess`。灰色直線是開始隨機化的頻率，黑色虛線是由已知訊號與雜訊功率、依式 [[eq:masked]] 算出的理想值。}}

{{out mask_relion}}

遮罩用 `relion_mask_create` 產生，後處理用 `relion_postprocess`（RELION {{v mask_relion.ver}}）。三個觀察：

- 寬鬆的柔邊遮罩幾乎沒有混頻，隨機化 FSC 很快掉到零，校正前後的曲線重疊，都貼近理想值。
- 緊貼的硬邊遮罩讓高頻 FSC 停在 0.6 以上。不校正的話，0.143 解析度是 {{v mask_relion.tight_m:.2f}} Å，幾乎到 Nyquist 的 3 Å。
- 校正後是 {{v mask_relion.tight_c:.2f}} Å，RELION 給 {{v mask_relion.tight_r:.2f}} Å，不再離譜，但比理想的 {{v mask_relion.tight_i:.2f}} Å 差。混頻太嚴重時，$1-\mathrm{FSC}_n$ 很小，兩個大數相減之後誤差被放大；硬邊也切掉了一部分訊號。校正能擋下錯誤的結論，不能把壞遮罩變成好遮罩。

自寫版本和 RELION 的遮罩後 FSC 逐殼最多差 {{v mask_relion.tight_d:.3f}}。校正後的差別主要來自兩個程式抽到的隨機相位不同，以及 RELION 回報的是第一次低於門檻之前的那個格點，不做內插。RELION 預設從未遮罩 FSC 掉到 0.8 的頻率開始隨機化，並在該頻率之後再留兩個殼層才開始使用校正值，因為緊鄰分界的殼層仍有大量低頻混入。

::: info 兩個層級的隨機化檢查不同的東西
在**密度圖**上隨機化相位，再套遮罩，檢查的是遮罩。在**粒子影像**上把高頻換成雜訊，再重跑整個精修，檢查的是精修流程有沒有把雜訊對齊成訊號 [@chen2013]。後者貴得多，但只有它能發現過度擬合。兩者用同一條校正公式。
:::

## 局部解析度 {#local}

一個數字概括不了整張圖。分子核心通常清楚，外圍會動的部分模糊。

角度誤差是外圍模糊的一個原因，而且可以算出大小。

::: proof 角度誤差等於一個隨半徑增加的 B-factor
設某個原子離旋轉中心 $r$，假設旋轉軸垂直於原子與旋轉中心的連線，旋轉的誤差為 $\theta\sim N(0,\sigma_\theta^2)$（弧度，角度小）。它的位置在切線方向偏移 $\delta\approx r\theta$，所以 $\delta\sim N(0,r^2\sigma_\theta^2)$。

平均很多張影像之後，頻率為 $s$、沿偏移方向的係數乘上

$$
\E\,e^{2\pi is\delta}=e^{-2\pi^2s^2\Var(\delta)}=e^{-2\pi^2s^2r^2\sigma_\theta^2}.
$$

這裡用到常態變數的特徵函數 $\E e^{it\delta}=e^{-t^2\Var(\delta)/2}$，$t=2\pi s$。和 $e^{-Bs^2/4}$ 比較，

$$
B=8\pi^2r^2\sigma_\theta^2 .
$$
:::

角度誤差 1°（0.01745 弧度）時，離中心 30 Å 的地方 $B\approx22$ Å²，離中心 90 Å 的地方 $B\approx195$ Å²。後者在 3 Å 處把振幅壓到 $e^{-195/36}\approx0.4\%$。大分子的外圍即使完全剛硬，也會因為角度誤差而模糊。

### 移動視窗的 FSC

最直接的做法是在每個位置套一個小的柔邊視窗，只用視窗內的密度算 FSC，再讀出門檻交點。Bsoft 的 `blocres` 用的就是這個方法 [@cardone2013]，RELION 也有類似的選項。

視窗大小是偏差與變異的取捨。視窗小，位置準，但有效係數少（[[#sampling]]），FSC 晃得厲害；視窗大，曲線穩，但把鄰近區域混在一起。[-@cardone2013] 的估算指出，門檻越低，需要的視窗越大：同樣要求相關的相對誤差小於 5%，用 0.143 比用 0.5 需要大得多的視窗。局部解析度因此常用 0.5 或把 $n_{\rm eff}$ 算進去的門檻。

{{fig local_res | 合成分子左半的衰減小、右半大。中：RELION 的局部解析度（門檻 0.143）。右：自寫的移動視窗 FSC，沿水平中線移動，縱軸往上是解析度較好。}}

{{out local_res}}

整體 FSC 給出 {{v local_res.glob:.1f}} Å，左側實際約 {{v local_res.left:.1f}} Å，右側約 {{v local_res.right:.1f}} Å。整體解析度無法準確描述任何一側的清晰程度。小視窗在同一位置重複量測的標準差是 {{v local_res.s4:.2f}} Å，大視窗是 {{v local_res.s9:.2f}} Å。RELION 沿同一條線從 {{v local_res.rl:.1f}} Å 變到 {{v local_res.rr:.1f}} Å，趨勢相同；數值較小，是因為它用 0.143。

{{run local_res | 移動視窗 FSC 與 RELION 的 --locres}}

### 把局部解析度寫成檢定

ResMap [@kucukelbir2014] 不分半，改問另一個問題：在這個位置，波長 $\lambda$ 的起伏是否明顯高過雜訊？能通過檢定的最小 $\lambda$ 就是該處的解析度。

在位置 $v$ 取一個寬度正比於 $\lambda$ 的 Gaussian 視窗，視窗內的密度排成向量 $s$，用一組基底 $\Phi_\lambda$ 描述任意方向的局部弦波：

$$
s=\Phi_\lambda\beta+\eta,\qquad \eta\sim N(0,\sigma^2I),\qquad H_0:\beta=0 .
$$

::: proof 概似比檢定的統計量
$\sigma^2$ 由分子外面的溶劑估計，當作已知。兩個模型的最大對數概似相差

$$
\begin{aligned}
2\log\Lambda&=\frac1{\sigma^2}\Big\{\|s\|^2-\min_\beta\|s-\Phi_\lambda\beta\|^2\Big\}.
\end{aligned}
$$

令 $P_\lambda=\Phi_\lambda(\Phi_\lambda\T\Phi_\lambda)^{-1}\Phi_\lambda\T$ 為投影矩陣，最小殘差平方和是 $s\T(I-P_\lambda)s$，所以

$$
2\log\Lambda=\frac{s\T P_\lambda s}{\sigma^2}.
$$

$H_0$ 成立時 $s=\eta$。$P_\lambda$ 是秩 $K$ 的正交投影，把 $\eta$ 換到它的特徵向量座標，

$$
\frac{\eta\T P_\lambda\eta}{\sigma^2}=\sum_{j=1}^K\Big(\frac{u_j\T\eta}{\sigma}\Big)^2\sim\chi^2_K .
$$
:::

舉個數字：基底有 $K=10$ 個函數、單次檢定水準 0.05 時，臨界值是 18.3，也就是視窗內被弦波解釋的能量要超過雜訊期望值的 1.8 倍。波長越短，視窗越小，能累積的訊號能量越少，所以越細的特徵越難通過。

視窗加權或雜訊有色時，分布變成卡方變數的加權和，概念相同。這個檢定要在每個位置做一次，又要處理多重比較，正是下一節的主題。ResMap 回答的是「看得到多細的特徵」，FSC 回答的是「兩半在多細的尺度上一致」，兩張局部解析度圖不需要完全相同。本頁沒有執行 ResMap。

## 用假設檢定取代門檻 {#fdr}

### 哪些體素不是雜訊

看密度圖時要選一個等值面，慣例是取幾個標準差。$64^3$ 的方框有 26 萬個體素，即使全是雜訊，也有約 350 個會超過 3σ。這是典型的多重檢定問題。

[-@beckers2019] 的做法是：從方框角落的溶劑估計雜訊的平均與標準差，每個體素做單尾檢定得到 $p$ 值，再控制偽發現率（false discovery rate，FDR），也就是被判為訊號的體素中，雜訊所占比例的期望值。

Benjamini–Hochberg 程序（BH）[@benjamini1995] 把 $p$ 值由小到大排成 $p_{(1)}\le\cdots\le p_{(m)}$，找最大的 $i$ 使 $p_{(i)}\le qi/m$，拒絕前 $i$ 個。它在檢定獨立或特定正相關時成立。鄰近體素有相關，後處理也可能帶來負相關，所以他們採用適用於任意相依的 Benjamini–Yekutieli 程序（BY）[@benjamini2001]：門檻改成

$$
p_{(i)}\le\frac{q\,i}{m\,c_m},\qquad c_m=\sum_{j=1}^m\frac1j .
$$ (eq:by)

::: proof BY 在任意相依之下控制 FDR
令 $\alpha_j=qj/(mc_m)$，$R$ 為拒絕的總數，$H_0$ 為真虛無假設的集合，$m_0=\lvert H_0\rvert$。程序保證第 $i$ 個假設被拒絕若且唯若 $p_i\le\alpha_R$。所以

$$
\mathrm{FDR}=\E\sum_{i\in H_0}\frac{\mathbf 1\{p_i\le\alpha_R\}}{\max(R,1)} .
$$

固定一個 $i\in H_0$。若 $p_i$ 落在 $(\alpha_{j-1},\alpha_j]$，它要被拒絕，就必須 $R\ge j$，此時 $1/R\le1/j$。對 $j$ 加總：

$$
\E\frac{\mathbf 1\{p_i\le\alpha_R\}}{\max(R,1)}\le\sum_{j=1}^m\frac1j\,P(\alpha_{j-1}<p_i\le\alpha_j).
$$

$H_0$ 之下 $p_i$ 是均勻分布，每個區間的機率是 $\alpha_j-\alpha_{j-1}=q/(mc_m)$，

$$
\sum_{j=1}^m\frac1j\cdot\frac{q}{mc_m}=\frac{q}{mc_m}\,c_m=\frac qm .
$$

對 $m_0$ 個真虛無假設加總，$\mathrm{FDR}\le qm_0/m\le q$。過程只用到每個 $p_i$ 的邊際分布，沒有用到它們的聯合分布。
:::

$c_m\approx\log m+0.58$。$m$ 是十萬等級時，$c_m\approx{{v fdr.cm:.0f}}$，相當於把原先的 FDR 目標值再除以十幾。這是不需要任何相依假設的代價。

{{fig fdr | $48^3$ 密度圖的切面。藍色是正確找到的密度，紅色是誤判的雜訊。}}

{{out fdr}}

3σ 的結果有 {{v fdr.f3:.1f}}% 是雜訊。BH 的錯誤比例是 {{v fdr.fb:.2f}}%，剛好在目標 1% 附近；BY 只有 {{v fdr.fy:.2f}}%，比要求嚴得多，找到的密度也從 {{v fdr.wb:.0%}} 降到 {{v fdr.wy:.0%}}。這組模擬的相關是低通濾波造成的，BH 仍然控制得住。BY 的好處是不必事先論證相依的形式。

3σ 的錯誤比例沒有固定的值：同樣的門檻，方框裡溶劑越多，被判為訊號的體素中雜訊就越多。把方框加大，密度沒變，3σ 等值面的可信度卻下降。控制 FDR 的門檻會自動隨這個比例調整。

{{run fdr | 逐體素檢定的四種門檻}}

### FSC 的置換檢定

同樣的想法可以用在 FSC 上 [@beckers2020]。每一殼檢定 $H_0$：兩張半圖在這一殼沒有相關。虛無分布不必假設常態，把半圖 2 在殼內的係數隨機打散，重算相關，重複幾千次就得到。最後對所有殼層的 $p$ 值做 BY 校正。

置換的前提是殼內係數在 $H_0$ 之下可以交換，對稱與遮罩會破壞這一點。作者的處理是把樣本數打折：有 $D_4$ 對稱時係數個數除以 8，並用模擬估計視窗造成的折扣。這和[[#sampling]]的 $n_{\rm eff}$ 是同一件事。

{{code perm_fsc}}

{{fig perm_fsc | 實心點是 BY 1% 之下顯著的殼層。}}

{{out perm_fsc}}

0.143 的交點在 {{v perm_fsc.r143:.2f}} Å，置換檢定到 {{v perm_fsc.rperm:.2f}} Å 仍然顯著，該殼的 FSC 只有 {{v perm_fsc.cl:.3f}}。這兩個數字沒有矛盾。檢定問有沒有訊號，0.143 問訊號夠不夠強。係數越多，兩者差得越遠。

## 方向解析度 {#directional}

[[reconstruction]]推導過，每張投影提供通過原點的一張 Fourier 切面。如果粒子在冰層中有偏好方向，Fourier 切面的方向就會集中，某些方向的係數很少被量到，雜訊因此很大。球面平均的 FSC 把好方向與壞方向混成一個數字。

方向性 FSC 只取某個方向 $u$ 周圍圓錐內的係數，在每個方向各算一條曲線。3DFSC [@tan2017] 用半角 20° 的圓錐，把所有方向的結果組成一個三維陣列，並用球形度（sphericity）概括不均勻的程度。

{{fig directional | 偏好方向的模擬：95% 的投影方向集中在 z 軸附近。左：各方向的相對取樣密度。中：不同圓錐的 FSC。右：0.143 解析度隨方向的變化。}}

{{out directional}}

整體解析度從投影方向均勻的 {{v directional.gu:.2f}} Å 退到 {{v directional.gp:.2f}} Å，看起來只差一點。拆開來看，水平方向有 {{v directional.x:.2f}} Å，沿 z 軸只有 {{v directional.z:.2f}} Å。用這張圖建模，z 方向的細節會被拉長。

沿 z 軸看的粒子，切面包含的是**垂直於** z 的頻率，所以缺的是 z 方向，不是水平方向。

### 取樣補償因子

[-@baldwin2020] 用一個數值概括取樣不均勻的影響。設方向 $k$ 的相對取樣密度為 $g(k)$，球面平均為 1。

::: proof 不均勻取樣讓平均訊雜比下降
重建會把每個方向除以它的取樣數，所以訊號功率不受取樣影響，雜訊功率則是 $P_N/g(k)$。這裡假設訊號功率在各方向相同。整個殼層的雜訊功率是平均

$$
\overline{P_N}=P_N\Big\langle\frac1{g(k)}\Big\rangle .
$$

殼層的訊雜比因此是

$$
\mathrm{SSNR}=\frac{P_S}{\overline{P_N}}=\mathrm{SCF}\cdot\frac{P_S}{P_N},\qquad
\mathrm{SCF}=\frac1{\langle1/g\rangle}.
$$

由 Jensen 不等式，$\langle1/g\rangle\ge1/\langle g\rangle=1$，所以 $\mathrm{SCF}\le1$，只有取樣均勻時等號成立。
:::

取樣補償因子（sampling compensation factor，SCF）可以直接換算成粒子數：SCF 為 0.5，等於粒子少了一半。上面的例子 SCF 是 {{v directional.scf:.2f}}。它只看角度分布，不需要密度圖，適合在收資料的早期決定要不要傾斜載台。[-@naydenova2017] 提出另一個只依賴角度分布的效率指標，出發點相近。

計算 SCF 時，假設估出的投影方向正確。壞粒子也會被指派到某些投影方向，可能使方向分布看起來比實際更均勻，因而高估 SCF。

{{run directional | 偏好方向與圓錐 FSC}}

## 和原子模型比 {#mapmodel}

有了原子模型，可以把它換算成密度圖（見[[model_building]]），再和實驗圖算 FSC。模型沒有隨機雜訊，若模型完全正確，

$$
\mathrm{FSC}_{\rm map\text{-}model}=C_{\rm ref}=\sqrt{\frac{2\,\mathrm{FSC}_{\rm half}}{1+\mathrm{FSC}_{\rm half}}}.
$$

所以把 map-model FSC 和由半圖換算的 $C_{\rm ref}$ 畫在一起，是很有用的檢查：

- map-model 明顯**低於** $C_{\rm ref}$：模型不完整、位置有誤，或原子的 B-factor 設得不好。圖裡還有沒解釋到的訊號。
- 兩者接近：模型解釋了圖中可重現的訊號。
- map-model 明顯**高於** $C_{\rm ref}$：不應該發生。模型已經擬合到這張圖的雜訊，或兩條曲線用的遮罩不同。

最後一種情況可以用半圖檢查。拿半圖 1 精修模型，得到 $\mathrm{FSC}_{\rm work}$（模型對半圖 1）與 $\mathrm{FSC}_{\rm free}$（同一個模型對半圖 2）。模型若只學到訊號，兩條曲線會重疊；若擬合了半圖 1 的雜訊，$\mathrm{FSC}_{\rm work}$ 會高出來。[[model_building]]有實作。

map-model FSC 也受模型的完整程度影響。假設模型只解釋了訊號功率的一部分 $\kappa$，其餘的 $(1-\kappa)P_S$ 和模型不相關（例如沒有建的配體、醣基或有序的水），則

$$
\mathrm{FSC}_{\rm map\text{-}model}=\sqrt\kappa\;C_{\rm ref}.
$$

$\kappa=0.8$ 時，整條曲線打九折，0.5 的交點也跟著提前。所以 map-model 解析度比半圖解析度差一點，常常只是模型不完整，不一定是擬合得不好。

## 還有哪些檢查 {#checks}

### 粒子數與解析度

若訊雜比只受粒子數與 B-factor 影響，半圖的訊雜比是 $q(s)=c\,N e^{-Bs^2/2}$。令它等於門檻值，取對數：

$$
\log N=\frac B2\,s^2+\text{常數}.
$$

隨機抽出幾組粒子，每組的粒子數不同，再分別重建，畫 $\log N$ 對 $1/d^2$，應該接近直線，斜率的兩倍是 $B$ [@rosenthal2003]。點在大 $N$ 處偏離直線、往垂直方向翹起，表示有不隨粒子數改善的限制，例如角度誤差、異質性，或已經碰到 Nyquist。解析度不隨 $N$ 改變則是警訊，可能大部分是模型偏差。

### 傾斜對

傾斜對（tilt pair）檢查的是角度 [@rosenthal2003; @henderson2011]。同一個視野拍兩次，中間把載台轉一個已知角度。兩張影像各自獨立定出旋轉 $R_1$、$R_2$，相對旋轉 $R_2R_1\T$ 應該等於載台的旋轉。

::: proof 猜對角度的機率有多低
設兩次的角度估計毫無根據，是互相獨立、在 $\SO(3)$ 上均勻的隨機旋轉，那麼相對旋轉也均勻分布。（若估計集中在少數方向，猜對的機率會不同，偏高或偏低要看傾斜角。）均勻分布下，旋轉角 $\omega\in[0,\pi]$ 的密度是 $(1-\cos\omega)/\pi$。估計值和正確答案的差也是均勻的旋轉，所以誤差在 $\theta$ 以內的機率為

$$
P(\omega\le\theta)=\int_0^\theta\frac{1-\cos\omega}{\pi}\,d\omega=\frac{\theta-\sin\theta}{\pi}\approx\frac{\theta^3}{6\pi}.
$$

$\theta=16°=0.279$ 時，機率約為 $0.0012$。
:::

[-@henderson2011] 分析一組 600 kDa 的 ATPase 時，27 對粒子（54%）的誤差在 16° 以內，碰巧做到的機會可以忽略。這個檢查不依賴 FSC，也能判定手性：手性弄反時，傾斜的方向會相反。

### 重複執行

換亂數種子、初始模型、分半方式或軟體，比較密度圖的主要特徵與每顆粒子的角度是否一致。兩次結果相同仍可能都偏，但不同就一定有問題 [@sorzano2022]。

## 常見的誤讀 {#misread}

**「解析度 3 Å，所以分得開相距 3 Å 的兩個原子。」** FSC 量的是 Fourier 係數的一致程度，和光學上分辨兩點的定義不同。能不能看見側鏈，還要看局部解析度、銳化與 B-factor。

**「FSC 高，所以結構正確。」** 見[[#leakage]]。正確的說法是，兩半在這個頻率有共同成分。

**「曲線在高頻沒有降到零，表示訊號很好。」** 通常相反。先懷疑重複粒子、共用參考、遮罩太緊，或曾對影像做過濾波。曲線在中頻凹陷後又上升，也常見於這幾種情況。真的一路維持高值直到 Nyquist，代表像素太大，該用較小的像素重做。

**「遮罩後解析度進步 0.5 Å，遮罩真有用。」** 先看隨機化曲線。改善來自雜訊減少的話，隨機化 FSC 應該在零附近。

**「兩張圖的 FSC 是 0.9，它們差不多。」** FSC 對每一殼的尺度不敏感：把其中一張的任何殼層乘上正常數，FSC 不變。兩張圖可以 FSC 很高而銳化程度完全不同，看起來也完全不同。

**「局部解析度圖可以當成柔性的證據。」** 局部解析度差可能來自柔性，也可能來自角度誤差（離旋轉中心越遠影響越大）、部分占據，或遮罩邊緣。

## 報告時要給什麼 {#report}

社群建議把兩張未套遮罩、未濾波的半圖一起存進 EMDB，遮罩也要存，並註明用途 [@kleywegt2024]。有了半圖與遮罩，別人就能重算主要的 FSC 曲線。論文裡應該看得到：

1. 四條 FSC 曲線：未遮罩、遮罩後、相位隨機化、校正後，畫到 Nyquist。只給一個數字無法判斷。
2. 門檻、遮罩怎麼做的（二值化門檻、延伸與柔邊寬度、占方框的比例）、從哪個頻率開始隨機化。
3. 粒子何時分成兩半，兩半共用了哪些東西，對稱展開或重複粒子怎麼處理。
4. 局部解析度的分布，註明方法、視窗與門檻。
5. 角度分布與一種方向性的指標。
6. 有模型時，map-model FSC 與 $C_{\rm ref}$ 畫在同一張圖，並附 $\mathrm{FSC}_{\rm work}$／$\mathrm{FSC}_{\rm free}$。

統計上，最值得補的一項是誤差範圍。用式 [[eq:fisher]] 與 $n_{\rm eff}$ 算信賴帶幾乎不花時間，卻很少有論文附上。

### 對應的指令

本頁用到的工具，以及最少要給的選項：

| 工作 | 指令 | 要注意的事 |
|---|---|---|
| 半圖 FSC | `e2proc3d.py half1.mrc fsc.txt --calcfsc=half2.mrc` | 輸出是頻率與相關兩欄，沒有套遮罩 |
| 半圖 FSC（Python） | `aspire.utils.FourierShellCorrelation(a, b, pixel_size=...)` | 偶數邊長的殼層差半個格點 |
| 產生遮罩 | `relion_mask_create --i low.mrc --ini_threshold t --extend_inimask 3 --width_soft_edge 6` | 輸入先低通濾波，否則遮罩會帶有高頻細節 |
| 遮罩、隨機化、校正 | `relion_postprocess --i half1.mrc --i2 half2.mrc --mask mask.mrc` | 結果在 `postprocess.star`，四條曲線都在同一張表 |
| 局部解析度 | 同上，加 `--locres --locres_sampling ...` | 視窗半徑與柔邊寬度會影響結果，要一起報告 |

Xmipp 也有對應的 FSC 與局部解析度程式，本頁沒有執行。

不論用哪個工具，輸入都應該是**沒有濾波、沒有銳化、沒有套遮罩**的半圖。最常見的操作錯誤是拿後處理過的圖再算一次 FSC：遮罩已經乘進去，混頻無法再校正，曲線會好看得不合理。第二個常見的錯誤是像素大小填錯。像素大小只影響橫軸，FSC 曲線的形狀不變，所以從曲線本身看不出來，要靠已知的結構核對，例如把 α 螺旋的螺距和模型比較。

::: key 這一章的重點
- FSC 是訊號占觀測功率的比例。半圖的 FSC 換算成全圖與真值的相關，是 $\sqrt{2\rho/(1+\rho)}$；0.143 對應這個相關等於 0.5。
- 0.143、0.5、半位元與 3σ 回答不同的問題，適用的曲線也不同。
- 一個殼層有 $n$ 個係數時，$\operatorname{arctanh}(\mathrm{FSC})$ 的標準誤約為 $1/\sqrt n$。遮罩與對稱會讓有效的 $n$ 大幅減少。
- 兩半的雜訊只要有相關 $c$，FSC 就會停在 $c$。重複粒子、共用參考與固定圖樣都會造成這種情況。
- 遮罩同時減少雜訊與混合頻率。相位隨機化把後者量出來並扣掉，但救不了切得太緊的遮罩。
- FSC 檢查的是可重現性。兩半共有的偏差要靠其他證據。
:::

[[heterogeneity_discrete]]回到「結構只有一種」這個假設，處理同一批粒子混有多種構形的情況。
