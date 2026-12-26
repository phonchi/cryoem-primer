---
title: 去雜訊：自監督學習、雜訊模型，以及怎麼放進重建流程
short: 去雜訊
subtitle: 三本碩士論文接成一條線：先學會不靠乾淨影像去雜訊，再把雜訊模型做得更像真的，最後放進重建流程，找出它最能發揮的步驟。
formula: $\E\|f(y)-x\|^2=\E\|f(y)-y\|^2+2\,\E\langle f(y),\varepsilon\rangle-d\sigma^2$
card: Noise2Noise、blind-spot、Noise2Same、Neighbor2Neighbor 與 SURE 用同一條恆等式串起來；再看去雜訊影像與原始影像怎麼分工。
---
低劑量的顯微照片，雜訊變異數常是訊號的十倍以上。去雜訊之後，粒子一眼就看得到。看得清楚之後，怎麼讓後面的估計也跟著變準，就是這一頁的主題。

這一頁跟著三本碩士論文走：

- **楊竣皓** [-@yang2023ssl] 問：沒有乾淨影像，也沒有成對的含雜訊影像，能不能訓練去雜訊網路？論文比較了 Noise2Void、Self2Self、Noise2Same 與 Neighbor2Neighbor 四種自監督方法。
- **江宇鴻** [-@chiang2024denoise] 問：真實雜訊不是單純的加性高斯雜訊，能不能用生成模型做出更像的雜訊，再拿來訓練？
- **鄭巧盈** [-@zheng2025denoise] 問：去雜訊後的影像，最適合放在同質重建、二維分類還是粒子挑選？

三本論文的內容依公開摘要與目次整理。方法的推導來自原始文獻，頁中的模擬都是**教學示範**，資料是自己產生的小影像，數字和論文的實驗無關。

::: win 核心優勢
不需要乾淨影像，只用含雜訊的資料就能訓練。用法也很明確：讓去雜訊影像決定類別，再用原始影像平均。本頁的模擬在 SNR 0.045 時，類別平均的誤差由 {{v classify.e0_2:.2f}} 降到 {{v classify.e1_2:.2f}}。
:::

## 模型與一條恆等式 {#model}

一張影像寫成 $y=x+\varepsilon$，$x\in\R^d$ 是乾淨影像，$\E[\varepsilon\mid x]=0$，每個像素的雜訊變異數是 $\sigma^2$。去雜訊器是一個函數 $f:\R^d\to\R^d$，想最小化的是風險 $\E\|f(y)-x\|^2$。

$x$ 看不到，能算的只有 $\|f(y)-y\|^2$。兩者的關係是

$$
\E\|f(y)-x\|^2=\E\|f(y)-y\|^2+2\,\E\langle f(y),\varepsilon\rangle-d\sigma^2 .
$$ (eq:cross)

::: proof 交叉項從哪裡來
把 $y=x+\varepsilon$ 代進去：

$$
\begin{aligned}
\|f(y)-y\|^2&=\|f(y)-x-\varepsilon\|^2\\
&=\|f(y)-x\|^2-2\langle f(y),\varepsilon\rangle+2\langle x,\varepsilon\rangle+\|\varepsilon\|^2 .
\end{aligned}
$$

取期望值。$\E\langle x,\varepsilon\rangle=\E\langle x,\E[\varepsilon\mid x]\rangle=0$，$\E\|\varepsilon\|^2=d\sigma^2$，移項就是式 [[eq:cross]]。這裡只用到平均為 0 與變異數，沒有用到常態或獨立。
:::

直接最小化 $\|f(y)-y\|^2$ 會得到 $f(y)=y$，因為交叉項 $\E\langle f(y),\varepsilon\rangle$ 被忽略了，此時它等於 $d\sigma^2$。這一項量的是輸出跟著雜訊走了多少。以下每種方法，都是對付它的一種方式：

| 方法 | 怎麼處理 $\E\langle f(y),\varepsilon\rangle$ | 需要什麼 |
|---|---|---|
| Noise2Noise | 目標換成另一份影像，雜訊與輸入無關，交叉項為 0 | 同一訊號的兩份獨立觀測 |
| Noise2Void、Noise2Self、Self2Self | 限制 $f_j$ 不看 $y_j$，交叉項為 0 | 雜訊逐像素條件獨立 |
| Noise2Same | 用 Cauchy–Schwarz 給上界 | 同上，以及 $\sigma$ |
| SURE | 用 Stein 恆等式算出來 | 常態雜訊、已知 $\sigma^2$ |
| Neighbor2Neighbor | 從一張影像抽兩張小圖，近似 Noise2Noise | 雜訊逐像素條件獨立，且相鄰像素的訊號接近 |

## Noise2Noise：為什麼含雜訊的目標也可以 {#n2n}

設 $y'=x+\varepsilon'$ 是同一訊號的另一份觀測。Noise2Noise [@noise2noise] 用 $y$ 當輸入、$y'$ 當目標，最小化 $\E\|f(y)-y'\|^2$。

::: proof 兩種目標的風險只差一個常數
假設 $\E[\varepsilon'\mid x,\varepsilon]=0$，也就是給定訊號與第一份雜訊之後，第二份雜訊仍然平均為零。展開：

$$
\begin{aligned}
\E\|f(y)-y'\|^2
&=\E\|f(y)-x\|^2-2\,\E\langle f(y)-x,\varepsilon'\rangle+\E\|\varepsilon'\|^2 .
\end{aligned}
$$

$f(y)-x$ 是 $(x,\varepsilon)$ 的函數，所以

$$
\E\langle f(y)-x,\varepsilon'\rangle=\E\big\langle f(y)-x,\ \E[\varepsilon'\mid x,\varepsilon]\big\rangle=0 ,
$$

$$
\E\|f(y)-y'\|^2=\E\|f(y)-x\|^2+\E\|\varepsilon'\|^2 .
$$

最後一項和 $f$ 無關，兩邊的最小值在同一個 $f$。

也可以從條件期望看。平方損失的最佳解是 $f^*(y)=\E[y'\mid y]$，而

$$
\E[y'\mid y]=\E[x\mid y]+\E\big[\E[\varepsilon'\mid x,\varepsilon]\mid y\big]=\E[x\mid y],
$$

正好是有乾淨目標時的最佳解，即後驗平均。
:::

這個結論不要求 $\varepsilon'$ 是常態、是白的，或變異數固定。它要求的是**平均為 0**和**與輸入的雜訊無關**。代價出現在有限樣本：目標的變異數變大，同樣的準確度需要更多訓練影像。

Topaz-Denoise [@topazdenoise] 把這個想法用在顯微照片。一段影片有很多個影格，奇數張與偶數張各自加總，就是同一視野的兩份觀測。式子也說清楚它學到什麼：$x$ 是兩份影像**共有**的部分。冰的紋理、碳膜與鄰近粒子在兩半都一樣，會被當成訊號留下。

## Blind-spot：只有一份影像時 {#blind}

若只有一份影像，可以把影像的一部分當成另一部分的目標。限制第 $j$ 個輸出 $f_j$ 不依賴 $y_j$，稱為 $\mathcal J$-invariant [@noise2self]，也叫 blind-spot。Noise2Void [@noise2void] 的實作是訓練時把中心像素換成隨機挑出的鄰居像素值，再只在那些像素上算損失。

{{concept blindspot | 藏起一個像素，用鄰居猜它。}}

::: proof blind-spot 損失等於風險加常數
假設給定 $x$ 時，各像素的雜訊互相獨立、平均為 0。$f_j$ 只看 $y_{-j}$（去掉第 $j$ 個像素的影像），所以

$$
\begin{aligned}
\E\big[f_j(y_{-j})\,\varepsilon_j\big]
&=\E\Big[\E\big[f_j(y_{-j})\mid x\big]\ \E[\varepsilon_j\mid x]\Big]=0 .
\end{aligned}
$$

第一個等號用到條件獨立，第二個用到平均為 0。對 $j$ 加總，$\E\langle f(y),\varepsilon\rangle=0$，代入式 [[eq:cross]]：

$$
\E\|f(y)-y\|^2=\E\|f(y)-x\|^2+d\sigma^2 .
$$

若雜訊是常態，這也是 SURE 的特例：$f_j$ 不看 $y_j$，所以 $\partial f_j/\partial y_j=0$，散度為零。
:::

代價是丟掉中心像素。最佳的 blind-spot 解是 $\E[x_j\mid y_{-j}]$，而不是 $\E[x_j\mid y]$。假設給定 $y_{-j}$ 時 $x_j$ 近似常態，變異數為 $v_j$，把中心像素加回來，後驗精度會從 $1/v_j$ 變成 $1/v_j+1/\sigma^2$。雜訊越強、鄰居越能預測中心，丟掉中心像素的代價就越小。低劑量影像正好是這種情況。

### 雜訊相關時 {#corr}

條件獨立是最不容易成立的假設。偵測器的點擴散、影像內插與位移校正都會讓相鄰像素的雜訊相關。

::: proof 雜訊相關時，網路學會預測雜訊
取線性的 blind-spot 濾波器 $f_j(y)=\sum_{k\ne0}w_k\,y_{j+k}$，雜訊平穩，$\Cov(\varepsilon_j,\varepsilon_{j+k})=\sigma^2\rho_k$。交叉項是

$$
\E\langle f(y),\varepsilon\rangle=\sum_j\sum_{k\ne0}w_k\,\E[\varepsilon_{j+k}\varepsilon_j]=d\sigma^2\sum_{k\ne0}w_k\rho_k .
$$

代入式 [[eq:cross]]，

$$
\frac1d\E\|f(y)-y\|^2-\sigma^2=\frac1d\E\|f(y)-x\|^2-2\sigma^2\sum_{k\ne0}w_k\rho_k .
$$

$\rho_k>0$ 時，把權重放在相關的鄰居上，損失會下降，但真實風險不會。

不限於線性，最佳解是

$$
f_j^*=\E[y_j\mid y_{-j}]=\E[x_j\mid y_{-j}]+\E[\varepsilon_j\mid y_{-j}] ,
$$

第二項不再為零。網路把可以由鄰居猜到的那部分雜訊，原樣放回輸出。
:::

下面用最簡單的去雜訊器核對：一個 $7\times7$ 的卷積濾波器，權重由最小平方決定，差別只在訓練目標。

{{fig targets | 上列是白雜訊，下列是相鄰像素相關的雜訊，兩者變異數相同。每欄是一種訓練目標，標題的數字是測試影像的每像素誤差。}}

白雜訊時，Noise2Noise（{{v targets.w1:.3f}}）和有乾淨目標（{{v targets.w0:.3f}}）幾乎相同，blind-spot 是 {{v targets.w2:.3f}}，多出的一點就是丟掉中心像素的代價。輸入等於目標時，濾波器學成恆等函數，誤差等於雜訊變異數。

雜訊相關之後，Noise2Noise 仍然和有乾淨目標一樣好（{{v targets.c1:.3f}} 對 {{v targets.c0:.3f}}），因為兩份雜訊之間還是獨立的。blind-spot 的誤差升到 {{v targets.c2:.2f}}，和沒去雜訊差不多。

{{run targets | 四種訓練目標的比較}}

換成小型神經網路，現象相同。動畫中的損失可以由資料算出，真實誤差要有乾淨影像才知道；兩者都在沒參加訓練的影像上計算。

{{steps blind-steps | blind-spot 訓練：白雜訊與相關雜訊}}

白雜訊下，損失減去 $\sigma^2$ 是 {{v blind_steps.wl:.3f}}，真實誤差 {{v blind_steps.wr:.3f}}。相關雜訊下，損失降到 $\sigma^2$ 以下（{{v blind_steps.cl:.2f}}），這正是警訊：若 blind-spot 真的看不到雜訊，損失不可能低於 $\sigma^2$。

因此，把粒子影像交給 blind-spot 方法之前，應先看背景的功率譜平不平。白化可以恢復平穩雜訊的不相關性，見[[dimension_reduction]]。

### Self2Self：用 dropout 代替挖洞

Self2Self [@self2self] 只用一張影像訓練。每次抽一個白努利遮罩 $b\in\{0,1\}^d$，以 $b\circ y$ 為輸入，在被遮住的像素上算損失：

$$
\E\big\|(1-b)\circ\{f(b\circ y)-y\}\big\|^2=\E\big\|(1-b)\circ\{f(b\circ y)-x\}\big\|^2+\sigma^2\,\E\|1-b\|_1 .
$$

被遮住的像素沒有進入輸入，所以證明和前面完全相同，仍需要條件獨立。單張影像很容易過度擬合；對策是訓練與推論都開著 dropout，推論時把多次輸出平均，壓低估計的變異數。

## Noise2Same：不挖洞，改給上界 {#same}

丟掉中心像素有代價。Noise2Same [@noise2same] 讓 $f$ 看完整影像，再限制它對中心像素的依賴。令 $J$ 是隨機抽出的一組像素，$y_{J^c}$ 表示把 $J$ 上的值換掉之後的影像。

$$
\E\|f(y)-x\|^2+d\sigma^2\ \le\ \E\|f(y)-y\|^2+2d\sigma\,\E_J\Big[\frac{\E\|f(y)_J-f(y_{J^c})_J\|^2}{|J|}\Big]^{1/2} .
$$ (eq:same)

::: proof Noise2Same 的上界
由式 [[eq:cross]]，只要控制 $\E\langle f(y),\varepsilon\rangle$。$J$ 均勻抽樣，每個像素被抽中的機率是 $|J|/d$，所以

$$
\E\langle f(y),\varepsilon\rangle=d\ \E_J\Big[\frac1{|J|}\sum_{j\in J}\E[f_j(y)\varepsilon_j]\Big].
$$

$f_j(y_{J^c})$ 沒看到 $y_j$，由條件獨立與平均為 0，$\E[f_j(y_{J^c})\varepsilon_j]=0$，可以減掉而不改變值：

$$
\sum_{j\in J}\E[f_j(y)\varepsilon_j]=\sum_{j\in J}\E\big[\{f_j(y)-f_j(y_{J^c})\}\,\varepsilon_j\big].
$$

對右邊用 Cauchy–Schwarz（把 $j$ 的加總與期望值一起當成內積）：

$$
\begin{aligned}
\sum_{j\in J}\E\big[\{f_j(y)-f_j(y_{J^c})\}\varepsilon_j\big]
&\le\Big(\E\|f(y)_J-f(y_{J^c})_J\|^2\Big)^{1/2}\Big(\sum_{j\in J}\E\varepsilon_j^2\Big)^{1/2}\\
&=\Big(\E\|f(y)_J-f(y_{J^c})_J\|^2\Big)^{1/2}\sqrt{|J|}\,\sigma .
\end{aligned}
$$

除以 $|J|$、乘上 $d$，再對 $J$ 取平均。平方根是凹函數，由 Jensen 不等式可以把 $\E_J$ 移進根號，乘 2 就是式 [[eq:same]]。
:::

除以 $d$ 之後，右邊正是論文的訓練損失：重建誤差加上 $\lambda$ 倍的不變項。若影像先標準化成變異數 1，則 $\sigma\le1$，取 $\lambda=2$ 仍是上界，連 $\sigma$ 都不必知道；代價是界變鬆。

上界不等於風險，它的最小點也不保證相同。界鬆多少，可以和 SURE 對照。SURE（[[dimension_reduction]]）直接算出交叉項：雜訊為常態時 $\E\langle f(y),\varepsilon\rangle=\sigma^2\E[\operatorname{div}f(y)]$。Noise2Same 用一個只需前向計算的量當它的上界，省下微分，也省下常態假設。

{{fig estimators | 高斯濾波器的寬度從窄到寬，各種不看乾淨影像的誤差估計。左：白雜訊。右：相鄰像素相關的雜訊。blind-spot 估計的是「挖掉中心的濾波器」的誤差，所以對照淺綠線。}}

左圖中，SURE 和 Noise2Noise 都疊在真實誤差上，blind-spot 疊在自己的真實誤差上，Noise2Same 的界在上方，濾波器夠寬時幾乎貼合。每個準則選到的寬度都是 {{v estimators.w_true:.1f}} 像素。

右圖只有 Noise2Noise 還貼著真實誤差。SURE 在這裡用的是白雜訊的公式，選到寬度 {{v estimators.c_sure:.1f}}，真正最好的是 {{v estimators.c_true:.1f}}；照它的建議，誤差是 {{v estimators.c_risk_sure:.2f}}，而不是 {{v estimators.c_risk:.2f}}。Noise2Same 的「上界」跑到真實誤差下方，因為它的證明也用到條件獨立。

{{run estimators | 四種誤差估計}}

### 用套件核對

scikit-image 的 `denoise_invariant` 可以把任何去雜訊函數包成 $\mathcal J$-invariant：它把影像分成交錯的格子，每次用鄰居內插值取代一組像素，再只取那組像素的輸出。下面拿它包住總變差（total variation）去雜訊，用自監督損失選強度。

{{code calibrate}}

{{fig calibrate | scikit-image 的 $\mathcal J$-invariant 工具，六張影像的平均。左：損失與真實誤差的走勢一致。右：雜訊相關時，損失偏好最弱的去雜訊。}}

{{out calibrate}}

和自己寫的濾波器結論一致。套件多處理了一件事：每個像素都輪流被遮住，所以輸出整張影像都有值，代價是同一個去雜訊器要跑 16 次。

## Neighbor2Neighbor：從一張影像抽兩份 {#nei}

相鄰像素的訊號通常很接近。Neighbor2Neighbor [@nei2nei] 把影像切成 $2\times2$ 小格，每格隨機挑兩個相鄰像素，分別放進兩張小圖 $g_1(y)$、$g_2(y)$，一張當輸入，一張當目標。

兩張小圖的雜訊獨立，但訊號不完全相同。令 $\delta=g_2(x)-g_1(x)$。

::: proof 訊號有差時多出什麼
記 $u=g_1(y)$、$x_1=g_1(x)$，目標是 $g_2(y)=x_1+\delta+\varepsilon_2$，小圖有 $m$ 個像素。$\varepsilon_2$ 平均為 0 且與 $u$ 的雜訊獨立，

$$
\begin{aligned}
\E\|f(u)-g_2(y)\|^2
&=\E\|f(u)-x_1-\delta\|^2+m\sigma^2\\
&=\E\|f(u)-x_1\|^2-2\,\E\langle f(u)-x_1,\delta\rangle+\E\|\delta\|^2+m\sigma^2 .
\end{aligned}
$$

$\delta=0$ 時就是 Noise2Noise。$\delta\ne0$ 時，最佳解是 $f^*(u)=\E[x_1+\delta\mid u]=\E[g_2(x)\mid u]$，也就是「鄰居的訊號」。挑到哪個鄰居是隨機的，所以網路學到幾個鄰居的平均，結果過度平滑。
:::

正則項用來補回 $\delta$。理想的去雜訊器滿足 $f(g_1(y))\approx g_1(x)$、$f(y)\approx x$，因此

$$
\E\big[f(g_1(y))-g_2(y)\big]\approx g_1(x)-g_2(x)\approx g_1(f(y))-g_2(f(y)).
$$

把兩邊的差當成懲罰，完整的損失是

$$
\|f(g_1(y))-g_2(y)\|^2+\gamma\,\big\|f(g_1(y))-g_2(y)-\{g_1(f(y))-g_2(f(y))\}\big\|^2 ,
$$

大括號內不傳梯度。這裡的 $\gamma$ 是正則項權重，與其他頁的 $\gamma$ 無關。固定大括號內的值 $D$，兩個平方項合起來等於把目標換成 $g_2(y)+\frac{\gamma}{1+\gamma}D$，也就是用目前的去雜訊結果，把鄰居的訊號差補回去一部分。

{{fig nei2nei | 線性濾波器的 Neighbor2Neighbor。左：在訓練用的小圖上評估，參考做法是有乾淨目標的同一種濾波器。右：把學到的濾波器用到原圖，參考做法是 Noise2Noise。1 表示和參考做法一樣好。}}

左圖符合推導。SNR 為 4 時，不加正則項的誤差是參考做法的 {{v nei2nei.hi_s0:.3f}} 倍，$\gamma={{v nei2nei.hi_sg}}$ 降到 {{v nei2nei.hi_sb:.3f}} 倍。$\gamma$ 太大則會把去雜訊結果裡殘留的雜訊也加進目標。SNR 為 0.25 時，$\delta$ 遠小於雜訊，正則項幾乎沒有作用。

右圖的趨勢不同，$\gamma=0$ 反而最好。小圖的像素間距是原圖的兩倍，在小圖上學到的濾波器搬回原圖就太窄；正則項讓它更銳利，差距更大。這是固定大小的線性濾波器特有的問題，深度網路可以依影像內容調整，不能直接類推。它提醒的是：$\gamma$ 要在實際使用的尺度上選。

{{run nei2nei | 子取樣、正則項與兩種尺度的評估}}

## 雜訊模型寫錯的代價 {#noise}

另一條路是監督式學習：用模擬的乾淨影像加上雜訊，做成訓練對。這時關鍵變成雜訊像不像真的。

看逐頻率的線性去雜訊器。訊號功率譜為 $S$，真實雜訊的功率譜為 $P$，訓練時卻用了 $P'$。訓練學到 $w'=S/(S+P')$，最佳的是 $w^*=S/(S+P)$。

::: proof 多出來的誤差
令 $Y=X+E$ 是某個頻率的係數，$\E|X|^2=S$，$\E|E|^2=P$，$X$ 與 $E$ 不相關。對任意 $w$，

$$
w Y-X=(w-w^*)Y+(w^*Y-X).
$$

$w^*$ 滿足正規方程式 $\E[(w^*Y-X)\overline Y]=w^*(S+P)-S=0$，所以展開後交叉項為零：

$$
\E|w'Y-X|^2=\E|w^*Y-X|^2+(w'-w^*)^2(S+P).
$$

第二項不會是負的；在有訊號的頻率（$S>0$），只有 $P'=P$ 時才是零。
:::

若 $P$ 集中在低頻，用變異數相同的白雜訊訓練，低頻會去得不夠，高頻會去得太多。

{{fig mismatch | 左：訓練雜訊的形狀與強度對誤差的影響。橫軸是訓練雜訊的變異數相對於真實值的倍數。右三張：同一張測試影像，兩種訓練雜訊的結果。訓練影像來自另外三個分子。}}

用變異數相同的白雜訊訓練，誤差是 {{v mismatch.white:.3f}}；從 8 張背景小圖估計功率譜，再產生雜訊來訓練，誤差是 {{v mismatch.bg:.3f}}，和直接使用真實雜訊（{{v mismatch.orc:.3f}}）相當。逐頻率公式算出多出的誤差 {{v mismatch.th:.3f}}，模擬得到 {{v mismatch.ex:.3f}}。

紅線的最低點不在 1 倍：把白雜訊的變異數放大到 {{v mismatch.cbest:.0f}} 倍，誤差降到 {{v mismatch.wbest:.3f}}，再大又回升。原因在公式裡。$(w'-w^*)^2(S+P)$ 只有在 $S$ 不小的頻率才重要，而這裡的訊號集中在低頻，那一帶的真實雜訊是全頻平均的 {{v mismatch.plow:.1f}} 倍。所以「變異數對」不等於「有訊號的頻段對」。該放大幾倍要有真值才知道，背景小圖則直接給出答案。

{{run mismatch | 雜訊模型不符的模擬}}

這個示範的產生器只模仿二階統計。真實雜訊還可能和訊號有關、也不是常態，功率譜管不到那些。生成對抗網路（generative adversarial network，GAN）想學的是整個分布。Wasserstein GAN [@wgan] 訓練一個評分函數 $D$ 與一個產生器 $G$：

$$
\min_G\ \max_{\|D\|_{\rm Lip}\le1}\ \E_{v\sim p_{\rm real}}[D(v)]-\E_{u}[D(G(u))] ,
$$

內層的最大值等於兩個分布的 Wasserstein-1 距離。Noise-Transfer2Clean（NT2C）[@nt2c] 用它學 cryo-EM 的雜訊：

```pseudo
# NT2C(顯微照片)
用模擬的乾淨影像加簡單雜訊，訓練粗略的去雜訊網路 f0
用 f0 提高對比，找出沒有粒子的背景小圖 v_1..v_m
用 v_1..v_m 訓練 GAN 產生器 G
for 每張模擬的乾淨影像 s
    v ← G(隨機向量)
    依對比決定係數，把 v 與 s 重新加權，合成含雜訊的影像 y
    加入訓練對 (y, s)
用全部訓練對訓練最後的去雜訊網路 f
return f
```

背景小圖混進粒子，產生器就會把訊號當雜訊學走，所以第二步的挑選很要緊。另外，乾淨影像 $s$ 來自哪些結構，決定了網路的先驗，下一節會看到這件事的影響。

### 轉成 JPEG 損失多少 {#jpeg}

顯微照片以 32 位元浮點存成 MRC，檔案很大。轉成 8 位元再壓成 JPEG，會多出量化誤差。雜訊在這裡反而有好處。

::: proof 雜訊讓量化誤差平均後消失
以步長 $\Delta$ 量化 $Q(c)=\Delta\operatorname{round}(c/\Delta)$。$Q(c)-c$ 是週期 $\Delta$ 的鋸齒函數，Fourier 級數是

$$
Q(c)-c=\sum_{m\ge1}\frac{(-1)^m\Delta}{\pi m}\sin\frac{2\pi mc}{\Delta} .
$$

令 $c=\theta+e$，$e\sim N(0,\sigma^2)$。由 $\E e^{i\omega e}=e^{-\omega^2\sigma^2/2}$，

$$
\E[Q(\theta+e)]-\theta=\sum_{m\ge1}\frac{(-1)^m\Delta}{\pi m}\,e^{-2\pi^2m^2\sigma^2/\Delta^2}\sin\frac{2\pi m\theta}{\Delta} .
$$

$\sigma=\Delta/2$ 時，第一項的係數已縮到 $e^{-\pi^2/2}\approx0.007$。偏差幾乎消失，剩下的只有大約 $\Delta^2/12$ 的額外變異數，會和雜訊一起被平均掉。
:::

8 位元量化若涵蓋 $\pm4\sigma$，步長是 $8\sigma/255$，額外變異數只有 $\sigma^2$ 的 $(8/255)^2/12\approx8\times10^{-5}$。JPEG 在離散餘弦轉換的係數上量化，高頻的步長較大；步長遠大於雜訊時，係數全被歸零，上面的好處就沒了。

{{fig jpeg | 模擬的顯微照片，每類約 {{v jpeg.n}} 張粒子影像，依已知位置與類別平均。左：平均影像對真值的 FRC。右：檔案大小與平均影像的誤差。}}

{{out jpeg}}

品質 95 的 JPEG 已把檔案縮到浮點檔的 {{v jpeg.r95:.0f}}%，平均影像的誤差幾乎不變。品質 20 的誤差看起來最小，是假象：高頻係數全被歸零，等於做了低通濾波，連雜訊一起刪掉；左圖的 FRC 在頻率 0.3 以上明顯低於其他曲線，訊號也少了。真實資料也有同樣的結論：[-@eng2019] 對已對齊加總的影片做失真壓縮，檔案減少 90–95%，仍可重建到優於 2 Å 的密度圖；作者同時說明，不建議拿它當典藏格式。

{{run jpeg | 量化、JPEG 與粒子平均}}

## 先去雜訊再平均，會發生什麼 {#avg}

單粒子分析靠平均大量影像得到高解析度。去雜訊是收縮：把沒把握的成分往先驗拉。單看一張，誤差變小；很多張一起用，被拉掉的部分不會因為平均而回來。

::: proof 偏差不隨張數消失
令 $\widehat x_i=f(y_i)$，$y_i=x+\varepsilon_i$ 獨立同分布，$b(x)=\E f(x+\varepsilon)-x$，$v=\tr\Cov f(y_i)$。則

$$
\E\Big\|\frac1n\sum_i\widehat x_i-x\Big\|^2=\|b(x)\|^2+\frac vn .
$$

張數只壓低第二項。直接平均的 $b=0$，誤差是 $d\sigma^2/n$，一路降到零。
:::

$b(x)$ 長什麼樣子，要看 $f$ 是哪一種函數。

**線性且平移不變。** 逐頻率乘上 $w(k)$，去雜訊與平均可以交換：$\frac1n\sum_if(y_i)=f(\bar y)$。資訊沒有丟，只是濾波的強度不對。單張影像的 Wiener 權重是 $S/(S+\sigma^2)$，平均影像該用的是 $S/(S+\sigma^2/n)$。只要 $w(k)$ 不為零，除回去就能復原。

**非線性。** $\E f(x+\varepsilon)\ne f(\E y)$，偏差隨影像內容而變。以軟門檻 $\eta_\lambda(c)=\operatorname{sign}(c)(|c|-\lambda)_+$ 為例，$c=\theta+\sigma z$、$z\sim N(0,1)$。因為 $\eta_\lambda'(c)=\mathbf 1\{|c|>\lambda\}$，

$$
\frac{d}{d\theta}\E\,\eta_\lambda(\theta+\sigma z)=\Pr(|\theta+\sigma z|>\lambda),
$$

在 $\theta=0$ 附近的斜率是 $2\Phi(-\lambda/\sigma)$。$\lambda=3\sigma$ 時只剩 0.0027，小係數等於被刪掉；大係數則只少了 $\lambda$。同一個頻率裡，強弱成分的縮放倍率不同，任何逐頻率的校正都補不回來。

**有學來的先驗。** $f$ 近似後驗平均 $\E[x\mid y]$，先驗來自訓練影像。訊號弱的方向會被先驗的內容取代。

### 分半相關為什麼會虛高 {#fsc}

Fourier 殼層相關（Fourier shell correlation，FSC；二維時叫 Fourier 環相關，FRC）比較兩半資料的平均，見[[resolution]]。令 $T=\E f(y)$，兩半的平均是 $T+e_1$ 與 $T+e_2$，$e_1,e_2$ 不相關。某一環的相關近似

$$
\mathrm{FRC}_{\rm half}\approx\frac{|T|^2}{|T|^2+|e|^2},\qquad
\mathrm{FRC}_{\rm true}\approx\frac{\langle T,x\rangle}{|T|\,|x|}\ \ (n\to\infty).
$$ (eq:frc)

分半相關只問兩半像不像，不問 $T$ 是不是 $x$。同一個去雜訊器把相同的偏差放進兩半，$|e|$ 又被它壓小，分半相關就會接近 1。兩半資料互相獨立這個前提，在共用同一個去雜訊器時已經不成立。

下面在相同條件下比較四種做法：同一批影像（SNR 0.1、每個方向 2,000 張）、角度已知，最後都用真值算出最好的逐環倍率來修正振幅。

{{fig average | 左：兩半平均影像的 FRC。中：平均影像對真值的 FRC。右：修正前的振幅。藍線與灰線在前兩張圖完全重合。}}

{{fig average-img | 同一個方向，修正振幅之後的平均影像。}}

{{out average}}

- 逐張 Wiener 濾波後再平均，修正前誤差是 {{v average.wie_e0:.3f}}，直接平均是 {{v average.raw_e0:.3f}}。修正振幅後兩者相同，FRC 也完全相同，和前面的推導一致。
- 小波軟門檻的誤差修正後仍有 {{v average.wav_e1:.3f}}，是直接平均的數十倍。頻率 {{v average.f30:.2f}} 處，分半 FRC 是 {{v average.wav_h30:.2f}}，對真值只有 {{v average.wav_t30:.2f}}。
- 以別的分子當先驗，影像看起來最像粒子。分半 FRC 在全部頻率都接近 1，對真值的 FRC 卻在 {{v average.pri_t:.2f}} 就掉到 0.5 以下，直接平均是 {{v average.raw_t:.2f}}。

{{run average | 四種做法的比較}}

三維的情形相同。下面把 1,600 張投影交給 RELION {{v recon3d.ver}} 的 `relion_reconstruct`，姿態都用真值，只換粒子影像。

{{fig recon3d | 三維重建的中央切面（已修正振幅）與 FSC。}}

{{out recon3d}}

小波去雜訊的密度圖糊成一團。用別的分子當先驗時，分半 FSC 到頻率 {{v recon3d.pri_h:.2f}} 才降到 0.143，原始粒子是 {{v recon3d.raw_h:.2f}}；對真值的 FSC 則兩者相同。所以最後的重建用原始粒子最好，去雜訊影像留給前面的決策。

{{run recon3d | 用 RELION 重建三組粒子}}

::: detail CTF 逐張不同時，連線性濾波也有代價
第 $i$ 張影像在某頻率是 $Y_i=H_iX+E_i$，$\Var E_i=\sigma^2$。加權平均 $\sum_iw_iY_i$ 的訊雜比是

$$
\frac{(\sum_iw_iH_i)^2S}{\sigma^2\sum_iw_i^2}\ \le\ \frac S{\sigma^2}\sum_iH_i^2 ,
$$

由 Cauchy–Schwarz，等號在 $w_i\propto H_i$ 成立，這就是[[reconstruction]]的做法。逐張 Wiener 的權重是 $w_i=H_iS/(H_i^2S+\sigma^2)$。$S\ll\sigma^2$ 時分母近似常數，$w_i\propto H_i$，幾乎不損失訊雜比，只損失振幅；$S\gg\sigma^2$ 時 $w_i\approx1/H_i$，會放大 CTF 零點附近的影像。

{{fig ctf_weight | 400 張不同離焦的影像，逐張 Wiener 後平均的效率與剩下的振幅。}}

單張訊雜比 0.1 時效率是 {{v ctf_weight.e01:.3f}}，振幅只剩 {{v ctf_weight.a01:.2f}}；訊雜比 10 時效率降到 {{v ctf_weight.e10:.2f}}。粒子影像的高頻屬於前者。
:::

### 該用在決策，還是用在平均 {#use}

分類、對齊與挑粒子是決策：每張影像單獨判斷一次，降低單張的誤差有直接好處。重建是平均，需要的是不偏。由此可以這樣分工：去雜訊影像用來決定類別與角度，原始影像用來平均。MScale 的作者 [@mscale2023] 就是把去雜訊粒子用在類別與角度估計，並校正去雜訊造成的振幅失真。

{{fig classify | 六個類別、1,200 張影像，$k$-means 分類，四次重複的平均。左：正確率。右：類別平均的誤差。}}

SNR 為 0.045 時，正確率從 {{v classify.a0_2:.2f}} 升到 {{v classify.a1_2:.2f}}，用原始影像平均的誤差隨之從 {{v classify.e0_2:.2f}} 降到 {{v classify.e1_2:.2f}}。SNR 為 0.1 時，同樣的分類結果，改拿去雜訊影像來平均，誤差從 {{v classify.e1_4:.3f}} 變成 {{v classify.e2_4:.3f}}。SNR 低到 0.03 以下時，去雜訊影像的平均反而略好，因為這時每類的雜訊還很大，收縮有用；收縮更適合放在平均之後做。

影像已對齊時，去雜訊帶給分類的好處，主要是[[dimension_reduction]]說的那一件事：把距離裡的高頻雜訊拿掉。

{{run classify | 分類與平均分開比較}}

## 三本論文的結果 {#thesis}

### 自監督方法已經追上傳統方法

[-@yang2023ssl] 在 70S 核糖體影像上，用峰值訊雜比（peak signal-to-noise ratio，PSNR）與結構相似度（structural similarity，SSIM）比較四種自監督方法，並逐一調整超參數。摘要的結論是：不需要知道雜訊水準、不需要乾淨影像，也不需要成對影像，就能完成去雜訊；結果與小波、總變差、BM3D 等傳統方法相近，甚至超越。論文把真實資料與下游任務列為未來工作。

雜訊逐像素獨立時，就符合[[#blind]]的條件。搬到真實影像時，要先檢查雜訊是否相關；有相關時可以改用 Noise2Noise，把影片的影格分成兩半就有兩份觀測。

### 雜訊越像真的，去得越乾淨

[-@chiang2024denoise] 以 NT2C 的流程為基礎，用 Wasserstein GAN 合成雜訊，再訓練卷積網路，並把 GAN 的有無與 MRC、JPEG 兩種格式交叉比較。摘要的結論有兩點：和以加性高斯雜訊為基礎的做法相比，去雜訊後影像的訊雜比提高；轉成 JPEG 大幅降低儲存量，去雜訊結果仍維持良好。

第一點對應[[#noise]]的失配公式，第二點對應量化的推導。訊雜比量的是對比；高頻結構怎麼評估，由下一本論文接手。

### 放進流程之後

[-@zheng2025denoise] 用 NT2C 與 Topaz-Denoise 兩種去雜訊，加上 MScale 恢復高頻，在三條流程中評估：

| 流程 | 主要依賴的頻段 | 摘要報告的結果 |
|---|---|---|
| 同質重建 | 高頻 | 傳統流程的密度圖嚴重破碎；改良流程較合理，但模型對密度圖的 FSC 仍不理想 |
| 二維分類，篩選粒子後重建 | 中頻 | 去雜訊並校正後的粒子，重建解析度與原始粒子接近 |
| 粒子挑選，之後重建 | 低頻 | 與在原始影像上挑選的結果相當 |

三列的次序和[[#use]]的分工一致：越靠近決策的步驟，去雜訊影像越適合。改良流程校正了振幅，在二維分類與粒子挑選都達到和原始影像接近的重建結果，同質重建的密度圖也比傳統流程合理。

這本論文同時計算了兩半的 FSC 與模型對密度圖的 FSC。由式 [[eq:frc]]，前者察覺不到共用的偏差，所以判斷好壞要看後者。Topaz-Denoise 的作者也提醒，去雜訊粒子不應該直接拿來重建，理由是重建軟體假設的雜訊分布和去雜訊後的影像不符，而且可能帶有模型憑空加上的內容 [@topazdenoise]。

## 未來方向 {#limits}

- **更多資料集。** 鄭巧盈的流程已經把三個步驟都接起來，下一步是換幾種蛋白與不同的離焦重做，看分工的結論是否一致。
- **真實雜訊的相關。** 把[[preprocessing]]估到的雜訊頻譜放進訓練，就能同時處理相關與強度差異。
- **量測先驗留下的痕跡。** 用保留在訓練之外的結構測試，逐頻率比較訊號保留多少，可以知道網路在哪些頻段可信。
- **和分類一起訓練。** 去雜訊的目標目前是逐像素誤差。直接以分類或角度的準確度當目標，更貼近它在流程中的用途。

本頁的模擬使用已知姿態、小影像與輕量模型，用來檢查推導；把濾波器換成 U-Net，就能沿用同一套比較方式。

::: key 這一頁的重點
- 去雜訊的自監督方法都在處理同一項 $\E\langle f(y),\varepsilon\rangle$：讓它為零、給上界，或直接算出來。
- Noise2Noise 只需要兩份雜訊獨立且平均為 0；blind-spot 還需要雜訊逐像素條件獨立，相關時會把雜訊學回來。
- 雜訊模型寫錯，每個頻率多出的誤差是 $(w'-w^*)^2(S+P)$。要對的是有訊號那幾個頻段的雜訊功率，不只是總變異數。
- 去雜訊最適合輔助分類、角度與挑粒子的決策；最後的平均用原始影像，兩者的優點都保留。
- 平均能降低變異數，消不掉偏差。線性濾波的振幅可以校正，非線性或帶先驗的去雜訊則不行。
- 評估去雜訊時，看對獨立參考的 FSC；分半 FSC 會虛高。
:::

往主線走，雜訊的來源與顯微照片的處理在[[preprocessing]]，粒子挑選在[[particle_picking]]，收縮與 SURE 在[[dimension_reduction]]，角度估計與重建的迴圈在[[refinement]]，FSC 的統計性質在[[resolution]]。
