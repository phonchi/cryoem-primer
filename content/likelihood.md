---
title: 概似、白化與模板比對的統計基礎
short: 概似與模板比對
subtitle: 把「這張影像像不像那個模板」寫成機率，就知道該怎麼量距離、門檻設在哪裡、姿態最多能估到多準。
formula: $T=\dfrac{s\T\Sigma_\varepsilon^{-1}y}{\sqrt{s\T\Sigma_\varepsilon^{-1}s}}$
card: 高斯概似、有色雜訊與白化、功率譜估計、匹配濾波、極值與多重比較、姿態精度的 Cramér–Rao 下界。
---
從挑粒子、二維對齊到三維精修，程式反覆做同一件事：拿一張影像和一個模板相比，給一個分數，再依分數做決定。分數可以是互相關、平方距離或概似。它們看起來相近，有時選出同一個答案，有時差很多。

這一章假設模板已知，把比對寫成統計問題。先由雜訊的分布推出該用的距離，再問三件事：分數多高才算有粒子、姿態可以估得多準、幾種常見分數何時等價。模板未知時要一邊估模板一邊比對，那是[[em_inference]]的主題。

全章的模型是[[image_formation]]的簡化版。第 $i$ 張觀測影像排成向量 $y\in\R^d$，

$$
y=s_\phi+\varepsilon,\qquad \varepsilon\sim N(0,\Sigma_\varepsilon),\qquad s_\phi=HT_tP_RV ,
$$ (eq:model)

$\phi=(R,t)$ 是姿態，$s_\phi$ 是這個姿態下的預測影像，也就是模板。$H$ 是已知的對比轉換函數（contrast transfer function，CTF）。需要的機率工具整理在[[prereq_stats]]。

## 從雜訊分布到距離 {#gauss}

先假設雜訊是白的：每個像素獨立，變異數都是 $\sigma^2$。給定姿態，像素值的機率密度是 $d$ 個常態密度相乘，

$$
\begin{aligned}
p(y\mid\phi)&=\prod_{j=1}^d\frac1{\sqrt{2\pi\sigma^2}}\exp\Big\{-\frac{(y_j-s_{\phi,j})^2}{2\sigma^2}\Big\}\\
&=(2\pi\sigma^2)^{-d/2}\exp\Big\{-\frac{\|y-s_\phi\|^2}{2\sigma^2}\Big\} .
\end{aligned}
$$

固定觀測到的 $y$，把右邊看成 $\phi$ 的函數，就是概似（likelihood）。取對數，

$$
\log p(y\mid\phi)=-\frac d2\log(2\pi\sigma^2)-\frac1{2\sigma^2}\|y-s_\phi\|^2 .
$$ (eq:loglik)

第一項與 $\phi$ 無關，所以最大概似的姿態就是平方距離最小的姿態。這是最小平方法出現的理由，也說明了它的前提：各像素獨立、變異數相同、常態。三個條件少一個，平方距離最小就不一定是概似最大。

### 差距要除以 $2\sigma^2$ 才有意義

比較兩個候選姿態 A 與 B。若先驗沒有偏好，貝氏定理給出後驗機率的比

$$
\frac{p(A\mid y)}{p(B\mid y)}=\exp\Big\{\frac{\|y-s_B\|^2-\|y-s_A\|^2}{2\sigma^2}\Big\} .
$$ (eq:ratio)

假設 A 的平方殘差是 10，B 是 12。$\sigma^2=1$ 時，A 的機率是 $1/(1+e^{-1})=0.73$；$\sigma^2=4$ 時只有 $1/(1+e^{-1/4})=0.56$。同樣差 2，雜訊大的時候幾乎不能說明什麼。只回報最高分的程式在兩種情況下都會選 A，看不出把握程度不同。

式 [[eq:ratio]] 也說明高維的影像為什麼容易產生過度自信。平方殘差的差距要把所有像素的貢獻加起來，而像素數 $d$ 可達上萬，只要 $\sigma^2$ 低估一點，指數上的數字就會放大很多，後驗機率跟著擠到某一個姿態上。

### 雜訊大小也可以估

若 $\sigma^2$ 未知，把式 [[eq:loglik]] 對 $\sigma^2$ 微分，

$$
-\frac d{2\sigma^2}+\frac{\|y-s_\phi\|^2}{2\sigma^4}=0\quad\Rightarrow\quad
\widehat\sigma^2=\frac{\|y-s_\phi\|^2}d .
$$

代回去，對數概似變成 $-\frac d2\log\|y-s_\phi\|^2$ 加常數，對同一張影像選姿態的結果不變。但若不同候選使用不同的 $\sigma^2$，式 [[eq:loglik]] 的第一項就不能省略，否則只要把 $\sigma^2$ 調大，任何模型的殘差項都會變小。

### 候選有多容易混淆

假設真正的姿態是 A，可以直接算出最小平方法誤選 B 的機率。令 $\delta=s_B-s_A$，

::: proof 兩個候選的混淆機率
真相是 A，所以 $y-s_A=\varepsilon$，$y-s_B=\varepsilon-\delta$。選到 B 的條件是

$$
\begin{aligned}
\|\varepsilon-\delta\|^2&<\|\varepsilon\|^2\\
-2\delta\T\varepsilon+\|\delta\|^2&<0\\
\delta\T\varepsilon&>\tfrac12\|\delta\|^2 .
\end{aligned}
$$

白雜訊下，$\delta\T\varepsilon\sim N(0,\sigma^2\|\delta\|^2)$，標準化後

$$
\Pr(\text{選 B}\mid A)=\Pr\Big(Z>\frac{\|\delta\|}{2\sigma}\Big)=\Phi\Big(-\frac{\|\delta\|}{2\sigma}\Big),\qquad Z\sim N(0,1) .
$$

若雜訊共變異數其實是 $\Sigma_\varepsilon$，但仍用普通平方距離，則 $\delta\T\varepsilon\sim N(0,\delta\T\Sigma_\varepsilon\delta)$，

$$
\Pr(\text{選 B}\mid A)=\Phi\Big(-\frac{\|\delta\|^2}{2\sqrt{\delta\T\Sigma_\varepsilon\delta}}\Big).
$$
:::

$$
\Pr(\text{選錯})=\Phi\Big(-\frac{\|\delta\|}{2\sigma}\Big) .
$$ (eq:pair)

重要的是兩個模板**相差**多少，不是模板本身多亮。兩個投影方向若只在高頻有差別，影像整體的訊雜比再高，也要靠高頻的那一點能量來分辨。

## 有色雜訊與白化 {#whiten}

真實影像的雜訊不是白的。冰層與支撐膜的散射集中在低頻，偵測器的響應又讓高頻衰減，相鄰像素因此彼此相關。概似改成

$$
-2\log p(y\mid\phi)=(y-s_\phi)\T\Sigma_\varepsilon^{-1}(y-s_\phi)+\log\det\Sigma_\varepsilon+d\log2\pi .
$$ (eq:color)

第一項是 Mahalanobis 距離的平方。用兩個像素看它的作用：雜訊變異數分別是 1 和 9，候選 A 的殘差是 $(2,0)$，候選 B 是 $(0,3)$。普通平方距離是 4 對 9，A 較好；除以變異數之後是 4 對 1，B 較好。第二個像素差 3 只是一個標準差，第一個像素差 2 已經是兩個標準差。

{{concept whiten | 上面的兩像素例子。白化把雜訊的橢圓變成圓，之後就能直接比長短。}}

取任何滿足 $W\Sigma_\varepsilon W\T=I$ 的方陣，例如 $W=\Sigma_\varepsilon^{-1/2}$，則

$$
(y-s)\T\Sigma_\varepsilon^{-1}(y-s)=\|Wy-Ws\|^2 .
$$

這就是白化（whitening）：先把影像**和模板**都乘上 $W$，之後照白雜訊的方法處理。只白化影像而忘了模板，等於拿濾波後的影像和未濾波的模板比較。

### 為什麼在 Fourier 空間做

$\Sigma_\varepsilon$ 有 $d^2$ 個元素，$d=16{,}384$ 時是 $2.7\times10^8$ 個，直接求反矩陣並不實際。平移不變性可以把它化簡成 $d$ 個數。

平移不變的意思是，兩個像素的共變異數只跟相對位置有關：$\Cov(\varepsilon_a,\varepsilon_b)=c(a-b)$。再假設影像邊界是週期的，$a-b$ 取模 $L$。這樣的矩陣叫循環矩陣（circulant matrix）。

::: proof 平移不變的共變異數被 DFT 對角化
先看一維，像素 $a,b\in\{0,\dots,L-1\}$，$\Sigma_{ab}=c\big((a-b)\bmod L\big)$。取離散 Fourier 轉換（discrete Fourier transform，DFT）的基底向量

$$
f_k(b)=\frac1{\sqrt L}e^{2\pi ikb/L},\qquad k=0,\dots,L-1 .
$$

乘上 $\Sigma$，再令 $m=a-b$ 做變數變換：

$$
\begin{aligned}
(\Sigma f_k)(a)&=\sum_{b=0}^{L-1}c(a-b)\,\frac1{\sqrt L}e^{2\pi ikb/L}\\
&=\sum_{m=0}^{L-1}c(m)\,\frac1{\sqrt L}e^{2\pi ik(a-m)/L}\\
&=\Big[\sum_{m=0}^{L-1}c(m)e^{-2\pi ikm/L}\Big]f_k(a) .
\end{aligned}
$$

第二行用到 $c$ 與指數函數都以 $L$ 為週期，所以變數變換後的加總範圍不變。中括號與 $a$ 無關，因此 $f_k$ 是特徵向量，特徵值是

$$
\sigma^2(k)=\sum_{m=0}^{L-1}c(m)e^{-2\pi ikm/L}.
$$

令 $F$ 是單位化的 DFT 矩陣，$(Fx)_k=f_k^*x$。則 $F\Sigma F^*=\diag(\sigma^2(k))$，也就是

$$
\E\big[(F\varepsilon)_k\overline{(F\varepsilon)_l}\big]=\sigma^2(k)\,\mathbf 1\{k=l\} .
$$

不同頻率不相關。常態變數的不相關等於獨立，只有共軛對稱的一對頻率 $k$ 與 $-k$ 帶著同一份資訊。二維影像把 $k,m,a$ 換成兩個分量，證明逐字相同。
:::

$\sigma^2(k)$ 是雜訊的功率譜（power spectral density），也就是自共變異數 $c$ 的 Fourier 轉換。這個關係常以 Wiener–Khinchin 定理稱呼。現在式 [[eq:color]] 的二次式變成單純的加權和。以大寫表示單位化的 DFT，

$$
(y-s)\T\Sigma_\varepsilon^{-1}(y-s)=\sum_k\frac{|Y_k-S_k|^2}{\sigma^2(k)} ,
$$ (eq:wfourier)

白化就是把每個頻率除以 $\sigma(k)$。計算量從 $O(d^3)$ 降到一次 FFT 的 $O(d\log d)$。

兩個假設在實際影像上只近似成立。邊界不是週期的，所以裁切會造成[[#psd]]要談的洩漏；冰的厚度會變，所以功率譜通常逐張顯微照片、甚至逐區域估計。

### 白化帶來多少好處

對兩個候選的混淆機率，普通平方距離的分母是 $\sqrt{\delta\T\Sigma_\varepsilon\delta}$，白化後相當於用 $\|W\delta\|$ 代入式 [[eq:pair]]。由 Cauchy–Schwarz 不等式，

$$
\|\delta\|^4=\big\langle\Sigma_\varepsilon^{1/2}\delta,\ \Sigma_\varepsilon^{-1/2}\delta\big\rangle^2\le(\delta\T\Sigma_\varepsilon\delta)(\delta\T\Sigma_\varepsilon^{-1}\delta)
\ \Rightarrow\ \frac{\|\delta\|^2}{\sqrt{\delta\T\Sigma_\varepsilon\delta}}\le\sqrt{\delta\T\Sigma_\varepsilon^{-1}\delta} .
$$

白化永遠不會比較差，等號只在 $\delta$ 的能量全落在雜訊大小相同的頻率時成立。

{{fig whiten | 模板 A 與旋轉 0.2 弧度的 B。最右圖：兩個候選的差異（藍）在中低頻最大，那裡的雜訊（橘）也比較強；白化後雜訊在每個頻率都是 1（灰）。}}

{{out whiten}}

這個例子中，選對的比例由 {{v whiten.raw:.3f}} 升到 {{v whiten.wht:.3f}}，和公式預測的 {{v whiten.p_r:.3f}}、{{v whiten.p_w:.3f}} 相符。差距不大，因為 A 與 B 的差異本來就集中在一小段頻率。若差異分散在雜訊很不一樣的頻率，白化的好處會更明顯。[-@rickgauer2017] 在顯微照片中偵測單一蛋白質時，背景裡有其他蛋白質，模擬顯示白化濾波器與高頻資訊都不可缺。

白化後，影像中的粒子變淡，肉眼看起來比較差。這很正常：眼睛依賴的低頻被壓低了，統計上的資訊卻沒有少，因為 $W$ 可逆。

{{run whiten | 白化與混淆機率}}

## 估計雜訊功率譜 {#psd}

$\sigma^2(k)$ 要從資料估。最直接的做法是取一塊只有雜訊的影像，算它的 Fourier 係數平方，稱為週期圖（periodogram）：

$$
I(k)=\frac1d\Big|\sum_ay_ae^{-2\pi ik\cdot a/L}\Big|^2 .
$$

它有兩個問題。一個是變異很大，而且不會因為影像變大而改善；另一個是有限視窗造成的偏差。

### 變異：單一頻率永遠估不準

::: proof 週期圖服從指數分布
設雜訊為週期平穩的常態雜訊。$k$ 不等於 $-k$ 時，$Y_k=A+iB$。由 $\E[Y_kY_k]=\E[Y_k\overline{Y_{-k}}]=0$（$k\ne-k$ 是不同頻率）展開得

$$
\E[A^2]-\E[B^2]+2i\,\E[AB]=0 ,
$$

所以 $A,B$ 不相關、變異數相同；加上 $\E|Y_k|^2=\sigma^2(k)$，兩者各為 $\sigma^2(k)/2$，而且是獨立的常態變數。於是

$$
\frac{2I(k)}{\sigma^2(k)}=\frac{A^2+B^2}{\sigma^2(k)/2}\sim\chi^2_2 .
$$

自由度 2 的卡方分布平均為 2、變異數為 4，因此

$$
\E I(k)=\sigma^2(k),\qquad\Var I(k)=\frac{\sigma^4(k)}4\cdot4=\sigma^4(k) .
$$

$I(k)$ 服從平均為 $\sigma^2(k)$ 的指數分布。
:::

標準差和平均值一樣大。影像放大四倍，得到的是更密的頻率點，每一點仍然同樣不準。改善的辦法只有平均。

- **平均多張週期圖。** 分別算出 $M$ 塊獨立影像的週期圖再取平均，相對標準差降為 $1/\sqrt M$。
- **對環平均。** 若雜訊沒有方向性，半徑相同的頻率共用一個 $\sigma^2(\lvert k\rvert)$。半徑 $r$ 個頻率單位的環約有 $2\pi r$ 個點，共軛對稱讓獨立的只剩一半，相對標準差約 $1/\sqrt{\pi rM}$。低頻的環點數少，估得最差。
- **對重疊小塊平均。** 把一張顯微照片切成重疊的小塊，加窗後平均週期圖，是 Welch 的方法 [@welch1967]，犧牲頻率解析度換取穩定。

### 偏差：視窗把強的頻率漏到弱的地方

從大畫面裁出 $L$ 個像素，等於乘上一個方框。方框以外的相關被切掉了。

::: proof 期望週期圖與視窗
一維、平均為 0 的平穩過程，$\Cov(y_a,y_b)=c(a-b)$，不假設週期。加上視窗 $w_a$，

$$
I_w(k)=\frac{\big|\sum_aw_ay_ae^{-2\pi ika/L}\big|^2}{\sum_aw_a^2} .
$$

展開平方並取期望值，令 $m=a-b$：

$$
\begin{aligned}
\E I_w(k)&=\frac1{\sum_aw_a^2}\sum_{a,b}w_aw_b\,c(a-b)e^{-2\pi ik(a-b)/L}\\
&=\sum_{m=-(L-1)}^{L-1}\underbrace{\frac{\sum_aw_aw_{a-m}}{\sum_aw_a^2}}_{q(m)}\,c(m)\,e^{-2\pi ikm/L} .
\end{aligned}
$$

真正的功率譜是 $q\equiv1$ 且對所有 $m$ 加總。乘上 $q(m)$，在 Fourier 空間就是和 $q$ 的 Fourier 轉換做卷積，所以期望值是附近頻率的加權平均。

矩形視窗 $w_a=1$ 時，$q(m)=1-|m|/L$，它的轉換是 Fejér 核

$$
\frac1L\Big(\frac{\sin\pi Lf}{\sin\pi f}\Big)^2 ,
$$

旁瓣只以 $1/f^2$ 的速度下降。Hann 視窗在兩端平滑降到 0，旁瓣低得多。
:::

雜訊低頻很強，方框的旁瓣會把低頻的能量漏到中高頻。下圖的真實功率譜下降得很快，用 $48\times48$ 的小塊估計。

{{fig psd | 左：單張週期圖上下跳動，400 張平均才平滑。中：單一頻率的週期圖服從指數分布。右：直接裁切在中頻高估，和理論期望一致；加 Hann 視窗後接近真值。}}

{{out psd}}

單張週期圖在固定頻率上的標準差與平均值之比是 {{v psd.cv:.2f}}，和理論的 1 相符。頻率 {{v psd.khi:.2f}} 週期／像素附近，直接裁切的估計是真值的 {{v psd.box:.2f}} 倍（公式預測 {{v psd.pred:.2f}} 倍），Hann 視窗是 {{v psd.hann:.2f}} 倍。平均再多張影像也只會降低變異，這個偏差會留著。

{{run psd | 週期圖的變異與偏差}}

### 哪些像素可以當雜訊

粒子影像的中央有訊號。常見做法是在粒子外圍取像素。ASPIRE 的 `WhiteNoiseEstimator` 與 `AnisotropicNoiseEstimator` 預設只用內切圓以外的四個角落，前者給一個變異數，後者給完整的二維功率譜；`src.whiten(...)` 再把濾波器接到影像管線上。下面把它們和自己寫的版本對照。

{{fig aspire_noise | 左：拿整張影像估計會把粒子算進雜訊，低頻高估。右：用估計的功率譜白化之後，真正的雜訊剩下多少功率。理想值是 1。}}

{{code aspire_noise}}

{{out aspire_noise}}

自寫版與 ASPIRE（0.14.3 版）逐頻率的相對差最大只有 {{v aspire_noise.diff:.0e}}，計算內容相同：角落遮罩、週期圖、除以遮罩的像素數、平均。整張影像的估計把粒子的低頻能量當成雜訊，白化後最低頻只剩 {{v aspire_noise.full_min:.2f}}，等於把粒子最強的訊號也壓掉。角落估計在每個頻率都接近 1，剩下幾個百分點的偏差正是上一段的視窗效應，因為四個角落也是一種形狀奇怪的視窗。

讀 ASPIRE 的程式可以學到兩個工程細節：

- `whiten` 不只處理影像，也把同一個濾波器乘進每張影像的 CTF。之後拿密度圖去算預測影像時，模板自動跟著白化。
- 這一版把功率譜陣列當濾波器求值時，頻率的兩個軸和影像相反。雜訊等向性時沒有影響。非等向性時，本機測試白化後功率譜的標準差與平均之比是 {{v aspire_noise.an_bad:.2f}}，先把陣列轉置再傳入則是 {{v aspire_noise.an_ok:.2f}}。使用套件時，拿已知答案的合成資料試一次很划算。

精修程式通常不只估一次。RELION 在每輪迭代用殘差重新估計各組影像的 $\sigma^2(\lvert k\rvert)$ [@scheres2012bayes]，因為減掉預測影像之後，中央的像素也能用，做法見[[em_inference]]。

## 有沒有粒子：匹配濾波 {#matched}

現在問第一個決策問題。模板 $s$ 完全已知，要由 $y$ 判斷

$$
H_0:\ y=\varepsilon\qquad\text{對}\qquad H_1:\ y=as+\varepsilon,\quad a>0 .
$$

檢定有兩種錯：沒有粒子卻說有（偽陽性，機率 $\alpha$），以及有粒子卻漏掉。給定 $\alpha$，檢定力（power）最高的檢定由 Neyman–Pearson 引理 [@neyman1933] 決定：把概似比大的 $y$ 收進拒絕域。

::: proof Neyman–Pearson 引理
令 $p_0,p_1$ 是兩個假設下的密度，$\psi^*(y)=\mathbf 1\{p_1(y)>\kappa p_0(y)\}$ 的顯著水準為 $\alpha$。任取另一個檢定 $\psi(y)\in[0,1]$，$\int\psi p_0\le\alpha$。

看乘積 $(\psi^*-\psi)(p_1-\kappa p_0)$。$p_1>\kappa p_0$ 時 $\psi^*=1\ge\psi$，兩個因子都非負；$p_1\le\kappa p_0$ 時 $\psi^*=0\le\psi$，兩個因子都非正。所以乘積處處非負，

$$
\begin{aligned}
0&\le\int(\psi^*-\psi)(p_1-\kappa p_0)\,dy\\
&=\Big(\int\psi^*p_1-\int\psi p_1\Big)-\kappa\Big(\alpha-\int\psi p_0\Big)\\
&\le\int\psi^*p_1-\int\psi p_1 .
\end{aligned}
$$

最後一行用到 $\kappa\ge0$ 與 $\int\psi p_0\le\alpha$。所以 $\psi^*$ 的檢定力不低於任何 $\psi$。
:::

代入高斯密度，對數概似比是

$$
\begin{aligned}
\log\frac{p_1(y)}{p_0(y)}&=-\tfrac12(y-as)\T\Sigma_\varepsilon^{-1}(y-as)+\tfrac12y\T\Sigma_\varepsilon^{-1}y\\
&=a\,s\T\Sigma_\varepsilon^{-1}y-\tfrac12a^2s\T\Sigma_\varepsilon^{-1}s .
\end{aligned}
$$ (eq:llr)

資料只透過 $s\T\Sigma_\varepsilon^{-1}y$ 出現。把它除以標準差，

$$
T=\frac{s\T\Sigma_\varepsilon^{-1}y}{\rho},\qquad \rho=\sqrt{s\T\Sigma_\varepsilon^{-1}s}=\Big(\sum_k\frac{|S_k|^2}{\sigma^2(k)}\Big)^{1/2} .
$$ (eq:mf)

$T$ 是 $y$ 的線性函數，仍是常態。$H_0$ 下平均為 0，變異數是 $s\T\Sigma_\varepsilon^{-1}\Sigma_\varepsilon\Sigma_\varepsilon^{-1}s/\rho^2=1$；$H_1$ 下平均是 $a\rho$。因此

$$
T\mid H_0\sim N(0,1),\qquad T\mid H_1\sim N(a\rho,1),\qquad \text{檢定力}=\Phi(a\rho-z_\alpha) ,
$$ (eq:power)

$z_\alpha$ 是標準常態的上 $\alpha$ 分位數。這個統計量就是匹配濾波（matched filter）[@turin1960]：影像與模板都白化後做內積，再除以白化模板的長度。$\rho$ 把訊號強度、影像大小和雜訊全部濃縮成一個數。白雜訊、模板平均為 0 時，$\rho=\|s\|/\sigma=\sqrt{d\cdot\mathrm{SNR}}$，所以 SNR 只有 0.01 的影像，只要有一萬個像素，$\rho$ 仍有 10。

拒絕域 $T>z_\alpha$ 不含 $a$。振幅 $a>0$ 未知時，同一個檢定對每個 $a$ 都是最佳的，不必先估亮度。

### 另一個角度：訊雜比最大的線性濾波

不談機率分布，也會得到同一個濾波器。任取線性統計量 $g\T y$，有訊號時的平均是 $a\,g\T s$，標準差是 $\sqrt{g\T\Sigma_\varepsilon g}$。由 Cauchy–Schwarz，

$$
\frac{(g\T s)^2}{g\T\Sigma_\varepsilon g}=\frac{\langle\Sigma_\varepsilon^{1/2}g,\Sigma_\varepsilon^{-1/2}s\rangle^2}{\|\Sigma_\varepsilon^{1/2}g\|^2}\le s\T\Sigma_\varepsilon^{-1}s=\rho^2 ,
$$

等號在 $g\propto\Sigma_\varepsilon^{-1}s$ 時成立。這個推導只用到共變異數，雜訊不是常態時，匹配濾波仍是最好的線性濾波。常態假設多給的是門檻與檢定力的精確分布。

{{fig matched | 左：匹配濾波統計量在兩種假設下的分布，黑線是理論密度，虛線是顯著水準 0.01 的門檻。右：三種濾波器的檢定力。}}

{{out matched}}

$\rho={{v matched.rho:.2f}}$ 時，理論檢定力是 {{v matched.power:.2f}}，模擬是 {{v matched.mf:.2f}}。直接用模板當濾波器，等於忘了白化，降到 {{v matched.raw:.2f}}；只留下模板較強的頻率，也只有 {{v matched.low:.2f}}。高頻的訊號雖弱，那裡的雜訊也弱，丟掉就是損失。

{{run matched | 三種濾波器的虛無分布與檢定力}}

## 亮度與雜訊大小都不知道 {#ncc-null}

實際的顯微照片中，局部的平均亮度、雜訊大小與粒子對比都會變。模型擴充成

$$
y=b\mathbf 1+as+\varepsilon,\qquad\varepsilon\sim N(0,\sigma^2I_d),
$$

$a,b,\sigma^2$ 都未知。這是簡單線性迴歸，$s$ 是解釋變數。令 $\tilde y=y-\bar y\mathbf 1$、$\tilde s=s-\bar s\mathbf 1$，樣本相關係數

$$
r=\frac{\tilde s\T\tilde y}{\|\tilde s\|\,\|\tilde y\|}
$$

正是影像處理裡的正規化互相關（normalized cross-correlation，NCC）。它的分子分母都來自同一塊影像，所以不是常態。虛無分布可以精確求出。

::: proof 正規化互相關的虛無分布
$H_0$ 下 $\tilde y$ 是白雜訊投影到「總和為 0」的 $d-1$ 維子空間 $\mathcal S$，$\tilde s\in\mathcal S$。在 $\mathcal S$ 裡取一組正交基底，第一個方向是 $\tilde s/\|\tilde s\|$，$\tilde y/\sigma$ 的座標 $g_1,\dots,g_{d-1}$ 是獨立的 $N(0,1)$。於是

$$
r=\frac{g_1}{\sqrt{g_1^2+Q}},\qquad Q=\sum_{j=2}^{d-1}g_j^2\sim\chi^2_{d-2} .
$$

由此

$$
1-r^2=\frac Q{g_1^2+Q}\quad\Rightarrow\quad\frac{r}{\sqrt{1-r^2}}=\frac{g_1}{\sqrt Q} ,
$$

$g_1$ 與 $Q$ 獨立，所以

$$
\sqrt{d-2}\,\frac r{\sqrt{1-r^2}}=\frac{g_1}{\sqrt{Q/(d-2)}}\sim t_{d-2} .
$$

$\sigma$ 在比值中消掉了，$b$ 在減去平均時消掉了。
:::

$$
\sqrt{d-2}\,\frac r{\sqrt{1-r^2}}\ \Big|\ H_0\ \sim\ t_{d-2} .
$$ (eq:nccnull)

$d$ 有幾百時 $t$ 分布和常態幾乎一樣，$r$ 的標準差約是 $1/\sqrt d$。所以 NCC 的門檻要跟著模板大小走：$23\times23$ 的模板，$r=0.15$ 已經很顯著；$8\times8$ 的模板，同樣的 $r$ 隨處可見。

scikit-image 的 `match_template` 用 FFT 計算每個位置的 $r$，局部平均與變異數由累加和快速得到；[-@roseman2003] 在電子顯微照片上用的是同樣的想法。

{{fig ncc_null | 左：純雜訊影像經 `match_template` 得到的 $r$，換算後與 $t$ 分布重合。右三張：右側的冰較厚、雜訊較大。圓圈是分數最高的六個位置。}}

{{out ncc_null}}

名目偽陽性率 0.001 的門檻，實際超過的比例是 {{v ncc_null.p3:.2f}}‰。右側的例子中，互相關前六名有 {{v ncc_null.raw}} 個是真粒子，正規化後是 {{v ncc_null.ncc}} 個，因為雜訊大的區域不再占便宜。這裡互相關用的模板已經減去平均，單純的亮度差異影響不到它；差別來自局部雜訊大小。

NCC 假設雜訊是白的。有色雜訊要先白化再做 NCC，否則有效的像素數比 $d$ 少，式 [[eq:nccnull]] 的門檻會太鬆。

{{run ncc_null | 用 match_template 驗證虛無分布}}

## 搜尋之後，最高分不再是常態 {#max}

式 [[eq:power]] 說的是「只檢定一個位置、一個角度」。實際上，粒子可以在任何位置，也可以有任何角度。程式回報的是

$$
T_{\max}=\max_{u,\omega}T(u,\omega) ,
$$

$u$ 是位置，$\omega$ 是角度。沒有粒子的影像，最大值也會很高。

::: proof 雜訊最大值的上界
設 $T_1,\dots,T_N$ 各自服從 $N(0,1)$，不需要獨立。對任何 $\lambda>0$，由 Jensen 不等式，

$$
\begin{aligned}
e^{\lambda\E\max_jT_j}&\le\E e^{\lambda\max_jT_j}=\E\max_je^{\lambda T_j}\\
&\le\sum_{j=1}^N\E e^{\lambda T_j}=Ne^{\lambda^2/2} .
\end{aligned}
$$

取對數，$\E\max_jT_j\le\dfrac{\log N}\lambda+\dfrac\lambda2$。右邊在 $\lambda=\sqrt{2\log N}$ 最小，

$$
\E\max_jT_j\le\sqrt{2\log N} .
$$

尾端機率則由聯集上界控制：

$$
\Pr\big(\max_jT_j>u\big)\le\sum_j\Pr(T_j>u)=N\{1-\Phi(u)\} .
$$
:::

要讓整張顯微照片出現任何偽陽性的機率不超過 $\alpha$，Bonferroni 門檻是 $u=z_{\alpha/N}$。門檻隨 $\sqrt{2\log N}$ 上升，很慢：$N$ 從一萬增加到一百萬，5% 門檻只從 4.42 升到 5.33。代價雖慢卻躲不掉，因為 $\rho$（乘上振幅）要到門檻，檢定力才有五成。

### 相鄰位置不是獨立的檢定

模板平滑時，相鄰兩個位置的 $T$ 幾乎相同，$N$ 個像素遠不到 $N$ 次獨立檢定，Bonferroni 就太保守。把 $T(u)$ 看成平滑的高斯隨機場，高門檻下最大值超過 $u$ 的機率約等於超過門檻的區塊數的期望值 [@worsley1996]。對週期邊界、面積 $A$ 個像素的二維搜尋，

$$
\Pr(T_{\max}>u)\approx A\,\frac{\sqrt{\det\Lambda}}{(2\pi)^{3/2}}\,u\,e^{-u^2/2},\qquad
\Lambda_{ab}=\Cov\Big(\frac{\partial T}{\partial u_a},\frac{\partial T}{\partial u_b}\Big).
$$ (eq:ec)

$\Lambda$ 可以由模板算出來。白化後的模板除以 $\rho$，變成單位向量 $e_u$，$T(u)=\langle e_u,Wy\rangle$，所以 $\Lambda_{ab}=\langle\partial_ae_u,\partial_be_u\rangle$，在 Fourier 空間是

$$
\Lambda=\frac{4\pi^2}{\rho^2}\sum_k\frac{|S_k|^2}{\sigma^2(k)}\,kk\T .
$$ (eq:lambda)

模板的高頻成分越多，$\Lambda$ 越大，等效的檢定次數也越多。同一個矩陣在[[#crb]]會再出現一次，決定位置能估得多準。

{{fig maxsearch | 左：$96\times96$ 純雜訊影像的最大值超過門檻的機率。右：控制 5% 整體錯誤率時，搜尋範圍越大，需要的 $\rho$ 越大。}}

{{out maxsearch}}

只搜位置時，5% 門檻的模擬值是 {{v maxsearch.q1:.2f}}，平滑場公式給 {{v maxsearch.t2:.2f}}，Bonferroni 給 {{v maxsearch.b1:.2f}}。{{v maxsearch.N1}} 個位置只相當於約 {{v maxsearch.n1:.0f}} 次獨立檢定。

加上 60 個角度，檢定個數變成 60 倍，模擬的門檻只升到 {{v maxsearch.q2:.2f}}。這個投影接近圓形，轉一個角度，分數變化不大。平滑場公式給 {{v maxsearch.t3:.2f}}，偏高，原因也在這裡：雜訊在某個位置得到高分時，往往同時在好幾個角度超過門檻，公式算的是超過門檻的區塊數，比「至少有一塊」的機率大。門檻更高時，兩者才會接近。

要用門檻而又不想依賴近似公式，可以直接模擬：產生同樣功率譜的純雜訊，跑同一套搜尋，記錄最大值的分布。這個做法自動考慮了模板形狀、角度間隔與內插，代價是要多跑幾百次搜尋。也可以用資料本身，把影像的 Fourier 相位隨機打亂後重搜一次，但影像裡若有粒子，打亂後的功率譜仍含粒子的能量，門檻會略為偏高。

右圖可以讀出搜尋的代價：同樣的檢定力，需要更強的訊號。只檢定一次時，$\rho=2$ 的檢定力已經超過一半。搜尋位置與角度之後，檢定力要到一半，用平滑場公式的門檻需要 $\rho\approx4.4$，用模擬的門檻約需 {{v maxsearch.q2:.1f}}。小分子的 $\rho$ 本來就小，若還要搜尋三維的所有角度，有些粒子在統計上就是偵測不到。

{{run maxsearch | 雜訊最大值與平滑場近似}}

### 一個從 SNR 到偵測的估算

把前面幾條公式接起來，可以在動手之前估計一顆粒子找不找得到。設方框是 $128\times128$ 個像素，SNR 為 0.002，雜訊已白化。

1. $\rho=\sqrt{128^2\times0.002}=5.7$。這是模板完全正確時的統計量平均值。
2. 模板有誤差時，$\rho$ 要乘上模板與真實投影的相關係數 $c$。角度差太多、CTF 不準或結構不同都會讓 $c$ 變小。設 $c=0.8$，剩下 4.6。
3. 搜尋整張顯微照片與所有角度，假設有效檢定次數是 $10^7$。Bonferroni 門檻 $z_{0.05/10^7}=5.7$。
4. 檢定力是 $\Phi(4.6-5.7)=\Phi(-1.1)\approx0.13$。

八顆裡面大約只找得到一顆。若允許每張照片有十個偽陽性，門檻可以降到 $z_{10/10^7}=4.75$，檢定力變成 $\Phi(-0.15)\approx0.44$。多出來的假粒子留給二維分類剔除。這就是挑粒子時門檻寧可放寬的統計理由。

::: proof 模板不準時，統計量少掉多少
真訊號是 $s$，使用的模板是 $\tilde s$，兩者都已白化。統計量是 $T=\tilde s\T y/\|\tilde s\|$，雜訊部分仍是 $N(0,1)$，平均則為

$$
\E T=\frac{\tilde s\T s}{\|\tilde s\|}=\|s\|\cdot\frac{\tilde s\T s}{\|\tilde s\|\,\|s\|}=\rho\,c .
$$

$c$ 是白化後的相關係數。它只看模板的形狀，模板亮度放大幾倍都沒有影響。角度偏了 $\Delta$ 時，把 $s_{\Delta}$ 展開到二階，

$$
c\approx1-\tfrac12\Delta\T\Lambda\Delta ,
$$

$\Lambda$ 是式 [[eq:lambda]] 的推廣，包含角度方向。這是因為 $\|e_{\Delta}-e_0\|^2=2(1-c)$，而左邊展開到二階是 $\Delta\T\Lambda\Delta$。搜尋網格該多密可以由此決定：想讓 $c$ 至少有 0.95，網格的最大偏差就要滿足 $\Delta\T\Lambda\Delta\le0.1$。
:::

### 控制哪一種錯誤

整體錯誤率（familywise error rate）控制的是「至少出現一個偽陽性」的機率，挑粒子時通常太嚴。挑出五萬個候選，混進幾百個雜訊，後面的二維分類會處理。這時可以改控制偽發現率（false discovery rate，FDR），也就是挑出的候選中假粒子的平均比例。方法見[[prereq_stats]]，挑粒子時的評估指標見[[particle_picking]]。

### 把整條流程串起來

{{steps pick-steps | 匹配濾波找粒子：$192\times192$ 的顯微照片，六顆粒子，有色雜訊}}

動畫的功率譜是從同一張顯微照片估的，粒子也混在裡面，但只占一小部分面積。六顆粒子全部找到，最弱的一顆分數是 {{v pick_steps.lowest:.1f}}，門檻是 {{v pick_steps.u:.2f}}。

一次 FFT 可以得到一個模板在所有位置的分數。$K$ 個投影方向、$A$ 個平面內角度，總計算量是 $O(KA\,d\log d)$，直接在實空間滑動則要 $O(KA\,d\,m)$，$m$ 是模板像素數。

{{run pick_steps | 從功率譜到粒子座標}}

::: warn 分數高只說明「像模板」
$H_1$ 寫的是「影像等於模板加雜訊」。碳膜邊緣、冰晶或聚集體既不是 $H_0$ 也不是 $H_1$，它們也可能得到高分。更麻煩的是，把純雜訊中分數高的位置剪下來平均，會得到一張像模板的圖。這個現象叫 Einstein from noise，分析見[[em_inference]]。
:::

## 姿態最多能估到多準 {#crb}

知道有粒子之後，下一個問題是位置與角度。先不管用什麼演算法，資料本身就限制了精度。這個限制是 Cramér–Rao 下界（Cramér–Rao bound，CRB）：任何不偏估計量的共變異數都不小於 Fisher 資訊矩陣的反矩陣，

$$
\Cov(\widehat\phi)\succeq I(\phi)^{-1},\qquad I(\phi)=\E\big[\nabla\log p(y\mid\phi)\,\nabla\log p(y\mid\phi)\T\big] .
$$

一般證明在[[prereq_stats]]。這裡把 $I$ 算出來。

::: proof 高斯模型的 Fisher 資訊
令 $m=s_\phi$，$\partial_a$ 表示對第 $a$ 個姿態參數微分，$\Sigma_\varepsilon$ 已知且與 $\phi$ 無關。

$$
\begin{aligned}
\log p(y\mid\phi)&=-\tfrac12(y-m)\T\Sigma_\varepsilon^{-1}(y-m)+\text{常數}\\
\partial_a\log p&=(\partial_am)\T\Sigma_\varepsilon^{-1}(y-m)=(\partial_am)\T\Sigma_\varepsilon^{-1}\varepsilon .
\end{aligned}
$$

相乘取期望值，$\E[\varepsilon\varepsilon\T]=\Sigma_\varepsilon$，

$$
I_{ab}=(\partial_am)\T\Sigma_\varepsilon^{-1}\E[\varepsilon\varepsilon\T]\Sigma_\varepsilon^{-1}(\partial_bm)=(\partial_am)\T\Sigma_\varepsilon^{-1}(\partial_bm) .
$$
:::

$$
I_{ab}=\Big(\frac{\partial s_\phi}{\partial\phi_a}\Big)\T\Sigma_\varepsilon^{-1}\Big(\frac{\partial s_\phi}{\partial\phi_b}\Big) .
$$ (eq:fisher)

直覺很清楚：姿態動一點點，預測影像改變得越多（以雜訊為單位），姿態就估得越準。

### 位移

影像平移 $t$，Fourier 係數乘上相位 $e^{-2\pi ik\cdot t}$，$k$ 以「週期／像素」為單位。

::: proof 位移的資訊等於頻率平方的加權和
$M_k(t)=H_kS_ke^{-2\pi ik\cdot t}$，$H_k$ 是 CTF，$S_k$ 是沒有 CTF 的投影。對 $t_a$ 微分，

$$
\frac{\partial M_k}{\partial t_a}=-2\pi ik_a\,H_kS_ke^{-2\pi ik\cdot t} .
$$

代入式 [[eq:fisher]] 的 Fourier 空間形式，相位因子的絕對值是 1，

$$
\begin{aligned}
I_{ab}&=\sum_k\frac1{\sigma^2(k)}\overline{\frac{\partial M_k}{\partial t_a}}\,\frac{\partial M_k}{\partial t_b}\\
&=4\pi^2\sum_k\frac{H_k^2|S_k|^2}{\sigma^2(k)}\,k_ak_b .
\end{aligned}
$$

令加權平均的頻率平方為

$$
k_{\rm rms}^2=\frac{\sum_kk_a^2\,H_k^2|S_k|^2/\sigma^2(k)}{\sum_kH_k^2|S_k|^2/\sigma^2(k)} ,
$$

分母正是 $\rho^2$。忽略 $x,y$ 之間的交叉項，

$$
I_{aa}=4\pi^2\rho^2k_{\rm rms}^2\quad\Rightarrow\quad\operatorname{sd}(\widehat t_a)\ge\frac1{2\pi\rho\,k_{\rm rms}} .
$$
:::

$$
\operatorname{sd}(\widehat t_a)\ \ge\ \frac1{2\pi\,\rho\,k_{\rm rms}} .
$$ (eq:tcrb)

舉個數字：$\rho=10$、$k_{\rm rms}=0.05$ 週期／像素，下界是 $1/(2\pi\times10\times0.05)=0.32$ 個像素。三個推論：

- 誤差和 $\rho$ 成反比，所以和 SNR 的平方根成反比。SNR 變成四分之一，誤差加倍。
- 每個頻率的貢獻乘上 $k^2$。同樣的能量放在高頻，比放在低頻有用。低通濾波雖然讓影像變乾淨，也丟掉了定位的資訊。
- CTF 以 $H_k^2$ 進來。CTF 零點附近的頻率沒有貢獻；離焦小的影像缺少低頻對比，肉眼看不清楚，但不表示定位一定比較差。

比較式 [[eq:lambda]]，$\Lambda=I/\rho^2$。高頻多的模板定位準，但也製造更多獨立的雜訊峰值。這是同一件事的兩面。

### 平面內旋轉

把 $s$ 繞原點轉 $\omega$，$s_\omega(r)=s(R_{-\omega}r)$。$\omega$ 很小時 $R_{-\omega}r\approx r-\omega(-r_2,r_1)$，所以

$$
\frac{\partial s_\omega}{\partial\omega}\Big|_{\omega=0}=r_2\frac{\partial s}{\partial r_1}-r_1\frac{\partial s}{\partial r_2} .
$$

離中心 $\|r\|$ 的像素移動了 $\|r\|\,\omega$，因此旋轉的資訊約是位移資訊乘上半徑平方的加權平均。粒子越大、邊緣細節越多，角度越準。用[[dimension_reduction]]的角向 Fourier 級數 $s(r,\theta)=\sum_mc_m(r)e^{im\theta}$ 看更直接：旋轉讓 $c_m$ 乘上 $e^{-im\omega}$，微分得到因子 $-im$，

$$
I_{\omega\omega}=\frac1{\sigma^2}\sum_mm^2E_m,\qquad E_m=2\pi\int_0^\infty|c_m(r)|^2\,r\,dr .
$$ (eq:rotcrb)

$m=0$ 是影像中旋轉對稱的部分，能量再大也沒有貢獻。接近圓形的投影，偵測容易，定角度卻很難。

### 傾斜與頻率內容

離開影像平面的傾斜也用式 [[eq:fisher]]，只是導數換成 $\partial(P_RV)/\partial R$，沒有這麼簡單的式子。做法是對密度圖的投影做數值微分，組成五個參數（兩個位移、兩個傾斜、一個平面內旋轉）的 $5\times5$ 資訊矩陣，再求反矩陣。取反矩陣這一步不能省：五個參數互相有關聯時，只看對角元素的倒數會低估誤差。

{{fig crb_freq | 只使用某個頻率以下的資料時，保留了多少資訊。同一個投影方向，兩種離焦。階梯來自離散的頻率環。}}

{{out crb_freq}}

偵測的資訊集中在低頻，位移與旋轉的資訊往高頻移。以離焦 0.6 µm 為例，偵測用到 {{v crb_freq.hrho6:.0f}} Å 就累積了一半，位移要到 {{v crb_freq.ht6:.0f}} Å，平面內旋轉要到 {{v crb_freq.hw6:.0f}} Å。

表中的下界把兩種離焦的 $\rho$ 都調成 20，比較的是「同樣看得見的粒子」。離焦 0.6 µm 的位移下界是 {{v crb_freq.sdt6:.2f}} Å、傾斜 {{v crb_freq.sdr6:.1f}} 度；2.4 µm 是 {{v crb_freq.sdt24:.2f}} Å、{{v crb_freq.sdr24:.1f}} 度。離焦較大時，對比集中在低頻，粒子容易挑出來，姿態卻估得比較不準。實際拍攝時 $\rho$ 不會相等，大離焦通常 $\rho$ 較高，所以挑粒子與精修各有偏好的離焦。

這也解釋了對齊時常用的策略：先用低頻找到大致姿態，避免高頻雜訊製造假的峰值；姿態大致正確後再逐步加入高頻，充分利用峰值附近的曲率。要注意高頻只有在模板的高頻可信時才有用。模板的高頻若是雜訊，加進來只會把影像往雜訊上對齊，這是[[refinement]]要處理的過度擬合。

{{run crb_freq | 五個姿態參數的下界與資訊的頻率分布}}

### 最大概似何時達到下界

下界是局部的：它只看概似在真值附近的曲率。最大概似則要在整個範圍找最高點。SNR 低的時候，最高點可能落在完全不同的地方。

{{fig crb | 100 次重複的誤差。右邊 SNR 高的地方，最大概似貼著下界；SNR 降低後，先是角度、再是位移離開下界。}}

{{out crb}}

SNR 為 0.5 時，位移誤差 {{v crb.t500:.2f}} 像素，下界 {{v crb.tb500:.2f}}；角度誤差 {{v crb.a500:.1f}} 度，下界 {{v crb.ab500:.1f}}。SNR 降到 0.06，位移仍接近下界，角度誤差已經是 {{v crb.a60:.0f}} 度，下界卻還是 {{v crb.ab60:.1f}} 度。角度完全亂猜的均方根誤差是 $360/\sqrt{12}\approx104$ 度，SNR 0.004 時的 {{v crb.a4:.0f}} 度和亂猜沒有差別，位移也開始失守。

突然變差的現象叫門檻效應（threshold effect）。這個模擬分子在幾個不同角度下的投影彼此很像，式 [[eq:pair]] 的 $\|\delta\|$ 很小，雜訊稍大就會選到錯的那一個。錯誤不是小小的抖動，而是跳到另一個角度。CRB 描述不了這種錯誤。

這對後面的章節有兩個含意。第一，拿 CRB 當作「可以達到的精度」只在 $\rho$ 夠大時合理。第二，$\rho$ 不夠大時，單張影像的姿態根本估不準，繼續逐張選最好的姿態並不明智，要改用整批影像的邊際概似。樣本數要多大才夠，見[[alignment_2d]]。

{{run crb | Fisher 資訊與最大概似}}

## 互相關、正規化互相關與最小平方 {#equiv}

三種分數來自同一個展開式。白化之後（或白雜訊時），

$$
\|y-s_\phi\|^2=\|y\|^2-2\langle y,s_\phi\rangle+\|s_\phi\|^2 .
$$ (eq:expand)

$\|y\|^2$ 與候選無關。所以最小平方等於最大化 $\langle y,s_\phi\rangle-\frac12\|s_\phi\|^2$。

- **互相關**（cross-correlation，CC）只看 $\langle y,s_\phi\rangle$。所有候選的範數 $\|s_\phi\|$ 都一樣時，和最小平方等價。
- **正規化互相關**看 $\langle y,s_\phi\rangle/\|s_\phi\|$。它對應的模型是每張影像有自己的未知亮度 $a>0$。

::: proof 亮度未知時，最小平方變成正規化互相關
模型 $y=as_\phi+\varepsilon$，先對 $a$ 求最小：

$$
\begin{aligned}
\frac{\partial}{\partial a}\|y-as_\phi\|^2&=-2\langle y,s_\phi\rangle+2a\|s_\phi\|^2=0
\ \Rightarrow\ \widehat a=\frac{\langle y,s_\phi\rangle}{\|s_\phi\|^2} .
\end{aligned}
$$

代回去，

$$
\|y-\widehat as_\phi\|^2=\|y\|^2-\frac{\langle y,s_\phi\rangle^2}{\|s_\phi\|^2} .
$$

限制 $a>0$ 時，最小殘差對應最大的 $\langle y,s_\phi\rangle/\|s_\phi\|$。影像與模板都先扣掉平均，再除以與 $\phi$ 無關的 $\|y\|$，就是 NCC。
:::

範數什麼時候不變？平移只改變相位，$|M_k|$ 不變；平面內旋轉只是搬動像素，範數也不變（忽略內插與裁切）。所以**同一張模板**做二維對齊時，三種分數選到同樣的姿態。以下情況則不成立：

- **不同的投影方向。** 細長的分子，側看的投影分散，沿長軸看的投影集中而且亮，$\|P_RV\|$ 可以差很多。
- **不同的類別。** 每一類平均影像的範數不同，累積張數多的類別平均雜訊少，範數也不同。
- **CTF。** 範數的平方變成 $\sum_kH_k^2|S_k|^2$，隨離焦與投影方向改變。有像散時，連平面內旋轉都會改變它。模板必須乘上這張影像的 CTF 才能比較。
- **沒有白化或只用部分頻率。** 範數要在同樣的權重下計算。

下面用長條形的模擬分子，150 個隨機投影方向，SNR 0.06，看三種分數認出正確方向的比例。

{{fig ncc | 左：每個方向被選到的次數除以期望次數。互相關偏愛範數大的模板。右：三種情況下選對的比例。}}

{{out ncc}}

這組投影的範數最大與最小相差 {{v ncc.ratio:.1f}} 倍。互相關把許多影像都指派給少數幾個「亮」的方向，有的方向被選到的次數是應有的十幾倍，選對的比例只有 {{v ncc.cc0:.2f}}；最小平方是 {{v ncc.ls0:.2f}}。這種偏誤在三維重建裡看起來就像粒子有偏好方向。

亮度固定時，最小平方比正規化互相關略好（{{v ncc.ls0:.3f}} 對 {{v ncc.ncc0:.3f}}），因為它多用了「亮度已知」這個資訊。亮度逐張變動時反過來，正規化互相關較好（{{v ncc.ncc2:.2f}} 對 {{v ncc.ls2:.2f}}）。選分數就是選模型。

{{run ncc | 三種分數的比較}}

## 選一個，還是全部加權 {#marginal}

到目前為止都是「找最好的姿態」。若目的不是姿態本身，而是模板、亮度或結構，把最好的姿態代進去當成真的，會有系統性的偏差。

用一個最小的例子看。一維訊號 $s$ 已知且 $\|s\|=1$，每筆資料有未知位移 $t_i$ 與共同的振幅 $a$：

$$
y_i=aT_{t_i}s+\varepsilon_i,\qquad i=1,\dots,n .
$$

令 $c_{it}=\langle y_i,T_ts\rangle$。逐張選最好的位移，再估振幅，等於同時對 $a$ 與所有 $t_i$ 取最大概似，

$$
\widehat a_{\max}=\frac1n\sum_i\max_tc_{it} .
$$

就算 $a=0$，資料全是雜訊，$\E\max_tc_{it}$ 仍是[[#max]]算過的那個正數。$n$ 再大也不會消失，因為每多一張影像，就多一個要估的 $t_i$。參數個數隨資料一起增加時，最大概似不一定一致，這是 Neyman–Scott 問題 [@neyman1948]。

另一種做法是把 $t_i$ 當成隨機變數，均勻分布在 $d$ 個位移上，然後積分掉：

$$
p(y_i\mid a)=\frac1d\sum_tp(y_i\mid t,a)\ \propto\ \sum_t\exp\Big\{\frac{a\,c_{it}}{\sigma^2}-\frac{a^2}{2\sigma^2}\Big\} .
$$ (eq:marg)

這叫邊際概似（marginal likelihood）。參數只剩一個 $a$。

::: proof 邊際概似的估計方程式
對 $a$ 微分，

$$
\begin{aligned}
\frac{\partial}{\partial a}\log p(y_i\mid a)
&=\frac{\sum_t\frac{c_{it}-a}{\sigma^2}\exp\{(ac_{it}-a^2/2)/\sigma^2\}}{\sum_t\exp\{(ac_{it}-a^2/2)/\sigma^2\}}\\
&=\frac1{\sigma^2}\Big(\sum_tw_{it}c_{it}-a\Big),\qquad
w_{it}=\frac{e^{ac_{it}/\sigma^2}}{\sum_{t'}e^{ac_{it'}/\sigma^2}} .
\end{aligned}
$$

令總和為 0，

$$
\widehat a=\frac1n\sum_i\sum_tw_{it}c_{it} .
$$

$w_{it}$ 是位移 $t$ 的後驗機率。和 $\widehat a_{\max}$ 相比，只是把最大值換成加權平均。模型正確時，真值處的分數函數期望值為 0（見[[prereq_stats]]），所以這條方程式在 $n\to\infty$ 時由真正的 $a$ 滿足。
:::

{{fig marginal | 位移未知時估計振幅，每點用 20,000 筆資料。雜訊標準差為 1。}}

{{out marginal}}

真振幅為 0 時，逐張取最大估到 {{v marginal.h0:.2f}}，邊際概似估到 {{v marginal.m0:.2f}}。真振幅為 2 時是 {{v marginal.h2:.2f}} 對 {{v marginal.m2:.2f}}。振幅到 8，位移幾乎不會選錯，兩種估計就一樣了。低溫電顯的單張影像多半落在左半邊。

右邊的 $w_{it}$ 又依賴 $a$，所以要反覆更新，這就是 EM 演算法的雛形。把 $a$ 換成整張模板或三維密度圖，就是[[em_inference]]。

{{run marginal | 逐張取最大與邊際概似}}

## 模型寫錯會怎樣 {#misspec}

概似的好處都以模型正確為前提。模型和真實資料總有些差異，問題是這些差異會影響哪些估計結果。

資料來自 $q(y)$，我們卻用模型 $p(y\mid\theta)$ 做最大概似。樣本數很大時，平均對數概似趨近 $\E_q\log p(y\mid\theta)$，最大化它等於最小化 KL 散度 $\mathrm{KL}(q\,\|\,p_\theta)$。估計值會收斂到模型中最接近真相的那一點 $\theta^*$，但它的變異數不再是 Fisher 資訊的反矩陣 [@white1982]。

::: proof 模型寫錯時的變異數
令 $\ell_i(\theta)=\log p(y_i\mid\theta)$，$\theta^*$ 滿足 $\E_q\nabla\ell_i(\theta^*)=0$。估計值滿足 $\sum_i\nabla\ell_i(\widehat\theta)=0$，在 $\theta^*$ 展開到一階：

$$
0\approx\sum_i\nabla\ell_i(\theta^*)+\Big[\sum_i\nabla^2\ell_i(\theta^*)\Big](\widehat\theta-\theta^*) .
$$

令 $A=-\E_q\nabla^2\ell_i(\theta^*)$、$J=\Cov_q(\nabla\ell_i(\theta^*))$。由大數法則，中括號約為 $-nA$；由中央極限定理，$\sum_i\nabla\ell_i(\theta^*)$ 近似 $N(0,nJ)$。所以

$$
\widehat\theta-\theta^*\approx\frac1nA^{-1}\sum_i\nabla\ell_i(\theta^*)
\quad\Rightarrow\quad\Cov(\widehat\theta)\approx\frac1nA^{-1}JA^{-1} .
$$

模型正確時 $A=J$，三明治公式縮回 $A^{-1}/n$。
:::

把有色雜訊當成白雜訊就是一個例子。估計位移時，$A$ 用的是假設的常數功率譜，$J$ 用的是真正的功率譜。

{{out misspec}}

當成白雜訊時，程式自報的標準誤是 {{v misspec.sw:.3f}} 像素，實際是 {{v misspec.tw:.3f}}，差了將近三倍，名目 95% 的區間只涵蓋 {{v misspec.cw:.0%}}。三明治公式給 {{v misspec.sand:.3f}}，和實際相符。改用正確的功率譜，實際誤差降到 {{v misspec.tc:.3f}}，自報的 {{v misspec.sc:.3f}} 也可信。兩件事都改善了：估計更準，而且知道自己多準。

單粒子分析中常見的出入整理如下。

| 寫錯的地方 | 後果 | 常用處理 |
|---|---|---|
| 有色雜訊當成白雜訊 | 姿態較不準，後驗機率過度集中 | 估功率譜並白化 |
| $\sigma^2$ 低估 | 軟權重變成接近硬指派 | 每輪由殘差重估 |
| 離焦或像差有誤 | 高頻的預測影像正負號錯誤，平均時互相抵消 | 逐粒子重新估計 CTF |
| 影像裡根本沒有粒子 | 被硬塞進某個姿態，汙染重建 | 二維分類後剔除、離群模型、穩健估計 |
| 結構不只一種 | 估到的是平均，某些部位模糊 | 多類別或連續異質性模型 |

第四項牽涉到離群值。高斯概似對大殘差的懲罰是平方，少數壞影像影響就很大。[[lab_gamma_sup]]用另一種散度取代 KL，讓離得太遠的資料權重自動變成零。第五項見[[heterogeneity_discrete]]。

{{run misspec | 三明治變異數的驗證}}

::: key 這一章的重點
- 平方距離來自獨立、同變異數的常態雜訊。雜訊有色時，影像與模板都要先白化；平移不變時，白化就是在 Fourier 空間除以 $\sigma(k)$。
- 週期圖的標準差和平均一樣大，要靠平均降低；裁切造成的洩漏是偏差，平均不會讓它消失。
- 匹配濾波是已知模板下最強的檢定，表現只由 $\rho=\sqrt{s\T\Sigma_\varepsilon^{-1}s}$ 決定。
- 搜尋位置與角度之後，門檻要依有效的檢定次數提高。
- 位移精度約是 $1/(2\pi\rho k_{\rm rms})$，高頻的貢獻最大。訊號不夠強時，最大概似會跳到錯的姿態，遠離 Cramér–Rao 下界。
- 互相關只在候選模板範數相同時等於最小平方。比較不同投影方向、類別或 CTF 時不成立。
- 逐張取最大再當成真值，會產生不隨資料量消失的偏差。
:::

[[preprocessing]]會用同樣的最小平方與功率譜處理位移校正和 CTF 估計；[[em_inference]]接著處理模板與姿態都未知的情形。
