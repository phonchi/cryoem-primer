---
title: 二維對齊與低訊雜比的極限
short: 二維對齊
subtitle: 平均之前得先把影像對齊。這一章推導怎麼有效率地找旋轉與位移、找錯的代價，以及雜訊大到擺不正時還能做什麼。
formula: $\widehat g_i=\argmax_{g\in\mathrm{SE}(2)}\ \langle y_i,\ g\cdot a\rangle$
card: 最小平方與互相關、FFT 與極座標搜尋、對齊誤差造成的模糊、最大值統計、多參考對齊的樣本複雜度、角度同步化。
---
一張粒子影像的訊雜比（signal-to-noise ratio，SNR）常在 0.1 以下，要平均很多張才看得清楚。平均的前提是影像已經擺正：同一顆分子從同一個方向看，仍然可能在平面內轉了任意角度、偏離方框中心幾個像素。找出這個旋轉與位移，叫二維對齊（two-dimensional alignment）。

[[em_inference]]把姿態當成潛在變數積分掉。這一章先看另一條比較直接的路：替每張影像估一個最好的姿態。我們會算出它需要多少計算量、姿態估錯會怎樣，以及在什麼訊雜比之下，「先對齊、再平均」這條路注定走不通。

本章暫時不管 CTF，也假設所有影像來自同一個方向。觀測模型是

$$
y_i=g_i\cdot a+\varepsilon_i,\qquad \varepsilon_i\sim N(0,\sigma^2I_d),\qquad i=1,\dots,n,
$$ (eq:model)

$a$ 是未知的乾淨影像，$g_i$ 是未知的旋轉加位移，$d$ 是像素數。

## 旋轉加位移構成一個群 {#group}

用角度 $\psi$ 與位移 $t\in\R^2$ 描述一個平面剛體變換 $g=(\psi,t)$。它對影像的作用是「先轉、再移」：

$$
(g\cdot a)(x)=a\big(R_\psi^{-1}(x-t)\big),\qquad R_\psi=\begin{pmatrix}\cos\psi&-\sin\psi\\ \sin\psi&\cos\psi\end{pmatrix}.
$$ (eq:action)

點 $u$ 的內容被搬到 $x=R_\psi u+t$。接著再做 $g'=(\psi',t')$，$u$ 會到

$$
R_{\psi'}(R_\psi u+t)+t'=R_{\psi'+\psi}\,u+(R_{\psi'}t+t') ,
$$

所以合成與反變換是

$$
g'g=(\psi'+\psi,\ R_{\psi'}t+t'),\qquad g^{-1}=(-\psi,\ -R_\psi^{-1}t).
$$

這些變換構成二維特殊歐氏群 $\mathrm{SE}(2)$。位移會被後來的旋轉帶著轉，因此 $g'g\ne gg'$。實作時最常見的錯誤就出在這裡：軟體回報的位移，可能是在旋轉前的座標，也可能是在旋轉後的座標，兩者差一個 $R_\psi$。把兩個軟體的參數放在一起之前，先用一張已知姿態的影像測一次。

例如 $\psi=90^\circ$、$t=(5,0)$，$R_\psi^{-1}t=(0,-5)$。把影像擺正時，先移 $(-5,0)$ 再轉 $-90^\circ$ 是對的；先轉 $-90^\circ$ 的話，接下來要移的是 $(0,5)$。

{{concept se2 | 次序不同，結果不同。同一組 $(\psi,t)$ 只有照相反的次序還原，才回得到原處。}}

### 解只能確定到一個共同的變換

對任何 $h\in\mathrm{SE}(2)$，

$$
g_i\cdot a=(g_ih^{-1})\cdot(h\cdot a) .
$$

所以 $(a,\{g_i\})$ 與 $(h\cdot a,\{g_ih^{-1}\})$ 產生完全相同的觀測分布，資料分不出來。這是不可識別性，不是估計得不夠好。它帶來兩個實際後果：平均影像的方位與中心沒有絕對意義；比較兩次對齊的結果時，要先找出最佳的 $h$ 再相減。本章算姿態誤差都先做了這一步。

::: info 鏡射
分子翻到背面，投影會變成鏡像。二維分類軟體通常把鏡像當成另一個方向，分到另一類；也有方法在對齊時多試一次鏡射，讓兩面的影像合在一起。後者搜尋量加倍，群也從 $\mathrm{SE}(2)$ 變成 $\mathrm E(2)$。
:::

## 最小平方什麼時候等於最大互相關 {#ls}

在式 [[eq:model]] 的白雜訊下，給定參考影像 $a$，最大概似的姿態就是殘差平方和最小的那一個。展開平方：

$$
\|y-g\cdot a\|^2=\|y\|^2-2\langle y,\,g\cdot a\rangle+\|g\cdot a\|^2 .
$$ (eq:ls)

第一項和 $g$ 無關。若第三項也和 $g$ 無關，最小化距離就等於最大化互相關（cross-correlation）$\langle y,g\cdot a\rangle$。

::: proof 剛體變換保持能量的條件
在連續的平面上，換變數 $u=R_\psi^{-1}(x-t)$，Jacobian 是 $|\det R_\psi|=1$：

$$
\int_{\R^2}\big|a(R_\psi^{-1}(x-t))\big|^2dx=\int_{\R^2}|a(u)|^2du .
$$

用到兩個條件：積分範圍是整個平面，而且變換後的影像沒有經過內插。數位影像兩者都不完全成立。

設影像支撐在半徑 $\rho$ 的圓內，方框半寬 $L/2$。只要 $\rho+\|t\|\le L/2$，內容就不會被裁掉，第一個條件成立。第二個條件取決於內插：雙線性內插是相鄰像素的加權平均，會壓低高頻能量，壓低多少又看取樣點落在格點上還是格點之間，於是 $\|g\cdot a\|^2$ 會隨 $g$ 小幅起伏。
:::

由此得到幾個實作規則。

- **遮罩套在參考上，不要只看 $y$ 的一部分。** 把 $a$ 限制在圓內，$\langle y,g\cdot a\rangle$ 就只用到 $y$ 被蓋住的區域，式 [[eq:ls]] 仍然成立。如果改成把遮罩 $m$ 固定在影像 $y$ 上，參考移動時會有一部分跑到遮罩外，$\|m(g\cdot a)\|^2$ 隨 $g$ 改變，就得把這一項算回來。
- **正規化互相關處理的是另一個問題。** 若影像的亮度倍率未知，$y=c\,(g\cdot a)+\varepsilon$，先對 $c$ 求最小值，$\widehat c=\langle y,g\cdot a\rangle/\|g\cdot a\|^2$，代回得到殘差 $\|y\|^2-\langle y,g\cdot a\rangle^2/\|g\cdot a\|^2$。對比不會反號，$c\ge0$，分數因此變成除以 $\|g\cdot a\|$ 的相關，負的相關一律算 0。若允許 $c$ 是負的，要比的是絕對值。
- **有色雜訊要先白化。** 雜訊功率譜為 $\sigma^2(k)$ 時，負對數概似是 $\sum_k|\widehat y(k)-\widehat{g\cdot a}(k)|^2/2\sigma^2(k)$，等於先把每個頻率除以 $\sigma(k)$ 再做一般的最小平方。$\sigma^2(k)$ 只隨 $|k|$ 變化時，白化後的 $\|g\cdot a\|^2$ 仍和 $g$ 無關，可以只比相關。冰的雜訊低頻較強，不白化的相關會被低頻的明暗起伏主導。
- **比較不同參考時不能丟掉第三項。** $\|g\cdot a_k\|^2$ 對 $g$ 是常數，對類別 $k$ 不是。[[classification_2d]]會看到，忽略它會讓分類出現偏差。

有 CTF 時，參考要先乘上這張影像的 CTF，第三項變成 $\|H_i(g\cdot a)\|^2$。CTF 沒有像散時是圓對稱的，旋轉與位移都不改變這個值，上面的等價關係依舊成立。

## 位移：一次 FFT 算完所有候選 {#fft}

固定角度，要比較所有整數位移 $t$ 的相關

$$
c(t)=\sum_xy(x)\,a(x-t).
$$ (eq:cc)

直接算，$L^2$ 個位移各需要 $L^2$ 次乘法，共 $L^4$。寫成 Fourier 係數就快得多。

::: proof 互相關定理
令 $\widehat y(k)=\sum_xy(x)e^{-2\pi i k\cdot x/L}$，位移採循環邊界。對 $c$ 做離散 Fourier 轉換，令 $u=x-t$：

$$
\begin{aligned}
\widehat c(k)&=\sum_t\sum_xy(x)\,a(x-t)\,e^{-2\pi ik\cdot t/L}\\
&=\sum_xy(x)\,e^{-2\pi ik\cdot x/L}\sum_ua(u)\,e^{+2\pi ik\cdot u/L}\\
&=\widehat y(k)\,\overline{\widehat a(k)} .
\end{aligned}
$$

最後一步用到 $a$ 是實數。
:::

$$
c=\F^{-1}\big[\widehat y\;\overline{\widehat a}\,\big] .
$$ (eq:ccfft)

兩次正轉換、一次逆轉換，代價是 $O(L^2\log L)$，得到的不只是最大值，而是完整的相關圖。EM 需要的正是這張圖，因為每個位移的後驗機率都由它決定。

循環邊界會讓從右邊移出去的內容從左邊回來。粒子四周留有足夠的空白，或只在小範圍內找最大值，就不會受影響。

次像素位移有兩種做法。一種是在最大值附近擬合一個二次曲面，取頂點；另一種是在 Fourier 空間乘上相位 $e^{-2\pi ik\cdot t/L}$，$t$ 可以是任何實數，不需要內插。$L$ 是偶數時，Nyquist 頻率的係數要另外處理，通常設成 0，否則移動後的影像不是實數。

## 旋轉：換到極座標就變成位移 {#polar}

旋轉不是直角座標上的卷積，但在極座標中，它就是角度方向的位移。以粒子中心為原點，寫 $a(r,\theta)$：

{{concept polar | 同一個旋轉在兩種座標裡的樣子。}}

$$
(R_\psi\cdot a)(r,\theta)=a(r,\theta-\psi).
$$

內積換成極座標時多了一個 $r$：

$$
\langle y,R_\psi\cdot a\rangle=\int_0^{\rho}\!\!\int_0^{2\pi}y(r,\theta)\,a(r,\theta-\psi)\;d\theta\;r\,dr .
$$ (eq:polarcc)

::: proof 一維 FFT 同時算出所有角度
在每個半徑展開成角向 Fourier 級數，$y(r,\theta)=\sum_my_m(r)e^{im\theta}$，$a(r,\theta)=\sum_ma_m(r)e^{im\theta}$。$a$ 是實數，$a(r,\theta-\psi)=\overline{a(r,\theta-\psi)}=\sum_m\overline{a_m(r)}\,e^{-im(\theta-\psi)}$。代入式 [[eq:polarcc]]，用 $\int_0^{2\pi}e^{i(m-m')\theta}d\theta=2\pi\mathbf 1\{m=m'\}$：

$$
\begin{aligned}
C(\psi)&=\int_0^\rho\sum_{m,m'}y_m(r)\,\overline{a_{m'}(r)}\,e^{im'\psi}\Big(\int_0^{2\pi}e^{i(m-m')\theta}d\theta\Big)r\,dr\\
&=2\pi\sum_me^{im\psi}\underbrace{\int_0^\rho y_m(r)\,\overline{a_m(r)}\,r\,dr}_{\textstyle b_m}.
\end{aligned}
$$

$b_m$ 只要先沿半徑加總一次，再對 $m$ 做一次逆 FFT，$n_\psi$ 個角度的相關就全部出來了。
:::

權重 $r$ 不能漏。它來自面積元素：外圈的像素比較多，證據也比較多。漏掉它等於把外圈的雜訊變異當成比較大，結果仍可用，但不再是白雜訊下的最大概似。

真正的麻煩是中心。式 [[eq:polarcc]] 要求兩張影像繞同一點旋轉；位移還沒扣掉時，極座標圖不再只是平移，旋轉的峰值會變矮、變寬。下圖最右邊，位移差 3 個像素，正確角度的峰就消失了。

{{fig xcorr | SNR 為 0.2 的例子。相關圖在正確位移有清楚的峰。最右邊是旋轉相關曲線，真值是 70°；位移沒扣對，峰就不見了。}}

{{out xcorr}}

{{run xcorr | FFT 位移搜尋，與逐一平移的結果核對}}

## 兩個一起找 {#joint}

旋轉和位移互相牽制，只能一起找。常見策略如下，$L$ 是影像邊長，$N$ 是候選位移數，角度取 $n_\psi\sim L$ 個。

| 策略 | 做法 | 每一對影像的代價 |
|---|---|---|
| 全部窮舉 | 每個角度、每個位移都重算內積 | $O(NL^3)$ |
| 窮舉旋轉 | 對每個角度轉一次，位移用二維 FFT | $O(L^3\log L)$，得到所有位移 |
| 窮舉位移 | 對每個位移重取極座標，旋轉用一維 FFT | $O(NL^2\log L)$ |
| 交替更新 | 固定位移找旋轉，固定旋轉找位移 | $O(L^2\log L)$ 乘上輪數 |
| 頻譜振幅 | 用不受位移影響的 $\lvert\widehat y\rvert$ 找旋轉，再找位移 | $O(L^2\log L)$ |
| 分解平移核 | 平移核做低秩分解，再用一維 FFT | $O(HL(L+N))$，$H$ 為秩 |

用數字感受一下差距。$L=64$、角度 64 個、位移半徑 6 像素內共 113 個整數位移：全部窮舉要 $113\times64\times64^2\approx3{,}000$ 萬次乘法，窮舉位移加角向 FFT 約 $113\times64^2\times\log_264\approx280$ 萬次。十萬張影像對一百個類別，一輪是 $2.8\times10^{13}$ 次；每秒做 $10^{10}$ 次，也要四十幾分鐘。這還沒有算次像素與更細的角度，所以才需要[[#fast]]的各種加速。

粒子大致已經置中，只需要找 $\pm5$ 個像素內的位移時，$N$ 不到一百，窮舉位移通常最划算。Joyeux 與 Penczek 比較過這幾類方法的準確度與速度 [@joyeux2002]。

交替更新最快，也最容易停在錯的地方，因為起點的位移不對，旋轉曲線可能根本沒有正確的峰。CL2D 的做法是「先移後轉」和「先轉後移」都做、各重複兩次，再取比較好的一個 [@sorzano2010]。

頻譜振幅法 [@reddy1996] 利用位移只改變相位的事實，把兩個問題拆開。代價有兩個：實數影像的 $|\widehat y|$ 對 180° 旋轉對稱，要再試兩個候選；而且相位承載了大部分的結構資訊，丟掉之後低 SNR 時很吃虧。

核心程式如下。每個位移對應一個稀疏的取樣矩陣，一次矩陣乘法就把整批影像轉成極座標圖，不需要逐張迴圈。

{{code _al}}

### 和 ASPIRE、EMAN2 比一比 {#packages}

這些策略都有現成的開放原始碼套件。我們讓四個程式處理同一批影像：

- **自寫**：上面的程式，窮舉位移，旋轉在極座標用 FFT。
- **ASPIRE `BFTAverager2D`**：同樣窮舉位移，極座標圖取在 Fourier 空間。
- **ASPIRE `BFSRAverager2D`**：窮舉位移，影像展開到 Fourier–Bessel 基底。旋轉只是把角頻率 $m$ 的係數乘上 $e^{-im\psi}$，不需要內插。
- **EMAN2 `rotate_translate`**：透過 `e2simmx.py` 呼叫。先用不受位移影響的特徵（rotational footprint）找旋轉，再找位移，最後用 `refine` 在附近細修，屬於上表的倒數第二類。

{{fig aspire_align | 200 張影像對齊到同一張乾淨參考，角度誤差 20° 以內、位移誤差 2.5 像素以內算正確。}}

{{out aspire_align}}

SNR 0.4 時，四種方法全部對齊正確。EMAN2、自寫版本與 BFSR 的角度誤差相近，都在 1.1° 到 1.3° 之間，BFT 稍大，是 1.9°。SNR 降到 0.1，三個窮舉法仍然全對，`rotate_translate` 的正確率則降到 {{v aspire_align.m3_1:.0%}}。它把旋轉和位移分開搜尋，算得快，但第一步用的特徵丟掉了相位；旋轉一旦選錯，後面的位移與細修都救不回來。這只是 `rotate_translate` 在這組資料上的表現。EMAN2 還有別的對齊器，實際流程也會拿類別平均而非單張影像來比。

ASPIRE 的兩個版本也有差別。SNR 0.025 時 BFSR 的正確率是 {{v aspire_align.m2_3:.2f}}，BFT 是 {{v aspire_align.m1_3:.2f}}，角度誤差也稍大。讀 0.14.3 版的原始碼可以找到一個可能的原因：BFT 把各個半徑的相關直接相加，沒有乘上式 [[eq:polarcc]] 的 $r$，高頻的證據因此被少算。

::: warn 接套件時實際遇到的兩個問題
- **位移的慣例。** EMAN2 回報的是「把影像擺正」的變換，先轉再移；本章的 $t$ 是「把參考變成影像」的位移。在這組資料上，回報的角度剛好就是 $\psi$，位移 $t'$ 則滿足 $t=-R_\psi t'$。少了這一步，角度全對，位移看起來卻全錯。
- **預設的搜尋半徑。** ASPIRE 預設只找影像邊長的 $1/32$，影像邊長為 48 像素時，搜尋半徑只有 1 個像素，這裡改成 3。
:::

{{run aspire_align | 呼叫 ASPIRE 與 EMAN2 的對齊器}}

## 對不準的代價 {#blur}

每張影像都會有一點對齊誤差。誤差不會讓平均影像消失，而是讓它變模糊，模糊的程度可以精確算出來。

### 位移誤差：高頻先消失

設第 $i$ 張影像擺正後還殘留位移 $\delta_i$，彼此獨立，且和雜訊無關。

::: proof 高斯位移誤差的衰減
位移在 Fourier 空間是相位，$\widehat z_i(k)=\widehat a(k)\,e^{-2\pi ik\cdot\delta_i}+\widehat\varepsilon_i(k)$。平均 $n$ 張：

$$
\frac1n\sum_i\widehat z_i(k)=\widehat a(k)\cdot\frac1n\sum_ie^{-2\pi ik\cdot\delta_i}+\frac1n\sum_i\widehat\varepsilon_i(k).
$$

$n$ 大時第二項趨近 0，第一項的平均趨近 $\E[e^{-2\pi ik\cdot\delta}]$，也就是 $\delta$ 的特徵函數。若 $\delta\sim N(0,s^2I_2)$，$k\cdot\delta\sim N(0,s^2|k|^2)$，對 $w\sim N(0,\tau^2)$ 配方：

$$
\begin{aligned}
\E[e^{-2\pi iw}]&=\int\frac1{\sqrt{2\pi}\tau}\exp\Big(-\frac{w^2}{2\tau^2}-2\pi iw\Big)dw\\
&=\int\frac1{\sqrt{2\pi}\tau}\exp\Big(-\frac{(w+2\pi i\tau^2)^2}{2\tau^2}\Big)dw\;\cdot e^{-2\pi^2\tau^2}\\
&=e^{-2\pi^2\tau^2}.
\end{aligned}
$$

代入 $\tau^2=s^2|k|^2$。
:::

$$
\E\Big[\frac1n\sum_i\widehat z_i(k)\Big]=\widehat a(k)\,\exp\!\big(-2\pi^2s^2|k|^2\big).
$$ (eq:shiftblur)

$s$ 是每個方向的標準差。以 $s=1$ 像素為例，週期 6 像素的細節保留 $e^{-2\pi^2/36}=$ {{v blur.t6:.2f}}，週期 3 像素的只剩 {{v blur.t3:.2f}}。輪廓看起來好好的，細節已經不見。

結晶學用 $B$ 因子描述這種衰減，$\exp(-B|k|^2/4)$。比較指數，$B=8\pi^2s^2$；1 Å 的位移誤差相當於 $B\approx${{v blur.B1:.0f}} Å$^2$。這也說明了為什麼高解析度需要極準的對齊：要在 3 Å 保留一半的振幅，$s$ 不能超過 $3\sqrt{\ln2/2\pi^2}\approx0.56$ Å。

### 角度誤差：外圈先消失

角度誤差 $\eta_i\sim N(0,s_\psi^2)$ 把第 $m$ 個角向係數乘上 $e^{-im\eta_i}$。用同一個特徵函數，

$$
\E\big[a_m(r)e^{-im\eta}\big]=a_m(r)\,e^{-m^2s_\psi^2/2} .
$$ (eq:rotblur)

這個式子是精確的，不需要假設角度很小。它看起來和半徑無關，其實關係藏在 $m$ 裡：在半徑 $r$ 處，切線方向週期為 $\lambda$ 的細節繞一圈有 $2\pi r/\lambda$ 個週期，所以 $m=2\pi r/\lambda$，

$$
e^{-m^2s_\psi^2/2}=\exp\Big(-2\pi^2\frac{(rs_\psi)^2}{\lambda^2}\Big).
$$

和式 [[eq:shiftblur]] 比較，角度誤差在半徑 $r$ 處等於大小為 $rs_\psi$ 的切向位移誤差。離中心越遠越糊，而且只糊切線方向，徑向的細節不受影響。

{{fig blur | 4,000 張無雜訊影像的平均。位移誤差把每顆球均勻抹開；角度誤差只抹切線方向，外圈的球拉成弧形，中心不變。右邊兩張是保留的振幅，橘線是式 [[eq:shiftblur]] 與式 [[eq:rotblur]]。}}

{{out blur}}

用這個關係可以估需要的角度精度。Sigworth 以模擬影像測試 projection matching，SNR 與實際資料相當時角度誤差的標準差約 1.7°；SNR 減半，誤差變成 3°；再減半，10° 以上的誤差就很常見 [@sigworth2016]。取 1.7° 與半徑 65 像素，外緣的切向誤差是 $65\times0.0297=1.9$ 像素，週期 6 像素的切向細節只剩 13%。

搜尋的格點間距也是一種誤差。角度每 $\Delta$ 取一點，殘餘誤差大致均勻分布在 $\pm\Delta/2$，第 $m$ 個係數乘上 $\sin(m\Delta/2)/(m\Delta/2)$。要讓外緣的誤差不超過半個像素，需要 $\Delta\le1/r$ 弧度；$r=64$ 時約是 0.9°。

{{run blur | 位移與角度誤差的模擬}}

## 雜訊讓對齊錯多少 {#failure}

對齊的錯誤有兩種。一種是峰找對了，但位置偏一點；另一種是整個選到別的峰。兩者的行為完全不同。

### 小誤差：正比於 $1/\sqrt{\mathrm{SNR}}$

::: proof 峰值附近的線性化
令 $b(\theta)$ 是參考影像沿某個方向（水平位移、垂直位移或角度）變換 $\theta$ 的結果，真值取 $\theta=0$，$y=b(0)+\varepsilon$。能量不隨 $\theta$ 改變，對 $\|b(\theta)\|^2=\text{常數}$ 微分一次、兩次：

$$
\langle b,b'\rangle=0,\qquad \langle b,b''\rangle=-\|b'\|^2 .
$$

估計值 $\widehat\theta$ 讓 $\langle y,b(\theta)\rangle$ 達到最大，一階條件是 $\langle b(0)+\varepsilon,\,b'(\widehat\theta)\rangle=0$。用 $b'(\widehat\theta)\approx b'(0)+\widehat\theta\,b''(0)$，並略去 $\widehat\theta\,\langle\varepsilon,b''\rangle$ 這個二階小量：

$$
\begin{aligned}
0&\approx\langle b,b'\rangle+\widehat\theta\langle b,b''\rangle+\langle\varepsilon,b'\rangle\\
&=-\widehat\theta\,\|b'\|^2+\langle\varepsilon,b'\rangle .
\end{aligned}
$$

所以 $\widehat\theta\approx\langle\varepsilon,b'\rangle/\|b'\|^2$，平均為 0，變異數是 $\sigma^2\|b'\|^2/\|b'\|^4=\sigma^2/\|b'\|^2$。
:::

$$
\Var(\widehat\theta)\approx\frac{\sigma^2}{\|b'(0)\|^2} .
$$ (eq:crb)

這也是參考已知時的 Cramér–Rao 下界。$\|b'\|^2$ 量的是「動一點點，影像改變多少」。對水平位移，$\|b'\|^2$ 正比於 $\sum_k|2\pi k_1|^2|\widehat a(k)|^2$，高頻能量越多，位移定得越準。對旋轉，離中心遠的結構移動得多，貢獻也大。一顆近似圓形的蛋白質，$\|b'\|$ 對角度幾乎為 0，再多技巧也無法把它轉正。

這個下界和影像張數無關。就算參考 $a$ 完全已知、手上有一百萬張影像，第 $i$ 張影像的姿態仍然只能從第 $i$ 張影像得知。多張影像的情形也已有理論分析 [@aguerrebere2016]。

### 大錯：選到別的峰

先比較兩個候選：正確的 $g$ 與錯誤的 $g'$。

::: proof 兩個候選之間選錯的機率
分數差是 $D=\langle y,\,g\cdot a-g'\cdot a\rangle$，其中 $y=g\cdot a+\varepsilon$。令 $\Delta=\|g\cdot a-g'\cdot a\|$。因為 $\|g\cdot a\|=\|g'\cdot a\|=\|a\|$，$\Delta^2=2\|a\|^2-2\langle g\cdot a,g'\cdot a\rangle$，

$$
\begin{aligned}
\E D&=\|a\|^2-\langle g\cdot a,\,g'\cdot a\rangle=\tfrac12\Delta^2,\\
\Var D&=\sigma^2\Delta^2 .
\end{aligned}
$$

$D$ 是常態，選錯就是 $D<0$：

$$
P(D<0)=\Phi\Big(-\frac{\Delta^2/2}{\sigma\Delta}\Big)=\Phi\Big(-\frac{\Delta}{2\sigma}\Big).
$$

對所有錯誤候選取聯集上界，$P(\text{選錯})\le\sum_{g'}\Phi\big(-\|g\cdot a-g'\cdot a\|/2\sigma\big)$。這個界不需要正交的假設，只要求 $\Delta>0$。影像本身有旋轉對稱時，有些姿態的 $g\cdot a$ 完全相同，要先當成同一個候選。
:::

重點在 $\Delta$，不在 SNR 本身。影像轉 180° 後若和原來很像，$\Delta$ 就小，這兩個角度就很容易混淆。

候選很多時，要問的是一堆錯誤候選中最高的那一個。假設 $M$ 個候選的模板兩兩正交，每個分數除以 $\sigma\|a\|$ 之後，正確的是 $N(q,1)$，其餘是 $N(0,1)$，互相獨立，其中 $q=\|a\|/\sigma$。於是

$$
P(\text{選對})=\int_{-\infty}^\infty\phi(u-q)\,\Phi(u)^{M-1}du .
$$ (eq:pc)

::: proof 最大值大約是 $\sqrt{2\ln M}$
設 $\xi_1,\dots,\xi_M\sim N(0,1)$，$m=\max_j\xi_j$。對任何 $\lambda>0$，由 Jensen 不等式，

$$
\begin{aligned}
e^{\lambda\E m}&\le\E e^{\lambda m}=\E\max_je^{\lambda\xi_j}\\
&\le\sum_j\E e^{\lambda\xi_j}=M\,e^{\lambda^2/2},
\end{aligned}
$$

取對數得 $\E m\le\frac{\ln M}\lambda+\frac\lambda2$。右邊在 $\lambda=\sqrt{2\ln M}$ 最小，值為 $\sqrt{2\ln M}$。這個上界不需要獨立；獨立時，$M\to\infty$ 的比值趨近 1。
:::

正確候選要高過雜訊的最大值，需要

$$
\frac{\|a\|}\sigma\gtrsim\sqrt{2\ln M}\quad\Longleftrightarrow\quad d\cdot\mathrm{SNR}\gtrsim2\ln M ,
$$ (eq:detect)

後面那個寫法把影像的平均值扣掉，$\|a\|^2=d\cdot\Var(a)$。$M$ 只以對數出現，搜尋範圍加倍的影響很小；像素數 $d$ 則是線性的，粒子越大越容易對齊。

{{fig failure | 左：正交候選，線是式 [[eq:pc]]，點是模擬，虛線是 $\sqrt{2\ln M}$。右：真實形狀的粒子影像，找旋轉與半徑 4 像素內的位移。}}

{{out failure}}

右圖用的是粒子影像。小誤差隨 SNR 下降而緩慢增加，和式 [[eq:crb]] 的預測接近，略高的部分來自內插與有限的格點。大錯的比例則在 SNR 0.05 以下迅速竄升，0.0125 時已有 {{v failure.bad5:.0%}}。

這時 $\|a\|/\sigma$ 還有 {{v failure.mf5:.1f}}，高過 $M=20{,}000$ 的門檻 {{v failure.M1:.1f}}，為什麼近半數還是錯了？因為粒子影像的模板並不正交。旋轉後的影像彼此相似，中心那顆球更是怎麼轉都不變，$\Delta$ 遠小於正交時的 $\sqrt2\|a\|$。正交模型給的是樂觀的門檻，真實的門檻要看聯集上界裡最小的那些 $\Delta$。

{{run failure | 對齊失敗率的計算與模擬}}

### 參考本身也有雜訊

用另一張含雜訊的影像 $y_j$ 當參考時，相關多出雜訊乘雜訊的項：

$$
\langle g_i\cdot a+\varepsilon_i,\ g_j\cdot a+\varepsilon_j\rangle=\underbrace{\langle g_i\cdot a,g_j\cdot a\rangle}_{\text{最大 }\|a\|^2}+\underbrace{\langle g_i\cdot a,\varepsilon_j\rangle+\langle\varepsilon_i,g_j\cdot a\rangle}_{\text{變異數 }2\sigma^2\|a\|^2}+\underbrace{\langle\varepsilon_i,\varepsilon_j\rangle}_{\text{變異數 }d\sigma^4}.
$$

低 SNR 時最後一項主導，訊號與標準差之比是 $\|a\|^2/(\sqrt d\sigma^2)=\sqrt d\cdot\mathrm{SNR}$，而乾淨參考是 $\sqrt{d\cdot\mathrm{SNR}}$。取 $d=2304$、SNR 0.05，乾淨參考的比值是 10.7，兩兩比較只有 2.4，低於幾千個候選的門檻。這就是為什麼要先有好的平均影像，而不是拿影像兩兩對齊。

## 沒有參考時怎麼開始 {#reffree}

無參考對齊（reference-free alignment）[@penczek1992] 不指定參考，直接找一組姿態讓擺正後的影像彼此最像：

$$
\min_{g_1,\dots,g_n}\ \sum_{i=1}^n\big\|g_i^{-1}\cdot y_i-\bar a\big\|^2,\qquad \bar a=\frac1n\sum_{i=1}^ng_i^{-1}\cdot y_i .
$$

::: proof 等於讓平均影像的能量最大，而且交替更新不會變差
令 $z_i=g_i^{-1}\cdot y_i$。假設變換保持能量，$\|z_i\|=\|y_i\|$，

$$
\sum_i\|z_i-\bar a\|^2=\sum_i\|z_i\|^2-n\|\bar a\|^2=\sum_i\|y_i\|^2-n\|\bar a\|^2 .
$$

第一項是常數，所以最小化離散程度等於最大化 $\|\bar a\|^2$。擺對的時候訊號同相相加，能量最大。

再看迭代。把目標寫成 $J(\{g_i\},b)=\sum_i\|g_i^{-1}\cdot y_i-b\|^2$。固定 $b$，每張影像各自取最小：

$$
\|g_i^{-1}\cdot y_i-b\|^2=\|y_i\|^2-2\langle y_i,\,g_i\cdot b\rangle+\|b\|^2,
$$

也就是對齊到 $b$。固定姿態，最佳的 $b$ 是平均。兩步都不會讓 $J$ 變大，$J\ge0$，所以 $J$ 收斂。它和 $k$-means 一樣，收斂的是目標值；停下來的地方，固定任一組變數都無法再改善另一組，但不保證是全域最小。
:::

{{steps reffree-steps | 無參考對齊：150 張 SNR 0.15 的影像，角度從亂數開始}}

起點是一團圓形的模糊影像，它完全沒有角度資訊，卻標出了粒子的中心，也就是先解決了位移。第一輪的角度大多不對，但只要有一點點不對稱被放大，下一輪的平均就更清楚，幾輪之後姿態誤差降到 {{v reffree.erl:.1f}} 像素。

這種「自己拉自己」的過程需要夠高的 SNR。下圖從三個不同的亂數起點重跑，看同一張影像在兩次結果中的姿態是否一致。

{{fig stability | 150 張影像的無參考對齊。藍線不需要真值，實際資料也算得出來。}}

SNR 0.1 以上，三次結果完全一致；0.05 時一致的比例只剩 {{v reffree.s2:.0%}}。ISAC 的補充材料做過類似的測試：100 張同一投影的影像，SNR 大於 0.25 時對齊很穩定，小於 0.1 時基本上是隨機的，中間的過渡帶很窄 [@yang2012]。數字會隨影像大小、張數與形狀改變，急遽的轉折則是共同的。

{{run reffree | 無參考對齊與穩定性測試}}

::: info 不同方向的影像不能全部一起對齊
如果資料包含各種投影方向，就不存在一組平面內角度能讓所有鄰近方向的影像同時對齊。Zhao 與 Singer 指出，這是毛球定理（hairy ball theorem）的結果：球面上沒有處處不為零的連續切向量場 [@zhao2014]。所以要先分類，或只對齊相鄰方向的影像，見[[classification_2d]]。
:::

### 雜訊也會被「對齊」 {#einstein}

低 SNR 時還有一個更隱微的問題。對齊挑的是相關最高的姿態，而雜訊也有相關比較高的時候。把純雜訊對齊到參考 $a$，令 $\widehat g_i=\argmax_g\langle\varepsilon_i,g\cdot a\rangle$，則

$$
\begin{aligned}
\Big\langle\frac1n\sum_i\widehat g_i^{-1}\cdot\varepsilon_i,\ a\Big\rangle
&=\frac1n\sum_i\langle\varepsilon_i,\ \widehat g_i\cdot a\rangle\\
&=\frac1n\sum_i\max_g\langle\varepsilon_i,\ g\cdot a\rangle
\ \longrightarrow\ \sigma\|a\|\cdot\E\max_g\xi_g>0 ,
\end{aligned}
$$ (eq:efn)

$\xi_g=\langle\varepsilon,g\cdot a\rangle/\sigma\|a\|$ 是標準常態。和 $a$ 無關的成分隨 $n$ 平均掉，這一項卻不會變小。張數越多，參考的影子越清楚。

{{fig einstein | 3,000 張純雜訊影像，沒有任何粒子。對齊到左邊的參考再平均，平均裡就出現了參考的樣子。中央的亮點來自內插：位移取整數時，只有旋轉中心的像素不必內插，沒有被抹平。}}

{{out einstein}}

3,000 張純雜訊的平均與參考的相關有 {{v einstein.cc:.2f}}；不對齊、隨機擺放再平均，相關是 {{v einstein.cr:.2f}}。候選有 5,880 個，最大值卻只有 {{v einstein.m:.2f}}，遠低於 $\sqrt{2\ln M}=${{v einstein.ub:.2f}}，再次說明相鄰的姿態高度相關，等效的獨立候選只有十來個。

這個現象有個名字叫 Einstein from noise，因為常用的示範是把雜訊對齊到愛因斯坦的照片 [@henderson2013]，它的統計性質也有嚴格分析 [@balanov2026]。真實資料裡的雜訊同樣會往參考靠攏，所以拿來對齊的參考和拿來驗證的資料必須分開，見[[resolution]]。

{{run einstein | 純雜訊的對齊}}

## 不估姿態，直接估影像 {#mra}

到這裡為止，SNR 太低時每條路都卡在同一個地方：姿態估不準。但我們真正要的是 $a$，姿態只是中間產物。能不能跳過它？

把問題簡化到最小。一維訊號 $x\in\R^L$，每次觀測被循環平移一個未知的量：

$$
y_i=T_{\ell_i}x+\varepsilon_i,\qquad (T_\ell x)(j)=x(j-\ell),\qquad \varepsilon_i\sim N(0,\sigma^2I_L),
$$ (eq:mra)

其中 $\ell_i$ 在 $\{0,\dots,L-1\}$ 上均勻分布。

這叫多參考對齊（multi-reference alignment，MRA）模型。電顯文獻裡的「多參考對齊」指的是把影像對齊到好幾張參考的演算法，是另一回事。位移不均勻時，也可以自己把每個觀測再隨機平移一次，化成這個模型。這樣做會丟掉原本的分布所帶的資訊，後面會看到差別。

### 平移不變量

平移只改變離散 Fourier 轉換（discrete Fourier transform，DFT）的相位：$\widehat{T_\ell x}(k)=\widehat x(k)e^{-2\pi ik\ell/L}$。把相位消掉的組合就不受平移影響：

$$
\begin{aligned}
\text{總和}\quad&\widehat x(0),\\
\text{功率譜}\quad&P(k)=\widehat x(k)\overline{\widehat x(k)}=|\widehat x(k)|^2,\\
\text{雙頻譜}\quad&B(k_1,k_2)=\widehat x(k_1)\,\widehat x(k_2)\,\overline{\widehat x(k_1+k_2)} .
\end{aligned}
$$

平移在雙頻譜的三項裡造成的相位加起來是 $-2\pi\ell(k_1+k_2-(k_1+k_2))/L=0$。功率譜給出每個頻率的振幅，但丟掉相位；雙頻譜留住了相位之間的關係。

不變量的好處是可以直接對觀測取平均，不用知道 $\ell_i$。但雜訊會留下偏差，要扣掉。

::: proof 功率譜與雙頻譜的偏差
$\widehat y=\widehat x+\widehat\varepsilon$（把平移併入 $\widehat x$，不變量不受影響）。DFT 不除以 $L$ 時，$\E[\widehat\varepsilon(k)\overline{\widehat\varepsilon(k')}]=L\sigma^2\mathbf 1\{k=k'\}$，而且 $\overline{\widehat\varepsilon(k)}=\widehat\varepsilon(-k)$。功率譜：

$$
\E|\widehat y(k)|^2=|\widehat x(k)|^2+2\,\mathrm{Re}\,\overline{\widehat x(k)}\,\E\widehat\varepsilon(k)+\E|\widehat\varepsilon(k)|^2=P(k)+L\sigma^2 .
$$

雙頻譜展開有八項。只含一個 $\widehat\varepsilon$ 的項平均為 0；三個 $\widehat\varepsilon$ 相乘是奇次動差，也是 0。剩下兩個雜訊、一個訊號的三項：

$$
\begin{aligned}
&\widehat x(k_1)\,\E\big[\widehat\varepsilon(k_2)\overline{\widehat\varepsilon(k_1+k_2)}\big]=\widehat x(0)\,L\sigma^2\,\mathbf 1\{k_1=0\},\\
&\widehat x(k_2)\,\E\big[\widehat\varepsilon(k_1)\overline{\widehat\varepsilon(k_1+k_2)}\big]=\widehat x(0)\,L\sigma^2\,\mathbf 1\{k_2=0\},\\
&\overline{\widehat x(k_1+k_2)}\,\E\big[\widehat\varepsilon(k_1)\widehat\varepsilon(k_2)\big]=\widehat x(0)\,L\sigma^2\,\mathbf 1\{k_1+k_2=0\}.
\end{aligned}
$$

三項都正比於 $\widehat x(0)$，也就是訊號平均的 $L$ 倍。先算出所有觀測共同的平均值，從每個觀測減掉，偏差就消失了。這時估的是去掉平均之後那個訊號的雙頻譜，含有零頻率的組合都是 0；反演只用非零頻率，最後再把平均加回去。
:::

所以估計式是

$$
\widehat P(k)=\frac1n\sum_i|\widehat y_i(k)|^2-L\sigma^2,\qquad
\widehat B(k_1,k_2)=\frac1n\sum_i\widehat{\widetilde y}_i(k_1)\,\widehat{\widetilde y}_i(k_2)\,\overline{\widehat{\widetilde y}_i(k_1+k_2)},
$$ (eq:inv)

$\widetilde y_i=y_i-\bar y$。$\sigma^2$ 要另外知道，可以從背景估計。

有了 $\widehat B$，相位可以由低頻往高頻逐一推出。寫 $\widehat x(k)=|\widehat x(k)|e^{i\varphi_k}$，$B(1,k-1)$ 的相位是 $\varphi_1+\varphi_{k-1}-\varphi_k$，所以

$$
\varphi_k=\varphi_1+\varphi_{k-1}-\arg B(1,k-1).
$$

$\varphi_1$ 本身由頻率繞回一圈的條件（$k_1+k_2$ 超過 $L$）決定，只能確定到 $2\pi/L$ 的倍數，正好對應整數平移。逐步推會累積誤差，實際上會把所有的 $(k_1,k_2)$ 一起做最小平方。這樣做需要每個頻率都有訊號；某個 $\widehat x(k)$ 是 0，鏈條就可能在那裡斷掉。Bendory 等人整理了多種反演演算法 [@bendory2018]。

### EM：把平移積分掉

另一條路是最大概似。給定目前的 $x$，E 步算每個平移的後驗機率：

$$
w_{i\ell}=\frac{\exp\big(\langle y_i,T_\ell x\rangle/\sigma^2\big)}{\sum_{\ell'}\exp\big(\langle y_i,T_{\ell'}x\rangle/\sigma^2\big)},
$$

$\|T_\ell x\|^2$ 不隨 $\ell$ 改變，所以約掉了。M 步對 $\sum_i\sum_\ell w_{i\ell}\|y_i-T_\ell x\|^2$ 微分：

$$
\sum_{i,\ell}w_{i\ell}\,T_\ell^{-1}(y_i-T_\ell x)=0\quad\Longrightarrow\quad
x\leftarrow\frac1n\sum_{i=1}^n\sum_{\ell=0}^{L-1}w_{i\ell}\,T_\ell^{-1}y_i .
$$ (eq:mraem)

和無參考對齊相比，唯一的差別是把「移到最像的位置」換成「依機率移到所有位置」。SNR 高時權重集中在一點，兩者相同；SNR 低時權重接近均勻，每張影像只貢獻一點點，但不會把雜訊押在錯的位置上。概似不下降的證明見[[em_inference]]。

{{code mra}}

### 三種做法的比較 {#mracompare}

{{fig mra | 長度 11 的訊號、20,000 個觀測。左：相對平方誤差（扣掉共同平移）。硬對齊是反覆「對齊到最像的位置、再平均」，而且從真值開始。右：EM 收斂所需的迭代次數。}}

{{out mra}}

SNR 在 3 以上，所有方法和「已知位移」差不多好。SNR 降到 0.1，已知位移的誤差只有 {{v mra.o6:.4f}}，硬對齊卻高達 {{v mra.h6:.2f}}。它從真值出發，所以問題不在局部極小：式 [[eq:efn]] 的偏差把估計拉離了真值，影像再多也沒有用。

EM 與雙頻譜繼續有效，誤差分別是 {{v mra.e6:.4f}} 與 {{v mra.b6:.4f}}。代價在速度：EM 的迭代次數從 SNR 10 的 2 次增加到 SNR 0.1 的 250 次左右，每次都要掃過所有資料。雙頻譜只掃一次。在 Bendory 等人的實驗中，EM 的誤差也較小，但計算慢得多 [@bendory2018]。

兩條曲線在 SNR 0.56 到 0.10 之間的斜率是 {{v mra.sb:.1f}}（雙頻譜）與 {{v mra.se:.1f}}（EM），已知位移時理論值是 $-1$。接下來解釋為什麼會變陡。

## 為什麼需要 $1/\mathrm{SNR}^3$ 張影像 {#complexity}

這一節把平均扣掉後的 $x$ 縮放成 $\|x\|=1$，所以 $\mathrm{SNR}\propto1/\sigma^2$。理論文獻定義 $\mathrm{SNR}=\|x\|^2/\sigma^2$，等於本站每像素 SNR 的 $L$ 倍；$L$ 固定時兩者只差常數，不影響次方。

**上界的直覺。** 已知位移時，平均 $n$ 個觀測的誤差是 $L\sigma^2/n$，要固定的精度，$n\propto\sigma^2\propto1/\mathrm{SNR}$。不知道位移，只能用不變量。低 SNR 時：

- 功率譜的單次觀測以 $|\widehat\varepsilon|^2$ 為主，變異數約 $\sigma^4$，需要 $n\propto\sigma^4$。
- 雙頻譜的單次觀測以三個 $\widehat\varepsilon$ 的乘積為主，變異數約 $\sigma^6$，需要 $n\propto\sigma^6$。

平均與功率譜決定不了相位，非用三階不可，所以 $n\propto\sigma^6\propto1/\mathrm{SNR}^3$。

{{flow moments | 動差的階梯。階數越高看到的越多，需要的影像也越多。}}

**下界：換任何方法都一樣。** 上面只說明「不變量法」需要這麼多。有趣的是，沒有方法能做得更好。

::: proof 兩個訊號有多難分辨，取決於第一個不同的動差
令 $\varphi$ 是 $N(0,\sigma^2I)$ 的密度，$T$ 是隨機平移。訊號 $x$ 的觀測密度除以 $\varphi$ 是

$$
f_x(y)=\E_T\exp\Big(\frac{\langle y,Tx\rangle}{\sigma^2}-\frac{\|x\|^2}{2\sigma^2}\Big).
$$

取另一個訊號 $v$ 與獨立的隨機平移 $T'$。用 $\E_{y\sim\varphi}e^{\langle y,b\rangle/\sigma^2}=e^{\|b\|^2/2\sigma^2}$，取 $b=Tx+T'v$，

$$
\begin{aligned}
\int f_xf_v\,\varphi\,dy
&=\E_{T,T'}\exp\Big(\frac{\|Tx+T'v\|^2-\|x\|^2-\|v\|^2}{2\sigma^2}\Big)\\
&=\E_{T,T'}\exp\Big(\frac{\langle Tx,T'v\rangle}{\sigma^2}\Big)\\
&=\sum_{r=0}^\infty\frac1{r!\,\sigma^{2r}}\,\E_{T,T'}\langle Tx,T'v\rangle^r .
\end{aligned}
$$

令 $M_r(x)=\E_T[(Tx)^{\otimes r}]$ 是 $r$ 階動差張量。因為 $\langle u,w\rangle^r=\langle u^{\otimes r},w^{\otimes r}\rangle$，最後的期望值就是 $\langle M_r(x),M_r(v)\rangle$。把 $(x,x)$、$(x,v)$、$(v,v)$ 三種組合合起來：

$$
\int(f_x-f_v)^2\varphi\,dy=\sum_{r=1}^\infty\frac{\|M_r(x)-M_r(v)\|^2}{r!\,\sigma^{2r}} .
$$

若 $x$ 與 $v$ 的前兩階動差（平均與功率譜）相同，總和從 $r=3$ 開始，$\sigma$ 大時整體約為 $\sigma^{-6}\|M_3(x)-M_3(v)\|^2/6$。

左邊是兩個分布的卡方型距離（以 $\varphi$ 為底；與以其中一個分布為底只差有界的倍數，因為 $\|v\|=1$、平均為 0 時，由 Jensen 不等式 $f_v\ge e^{-1/2\sigma^2}$）。單次觀測的 Kullback–Leibler 距離不超過卡方距離，獨立觀測可以相加，所以 $n$ 次的總距離至多是 $Cn\sigma^{-6}$。它小於常數時，沒有任何檢定能可靠分辨 $x$ 與 $v$，於是必須有 $n\gtrsim\sigma^6$。
:::

每個振幅相同、相位不同的訊號，前兩階動差都一樣，所以這樣的一對永遠存在。這個論證也解釋了整條階梯：第一個能分辨兩個訊號的動差是 $r$ 階，就需要 $1/\mathrm{SNR}^r$ 張影像。

### 定理實際上說了什麼

三篇論文的條件不完全相同，引用時要分清楚。

| 論文 | 設定 | 結論 |
|---|---|---|
| [-@perry2019] | 一般（generic）訊號，所有 $\lvert\widehat x(k)\rvert$ 有正的下界，$\sigma\ge1$ | 任何方法都需要 $n\gtrsim\sigma^6$；三階張量分解在多項式時間達到 |
| [-@bandeira2020mra] | $\sigma^2$ 已知，位移可以是任意實數（連續的相位平移），不為 0 的正頻率都不超過 $s$（$s\ge2$）且振幅有正的下界，極小化極大風險 | 最壞情況的誤差是 $\sigma^{2s-1}/\sqrt n$ |
| [-@bendory2018] | DFT 沒有零點 | 雙頻譜估計在 $n\ge C(\sigma^2+\sigma^6)$ 時達到固定精度 |

第二列的 $s=2$ 給 $\sigma^3/\sqrt n$，平方後就是 $\sigma^6/n$。$s$ 更大時會出現更慢的速度，那是針對刻意挑選、某些頻率剛好是 0 的訊號；一般訊號仍是 $\sigma^6$。三者都固定維度 $L$，常數和 $L$ 的關係不在結論裡，也都假設一維的週期訊號與白雜訊。

均勻分布也很關鍵。如果位移不是均勻、也沒有週期性，二階動差就含有位移分布帶來的相位資訊，樣本複雜度降為 $1/\mathrm{SNR}^2$ [@abbe2019]。

這個三次方在理論出現之前就有人看到了。Sigworth 在 1998 年以最大概似對齊二維影像，發現低 SNR 時重建影像的 SNR 大約隨資料 SNR 的三次方下降 [@sigworth1998]。我們的模擬在有限的 SNR 範圍內量到 {{v mra.se:.1f}} 與 {{v mra.sb:.1f}}，正在從高 SNR 的 $-1$ 轉向 $-3$。

::: key 實驗上的意義
在低 SNR 區，SNR 加倍，需要的影像張數可以少到八分之一，而不是一半。更好的偵測器、更薄的冰、更準的位移校正，效果都會被這個次方放大。反過來，SNR 掉一點，光靠多收影像很難補回來。
:::

## 從兩兩比較到整體一致：角度同步化 {#sync}

不想依賴初始參考，還有一個辦法：先把影像兩兩對齊，得到兩張影像的相對旋轉 $\delta_{ij}\approx\theta_i-\theta_j$，再找一組最符合所有量測的 $\theta_1,\dots,\theta_n$。這叫角度同步化（angular synchronization）[@singer2011]。

低 SNR 時，大部分兩兩量測是錯的。Singer 的模型假設每一對以機率 $p$ 正確，否則在 $[0,2\pi)$ 均勻分布。把量測放進 Hermitian 矩陣

$$
H_{ij}=e^{i\delta_{ij}}\ (i\ne j),\qquad H_{ii}=0,
$$

並令 $z_i=e^{i\theta_i}$。正確的量測滿足 $H_{ij}=z_i\overline{z_j}$。最大化符合程度就是

$$
\max_{|u_1|=\cdots=|u_n|=1}\ u^*Hu ,
$$ (eq:sync)

每個元素都要在單位圓上，這是非凸問題。有兩種放寬方式。

**特徵向量法。** 把 $n$ 個限制換成一個 $\|u\|^2=n$，答案是 $H$ 的最大特徵值的特徵向量 $v$，再取 $\widehat\theta_i=\arg v_i$。

**半正定規劃（semidefinite programming，SDP）。** 令 $\Theta=uu^*$，目標變成 $\tr(H\Theta)$，限制是 $\Theta\succeq0$、$\Theta_{ii}=1$、秩為 1。拿掉秩的限制就是凸問題。它保留了每個元素的限制，但變數是 $n\times n$ 的矩陣，計算較重。Singer 的數值實驗中，兩者準確度相當，特徵向量法快得多。

::: proof 多少正確的量測才夠
錯誤量測的平均是 0，所以 $\E H_{ij}=p\,z_i\overline{z_j}$，變異數為 $1-p^2$。寫成

$$
H=p\,zz^*+R,\qquad \E R=0,\quad\Var R_{ij}=1-p^2
$$

（對角線的差異可忽略）。$R$ 的特徵值依 Wigner 半圓律分布在 $\pm2\sqrt{n(1-p^2)}$ 內。$H$ 的特徵值 $\lambda$ 若不是 $R$ 的特徵值，$(\lambda I-R)v=p\,z(z^*v)$，左乘 $z^*(\lambda I-R)^{-1}$ 得

$$
1=p\,z^*(\lambda I-R)^{-1}z\approx np\,h(\lambda),\qquad h(\lambda)=\frac1n\tr(\lambda I-R)^{-1}.
$$

半圓律的 $h$ 滿足 $\lambda=\frac1h+n(1-p^2)h$。代入 $h=1/(np)$：

$$
\lambda_1=np+\frac{1-p^2}p .
$$

它要離開雜訊範圍，$h$ 必須落在 $h<1/\sqrt{n(1-p^2)}$ 的那一支，也就是 $np>\sqrt{n(1-p^2)}$，$p$ 很小時就是 $p>1/\sqrt n$。這和[[dimension_reduction]]的 BBP 相變是同一個計算。
:::

{{fig sync | 400 個角度，每一對以機率 $p$ 量到正確的差，否則是亂數。左：8 次重複的平均。右：最大特徵值離開半圓。}}

{{out sync}}

$p=0.1$ 時九成的量測是亂的，特徵向量法的相關仍有 {{v sync.e10:.2f}}；全部只和第 1 張比，相關只有 {{v sync.s10:.2f}}。差別在於每張影像用到的證據：前者綜合了 $n$ 個量測，後者只有一個。門檻 $1/\sqrt n$ 隨張數下降，張數夠多，雜訊很大的量測也能用。

{{run sync | 特徵向量法的同步化}}

這個模型和實際影像有一個落差：它假設各對的錯誤互相獨立。實際上 $n$ 張影像只有 $n$ 份雜訊，卻產生 $n^2/2$ 個量測，第 $i$ 張特別差的話，和它有關的量測會一起錯。所以同步化繞不過[[#complexity]]的下界，它適合用在 SNR 尚可、或已經初步平均過的影像。同樣的想法換成三維旋轉，就是由共同線決定角度的方法，見[[orientation]]。

## 算得更快 {#fast}

二維分類要把幾十萬張影像和上百個類別比較，每一對又有上萬個姿態。加速的方法大致有三類。

### 選對表示法

Barnett 等人的重建演算法把影像放在極座標的 Fourier 格點上，比較影像與模板時，平面內旋轉就用[[#polar]]的角向 FFT 一次算完，每張影像對所有模板的比較因此是 $O(K^4)$，$K$ 是最高頻率 [@barnett2017]。那篇論文假設平面位移已知。

加上位移之後，麻煩在於平移會把不同的角頻率混在一起。位移 $\delta$ 在 Fourier 空間乘上的相位可以用 Jacobi–Anger 展開。令 $k=(\kappa,\omega)$、$\delta=(|\delta|,\alpha)$：

$$
e^{-2\pi ik\cdot\delta}=e^{-2\pi i\kappa|\delta|\cos(\omega-\alpha)}=\sum_{q=-\infty}^\infty(-i)^qJ_q(2\pi\kappa|\delta|)\,e^{iq(\omega-\alpha)} .
$$

$J_q$ 是 Bessel 函數。角頻率 $m$ 的係數乘上它，會散到 $m+q$。但 $|\delta|$ 只有幾個像素時，$|q|$ 超過 $2\pi\kappa|\delta|$ 之後 $J_q$ 迅速趨近 0，而且 $J_q(2\pi\kappa|\delta|)$ 看成 $\kappa$ 與 $|\delta|$ 的二元函數，可以用少數幾項「$\kappa$ 的函數乘上 $\delta$ 的函數」近似。Rangan 等人據此對平移核做奇異值分解，秩 $H$ 只由最大位移與要求的精度決定，每對影像的代價是 $O(HL(L+N))$，次像素的位移格點幾乎不增加成本；他們在電顯的例子中得到 3 到 10 倍的加速 [@rangan2020]。

### 先粗後細

先用低解析度的影像在粗格點上搜尋，再縮小範圍。低頻的相關曲面平滑，格點間隔小於峰的寬度時，通常不會漏掉主峰。RELION 的二維分類預設每 10° 取一個角度、位移半徑 6 像素、間距 2 像素，再自動對機率高的格子細分一倍。AlignPCA-2D 從 8° 與 5 像素開始，後期縮到 2° 與 1 像素 [@alignpca2026]。

### 分支界限：刪掉不可能的 {#bnb}

粗到細的風險是粗的階段就丟掉正確答案。分支界限（branch and bound）用上界保證，或以很高的機率保證，不會誤刪。

::: proof 由低頻分數推出完整分數的上界
把相關拆成半徑 $r$ 以內的低頻與以外的高頻：

$$
C(g)=\underbrace{\langle(g\cdot a)_{\le r},\,y_{\le r}\rangle}_{C_{\rm low}(g)}+\langle(g\cdot a)_{>r},\,y_{>r}\rangle .
$$

高頻項代入 $y_{>r}=(g_0\cdot a)_{>r}+\varepsilon_{>r}$，令 $h=\|a_{>r}\|$（旋轉與位移不改變它）。由 Cauchy–Schwarz，訊號部分至多 $h^2$；雜訊部分是 $N(0,\sigma^2h^2)$，以極高機率不超過 $4\sigma h$。所以

$$
C(g)\le C_{\rm low}(g)+h^2+4\sigma h .
$$

任選一個候選 $g_1$ 算出完整的 $C(g_1)$。凡是 $C_{\rm low}(g)+h^2+4\sigma h<C(g_1)$ 的 $g$，在這個上界成立時，完整分數比 $g_1$ 低，可以刪除。

「極高機率」說的是一個候選。單尾超過 4 個標準差的機率是 $3.2\times10^{-5}$，一萬個候選加起來最多約 0.3；要讓整次搜尋都不誤刪，倍數要隨候選數提高，見[[orientation]]。
:::

$r$ 小的時候 $C_{\rm low}$ 便宜，但上界鬆；$r$ 增加，上界變緊，此時剩下的候選已經不多。粒子的能量集中在低頻，$h$ 下降得很快，這是方法有效的原因。

{{fig bnb | 每張影像 4,410 個候選姿態，40 張影像的平均。雜訊越大，刪得越慢。}}

{{out bnb}}

SNR 0.1 時，總乘法次數是窮舉的 {{v bnb.c1:.0%}}，找到的答案和窮舉完全相同。CryoSPARC 的三維精修用的是同一類想法：下界由低頻誤差與高頻模型的功率導出，並以機率方式處理雜訊；從約 24° 與 5 像素的格點開始，每次細分一倍，共七輪，低頻半徑從 12 個 Fourier 係數逐輪加倍 [@punjani2017]。

{{run bnb | 分支界限搜尋}}

## 實務設定 {#practice}

| 設定 | 太小或太大會怎樣 | 怎麼決定 |
|---|---|---|
| 位移範圍 | 太小找不到正確位置；太大增加計算與假峰 | 看位移分布，若堆在邊界就放大；先重新置中再縮小 |
| 角度間距 | 太粗，外圈模糊 | 外緣誤差 $r\Delta/2$ 低於目標解析度的幾分之一 |
| 圓形遮罩直徑 | 太小切掉結構；太大多收雜訊 | 略大於粒子的最長徑 |
| 高頻截止 | 太高，雜訊被對齊；太低，角度不準 | 對齊只用目前分半一致的頻率 |
| 像素大小 | 太細浪費計算 | 分類階段先縮小影像，Nyquist 略高於需要的解析度即可 |

判讀結果時，這幾個圖最有用：

- **位移的散布圖。** 應該是以原點為中心的一團。整團偏一邊是挑粒子時的系統偏差；沿某個方向拉長，可能是鄰近的粒子也在框裡。
- **角度的直方圖。** 粒子在冰裡的平面內角度應該接近均勻。集中在 0° 或 90°，通常表示對齊到了方框或影像處理留下的邊界。
- **換起點重跑的一致性。** 像[[#reffree]]的圖那樣，它不需要真值。SNR 在轉折附近時，一致比例會先掉下來。
- **平均影像的中心與外圈。** 中心銳利、外圈糊，對照式 [[eq:rotblur]]，是角度誤差；整張一樣糊，是位移誤差或混了不同方向。

軟體的選擇看下一步要什麼。需要每個姿態的機率，就用保留整張相關圖的方法，窮舉旋轉或位移都可以；只要最佳姿態，可以用分支界限或交替更新。[[refinement]]會把同一套權衡搬到三維。

::: key 這一章的重點
- 白雜訊、變換保持能量這兩個條件成立時，最小平方對齊等於最大互相關。比較不同參考時，$\|a_k\|^2$ 不能省略。
- 位移用二維 FFT，旋轉在極座標用一維 FFT，但兩者必須一起找，因為中心錯了，旋轉的峰就消失。
- 位移誤差 $s$ 讓頻率 $k$ 衰減 $e^{-2\pi^2s^2|k|^2}$；角度誤差在半徑 $r$ 處相當於 $rs_\psi$ 的切向位移。
- 小誤差正比於 $1/\sqrt{\mathrm{SNR}}$，大錯則在某個 SNR 附近突然增加。低於這個門檻，硬對齊有偏差，加影像也救不回來。
- 不估姿態仍然可以估影像。EM 或雙頻譜都行，代價是需要 $1/\mathrm{SNR}^3$ 張影像，而且對一般訊號、均勻位移來說沒有方法能更好。
- 兩兩比較可以靠同步化合成整體一致的答案，門檻是正確比例超過 $1/\sqrt n$。
:::

這一章假設影像都來自同一個方向。真實資料混著上百個方向和不少壞粒子，要先分類才能對齊，要先對齊才能分類。[[dimension_reduction]]先處理怎麼把距離算得可靠，[[classification_2d]]再把對齊與分類合在一起。
