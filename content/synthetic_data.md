---
title: 合成資料：從模擬到完整流程的檢查
short: 合成資料與全流程
subtitle: 真實資料沒有標準答案，合成資料有。這一章產生一批帶真值的影像，把前面各章的模組接成一條流程，再量出每一步各損失多少。
formula: $\hat y_i(k)=H_i(k)\,e^{-2\pi ik\cdot t_i/L}\,\widehat V_{z_i}(R_i^{\top}k)+\hat\varepsilon_i(k),\qquad \E|\hat\varepsilon_i(k)|^2=\sigma^2(|k|)$
card: 分層產生影像、均勻取向、有色雜訊與白化、匹配分數、分類、分半精修、誤差歸因、實驗設計，以及和 RELION 交換資料。
---
[[model_building]]走完了最後一步。回頭看整條流程，每個模組都建立在前一個模組的輸出上：挑錯的影像進入分類，分錯的影像進入重建，取向的誤差又壓低解析度。最後的密度圖不好時，很難從圖本身看出是哪一步造成的。

合成資料可以回答這個問題，因為每張影像的取向、位移、類別與雜訊都是我們自己決定的。拿它可以做三件事：

- **檢查程式。** 答案已知，正負號、角度次序、單位寫錯，馬上看得出來。
- **量每一步的損失。** 把某一步的輸出換成真值，看最後的結果進步多少。
- **比較方法。** 在控制的條件下重複很多次，估計差異有多大、有多可靠。

它不能證明方法在真實資料上有效。真實資料裡有模型沒寫進去的東西，這一點留到[[#limits]]討論。

## 一層一層產生影像 {#layers}

### 成像模型的兩種寫法

第 $i$ 張影像屬於類別 $z_i$，取向 $R_i$，中心偏移 $t_i$ 個像素。實空間的寫法是

$$
y_i(x)=\big(h_i*(P_{R_i}V_{z_i})(\cdot-t_i)\big)(x)+\varepsilon_i(x),
$$ (eq:real)

$P_R$ 是投影，$h_i$ 是點擴散函數。換到 Fourier 空間，卷積變成乘上 CTF $H_i$，平移變成乘上相位，投影變成中央切片：

$$
\widehat y_i(k)=H_i(k)\,e^{-2\pi ik\cdot t_i/L}\,\widehat V_{z_i}(R_i\T k)+\widehat\varepsilon_i(k),\qquad k=(k_x,k_y,0).
$$ (eq:fourier)

兩式在數學上等價，推導見[[image_formation]]。程式裡它們是兩條不同的計算路徑，所以可以互相核對。下面用 ASPIRE 的 `Simulation` 走實空間：先投影，再平移，再套 CTF 濾波。另一邊用自己寫的切片算子走 Fourier 空間。

{{fig layers | 由上而下，每一列多加一層。最後兩欄是空框與聚集體，流程必須把它們挑掉。每張圖各自調整灰階。}}

{{out layers}}

兩條路徑的相對差異是 {{v layers.rel:.0e}}，剩下的是單精度與內插的誤差。更有用的是下面三行，它們故意各犯一個慣例上的錯：

- **取向忘記轉置**，相關剩下 {{v layers.r:.2f}}。它沒有掉到 0，因為低頻的形狀對取向不敏感。重建出來會是一團模糊但看似合理的密度。
- **位移正負號相反**，相關剩下 {{v layers.s:.2f}}。
- **CTF 正負號相反**，相關是 {{v layers.c:.0f}}。影像只是黑白顛倒，重建也會黑白顛倒，肉眼很容易忽略。

這三種錯都不會讓程式停下來。所以拿到任何一批資料，第一步是用已知的體積、已知的姿態算一次預測影像，和實際影像逐點比對。各套件的約定整理在[[conventions]]。

{{run layers | 分層產生影像，核對兩種寫法}}

### 觀看方向要怎麼抽

取向用三個角 $(\mathrm{rot},\mathrm{tilt},\mathrm{psi})$ 表示，前兩個決定觀看方向。想要方向在球面上均勻，三個角各自均勻抽樣是錯的。

::: proof 球面均勻等價於 $\cos(\mathrm{tilt})$ 均勻
球面上的面積元素是 $\sin\theta\,d\theta\,d\varphi$，$\theta$ 是 tilt，$\varphi$ 是 rot，總面積 $4\pi$。均勻分布在 $(\theta,\varphi)$ 上的密度是

$$
f(\theta,\varphi)=\frac{\sin\theta}{4\pi}=\underbrace{\frac{1}{2\pi}}_{\varphi}\cdot\underbrace{\frac{\sin\theta}2}_{\theta} .
$$

令 $u=\cos\theta$，$|du|=\sin\theta\,d\theta$，所以

$$
f_U(u)=\frac{\sin\theta}2\cdot\frac1{\sin\theta}=\frac12,\qquad u\in[-1,1].
$$

反過來，若直接讓 $\theta\sim U(0,\pi)$，單位球面積上的密度正比於 $1/\sin\theta$，在兩極趨近無限大。
:::

{{fig views | 左、中：各 1,500 個方向，由側面看球面。右：把點數除以面積之後的密度。}}

{{out views}}

兩極 30° 以內只占球面的 {{v views.th:.1f}}%，tilt 均勻時卻有 {{v views.naive:.0f}}% 的影像落在那裡。這等於製造了偏好取向，重建後的解析度會隨方向改變（[[refinement]]），而且原因很難從結果看出來。

隨機抽樣還有一個特性：有限個方向一定有疏有密。這不是錯誤，真實資料也是這樣。如果研究的問題需要排除疏密的影響，可以改用規則的球面格點，但要記得它的行為比獨立抽樣整齊。

### 位移、CTF 與兩種構形

位移從標準差 1.5 像素的常態分布抽。每張影像從八個離焦值（1.0 到 2.6 µm）中隨機取一個。離焦不同，CTF 的零點就落在不同頻率，合併之後才沒有哪個頻率全部是 0。

體積是假分子，由 64 個小高斯球組成。構形 A 與 B 只差一條手臂轉了 50 度。另外加入兩種不該存在的影像：什麼都沒有的空框，以及一團沒有細節的聚集體。

| 項目 | 設定 |
|---|---|
| 影像 | 1,500 張，$40\times40$ 像素，像素 3.5 Å，Nyquist 7 Å |
| 組成 | 構形 A 52%、B 33%、空框 8%、聚集體 7% |
| 取向 | 旋轉群上均勻 |
| 位移 | 每軸標準差 1.5 像素 |
| CTF | 300 kV，$C_s=2.7$ mm，振幅對比 0.1，離焦八組 |
| 雜訊 | 高斯，功率譜低頻高、高頻平 |
| 訊噪比 | 0.3，只用真正的粒子計算 |

影像很小，是為了讓每個實驗在一分鐘內跑完。換成真實的密度圖時，只要改體積、像素大小與張數。

## 有色雜訊與訊噪比 {#noise}

### 訊噪比要先說清楚

最常見的定義是變異數的比，

$$
\mathrm{SNR}=\frac{\Var(\text{乾淨影像})}{\Var(\text{雜訊})} .
$$

這個數字有三個含糊的地方。第一，它隨方框大小改變：方框變大，背景變多，訊號的變異數下降，粒子卻沒有變難。第二，它是整批影像的平均，每張影像投影的大小不同，各自的訊噪比也不同。第三，雜訊有顏色時，它和偵測的難易沒有固定的關係。

::: proof 有色雜訊下，真正有用的量是逐頻率的比
已知模板 $T$，雜訊係數 $\widehat\varepsilon(k)$ 獨立，變異數 $\sigma^2(k)$。取線性統計量 $s=\operatorname{Re}\sum_kw(k)\overline{\widehat T(k)}\,\widehat y(k)$，$w$ 是實數權重。在 $\widehat y=\widehat T+\widehat\varepsilon$ 之下，

$$
\E s=\sum_kw(k)|\widehat T(k)|^2,\qquad \Var s=\tfrac12\sum_kw(k)^2|\widehat T(k)|^2\sigma^2(k) .
$$

要讓 $(\E s)^2/\Var s$ 最大。由 Cauchy–Schwarz，

$$
\Big(\sum_kw|\widehat T|^2\Big)^2=\Big(\sum_kw|\widehat T|\sigma\cdot\frac{|\widehat T|}{\sigma}\Big)^2\le\sum_kw^2|\widehat T|^2\sigma^2\ \sum_k\frac{|\widehat T|^2}{\sigma^2},
$$

所以

$$
\frac{(\E s)^2}{\Var s}\le2\sum_k\frac{|\widehat T(k)|^2}{\sigma^2(k)} ,
$$

等號在 $w(k)\propto1/\sigma^2(k)$ 時成立。（只對半個 Fourier 平面加總，因為另一半由 Friedel 對稱決定。）
:::

$$
d^2=2\sum_{k}\frac{|\widehat T(k)|^2}{\sigma^2(k)} .
$$ (eq:dprime)

同樣的總變異數，雜訊集中在低頻或平均分散，$d$ 會差很多。所以報告模擬設定時，至少要寫出方框、遮罩、雜訊的頻譜，以及訊噪比在加入 CTF 之前或之後計算。

### 從背景估雜訊頻譜

真實資料不會告訴我們 $\sigma^2(k)$。作法是只看粒子以外的像素。

::: proof 遮罩外的功率是模糊過的雜訊頻譜
令 $m(x)\in\{0,1\}$ 是背景的遮罩，$b=m\,\varepsilon$，這裡用不除以 $L$ 的 DFT。實空間相乘等於 Fourier 空間卷積，

$$
\widehat b(k)=\frac1{L^2}\sum_{q}\widehat m(k-q)\,\widehat\varepsilon(q).
$$

平穩的雜訊在不同頻率不相關，$\E[\widehat\varepsilon(q)\overline{\widehat\varepsilon(q')}]=L^2\sigma^2(q)\mathbf 1\{q=q'\}$，$\sigma^2$ 在白雜訊時就是每個像素的變異數。所以

$$
\E|\widehat b(k)|^2=\frac1{L^2}\sum_q|\widehat m(k-q)|^2\sigma^2(q) .
$$

由 Parseval 定理，$\sum_q|\widehat m(q)|^2=L^2\sum_xm(x)^2=L^2M$，$M$ 是背景的像素數。兩邊除以 $M$，

$$
\frac{\E|\widehat b(k)|^2}{M}=\sum_q\frac{|\widehat m(k-q)|^2}{L^2M}\,\sigma^2(q) ,
$$

右邊的權重加起來是 1，所以這是 $\sigma^2$ 的加權平均。
:::

加權的寬度約是遮罩寬度的倒數。頻譜平緩時幾乎沒有影響；頻譜在低頻陡峭上升時，尖峰會被抹平。

{{fig whitening | 左：雜訊頻譜的三種估計。右：白化前後真雜訊的功率，理想值是 1。}}

{{out whitening}}

把整張影像都當成背景，粒子的功率混進來，誤差 {{v whitening.e0:.0f}}%，全部集中在低頻。只看半徑 17 像素以外，誤差降到 {{v whitening.e17:.0f}}%，和 ASPIRE 的估計（{{v whitening.ea:.0f}}%）相近。

第 1 殼仍然低估，白化後的功率是 {{v whitening.a1:.2f}}，不是 1。原因除了上面的模糊，還有減去背景平均的動作：它把最低頻的功率一起拿掉。這帶來一個實作上的陷阱。第 0 殼的功率在減去平均之後幾乎是 0，若照樣拿去當分母，零頻率的權重會大到壓過其他所有頻率，後面的重建會完全失敗。程式裡把第 0 殼改用第 1 殼的值。

{{run whitening | 估計雜訊頻譜並與 ASPIRE 比較}}

### 白化

有了 $\sigma^2(k)$，把影像和 CTF 同除以 $\sigma(k)$：

$$
\widetilde y_i(k)=\frac{\widehat y_i(k)}{\sigma(k)},\qquad \widetilde H_i(k)=\frac{H_i(k)}{\sigma(k)} .
$$

::: proof 白化不改變概似，只改變寫法
令 $\widehat T_\theta(k)=H_i(k)S_\theta(k)$ 是參數 $\theta$ 之下的預測，$S_\theta$ 是還沒乘 CTF 的切片。原本的負對數概似是

$$
\sum_k\frac{|\widehat y_i(k)-H_i(k)S_\theta(k)|^2}{\sigma^2(k)}
=\sum_k\Big|\frac{\widehat y_i(k)}{\sigma(k)}-\frac{H_i(k)}{\sigma(k)}S_\theta(k)\Big|^2
=\sum_k\big|\widetilde y_i(k)-\widetilde H_i(k)S_\theta(k)\big|^2 .
$$

右邊正是白雜訊、CTF 為 $\widetilde H_i$ 的概似。$\sigma(k)$ 只和資料有關，和 $\theta$ 無關，所以每個 $\theta$ 的概似值都相同。
:::

要點是**影像和 CTF 必須一起除**。只白化影像，模型就不成立，重建的高頻會被放大。兩者一起處理之後，前面各章假設白雜訊的算法全部可以直接使用。

## 接成一條流程 {#pipeline}

流程的輸入是影像、CTF 參數與一組粗略的初始姿態。初始姿態本來應該由[[orientation]]的方法產生；這裡用真值加上每軸 5 度、0.7 像素的誤差代替，讓後面的步驟可以在一分鐘內跑完。除此之外，流程不使用任何真值。

{{steps pipeline-steps | 從 1,500 張影像到兩張密度圖}}

### 挑掉空框與聚集體

先用全部影像與初始姿態重建一個體積 $V_0$。它混合了兩種構形，但輪廓已經夠用。接著替每張影像算匹配分數：

$$
s_i=\frac{\sqrt2\,\operatorname{Re}\langle\widetilde y_i,T_i\rangle}{\|T_i\|},\qquad T_i=\widetilde H_i\cdot(\text{$V_0$ 在姿態 $i$ 的切片，含位移相位}) .
$$ (eq:zscore)

::: proof 空框的分數服從標準常態
內積只對半個 Fourier 平面加總。白化之後，每個複數係數滿足 $\E|\widetilde\varepsilon(k)|^2=1$，實部與虛部獨立，變異數各是 $\frac12$。空框時 $\widetilde y=\widetilde\varepsilon$，

$$
\operatorname{Re}\langle\widetilde\varepsilon,T\rangle=\sum_k\operatorname{Re}\big(\widetilde\varepsilon(k)\overline{T(k)}\big)
$$

是獨立常態的和，變異數 $\sum_k\frac12|T(k)|^2=\frac12\|T\|^2$。乘上 $\sqrt2/\|T\|$ 之後變異數是 1，所以 $s\sim N(0,1)$。

影像真的含有 $T$ 時，$\operatorname{Re}\langle T+\widetilde\varepsilon,T\rangle=\|T\|^2+\operatorname{Re}\langle\widetilde\varepsilon,T\rangle$，所以 $s\sim N(\sqrt2\|T\|,1)$。平均就是式 [[eq:dprime]] 的 $d$。
:::

分數的單位是標準差，和影像大小、對比、CTF 都無關，門檻因此有明確的意義。這裡不手動設門檻，而是用兩個成分的一維常態混合去擬合全部分數，取事後機率超過一半的那一群。

嚴格說，$V_0$ 是由同一批影像重建的，每張影像都對自己的模板有一點貢獻，空框的分數會略高於標準常態。影像很多時這個偏差很小；只有幾十張時，應該把要評分的影像排除在外再重建。

1,500 張留下 {{v pipeline.kept}} 張，好粒子保留 {{v pipeline.tp:.1%}}，壞影像混入 {{v pipeline.fp:.1%}}。這個例子裡挑選很容易，因為空框與聚集體都和粒子差很多。真實資料的壞影像往往是破損的粒子，分數和好粒子重疊。

### 兩類 EM

姿態已經有了，類別還不知道。E 步算每張影像屬於每一類的機率，M 步用這個機率加權重建：

$$
\gamma_{ic}=\frac{\pi_c\exp\{-\|\widetilde y_i-\widetilde H_iS_i(V_c)\|^2\}}{\sum_{c'}\pi_{c'}\exp\{-\|\widetilde y_i-\widetilde H_iS_i(V_{c'})\|^2\}},\qquad
V_c\leftarrow\arg\min_V\sum_i\gamma_{ic}\|\widetilde y_i-\widetilde H_iS_i(V)\|^2+\lambda\|V\|^2 .
$$

$S_i(V)$ 是體積 $V$ 在第 $i$ 個姿態的切片（含位移相位）。指數沒有 $\frac12$，因為半平面的複數係數 $|\widetilde\varepsilon(k)|^2$ 平均是 1，密度正比於 $e^{-|\widetilde\varepsilon|^2}$。

::: proof 兩個構形已知時，最低的錯誤率
只看一張影像，兩類先驗相同，模板是 $T_A$、$T_B$。影像來自 A 時，選錯的條件是 $\|\widetilde y-T_B\|^2<\|\widetilde y-T_A\|^2$。代入 $\widetilde y=T_A+\widetilde\varepsilon$、$D=T_A-T_B$，

$$
\|D+\widetilde\varepsilon\|^2<\|\widetilde\varepsilon\|^2\iff\|D\|^2+2\operatorname{Re}\langle\widetilde\varepsilon,D\rangle<0 .
$$

$2\operatorname{Re}\langle\widetilde\varepsilon,D\rangle\sim N(0,2\|D\|^2)$，所以

$$
P(\text{錯})=\Phi\Big(-\frac{\|D\|^2}{\sqrt2\,\|D\|}\Big)=\Phi\Big(-\frac{\|D\|}{\sqrt2}\Big) .
$$
:::

錯誤率只由兩個模板的差 $\|D\|$ 決定。手臂只占整個分子的一小部分，而且沿手臂轉動的方向看過去時，兩種構形的投影幾乎相同，$D\approx0$，再好的演算法也只能猜。所以分類正確率 {{v pipeline.acc:.0%}} 並不表示 EM 有問題，它有很大一部分是單張影像資訊不足。這也說明[[heterogeneity_discrete]]的建議：後續分析應保留機率 $\gamma_{ic}$，不要急著四捨五入成標籤。

### 兩半分開的局部精修

最後把每一類的粒子分成兩半，各自重複四輪「重建、在目前姿態附近搜尋」。每輪比較 27 個旋轉與 9 個位移，步長由 4 度縮到 1.2 度，用到的頻率由第 10 殼放寬到第 17 殼。

取向誤差的中位數由 {{v pipeline.a0:.1f}} 度降到 {{v pipeline.a4:.1f}} 度，位移誤差由 {{v pipeline.t0:.2f}} 降到 {{v pipeline.t4:.2f}} 像素。取向的進步很快就停了。原因是[[orientation]]的 Fisher 資訊：影像只有 40 像素寬，訊噪比又低，單張影像能提供的角度精度就是這麼多，再細的格點也沒有用。

{{fig pipeline | 三條曲線：兩個半圖之間、合併後對真值，以及用真姿態與真類別重建時對真值。橫虛線是 0.5 與 0.143。}}

{{out pipeline}}

有真值時，可以直接檢查[[resolution]]的門檻。半圖 FSC 等於 0.143 的位置，應該和全圖對真值相關等於 0.5 的位置一致。兩個構形的半圖解析度是 {{v pipeline.hA:.1f}} 與 {{v pipeline.hB:.1f}} Å，對真值是 {{v pipeline.tA:.1f}} 與 {{v pipeline.tB:.1f}} Å，半圖的數字略為樂觀。兩半並非完全獨立：初始姿態相同，分類時用的也是全部影像，分錯類的粒子在兩半造成相同的混合。這是[[resolution]]說的共同偏差，兩個半圖彼此比較時看不出來。

灰色虛線是同樣的影像能達到的上限，{{v pipeline.iA:.1f}} 與 {{v pipeline.iB:.1f}} Å。現在知道還差多少，接著要問差在哪裡。

{{run pipeline | 完整流程與逐步核對}}

## 每一步各損失多少 {#budget}

把流程的某一步換成真值，其他不變，看最後的 FSC 曲線多推進幾個殼層。三個步驟（挑選、類別、姿態）各有「估計」與「真值」兩種選擇，一共 $2^3=8$ 種組合。

{{out budget}}

只換一項時，貢獻的大小和「其他步驟目前是不是真值」有關。先換姿態再換類別，和反過來，得到的數字不同。要給每一步一個公平的數字，可以對所有次序平均。這個作法在賽局理論裡叫 Shapley 值。

令 $N=\{1,\dots,p\}$ 是所有步驟，$S(A)$ 是把集合 $A$ 裡的步驟換成真值之後的成績。對一個次序 $\pi$，令 $A_i^\pi$ 是排在 $i$ 之前的步驟，

$$
\phi_i=\frac1{p!}\sum_\pi\big[S(A_i^\pi\cup\{i\})-S(A_i^\pi)\big] .
$$ (eq:shapley)

::: proof 各步的貢獻加起來剛好是總差距
固定一個次序 $\pi=(\pi_1,\dots,\pi_p)$，令 $B_j=\{\pi_1,\dots,\pi_j\}$、$B_0=\varnothing$。步驟 $\pi_j$ 的貢獻是 $S(B_j)-S(B_{j-1})$，全部相加時中間項互相抵消：

$$
\sum_{j=1}^p[S(B_j)-S(B_{j-1})]=S(B_p)-S(B_0)=S(N)-S(\varnothing) .
$$

每個次序的總和都相同，對 $p!$ 個次序平均也不變，所以 $\sum_i\phi_i=S(N)-S(\varnothing)$。
:::

{{fig budget | 換成真值之後增加的殼層數。只換一項、最後才換，以及所有次序的平均。}}

總差距是 {{v budget.gap:.2f}} 個殼層，姿態占 {{v budget.shap.2:.2f}}，類別占 {{v budget.shap.1:.2f}}，挑選幾乎是 0。藍色與灰色的長條差距不大，表示這三步的交互作用很小；兩者差很多時，就不能單獨談某一步的貢獻。

這個結果和直覺不太一樣。分類錯了兩成，損失卻不大，因為兩種構形的主體相同，錯放的粒子對主體仍有貢獻，只有手臂那一塊變糊。FSC 是整個體積的平均，反映不出局部的損失。若關心的是手臂，就要在手臂的遮罩內計算 FSC，結論可能反過來。**誤差歸因的答案取決於用什麼指標。**

在這批資料上，花力氣改進挑選不會有回報。換一批壞影像更多、更像粒子的資料，答案又會改變。這張圖的價值在於作法：改進之前先量一次，知道上限在哪裡。

{{run budget | 逐項換成真值}}

## 設計模擬實驗 {#design}

想知道「訊噪比、影像數、姿態誤差各影響多少」，很多人一次改一個條件，其他固定。因子設計（factorial design）更有效率：每個因子取高、低兩個水準，把所有組合都跑過。

### 因子效應

三個因子有八種組合，記為 $x_{1},x_2,x_3\in\{-1,+1\}$，結果是 $y(x)$。因子 $j$ 的主效應是高水準的平均減去低水準的平均，

$$
\widehat e_j=\frac14\sum_{x}x_j\,y(x),\qquad
\widehat e_{jl}=\frac14\sum_xx_jx_l\,y(x) .
$$ (eq:effect)

第二式是交互作用：因子 $j$ 的效應在 $x_l$ 高低不同時差多少（取一半）。

::: proof 每次實驗都被用了好幾次
設每次實驗的誤差獨立，變異數 $\tau^2$。八個組合的係數都是 $\pm\frac14$，

$$
\Var\widehat e_j=8\cdot\frac{\tau^2}{16}=\frac{\tau^2}2 .
$$

若一次只改一個因子，需要基準一組、每個因子各一組，共四種設定。同樣做八次實驗，每種設定只能重複兩次，效應的變異數是

$$
\frac{\tau^2}2+\frac{\tau^2}2=\tau^2 .
$$

同樣的計算量，因子設計的變異數只有一半，因為每個效應都用到全部八次實驗。而且不同欄的係數向量互相正交，$\sum_xx_j\cdot x_jx_l=\sum_xx_l=0$，主效應與交互作用可以分開估計。
:::

{{fig design | 左：六個效應與 95% 信賴區間。中：40 組種子，相同與不同種子的比較。右：試了 $M$ 種其實一樣好的設定，只報最好的一次。}}

{{out design}}

訊噪比加倍增加 {{v design.e.0:.2f}} 個殼層，影像數加倍增加 {{v design.e.1:.2f}} 個。兩者相近，符合[[reconstruction]]的結論：姿態已知時，資料精度正比於影像數乘上訊噪比。姿態誤差由 0 變成 6 度，減少 {{v design.e.2:.2f}} 個。交互作用都小於主效應的十分之一左右，在這個範圍內可以把三個效應直接相加。

### 用同一個種子配對

比較兩個方法時，讓它們處理**同一批**模擬資料，差異會清楚得多。

::: proof 配對抵消共同的波動
兩個方法的成績 $A$、$B$，變異數都是 $\tau^2$，相關係數 $r$。

$$
\Var(A-B)=\Var A+\Var B-2\Cov(A,B)=2\tau^2(1-r) .
$$

不同種子時 $r=0$，變異數 $2\tau^2$。同一個種子時，取向的疏密與雜訊的起伏對兩者的影響相似，$r$ 接近 1。

重複 $n$ 次，平均差的標準誤是 $s/\sqrt n$，$s$ 是單次差的標準差。要以 5% 的雙尾檢定、80% 的機率偵測到大小為 $\delta$ 的差，需要

$$
\frac{\delta}{s/\sqrt n}\ge1.96+0.84
\quad\Rightarrow\quad n\ge\Big(\frac{2.8\,s}\delta\Big)^2 .
$$

所需的重複次數正比於 $s^2$。
:::

例子比較姿態誤差 3 度與 4 度，平均只差 {{v design.dm:.2f}} 個殼層。配對時差的標準差是 {{v design.sp:.2f}}，重複 {{v design.np}} 次就夠；不配對是 {{v design.si:.2f}}，要 {{v design.ni}} 次。寫程式時把種子當成參數傳進去，就能免費得到這個好處。

### 只報最好的一次

調參數時試了 $M$ 種設定，報告最好的成績，即使所有設定其實一樣好，成績也會虛增。

::: proof 最大值的期望上界
設 $Z_1,\dots,Z_M\sim N(0,\tau^2)$，不必獨立。對任何 $a>0$，由 Jensen 不等式與「最大值不超過總和」，

$$
e^{a\,\E\max_mZ_m}\le\E e^{a\max_mZ_m}\le\sum_m\E e^{aZ_m}=M\,e^{a^2\tau^2/2} .
$$

取對數再除以 $a$，$\E\max_mZ_m\le\frac{\ln M}a+\frac{a\tau^2}2$。右邊在 $a=\sqrt{2\ln M}/\tau$ 時最小，得到

$$
\E\max_mZ_m\le\tau\sqrt{2\ln M} .
$$
:::

單次實驗的標準差是 {{v design.sd:.2f}} 個殼層，20 種等價的設定取最好的，平均虛增 {{v design.b20:.2f}} 個，已經有影像數加倍的一半。補救很簡單：選設定用一組種子，報告成績用另一組沒看過的種子，並且寫出試過幾種。

{{run design | 因子設計、配對與挑選偏差}}

## 和其他軟體交換資料 {#exchange}

想用 RELION 處理自己產生的資料，需要兩個檔案。MRCS 存影像，STAR 存每張影像的參數：影像編號、三個角、位移、離焦、光學參數。真值另外寫成一個檔案，例如每張影像一行的 JSON：

```
{"index": 0, "rotation": [[…], […], […]], "shift_px": [0.41, -1.87], "defocus_um": 1.46, "state": 0}
```

**真值不要放進 STAR。** STAR 裡的角度會被當成初始值，後面的「估計」其實從答案出發，成績會好得不真實。要做已知姿態的重建時，才刻意把真值寫進去。

每次寫出檔案，都值得做一次往返測試：由旋轉矩陣換成三個角、寫進 STAR、讀回來、再換成旋轉矩陣，比較首尾。

{{fig exchange | 800 張只有構形 A 的影像，姿態已知。左起：真值、本站的重建、`relion_reconstruct` 的結果、把 rot 與 psi 對調之後的結果。}}

{{out exchange}}

往返的最大誤差是 {{v exchange.e:.0e}}，來自文字檔的位數。RELION 的重建到 {{v exchange.rel:.1f}} Å，本站的是 {{v exchange.own:.1f}} Å，兩張圖在第 10 殼的相關是 {{v exchange.c10:.2f}}。兩個獨立寫成的程式得到同樣的結果，慣例就確認了。

這裡有一個實際遇到的陷阱。本站與 ASPIRE 的 CTF 在零頻率是 $-0.1$，RELION 是 $+0.1$，整條曲線差一個負號。直接交出影像，RELION 會重建出黑白顛倒的體積，和真值的 FSC 接近 $-1$。寫檔之前要先把影像乘上 $-1$。

最右邊的例子把 rot 與 psi 對調。程式照常跑完，得到 {{v exchange.bad:.0f}} Å 的一團密度，沒有任何錯誤訊息。只看這張圖，很容易以為是資料太差。

{{run exchange | 寫出 STAR 與 MRCS，用 RELION 重建}}

## 合成資料缺少什麼 {#limits}

模擬與重建若用同一個模型，方法一定會顯得比實際好。產生資料的假設正好就是方法的假設，這種情形叫 inverse crime。常見的差距有這些：

- **成像。** 這裡用線性的弱相位模型。更真實的模擬會從原子的電位出發，逐層計算電子波的傳播，加入非彈性散射、偵測器的量子效率與點擴散 [@vulovic2013]。
- **雜訊。** 真實的背景來自冰，會隨厚度改變，附近的粒子也會進到同一個方框。這些都不是平穩的高斯雜訊。
- **壞影像。** 破損、變性、重疊的粒子和好粒子很像。空框與聚集體遠比它們容易分辨。
- **構形。** 真實的分子連續地變形，不是兩個固定的形狀。
- **參數誤差。** 離焦、像素大小、像差在這裡都是正確的，實際上每個都要估計。

所以比較穩當的作法是逐步靠近真實情況：

1. 用本章的小型模擬檢查程式，確認慣例與正負號。
2. 每次加入一種困難，看方法在哪裡開始失敗。至少有一種要刻意違反方法的假設。
3. 用有真值的公開評比資料，例如異質性的 CryoBench [@jeon2024]。所有人用同一批資料，數字才能比較。
4. 用有人工標記的真實資料，例如挑粒子的 CryoPPP [@dhakal2023]。
5. 最後用 EMPIAR 的公開原始資料跑完整流程，和發表的結構比較。

[[tools_data]]列出這些資料的入口。每往下一步，真值越少、情況越真實，兩者無法同時最大。論文裡的模擬實驗與真實資料實驗各自回答不同的問題，缺一種都不完整。

::: key 這一章的重點
- 合成資料用來檢查程式、量每一步的損失、比較方法。它不能證明方法在真實資料上有效。
- 前向模型用兩條獨立的路徑各算一次。取向轉置、位移與 CTF 的正負號寫錯，程式都不會報錯。
- 雜訊頻譜由粒子以外的像素估計。白化時影像與 CTF 要一起除，第 0 殼要特別處理。
- 把各步驟輪流換成真值，對所有次序平均，得到加總等於總差距的貢獻。答案會隨指標與資料改變。
- 因子設計讓每次實驗重複利用，相同種子的配對讓小差異看得見。選設定與報成績要用不同的種子。
- 真值另存檔案。寫出的角度、位移與正負號，用往返測試與另一套軟體的重建確認。
:::

主線到這裡結束。[[lab_map]]從實驗室的兩條方法線出發，說明這些模組可以怎麼改進。
