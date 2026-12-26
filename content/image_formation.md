---
title: 成像模型：從電子波到可以計算的前向算子
short: 成像模型
subtitle: 電子穿過樣品只改變一點點相位。這一章推導這個相位怎麼變成偵測器上的明暗，以及投影、平移、CTF 和雜訊在電腦上要怎麼算才不會出錯。
formula: $\widehat y(k)=H(k)\,e^{-2\pi\mathrm i k\cdot t}\,\widehat V\big(R\T(k,0)\big)+\widehat\varepsilon(k)$
card: 弱相位近似、CTF 逐項推導、Fourier 切片定理的證明、離散化誤差、伴隨算子與 Ewald 球。
---
[[spa_overview|上一章]]把觀測影像寫成 $y=HT_tP_RV+\varepsilon$。這一章回答這個式子從哪裡來、什麼時候不成立，以及怎麼算。

結論可以先寫在 Fourier 空間。一張影像在頻率 $k=(k_x,k_y)$ 的係數是

$$
\widehat y(k)=H(k)\,e^{-2\pi\mathrm i\,k\cdot t}\,\widehat V\big(R\T(k_x,k_y,0)\T\big)+\widehat\varepsilon(k) .
$$ (eq:forward)

三個因子分別對應三件事：從三維頻譜取一個平面、乘上相位完成平移、乘上 CTF。投影原本是積分，換到 Fourier 空間變成取值；平移與 CTF 原本是搬動與卷積，換過來變成逐點相乘。單粒子分析的程式大多在 Fourier 空間工作，原因就在這裡。

本章的約定如下。二維 Fourier 轉換取

$$
\widehat f(k)=\int f(u)\,e^{-2\pi\mathrm i\,k\cdot u}\,du,\qquad f(u)=\int\widehat f(k)\,e^{2\pi\mathrm i\,k\cdot u}\,dk ,
$$

長度用 Å，頻率 $k$ 用 1/Å，$s=|k|$。頻率 $s$ 對應尺度 $1/s$：0.25/Å 就是 4 Å 的細節。Fourier 轉換的基本性質見[[03_fourier]]。

## 電子波穿過樣品 {#wave}

### 波長很短，樣品很薄

電壓 $U$（伏特）加速的電子，考慮相對論修正後波長是

$$
\lambda=\frac{12.2643}{\sqrt{U\,(1+0.978466\times10^{-6}\,U)}}\ \text{Å} .
$$

100、200、300 kV 分別是 {{v ctf_terms.l100:.4f}}、{{v ctf_terms.l200:.4f}}、{{v ctf_terms.l300:.4f}} Å。它比原子間距短了將近一百倍，所以波長本身不限制解析度，限制來自透鏡、樣品與雜訊。

電子進到正的靜電位 $V$ 裡，位能降低，速度稍微變快，波長稍微變短，穿過樣品後，累積的相位比在真空中走過相同距離時多一點。沿光束方向（$z$）累積起來，出射波是

$$
\psi(x,y)=\exp\big(\mathrm i\,\phi(x,y)\big),\qquad \phi(x,y)=\sigma_e\int V(x,y,z)\,dz .
$$ (eq:exit)

$\sigma_e$ 是交互作用常數，只和電壓有關。這裡的 $V$ 已經依旋轉 $R$ 轉好，所以 $\phi$ 就是投影 $P_RV$ 乘上常數。從現在起把常數併進 $V$，直接寫 $\phi=P_RV$。

式 [[eq:exit]] 叫**投影近似**：電子沿直線前進，各高度的貢獻直接相加，忽略波在樣品內部的擴散與多次散射。什麼厚度開始出錯，留到[[#ewald]]。

相位有多大可以估出來。

::: proof 交互作用常數與相位的大小
先不考慮相對論。動能 $eU$ 的電子波長是 $\lambda=h/\sqrt{2meU}$。進到電位 $V$ 的區域，動能變成 $e(U+V)$，

$$
\frac1{\lambda'}=\frac1\lambda\sqrt{1+\frac VU}\approx\frac1\lambda\Big(1+\frac V{2U}\Big) .
$$

走過厚度 $dz$，多出的相位是 $2\pi\big(\frac1{\lambda'}-\frac1\lambda\big)dz=\dfrac{\pi}{\lambda U}V\,dz$，所以 $\sigma_e=\pi/(\lambda U)$。

加上相對論，用總能量與動量的關係重做一次，會多一個因子 $\dfrac{2(U_0+U)}{2U_0+U}$，$U_0=511$ kV 對應電子的靜止能量。300 kV 時

$$
\sigma_e=\frac{\pi}{0.01969\times3\times10^5}\times\frac{2\times811}{1322}\approx5.32\times10^{-4}\times1.227\approx6.5\times10^{-4}\ \text{弧度}/(\text{V}\cdot\text{Å}) .
$$

蛋白質比冰高約 2.5 V。光束穿過 100 Å 的蛋白質，相對於旁邊的冰多出 $6.5\times10^{-4}\times2.5\times100\approx0.16$ 弧度；穿過 200 Å 是 0.33 弧度。
:::

整片均勻的冰只讓全體的相位一起加一個常數，$|\psi|^2$ 不變，所以真正產生對比的是蛋白質和冰的差。

{{concept optics | 相位的差別怎麼變成看得到的明暗。}}

### 為什麼正焦看不到東西

若透鏡完美，偵測器上的波就是 $\psi$，強度

$$
I=|\psi|^2=|e^{\mathrm i\phi}|^2=1 .
$$

不管 $\phi$ 是什麼，影像都是一片均勻。相位物體在正焦下沒有對比。要看到它，必須讓散射波相對於沒有散射的波多轉一個角度，兩者干涉後才會有明暗。透鏡的離焦與球差剛好提供這個角度 [@erickson1971; @wade1992]。

### 透鏡加上的相位

散射角越大的電子，對應的空間頻率 $k$ 越高，在透鏡裡走的路徑也越不同。透鏡的效果是在 Fourier 空間把每個頻率乘上 $e^{\mathrm i\chi(k)}$：

$$
\widehat\psi_{\rm img}(k)=\widehat\psi(k)\,e^{\mathrm i\chi(k)},\qquad
\chi(k)=\pi\lambda\,\Delta f\,s^2-\frac\pi2\,C_s\lambda^3s^4 .
$$ (eq:chi)

$\Delta f$ 是離焦，本站取欠焦（underfocus）為正。$C_s$ 是球差係數（spherical aberration），典型值 2.7 mm。

::: proof 離焦項與球差項從哪裡來
**離焦。** 真空中的平面波 $e^{2\pi\mathrm i(k\cdot u+\kappa z)}$ 滿足 $s^2+\kappa^2=1/\lambda^2$，所以

$$
\kappa=\sqrt{\frac1{\lambda^2}-s^2}=\frac1\lambda\sqrt{1-\lambda^2s^2}
=\frac1\lambda\Big(1-\frac{\lambda^2s^2}2-\frac{\lambda^4s^4}8-\cdots\Big).
$$

沿 $z$ 走距離 $\Delta z$，相位增加 $2\pi\kappa\Delta z$。扣掉所有頻率共同的 $2\pi\Delta z/\lambda$，剩下

$$
2\pi\Delta z\Big(-\frac{\lambda s^2}2+O(\lambda^3s^4)\Big)\approx-\pi\lambda\Delta z\,s^2 .
$$

欠焦時，影像平面上的波相當於從正焦位置往回傳播 $\Delta f$ 的結果，$\Delta z=-\Delta f$，得到 $+\pi\lambda\Delta f\,s^2$。在 300 kV、$s=1/3$ 處，$\lambda s\approx0.007$，下一項只有這一項的 $\lambda^2s^2/4\approx10^{-5}$，可以忽略。

**球差。** 頻率 $s$ 的波以角度 $\theta\approx\lambda s$ 進入透鏡。理想透鏡把同一點出發的光線全部匯聚到一點。實際的磁透鏡會把散射角大的電子偏折得太多，光線在影像平面偏離的距離（換算回樣品）是 $C_s\theta^3$。光程差對角度的導數等於橫向偏移，所以光程差是

$$
\int_0^\theta C_s\theta'^3\,d\theta'=\frac{C_s\theta^4}4 .
$$

乘上 $2\pi/\lambda$ 變成相位，大小是 $\dfrac{2\pi}\lambda\cdot\dfrac{C_s(\lambda s)^4}4=\dfrac\pi2C_s\lambda^3s^4$。彎得太多等於焦點變近，和欠焦（透鏡太弱）相反，所以符號為負。
:::

像散（astigmatism）是離焦隨方向改變：$\Delta f(\alpha)=\frac12\big[\Delta f_1+\Delta f_2+(\Delta f_1-\Delta f_2)\cos2(\alpha-\alpha_0)\big]$，其中 $\alpha$ 是 $k$ 的方向角 [@mindell2003]。CTF 的圓環因此變成橢圓。

## 弱相位近似與 CTF {#ctf}

蛋白質造成的相位很小，$|\phi|\ll1$。把指數展開只留一次項：$e^{\mathrm i\phi}\approx1+\mathrm i\phi$。這叫**弱相位近似**（weak phase object approximation，WPOA）。它讓強度對 $V$ 變成線性。

::: proof 從出射波到線性模型
$\psi\approx1+\mathrm i\phi$，Fourier 轉換是 $\widehat\psi=\delta+\mathrm i\widehat\phi$。乘上透鏡相位，$\chi(0)=0$：

$$
\widehat\psi_{\rm img}(k)=\delta(k)+\mathrm i\widehat\phi(k)e^{\mathrm i\chi(k)} .
$$

令 $g$ 是 $\widehat\phi\,e^{\mathrm i\chi}$ 的反轉換，影像平面的波是 $1+\mathrm ig(u)$，強度是

$$
I(u)=|1+\mathrm ig|^2=(1+\mathrm ig)(1-\mathrm i\bar g)=1+\mathrm i(g-\bar g)+|g|^2 .
$$

丟掉二次項 $|g|^2$。剩下 $I-1\approx\mathrm i(g-\bar g)$ 的 Fourier 轉換需要 $\bar g$ 的轉換：

$$
\widehat{\bar g}(k)=\overline{\widehat g(-k)}=\overline{\widehat\phi(-k)}\,e^{-\mathrm i\chi(-k)}=\widehat\phi(k)\,e^{-\mathrm i\chi(k)} .
$$

最後一步用到兩件事：$\phi$ 是實數，所以 $\overline{\widehat\phi(-k)}=\widehat\phi(k)$；$\chi$ 是偶函數。合起來

$$
\widehat{I-1}(k)=\mathrm i\,\widehat\phi(k)\big(e^{\mathrm i\chi}-e^{-\mathrm i\chi}\big)
=\mathrm i\,\widehat\phi(k)\cdot2\mathrm i\sin\chi(k)=-2\sin\chi(k)\,\widehat\phi(k) .
$$
:::

所以影像是投影的線性濾波，濾波器是 $-2\sin\chi$。常數 2 併進尺度，就得到只有相位對比時的 CTF：$H=-\sin\chi$。欠焦時，低頻的 $\chi>0$，$H$ 為負，蛋白質比背景暗。

這個近似好不好可以直接算：左邊用完整的 $|\psi_{\rm img}|^2$，右邊用線性公式。

{{fig wpoa | 相位物體在正焦幾乎看不見，欠焦後才有對比。右圖是線性模型的相對誤差隨最大相位的變化。}}

{{out wpoa}}

誤差和相位成正比，這符合預期：丟掉的項是二次，留下的是一次，比值是一次。最大相位 0.05 弧度時誤差 {{v wpoa.e5:.1%}}，到 1 弧度時是 {{v wpoa.e100:.0%}}。前面估過，100 Å 厚的蛋白質約 0.16 弧度，誤差在百分之幾；很大的複合體或含重原子的樣品就要小心。正焦的對比不是剛好 0，因為 $C_s$ 還在。

{{run wpoa | 完整的波與線性模型的比較}}

### 振幅對比 {#ampcontrast}

有些電子被散射到很大的角度，或損失了能量，沒有進入影像。樣品密的地方電子少一些，等於波的振幅也被削弱：

$$
\psi=e^{\mathrm i\phi-\mu},\qquad \mu=\eta\,\phi,\quad 0<\eta\ll1 .
$$

這裡假設削弱的程度和相位成比例，$\eta$ 對各個頻率相同。

::: proof 振幅對比等於把相位平移一個常數
展開到一次：$\psi\approx1+(\mathrm i-\eta)\phi$。重複上一個推導，$g$ 的係數由 $\mathrm i$ 變成 $\mathrm i-\eta$：

$$
\begin{aligned}
\widehat{I-1}&=(\mathrm i-\eta)e^{\mathrm i\chi}\widehat\phi+(-\mathrm i-\eta)e^{-\mathrm i\chi}\widehat\phi\\
&=\mathrm i(e^{\mathrm i\chi}-e^{-\mathrm i\chi})\widehat\phi-\eta(e^{\mathrm i\chi}+e^{-\mathrm i\chi})\widehat\phi\\
&=-2(\sin\chi+\eta\cos\chi)\,\widehat\phi .
\end{aligned}
$$

令 $\tan\alpha=\eta$，$\sin\alpha=\eta/\sqrt{1+\eta^2}=:w$，$\cos\alpha=1/\sqrt{1+\eta^2}$，

$$
\sin\chi+\eta\cos\chi=\sqrt{1+\eta^2}\,\big(\cos\alpha\sin\chi+\sin\alpha\cos\chi\big)=\sqrt{1+\eta^2}\,\sin(\chi+\alpha) .
$$

常數併進尺度，$H=-\sin(\chi+\arcsin w)=-\big(\sqrt{1-w^2}\sin\chi+w\cos\chi\big)$。
:::

$w$ 叫振幅對比，低溫樣品常設 0.07–0.1。最明顯的影響在低頻：沒有它，$H(0)=0$；有了它，$H(0)=-w$，粒子整體的明暗不會完全消失。它也把所有零點的位置移動一點。

### 包絡 {#envelope}

電子束中各電子的能量不完全相同，行進方向也不完全平行，拍攝過程又有殘留的移動。每個因素都讓影像變成許多張略有不同的影像的平均。

::: proof 離焦的起伏造成高斯型衰減
設離焦在曝光期間是隨機的，$\Delta f+\xi$，$\xi\sim N(0,\sigma_f^2)$。偵測器收到的是平均

$$
\E\sin\big(\chi+\pi\lambda s^2\xi\big)=\mathrm{Im}\Big(e^{\mathrm i\chi}\,\E e^{\mathrm i\pi\lambda s^2\xi}\Big) .
$$

常態分布的特徵函數是 $\E e^{\mathrm ia\xi}=e^{-a^2\sigma_f^2/2}$，代入 $a=\pi\lambda s^2$：

$$
\E\sin(\chi+\pi\lambda s^2\xi)=e^{-\pi^2\lambda^2\sigma_f^2s^4/2}\,\sin\chi .
$$

同樣的計算用在影像位移的起伏 $\xi\sim N(0,\sigma_t^2I_2)$，平移的相位是 $e^{-2\pi\mathrm ik\cdot\xi}$，平均後得到 $e^{-2\pi^2\sigma_t^2s^2}$。寫成 $e^{-Bs^2/4}$，就是 $B=8\pi^2\sigma_t^2$。殘留移動的標準差 1 Å 對應 $B\approx79$ Å$^2$。
:::

各個來源的指數可以相加，實務上常合併成單一的高斯 $e^{-Bs^2/4}$。把所有項放在一起，本站使用的 CTF 是

$$
H(k)=-\sin\Big(\pi\lambda\Delta f\,s^2-\frac\pi2C_s\lambda^3s^4+\arcsin w\Big)\,e^{-Bs^2/4} .
$$ (eq:ctf)

這個形式到約 2.5 Å 都夠用 [@singer2020]；更高解析度要再加入彗差、三葉像差（trefoil）等高階像差 [@zivanov2020]。

{{fig ctf_terms | 每張圖只改變一個參數。離焦決定振盪多快，球差只在高頻起作用，振幅對比在低頻最明顯、也稍微移動零點，包絡壓低高頻。}}

### 零點在哪裡 {#zeros}

$H(k)=0$ 的頻率沒有任何訊號，影像裡找不到那個尺度的結構。

::: proof 零點的公式
$\sin(\chi+\arcsin w)=0$ 等價於 $\chi+\arcsin w=m\pi$，$m$ 是整數。欠焦時相位從 0 開始隨頻率上升，先遇到的是 $m=1,2,\dots$，以下只看這一段。令 $q=s^2$，$a=\frac12C_s\lambda^3$，$b=\lambda\Delta f$，$c_m=m-\frac1\pi\arcsin w$，兩邊除以 $\pi$：

$$
bq-aq^2=c_m\quad\Rightarrow\quad q=\frac{b-\sqrt{b^2-4ac_m}}{2a} .
$$

取較小的根，它是頻率由小到大時先遇到的那一個。低頻時 $a$ 項很小，$q\approx c_m/b$，第一個零點約在

$$
s_1\approx\frac1{\sqrt{\lambda\Delta f}} .
$$

離焦加倍，第一個零點的尺度 $1/s_1$ 變成 $\sqrt2$ 倍。
:::

{{out ctf_terms}}

公式與直接找變號位置得到的零點，相差不到 0.001 Å。離焦 1 µm 時第一個零點在 {{v ctf_terms.z1:.1f}} Å，到 3.5 Å 為止已經變號 {{v ctf_terms.n35:.0f}} 次。

{{run ctf_terms | CTF 各項與零點}}

下面的動畫逐步增加離焦。注意兩個相反的趨勢：

- 離焦小，低頻的 $\lvert H\rvert$ 小，粒子幾乎看不見，但高頻振盪慢，容易校正。
- 離焦大，低頻的對比強，粒子看得清楚，但振盪很密，訊號也被推到離原位更遠的地方。

{{steps defocus-steps | 離焦從 0 到 4 µm，CTF 與影像怎麼變}}

{{out ctf_steps}}

動畫裡所有影像用同一個灰階範圍。離焦 0 時，影像的標準差只有乾淨影像的 {{v ctf_steps.s0:.2f}} 倍，剩下的幾乎全靠振幅對比；4 µm 時是 {{v ctf_steps.s40:.2f}} 倍。最後一格的二維 CTF 在邊緣出現一圈圈假的同心圓，那是取樣不足造成的，[[#sampling]]會算需要多大的方框。

### 離焦與球差可以互相抵消 {#scherzer}

離焦項是正的、球差項是負的，兩者在某個頻率會抵消。相位 $\chi(s)$ 先上升，到頂點後才下降。頂點在 $s>0$ 且 $\chi'(s)=0$ 的地方：

$$
2\pi\lambda\Delta f\,s-2\pi C_s\lambda^3s^3=0\quad\Rightarrow\quad s_*=\frac1\lambda\sqrt{\frac{\Delta f}{C_s}},\qquad
\chi(s_*)=\frac{\pi\,\Delta f^2}{2\,C_s\lambda} .
$$

頂點附近相位變化很慢，CTF 有一段平坦的區域。材料科學研究常利用這段平坦區，把離焦調到讓平坦區剛好落在 $\lvert\sin\chi\rvert$ 接近 1 的地方。

低溫電顯用不上。令 $\chi(s_*)=2\pi/3$ 之類的小數值，離焦只有約 0.08 µm，這時低頻的對比太弱，連粒子在哪裡都看不到。實際使用的離焦在 1 µm 以上，$s_*$ 落在 $\frac1{0.01969}\sqrt{10^4/(2.7\times10^7)}\approx0.98$/Å，也就是 1 Å 附近，遠在關心的頻率之外。所以在一般解析度下，CTF 就是一條越振越快的曲線，球差只是小修正。但小修正在 3 Å 仍有約 4 弧度，不能省略。

### 從功率譜看見 CTF {#thon}

單張影像的雜訊太強，看不到 CTF 的振盪。對許多小塊的功率譜取平均，圓環就會出現。

::: proof 功率譜的期望值
設 $\widehat y(k)=H(k)\widehat x(k)+\widehat\varepsilon(k)$，訊號與雜訊互相獨立，雜訊平均為 0：

$$
\begin{aligned}
\E|\widehat y|^2&=\E\big[(H\widehat x+\widehat\varepsilon)\overline{(H\widehat x+\widehat\varepsilon)}\big]\\
&=H^2\,\E|\widehat x|^2+H\,\E[\widehat x\,\overline{\widehat\varepsilon}]+H\,\E[\overline{\widehat x}\,\widehat\varepsilon]+\E|\widehat\varepsilon|^2\\
&=H^2(k)\,\tau^2(k)+\sigma^2(k) .
\end{aligned}
$$

中間兩項因為獨立且 $\E\widehat\varepsilon=0$ 而消失。
:::

$\tau^2$ 與 $\sigma^2$ 隨頻率平緩變化，$H^2$ 快速振盪，所以扣掉平滑的背景後，剩下的圓環直接顯示 $H^2$ 的零點與峰值。這些圓環稱為 Thon 環（Thon ring）。離焦估計就是找一組 $(\Delta f_1,\Delta f_2,\alpha_0)$，讓理論的 $H^2$ 和環的位置最吻合 [@mindell2003; @rohou2015]，做法見[[preprocessing]]。

功率譜只看得到 $H^2$，正負號消失了。若忽略球差與振幅對比，等量的過焦與欠焦有相同的功率譜。加上這兩項之後圓環的位置會有差別，但在離焦主導的低頻差別很小，實際上仍靠操作時的設定，或看粒子是暗的還是亮的。

### 代一次數字 {#example}

取 300 kV、離焦 1.5 µm、$C_s=2.7$ mm、$w=0.1$、$B=60$ Å$^2$，看 10 Å 的細節，$s=0.1$/Å。

1. 離焦項：$\pi\times0.01969\times15000\times0.01=9.279$。
2. 球差項：$\frac\pi2\times2.7\times10^7\times(0.01969)^3\times10^{-4}=0.032$。這個尺度下球差可以忽略。
3. 加上振幅對比：$9.279-0.032+0.100=9.347$。扣掉一圈 $2\pi$ 剩 3.063。
4. $\sin(3.063)=0.078$，包絡 $e^{-60\times0.01/4}=0.861$。
5. $H=-0.078\times0.861=-0.067$。

10 Å 剛好落在零點旁邊，訊號只剩 7%。換成 9 Å，相位增加約 2.2 弧度，$\lvert H\rvert$ 又回到 0.7 左右。相鄰的尺度可能一個清楚、一個消失，所以不能從單張影像的外觀判斷哪些細節存在。

### 離焦要估多準 {#tolerance}

CTF 的參數是從資料估出來的，一定有誤差。離焦錯 $\delta$，相位就錯 $\pi\lambda\delta s^2$。頻率越高，同樣的 $\delta$ 造成的錯誤越大。

::: proof 離焦誤差造成的訊號損失
真正的 CTF 是 $\sin\chi$，校正時用了 $\sin(\chi+\eta)$，$\eta=\pi\lambda\delta s^2$。把影像加權相加，留下的訊號和 $\sin\chi\sin(\chi+\eta)$ 的平均成正比：

$$
\sin\chi\sin(\chi+\eta)=\tfrac12\big[\cos\eta-\cos(2\chi+\eta)\big] .
$$

離焦分散時 $\chi$ 在許多圈之間變動，第二項平均為 0，剩下 $\frac12\cos\eta$；沒有誤差時是 $\frac12$。所以留下的比例是 $\cos\eta$。$\eta=\pi/4$ 時剩 71%，$\eta=\pi/2$ 時完全沒有，再大就變成負的。令 $\eta=\pi/4$：

$$
|\delta|=\frac1{4\lambda s^2}=\frac{d^2}{4\lambda} .
$$

若每張影像的誤差是 $\delta\sim N(0,\sigma_\delta^2)$，平均的比例是 $\E\cos\eta=e^{-(\pi\lambda\sigma_\delta s^2)^2/2}$，和包絡的推導相同。
:::

{{fig tolerance | 離焦估計有隨機誤差時，校正後留下的訊號比例。實線是模擬，虛線是公式。}}

{{out tolerance}}

目標 4 Å 時離焦可以錯約 {{v tolerance.d4:.0f}} Å，目標 3 Å 時只剩 {{v tolerance.d3:.0f}} Å。冰層本身就有幾百 Å 厚，粒子的高度各不相同，整張照片共用一個離焦值已經不夠。所以高解析度的流程會替每顆粒子個別微調離焦。樣品若傾斜 $\theta$，照片上兩點在垂直於傾斜軸的方向相距 $x$，離焦就差 $x\tan\theta$：傾斜 30°、相距 1,000 Å 就差 577 Å，更不能忽略。

{{run tolerance | 離焦誤差與相位翻轉的損失}}

## Fourier 切片定理 {#slice}

三維與二維之間靠一個定理連接 [@bracewell1956; @derosier1968]。

::: thm Fourier 切片定理
設 $V$ 可積，$P_RV(x,y)=\int V(R\T(x,y,z)\T)\,dz$，則對所有 $(k_x,k_y)$

$$
\widehat{P_RV}(k_x,k_y)=\widehat V\big(R\T(k_x,k_y,0)\T\big) .
$$

投影的二維 Fourier 轉換，是三維 Fourier 轉換在一個通過原點的平面上的值。平面的法向量是 $R$ 的第三列，也就是投影方向。
:::

{{concept slice | 拖曳投影方向，看投影與切面怎麼一起變。按幾次「留下這一片」，就能看到各方向的切面怎麼填滿三維 Fourier 空間。}}

::: proof 逐行證明
**第一步，寫出定義。** $u=(x,y,z)\T$，$\kappa=(k_x,k_y,0)\T$。因為 $\kappa$ 的第三個分量是 0，$k_xx+k_yy=\kappa\cdot u$：

$$
\begin{aligned}
\widehat{P_RV}(k_x,k_y)&=\iint\Big[\int V(R\T u)\,dz\Big]e^{-2\pi\mathrm i(k_xx+k_yy)}\,dx\,dy\\
&=\int_{\R^3}V(R\T u)\,e^{-2\pi\mathrm i\,\kappa\cdot u}\,du .
\end{aligned}
$$

合併成三重積分用到 Fubini 定理，條件是 $V$ 可積。

**第二步，換變數。** 令 $r=R\T u$，$u=Rr$，$du=|\det R|\,dr=dr$：

$$
=\int V(r)\,e^{-2\pi\mathrm i\,\kappa\cdot(Rr)}\,dr .
$$

**第三步，把旋轉移到頻率上。** $\kappa\cdot(Rr)=\kappa\T Rr=(R\T\kappa)\T r=(R\T\kappa)\cdot r$：

$$
=\int V(r)\,e^{-2\pi\mathrm i\,(R\T\kappa)\cdot r}\,dr=\widehat V(R\T\kappa) .
$$

**平面是哪一個。** $R\T\kappa=k_x\,r_1+k_y\,r_2$，$r_1,r_2,r_3$ 是 $R$ 的三列（寫成行向量）。所以平面由 $r_1,r_2$ 張成，法向量是 $r_3$。沿 $r_3$ 方向積分，正好就是光束方向在結構座標裡的樣子：$R\T(0,0,1)\T=r_3$。
:::

定理有三個直接的推論，後面各章會用到。

1. **重建變成填空。** 每張影像填滿一個平面，角度夠多就能覆蓋整個三維頻譜 [@crowther1970]。見[[reconstruction]]。
2. **任兩張影像有一條共同線。** 兩個不重合、通過原點的平面必相交於一條直線。把位移與 CTF 的影響除去後，兩張影像的頻譜在這條線上相等（雜訊除外）。兩張影像的共同線還不足以決定夾角，三張以上合起來，就能在沒有三維模型時推算相對旋轉 [@vanheel1987]。見[[orientation]]。
3. **平面內旋轉不改變平面。** 若 $R'=R_z(\gamma)R$，$r_3$ 不變，投影只是在影像平面內轉了 $\gamma$。所以一個旋轉可以拆成投影方向（兩個角度）與平面內旋轉（一個角度），搜尋時分開處理。

### 用數值驗證，以及內插的代價 {#interp}

密度圖存在規則格點上，切片平面的點多半不在格點上，需要內插。投影用解析公式算，當作真值。

{{fig slice | 左二圖：投影的頻譜與密度圖頻譜的切片。右三圖：切片轉回實空間。不補零的內插讓方框邊緣出現假的亮度。}}

{{out slice}}

::: proof 為什麼補零可以減少內插誤差
密度圖只在方框內非零，寬度 $L$ 個像素。離散 Fourier 轉換的格距是 $1/L$，補零到 $pL$ 後格距變成 $1/(pL)$，等於把同一個連續頻譜取樣得更密，沒有增加新的資訊。

一維線性內插的誤差上界是 $\frac{h^2}8\max|\widehat V''|$，$h$ 是格距。頻譜的二次導數是

$$
\widehat V''(k)=\int(-2\pi\mathrm ix)^2V(x)e^{-2\pi\mathrm ikx}dx ,
$$

大小受 $4\pi^2x_{\max}^2\int|V|$ 限制。所以誤差的上界和 $h^2x_{\max}^2$ 成正比：物體的半徑越大，頻譜變化越快；格距減半，上界降為四分之一。
:::

數值符合這個規律：補零從 1 倍、2 倍到 4 倍，誤差是 {{v slice.t1:.3f}}、{{v slice.t2:.3f}}、{{v slice.t4:.4f}}，每次約降為四分之一。補零到原來邊長的 2 倍，再做三線性內插是常見的折衷，代價是三維 FFT 的記憶體變八倍。

非均勻 FFT（non-uniform fast Fourier transform，NUFFT）換一種做法：先把密度圖除以核函數的 Fourier 轉換，補零做 FFT，再用平滑的核函數從較密的格點取出切片上任意位置的值，可以指定要多準 [@greengard2004; @barnett2019finufft]。這裡誤差約 $5\times10^{-9}$，主要剩密度圖的離散化。ASPIRE 使用這個方法。

::: detail NUFFT 的三個步驟
要算 $F(\xi)=\sum_aV_ae^{-2\pi\mathrm i\,\xi\cdot a}$，$\xi$ 不在格點上。取一個寬度很小的平滑函數 $\varphi$，它的 Fourier 轉換 $\widehat\varphi$ 已知。

1. 在實空間把 $V_a$ 除以 $\widehat\varphi(a)$，補零到兩倍。
2. 做一般的 FFT，得到較密格點上的頻譜。
3. 對每個 $\xi$，用 $\varphi$ 把周圍 $m^3$ 個格點加權相加。

第三步是與 $\varphi$ 的卷積，在實空間等於乘上 $\widehat\varphi$，剛好抵消第一步的除法。剩下的誤差來自 $\varphi$ 截斷後的混疊，$m$ 每加 1，誤差約下降一個數量級。成本是 $O(L^3\log L+m^3M)$，$M$ 是要求值的點數。一般的三線性內插相當於 $m=2$，但省略了第一步的修正。
:::

最後一行是故意弄錯的情況：把 $R\T$ 寫成 $R$，誤差高達 {{v slice.bad:.2f}}，但畫出來仍然是一張合理的投影。方向慣例的錯誤無法用眼睛檢查，只能用已知答案的例子核對。

{{run slice | 三種取切片的方法}}

## 平移就是乘相位 {#shift}

::: proof 位移的 Fourier 轉換
$(T_tf)(u)=f(u-t)$。令 $v=u-t$，

$$
\widehat{T_tf}(k)=\int f(u-t)e^{-2\pi\mathrm i\,k\cdot u}du
=\int f(v)e^{-2\pi\mathrm i\,k\cdot(v+t)}dv
=e^{-2\pi\mathrm i\,k\cdot t}\,\widehat f(k) .
$$
:::

每個係數的大小不變，只有相位改變，所以功率譜對平移不敏感。$t$ 不必是整數像素，這點很重要：像素 1 Å 時，0.5 像素的誤差在 3 Å 造成 $2\pi\times0.5/3\approx60°$ 的相位差。

{{out shift}}

即使位移不是整數個像素，相位法的誤差也小於 $10^{-7}$；搬到最近像素的誤差約 {{v shift.nn:.0%}}，雙線性內插約 {{v shift.bl:.1%}}，因為內插等於再做一次低通濾波。FFT 假設影像是週期的，粒子若移出方框會從另一側繞回來，所以方框外圍要留空白。

{{run shift | 三種平移方法}}

## 雜訊模型 {#noise}

### 從計數到常態分布

偵測器數電子，每個像素的計數服從 Poisson 分布。單一影格中，每個像素平均可能收到不到 1 個電子。整段影片加起來，每個像素則能收到數十個甚至更多。

::: proof 計數夠大時，Poisson 接近常態
$N\sim\mathrm{Poisson}(m)$，標準化 $Z=(N-m)/\sqrt m$。動差生成函數是 $\E e^{\theta N}=\exp\big(m(e^\theta-1)\big)$，所以

$$
\log\E e^{\theta Z}=-\theta\sqrt m+m\big(e^{\theta/\sqrt m}-1\big) .
$$

展開 $e^{\theta/\sqrt m}=1+\frac\theta{\sqrt m}+\frac{\theta^2}{2m}+\frac{\theta^3}{6m^{3/2}}+\cdots$，

$$
\log\E e^{\theta Z}=\frac{\theta^2}2+\frac{\theta^3}{6\sqrt m}+O\Big(\frac1m\Big) .
$$

第一項是標準常態的，第二項給出偏態 $1/\sqrt m$，隨 $m$ 變大而消失。
:::

{{out noise}}

平均 10 個電子時，用常態近似累積機率（整數門檻加 0.5 的連續性修正），最大誤差只有 {{v noise.ks10:.3f}}。之後的對齊、內插與加總會把許多像素混在一起，又更接近常態；變異數隨內插的權重改變，相鄰像素也開始相關。原始計數的變異數等於平均數，亮處的雜訊本來就比較大，但對比只有幾個百分點，把變異數當成常數就夠了。

### 雜訊有顏色

背景的功率譜不是平的。冰的厚薄、碳膜、偵測器的點擴散和非彈性散射，都讓某些頻率比較強。本站用下面的模型：

$$
\widehat\varepsilon(k)\sim N_{\C}\big(0,\sigma^2(k)\big),\qquad\text{不同頻率互相獨立}.
$$

::: proof 平穩雜訊在 Fourier 空間不相關
設雜訊在週期的 $L$ 個像素上平穩，$\Cov(\varepsilon_a,\varepsilon_b)=c(a-b)$，$c$ 以 $L$ 為週期。取 $\widehat\varepsilon_j=\sum_a\varepsilon_ae^{-2\pi\mathrm ija/L}$：

$$
\begin{aligned}
\E\big[\widehat\varepsilon_j\overline{\widehat\varepsilon_l}\big]
&=\sum_{a,b}c(a-b)\,e^{-2\pi\mathrm i(ja-lb)/L}\\
&=\sum_{m}c(m)e^{-2\pi\mathrm ijm/L}\sum_be^{-2\pi\mathrm i(j-l)b/L}\qquad(a=b+m)\\
&=L\,\widehat c_j\,\mathbf 1\{j=l\} .
\end{aligned}
$$

第二行內層的和在 $j\ne l$ 時是完整一圈單位根的和，等於 0。所以共變異數矩陣在 Fourier 空間是對角的，對角元素就是功率譜。若雜訊是常態，不相關等於獨立。影像是實數，$\widehat\varepsilon(-k)=\overline{\widehat\varepsilon(k)}$，所以獨立指的是半個頻率平面；另外半個由共軛決定，零頻率這類自己和自己共軛的係數則是實數。
:::

實空間裡相鄰像素有相關（模擬中是 {{v noise.near:.2f}}），換到 Fourier 空間，不同係數的相關在抽樣誤差之內。$d\times d$ 的共變異數矩陣縮成一條曲線 $\sigma^2(k)$，這是概似能算得動的原因，[[likelihood]]接著用它做白化。

{{fig noise | 左：Poisson(10) 與常態。中：白雜訊與有色雜訊，後者有成片的明暗。右：估計的功率譜和設定值重合。}}

{{run noise | Poisson 與有色雜訊}}

::: warn 這個模型省略了什麼
冰的厚度在一張照片內會變，雜訊不是完全平穩。附近的其他粒子、碳膜邊緣和冰晶也不服從這個分布。影像被內插或縮小之後，頻率之間會出現新的相關。
:::

### 偵測器也會削弱訊號

偵測器對每個頻率的表現，用偵測量子效率（detective quantum efficiency，DQE）描述：輸出的 SNR 除以輸入的 SNR。它介於 0 與 1 之間，DQE 為 0.5 等於丟掉一半的電子。直接電子偵測器在半個 Nyquist 頻率處約 40–60%，到 Nyquist 降到約 25%；早期的電荷耦合元件（charge-coupled device，CCD）只有 7–10% [@mcmullan2016]。這是 2013 年前後解析度大幅進步的主要硬體原因。

## 離散化：像素與方框要多大 {#sampling}

### 像素大小

像素 $a$ 的影像能表示的最高頻率是 $1/(2a)$，稱為 Nyquist 頻率。要做到 3 Å，像素至少要小到 1.5 Å，實務上會再小一些，因為接近 Nyquist 的地方 DQE 低、內插誤差大。更高頻的成分沒有消失，而是折疊回低頻，稱為混疊（aliasing），證明見[[03_fourier]]。

縮小影像時不能只隔點取樣。正確做法是在 Fourier 空間裁掉高頻再轉回來，等於先做理想低通。

縮小也會改變 SNR。像素從 1 Å 併成 2 Å，保留下來的頻率上，訊號與雜訊的比例完全沒變；整張影像的 SNR 卻通常上升，因為被裁掉的高頻幾乎都是雜訊。所以二維分類常在縮小的影像上做：資料量變成四分之一，類別所需的低頻資訊都還在。

### 正規化 {#normalize}

每張照片的亮度與增益不同，粒子影像送進演算法前會先做線性調整：以粒子外圍的圓環估計背景的平均 $\bar b$ 與標準差 $s_b$，把影像換成 $(y-\bar b)/s_b$。這樣所有影像的背景平均是 0、雜訊變異是 1，概似裡才能用同一個 $\sigma^2$。圓環若碰到相鄰的粒子，$s_b$ 會被高估，影像的對比就會偏低，模型裡要保留一個每張影像的倍率來吸收這種誤差。

冰的厚度若在方框內緩慢變化，背景會傾斜。常見的處理是在圓環上擬合一個平面 $\alpha+\beta x+\gamma y$ 再扣掉。

### 方框大小 {#box}

CTF 在實空間是卷積，會把一個點的訊號散開。散開多遠可以從相位的斜率算出來。

::: proof CTF 把頻率 $s$ 的訊號推離原位多遠
看一維。取頻率集中在 $s_0$ 附近的波包 $f(x)=\int G(s)e^{2\pi\mathrm isx}ds$，$G$ 只在 $s_0$ 附近非零。乘上 $e^{\mathrm i\chi(s)}$，在 $s_0$ 附近展開 $\chi(s)\approx\chi(s_0)+\chi'(s_0)(s-s_0)$：

$$
\begin{aligned}
\int G(s)e^{\mathrm i\chi(s)}e^{2\pi\mathrm isx}ds
&\approx e^{\mathrm i[\chi(s_0)-\chi'(s_0)s_0]}\int G(s)\,e^{2\pi\mathrm is\left(x+\chi'(s_0)/2\pi\right)}ds\\
&=(\text{大小為 1 的常數})\times f\Big(x+\frac{\chi'(s_0)}{2\pi}\Big) .
\end{aligned}
$$

波包整個搬動了 $\chi'(s_0)/2\pi$。$\sin\chi$ 含有 $e^{\mathrm i\chi}$ 與 $e^{-\mathrm i\chi}$ 兩項，所以往兩側各搬一份。由式 [[eq:chi]]，

$$
\frac{|\chi'(s)|}{2\pi}=\big|\lambda\Delta f\,s-C_s\lambda^3s^3\big| .
$$

離焦項主導時約為 $\lambda\Delta f/d$，$d=1/s$ 是解析度。
:::

所以方框的半寬至少要是「粒子半徑加上 $\lambda\Delta f/d$」。300 kV、離焦 2.2 µm、3.5 Å 時，這段距離約 124 Å，計入球差後是 {{v box.a:.0f}} Å。直徑 150 Å 的粒子需要約 $150+2\times119\approx390$ Å 的方框。

同一件事在 Fourier 空間的說法是：格距 $1/(La)$ 要細到能取樣 CTF 的振盪。相鄰兩點的相位差 $|\chi'|/(La)$ 要小於 $\pi$，等價於半個方框大於 $|\chi'|/2\pi$。

{{fig box | 同一個物體在不同大小的方框裡套上 CTF，都只顯示中央區域。方框太小時，散開的訊號繞回來疊在粒子上。}}

{{out box}}

測試物體直徑約 60 Å，離焦 2 µm。方框從 48 像素加大到 160 像素，中央區域的誤差從 {{v box.e48:.2f}} 降到 {{v box.e160:.4f}}。

{{run box | 方框大小與訊號繞回}}

## 前向算子的矩陣觀點與伴隨 {#adjoint}

離散化之後，$A=HT_tP_R$ 是一個 $L^2\times L^3$ 的矩陣。$L=200$ 時有 $3\times10^{11}$ 個元素，不可能存下來，也不需要：演算法只用到「$A$ 乘向量」和「$A\T$ 乘向量」兩種運算。最小平方的梯度就是例子，$\nabla_V\frac12\|y-AV\|^2=-A\T(y-AV)$。

$A\T$ 稱為 $A$ 的**伴隨**（adjoint），定義是對所有 $v,y$

$$
\langle Av,\,y\rangle=\langle v,\,A\T y\rangle .
$$

::: proof 三個因子的伴隨各是什麼
**合成。** $\langle HT_tP_Rv,y\rangle=\langle T_tP_Rv,H\T y\rangle=\langle P_Rv,T_t\T H\T y\rangle=\langle v,P_R\T T_t\T H\T y\rangle$，所以 $A\T=P_R\T T_t\T H\T$，順序反過來。

**CTF。** $H$ 在 Fourier 空間是對角的，$H=F^{-1}D_HF$。用單位正規化的 Fourier 轉換（$F^{-1}=F^*$），伴隨是 $F^*\overline{D_H}F$。CTF 是實數，$\overline{D_H}=D_H$，所以 $H\T=H$。

**平移。** 對角元素是 $e^{-2\pi\mathrm ik\cdot t}$，取共軛得 $e^{+2\pi\mathrm ik\cdot t}$，所以 $T_t\T=T_{-t}$：往回移。

**投影。** 對任意影像 $f$，

$$
\begin{aligned}
\langle P_Rv,f\rangle&=\iint\Big[\int v(R\T u)\,dz\Big]f(x,y)\,dx\,dy=\int_{\R^3}v(R\T u)\,f(u_1,u_2)\,du\\
&=\int_{\R^3}v(r)\,f\big((Rr)_1,(Rr)_2\big)\,dr .
\end{aligned}
$$

最後一行換變數 $u=Rr$。因此 $(P_R\T f)(r)=f\big((Rr)_{1,2}\big)$：空間中每一點取它投影到影像上那個位置的值，也就是把影像沿光束方向抹開。這就是反投影。
:::

離散化時，$P$ 與 $P\T$ 常由兩段不同的程式實作：一段從格點內插取值，一段把值分散到格點。兩段必須使用相同的權重，否則 $P\T$ 不是真正的轉置，共軛梯度法會收斂到錯的地方或不收斂。檢查方法很便宜：隨機抽 $v$ 與 $y$，比較兩邊的內積。

{{code adjoint}}

{{out adjoint}}

{{fig adjoint | 一張影像的反投影只是一束抹開的亮帶；300 張不同方向的反投影相加後，中央出現模糊的物體，還需要除以每個頻率被看過的次數。}}

兩個內積的相對差距是 {{v adjoint.gap:.0e}}，在浮點誤差之內。忘了把位移反過來，內積就對不上。這個檢查只要幾行，任何自己寫的投影程式都應該做。

幾何投影的矩陣也很稀疏：每個體素最多影響影像上的四個像素，非零比例 {{v adjoint.nz:.1%}}。乘上 CTF 之後，實空間的矩陣就不再稀疏，所以 CTF 留在 Fourier 空間逐點相乘。小問題可以直接存成稀疏矩陣，大問題就改用函數。

### 對姿態微分 {#gradient}

精修時還需要知道姿態稍微改變，預測影像會怎麼變。在 Fourier 空間裡這很容易寫出來。

::: proof 預測影像對位移與旋轉的導數
記預測影像 $\widehat x(k)=H(k)e^{-2\pi\mathrm ik\cdot t}\widehat V(R\T\kappa)$，$\kappa=(k_x,k_y,0)\T$。

**位移。** 只有指數和 $t$ 有關：

$$
\frac{\partial\widehat x}{\partial t_x}=-2\pi\mathrm i\,k_x\,\widehat x(k) .
$$

**旋轉。** 讓粒子多轉一個小角度 $\omega\in\R^3$，$R\to(I+[\omega]_\times)R$，$[\omega]_\times$ 是滿足 $[\omega]_\times u=\omega\times u$ 的反對稱矩陣。取樣點變成

$$
R\T(I+[\omega]_\times)\T\kappa=R\T(\kappa-\omega\times\kappa) ,
$$

由連鎖律

$$
\widehat x\to\widehat x-H\,e^{-2\pi\mathrm ik\cdot t}\ \nabla\widehat V(R\T\kappa)\cdot R\T(\omega\times\kappa) .
$$

$\omega=(0,0,\omega_3)$ 時，$\omega\times\kappa=\omega_3(-k_y,k_x,0)\T$ 仍在切片平面內，這就是影像的平面內旋轉。另外兩個分量把取樣點推出平面，需要密度圖頻譜在平面外的梯度。
:::

這些導數可以拿來做兩件事。一是用梯度法直接微調姿態，不必在網格上逐點搜尋。二是代入上一章的 Cramér–Rao 下界，估計這顆粒子的姿態最多能定到多準：導數的長度越大，下界越小。

兩個導數都帶有 $|k|$ 的因子：高頻對姿態最敏感，也最先被錯誤的姿態破壞。粗略搜尋因此先用低頻，誤差的地形平緩，不容易卡在局部解；後期才加入高頻提高精度。

## 單一離焦會留下洞 {#combine}

CTF 的零點讓單張影像缺掉一些頻率，不同離焦的零點在不同位置，可以互補。

::: proof 多張影像的合併公式
已對齊的 $n$ 張影像，在某個頻率上 $\widehat y_i=H_i\widehat x+\widehat\varepsilon_i$，雜訊變異 $\sigma^2$，$\widehat x$ 的先驗變異 $\tau^2$。最小化

$$
\frac1{\sigma^2}\sum_i|\widehat y_i-H_i\widehat x|^2+\frac{|\widehat x|^2}{\tau^2} .
$$

對 $\overline{\widehat x}$ 微分設為 0：$-\sum_iH_i(\widehat y_i-H_i\widehat x)/\sigma^2+\widehat x/\tau^2=0$，得到

$$
\widehat x=\frac{\sum_iH_i\,\widehat y_i}{\sum_iH_i^2+\sigma^2/\tau^2} .
$$

分母的 $\sum_iH_i^2$ 是這個頻率累積到的訊號量；不加正則化時，合併後的雜訊變異數就是 $\sigma^2/\sum_iH_i^2$。只要有一部分影像在這個頻率不為 0，就能補上。
:::

分子的 $H_i\widehat y_i$ 同時做了兩件事：把負號翻正，並依 $\lvert H_i\rvert$ 加權，訊號弱的影像少算一點。

有一種簡化的做法叫相位翻轉（phase flipping），只乘 $\mathrm{sign}(H_i)$。它修正正負號，不處理強弱，雜訊的功率譜也不變，適合只看單張影像的步驟。它損失多少可以算出來。直接除以 $H_i$ 則不可行，零點附近的雜訊會被無限放大。

::: proof 相位翻轉的 SNR 是加權合併的 81%
$n$ 張影像用權重 $a_i$ 相加，$\sum_ia_i\widehat y_i$ 的訊號是 $\widehat x\sum_ia_iH_i$，雜訊變異是 $\sigma^2\sum_ia_i^2$，功率 SNR 和

$$
\frac{\big(\sum_ia_iH_i\big)^2}{\sum_ia_i^2}
$$

成正比。由 Cauchy–Schwarz 不等式，它不超過 $\sum_iH_i^2$，等號在 $a_i\propto H_i$ 時成立，所以加權合併是最佳的線性組合。

相位翻轉取 $a_i=\mathrm{sign}(H_i)$，得到 $\big(\sum_i|H_i|\big)^2/n$。離焦分散時相位近似均勻分布，$|\sin|$ 的平均是 $2/\pi$，$\sin^2$ 的平均是 $1/2$。兩者的比是

$$
\frac{(2/\pi)^2}{1/2}=\frac8{\pi^2}\approx0.81 .
$$
:::

等於丟掉約兩成的影像。[[#ctf]]的程式用真實的 CTF 值算出 {{v tolerance.flip:.2f}}，和理論一致。

{{fig defocus_combo | 600 張影像，離焦全部相同或均勻分散。單一離焦在零點附近的誤差是尖峰，分散後各頻率都看得到。}}

{{out defocus_combo}}

同樣的張數與雜訊，離焦全部相同時，最差的一圈頻率的相對平方誤差是 {{v defocus_combo.x1:.2f}}，分散後是 {{v defocus_combo.x2:.2f}}（只看第 5 到 27 圈），各圈平均也從 {{v defocus_combo.a1:.2f}} 降到 {{v defocus_combo.a2:.2f}}。收資料時刻意設定一個離焦範圍，就是這個道理。加權合併的統計推導見[[reconstruction]]。

{{run defocus_combo | 單一離焦與混合離焦}}

## Ewald 球：投影近似的極限 {#ewald}

切片定理假設樣品裡每一層的離焦相同。厚度 $D$ 的樣品，最上層和最下層的離焦相差 $D$。

::: proof 厚度造成的誤差
高度 $z$ 的一層離焦是 $\Delta f+z$，比中間那層多出相位 $\pi\lambda zs^2$。它超過 $\pi/2$ 時，貢獻開始反向：

$$
\pi\lambda|z|s^2<\frac\pi2\quad\Leftrightarrow\quad|z|<\frac{1}{2\lambda s^2}=\frac{d^2}{2\lambda} .
$$

再看平均的效果。設各層的內容相互獨立、強度均勻，平均的轉移函數是

$$
\frac1D\int_{-D/2}^{D/2}e^{\mathrm i\pi\lambda zs^2}dz
=\frac{\sin(\pi\lambda Ds^2/2)}{\pi\lambda Ds^2/2} .
$$

這是 sinc 函數，$\lambda Ds^2/2=1$ 時降到 0。若用同一個離焦處理整顆粒子，訊號就依這個比例衰減。
:::

{{out ewald}}

{{fig ewald | 左：電子實際取樣的是曲面，電壓越低彎得越多。右：不同厚度的樣品，用單一離焦處理時的對比衰減。}}

幾何的說法是：散射前後電子的能量不變，波向量長度都是 $1/\lambda$，所以能取樣到的三維頻率落在半徑 $1/\lambda$ 的球面上，稱為 Ewald 球 [@derosier2000]。它在頻率 $s$ 處離平面的高度是

$$
\frac1\lambda-\sqrt{\frac1{\lambda^2}-s^2}\approx\frac{\lambda s^2}2 .
$$

三維頻譜的特徵寬度約 $1/D$，高度差遠小於它時，球面和平面取到的值相同。條件 $\lambda s^2/2\ll1/D$ 和上面的相位條件是同一件事。

以對比降到 0.8 為界。電壓 300 kV 時，200 Å 厚的粒子到 {{v ewald.l200:.1f}} Å 才達到這個界線，1,000 Å 的大病毒在 {{v ewald.l1000:.1f}} Å 就達到了。電壓降到 100 kV，200 Å 厚的粒子在 {{v ewald.l200k1:.1f}} Å 就會達到。推導假設各層互相獨立，所以這是粗估。直接模擬 Reovirus 的研究也看到同樣的趨勢：曲率到 2.5 Å 附近才造成嚴重的誤差 [@leong2010]。

Ewald 球還有一個用處。球面有曲度，原結構與鏡像在球面上取到的值不同，所以解析度夠高時，手性原則上可以由資料判斷，[[spa_overview]]證明的鏡像對稱只在投影近似下成立。

{{run ewald | 厚度與解析度的關係}}

## 三個套件算出來一樣嗎 {#packages}

同一張密度圖、同一組角度與顯微鏡參數，分別交給 ASPIRE 0.14.3、RELION 5.1 與 EMAN2 2.99。

{{code packages}}

{{fig packages | 同一個方向的投影。下排是與解析投影的差，色階只到最大值的 ±1.5%。}}

{{out packages}}

投影的差異來自內插：ASPIRE 用 NUFFT；RELION 在補零的 Fourier 空間做內插；EMAN2 這裡選的投影器在實空間轉密度圖再加總，誤差集中在尖峰處，因為內插把尖峰磨平了。三者都在 1% 上下或更小。

CTF 有兩個值得留意的地方。

**正負號相反。** RELION 與 EMAN2 的 $H(0)$ 是 $+w$，本站與 ASPIRE 是 $-w$。兩種約定描述同一件事：前者先把影像的黑白反轉，讓粒子是亮的，再配上低頻為正的 CTF。兩邊只要一致就沒有問題，混用則會重建出黑白相反的密度圖。裁切粒子時的「反轉對比」選項就是在處理它。

**同名的功能也要驗證。** EMAN2 的 `math.simulatectf` 沿 $y$ 軸和本站一致，全部頻率一起比卻差很多。檢查後發現，這個版本的程式用補過邊的寬度 $L+2$ 計算 $x$ 方向的頻率，圓環因此被拉成微扁的橢圓；照這個方式修正 $x$ 軸，最大差降到 {{v packages.fix:.2f}}，剩下的可能來自查表內插。只有這個模擬用的處理器受到影響，而且方框越大，影響越小。這個例子說明，拿套件當標準答案之前，也要用已知的式子核對一次。

## 計算量 {#cost}

設影像 $L\times L$，密度圖 $L^3$，補零 $p$ 倍。

| 運算 | 成本 | 說明 |
|---|---|---|
| 密度圖的三維 FFT | $O(p^3L^3\log L)$ | 每次更新 $V$ 做一次 |
| 取一張切片 | $O(L^2)$ | 每個點都用鄰近的 8 個格點做內插 |
| 實空間直接投影 | $O(L^3)$ | 沒有共用的前處理 |
| 平移、套 CTF | $O(L^2)$ | Fourier 空間逐點相乘 |
| 影像的二維 FFT | $O(L^2\log L)$ | 每張一次，之後留在 Fourier 空間 |

產生 $m$ 個方向的投影，Fourier 法是 $O(p^3L^3\log L+mL^2)$，實空間是 $O(mL^3)$。$L=256$、$m=10^4$ 時，兩者的主要項是 $6.6\times10^8$ 與 $1.7\times10^{11}$，加上 $p=2$ 的三維 FFT 約 $4\times10^9$，Fourier 法仍省了數十倍。

比較影像與參考圖時還可以再省：只取解析度範圍內的係數，並利用實數影像的共軛對稱只算一半。目標解析度是 Nyquist 的一半時，係數剩下約 $\pi/16$，再取一半，約十分之一。

記憶體也要先算。$L=256$、補零 2 倍的三維頻譜，用單精度複數並只存一半，約 $512\times512\times257\times8$ 位元組，等於 0.54 GB；$L=512$ 就是 4.3 GB，再加上重建要累加的分子與分母，單張顯示卡很快就滿了。常見的對策是先在低解析度做大範圍搜尋，只把目前解析度需要的頻率放進記憶體，解析度提高時再擴大。

精度方面，單精度浮點約有七位有效數字，對單張影像綽綽有餘。累加幾十萬張影像時，大數加小數會丟掉尾數，所以累加器常用雙精度，或分批加總後再合併。

核心運算寫成程式只有幾行：

```pseudo
# 前向模型(密度圖 V, 旋轉 R, 位移 t, CTF 參數)
Vhat = fft3(zero_pad(V, 2))                // 只做一次
for each 格點索引 j = (jx, jy), |j| <= jmax:
  k = j / (L * pixel)                      // 物理頻率，單位 1/Å
  q = transpose(R) * (jx, jy, 0)           // 切片定理
  s = trilinear(Vhat, 2 * q)               // 補零 2 倍，座標乘 2
  s = s * exp(-2 pi i (k . t))             // 平移
  yhat[j] = H(k) * s                       // CTF
return yhat
```

```pseudo
# 伴隨(影像 yhat, R, t, CTF 參數)
for each j with |j| <= jmax, k = j / (L * pixel):
  g = conj(exp(-2 pi i (k . t))) * H(k) * yhat[j]
  spread g onto the 8 neighbours of 2 * transpose(R) * (jx, jy, 0)      // 權重和內插相同
return crop(adjoint_fft3(grid))            // 所有影像累加完才做一次
```

## 這個模型用了哪些假設 {#assumptions}

把前面各節的假設放在一起，方便遇到問題時回頭查。

| 假設 | 什麼時候不成立 | 常見的補救 |
|---|---|---|
| 弱相位，強度對 $V$ 線性 | 樣品很厚，或含有重原子 | 用多層模型描述波的傳播 |
| 各高度的離焦相同 | 粒子很大、解析度很高、電壓低 | Ewald 球修正 |
| 一張照片一組離焦 | 樣品傾斜，或冰層起伏 | 局部或逐顆粒子估計離焦 |
| 像差只有離焦、像散、球差 | 解析度高於約 2.5 Å | 估計彗差等高階像差 |
| 振幅對比是常數 | 一般影響很小 | 當成固定參數，或一起微調 |
| 雜訊平穩、常態 | 碳膜邊緣、冰晶、鄰近粒子 | 挑粒子時避開，遮罩外的區域不計 |
| 粒子是剛體，全部相同 | 有不同構形 | 讓 $V$ 隨影像改變 |
| 曝光期間結構不變 | 輻射損傷隨劑量累積 | 依劑量對每個影格加權 |

最後兩項不是成像的問題，但在資料裡看起來很像包絡：不同構形或損傷程度的平均，都表現為局部的高頻變弱。單看一條 B 因子曲線，分不出原因是透鏡、移動還是結構本身。

更完整的模擬會逐層計算波的傳播，並加入偵測器的點擴散與非彈性散射 [@vulovic2013]。它適合用來產生測試資料，見[[synthetic_data]]；重建時仍然用式 [[eq:forward]]，因為線性模型才能快速求解。

::: key 這一章的重點
- 蛋白質主要改變電子波的相位。正焦時幾乎看不到相位，離焦與球差把它轉成明暗，相位很小時這個過程是線性的。
- CTF 是 $-\sin(\chi+\arcsin w)$ 乘上包絡。離焦決定零點位置，第一個零點約在 $1/\sqrt{\lambda\Delta f}$；振幅對比保留低頻，包絡壓低高頻。
- 投影的二維 Fourier 轉換是三維 Fourier 轉換的一個中央切片。補零 2 倍可把內插誤差降為約四分之一，NUFFT 可以更準。
- 平穩雜訊在 Fourier 空間互不相關，共變異數矩陣縮成一條功率譜。
- 方框半寬至少要有粒子半徑加上 $\lambda\Delta f/d$，否則 CTF 散開的訊號會繞回來。
- 投影與反投影必須是真正的轉置，用隨機向量的內積檢查。
- 投影近似大致適用於 $D\lesssim d^2/\lambda$，更厚或解析度更高就要考慮 Ewald 球。
:::

有了前向模型與雜訊模型，[[likelihood|下一章]]把它們合成概似，說明怎麼比較一張影像和許多候選姿態。
