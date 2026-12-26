---
title: 前處理：位移校正、劑量加權與 CTF 估計
short: 前處理
subtitle: 顯微鏡交出來的是一段又暗又晃的影片。這一章把它變成可以建模的粒子影像，並算清楚每一步的估計誤差會吃掉多少高頻訊號。
formula: $\widehat x_j-\widehat x_i,\qquad \widehat F(k)=\dfrac{\sum_iq_i(k)F_i(k)}{\sqrt{\sum_iq_i(k)^2}},\qquad \widehat{\Delta f}$
card: 兩兩位移的最小平方、對總和迭代對齊、局部位移的多項式與高斯過程、劑量加權、CTF 擬合與離焦的 Fisher 資訊、方框大小。
---
全站的觀測模型 $y_i=H_iT_{t_i}P_{R_i}V+\varepsilon_i$ 從一張張置中的粒子影像開始。真正的原始資料是影片：每個視野曝光幾秒鐘，相機把它切成幾十個影格。從影片到 $y_i$，要先估計三組參數：

- 每個影格、每個位置移動了多少。
- 每個影格、每個頻率還剩多少訊號。
- 每張顯微照片（甚至每顆粒子）的離焦與像散。

這三組參數後面都當成已知數使用。它們的誤差不會消失，會變成高頻訊號的衰減。這一章的每一節都做兩件事：推導估計量，再算它的誤差會損失多少解析度。CTF 的物理推導見[[image_formation]]，匹配濾波與概似的基本結果見[[likelihood]]。

## 影片的觀測模型 {#movie}

設影片有 $T$ 個影格，第 $i$ 個影格在像素 $p$ 收到的電子數是

{{concept movie | 一段影片怎麼變成一張照片：對齊、加權、相加。}}

$$
c_{ip}\sim\operatorname{Poisson}\big(g_p\,m\,[1+x(r_p-s_i)]\big),\qquad i=1,\dots,T .
$$ (eq:movie)

$m$ 是每個影格每像素的平均電子數，$x$ 是樣品的對比（已乘上 CTF，平均為 0），$s_i\in\R^2$ 是第 $i$ 個影格的位移，$g_p$ 是像素 $p$ 的增益（gain），也就是偵測器各像素靈敏度的差異。

對比 $x$ 的標準差通常只有百分之幾。以每個影格 1.5 e/Å²、像素 2 Å 為例，$m=6$，散粒雜訊的相對標準差是 $1/\sqrt6\approx0.41$，遠大於對比。校正增益後，把 $c/m-1$ 當成觀測值，Poisson 的變異數幾乎不隨 $x$ 改變，所以可以近似成

$$
y_i(r)=x(r-s_i)+n_i(r),\qquad \Var n_i=\sigma^2=1/m .
$$ (eq:frame)

雜訊在不同影格之間獨立，總劑量固定時，切成幾個影格都不改變總資訊量。這是電子計數相機可以把曝光切細的原因 [@li2013]。

### 增益沒校正好，會假裝成「沒有移動」

$g_p$ 要用沒有樣品的平場影像估計。設平場在像素 $p$ 累積了 $C_p$ 個電子，照明均勻。

::: proof 增益估計的誤差與它在互相關中的份量
平場計數 $C_p\sim\operatorname{Poisson}(Cg_p)$，$C$ 是每像素的平均累積電子數。最大概似估計是 $\widehat g_p=C_p/C$，整體倍率不可識別，慣例是讓 $g$ 的平均為 1。相對誤差

$$
\frac{\widehat g_p-g_p}{g_p}=\eta_p,\qquad \E\eta_p=0,\qquad \Var\eta_p=\frac{1}{Cg_p}\approx\frac1C .
$$

影格除以 $\widehat g$ 之後，

$$
\frac{c_{ip}}{m\widehat g_p}-1\approx x(r_p-s_i)+n_{ip}-\eta_p .
$$

$\eta_p$ 在每個影格都一樣，不隨樣品移動。兩個影格的互相關除了在真位移 $s_j-s_i$ 有一個峰，在 0 也有一個峰。每個像素平均貢獻的能量分別是

$$
\text{真峰：}\Var(x),\qquad \text{假峰：}\Var(\eta)=1/C .
$$

假峰要低於真峰，至少需要 $C>1/\Var(x)$。對比的標準差是 0.08 時，$C$ 要超過 156 個電子，實務上會取大很多倍。
:::

下圖的真位移是 5 個像素。平場只累積 100 個電子時，最高峰落在 0，程式會回報「沒有移動」。

{{fig fixed | 兩個影格的互相關剖面。橘色虛線是真位移，灰色點線是原點。中：平場影像太吵。右：同一組影像加上 B-factor。}}

原點的假峰很尖，因為 $\eta_p$ 在各像素獨立，能量平均分布在所有頻率；樣品的訊號則偏向低頻。所以把每個影格乘上 $e^{-B\lvert k\rvert^2/4}$ 壓低高頻，假峰矮下去，真峰幾乎不受影響。MotionCorr 建議 $B$ 取 100–200 像素² [@li2013]，RELION 的預設值是 150 像素²。右圖也顯示代價：峰變寬了，位移的精度會下降。所以位移校正時用低頻找位移，找到之後套用到完整頻寬的影格上。

{{run fixed | 固定圖樣與 B-factor}}

## 沒校正的移動吃掉哪些訊號 {#blur}

把 $T$ 個影格直接相加，頻率 $k$ 的訊號是

$$
\frac1T\sum_{i=1}^Te^{-2\pi ik\cdot s_i}\,X(k)=A(k)X(k),
$$

$X$ 是 $x$ 的 Fourier 轉換，$\lvert A(k)\rvert\le1$。兩種常見的軌跡有閉式解。

::: proof 等速漂移與隨機抖動的衰減
**等速漂移**，曝光期間總共移動 $D$（向量）。影格很多時總和趨近積分：

$$
A(k)=\int_0^1e^{-2\pi ik\cdot Du}\,du=e^{-\pi ik\cdot D}\,\frac{\sin(\pi k\cdot D)}{\pi k\cdot D}.
$$

漂移不大時，頻率的方向越接近漂移方向，衰減越多，垂直的則不受影響。所以 Thon 環（功率譜上的 CTF 條紋）在漂移方向消失，垂直方向還在。

**隨機抖動**，$s_i\sim N(0,\sigma_m^2I_2)$ 互相獨立。用常態分布的特徵函數，

$$
\E A(k)=\E e^{-2\pi ik\cdot s}=e^{-2\pi^2\sigma_m^2\lvert k\rvert^2} .
$$

和 B-factor 的寫法 $e^{-B\lvert k\rvert^2/4}$ 對照，

$$
B=8\pi^2\sigma_m^2 .
$$
:::

$$
\E A(k)=e^{-B\lvert k\rvert^2/4},\qquad B=8\pi^2\sigma_m^2 .
$$ (eq:bmotion)

校正之後，剩下的位移誤差也服從同一條公式。每個方向的標準差是 0.3 Å 時，$B={{v budget.B3:.1f}}$ Å²；0.6 Å 時就變成 {{v budget.B6:.1f}} Å²。誤差加倍，$B$ 變四倍。

一個影格之內的移動沒辦法用整個影格平移修正。若每個影格移動 1 Å，3 Å 訊號剩下 $\sin(\pi/3)/(\pi/3)=0.83$。把一次曝光拆成更多影格，可以減少這種損失，但每個影格的訊號更弱，位移更難估，這是接下來要處理的取捨。

Li 等人的資料說明了問題有多普遍：553 部影片中，累積移動在 4 Å 以下的只有 4 部；對每部影片整體平移校正後，同一批粒子的解析度從 4.2 Å 進步到 3.5 Å [@li2013]。

## 兩兩位移的最小平方 {#pairwise}

先假設整個視野一起平移。最直接的做法是量相鄰兩個影格的位移，再逐影格累加。問題是誤差也會累加。MotionCorr [@li2013] 改成把所有 $\binom T2$ 對都量一次，再找一條最一致的軌跡。

設第 $i$ 個影格的位置是 $s_i$，量到的相對位移是

$$
b_{ij}=s_j-s_i+e_{ij},\qquad 1\le i<j\le T .
$$ (eq:pair)

$x$ 與 $y$ 方向可以分開解，以下把 $s$ 當成純量。寫成矩陣 $b=As+e$，$A$ 的每一列有一個 $-1$ 和一個 $+1$。四個影格時

$$
A=\begin{pmatrix}-1&1&0&0\\-1&0&1&0\\-1&0&0&1\\0&-1&1&0\\0&-1&0&1\\0&0&-1&1\end{pmatrix},\qquad
b=\begin{pmatrix}b_{12}\\b_{13}\\b_{14}\\b_{23}\\b_{24}\\b_{34}\end{pmatrix}.
$$

**可識別性。** $A\mathbf 1=0$，所有影格一起平移同樣的量，資料不會改變，所以 $s$ 的整體平移不可識別，$A$ 的秩是 $T-1$。處理方式有三種，解是等價的：固定 $s_1=0$；要求 $\sum_is_i=0$；或像原論文那樣，改用 $T-1$ 個相鄰位移 $r_i=s_{i+1}-s_i$ 當未知數，此時每一列變成一段連續的 1。

::: proof 最小平方解有閉式，誤差不隨間隔增加
取 $\sum_is_i=0$。$A\T A$ 的對角元素是每個影格出現的次數 $T-1$，非對角元素都是 $-1$，所以

$$
A\T A=TI-\mathbf 1\mathbf 1\T .
$$

在 $\sum_is_i=0$ 之下，$A\T As=Ts$。令 $b_{ji}=-b_{ij}$、$b_{jj}=0$，$(A\T b)_j=\sum_ib_{ij}$，正規方程式給出

$$
\widehat s_j=\frac1T\sum_{i=1}^Tb_{ij} .
$$

也就是第 $j$ 個影格相對於所有影格的平均位移。

假設 $e_{ij}$ 互相獨立、變異數 $\sigma_e^2$。看任兩個影格的差：

$$
\widehat s_c-\widehat s_a=\frac1T\Big[2b_{ac}+\sum_{i\ne a,c}(b_{ic}-b_{ia})\Big].
$$

$b_{ac}$ 出現兩次，其餘 $2(T-2)$ 項各出現一次，所以

$$
\Var(\widehat s_c-\widehat s_a)=\frac{4\sigma_e^2+2(T-2)\sigma_e^2}{T^2}=\frac{2\sigma_e^2}{T} .
$$

逐影格累加則是 $c-a$ 個獨立誤差相加，變異數 $(c-a)\sigma_e^2$。
:::

$$
\Var(\widehat s_c-\widehat s_a)=
\begin{cases}
(c-a)\,\sigma_e^2,&\text{逐影格累加},\\[1mm]
2\sigma_e^2/T,&\text{兩兩最小平方}.
\end{cases}
$$ (eq:pairvar)

$T=40$ 時，兩種方法估計首尾影格相對位移的變異數相差 $39\times20=780$ 倍。這個數字好得不像真的，因為它用了一個不成立的假設：$e_{ij}$ 互相獨立。$b_{12}$ 與 $b_{13}$ 都用到第 1 個影格，第 1 個影格的雜訊會同時影響兩者。

### 互相關的誤差其實有兩部分

::: proof 互相關峰值誤差的分解
只看一個方向，$\partial$ 表示對該方向微分。把兩個影格都移到正確位置，$y_i=x+n_i$、$y_j=x+n_j$，互相關 $c(\delta)=\langle y_i,\,y_j(\cdot+\delta)\rangle$ 的峰值應該在 0，實際在 $e_{ij}$。誤差不大時做一次 Newton 步，

$$
e_{ij}\approx-\frac{c'(0)}{c''(0)} .
$$

分母取主要項，$c''(0)\approx\langle x,\partial^2x\rangle=-\|\partial x\|^2$。分子展開成四項：

$$
\begin{aligned}
c'(0)&=\langle x+n_i,\ \partial x+\partial n_j\rangle\\
&=\langle x,\partial x\rangle+\langle n_i,\partial x\rangle+\langle x,\partial n_j\rangle+\langle n_i,\partial n_j\rangle\\
&=0+\langle n_i,\partial x\rangle-\langle n_j,\partial x\rangle+\langle n_i,\partial n_j\rangle .
\end{aligned}
$$

最後一行用了分部加總 $\langle x,\partial n\rangle=-\langle\partial x,n\rangle$。令

$$
u_i=\frac{\langle n_i,\partial x\rangle}{\|\partial x\|^2},\qquad
w_{ij}=\frac{\langle n_i,\partial n_j\rangle}{\|\partial x\|^2},
$$

則 $e_{ij}=u_i-u_j+w_{ij}$。白雜訊下

$$
\sigma_u^2=\Var u_i=\frac{\sigma^2}{\|\partial x\|^2},\qquad
\sigma_w^2=\Var w_{ij}=\frac{\sigma^4\sum_k(2\pi k_x)^2}{\|\partial x\|^4},
$$

加總範圍是互相關用到的頻率。不同影格配對所對應的 $w_{ij}$ 彼此不相關，例如 $\E[w_{ij}w_{il}]$ 含有 $\E[n_j]\E[n_l]=0$。
:::

$$
e_{ij}=u_i-u_j+w_{ij},\qquad
\frac{\sigma_w^2}{\sigma_u^2}=\frac{\sigma^2\sum_k(2\pi k_x)^2}{\|\partial x\|^2} .
$$ (eq:decomp)

$u_i$ 是第 $i$ 個影格的雜訊和**乾淨訊號**的耦合，$w_{ij}$ 是兩個影格的雜訊互相耦合。右邊的比例就是 SNR 的倒數（以 $\lvert k\rvert^2$ 加權）。兩者的行為完全不同：

- $u_i-u_j$ 正好長得像「位移差」，任何線性組合都分不出它和真正的位移。它在累加時中間各項互相抵消，只留下頭尾，在最小平方時則原封不動。
- $w_{ij}$ 才是最小平方能平均掉的部分。

所以更正確的變異數是

$$
\Var(\widehat s_c-\widehat s_a)=
\begin{cases}
2\sigma_u^2+(c-a)\sigma_w^2,&\text{逐影格累加},\\[1mm]
2\sigma_u^2+2\sigma_w^2/T,&\text{兩兩最小平方}.
\end{cases}
$$ (eq:pairvar2)

$2\sigma_u^2$ 是共同的下限，等於拿無雜訊影像當參考時的誤差。

{{fig pairwise | 點是模擬，線是公式。左：每對誤差獨立。中、右：真的產生 12 個影格並量互相關，灰色點線是共同下限 $\sqrt2\,\sigma_u$。}}

{{out pairwise}}

影格 SNR 是 1 時，$\sigma_w^2/\sigma_u^2={{v pairwise.hr:.2f}}$，累加到最後一個影格的誤差是 {{v pairwise.hc:.3f}} 像素，最小平方是 {{v pairwise.hl:.3f}}，只差兩倍左右。SNR 降到 0.08，比例升到 {{v pairwise.lr:.1f}}，兩者變成 {{v pairwise.lc:.2f}} 與 {{v pairwise.ll:.2f}} 像素。影格越暗，兩兩最小平方越值得。最右圖的橘點略高於公式，因為誤差已經大到線性近似開始失準。

{{run pairwise | 設計矩陣、最小平方與兩種模擬}}

方程式比未知數多，還有另一個好處：可以檢查殘差。$\lvert b_{ij}-(\widehat s_j-\widehat s_i)\rvert$ 特別大的那幾對，多半是互相關選錯了峰。MotionCorr 把殘差超過 1 像素的方程式刪掉再解一次，只要刪完之後 $A$ 的秩沒有掉下來 [@li2013]。它也可以跳過相鄰的影格，因為那幾對的真位移接近 0，最容易被固定圖樣騙。

::: detail 次像素的峰值位置
互相關只在整數位移上算得到。峰值附近可以用拋物線近似：設相鄰三點的值是 $a,b,d$（中間最大），通過三點的拋物線頂點在

$$
\delta=\frac12\cdot\frac{a-d}{a-2b+d} .
$$

另一種做法是把峰值附近 $16\times16$ 的區域取出，在 Fourier 空間補零到 $512\times512$ 再轉回來，位置可以讀到 1/32 像素 [@li2013]。讀得細不代表估得準，準確度由式 [[eq:decomp]] 決定。
:::

## 對總和迭代對齊 {#iterative}

兩兩配對要算 $\binom T2$ 張互相關，影格數 $T=40$ 是 780 張，而且每一張都是「雜訊對雜訊」。另一條路是把影格對齊到其餘影格的總和。這不是權宜之計，它正好是最大概似。

::: proof 未知影像消去之後，目標是總和的能量
式 [[eq:frame]] 中 $x$ 也是未知的。對白雜訊，負對數概似正比於

$$
Q(s,x)=\sum_{i=1}^T\big\|\mathcal T_{-s_i}y_i-x\big\|^2,
$$

$\mathcal T_{-s_i}$ 是平移算子，把第 $i$ 個影格移回原位，不改變範數。固定 $s$，$x$ 的最佳解是平均

$$
\widehat x=\frac1TS(s),\qquad S(s)=\sum_i\mathcal T_{-s_i}y_i .
$$

代回去，

$$
\begin{aligned}
Q(s,\widehat x)&=\sum_i\|y_i\|^2-\frac2T\|S\|^2+\frac1T\|S\|^2\\
&=\sum_i\|y_i\|^2-\frac1T\|S(s)\|^2 .
\end{aligned}
$$

第一項和 $s$ 無關，所以要最大化

$$
\|S(s)\|^2=\sum_i\|y_i\|^2+2\sum_{i<j}\big\langle \mathcal T_{-s_i}y_i,\ \mathcal T_{-s_j}y_j\big\rangle .
$$

固定其他影格，只看第 $i$ 個影格，和 $s_i$ 有關的部分是 $2\langle \mathcal T_{-s_i}y_i,\,S_{-i}\rangle$，$S_{-i}=\sum_{j\ne i}\mathcal T_{-s_j}y_j$。最佳的 $s_i$ 就是使 $y_i$ 與 $S_{-i}$ 的互相關達到最大值的位移。逐影格更新，$\|S\|^2$ 不會下降。
:::

$$
\widehat s=\argmax_s\ \Big\|\sum_i\mathcal T_{-s_i}y_i\Big\|^2
=\argmax_s\sum_{i<j}\big\langle \mathcal T_{-s_i}y_i,\,\mathcal T_{-s_j}y_j\big\rangle .
$$ (eq:sumobj)

右邊說明了它和上一節的關係：同樣用到所有配對的互相關，差別在**先加總再找峰**，還是先找峰再平均。訊號夠強時兩者幾乎一樣；訊號弱的時候，單獨一對的峰值常常選錯，先加總就安全得多。

推導也說明為什麼要把自己排除在外。若拿包含自己的 $S$ 當參考，互相關會多一項 $\langle \mathcal T_{-s}y_i,\,\mathcal T_{-s_i^{\text{舊}}}y_i\rangle$，它是 $y_i$ 的自相關，峰值永遠在舊位置，能量又遠大於訊號，更新就會卡住。Unblur [@grant2015] 每次都用不含自己的總和，並在每一輪之後對軌跡擬合平滑的樣條（spline）。alignframes_lmbfgs [@rubinstein2015] 直接對式 [[eq:sumobj]] 的梯度做 L-BFGS，並加上平滑懲罰。

{{code _align}}

這個版本和 RELION 自己的實作有相同的骨架：總和減去自己、兩邊各乘一次 B-factor、整數峰值加二次內插。

{{steps align-steps | 迭代位移校正：12 個影格、每個影格 1.2 e/Å²，40 顆粒子加上非晶冰}}

一輪就把軌跡誤差從 {{v align.e0:.2f}} 像素降到 {{v align.e1:.2f}}，最後停在 {{v align.elast:.2f}}。停下來不代表誤差變成 0，只代表已經到了式 [[eq:pairvar2]] 的雜訊下限附近。

{{fig align | 左、中：總和的功率譜（取對數並平滑）。右：依頻率半徑平均，1 是散粒雜訊的水準。}}

右圖最能說明校正做了什麼。直接相加時，0.075 1/Å（約 13 Å）以外的條紋幾乎消失；校正之後一路看得到 0.18 1/Å。每個影格的雜訊沒有減少，只是訊號重新對齊，相加時不再互相抵消。

{{run align | 產生影片、校正與功率譜}}

::: detail 平滑懲罰與它的閉式解
真實的軌跡不會突然轉向。把二階差分的平方加進目標 [@rubinstein2015]：

$$
\min_s\ -\|S(s)\|^2+\mu\sum_{i=3}^T(s_i-2s_{i-1}+s_{i-2})^2 .
$$

在峰值附近把第一項近似成二次式 $\tfrac h2\sum_i(s_i-\widehat s_i)^2$，$\widehat s_i$ 是各影格單獨的峰值，$h$ 是峰的曲率。令 $D_2$ 是二階差分矩陣，解為

$$
s=\Big(I+\frac{2\mu}hD_2\T D_2\Big)^{-1}\widehat s .
$$

曲率 $h$ 大（峰很尖、訊號強）時，幾乎不修正；$h$ 小時才往平滑的軌跡靠。這和貝氏估計的先驗是同一件事，下一節會寫得更完整。
:::

## 局部位移：每個位置移得不一樣 {#local}

電子束照在懸空的薄冰上，冰層會像鼓面一樣拱起。投影到影像平面，中央與邊緣的位移方向不同。整體平移只能抓到平均，剩下的局部位移得另外估。

這裡又遇到偏差與變異的取捨：區塊越小，越能反映各處位移的差異，位移卻也越難估準。視野切成 $m\times m$ 塊，每塊的訊號能量只剩 $1/m^2$，式 [[eq:decomp]] 的 $\sigma_u^2$ 與 $\sigma_w^2$ 都變成 $m^2$ 倍（後者的分子裡，頻率點數也只剩 $1/m^2$）。Li 等人的資料中，小於約 $2000\times2000$ 像素的區域就無法穩定對齊 [@li2013]。解法是加上空間模型，讓鄰近的區塊共用資訊。

### MotionCor2：低次多項式

MotionCor2 [@zheng2017] 用二次曲面描述拱起，用三次式描述時間：

$$
S(x,y,t)=(a_0+a_1x+a_2x^2+a_3y+a_4y^2+a_5xy)(b_1t+b_2t^2+b_3t^3).
$$

乘開後有 $6\times3=18$ 項，$x$、$y$ 方向各一組。沒有 $t^0$ 項，因為 $t=0$ 時位移為 0。實作時讓 18 項的係數各自自由，問題就變成線性的：每一塊、每個影格的量測 $(u,v,t,\widehat s)$ 給一個方程式，$5\times5$ 塊、40 個影格有 1,000 個方程式解 18 個未知數。

步驟是：先做整體校正；切塊，各自迭代對齊；用最小平方擬合多項式；最後依擬合的位移場逐像素重新取樣。擬合之後的位移在整張影像上連續，區塊交界不會出現接縫。

### 和 RELION 的實作對照

RELION 內建的位移校正採用同一套模型。下面產生一部 $640\times640$、12 個影格的影片，局部位移最大約 6 像素，同時交給自寫版和 RELION（`relion_run_motioncorr --use_own`，$4\times4$ 塊）。

{{fig relion_motion | 左：整體軌跡，RELION 記錄的是要加上去的修正量，畫圖時已反號。中：最後一個影格的局部位移。右：各種校正結果與無雜訊影像的相關。}}

{{out relion_motion}}

有三件事可以從這個例子讀出來。

- **兩邊的整體軌跡相差 {{v relion_motion.dg:.2f}} 像素，也都和我設定的整體位移不同。** 局部位移的平均不是 0，所以「整體位移」沒有唯一定義，不同程式會給出不同的折衷。[-@rubinstein2016] 比較真實影片時也看到同樣的現象。
- **只做整體校正遠遠不夠。** 5–10 Å 的相關只有 {{v relion_motion.gr:.2f}}，加上局部模型之後，RELION 是 {{v relion_motion.lr:.2f}}，自寫版是 {{v relion_motion.lm:.2f}}。逐像素的位移誤差從 {{v relion_motion.eg:.2f}} 降到 {{v relion_motion.el:.2f}} 像素。
- **右圖兩條橘線的差距，來自局部位移估得多準。** 依 RELION 輸出的係數重算逐像素位移，誤差是 {{v relion_motion.er:.2f}} 像素（每個方向約 1 Å），自寫版是 {{v relion_motion.el:.2f}}；代入式 [[eq:bmotion]]，7 Å 的訊號會少掉約三成，和圖上相符。我也試過把自寫版的三次樣條內插換成 RELION 用的雙線性內插，5–10 Å 的相關仍是 {{v relion_motion.lin:.2f}}，所以差距不是內插造成的。這部影片很小，每塊只有 $160\times160$ 像素，真實影片的區塊大得多，這個比較不能推論到實際資料。

RELION 另外有兩道檢查：相鄰像素的擬合位移不能差太多；多項式與各塊量測的均方根差達到 10 像素，就放棄局部校正，退回整體平移。錯的局部模型比沒有模型更糟，所以這種保護是必要的。

{{run relion_motion | 局部位移的模擬、18 項多項式與 RELION}}

### polishing：高斯過程先驗

三維重建完成之後，每顆粒子的角度與離焦都知道了，可以拿投影 $P_{R_p}V$ 當參考。參考沒有雜訊，式 [[eq:decomp]] 的 $w$ 項就不見了。這一步叫 particle polishing[@scheres2014polish]。即使如此，單顆粒子單一影格的峰值仍然很不可靠，還是需要鄰近粒子的資訊。

RELION 的 Bayesian polishing [@zivanov2019] 不用固定的多項式，改用高斯過程（Gaussian process，GP）描述「附近的粒子速度相近」。令 $v_{p,f}=s_{p,f+1}-s_{p,f}$ 是粒子 $p$ 在第 $f$ 個影格的速度，先驗是

$$
\Cov(v_{p,f},v_{q,f})=\sigma_V^2\exp(-\lvert r_p-r_q\rvert/\sigma_D)=(\Sigma_V)_{pq},\qquad
v_{p,f+1}-v_{p,f}\sim N(0,\sigma_A^2) .
$$ (eq:gp)

三個參數各有意義：$\sigma_V$ 是速度大小，$\sigma_D$ 是相關的距離，$\sigma_A$ 是加速度大小。

::: proof 從後驗機率到最佳化問題
白化後的雜訊變異數是 1，$X_{p,f}$ 是第 $f$ 個影格的粒子影像，$V_{p,f}$ 是參考投影（已含 CTF 與劑量衰減）。概似是

$$
-2\log P_{\rm obs}=\sum_{p,f}\big\|X_{p,f}-V_{p,f}(\cdot-s_{p,f})\big\|^2
=-2\sum_{p,f}\mathrm{CC}_{p,f}(s_{p,f})+\text{常數},
$$

因為平移不改變 $\|V_{p,f}\|^2$。對 $\Sigma_V$ 做特徵分解 $\Sigma_V=W\Lambda W\T$，令 $b_i=\lambda_i^{1/2}w_i$，把每個影格的速度寫成

$$
v_f=\sum_ic_{i,f}\,b_i=Bc_f,\qquad B=W\Lambda^{1/2}.
$$

代入高斯先驗的指數，

$$
v_f\T\Sigma_V^{-1}v_f=c_f\T\Lambda^{1/2}W\T W\Lambda^{-1}W\T W\Lambda^{1/2}c_f=\|c_f\|^2 .
$$

時間平滑項用 $b_i$ 互相正交、長度平方為 $\lambda_i$：

$$
\sum_p\lvert v_{p,f}-v_{p,f-1}\rvert^2=\|B(c_f-c_{f-1})\|^2=\sum_i\lambda_i\lvert c_{i,f}-c_{i,f-1}\rvert^2 .
$$

合起來，要最小化

$$
E(c,s_0)=\sum_{f,i}\lvert c_{i,f}\rvert^2+\frac1{\sigma_A^2}\sum_{f,i}\lambda_i\lvert c_{i,f}-c_{i,f-1}\rvert^2-2\sum_{p,f}\mathrm{CC}_{p,f}\big(s_{p,f}(c,s_0)\big).
$$

起點 $s_{p,0}$ 沒有先驗。$\lambda_i$ 很小的基底可以丟掉，未知數就變少了。原作者用 L-BFGS 求解。
:::

關鍵在最後一項：保留整張互相關圖，不先取峰值。單一影格的互相關常有好幾個差不多高的峰，先取峰值就把其他可能性丟掉了；把所有粒子的互相關和先驗一起最大化，錯的峰會被鄰居否決。

若把互相關在真值附近近似成拋物線，$E$ 變成二次式，解是一個線性系統。下面用這個簡化版比較四種估計。

{{fig local | 40 顆粒子、16 個影格。左、中：軌跡放大 45 倍。右：不同量測誤差下的軌跡誤差，8 次重複的平均。}}

真實軌跡由二次曲面加上一個平滑的隨機成分產生，隨機成分的相關函數和式 [[eq:gp]] 不同，兩種空間模型都不是完全正確。量測誤差 1–2 Å 時，多項式與高斯過程差不多（2 Å 時分別是 {{v local.pol20:.2f}} 與 {{v local.gp20:.2f}} Å）。量測很準的時候，多項式的誤差停在 {{v local.pol5:.2f}} Å，因為只有 18 個係數的多項式無法充分描述隨機成分；量測很差的時候（8 Å），多項式 {{v local.pol80:.2f}} Å、高斯過程 {{v local.gp80:.2f}} Å，先驗把沒有資訊的部分收縮回去。各粒子獨立估計在量測誤差 1 Å 以上時都是最差的，只有量測很準（0.5 Å）時才勝過整體平移。

{{run local | 高斯過程先驗下的軌跡估計}}

::: info 先驗參數從哪裡來
$\sigma_V,\sigma_D,\sigma_A$ 不能用同一批頻率的相關來選，否則先驗越鬆，相關越高。原論文把頻率切成兩段：低頻用來對齊，高頻用來評分，而且評分時的參考取自另一半的資料 [@zivanov2019]。這是[[resolution]]會再談的交叉驗證。
:::

## 劑量加權 {#dose}

電子同時帶來訊號和破壞。輻射損傷先毀掉精細的結構：曝光越久，高頻訊號越弱，低頻還在。

設訊號振幅隨累積劑量 $N$（e/Å²）指數衰減，

$$
q(k,N)=\exp\Big(-\frac{N}{2N_e(k)}\Big) .
$$ (eq:decay)

$N_e(k)$ 是臨界劑量（critical exposure），定義是**強度**（振幅平方）降到 $1/e$ 的劑量，所以振幅的指數多一個 2。Grant 與 Grigorieff [@grant2015] 用輪狀病毒的重建逐殼層量測 SNR 隨劑量的下降，擬合得到 300 kV 的曲線

$$
N_e(k)=0.245\,\lvert k\rvert^{-1.665}+2.81,
$$ (eq:ne)

$\lvert k\rvert$ 的單位是 1/Å。3 Å 時 $N_e={{v dose.ne3:.1f}}$，10 Å 時是 {{v dose.ne10:.1f}}，20 Å 時是 {{v dose.ne20:.1f}} e/Å²。論文估計 200 kV 的臨界劑量約低 25%。

### 最佳權重

第 $i$ 個影格在頻率 $k$ 的觀測是 $F_i=q_iX+n_i$，$q_i=q(k,N_i)$，每個影格劑量相同，所以 $\Var n_i=\sigma^2$ 都一樣。要選權重 $a_i$ 使 $\sum_ia_iF_i$ 的 SNR 最大。

::: proof 最佳權重正比於剩下的訊號振幅
加權總和的訊號是 $X\sum_ia_iq_i$，雜訊變異數是 $\sigma^2\sum_ia_i^2$，

$$
\mathrm{SNR}(a)=\frac{\lvert X\rvert^2}{\sigma^2}\cdot\frac{(\sum_ia_iq_i)^2}{\sum_ia_i^2} .
$$

由 Cauchy–Schwarz 不等式，$(\sum_ia_iq_i)^2\le\sum_ia_i^2\,\sum_iq_i^2$，等號在 $a_i\propto q_i$ 成立，所以

$$
\mathrm{SNR}(a)\le\frac{\lvert X\rvert^2}{\sigma^2}\sum_iq_i^2 .
$$

只差一個常數倍的權重都有同樣的 SNR。選 $a_i=q_i/\sqrt{\sum_jq_j^2}$，總和的雜訊變異數仍是 $\sigma^2$，也就是加權之後雜訊的功率譜不變。
:::

$$
\widehat F(k)=\frac{\sum_iq(k,N_i)\,F_i(k)}{\sqrt{\sum_iq(k,N_i)^2}} .
$$ (eq:dw)

這是[[likelihood]]的匹配濾波，只是「模板」換成訊號隨時間的衰減曲線。分母選平方根有實際的好處：後面的 CTF 擬合與重建常假設雜訊是白的，式 [[eq:dw]] 不會破壞這個假設。RELION 的原始碼用的正是這一組常數與這個分母。

### 沒有影片時，該曝光多久

如果只能存一張總和，每個頻率有自己的最佳總劑量。

::: proof 最佳劑量是臨界劑量的 2.51 倍
連續曝光到 $N$，不加權相加的訊號是 $\int_0^Ne^{-n/2N_e}dn=2N_e(1-e^{-N/2N_e})$，雜訊變異數正比於 $N$，

$$
\mathrm{SNR}(N)\propto\frac{4N_e^2(1-e^{-u})^2}{N},\qquad u=\frac N{2N_e} .
$$

對 $u$ 最大化 $(1-e^{-u})^2/u$，令導數為 0：

$$
2ue^{-u}=1-e^{-u} .
$$

數值解 $u=1.256$，所以 $N^*=2uN_e={{v dose.opt:.2f}}\,N_e$。代回去，SNR 是 $0.814N_e$。

加權相加時，$\int_0^Ne^{-n/N_e}dn=N_e(1-e^{-N/N_e})$，永遠遞增，上限是 $N_e$。
:::

這和文獻常引用的「約 2.5 倍」一致 [@grant2015]。從推導還能看出兩件事。加權之後，多曝光永遠不會變差，只是高頻不再進步；不加權的最佳劑量在每個頻率都最多只能拿到上限的 81%。

{{fig dose | 總劑量 60 e/Å²、40 個影格。左：不加權時各解析度的最佳劑量（圓點）。中：影格權重。右：和最佳加權相比，兩種簡單做法保留的 SNR。}}

3 Å 的 SNR，全部直接相加只剩最佳值的 {{v dose.all3:.0%}}；只用前 15 e/Å² 是 {{v dose.first3:.0%}}，但 20 Å 的 SNR 就掉到 {{v dose.first20:.0%}}。低頻決定粒子挑不挑得到、對不對得準，高頻決定最後的細節，加權讓兩者都不必犧牲。

{{run dose | 臨界劑量、最佳權重與模擬核對}}

::: detail 資料驅動的權重
式 [[eq:ne]] 來自一種樣品。RELION 的 polishing 改從資料估計：算出每個影格與參考的相關 $\mathrm{FCC}(f,\kappa)$，擬合

$$
\mathrm{FCC}(f,\kappa)\approx D_\kappa\exp(C_f+4B_f\kappa^2),\qquad
w_{\kappa,f}=\frac{\exp(C_f+4B_f\kappa^2)}{\sum_{f'}\exp(C_{f'}+4B_{f'}\kappa^2)} .
$$

$D_\kappa$ 是參考本身在各頻率的強度，和影格無關；$C_f$、$B_f$ 是第 $f$ 個影格的整體強度與高頻衰減（這個寫法裡 $B_f$ 為負）[@zivanov2019]。它同時包含了輻射損傷和沒校正乾淨的移動，前幾個影格因為移動劇烈，權重常常反而比較低。
:::

## CTF 參數：從功率譜讀出離焦 {#ctf-model}

位移校正後的總和 $y$ 仍然乘著 CTF。要校正它，得先知道離焦。離焦不能從顯微鏡的設定值直接讀出來，必須從每張影像估計。

[[image_formation]]推導過 CTF，這裡寫成

$$
H(k)=-\sin\chi(k),\qquad
\chi(k)=\pi\lambda\,\Delta f(\theta)\lvert k\rvert^2-\frac\pi2C_s\lambda^3\lvert k\rvert^4+\arcsin w,
$$ (eq:chi)

$\lambda$ 是電子波長，$C_s$ 是球差，$w$ 是振幅對比，欠焦為正。$\lambda$、$C_s$、$w$ 視為已知，未知的是離焦 $\Delta f$ 和它隨方向 $\theta$ 的變化。

樣品與雜訊都當成平穩隨機場，影像的功率譜是

$$
P(k)=S(k)\,H(k)^2+N(k).
$$ (eq:psd)

$S$ 是樣品的功率譜（含包絡），$N$ 是背景。一個方程式裡有兩個未知函數，單看一個頻率是解不出來的。能解，是因為 $S$ 與 $N$ 隨頻率緩慢變化，$H^2$ 快速振盪。這是本節所有演算法共用的假設。

### 先把功率譜估準

單張影像的週期圖 $\lvert Y(k)\rvert^2$ 是很差的估計：對高斯隨機場，它服從平均為 $P(k)$ 的指數分布，標準差等於平均值，影像再大也不會變小。Welch 的做法是把影像切成 $M$ 個小塊，各算週期圖再平均，相對標準差降到約 $1/\sqrt M$。

小塊切得越小，$M$ 越大，但頻率解析度也越差。$H^2$ 在頻率 $k$ 附近的振盪週期由相位決定：

$$
\frac{d(2\chi)}{d\lvert k\rvert}\approx4\pi\lambda\Delta f\lvert k\rvert
\quad\Rightarrow\quad
\text{週期}\approx\frac{1}{2\lambda\Delta f\lvert k\rvert} .
$$

邊長 $\ell$ 的小塊，頻率間隔是 $1/\ell$，一個週期至少要兩個取樣點，所以

$$
\ell\ge4\lambda\,\Delta f\,\lvert k\rvert .
$$

300 kV、離焦 2 µm、要擬合到 4 Å，$\lambda\Delta f\lvert k\rvert=98$ Å，小塊邊長至少 394 Å。離焦越大、想看的頻率越高，小塊就要越大。CTFFIND4 的預設是 $512\times512$ [@rohou2015]。

### 像散的參數化

物鏡在兩個垂直方向的聚焦能力略有不同，叫像散（astigmatism）。離焦隨方位角變化：

$$
\Delta f(\theta)=\Delta f_u\cos^2(\theta-\alpha)+\Delta f_v\sin^2(\theta-\alpha)
=\frac{\Delta f_u+\Delta f_v}2+\frac{\Delta f_u-\Delta f_v}2\cos2(\theta-\alpha).
$$ (eq:astig)

Thon 環因此變成近似橢圓。這組參數有兩個不可識別的地方：$(\Delta f_u,\Delta f_v,\alpha)$ 與 $(\Delta f_v,\Delta f_u,\alpha+90°)$ 是同一個模型，所以比較不同軟體的角度之前要先統一順序；$\Delta f_u=\Delta f_v$ 時，$\alpha$ 沒有意義。

::: detail 換一組座標，角度的麻煩就消失了
令 $m=(\Delta f_u+\Delta f_v)/2$、$\delta=(\Delta f_u-\Delta f_v)/2$，把 $\cos2(\theta-\alpha)$ 展開：

$$
\Delta f(\theta)=m+e_1\cos2\theta+e_2\sin2\theta,\qquad e_1=\delta\cos2\alpha,\quad e_2=\delta\sin2\alpha .
$$

$\Delta f(\theta)$ 對 $(m,e_1,e_2)$ 是線性的，沒有對稱解，$\delta=0$ 也只是普通的一點。誤差傳播給出角度的不確定性

$$
\Var(\widehat\alpha)\approx\frac{\Var(\widehat e)}{4\delta^2},
$$

$\Var(\widehat e)$ 是 $e_1,e_2$ 共同的變異數。像散只有幾十 Å 的時候，角度估計幾乎是亂數，這很正常，此時角度對 CTF 也沒有影響。
:::

## 擬合離焦 {#ctf-fit}

### 目標函數

扣掉背景之後，拿剩下的振幅譜 $A(k)$ 和理論曲線 $\lvert H(k)\rvert$ 比。CTFFIND [@mindell2003; @rohou2015] 與 Gctf [@zhang2016gctf] 都用正規化互相關。這相當於把尺度當成未知數，一起做最小平方估計。

::: proof 正規化互相關來自最小平方
設 $A(k)\approx a\,c(k)+b$，$c(k)=\lvert H(k;\theta)\rvert$，$a\ge0$ 與 $b$ 是未知的尺度與常數背景。對 $b$ 最小化等於把兩邊都減去平均，記為 $\widetilde A,\widetilde c$。再對 $a$ 最小化，

$$
\widehat a=\frac{\langle\widetilde A,\widetilde c\rangle}{\|\widetilde c\|^2},\qquad
\min_{a,b}\|A-ac-b\|^2=\|\widetilde A\|^2-\frac{\langle\widetilde A,\widetilde c\rangle^2}{\|\widetilde c\|^2}
=\|\widetilde A\|^2(1-\rho^2),
$$

$$
\rho(\theta)=\frac{\langle\widetilde A,\widetilde c\rangle}{\|\widetilde A\|\,\|\widetilde c\|} .
$$

$\|\widetilde A\|$ 和 CTF 參數無關，所以在 $\rho>0$ 的範圍內，最小平方解就是 $\rho$ 最大的 $\theta$。
:::

最小平方把每個頻率的誤差當成一樣大，實際上週期圖的標準差正比於 $P(k)$，低頻的誤差大得多。取平方根或對數都是在補救這件事：$\Var(\log\widehat P)\approx1/M$，和 $P$ 無關。Gctf 用的就是對數振幅譜。

### 三步驟

1. **扣背景。** 把振幅譜和一個方形平均窗做卷積，得到平滑的背景再減掉。窗要大於 Thon 環的間距，小於背景變化的尺度。
2. **粗搜。** 目標函數對離焦有很多局部極大值，因為離焦差一點，高頻的環就會錯開一格又對上。先假設沒有像散，把振幅譜沿圓周平均，在 0.5–5 µm 的範圍逐點掃。
3. **細調。** 從粗搜的最大值出發，對 $(\Delta f_u,\Delta f_v,\alpha)$ 做局部最佳化。$\alpha$ 從幾個不同角度起步，避免卡住。

Gctf 稱第 2、3 步為「一維搜尋加二維細調」。CTFFIND4 的順序不同：先把振幅譜和自己的鏡像做旋轉對齊，直接得到 $\alpha$，再對兩個離焦做二維窮舉，最後用共軛梯度細調三個參數。它另外可以加上像散的懲罰項，在訊號弱時避免擬合出誇張的像散。

{{fig ctffit | $1024\times1024$ 影像，像素 1.5 Å。左：扣背景的振幅譜與擬合結果。中：一維粗搜，虛線是真實的平均離焦。右：沿兩個主軸的振幅譜，像散讓條紋錯開。}}

{{out ctffit}}

同一張影像也交給 ASPIRE 的 `estimate_ctf`。它用多重錐形窗（multitaper）估功率譜、用線性規劃扣背景。兩者的平均離焦與真值相差 {{v ctffit.err:.0f}} 與 {{v ctffit.aerr:.0f}} Å。像散則有落差：真值是 1,400 Å，自寫版得到 {{v ctffit.ast:.0f}} Å，ASPIRE 得到 {{v ctffit.aast:.0f}} Å，在這張小影像上偏低。平均離焦由所有方向共同決定，像散只由方向之間的差異決定，資訊少得多，也更受演算法細節影響。

ASPIRE 的角度是從陣列的另一軸量起，表中已換算。跨軟體搬參數時，角度慣例是最常見的錯誤來源，詳見[[conventions]]。CTFFIND4 與 Gctf 沒有在這裡執行，它們的描述來自論文。

{{run ctffit | 週期圖、粗搜、二維擬合與 ASPIRE}}

## 離焦有多準 {#ctf-info}

用概似的角度重新看一次，就能算出離焦最好能估到多準。

::: proof 離焦的 Fisher 資訊
在頻率 $k$ 上，$I_k$ 是 $\nu_k$ 個獨立且服從指數分布的週期圖估計值的平均，期望值 $P_k(\Delta f)$。負對數概似（Whittle 概似 [@whittle1953]）是

$$
-\ell(\Delta f)=\sum_k\nu_k\Big\{\log P_k+\frac{I_k}{P_k}\Big\}.
$$

微分一次，記 $\dot P_k=\partial P_k/\partial\Delta f$：

$$
\ell'=\sum_k\nu_k\,\frac{\dot P_k}{P_k}\Big(\frac{I_k}{P_k}-1\Big).
$$

$\E I_k=P_k$，所以平均為 0。$\Var(I_k/P_k)=1/\nu_k$，各頻率獨立，

$$
\mathcal I(\Delta f)=\Var(\ell')=\sum_k\nu_k\Big(\frac{\dot P_k}{P_k}\Big)^2 .
$$

由式 [[eq:psd]]，$P=S\sin^2\chi+N$，$\partial\chi/\partial\Delta f=\pi\lambda\lvert k\rvert^2$，

$$
\dot P_k=S_k\sin(2\chi_k)\,\pi\lambda\lvert k\rvert^2 .
$$
:::

$$
\mathcal I(\Delta f)=\sum_k\nu_k\left(\frac{S_k\sin(2\chi_k)\,\pi\lambda\lvert k\rvert^2}{S_k\sin^2\chi_k+N_k}\right)^2,\qquad
\Var(\widehat{\Delta f})\ge\frac1{\mathcal I(\Delta f)} .
$$ (eq:fisher)

這條式子說明了幾件事。資訊正比於 $\lvert k\rvert^4$，圓周上的頻率點數又正比於 $\lvert k\rvert$，所以**看得到的最高頻環最有價值**，直到包絡把 $S_k$ 壓到雜訊以下。$\sin2\chi=0$ 的地方（$H^2$ 的極大與零點）沒有資訊，資訊集中在環的斜坡上。背景比訊號強時，資訊正比於 $(S/N)^2$，訊號減半，標準差加倍。

{{fig defocus_info | 左：離焦誤差與下限，每點 3,000 次模擬。中：式 [[eq:fisher]] 各頻率的貢獻。右：離焦誤差對應的訊號衰減。}}

訊號只有背景的 0.1 倍時，下限是 {{v defocus_info.crb:.0f}} Å，最大概似達到 {{v defocus_info.ml:.0f}} Å，用常見的相關係數法估計離焦，誤差是 {{v defocus_info.cc:.0f}} Å。相關係數沒有依雜訊加權，誤差大約多四成，但它不需要知道 $S$ 與 $N$，這是實用上的優勢。訊號再弱，兩種方法都突然變差，遠離下限：搜尋跳到了錯的環。Cramér–Rao 下限只描述真值附近的行為，看不到這種失敗。

{{run defocus_info | Whittle 概似、Fisher 資訊與模擬}}

### 多大的誤差可以接受

離焦差 $\delta$，相位差 $\pi\lambda\delta\lvert k\rvert^2$。相位差到 90° 時，CTF 的正負號已經有一半機會判錯，Gctf 以此為界 [@zhang2016gctf]：

$$
\lvert\delta\rvert\le\frac{d^2}{2\lambda},\qquad d=1/\lvert k\rvert .
$$

300 kV 時，4 Å 可以容許 {{v defocus_info.t4:.0f}} nm，3 Å 是 {{v defocus_info.t3:.0f}} nm，2 Å 只剩 {{v defocus_info.t2:.0f}} nm。90° 只是「不至於幫倒忙」的界線。若每顆粒子的離焦誤差服從 $N(0,\sigma_z^2)$，平均後的訊號會乘上

$$
\E\cos(\pi\lambda\delta\lvert k\rvert^2)=\exp\Big(-\tfrac12\pi^2\lambda^2\sigma_z^2\lvert k\rvert^4\Big),
$$ (eq:dfenv)

指數是 $\lvert k\rvert^4$，比 B-factor 更陡。$\sigma_z=250$ Å 時，3 Å 的訊號只剩 {{v defocus_info.e3:.0%}}。

### 擬合到幾 Å

CTFFIND4 逐頻率計算振幅譜與擬合曲線的局部相關，把相關仍高於 0.75 的最高頻率當成擬合解析度 [@rohou2015]。作者說明這個門檻是經驗值。它是單張影像品質最有用的指標之一，因為漂移、厚冰、離焦估錯都會讓它變差。它描述的是 Thon 環看得多遠，不等於粒子能重建到多細；懸空的薄冰本來就沒有很強的 Thon 環，好影像也可能得到普通的數字。

### 逐粒子的離焦

冰層有厚度，也可能傾斜，同一張影像的粒子高度會差幾百 Å。用功率譜替單顆粒子估離焦很困難：式 [[eq:fisher]] 的 $\nu_k$ 正比於面積。同樣的訊號強度下，邊長約 190 Å 的區域，標準差是邊長 3,840 Å 影像的 {{v defocus_info.ratio:.0f}} 倍（約 {{v defocus_info.part:.0f}} Å 對 {{v defocus_info.whole:.0f}} Å）。

有兩種補救。第一種是借鄰居的資訊：Gctf 把附近粒子的振幅譜依距離加權平均，Warp [@tegunov2019] 用隨位置平滑變化的離焦模型。第二種等有了三維參考再做。

::: proof 有參考時，資訊從 SNR 的平方變成一次方
已知參考 $X_k$（角度與位移也已知），觀測是 $Y_k=H_k(\Delta f)X_k+n_k$，每個頻率的雜訊功率是 $N_k$。這是平均值含參數的常態模型，每個獨立的複數係數貢獻

$$
\mathcal I_{\rm ref}=\sum_k\frac{2\lvert X_k\rvert^2}{N_k}\Big(\frac{\partial H_k}{\partial\Delta f}\Big)^2
=\sum_k\frac{2\lvert X_k\rvert^2}{N_k}\cos^2\!\chi_k\,(\pi\lambda\lvert k\rvert^2)^2 .
$$

式 [[eq:fisher]] 在 $S_k\ll N_k$ 時則是

$$
\mathcal I_{\rm PSD}\approx\sum_k\nu_k\frac{S_k^2}{N_k^2}\sin^2(2\chi_k)(\pi\lambda\lvert k\rvert^2)^2 .
$$

把 $\lvert X_k\rvert^2$ 換成它的期望值 $S_k$，兩者差一個 $S_k/N_k$ 的量級。單顆粒子的 $S_k/N_k$ 在高頻遠小於 1，所以有沒有參考差別很大。
:::

這就是 RELION 等軟體把逐粒子離焦放在精修之後的原因 [@zivanov2018]。同一個框架可以再估像散、彗差（coma）等更高階的像差 [@zivanov2020]，見[[refinement]]。

## 擷取與正規化 {#extract}

### 方框要多大

CTF 不只改變振幅，也把訊號搬了位置。離焦的影像裡，粒子的高頻訊號有一大部分落在粒子輪廓之外。方框裁得太緊，這些訊號就永遠丟了。

::: proof 頻率 $k$ 的訊號被搬了多遠
把正弦拆成兩個複指數，$-\sin\chi=\frac i2(e^{i\chi}-e^{-i\chi})$，影像是兩個部分的和，各自是 $x$ 通過純相位濾波。看其中一個，頻率 $k_0$ 附近的一小包訊號：

$$
z(r)=\int_{k\approx k_0}X(k)\,e^{i\chi(k)}\,e^{2\pi ik\cdot r}\,dk .
$$

在 $k_0$ 附近把相位展開到一階，$\chi(k)\approx\chi(k_0)+\nabla\chi(k_0)\cdot(k-k_0)$，

$$
z(r)\approx e^{i\varphi_0}\int_{k\approx k_0}X(k)\,e^{2\pi ik\cdot\left(r+\nabla\chi(k_0)/2\pi\right)}\,dk
=e^{i\varphi_0}\,x_{k_0}\Big(r+\frac{\nabla\chi(k_0)}{2\pi}\Big),
$$

$x_{k_0}$ 是 $x$ 在 $k_0$ 附近的帶通成分。所以這一包訊號整個平移了 $-\nabla\chi/2\pi$，另一個複指數則往反方向平移。由式 [[eq:chi]]，

$$
\Big\lvert\frac{\nabla\chi}{2\pi}\Big\rvert=\Big\lvert\lambda\,\Delta f\,\lvert k\rvert-C_s\lambda^3\lvert k\rvert^3\Big\rvert .
$$
:::

$$
R(k)=\big\lvert\lambda\,\Delta f\,\lvert k\rvert-C_s\lambda^3\lvert k\rvert^3\big\rvert\approx\lambda\,\Delta f\,\lvert k\rvert .
$$ (eq:delocal)

這個距離和粒子大小無關。300 kV、離焦 2 µm，6 Å 的訊號搬了 {{v delocal.d6:.0f}} Å，4 Å 搬了 {{v delocal.d4:.0f}} Å。粒子直徑為 $D$ 時，邊緣的訊號也要留在方框內，方框邊長需要

$$
L_{\rm box}\ge D+2\lambda\,\Delta f\,\lvert k\rvert_{\max} .
$$ (eq:box)

直徑 100 Å 的粒子要做到 4 Å，方框至少 {{v delocal.box4:.0f}} Å，將近直徑的三倍。

從取樣的角度也能看到同一個 $2R(k)$。方框邊長 $L_{\rm box}$ 時，頻率的取樣間隔是 $1/L_{\rm box}$，CTF 的相位在相鄰兩點之間改變 $2\pi R(k)/L_{\rm box}$。要能分辨 CTF 的正負號，這個變化必須小於 $\pi$，即 $L_{\rm box}>2R(k)$。這是必要條件，還沒有計入粒子本身的大小；加上直徑 $D$ 就是式 [[eq:box]]。方框太小，CTF 在 Fourier 空間就取樣不足。

{{fig delocal | 直徑 100 Å（白色虛線）的粒子，離焦 2 µm。左、中：兩個頻帶的訊號落在哪裡，藍圈是式 [[eq:delocal]] 的預測。右：裁切後翻相位，收回的訊號比例；虛線是式 [[eq:box]] 給的頻率上限。}}

預測的頻率上限正好是曲線開始下降的地方。方框是直徑的 1.2 倍時，4 Å 的訊號只收回 {{v delocal.k80:.0%}}；1.9 倍時是 {{v delocal.k128:.0%}}；2.9 倍時幾乎全收回來。

{{run delocal | 訊號搬移與方框大小}}

相位翻轉（phase flipping）是把每個頻率乘上 $\operatorname{sign}H(k)$，讓所有頻率的正負號一致，同時不改變雜訊的功率譜。若一定要用小方框，可以先對整張顯微照片（或較大的方框）翻相位，讓訊號回到粒子上，再裁切。代價是每張影像只能用一組離焦，後面若要修正逐粒子的離焦就得重做。[-@downing2008] 用模擬指出，搬離粒子範圍的訊號，用翻相位或乘 CTF 只能收回大約一半，另一半會形成離焦加倍的「孿生影像」。

### 背景平均與變異

每張顯微照片的冰厚、劑量不同，同一張影像的不同位置也不同。粒子影像的數值因此有任意的平移與縮放：$y_{\rm raw}=a\,y+b$。模型假設所有影像有同樣的雜訊變異數，所以擷取後要先用背景像素把 $a$、$b$ 估出來。

::: proof 正規化帶來多少誤差
取粒子外圍的像素集合 $\mathcal B$，共 $m$ 個，那裡只有雜訊：$y_{\rm raw}=b+a\varepsilon$，$\varepsilon\sim N(0,1)$ 且獨立。估計

$$
\widehat b=\frac1m\sum_{p\in\mathcal B}y_{{\rm raw},p},\qquad
\widehat a^2=\frac1{m-1}\sum_{p\in\mathcal B}(y_{{\rm raw},p}-\widehat b)^2 ,
$$

則 $\operatorname{sd}(\widehat b)/a=1/\sqrt m$。$(m-1)\widehat a^2/a^2$ 服從自由度 $m-1$ 的卡方分布，用 delta method，

$$
\frac{\operatorname{sd}(\widehat a)}{a}\approx\frac1{\sqrt{2m}} .
$$

$64\times64$ 的方框、背景半徑 24，$m\approx2{,}290$，兩者約是 2% 與 1.5%，可以忽略。

若背景圈取得太小，粒子的訊號混進 $\mathcal B$，$\E\widehat a^2=a^2+\text{混入的訊號變異}$。這是偏差，不會因為像素多而消失，而且隨角度改變：細長的投影比圓的投影受影響更大。
:::

背景常有緩慢的明暗梯度，所以軟體會用 $\mathcal B$ 內的像素擬合一個斜面 $b_0+b_1p_x+b_2p_y$ 再扣掉。下圖的顯微照片，亮度與對比都隨位置改變。

{{fig relion_extract | 上：直接裁出的粒子，四張用相同的灰階。下：`relion_preprocess` 正規化之後。}}

{{out relion_extract}}

自寫的斜面擬合與 RELION 的結果逐像素相同到小數第四位。

{{run relion_extract | RELION 擷取與自寫的正規化}}

## 挑掉壞影像 {#select}

有些影像留下來只會拖累結果。常用的篩選量都是前面幾節的副產品：

| 篩選量 | 反映什麼 | 怎麼用 |
|---|---|---|
| CTF 擬合解析度 | 漂移、厚冰、擬合失敗 | 看整批的分布，去掉尾巴 |
| 離焦 | 超出設定範圍通常是擬合錯環 | 去掉離群值 |
| 像散 | 物鏡像散沒有調好、擬合失敗 | 去掉離群值；中等像散可以校正 |
| 總位移與前幾個影格位移 | 冰層不穩定 | 前幾個影格特別大時，考慮降低其權重 |
| 冰的繞射環（約 3.7 Å） | 結晶冰 | 強度異常的影像去掉 |
| 平均亮度 | 冰太厚、打到碳膜 | 和同一批比較 |

門檻最好看整批資料的分布決定，不要套用固定數字。篩選也是在改變資料的分布：若厚冰處粒子的偏好方向剛好和其他區域不同，刪掉它們會改變投影方向的涵蓋範圍。所以篩選之後要回頭看各方向的粒子數，見[[refinement]]。

另一個原則是能加權就不要硬刪。後面的重建會依每張影像的雜訊與 CTF 給權重，品質中等的影像自然只有較小的影響。真正該刪的是**模型不成立**的影像，例如結晶冰、錯誤的離焦、沒有粒子的碳膜。

## 誤差怎麼傳到後面 {#propagate}

每一步的殘餘誤差都變成乘在訊號上的衰減因子，而且彼此相乘：

$$
\lvert\widehat X(k)\rvert\approx\lvert X(k)\rvert\cdot
\underbrace{e^{-2\pi^2\sigma_m^2\lvert k\rvert^2}}_{\text{殘餘位移}}\cdot
\underbrace{e^{-\frac12\pi^2\lambda^2\sigma_z^2\lvert k\rvert^4}}_{\text{離焦誤差}}\cdot
\underbrace{e^{-B_0\lvert k\rvert^2/4}}_{\text{其他}} .
$$ (eq:budget)

雜訊沒有跟著減少，所以訊號振幅剩下比例 $\rho$，要回到原來的 SNR 就需要 $1/\rho^2$ 倍的粒子。

{{out budget}}

幾個數字值得記住。位移誤差 0.6 Å 時，3 Å 訊號剩 {{v budget.m63:.2f}}，需要 {{v budget.n63:.1f}} 倍的粒子；在 6 Å 幾乎沒有感覺。離焦誤差 250 Å 在 6 Å 還剩 {{v budget.d26:.2f}}，到 3 Å 只剩 {{v budget.d23:.2f}}，等於要 {{v budget.nd23:.0f}} 倍的粒子。前處理的誤差在低解析度完全看不出來，等到做高解析度時才成為瓶頸，因此流程才會繞回來，在有了三維參考之後重估位移與離焦。

{{run budget | 誤差換算成粒子數}}

還有一種誤差不是衰減。整批資料共同的錯誤，例如像素大小、$C_s$、手性或角度慣例設錯，會讓所有影像一起偏，粒子再多也不會改善，分半驗證也看不出來（見[[resolution]]）。這些值要從儀器紀錄確認，不能指望演算法發現。

## 流程與軟體 {#software}

{{flow preproc | 前處理的一次完整流程。校正後的影格加總兩次：直接相加的給 CTF，劑量加權的給挑粒子與重建。}}

```pseudo
# Preprocess(影片, 增益參考, 每個影格劑量)
for each 影片
  影格 ← 影格 / 增益；修補壞點
  整體位移 ← AlignMovie(影格, B-factor)
  局部位移 ← 切塊各自對齊，擬合平滑的位移場      // 擬合不好就退回整體位移
  總和1 ← 校正後直接相加                          // 給 CTF 擬合用
  總和2 ← 校正後依劑量加權相加                    // 給挑粒子與重建用
  離焦、像散 ← 擬合總和1 的功率譜
  記錄擬合解析度、總位移
依整批分布刪除離群的影像
挑粒子，得到座標                                  // 下一章
依最大離焦與目標解析度決定方框；擷取並正規化
// 有三維參考之後：重估逐粒子的位移、劑量權重與離焦
```

輸出兩種總和是常見的做法。劑量權重是照蛋白質訊號的衰減設計的，會壓低後面影格的高頻。擬合離焦要看的是整張照片的 Thon 環，加權之後環會變弱，所以 CTF 用未加權的總和擬合。

| 軟體 | 位移校正 | CTF 估計 | 特點 |
|---|---|---|---|
| MotionCor2 [@zheng2017] | 整體＋分塊，18 項多項式 | 無 | GPU，多數流程都支援 |
| Unblur／CTFFIND4 [@grant2015; @rohou2015] | 對總和迭代、樣條平滑 | 二維互相關，輸出擬合解析度 | 劑量加權曲線的出處 |
| Gctf [@zhang2016gctf] | 無 | 一維搜尋加二維細調、局部離焦 | GPU |
| Warp [@tegunov2019] | 位移與離焦都用平滑的時空模型 | 同左 | 收資料時即時處理 |
| RELION [@zivanov2018; @zivanov2019] | 內建 MotionCor2 式演算法；Bayesian polishing | 呼叫外部程式；內建逐粒子修正 | 兩階段都有 |
| ASPIRE | 無 | 多重錐形窗加線性規劃 | Python，適合拆開來讀 |

MotionCor2 論文用 20S 蛋白酶體比較過前後段校正的關係：Unblur 加劑量加權得到 2.69 Å，再做 polishing 是 2.57 Å；MotionCor2 加劑量加權直接得到 2.50 Å [@zheng2017]。前段的空間模型做得好，後段能再進步的空間就變小。CTF 估計方面，CTF Challenge [@marabini2015] 讓多個程式處理同一批影像並公開比較，CTER [@penczek2014] 則用重抽樣替每張影像的離焦與像散附上誤差估計，和[[#ctf-info]]的想法相同。

::: key 這一章的重點
- 整條軌跡一起平移多少無法識別，只有影格之間的相對位移有意義。兩兩最小平方能平均掉「雜訊對雜訊」的誤差，但消不掉每個影格自己的誤差。
- 對其餘影格的總和迭代對齊，就是把未知影像消去之後的最大概似。
- 局部位移需要空間模型。多項式用固定的形狀，高斯過程用相關函數，兩者都讓鄰近區域共用資訊。
- 劑量加權的最佳權重等於剩下的訊號振幅。加權之後，多曝光不會傷害任何頻率。
- 離焦能估準，靠的是高頻的 Thon 環。90° 相位準則在 3 Å 只容許 {{v defocus_info.t3:.0f}} nm。
- 離焦把高頻訊號搬到粒子外面，距離是 $\lambda\Delta f\lvert k\rvert$，方框大小由它決定。
:::

[[particle_picking]]接著處理流程中的下一個估計問題：粒子在哪裡。
