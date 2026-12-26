---
title: γ-SUP：不必先給類別數的穩健分群
short: γ-SUP 分群
subtitle: 粒子影像的類別又多又小，還混著沒對齊的影像。γ-SUP 讓每張影像自己移向鄰居，離得太遠的影像權重直接是 0。
formula: $\mu_i\leftarrow\sum_jw_{ij}\mu_j\big/\sum_jw_{ij}$
card: 從 γ-divergence 與 q-Gaussian 推出權重，再改成自我更新的分群；附相變圖、離群影像實驗與套件對照。
---
二維分類要把投影方向相近的影像放在一起平均。這一步常用 $k$-means 或它的變形，而粒子影像偏偏不符合 $k$-means 喜歡的條件：雜訊大、類別多、各類大小懸殊，還有一些影像根本沒對齊。

[-@chen2014] 提出的 γ-SUP 處理的是**影像已經對齊之後**的分群。它做了兩個選擇：用 γ-divergence 估計每一群的中心，讓離群點失去影響力；用自我更新程序（self-updating process，SUP）求解，因此不必指定類別數，也沒有隨機的起始中心。這一頁先推導權重，再看演算法、模擬與論文的實驗。

::: win 核心優勢
不必給類別數，也不必挑起始中心；離得太遠的影像權重恰好是 0。論文刻意讓兩成影像沒對齊時，SNR 0.19 下 γ-SUP 一張都沒有分錯，給了正確類別數的 CL2D 則有四百多張正常影像跟著分錯。
:::

::: info 這一頁的 γ 不是第 8 章的 γ
[[dimension_reduction]]的 $\gamma=d/n$ 是像素數與張數的比例。這裡的 $\gamma>0$ 是 γ-divergence 的參數，控制離群點被壓低多少。兩者只是用了同一個字母。實驗室的程式把這個方法叫 rSUP。
:::

## 問題：很多小類別，加上不屬於任何類別的影像 {#problem}

設已經對齊、並降到 $d$ 維的影像係數是 $x_1,\dots,x_n\in\R^d$。常見的模型是混合分布

$$
f(x)=\sum_{k=1}^K\pi_kf(x;\mu_k,\sigma^2),
$$ (eq:mix)

用最大概似同時估計所有 $\mu_k$、$\pi_k$ 與 $\sigma^2$。這在粒子影像上有三個麻煩。

**類別數不知道。** 投影方向是連續的，要切成 50 類還是 200 類沒有標準答案。$K$ 給少了，不同方向會被迫合併；給多了，大類會被拆開。

**結果依賴起點。** $k$-means 從 $K$ 個隨機中心出發。若每類大小相同，$K$ 個起始點剛好每類落一個的機率是

$$
\frac{K!}{K^K}\approx\sqrt{2\pi K}\,e^{-K},
$$

$K=128$ 時約 $10^{-54}$。某些類別一開始就有兩個中心、某些沒有，後續的局部更新很難搬過去。多跑幾次或改用較分散的起點會改善，但類別越多越不容易。

**離群點一定要有去處。** 沒對齊的影像、冰汙染、兩顆黏在一起的粒子，都會被指派到某一類。平均影像對每張成員一視同仁，一個離群點就能把中心拉走。設某類有 $m$ 張正常影像，中心是 $\mu$，再加入一張在 $\mu+\Delta$ 的離群影像，樣本平均變成 $\mu+\Delta/(m+1)$。$\Delta$ 有多大，偏移就跟著有多大，沒有上限。

γ-SUP 對這三點的回答是：每個分量分開估計、每個資料點都當起點、離群點的權重降到 0。

## 用 γ-divergence 量兩個分布的差距 {#divergence}

最大概似等於最小化 KL 散度（Kullback–Leibler divergence）。把真實分布記為 $f$、模型記為 $g$，$-\int f\ln g$ 對 $g$ 很小的地方懲罰極重，所以少數離群點就能左右結果。γ-divergence [@fujisawa2008] 改用 $g$ 的 $\gamma$ 次方：

$$
D_\gamma(f\|g)=C_\gamma(f\|g)-C_\gamma(f\|f),\qquad
C_\gamma(f\|g)=-\frac1{\gamma(\gamma+1)}\int\frac{g^\gamma(x)}{\|g\|_{\gamma+1}^\gamma}f(x)\,dx ,
$$ (eq:gdiv)

其中 $\|g\|_{\gamma+1}=\{\int g^{\gamma+1}\}^{1/(\gamma+1)}$。

::: proof $D_\gamma$ 不小於 0，而且只看形狀不看高度
$C_\gamma(f\|f)=-\dfrac1{\gamma(\gamma+1)}\dfrac{\int f^{\gamma+1}}{\|f\|_{\gamma+1}^\gamma}=-\dfrac{\|f\|_{\gamma+1}}{\gamma(\gamma+1)}$。對 $\int g^\gamma f$ 用 Hölder 不等式，指數取 $(\gamma+1)/\gamma$ 與 $\gamma+1$，

$$
\int g^\gamma f\le\Big\{\int g^{\gamma+1}\Big\}^{\gamma/(\gamma+1)}\Big\{\int f^{\gamma+1}\Big\}^{1/(\gamma+1)}
=\|g\|_{\gamma+1}^\gamma\,\|f\|_{\gamma+1} .
$$

兩邊除以 $\|g\|_{\gamma+1}^\gamma$ 再乘上 $-1/\{\gamma(\gamma+1)\}$，

$$
C_\gamma(f\|g)\ge-\frac{\|f\|_{\gamma+1}}{\gamma(\gamma+1)}=C_\gamma(f\|f) .
$$

等號成立的條件是 $g^{\gamma+1}\propto f^{\gamma+1}$，也就是 $g=cf$。把 $g$ 換成 $cg$，分子與分母都多出 $c^\gamma$，所以 $C_\gamma(f\|cg)=C_\gamma(f\|g)$：它只比較形狀。
:::

把負號內的積分取對數不改變最小值的位置，因此最小化 $D_\gamma(f\|g)$ 等價於最小化 γ-loss

$$
L_\gamma(g)=-\frac1\gamma\ln\int g^\gamma(x)f(x)\,dx+\frac1{\gamma+1}\ln\int g^{\gamma+1}(x)\,dx .
$$ (eq:gloss)

::: detail γ 趨近 0 時回到最大概似
$g^\gamma=e^{\gamma\ln g}=1+\gamma\ln g+O(\gamma^2)$，而 $\int f=1$，所以

$$
-\frac1\gamma\ln\int g^\gamma f=-\frac1\gamma\ln\Big\{1+\gamma\int f\ln g+O(\gamma^2)\Big\}=-\int f\ln g+O(\gamma).
$$

第二項趨近 $\ln\int g=0$。剩下的 $-\int f\ln g$ 就是負對數概似的期望值。
:::

### 局部性：一次只學一個分量

式 [[eq:gloss]] 有一個 KL 散度沒有的性質。設資料來自混合分布 $f=\sum_k\pi_kf_k$，模型 $g$ 只有**一個**分量。

::: proof 只有附近的分量有貢獻
第一項的積分可以拆開：

$$
\int g^\gamma f=\sum_k\pi_k\int g^\gamma f_k .
$$

若 $g$ 靠近 $f_1$，而其他分量離得夠遠，$g^\gamma$ 在 $f_k$（$k\ne1$）的位置幾乎是 0，那些積分可以略去：

$$
\begin{aligned}
L_\gamma(g)&\approx-\frac1\gamma\ln\Big\{\pi_1\int g^\gamma f_1\Big\}+\frac1{\gamma+1}\ln\int g^{\gamma+1}\\
&=-\frac1\gamma\ln\pi_1+\Big[-\frac1\gamma\ln\int g^\gamma f_1+\frac1{\gamma+1}\ln\int g^{\gamma+1}\Big] .
\end{aligned}
$$

中括號是「資料只有 $f_1$」時的 γ-loss，$\pi_1$ 只貢獻常數。所以在 $f_1$ 附近最小化，得到的就是 $f_1$ 的參數，不必知道 $\pi_1$，也不必知道還有幾個分量。KL 散度的 $\int f\ln g=\sum_k\pi_k\int f_k\ln g$ 做不到，因為 $g$ 越小，$\ln g$ 的絕對值越大，遠處的分量反而貢獻最多。
:::

{{fig locality | 三個常態分量（比例 0.6、0.3、0.1）的一維資料，用單一常態模型去配。γ 很小時只有一個谷，落在全體平均附近；γ 夠大時，每個分量各有一個谷。}}

{{out locality}}

$\gamma=0.01$ 幾乎就是最大概似，最低點在 2.64，那裡沒有任何一群。$\gamma=1$ 有 {{v locality.n100}} 個局部極小，位置是 {{v locality.a:.2f}}、{{v locality.b:.2f}} 和 {{v locality.c:.2f}}，對應真值 0、6、11。**找出所有局部極小，就同時得到中心與類別數。** 這就是 γ-SUP 不必先給 $K$ 的理由。代價是分量要分得夠開，而且 $\gamma$ 與尺度要合適；圖中 $\gamma=0.2$ 只找到最大的一群。

{{run locality | 計算 γ-loss 的局部極小}}

## 從 q-Gaussian 推出權重 {#weight}

模型 $g$ 用 q-Gaussian。先把指數函數換成 q 指數

$$
\exp_q(u)=\{1+(1-q)u\}_+^{1/(1-q)},\qquad \{x\}_+=\max(x,0),
$$

$q\to1$ 時它回到 $e^u$。q-Gaussian 的密度是

$$
f_q(x;\mu,\Sigma)=\frac{c_{d,q}}{(2\pi)^{d/2}|\Sigma|^{1/2}}\exp_q\{u(x)\},\qquad u(x)=-\tfrac12(x-\mu)\T\Sigma^{-1}(x-\mu).
$$

$q>1$ 時是多變量 $t$ 分布，尾巴比常態重。γ-SUP 選的是 $q<1$，這時大括號會變成 0：密度只在

$$
(x-\mu)\T\Sigma^{-1}(x-\mu)<\frac2{1-q}
$$

的範圍內大於 0，稱為緊支撐（compact support）。論文取 $\Sigma=\sigma^2I$，因為高維時整個共變異數矩陣估不準，而目標只是找中心。

::: proof 最小 γ-divergence 給出加權平均
把 $g=f_q(\cdot;\mu,\Sigma)$ 代入式 [[eq:gdiv]]。正規化常數在分子分母相消，剩下

$$
\frac{g^\gamma(x)}{\|g\|_{\gamma+1}^\gamma}=\frac{[\exp_q u(x)]^\gamma}{\big\{\int[\exp_qu(v)]^{\gamma+1}dv\big\}^{\gamma/(\gamma+1)}} .
$$

在分母做變數變換 $v=\mu+\Sigma^{1/2}t$，$\int[\exp_qu(v)]^{\gamma+1}dv=|\Sigma|^{1/2}\times$（只和 $q,\gamma,d$ 有關的常數）。所以最小化 $D_\gamma$ 等於最大化

$$
J(\mu)=|\Sigma|^{-\frac12\frac\gamma{\gamma+1}}\int f(x)\,[\exp_q\{u(x)\}]^\gamma\,dx .
$$

固定 $\Sigma=\sigma^2I$，只對 $\mu$ 微分。先算 q 指數的導數：

$$
\frac d{du}\exp_q(u)=\frac1{1-q}\{1+(1-q)u\}^{\frac1{1-q}-1}(1-q)=\{1+(1-q)u\}^{\frac q{1-q}}=[\exp_q(u)]^q .
$$

再用連鎖律，$\nabla_\mu u=(x-\mu)/\sigma^2$：

$$
\begin{aligned}
\nabla_\mu[\exp_q(u)]^\gamma&=\gamma[\exp_q(u)]^{\gamma-1}\,[\exp_q(u)]^q\,\frac{x-\mu}{\sigma^2}\\
&=\frac\gamma{\sigma^2}[\exp_q(u)]^{\gamma-(1-q)}(x-\mu).
\end{aligned}
$$

令 $\nabla_\mu J=0$，並記 $w(x;\mu)=[\exp_q\{u(x)\}]^{\gamma-(1-q)}$：

$$
\int w(x;\mu)(x-\mu)f(x)\,dx=0\quad\Rightarrow\quad
\mu=\frac{\int x\,w(x;\mu)f(x)\,dx}{\int w(x;\mu)f(x)\,dx} .
$$

換成經驗分布，就是 $\mu=\sum_ix_iw(x_i;\mu)\big/\sum_iw(x_i;\mu)$。右邊也有 $\mu$，所以要用不動點迭代求解。
:::

指數 $\gamma-(1-q)$ 說明兩個參數怎麼分工。若 $\gamma=1-q$，權重全是 1，估計值退回樣本平均，沒有穩健性；所以要取 $\gamma>1-q$。

### 兩個參數就夠了

$(\gamma,q,\sigma)$ 三個數可以合併成兩個：

$$
s=\frac{1-q}{\gamma-(1-q)}>0,\qquad \tau=\sigma\sqrt{\frac2{\gamma-(1-q)}} .
$$

::: proof 改寫成 $\exp_{1-s}$
設 $D=\|x-\mu\|^2$、$a=\gamma-(1-q)$，則 $1-q=sa$，$\tau^2=2\sigma^2/a$。於是

$$
\begin{aligned}
w&=\Big\{1-\frac{(1-q)D}{2\sigma^2}\Big\}_+^{a/(1-q)}
=\Big\{1-\frac{sa\,D}{2\sigma^2}\Big\}_+^{1/s}\\
&=\Big\{1-s\frac D{\tau^2}\Big\}_+^{1/s}=\exp_{1-s}\Big(-\frac D{\tau^2}\Big).
\end{aligned}
$$
:::

$$
w(x;\mu)=\Big\{1-s\,\frac{\|x-\mu\|^2}{\tau^2}\Big\}_+^{1/s} .
$$ (eq:w)

- $\tau$ 是**尺度**：多遠算是鄰居。它對結果的影響最大。
- $s$ 是**截斷**：距離超過 $\tau/\sqrt s$，權重就是 0。$s\to0$ 時回到高斯權重 $e^{-D/\tau^2}$。論文建議固定取 0.025，這時截斷距離是 $6.3\,\tau$。

{{fig weight | 左：權重隨距離下降。右：一個點對中心的拉力是權重乘上距離。樣本平均的拉力隨距離無限增加；γ-SUP 的拉力先升後降，最後是 0。}}

右圖是穩健統計常看的影響函數。離群點在樣本平均中的拉力和距離成正比，在這裡卻越遠越弱。$s=0.025$ 時，距離 $2\tau$ 的權重已經剩 {{v weight.w2:.3f}}，$3\tau$ 是 {{v weight.w3:.1e}}，所以高斯與 $s=0.025$ 的曲線幾乎重疊。截斷的作用在遠處：高斯權重永遠大於 0，再小的吸引力累積很多輪，仍可能把不相干的群拉在一起；真正的 0 則不會。

{{run weight | 核對兩種參數化}}

## 從逐一估計到自我更新 {#sup}

知道權重之後，剩下的問題是從哪裡開始迭代。要找到**所有**局部極小，最自然的做法是每個資料點都當一次起點：$\mu_i^{(0)}=x_i$，

$$
\mu_i^{(\ell+1)}=\frac{\sum_jw(x_j;\mu_i^{(\ell)})\,x_j}{\sum_jw(x_j;\mu_i^{(\ell)})} .
$$ (eq:fixed)

收斂到同一點的起點算同一群。這個版本把資料固定住，論文稱為 nonblurring γ-estimator。它的形式與 mean shift [@fukunaga1975] 相同：mean shift 沿著核密度估計的上坡走，式 [[eq:fixed]] 則說明那個加權平均也是最小 γ-divergence 的不動點條件。

γ-SUP 再多做一步：每輪把資料也換成更新後的位置，

$$
\mu_i^{(\ell+1)}=\frac{\sum_jw_{ij}^{(\ell)}\mu_j^{(\ell)}}{\sum_jw_{ij}^{(\ell)}},\qquad
w_{ij}^{(\ell)}=\exp_{1-s}\Big(-\frac{\|\mu_i^{(\ell)}-\mu_j^{(\ell)}\|^2}{\tau^2}\Big).
$$ (eq:sup)

理由是：更新一次之後的點比原始影像更接近類別中心，拿它們當下一輪的樣本更有代表性。所有點一起移動，直到停下來；停在同一處的就是同一群。

::: detail 用三個點手算兩輪
一維資料 $0,\ 1,\ 6$，取 $\tau=1$、$s=0.025$，權重是 $w=(1-0.025D)^{40}$。第一輪的跨點權重：

$$
w(1^2)=0.975^{40}=0.363,\qquad w(6^2)=0.1^{40}=10^{-40},\qquad w(5^2)=0.375^{40}\approx10^{-17} .
$$

第三個點離前兩個點太遠，權重小到可以當成 0，所以它留在 6。前兩點互相靠近：

$$
0\to\frac{1\cdot0+0.363\cdot1}{1.363}=0.266,\qquad 1\to\frac{0.363\cdot0+1\cdot1}{1.363}=0.734 .
$$

距離從 1 縮成 0.467。第二輪的權重變成 $w(0.467^2)=0.803$，距離乘上 $(1-0.803)/(1+0.803)=0.109$，剩下 0.051。第三輪再乘上 0.0013。三輪之後前兩點實際上已經重合在 0.5，第三點自成一群。沒有人指定過 $K=2$。
:::

{{steps sup-steps | 40 個點的自我更新，$s=0.025$、$\tau=1$。灰線連到起始位置}}

這個例子仿照論文的示意圖：兩個各 10 點的常態群，中心在 $(0,0)$ 與 $(2.355,2.355)$，外圍散落 20 個雜訊點。群內的點幾輪就聚攏；外圍的點自成小群，或孤零零地留在原地，沒有影響到兩個主要的中心。最後得到 {{v moves.K}} 群，兩個樣本平均離最近的中心不超過 {{v moves.e:.2f}}。$k$-means 取 $K=2,3,4$ 時，較差的那個中心分別差了 {{v moves.km2:.2f}}、{{v moves.km3:.2f}} 和 {{v moves.km4:.2f}}，因為雜訊點也得分配出去。

{{run moves | 點的移動軌跡}}

### 穩健性：離群點最多能造成多少偏移

回到開頭的例子：一群有 $m$ 張正常影像，中心在 $\mu$，再加入一張在 $\mu+\Delta$ 的離群影像。用不動點條件比較兩種估計。

::: proof 偏移有上限，而且最後回到 0
設正常影像都很靠近 $\mu$，權重近似為 1。估計值 $\widehat\mu=\mu+\delta$ 滿足 $\sum_iw_i(x_i-\widehat\mu)=0$，也就是

$$
-m\delta+w(\|\Delta-\delta\|^2)\,(\Delta-\delta)=0
\quad\Rightarrow\quad
\|\delta\|=\frac1m\,w(D)\sqrt D,\qquad D=\|\Delta-\delta\|^2 .
$$

令 $a=\sqrt D/\tau$，右邊是 $\frac\tau m\,a(1-sa^2)^{1/s}$。對 $a$ 微分：

$$
(1-sa^2)^{1/s}-2a^2(1-sa^2)^{1/s-1}=0\ \Rightarrow\ 1-sa^2=2a^2\ \Rightarrow\ a^2=\frac1{2+s} .
$$

所以最大偏移是 $\dfrac\tau m\cdot\dfrac1{\sqrt{2+s}}\Big(\dfrac2{2+s}\Big)^{1/s}$，$s=0.025$ 時約為 $0.43\,\tau/m$。離群點再遠，偏移只會更小，$a\ge1/\sqrt s$ 時完全是 0。樣本平均的偏移 $\|\Delta\|/(m+1)$ 則隨距離無限增加。
:::

最麻煩的離群點因此不是最遠的，而是離中心約 $0.7\,\tau$ 的那些：它們看起來像正常成員，權重還很大。這也是為什麼只轉了一點點的影像最難排除。

### 收斂

::: proof 資料固定時，目標函數只升不降
令 $\Phi(D)$ 滿足 $\Phi'(D)=-w(D)$，$Q(\mu)=\sum_i\Phi(\|x_i-\mu\|^2)$。$w$ 隨 $D$ 遞減，所以 $\Phi$ 是凸函數，圖形在任一切線之上：

$$
\Phi(D')\ge\Phi(D)-w(D)(D'-D).
$$

取 $D=\|x_i-\mu\|^2$、$D'=\|x_i-\mu'\|^2$，對 $i$ 相加，記 $w_i=w(\|x_i-\mu\|^2)$：

$$
Q(\mu')-Q(\mu)\ge\sum_iw_i\big(\|x_i-\mu\|^2-\|x_i-\mu'\|^2\big).
$$

若 $\mu'=\sum_iw_ix_i/\sum_iw_i$，它是加權平方和 $\sum_iw_i\|x_i-m\|^2$ 的最小點，而且 $\sum_iw_i\|x_i-\mu\|^2=\sum_iw_i\|x_i-\mu'\|^2+\sum_iw_i\|\mu-\mu'\|^2$。代入得

$$
Q(\mu')-Q(\mu)\ge\Big(\sum_iw_i\Big)\|\mu'-\mu\|^2\ge0 .
$$

$Q$ 有上界，所以函數值收斂，每步的移動量也趨近 0。
:::

::: proof 資料跟著動時，分開的群不會再相遇
式 [[eq:sup]] 的新位置是舊位置的加權平均，權重非負、總和為 1，所以每個新點都落在舊點的凸包裡。整批資料的凸包一輪比一輪小。

設某一輪的點分成 $A$、$B$ 兩組，兩組凸包的距離不小於 $\tau/\sqrt s$。跨組的權重全是 0，$A$ 的點只平均 $A$ 的點，$B$ 亦然。更新後兩個凸包各自縮小，彼此的距離只會變大或不變。由歸納法，兩組從此互不影響。

高斯權重沒有這個性質，因為跨組權重永遠大於 0。整個程序在更一般條件下的收斂性與一致性見 [@chen2015bms]。
:::

### 為什麼移動資料比較快

看單一群的理想情形：資料來自 $N(0,\sigma^2)$，權重取 $s\to0$ 的高斯 $e^{-D/\tau^2}$，記 $h^2=\tau^2/2$。

::: proof 三次方收斂與線性收斂
在位置 $x$ 的加權平均是

$$
m(x)=\frac{\int y\,e^{-(x-y)^2/2h^2}e^{-y^2/2\sigma^2}dy}{\int e^{-(x-y)^2/2h^2}e^{-y^2/2\sigma^2}dy} .
$$

指數相加後對 $y$ 配方，是平均為 $\dfrac{x/h^2}{1/h^2+1/\sigma^2}$ 的常態密度，所以

$$
m(x)=\frac{\sigma^2}{\sigma^2+h^2}\,x .
$$

資料固定時，$\sigma^2$ 不變，每輪離中心的距離乘上同一個比例 $\rho=\sigma^2/(\sigma^2+h^2)$，這是線性收斂。資料跟著動時，整群也縮成標準差 $\sigma_{\ell+1}=\rho_\ell\sigma_\ell$ 的常態，下一輪的比例用新的標準差計算：

$$
\sigma_{\ell+1}=\frac{\sigma_\ell^3}{\sigma_\ell^2+h^2}\le\frac{\sigma_\ell^3}{h^2} .
$$

$\sigma_\ell$ 小於 $h$ 之後，每輪的誤差是上一輪的三次方量級。
:::

{{fig rate | 單一常態群，$\tau=\sqrt2\,h=1$。資料跟著動時，五輪就縮到 $10^{-10}$；資料固定時，每輪只縮成三分之二。}}

高斯核的這個三次方速率最早由 [-@carreira2006] 分析。模擬第 4 輪的標準差是 {{v rate.s4:.1e}}，公式給 {{v rate.t4:.1e}}。

{{run rate | 收斂速度的模擬}}

### 和相近方法的關係

| 方法 | 權重 | 被平均的點 | 要先給 |
|---|---|---|---|
| $k$-means | 屬於這群為 1，否則為 0 | 原始資料 | $K$ 與起始中心 |
| mean shift [@fukunaga1975] | 隨距離遞減的核 | 原始資料 | 帶寬 |
| blurring mean shift [@cheng1995] | 同上 | 更新後的資料 | 帶寬 |
| SUP [@shiu2015] | 可隨輪數或資料點改變 | 更新後的資料 | 影響函數 |
| γ-SUP | $\exp_{1-s}(-D/\tau^2)$ | 更新後的資料 | $s$、$\tau$ |

blurring mean shift 可以看成更新規則對所有點都相同的 SUP。γ-SUP 的更新式落在這一類；它多給的是權重的來源（最小 γ-divergence 配 q-Gaussian），以及「超過某距離就完全不理會」這個條件。

## τ 怎麼選：相變 {#phase}

$\tau$ 太小，沒有任何兩張影像互相吸引，$n$ 張就是 $n$ 群；$\tau$ 太大，全部合成一群。中間會有一個突然的轉變，論文把群數對 $\tau$ 畫成圖，稱為相變圖，並建議從轉變處開始找合適的範圍。

轉變為什麼突然？以下的推導是本站補上的，用來解釋圖形。

::: proof 同一類之內的距離怎麼縮小
設一類有 $m$ 張影像，$x_i=\mu+\varepsilon_i$，$\varepsilon_i\sim N(0,\sigma^2I_r)$。兩兩平方距離的平均是 $D_0=2r\sigma^2$，相對標準差是 $\sqrt{2/r}$，維度夠高時每一對的距離幾乎相同。近似地把它們都當成 $D$，則所有跨點權重都是 $w=w(D)$，自己對自己的權重是 1。更新式變成

$$
\begin{aligned}
\mu_i'&=\frac{\mu_i+w\sum_{j\ne i}\mu_j}{1+(m-1)w}
=\frac{(1-w)\mu_i+wm\bar\mu}{1+(m-1)w}\\
\mu_i'-\bar\mu&=\frac{1-w}{1+(m-1)w}\,(\mu_i-\bar\mu).
\end{aligned}
$$

所以兩兩平方距離滿足遞迴

$$
D_{\ell+1}=D_\ell\Big\{\frac{1-w(D_\ell)}{1+(m-1)w(D_\ell)}\Big\}^2 .
$$

$mw$ 很小時，一輪只縮小約 $2mw$ 的比例，但距離一變小，$w$ 就變大，下一輪縮得更快。這是正回饋：要嘛 $T$ 輪之內還沒啟動，要嘛一啟動就完全塌縮。啟動的條件約為 $2mw(D_0)T\approx1$。取 $s\to0$，

$$
\tau_c^2\approx\frac{2r\sigma^2}{\ln(2mT)} .
$$
:::

$$
\tau_c\approx\sigma\sqrt{\frac{2r}{\ln(2mT)}} .
$$ (eq:tauc)

這個式子說明三件事：

- **類別大小幾乎不影響。** $m$ 在對數裡。用完整的遞迴計算（$r=12$、$T=30$），一類 25 張的臨界 $\tau$ 是 {{v phase.t25:.2f}}，400 張是 {{v phase.t400:.2f}}，差 16 倍的大小只差一成多。所以同一個 $\tau$ 可以同時處理大類和小類。
- **維度影響很大。** $\tau_c$ 隨 $\sqrt r$ 增加，$r=12$、50、200 分別是 {{v phase.tc:.2f}}、{{v phase.r50:.2f}}、{{v phase.r200:.2f}}。
- **上限由類別間距決定。** 類內塌縮之後，剩下的是類別平均之間的吸引。相鄰兩類的平方距離若小於 $2r\sigma^2$，還沒等到類內合併，兩類就先混在一起了。降維把 $r$ 變小、訊號距離大致不變，正好拉開這兩件事，這就是分群前先降維的理由。

{{fig phase | 20 個方向各 50 張的合成粒子影像，降到 12 維。左：群數在臨界值附近從上百掉到 20 左右，之後和「只拿 20 個類別平均來跑」的結果大致相同。右：和真實類別的一致程度。}}

影像由 ASPIRE 的 `Simulation` 產生：$32\times32$ 像素、離焦 2 μm、SNR 為 0.2，用 MPCA 接 PCA 降維。公式預測的臨界值 {{v phase.tc:.2f}} 和曲線的轉折吻合。$\tau={{v phase.tb:.1f}}$ 時得到 {{v phase.kb}} 群，調整後 Rand 指數（adjusted Rand index，ARI，1 表示與真值完全相同）是 {{v phase.best:.2f}}。

最接近的兩個方向，平方距離只有 {{v phase.dmin:.1f}}（以 $\sigma^2$ 為單位），比類內的 24 還小，在這個雜訊水準下等於同一類，所以群數略少於 20。

::: warn 先看降維後的雜訊有沒有被放大
式 [[eq:tauc]] 假設類內距離是 $2r\sigma^2$。這份資料用 MPCA 降維，類內距離的中位數是 {{v phase.within:.1f}}，和 24 相符。若張數和像素數相當，直接用 PCA 會把雜訊擬合進主成分，係數的雜訊變異遠大於 $\sigma^2$（見[[dimension_reduction]]），類內距離膨脹，γ-SUP 就分不開。論文選 MPCA 做前處理，考慮的也是影像這種矩陣資料的估計效率。
:::

{{run phase | 相變圖與遞迴公式}}

## 演算法與計算量 {#algorithm}

{{flow gsup | γ-SUP。只要一個尺度，群數與離群影像由資料自己決定。}}

核心程式只有幾行，`blur` 決定資料要不要跟著動：

```python
def weight(d2, s):                       # d2 已除以 tau^2
    return np.maximum(1 - s * d2, 0) ** (1 / s)

def gamma_sup(X, tau, s=0.025, blur=True, iters=300, tol=1e-3):
    data = X / tau
    mu = data.copy()                     # 每個點自成一群
    for _ in range(iters):
        W = weight(sqdist(mu, mu if blur else data), s)
        new = W @ (mu if blur else data) / W.sum(1, keepdims=True)
        move = np.abs(new - mu).max()
        mu = new
        if move < tol:
            break
    return mu * tau                      # 停在同一處的是同一群
```

每輪要算 $n(n-1)/2$ 個距離，時間 $O(n^2r)$，存權重要 $O(n^2)$ 的記憶體。$n=5{,}000$ 時雙精度權重矩陣是 200 MB，$n=10^5$ 時是 80 GB，不能直接用。[[lab_alignment]]會看到怎麼利用權重的稀疏性，把它降到接近線性。

停止條件也會影響群數。兩群若相距三、四個 $\tau$，權重約 $10^{-5}$ 或更小，每輪只靠近一點點。門檻訂得極嚴，迭代幾百輪後它們仍會合併。所以群數要連同 $\tau$、最大輪數和停止門檻一起報告。

## 重現論文的四群模擬 {#four}

論文 §4.1 比較三種做法的估計效率。每次抽 100 個二維點，來自

$$
\pi_0N(\mu_0,I_2)+\sum_{k=1}^3\frac{1-\pi_0}3N(\mu_k,I_2),\qquad \pi_0=0.8,
$$

$\mu_0=(0,0)$、$\mu_1=(c,c)$、$\mu_2=(c,-2c)$、$\mu_3=(-c,0)$。只關心第一個分量，其他三個當成干擾。用最大群的中心估 $\mu_0$、用它的比例估 $\pi_0$，重複 100 次。$c=2$ 時各分量重疊，$c=4$ 時大致分開。以下照同樣的設定重跑，中心的誤差取 $\|\widehat\mu_0-\mu_0\|^2$ 的平均。

{{fig four | 上排 $c=2$，下排 $c=4$。虛線是真正的比例 0.8。}}

$\tau=1$ 時：

| | γ-SUP | 資料固定的 γ 估計 | $k$-means，$K=4$ |
|---|---|---|---|
| $c=2$，中心誤差 | {{v four.s1_2:.3f}} | {{v four.n1_2:.3f}} | {{v four.k4_2:.3f}} |
| $c=2$，比例 | {{v four.sp1_2:.2f}} | {{v four.np1_2:.2f}} | {{v four.kp4_2:.2f}} |
| $c=4$，中心誤差 | {{v four.s1_4:.3f}} | {{v four.n1_4:.3f}} | {{v four.k4_4:.3f}} |
| $c=4$，比例 | {{v four.sp1_4:.2f}} | {{v four.np1_4:.2f}} | {{v four.kp4_4:.2f}} |

從這張表可以看到：

1. **γ-SUP 在較寬的 $\tau$ 範圍內都估得好。** $\tau$ 從 0.8 到 2.1，誤差都在 0.04 以下；資料固定的版本在 $\tau$ 小的時候誤差大得多。
2. **$k$-means 給了正確的 $K$，誤差仍然最大。** 80% 的點屬於同一群，$k$-means 為了降低平方和，寧可把大群切開。論文在 $c=4$ 時認為 $k$-means 的結果尚可，但均方誤差也是最大；這裡重跑的差距更明顯。
3. **用 gap statistic [@tibshirani2001gap] 選 $K$ 也幫不上忙。** 它在 $c=2$ 時有 {{v four.p1_2:.0%}} 選 $K=1$，$c=4$ 時選中 $K=4$ 的比例只有 {{v four.p4_4:.0%}}。

橫軸要看趨勢，不要逐點對照。論文沒有寫停止條件與判定「同一點」的門檻：它的圖裡，資料固定的版本在 $\tau$ 約 0.5 時誤差最小，這裡則是一路下降。

{{run four | 四個分量的模擬、$k$-means 與 gap statistic}}

## 離群影像：沒對齊的粒子 {#outlier}

γ-SUP 最想解決的是這種情形。沿用前面的 20 個方向，隨機挑出兩成影像，各轉 7.2 到 43.2 度，這也是論文較嚴苛的那個設定。這些影像和原本的類別不再相同，理想的結果是各自成為一群。

論文用兩個數字評分。設真類別是 $c_i$、輸出的群是 $\omega_j$，

$$
\text{impurity}=n-\sum_j\max_i|c_i\cap\omega_j|,\qquad
\text{c-impurity}=n-\sum_i\max_j|c_i\cap\omega_j| .
$$

第一個數混進別類的張數，第二個數同類被拆散的張數。只看第一個會被騙：把每張影像各自當成一群，impurity 就是 0。

$\tau$ 用不看答案的規則決定：掃幾個值，選「至少 10 張的群」最多的那個。$k$-means 直接給真正的類別數 20，並重跑 10 次取最好的一次；另外也試 40 與 120，讓它有多餘的群可以收容離群點。

{{out outlier}}

「離群排除」是沒對齊的影像落在小群（不到 10 張）的比例，「誤排正常影像」是對齊好的影像落在小群的比例。

- γ-SUP 找到剛好 {{v outlier.sbig}} 個大群，和真正的方向數相同。它挑出 {{v outlier.sout:.0%}} 的離群影像，只誤丟 {{v outlier.slost:.0%}} 的好影像。
- $K=20$ 的 $k$-means 沒有額外的類別放離群影像，{{v outlier.nbad}} 張全部併入某一類。
- $K=120$ 的 $k$-means 雖然排除 {{v outlier.k120out:.0%}} 的離群影像，但 {{v outlier.k120lost:.0%}} 的好影像也跟著遺失，每一類還被拆成好幾份。

{{fig outlier | 上排是 γ-SUP 最大的八群，下排是同一個方向在 $k$-means（$K=20$）的結果。}}

最後一欄用乾淨影像計算平均影像的相對偏差。同樣是 20 個大群，γ-SUP 是 {{v outlier.serr:.3f}}，$k$-means 是 {{v outlier.k20err:.3f}}。把 $K$ 加到 40 以上，$k$-means 的偏差可以更小，代價是把同一個方向拆成好幾群。γ-SUP 不必給 $K$，就得到數目正確的類別平均，**同時指出哪些影像該重新對齊**。

{{run outlier | 沒對齊的影像與兩個評分指標}}

### 換成套件跑一次

上面用的是教學版。以實驗室的 RE2DC 套件對同一批影像再跑一次，降維用套件的兩階段降維，分群用動態 γ-SUP。它每輪只看最近的若干個鄰居，而且近鄰搜尋是近似的，作法見[[lab_alignment]]。這個套件的原始碼目前沒有公開，下面的程式只列出呼叫方式。

{{out package}}

兩者的走勢相同，最好的 ARI 是 {{v package.a:.2f}} 與 {{v package.b:.2f}}。套件的群數在 $\tau$ 小的時候較多，到了合適的 $\tau$ 就和教學版一致。

{{run package | 教學版與套件的對照}}

## 論文的影像實驗 {#paper}

**合成影像。** 用 RNA 聚合酶 II 的晶體結構產生 128 個方向、$100\times100$ 像素的投影，加上離焦 2 μm 的 CTF，抽出 6,400 張，雜訊標準差 40、50、60 對應 SNR 0.19、0.12、0.08。影像先用 MPCA 降到 $10\times10$。比較對象是 CL2D [@sorzano2010]、$k$-means，以及把 CL2D 的距離換成歐氏距離的 $k$-means⁺；這三個都給正確的 $K=128$，取 10 次中最好的結果。γ-SUP⁺ 是把 γ-SUP 結果中超過 70 張的群再用 $k$-means 切開。

全部對齊時，三種 SNR 的（impurity, c-impurity）：

| SNR | γ-SUP | γ-SUP⁺ | CL2D | $k$-means⁺ | $k$-means |
|---|---|---|---|---|---|
| 0.19 | 0, 0 | 0, 0 | 0, 0 | 0, 0 | 1206, 425 |
| 0.12 | 44, 0 | 0, 0 | 0, 0 | 34, 33 | 1175, 462 |
| 0.08 | 150, 0 | 0, 0 | 4, 4 | 0, 0 | 1106, 465 |

三種 SNR 下，γ-SUP⁺ 全部是（0, 0），而且不必事先知道 $K=128$。單獨的 γ-SUP 在 SNR 較低時會把兩個相近的方向併成一群，但沒有拆散任何一類，所以切開過大的群就修正了。影像都對齊、每類大小相近，是 CL2D 最拿手的情形；作者也提醒，128 剛好是 2 的次方，對逐步二分的 CL2D 有利。

一成影像沒對齊時（共 771 類，其中 643 類是單張）：

| SNR | γ-SUP | γ-SUP⁺ | CL2D | $k$-means⁺ | $k$-means |
|---|---|---|---|---|---|
| 0.19 | 0, 0 | 0, 0 | 643, 0 | 789, 0 | 407, 3452 |
| 0.12 | 83, 0 | 0, 0 | 644, 1 | 788, 4 | 410, 3482 |
| 0.08 | 190, 0 | 7, 0 | 644, 1 | 779, 2 | 423, 3541 |

CL2D 的 643 不代表它把正常影像分錯，而是它只有 128 群，沒有額外的類別放離群影像，這 643 是必然的分數。真正的差別在兩成沒對齊時才明顯：離群影像的基本分是 $1410-128=1282$，CL2D 得到 1703 到 1743，多出的 421 到 461 張是正常影像也跟著分錯了。γ-SUP 是 0、36、214，γ-SUP⁺ 是 0、1、11。

**相變。** SNR 0.19 時，$\tau<83$ 得到 6,400 群，$\tau=83$ 時直接變成 128 群，並維持到 105。$\tau$ 的數值取決於影像係數的單位，不能搬到別的資料。

**實際影像。** 5,000 張大腸桿菌 70S 核糖體影像，以 SPIDER 粗略對齊，MPCA 降到 $15\times15$，再用 PCA 降到 20 維。取 $s=0.025$、$\tau=1$，得到 24 群，每群 23 到 219 張。這裡沒有真值，作者拿平均影像和已知結構的投影比較，屬於定性的檢查。

## 後續發展：把對齊一起處理 {#limits}

γ-SUP 最適合類別多、大小懸殊、混有離群影像的資料，粒子影像正是如此。如果資料就是幾個大小相近的常態群，論文建議用一般的分群法即可。

它會把沒對齊的影像挑出來，下一步自然是把這些影像轉回去。後續有兩條路。一條是在 γ-SUP 外面加上對齊迴圈，用「大小合理的群數」自動選 $\tau$，並把 $O(n^2)$ 的計算降下來，這是[[lab_alignment]]的 RE2DC。

另一條是 γ-EM。錢映伶的碩士論文 [@chien2023gammaem] 研究怎麼加速它。依公開摘要與目次，γ-EM 建立在同樣的兩個基礎上：q-Gaussian 與 γ-divergence。它和 γ-SUP 一樣對離群值較不敏感、能自動決定群數，並以期望值最大化的方式進行參數估計（見[[em_inference]]），和最大概似二維分類（ML2D）處理的是同一個問題。這篇論文用四件事縮短運算時間並改善分群：

| 步驟 | 作法 | 目的 |
|---|---|---|
| 參數估計 | 內外兩層迴圈平行化 | 縮短時間 |
| 迭代 | fast subset，先用部分影像更新 | 縮短時間 |
| 前處理 | phase-flip，把 CTF 為負的頻率翻正 | 讓不同離焦的影像可以相加 |
| 後處理 | 用 HDBSCAN，並和 DBSCAN 比較 | 改善分群 |

HDBSCAN 是階層式的密度分群：它在各種密度門檻下看哪些群持續存在，因此不必像 DBSCAN 指定單一的距離門檻。論文以模擬資料和 ML2D 比較，摘要說改良版在不同資料集表現良好，並把真實資料列為後續工作。

::: key 這一頁的重點
- γ-divergence 對遠處的資料不敏感，所以可以用單一分量的模型逐一找出混合分布的各個中心。
- 配上 $q<1$ 的 q-Gaussian，估計式變成加權平均，距離超過 $\tau/\sqrt s$ 的權重是 0。
- 讓資料跟著中心一起移動，收斂從線性變成三次方，每張影像都是起點，群數由資料決定。
- $\tau$ 決定結果。類內合併會突然發生，臨界值隨 $\sqrt r$ 增加，對類別大小不敏感。
- 類別多、大小懸殊、有離群影像時，它的優勢最明顯：不必給類別數，還能把多數離群影像挑出來，不讓它們混進類別平均。
:::

降維的部分見[[dimension_reduction]]與[[lab_2sdr]]，二維分類的其他作法見[[classification_2d]]。下一頁[[lab_alignment]]把 γ-SUP 放進完整的對齊與分類流程。
