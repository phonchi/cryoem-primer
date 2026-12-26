---
title: 座標、旋轉與檔案慣例
short: 座標與慣例
subtitle: 同一個旋轉在四套軟體裡可以有四種寫法。這一頁把本站的約定寫清楚，列出它和 RELION、CryoSPARC、EMAN2、ASPIRE 的換算，能驗證的都附上程式。
card: 陣列與座標、Euler 角、四元數、CTF 正負號、MRC 與 STAR 檔頭，以及各軟體的換算。
---
在不同軟體之間轉換資料時，陣列形狀對、程式不報錯、影像看起來也合理，結果卻可能是錯的。原因多半是座標或正負號的約定不同。這類錯誤用眼睛看不出來，只能用已知答案的例子核對。

這一頁的換算以三種方式確認：直接執行（RELION 5.1.0、EMAN2 2.99.86、ASPIRE 0.14.3）、官方文件、或公開原始碼。只有文件或原始碼依據、沒有實際執行的，會在該處註明。軟體改版時約定可能改變，請以你使用的版本的文件為準。

## 本站的約定 {#ours}

| 項目 | 約定 |
|---|---|
| 密度圖陣列 | `V[z, y, x]`，影像 `I[y, x]`，都從 0 起算 |
| 原點 | 第 `L // 2` 個元素（0 起算），奇偶邊長都一樣 |
| 座標軸 | $x$ 往右（行號增加），$y$ 沿列號增加的方向，右手座標系，電子束沿 $z$ |
| 旋轉 $R$ | 把結構座標轉成影像座標：$u=Rr$ |
| 投影 | $(P_RV)(x,y)=\int V(R\T(x,y,z)\T)\,dz$ |
| 切片 | $\widehat{P_RV}(k_x,k_y)=\widehat V(R\T(k_x,k_y,0)\T)$ |
| 位移 $t$ | 粒子出現在離中心 $t$ 的地方：$(T_tf)(u)=f(u-t)$ |
| Fourier 轉換 | 正轉換的指數是 $-2\pi\mathrm i$ |
| CTF | $H=-\sin(\chi+\arcsin w)\,e^{-Bs^2/4}$，欠焦為正，$H(0)=-w$ |
| 單位 | 長度 Å，頻率 1/Å，離焦在文字中用 µm |

$R$ 的三列各有意義：第一、二列是影像的 $x$、$y$ 軸在結構座標裡的方向，第三列是投影方向。舊版教材把 $R$ 定義成相反方向（影像到結構），等於這裡的 $R\T$。

## 陣列、原點與 FFT {#arrays}

### 列與行，上與下

NumPy 的索引順序是 `[列, 行]`，也就是 `[y, x]`。數學式習慣寫 $(x,y)$，兩者相反。`matplotlib` 的 `imshow` 預設把第 0 列畫在最上面，所以 $y$ 往下增加；加上 `origin="lower"` 則畫在最下面。資料沒有變，只是顯示方式不同，但畫面上「逆時針」的方向會跟著顛倒。

### 中心在哪裡

長度 $L$ 的陣列，本站取第 $\lfloor L/2\rfloor$ 個元素（0 起算）當原點。$L=64$ 是第 32 個，$L=65$ 也是第 32 個。這也是 `np.fft.fftshift` 之後零頻率的位置。偶數邊長時，座標從 $-L/2$ 到 $L/2-1$，左右不對稱，所以把陣列直接反轉（`a[::-1]`）會讓原點移動一格，要再用 `np.roll` 移回來。

{{concept arrays | 陣列的原點在哪一格。}}

### FFT 假設原點在第 0 個元素

::: proof 原點放錯，頻譜會多一個棋盤相位
離散 Fourier 轉換是 $F_j=\sum_{a=0}^{L-1}x_ae^{-2\pi\mathrm ija/L}$，$a=0$ 是原點。若影像真正的中心在 $c$，$x_a=f(a-c)$，令 $b=a-c$（以 $L$ 為週期）：

$$
F_j=\sum_bf(b)e^{-2\pi\mathrm ij(b+c)/L}=e^{-2\pi\mathrm ijc/L}\,\widehat f_j .
$$

$L$ 為偶數、$c=L/2$ 時，$e^{-\pi\mathrm ij}=(-1)^j$，每隔一個頻率變號。只看功率譜不受影響；一旦要在頻譜上內插或旋轉，正負交錯的係數會互相抵消。先做 `ifftshift` 把中心搬到第 0 個元素，相位就消失。
:::

正確的順序是：空間上 `ifftshift` → `fft` → 頻率上 `fftshift`。邊長是奇數時，`fftshift` 與 `ifftshift` 不是同一個函數，用錯會差一個像素。

{{run fftgrid | 原點與 FFT 排列}}

輸出最後兩行是另外兩個常用的事實。翻轉影像的 $y$ 軸，頻譜的 $k_y$ 也跟著翻轉，所以 $y$ 軸方向弄反等於做了一次鏡射，會影響手性。實數影像滿足 $\widehat f(-k)=\overline{\widehat f(k)}$，只需要存一半：`rfft2` 省掉的是最後一個軸，$8\times8$ 的影像得到 $8\times5$ 的係數。

### 像素座標與頻率的換算

| 要算什麼 | 公式 | 例子（像素 $a=1.5$ Å，$L=200$） |
|---|---|---|
| 方框實際大小 | $La$ | 300 Å |
| 第 $j$ 圈的頻率 | $j/(La)$ | 第 50 圈是 0.167/Å |
| 第 $j$ 圈的解析度 | $La/j$ | 第 50 圈是 6 Å |
| Nyquist 頻率 | $1/(2a)$ | 0.333/Å，即 3 Å |
| Fourier 裁切到 $L'$ 後的像素 | $a\,L/L'$ | $L'=100$ 時是 3 Å |

位移與頻率的單位要成對。指數 $2\pi k\cdot t$ 沒有單位：$k$ 用 1/Å，$t$ 就用 Å；$k$ 用週期/像素，$t$ 就用像素。縮小影像後，以像素記錄的位移要跟著除以倍率，以 Å 記錄的則不必。

## 主動與被動 {#active}

同一個矩陣 $M$ 有兩種用法。

- **主動**（active）：座標軸不動，把物體上的點 $p$ 搬到 $Mp$。
- **被動**（passive）：物體不動，把座標軸轉 $M$。同一點在新座標軸下的讀數是 $M\T p$。

::: proof 被動的讀數為什麼是 $M\T p$
新的座標軸是 $M$ 的各行 $m_1,m_2,m_3$，彼此垂直、長度為 1。點 $p$ 在第 $j$ 軸上的讀數是內積 $m_j\T p$。把它們排成向量就是 $M\T p$。所以被動地用 $M$，等於主動地用 $M\T=M^{-1}$。
:::

影像與密度圖還多一層容易弄反的地方。它們是函數，不是點。要讓物體主動轉 $M$，新函數是 $g(u)=f(M\T u)$，因為物體上位於 $r$ 的點要出現在 $u=Mr$，所以在 $u$ 處應該讀取 $r=M\T u$ 的值。

{{fig active | 同一個物體用 $f(M^{\mathsf T}u)$ 與 $f(Mu)$ 取值，轉的方向相反。$y$ 軸往下，所以正的角度看起來是順時針。}}

{{run active | 主動與被動的核對}}

本站的 $R$ 作用在點上是主動的：原子 $c$ 移到 $Rc$。在函數上則以 $V(R\T u)$ 出現。看到別人的程式有 `R.T`，先問它乘的是點還是格點座標，再判斷有沒有弄反。

## Euler 角 {#euler}

{{concept euler | 三個角各自的意思。前兩個決定從哪裡看，第三個決定影像在平面內轉多少。}}

單粒子分析最常用 ZYZ 三個角，RELION 稱為 `rot`、`tilt`、`psi`。這套約定出自 2005 年提出的共同標準 [@heymann2005]；依 RELION 的文件，Xmipp、SPIDER 與 FREALIGN 也採用它。寫成矩陣是

$$
A(\text{rot},\text{tilt},\text{psi})=\big(R_z(\text{rot})\,R_y(\text{tilt})\,R_z(\text{psi})\big)\T ,
$$ (eq:zyz)

其中 $R_z,R_y$ 是主動的旋轉矩陣

$$
R_z(\alpha)=\begin{pmatrix}\cos\alpha&-\sin\alpha&0\\\sin\alpha&\cos\alpha&0\\0&0&1\end{pmatrix},\qquad
R_y(\beta)=\begin{pmatrix}\cos\beta&0&\sin\beta\\0&1&0\\-\sin\beta&0&\cos\beta\end{pmatrix}.
$$

$A$ 把結構座標轉成影像座標，就是本站的 $R$。

::: proof 三個角各管什麼
由式 [[eq:zyz]]，$A=R_z(\text{psi})\T R_y(\text{tilt})\T R_z(\text{rot})\T$。投影方向是 $A$ 的第三列，也就是

$$
\begin{aligned}
A\T e_3&=R_z(\text{rot})R_y(\text{tilt})R_z(\text{psi})e_3\\
&=R_z(\text{rot})R_y(\text{tilt})e_3\qquad(\text{繞 }z\text{ 轉不動 }e_3)\\
&=R_z(\text{rot})\,(\sin\text{tilt},\,0,\,\cos\text{tilt})\T\\
&=(\sin\text{tilt}\cos\text{rot},\ \sin\text{tilt}\sin\text{rot},\ \cos\text{tilt})\T .
\end{aligned}
$$

這是球座標：`rot` 是經度，`tilt` 是離 $z$ 軸的角度，和 `psi` 無關。`psi` 出現在 $A$ 的最左邊，只在影像平面內轉。
:::

{{run euler | ZYZ 的三種寫法與反解}}

輸出說明了三件事。

**大小寫有差。** `scipy` 的 `from_euler` 用大寫 `"ZYZ"` 表示內旋（每次繞轉過之後的軸），小寫 `"zyz"` 表示外旋（每次繞固定的軸）。大寫的結果再轉置才是 $A$，小寫則完全不同。

**兩極的角度不唯一。** `tilt` 是 0 時，$A=R_z(\text{rot}+\text{psi})\T$，只有兩個角的和有意義；`tilt` 是 180° 時只有差有意義。所以比較兩組姿態要比矩陣，不要逐一比較角度。

**同一個旋轉有兩組角度。** $(\text{rot},\text{tilt},\text{psi})$ 與 $(\text{rot}+180°,-\text{tilt},\text{psi}+180°)$ 是同一個矩陣。限制 `tilt` 在 0–180° 可以消除這個重複。

## 四元數與旋轉向量 {#quat}

單位四元數 $q=(w,x,y,z)$ 表示繞單位軸 $n$ 轉 $\theta$：

$$
q=\Big(\cos\frac\theta2,\ n\sin\frac\theta2\Big).
$$

它的好處是沒有兩極的問題、合成只要 16 個乘法、正規化就能修正累積誤差。要注意 $q$ 與 $-q$ 是同一個旋轉。

::: proof 兩個旋轉相差幾度
相對旋轉是 $R_1\T R_2$，它的轉角 $\theta$ 可以從跡求出：任何繞單位軸轉 $\theta$ 的矩陣，跡都是 $1+2\cos\theta$，因為跡在換座標軸後不變，換到以轉軸為 $z$ 的座標就是 $R_z(\theta)$。所以

$$
\cos\theta=\frac{\tr(R_1\T R_2)-1}2 .
$$

用四元數，$q_1^{-1}q_2$ 的實部是 $q_1\cdot q_2$（四維內積），等於 $\pm\cos(\theta/2)$。因為 $\pm q$ 代表同一個旋轉，取絕對值：

$$
\theta=2\arccos|q_1\cdot q_2| .
$$
:::

旋轉向量（rotation vector，也叫軸角）把軸與角合成一個三維向量 $v=\theta n$。換成矩陣用 Rodrigues 公式

$$
R=I+\sin\theta\,K+(1-\cos\theta)K^2,\qquad
K=\begin{pmatrix}0&-n_3&n_2\\n_3&0&-n_1\\-n_2&n_1&0\end{pmatrix}.
$$

{{run quaternion | 四元數、角距離與 Rodrigues 公式}}

存檔順序也有兩種：`scipy` 是 $(x,y,z,w)$，許多論文與程式是 $(w,x,y,z)$。

## 鏡像與對面的方向 {#mirror}

從正對面看同一個結構，得到的投影是原投影的鏡像。角度的換法是

$$
(\text{rot},\text{tilt},\text{psi})\ \to\ (180°+\text{rot},\ 180°-\text{tilt},\ -\text{psi}) .
$$

::: proof 對面的投影是上下翻轉
令 $F=\diag(1,-1,-1)$，它是繞 $x$ 軸轉 180° 的旋轉。取 $R'=FR$，投影方向由 $r_3$ 變成 $-r_3$，正好是對面。

$$
\begin{aligned}
(P_{FR}V)(x,y)&=\int V\big(R\T F(x,y,z)\T\big)dz=\int V\big(R\T(x,-y,-z)\T\big)dz\\
&=\int V\big(R\T(x,-y,z')\T\big)dz'=(P_RV)(x,-y) .
\end{aligned}
$$

剩下是核對 $FR$ 的角度。用 $F=R_x(180°)$ 直接乘開式 [[eq:zyz]]，第三列變號，對應經度加 180°、傾角變成 $180°-\text{tilt}$；比較其餘元素得到 `psi` 變號。
:::

{{run mirror | 對面方向的投影}}

這個關係讓姿態搜尋只需要涵蓋半個球面，另一半用翻轉得到。二維分類時，也要決定鏡像影像算不算同一類。它和「結構本身的手性」是兩回事：這裡的結構沒有變，只是換了方向看；整個結構換成鏡像也能產生相同影像的證明在[[spa_overview]]。

## 各軟體怎麼換算 {#software}

{{run packages | 用同一組角度實跑三個套件，RELION 與 ASPIRE 另外比較位移}}

輸出裡的相關係數以本站的解析投影為準。符合約定時相關在 0.999 以上，用錯時仍有 {{v packages.bad:.2f}} 到 {{v packages.ebad:.2f}}，單看數字或影像都不容易察覺。

### 旋轉

| 軟體 | 檔案裡存什麼 | 換成本站的 $R$ | 依據 |
|---|---|---|---|
| RELION | `rlnAngleRot`、`rlnAngleTilt`、`rlnAnglePsi`，度 | $R=A$，式 [[eq:zyz]] | 實跑 |
| EMAN2 | `az`、`alt`、`phi`，度，ZXZ | `az = rot+90`、`alt = tilt`、`phi = psi−90` | 實跑 |
| ASPIRE | 矩陣，或 ZYZ 弧度 | $R$ 是它的矩陣的轉置 | 實跑 |
| CryoSPARC | `alignments3D/pose`，旋轉向量，弧度 | $R=\exp([v]_\times)\T$ | 公開原始碼，未實跑 |

EMAN2 的角度關係可以由 $R_y(\beta)=R_z(90°)R_x(\beta)R_z(-90°)$ 得到：

$$
R_z(\text{rot})R_y(\text{tilt})R_z(\text{psi})=R_z(\text{rot}+90°)\,R_x(\text{tilt})\,R_z(\text{psi}-90°) .
$$

EMAN2 的 `Transform` 也能直接接受 `"type":"spider"` 的角度，不必自己加減。CryoSPARC 這一列依據的是官方人員對格式的說明，以及轉檔工具 [pyem](https://github.com/asarnow/pyem) 的原始碼；要用之前，先轉一小批粒子做一次重建確認。

### 位移

| 軟體 | 欄位 | 單位 | 和本站 $t$ 的關係 |
|---|---|---|---|
| RELION 3.1 起 | `rlnOriginXAngst`、`rlnOriginYAngst` | Å | $t=-\text{origin}$ |
| RELION 3.0 以前 | `rlnOriginX`、`rlnOriginY` | 像素 | $t=-\text{origin}$ |
| ASPIRE | `offsets` | 像素 | $t=-\text{offset}$ |
| CryoSPARC | `alignments3D/shift` | 像素，大小另存在 `psize_A` | 正負號以轉檔後的重建確認 |

RELION 的 origin 是「要把影像移多少才能置中」，本站的 $t$ 是「粒子偏了多少」，所以差一個負號。

### CTF 與離焦

| 軟體 | 離焦單位 | 欠焦 | 零頻率的 CTF | 其他 |
|---|---|---|---|---|
| 本站 | µm | 正 | $-w$ | $e^{-Bs^2/4}$ |
| RELION | Å（`rlnDefocusU`、`V`） | 正 | $+w$ | 像散角用度 |
| EMAN2 | µm | 正 | $+w$ | 振幅對比用百分比 |
| ASPIRE | Å | 正 | $-w$ | 像散角用弧度；$B$ 的定義是 $e^{-Bs^2}$，$s$ 用 1/nm |

正負號相反的兩種寫法描述同一個物理現象。欠焦時蛋白質在原始影像裡是暗的；若先把影像反轉成亮粒子，CTF 就要取 $+w$ 的那一種。一套流程裡影像與 CTF 必須配對。實跑的對照見[[image_formation]]。

以 ASPIRE 的 $B$ 為例說明單位換算：$s$ 用 1/nm 時數值是用 1/Å 的 10 倍，而且少了除以 4，所以本站的 $B$（Å$^2$）要除以 400 才是它的輸入值。

像散由兩個主軸的離焦 $\Delta f_U,\Delta f_V$ 與一個角度描述，角度量的是 $U$ 軸與 $x$ 軸的夾角 [@mindell2003]。若影像沿 $y$ 翻轉過，這個角度要變號，否則高解析度的圓環會和實際的像散方向不符。高階像差的參數在 RELION 與 CryoSPARC 之間格式不同，不能直接複製。

## 粒子在照片上的座標 {#coords}

挑粒子得到的是粒子在顯微照片上的位置，轉給別的軟體前先確認三件事：

- **指中心還是角落。** RELION 的 `rlnCoordinateX/Y` 是粒子中心。EMAN 的 `.box` 檔記錄方框的一個角落與邊長，要加上半個方框；EMAN2 的 `.json` 記錄中心。
- **原點在哪一邊。** RELION 以檔案裡第一個像素為原點，顯示在左上角。有些程式以另一端為原點，$y$ 往上增加，座標就要換成 $N_y-1-y$。只是顯示時上下相反、索引仍從檔案的第一列算起，則不必換。
- **用哪一種像素。** 座標可能以原始照片、超解析影片或縮小過的照片為單位。照片縮小成四分之一時，座標也要除以 4；回到原始照片裁切時再乘回來。

最快的檢查是裁出前一百顆粒子平均一下。座標正確時中央會出現一團暗的訊號；上下顛倒這類錯誤會讓平均變成平的，每顆都偏同樣的距離則會看到訊號不在中央。

TIFF 與 MRC 的列順序可能相反。影片、gain 參考圖與照片若來自不同格式，要確認它們的上下方向一致。

## MRC 檔 {#mrc}

MRC 是影像與密度圖共用的二進位格式：1,024 位元組的檔頭、可有可無的延伸檔頭，接著是資料 [@cheng2015mrc]。目前的標準是 [MRC2014](https://www.ccpem.ac.uk/mrc_format/mrc2014.php)。

| 欄位 | 內容 | 容易出錯的地方 |
|---|---|---|
| `NX, NY, NZ` | 行、列、層的數量 | NumPy 讀進來的形狀順序相反，是 `(NZ, NY, NX)` |
| `MODE` | 0：8 位元有號整數，1：16 位元整數，2：單精度浮點，6：16 位元無號整數，12：半精度浮點 | 舊檔的 mode 0 有時存成無號 |
| `MX, MY, MZ` | 一個單位晶胞的取樣數 | 影像堆疊的 `MZ` 是 1 |
| `CELLA` | 晶胞大小，Å | 像素大小是 `CELLA.x / MX`，沒有獨立欄位 |
| `MAPC, MAPR, MAPS` | 行、列、層對應哪個軸 | 通常是 1, 2, 3，不是的話要先轉置 |
| `ISPG` | 0：影像或堆疊，1：單一密度圖，401：密度圖的堆疊 | 用來分辨密度圖與堆疊 |
| `NSYMBT` | 延伸檔頭的位元組數 | 資料從 1,024 加上這個數開始 |
| `ORIGIN` | 原點位置 | 各軟體的解讀不同，標準沒有規定死 |

檔頭沒有記錄手性、對比正負或旋轉約定。這些只能從產生檔案的軟體得知。

`.mrcs` 是同一種格式，副檔名提醒讀的人這是二維影像的堆疊。RELION 依副檔名判斷，把堆疊存成 `.mrc` 會被當成三維密度圖。

## STAR 檔 {#star}

STAR 是純文字的表格格式，由一到多個 `data_` 區塊組成 [@hall1991]。每個區塊可以是「欄名 值」的清單，或 `loop_` 開頭的表格。RELION 3.1 之後，粒子檔有兩個表格：

- `data_optics`：每組光學條件一列，記錄電壓、球差、像素大小、影像大小。
- `data_particles`：每顆粒子一列，記錄影像位置、離焦、角度、位移，用 `rlnOpticsGroup` 指到上面的表。

`rlnImageName` 的寫法是 `000003@parts.mrcs`，表示堆疊裡的第三張，**從 1 起算**，在 NumPy 要讀 `data[2]`。欄位的順序不固定，要用欄名去查，不要假設第幾欄是什麼。

{{run mrcstar | 寫出一組 MRCS 與 STAR，再讀回來}}

程式裡的讀取器只有十幾行，用來說明格式。實際工作請用 [starfile](https://github.com/teamtomo/starfile) 與 [mrcfile](https://github.com/ccpem/mrcfile)，它們處理了引號、註解與大檔案。

CryoSPARC 的 `.cs` 檔是 NumPy 的結構化陣列，用 `np.load` 就能打開。同一批粒子的資訊會拆成幾個檔案，靠 `uid` 欄位對應，不能假設列的順序相同。

## 搬資料時怎麼核對 {#check}

最可靠的方法是用一個不對稱、沒有鏡像對稱的已知結構把整個流程跑一遍。

```pseudo
# 核對慣例(軟體甲, 軟體乙)
V = asymmetric test volume
pick one pose: rot = 30, tilt = 65, psi = -40, shift = (3, -2)     // 避開 0、90、180 度
a = 用甲產生投影，存成檔案
b = 用換算後的參數在乙產生投影
if corr(a, b) < 0.99:
  try: 轉置矩陣、位移變號、對比反轉、上下翻轉
  每次只改一項，記下哪一項讓相關回到 1
再用 100 個隨機姿態重複，確認不是巧合
用甲的投影與角度在乙做重建，和 V 比較，確認手性
```

角度要避開 0、90、180 度，因為這些位置上轉置或變號常給出相同的影像。位移要取兩個不同的數，才分得出 $x$ 與 $y$ 對調。最後一步不能省：前面都用投影比較，而整體鏡像在投影上看不出來。

## 延伸查閱 {#more}

- [RELION 的慣例說明](https://relion.readthedocs.io/en/latest/Reference/Conventions.html)：角度、原點、CTF 與檔案。
- [3DEM conventions](https://github.com/azazellochg/3DEM-conventions)：各軟體的角度、位移與對稱軸對照。
- [MRC2014 格式](https://www.ccpem.ac.uk/mrc_format/mrc2014.php)：檔頭每個位元組的定義。
- 本站用語的中英對照見[[glossary]]，各工具的安裝與下載見[[tools_data]]。
