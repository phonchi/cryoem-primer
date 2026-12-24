(() => {
  const side = document.getElementById('side'), menu = document.getElementById('menu');
  const setMenu = on => { side.classList.toggle('on', on); menu.setAttribute('aria-expanded', on); menu.textContent = on ? '關閉' : '目錄'; };
  menu.addEventListener('click', () => setMenu(!side.classList.contains('on')));
  document.addEventListener('keydown', e => { if (e.key === 'Escape') setMenu(false); });
  document.getElementById('main').addEventListener('click', () => { if (side.classList.contains('on')) setMenu(false); });
  // 手機：往下讀時收起目錄鈕，往上捲就出現；鍵盤聚焦時一定顯示
  let last = scrollY;
  addEventListener('scroll', () => {
    if (Math.abs(scrollY - last) < 8) return;
    menu.classList.toggle('away', scrollY > last && scrollY > 80 && !side.classList.contains('on') && document.activeElement !== menu); last = scrollY;
  }, { passive: true });
  menu.addEventListener('focus', () => menu.classList.remove('away'));
  const cur = side.querySelector('[aria-current]');
  if (cur) side.scrollTop = Math.max(0, cur.offsetTop - side.clientHeight / 2);

  // 側欄標出目前讀到的小節
  const secs = [...side.querySelectorAll('.side-secs a')];
  if (secs.length) {
    const map = new Map(secs.map(a => [document.getElementById(decodeURIComponent(a.hash.slice(1))), a]));
    const io = new IntersectionObserver(es => es.forEach(e => {
      if (e.isIntersecting) secs.forEach(a => a.classList.toggle('here', a === map.get(e.target)));
    }), { rootMargin: '-10% 0px -80% 0px' });
    map.forEach((_, el) => el && io.observe(el));
  }

  // 逐步動畫：每一格的圖、說明與 pseudocode 行號都由 Python 算好
  const typeset = el => window.MathJax?.typesetPromise &&
    MathJax.startup.promise.then(() => MathJax.typesetPromise([el])).catch(() => {});
  // 窄螢幕上太長的行內公式改成可左右捲動
  const fit = () => document.querySelectorAll('.math').forEach(m => {
    m.classList.remove('wide');
    const box = m.closest('p,li,td,summary,figcaption,.box-label') || m.parentElement, nb = m.closest('.nb');
    if (m.firstElementChild && m.firstElementChild.getBoundingClientRect().width > box.clientWidth - 4) { m.classList.add('wide'); if (nb) nb.style.whiteSpace = 'normal'; }
  });
  addEventListener('load', () => window.MathJax?.startup?.promise.then(fit));
  document.addEventListener('toggle', e => { if (e.target.open && innerWidth < 1000) fit(); }, true);
  document.querySelectorAll('.steps').forEach(box => {
    const frames = JSON.parse(box.querySelector('script').textContent);
    const q = s => box.querySelector(s);
    const img = q('.st-stage img'), text = q('.st-text'), range = q('input'), play = q('.st-play');
    let i = 0, timer = null, loaded = false;
    const preload = () => { if (!loaded) { loaded = true; frames.forEach(f => { new Image().src = f.img; }); } };
    const show = k => {
      i = Math.max(0, Math.min(k, frames.length - 1));
      const f = frames[i];
      window.MathJax?.typesetClear?.([text]);
      img.src = f.img; text.innerHTML = f.text; img.alt = text.textContent;
      typeset(text);
      box.querySelectorAll('.ps-line').forEach(l => l.classList.toggle('on', (f.line || []).includes(+l.dataset.l)));
      range.value = i; q('.st-count').textContent = `${i + 1} / ${frames.length}`;
      q('.st-prev').disabled = i === 0; q('.st-next').disabled = i === frames.length - 1;
    };
    const stop = () => { clearInterval(timer); timer = null; play.textContent = '播放'; };
    play.addEventListener('click', () => {
      preload();
      if (timer) return stop();
      if (i === frames.length - 1) show(0);
      play.textContent = '暫停';
      timer = setInterval(() => { if (i >= frames.length - 1) stop(); else show(i + 1); }, 1800);
    });
    q('.st-prev').addEventListener('click', () => { stop(); show(i - 1); });
    q('.st-next').addEventListener('click', () => { preload(); stop(); show(i + 1); });
    range.addEventListener('input', () => { preload(); stop(); show(+range.value); });
    show(0);
  });
})();

// 三張可操作的概念圖。數值都由頁面上的公式即時計算
(() => {
  const NS = 'http://www.w3.org/2000/svg', { sin, cos, PI, sqrt, exp, abs, max, min } = Math, rad = d => d * PI / 180;
  const el = (svg, tag, a) => { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); svg.append(e); return e; };
  const line = (s, x1, y1, x2, y2, c, w = 2, dash = '') => el(s, 'line', { x1, y1, x2, y2, stroke: c, 'stroke-width': w, 'stroke-dasharray': dash });
  const path = (s, p, c, w = 2, fill = 'none', op = 1, close = true) => el(s, close ? 'polygon' : 'polyline', { points: p.map(q => q.join()).join(' '), stroke: c, 'stroke-width': w, fill, 'fill-opacity': op });
  const text = (s, x, y, t, c, o = {}) => { el(s, 'text', { x, y, fill: c, 'font-size': 16, 'text-anchor': 'middle', ...o }).textContent = t; };
  const dot = (s, cx, cy, r, c, op = 1) => el(s, 'circle', { cx, cy, r, fill: c, 'fill-opacity': op });
  const V = '#1f5fbf', P = '#7a3ea8', H = '#b45309', G = '#c3cede', INK = '#1c2333', BAD = '#c0392b', N = '#68748a';
  const arrow = (s, a, b, c) => { const t = Math.atan2(b[1] - a[1], b[0] - a[0]); line(s, ...a, b[0] - 8 * cos(t), b[1] - 8 * sin(t), c, 3); path(s, [b, ...[.42, -.42].map(q => [b[0] - 12 * cos(t + q), b[1] - 12 * sin(t + q)])], 'none', 0, c); };
  const ca = rad(-32), ce = rad(22), S = 84, C = [150, 112];
  const cam = p => { const x = p[0] * cos(ca) - p[1] * sin(ca), y = p[0] * sin(ca) + p[1] * cos(ca); return [C[0] + S * x, C[1] - S * (p[2] * cos(ce) + y * sin(ce))]; };
  const mix = (a, u, b, v) => u.map((q, i) => a * q + b * v[i]), dt = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const ring = (u, v) => Array.from({ length: 72 }, (_, i) => cam(mix(cos(i * PI / 36), u, sin(i * PI / 36), v)));

  const figs = {
    slice(q, box) {
      const balls = [[-.55, -.1, .3, .25], [-.2, .28, -.25, .22], [.18, .22, .3, .22], [.5, -.02, 0, .2], [.62, -.42, -.3, .16], [-.42, -.5, .05, .16]], kept = [];
      const frame = (t, a) => [[cos(t) * cos(a), cos(t) * sin(a), -sin(t)], [-sin(a), cos(a), 0], [sin(t) * cos(a), sin(t) * sin(a), cos(t)]];
      const draw = v => {
        const R = frame(rad(v.tilt), rad(v.az)), real = q('[data-p=real]'), four = q('[data-p=four]'), cv = q('canvas'), g = cv.getContext('2d'), n = cv.width;
        real.replaceChildren(); four.replaceChildren();
        const depth = p => -(p[0] * sin(ca) + p[1] * cos(ca));
        const tip = cam(R[2].map(x => 1.18 * x)), o = cam([0, 0, 0]);
        [...balls].sort((a, b) => depth(a) - depth(b)).forEach(b => { const c = cam(b); dot(real, ...c, S * b[3] * 1.15, V, .55); });
        arrow(real, o, tip, P);
        const im = g.createImageData(n, n), c2 = balls.map(b => [dt(R[0], b), dt(R[1], b), b[3]]);
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
          const x = (j - n / 2) / (n / 2.3), y = (i - n / 2) / (n / 2.3); let s = 0;
          for (const [a, b, w] of c2) s += w * exp(-((x - a) ** 2 + (y - b) ** 2) / (w * w));
          const t = min(1, s / .55), k = 4 * (i * n + j); im.data.set([255 - 224 * t, 255 - 160 * t, 255 - 64 * t, 255], k);
        }
        g.putImageData(im, 0, 0);
        el(four, 'circle', { cx: C[0], cy: C[1], r: S, fill: '#f5f8fc', stroke: G, 'stroke-width': 1.5 });
        path(four, ring([1, 0, 0], [0, 1, 0]), G, 1.2);
        kept.forEach(k => path(four, ring(k[0], k[1]), V, 1.2, V, .07));
        path(four, ring(R[0], R[1]), P, 2.5, V, .28); arrow(four, o, cam(R[2]), P); dot(four, ...o, 4, INK);
        q('.if-read').textContent = kept.length ? `已留下 ${kept.length} 片。原點附近疊得最密，外圍還有空隙。` : '轉動觀看方向，切面永遠垂直於它，而且一定通過原點。';
      };
      box.on = { keep: v => { if (kept.length < 40) kept.push(frame(rad(v.tilt), rad(v.az))); }, clear: () => { kept.length = 0; } };
      return draw;
    },
    crowther(q) {
      return v => {
        const s = q('[data-p=disc]'), R = 135, c = 150, km = v.N / (PI * v.D); s.replaceChildren();
        el(s, 'circle', { cx: c, cy: c, r: R, fill: '#f8fafd', stroke: G, 'stroke-width': 1.5 });
        const span = v.lim ? 100 : 180, a0 = v.lim ? -50 : -90;
        if (v.lim) [1, -1].forEach(z => path(s, [[c, c], ...Array.from({ length: 21 }, (_, i) => { const a = rad(50 + 4 * i); return [c + z * R * cos(a), c - z * R * sin(a)]; })], 'none', 0, BAD, .13));
        for (let i = 0; i < v.N; i++) { const a = rad(a0 + span * (i + .5) / v.N); line(s, c - R * cos(a), c + R * sin(a), c + R * cos(a), c - R * sin(a), N, .9); }
        const k = v.lim ? km * 1.8 : km, r = min(R, R * k / .5);
        el(s, 'circle', { cx: c, cy: c, r, fill: V, 'fill-opacity': .15, stroke: V, 'stroke-width': 2.5 });
        q('.if-read').textContent = v.lim ? '紅色楔形完全沒有資料。角度取得再密，也補不回來。' : k >= .5 ? '取樣夠密，到 Nyquist 頻率（最外圈）都補得起來。' : `最高補到 ${k.toFixed(2)} 週期/像素，解析度約 ${(1 / k).toFixed(1)} 像素。`;
      };
    },
    hardsoft(q, box) {
      const d = 64, bump = (c, w, a) => i => a * exp(-(((i - c * d) / (w * d)) ** 2) / 2), fs = [bump(.3, .05, 1), bump(.46, .025, -1), bump(.6, .07, .8), bump(.7, .015, 1.2)];
      let x = Array.from({ length: d }, (_, i) => fs.reduce((s, f) => s + f(i), 0)); const m = x.reduce((a, b) => a + b) / d; x = x.map(t => t - m); const sd = sqrt(x.reduce((a, b) => a + b * b, 0) / d); x = x.map(t => t / sd);
      let seed = 1, eps, t0;
      const make = () => { let s = seed * 7919; const u = () => { s = (s * 1103515245 + 12345) % 2147483648; return (s + .5) / 2147483648; }; u(); t0 = Math.floor(u() * d); eps = Array.from({ length: d }, () => sqrt(-2 * Math.log(u())) * cos(2 * PI * u())); };
      make(); box.on = { new: () => { seed++; make(); } };
      return v => {
        const s = q('[data-p=plot]'); s.replaceChildren();
        const y = x.map((_, i) => x[(i - t0 + d) % d] + v.s * eps[i]);
        const e = x.map((_, t) => -y.reduce((a, b, i) => a + (b - x[(i - t + d) % d]) ** 2, 0) / (2 * v.s * v.s)), mx = max(...e); let w = e.map(a => exp(a - mx)); const sw = w.reduce((a, b) => a + b); w = w.map(a => a / sw);
        const best = w.indexOf(max(...w)), hard = x.map((_, i) => y[(i + best) % d]), soft = x.map((_, i) => w.reduce((a, b, t) => a + b * y[(i + t) % d], 0));
        const X = i => 12 + 396 * i / (d - 1), plot = (z, y0, k, c, lw) => path(s, z.map((q, i) => [X(i), y0 - k * max(-6, min(6, q))]), c, lw, 'none', 1, false);
        const ky = 34 / max(3, ...y.map(abs)); plot(y, 50, ky, N, 1.6);
        const top = max(...w); w.forEach((a, i) => line(s, X(i), 190, X(i), 190 - 74 * a / top, i === best ? BAD : P, i === best ? 5 : 3.4)); line(s, 8, 190, 412, 190, G, 1.2); path(s, [[X(t0), 194], [X(t0) - 7, 206], [X(t0) + 7, 206]], 'none', 0, INK);
        const kh = 42 / max(3, ...hard.map(abs)); plot(hard, 272, kh, BAD, 1.3); plot(x, 272, kh, '#98a2b3', 3.5); plot(soft, 272, kh, V, 2.6);
        const off = min((best - t0 + d) % d, (t0 - best + d) % d);
        q('.if-read').textContent = `最大權重 ${top.toFixed(2)}。硬指派選的位移差 ${off} 格。${top > .9 ? '權重集中在一個位移，兩種做法幾乎相同。' : top < .2 ? '權重攤平了，押在一個答案上很危險。' : '好幾個位移都說得通。'}`;
      };
    }
  };
  document.querySelectorAll('.ifig').forEach(box => {
    const q = s => box.querySelector(s), draw = figs[box.dataset.fig](q, box), ins = [...box.querySelectorAll('input')];
    const go = () => { const v = {}; ins.forEach(i => { v[i.dataset.k] = i.type === 'checkbox' ? i.checked : +i.value; const o = i.parentElement.querySelector('output'); if (o) o.textContent = i.value + (box.dataset.fig === 'slice' ? '°' : ''); }); draw(v); return v; };
    ins.forEach(i => i.addEventListener('input', go));
    box.querySelectorAll('button').forEach(b => b.addEventListener('click', () => { box.on[b.dataset.b](Object.fromEntries(ins.map(i => [i.dataset.k, +i.value]))); go(); }));
    go();
  });
})();
