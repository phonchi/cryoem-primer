(() => {
  const side = document.getElementById('side'), menu = document.getElementById('menu');
  const setMenu = on => { side.classList.toggle('on', on); menu.setAttribute('aria-expanded', on); menu.textContent = on ? '關閉' : '目錄'; };
  menu.addEventListener('click', () => setMenu(!side.classList.contains('on')));
  document.addEventListener('keydown', e => { if (e.key === 'Escape') setMenu(false); });
  document.getElementById('main').addEventListener('click', () => { if (side.classList.contains('on')) setMenu(false); });
  const cur = side.querySelector('[aria-current]');
  if (cur) side.scrollTop = Math.max(0, cur.offsetTop - side.clientHeight / 2);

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
