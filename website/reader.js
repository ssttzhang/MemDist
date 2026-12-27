/* Progressive repository-file reader. Optional globals: MD_FILES and MD_DOCS. */
(() => {
  'use strict';
  if (!window.HTMLDialogElement || !HTMLDialogElement.prototype.showModal) return;
  const root = readerRoot;
  const labels = () => document.documentElement.lang.toLowerCase().startsWith('zh') ? { back: '上一篇', next: '下一篇', close: '关闭阅读器', download:'下载原文件', original: '打开原文件', loading: '正在读取…', error: '无法读取文件，请打开原文件。', reader: '项目文件阅读器', line: '行' } : { back: 'Previous file', next: 'Next file', close: 'Close reader', download:'Download source', original: 'Open original file', loading: 'Loading…', error: 'Unable to load this file. Open the original file instead.', reader: 'Project file reader', line: 'Line' };
  let t=labels(), downloadURL;
  document.addEventListener('languagechange', () => {
    t=labels();
    dialog?.remove(); dialog=undefined;
  });
  const extensions = /\.(?:md|markdown|py|yaml|yml|sh|toml|json|txt|ini|cfg|css|js|tex|csv)$/i;
  const own = (map, key) => map && Object.prototype.hasOwnProperty.call(map, key) && typeof map[key] === 'string';
  const files = () => window.MD_FILES;
  const docs = () => window.MD_DOCS;
  function identify(href) {
    try {
      const url = new URL(href, location.href);
      if (url.origin !== root.origin || url.host !== root.host || url.protocol !== root.protocol || !url.pathname.startsWith(root.pathname) || url.search) return null;
      const key = decodeURIComponent(url.pathname.slice(root.pathname.length));
      if (!key || key.split('/').some(part => part === '..' || part === '.' || part.includes('\\')) || (!extensions.test(key) && !own(files(), key))) return null;
      if (!['http:', 'https:', 'file:'].includes(url.protocol)) return null;
      if (url.origin !== location.origin && !own(files(), key) && !own(docs(), key)) return null;
      return { url, key, markdown: /\.(?:md|markdown)$/i.test(key) };
    } catch { return null; }
  }
  let dialog, content, title, previous, next, original, status, opener;
  let entries = [], cursor = -1, revision = 0, request;
  function button(label, action) {
    const el = document.createElement('button');
    el.type = 'button'; el.textContent = label; el.addEventListener('click', action);
    return el;
  }
  function setup() {
    if (dialog) return;
    dialog = document.createElement('dialog');
    dialog.className = 'md-reader'; dialog.setAttribute('aria-label', t.reader);
    const header = document.createElement('header'); header.className = 'md-reader-header';
    title = document.createElement('strong'); title.className = 'md-reader-title';
    const close = button('×', () => dialog.close()); close.setAttribute('aria-label', t.close); close.title = t.close;
    header.append(title, close);
    const nav = document.createElement('nav'); nav.className = 'md-reader-nav'; nav.setAttribute('aria-label', t.reader);
    previous = button('←', () => move(-1)); previous.setAttribute('aria-label', t.back); previous.title = t.back;
    next = button('→', () => move(1)); next.setAttribute('aria-label', t.next); next.title = t.next;
    original = document.createElement('a'); original.textContent = t.original; original.dataset.mdReaderOriginal = 'true';
    nav.append(previous, next, original);
    status = document.createElement('p'); status.className = 'md-reader-status'; status.setAttribute('role', 'status');
    content = document.createElement('div'); content.className = 'md-reader-content'; content.tabIndex = 0;
    dialog.append(header, nav, status, content); document.body.append(dialog);
    dialog.addEventListener('close', () => {
      ++revision; request?.abort();
      if(downloadURL) URL.revokeObjectURL(downloadURL);
      if (opener?.isConnected) opener.focus({ preventScroll: true });
    });
    dialog.addEventListener('click', event => { if (event.target === dialog) {
      const r = dialog.getBoundingClientRect();
      if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) dialog.close();
    }});
  }
  function saveScroll() { if (entries[cursor]) entries[cursor].scroll = content.scrollTop; }
  function move(delta) {
    if (cursor + delta < 0 || cursor + delta >= entries.length) return;
    saveScroll(); cursor += delta; render(entries[cursor]);
  }
  function open(file, anchor) {
    setup();
    if (!dialog.open) { opener = anchor; entries = []; cursor = -1; dialog.showModal(); }
    saveScroll(); entries.splice(cursor + 1); entries.push({ ...file, scroll: 0 }); cursor++;
    render(entries[cursor]);
  }
  function position(entry) {
    const hash = entry.url.hash;
    const range = /^#L(\d+)(?:-L?(\d+))?$/i.exec(hash);
    if (range && !entry.markdown) {
      const start = Number(range[1]), end = Number(range[2] || range[1]);
      content.querySelectorAll('[data-line]').forEach(row => row.classList.toggle('md-reader-selected', Number(row.dataset.line) >= start && Number(row.dataset.line) <= end));
      const target = content.querySelector(`[data-line="${start}"]`);
      if (target) content.scrollTop = target.offsetTop - content.offsetTop - 24;
    } else if (hash) {
      let id; try { id = decodeURIComponent(hash.slice(1)); } catch { return; }
      const target = Array.from(content.querySelectorAll('[id]')).find(el => el.id === id);
      if (target) content.scrollTop = target.offsetTop - content.offsetTop - 16;
    }
    if (entry.scroll) content.scrollTop = entry.scroll;
  }
  async function render(entry) {
    const ticket = ++revision;
    request?.abort(); request = new AbortController();
    title.textContent = entry.key; content.setAttribute('aria-label', entry.key); original.href = entry.url.href;
    if (downloadURL) URL.revokeObjectURL(downloadURL);
    if (own(files(),entry.key)) {
      downloadURL=URL.createObjectURL(new Blob([files()[entry.key]],{type:'text/plain;charset=utf-8'}));
      original.href=downloadURL;
      original.download=entry.key.split('/').pop();
      original.textContent=t.download;
    } else {
      original.removeAttribute('download'); original.textContent=t.original;
    }
    previous.disabled = cursor === 0; next.disabled = cursor === entries.length - 1;
    content.replaceChildren(); content.scrollTop = 0; content.setAttribute('aria-busy', 'true');
    status.textContent = t.loading; status.hidden = false;
    try {
      if (entry.markdown && own(docs(), entry.key)) {
        content.className = 'md-reader-content md-reader-document';
        content.innerHTML = docs()[entry.key]; // Trusted, pre-generated HTML supplied by the host page.
        content.querySelectorAll('a[href], img[src]').forEach(el => {
          const attr = el.tagName === 'A' ? 'href' : 'src';
          try {
            const url = new URL(el.getAttribute(attr), entry.url);
            if (['http:', 'https:', 'file:'].includes(url.protocol)) el.setAttribute(attr, url.href);
            else if (url.protocol !== 'mailto:' || attr !== 'href') el.removeAttribute(attr);
          } catch { el.removeAttribute(attr); }
        });
      } else {
        let source;
        if (own(files(), entry.key)) source = files()[entry.key];
        else {
          const url = new URL(entry.url); url.hash = '';
          const response = await fetch(url, { signal: request.signal, credentials: 'same-origin' });
          if (!response.ok) throw new Error('HTTP ' + response.status);
          source = await response.text();
        }
        if (ticket !== revision) return;
        content.className = 'md-reader-content md-reader-source';
        const pre = document.createElement('pre'), code = document.createElement('code');
        source.replace(/\r\n/g, '\n').split('\n').forEach((line, index) => {
          const row = document.createElement('span'); row.className = 'md-reader-line'; row.dataset.line = String(index + 1);
          const number = document.createElement('button'); number.type = 'button'; number.className = 'md-reader-number';
          number.textContent = String(index + 1); number.setAttribute('aria-label', `${t.line} ${index + 1}`);
          number.addEventListener('click', () => {
            entry.url.hash = 'L' + (index + 1); entry.scroll = 0; if(!original.download)original.href = entry.url.href; position(entry);
          });
          const text = document.createElement('span'); text.textContent = line + '\n'; row.append(number, text); code.append(row);
        });
        pre.append(code); content.append(pre);
      }
      if (ticket !== revision) return;
      status.hidden = true; position(entry); content.focus({ preventScroll: true });
    } catch (error) {
      if (ticket === revision && error.name !== 'AbortError') status.textContent = t.error;
    } finally { if (ticket === revision) content.removeAttribute('aria-busy'); }
  }
  document.addEventListener('click', event => {
    const anchor = event.target.closest?.('a[href]');
    if (!anchor || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || anchor.hasAttribute('download') || anchor.target && anchor.target !== '_self' || anchor.dataset.mdReaderOriginal) return;
    const href = anchor.getAttribute('href');
    if (!href || href.startsWith('#')) return;
    const file = identify(href);
    if (!file || (event.defaultPrevented && !own(files(), file.key))) return;
    const route = file.markdown && guideRoute(file.key, file.url.hash);
    if (route) {
      event.preventDefault();
      if (dialog?.open) dialog.close();
      openGuide(route);
      return;
    }
    event.preventDefault(); open(file, anchor);
  });
})();
