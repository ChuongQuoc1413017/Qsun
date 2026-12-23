/* Created on Friday Dec 25, 2026
   Notebooks of Qsun Online: text with formulas, and code cells that share their variables. They run in the Python worker */
const CDN = 'https://cdn.jsdelivr.net/npm/';
const LIBRARIES = [
  ['marked@18.0.4/lib/marked.umd.js', 'sha384-8RA8Ah4c9upJmKfg5nH01OgjZoQ3mRX+ngrKYWXQYj2dHYxFqYz8POSlii33f0wB'],
  ['dompurify@3.5.2/dist/purify.min.js', 'sha384-Zde7GXYEqivtf6MDEdlJYlSvFw8HvMuFNe97MxA/ZaALvsMNSB/+vUheqcIZyTlL'],
  ['katex@0.19.1/dist/katex.min.js', 'sha384-a1WQdjRj162i159OYq041X6I4K8NenkrI09LlPmiHg0YOb7CR+wJOraXwK9abpnE'],
  ['katex@0.19.1/dist/katex.min.css', 'sha384-WwGtaC6ywCHxA5cstpj/3+xIZvTez8dq2IcBQaXRkenHZ7FVVq1ZROtURwfbtTlG']
];
let libraries;
function loadLibraries() {
  libraries ||= Promise.all(LIBRARIES.map(([path, integrity]) => new Promise((resolve, reject) => {
    const css = path.endsWith('.css'), e = document.createElement(css ? 'link' : 'script');
    Object.assign(e, {integrity, crossOrigin: 'anonymous', onload: resolve, onerror: () => { libraries = null; reject(new Error('The text of the notebook could not be loaded. Check the connection.')); }});
    if (css) { e.rel = 'stylesheet'; e.href = CDN + path; } else e.src = CDN + path;
    document.head.append(e);
  })));
  return libraries;
}

/* markdown to safe HTML: the formulas are taken out first, because markdown would change their _ and \ */
function render(text, folder) {
  const formulas = [];
  const keep = (tex, displayMode) => `\u27e6${formulas.push(katex.renderToString(tex, {displayMode, throwOnError: false})) - 1}\u27e7`;
  const parts = text.split(/(```[\s\S]*?```|`[^`\n]*`)/);                       // code is not searched for formulas
  const source = parts.map((p, i) => i % 2 ? p : p.replace(/\$\$([\s\S]+?)\$\$/g, (_, t) => keep(t, true)).replace(/\\begin\{(equation|align)\*?\}[\s\S]+?\\end\{\1\*?\}/g, t => keep(t, true))
    .replace(/(?<![\\$])\$(?![\s$])([^$\n]*?[^\s\\$])\$(?!\d)/g, (_, t) => keep(t, false))).join('');
  const box = document.createElement('div');
  box.innerHTML = DOMPurify.sanitize(marked.parse(source));
  for (const image of box.querySelectorAll('img')) {
    const src = image.getAttribute('src') || '';
    if (folder && /^[\w.-]+$/.test(src)) image.src = folder + src;
  }
  for (const a of box.querySelectorAll('a[href]')) if (!a.getAttribute('href').startsWith('#')) { a.target = '_blank'; a.rel = 'noopener'; }
  box.innerHTML = box.innerHTML.replace(/\u27e6(\d+)\u27e7/g, (_, k) => formulas[k] ?? '');
  return box;
}

export class Notebook {
  /* run(code, output, number): run a cell; canRun(): false while another program runs; reset(): forget the variables; Output: class of the outputs; editor(area, keys, onChange) */
  constructor({element, run, reset, Output, editor, onState, canRun}) {
    Object.assign(this, {element, run, reset, Output, editor, onState, canRun});
    this.cells = [];
    this.changed = false;
    this.running = false;
  }
  async open(notebook, folder = '') {
    if (!Array.isArray(notebook?.cells)) throw new Error('This file is not a Jupyter notebook.');
    await loadLibraries();
    await this.reset();
    this.element.replaceChildren();
    this.cells = [];
    this.count = 0;
    for (const c of notebook.cells) {
      const source = Array.isArray(c.source) ? c.source.join('') : String(c.source ?? '');
      if (c.cell_type === 'code') this.add(source);
      else if (c.cell_type === 'markdown') {
        const text = render(source, folder);
        text.className = 'cell text';
        this.element.append(text);
        this.cells.push({type: 'markdown', source});
      }
    }
    this.changed = false;
    this.onState();
    this.cells.forEach(c => c.mirror?.refresh());
  }
  add(source = '', focus = false) {
    const box = document.createElement('div'), side = document.createElement('button'), area = document.createElement('textarea'), out = document.createElement('div');
    box.className = 'cell code';
    side.type = 'button';
    side.textContent = '▶';
    side.title = 'Run this cell (Shift + Enter)';
    side.setAttribute('aria-label', 'Run this cell');
    area.value = source;
    area.setAttribute('aria-label', 'Code cell');
    out.className = 'cell-output';
    box.append(side, area, out);
    this.element.append(box);
    const cell = {type: 'code', box, side, output: new this.Output(out)};
    cell.mirror = this.editor(area, {'Shift-Enter': () => { this.runCells([cell]); this._next(cell); }, 'Ctrl-Enter': () => this.runCells([cell]), 'Cmd-Enter': () => this.runCells([cell])},
      () => { this.changed = true; });
    cell.text = () => cell.mirror ? cell.mirror.getValue() : area.value;
    side.onclick = () => this.runCells([cell]);
    this.cells.push(cell);
    if (focus) { cell.mirror?.focus(); box.scrollIntoView({block: 'nearest'}); }
    return cell;
  }
  _next(cell) {
    const code = this.cells.filter(c => c.type === 'code'), next = code[code.indexOf(cell) + 1] || this.add('');
    next.mirror?.focus();
    next.box.scrollIntoView({block: 'nearest'});
  }
  runAll() { return this.runCells(this.cells.filter(c => c.type === 'code')); }
  /* the cells run one after the other, an error stops the rest */
  async runCells(cells) {
    if (this.running || !this.canRun()) return false;
    this.running = true;
    this.onState();
    let ok = true;
    for (const cell of cells) cell.side.textContent = '·';
    for (const cell of cells) {
      if (!ok) { cell.side.textContent = '▶'; continue; }
      cell.box.classList.add('running');
      cell.output.clear();
      const number = ++this.count;
      ok = await this.run(cell.text(), cell.output, number);
      cell.side.textContent = ok === null ? '▶' : `[${number}]`;
      cell.box.classList.remove('running');
      cell.box.classList.toggle('failed', ok === false);
    }
    this.running = false;
    this.onState();
    return Boolean(ok);
  }
  /* after Stop or Restart: the variables are gone */
  forget() {
    this.count = 0;
    for (const c of this.cells) if (c.type === 'code') { c.side.textContent = '▶'; c.box.classList.remove('failed'); }
  }
  toJSON() {
    const lines = s => s.split(/(?<=\n)/);
    return {cells: this.cells.map(c => c.type === 'code' ? {cell_type: 'code', execution_count: null, metadata: {}, outputs: [], source: lines(c.text())}
      : {cell_type: 'markdown', metadata: {}, source: lines(c.source)}),
      metadata: {kernelspec: {display_name: 'Python 3', language: 'python', name: 'python3'}, language_info: {name: 'python'}}, nbformat: 4, nbformat_minor: 4};
  }
}
