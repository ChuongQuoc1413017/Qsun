/* Created on Thursday Dec 24, 2026
   Circuit composer of Qsun Online: the circuit, its drawing and its editing. The simulation is done by Qsun (app.js).
   circuit = {n, ops: [{gate, qubits, angle, col}]}, angle = text such as 'pi/2' */
export const MAX_QUBITS = 10;
const MAX_COLUMNS = 120;
const ONE = ['qubit'], CONTROLLED = ['control', 'target'], PAIR = ['first qubit', 'second qubit'];
/* label: text in the box; kind: colour; roles: qubits in the order of the Qsun function; controls: how many are controls */
export const GATES = {
  H: {label: 'H', kind: 'mix', roles: ONE, help: 'Hadamard: equal superposition'},
  X: {label: 'X', kind: 'pauli', roles: ONE, help: 'Pauli X: bit flip'},
  Y: {label: 'Y', kind: 'pauli', roles: ONE, help: 'Pauli Y'},
  Z: {label: 'Z', kind: 'pauli', roles: ONE, help: 'Pauli Z: phase flip'},
  S: {label: 'S', kind: 'phase', roles: ONE, help: 'Phase of pi/2 on |1>'},
  T: {label: 'T', kind: 'phase', roles: ONE, help: 'Phase of pi/4 on |1>'},
  Xsquare: {label: '√X', kind: 'mix', roles: ONE, help: 'Square root of X'},
  RX: {label: 'RX', kind: 'turn', roles: ONE, angle: true, help: 'Rotation around the x axis'},
  RY: {label: 'RY', kind: 'turn', roles: ONE, angle: true, help: 'Rotation around the y axis'},
  RZ: {label: 'RZ', kind: 'turn', roles: ONE, angle: true, help: 'Rotation around the z axis'},
  Phase: {label: 'P', kind: 'phase', roles: ONE, angle: true, help: 'Phase on |1>'},
  CNOT: {label: 'CNOT', kind: 'pauli', roles: CONTROLLED, controls: 1, symbol: 'xor', help: 'Flips the target if the control is |1>'},
  CPhase: {label: 'CP', box: 'P', kind: 'phase', roles: CONTROLLED, controls: 1, angle: true, help: 'Phase on |11>; pi gives CZ'},
  CRX: {label: 'CRX', box: 'RX', kind: 'turn', roles: CONTROLLED, controls: 1, angle: true, help: 'Controlled RX'},
  CRY: {label: 'CRY', box: 'RY', kind: 'turn', roles: CONTROLLED, controls: 1, angle: true, help: 'Controlled RY'},
  CRZ: {label: 'CRZ', box: 'RZ', kind: 'turn', roles: CONTROLLED, controls: 1, angle: true, help: 'Controlled RZ'},
  SWAP: {label: 'SWAP', kind: 'pauli', roles: PAIR, controls: 0, symbol: 'swap', help: 'Exchanges two qubits'},
  ISWAP: {label: 'iSWAP', box: 'iSW', kind: 'mix', roles: PAIR, controls: 0, help: 'SWAP with a phase i'},
  CCNOT: {label: 'CCNOT', kind: 'pauli', roles: ['first control', 'second control', 'target'], controls: 2, symbol: 'xor', help: 'Toffoli gate'},
  CSWAP: {label: 'CSWAP', kind: 'pauli', roles: ['control', 'first qubit', 'second qubit'], controls: 1, symbol: 'swap', help: 'Fredkin gate'}
};

/* value of an angle: numbers, pi, + - * / and parentheses; NaN when it is not valid */
export function angleValue(text) {
  const tokens = String(text).replace(/π/g, 'pi').match(/\d+\.?\d*(?:e[+-]?\d+)?|\.\d+|pi|[-+*/()]|\S/gi) || [];
  let i = 0;
  const factor = () => {
    const t = tokens[i++];
    if (t === '-') return -factor();
    if (t === '+') return factor();
    if (t === '(') { const v = sum(); return tokens[i++] === ')' ? v : NaN; }
    return /^pi$/i.test(t) ? Math.PI : /^[\d.]/.test(t || '') ? Number(t) : NaN;
  };
  const product = () => {
    let v = factor();
    while (tokens[i] === '*' || tokens[i] === '/') v = tokens[i++] === '*' ? v * factor() : v / factor();
    return v;
  };
  const sum = () => {
    let v = product();
    while (tokens[i] === '+' || tokens[i] === '-') v = tokens[i++] === '+' ? v + product() : v - product();
    return v;
  };
  const value = sum();
  return i === tokens.length && Number.isFinite(value) ? value : NaN;
}

const span = op => [Math.min(...op.qubits), Math.max(...op.qubits)];
const overlap = (a, b) => { const [p, q] = span(a), [r, s] = span(b); return p <= s && r <= q; };
const ordered = ops => [...ops].sort((a, b) => a.col - b.col);

export const columnsOf = circuit => [...new Set(circuit.ops.map(o => o.col))].sort((a, b) => a - b);

/* a circuit from a link or from the memory of the browser, or null: nothing in it is trusted */
export function checkCircuit(data) {
  const n = data?.n;
  if (!Number.isInteger(n) || n < 1 || n > MAX_QUBITS || !Array.isArray(data.ops) || data.ops.length > 600) return null;
  const ops = [];
  for (const op of data.ops) {
    const gate = Object.hasOwn(GATES, op?.gate) ? GATES[op.gate] : null;
    if (!gate || !Array.isArray(op.qubits) || op.qubits.length !== gate.roles.length || new Set(op.qubits).size !== op.qubits.length
        || !op.qubits.every(q => Number.isInteger(q) && q >= 0 && q < n) || !Number.isInteger(op.col) || op.col < 0 || op.col >= MAX_COLUMNS
        || (gate.angle && Number.isNaN(angleValue(op.angle)))) return null;
    const clean = {gate: op.gate, qubits: [...op.qubits], col: op.col, ...(gate.angle ? {angle: String(op.angle)} : {})};
    if (ops.some(o => o.col === clean.col && overlap(o, clean))) return null;
    ops.push(clean);
  }
  return {n, ops};
}

/* list of [gate, qubits, angle] placed as far left as possible */
export function circuitOf(n, list) {
  const level = Array(n).fill(0);
  return {n, ops: list.map(([gate, qubits, angle]) => {
    const op = {gate, qubits, col: 0, ...(angle === undefined ? {} : {angle})}, [a, b] = span(op);
    op.col = Math.max(...level.slice(a, b + 1));
    level.fill(op.col + 1, a, b + 1);
    return op;
  })};
}

export const inOrder = circuit => ordered(circuit.ops);
export const request = circuit => ordered(circuit.ops).map(o => [o.gate, o.qubits, GATES[o.gate].angle ? angleValue(o.angle) : null]);

/* the Qsun program of the circuit */
export function pythonCode(circuit, {shots, noise, channel, readout, observable}) {
  const ops = ordered(circuit.ops), used = Object.keys(GATES).filter(g => ops.some(o => o.gate === g));
  const angle = o => String(o.angle).trim().replace(/π/g, 'pi').replace(/pi/gi, 'np.pi');
  const valid = observable.length === circuit.n && /^[IXYZ]+$/.test(observable);
  const lines = [], noisy = noise > 0 || readout > 0;
  if (ops.some(o => /pi|π/i.test(o.angle || ''))) lines.push('import numpy as np');
  lines.push('from Qsun.Qcircuit import Qubit');
  if (used.length) lines.push(`from Qsun.Qgates import ${used.join(', ')}`);
  const meas = [...(shots && !noisy ? ['measure_all'] : []), ...(valid && !noisy ? ['pauli_string_expectation'] : [])];
  if (meas.length) lines.push(`from Qsun.Qmeas import ${meas.join(', ')}`);
  if (noisy) lines.push(`from Qsun.Qnoise import NoiseModel, ${[...(noise ? [channel] : []), 'density_matrix'].sort().join(', ')}`);
  lines.push('', `circuit = Qubit(${circuit.n})`);
  for (const o of ops) lines.push(`${o.gate}(circuit, ${o.qubits.join(', ')}${GATES[o.gate].angle ? ', ' + angle(o) : ''})`);
  lines.push('', 'circuit.visual_circuit()');
  const state = noisy ? 'rho' : 'circuit';
  if (noisy) lines.push('model = NoiseModel()');
  if (noise) lines.push(`model.add_all_qubit_error(${channel}(${noise}), ['all'])      # after every gate`);
  if (readout) lines.push(`model.add_readout_error(${readout})`);
  if (noisy) lines.push('rho = density_matrix(circuit, model)');
  lines.push(`print(${state}.probabilities().round(4))`);
  if (shots) lines.push(noisy ? `print(rho.sample(${shots}${readout ? ', model' : ''}))` : `print(measure_all(circuit, ${shots}))`);
  if (valid) lines.push(noisy ? `print(rho.expectation('${observable}'))` : `print(pauli_string_expectation(circuit, '${observable}'))`);
  return lines.join('\n') + '\n';
}

/* ------------------------------------------------------------------ drawing and editing */
const COL = 58, ROW = 54, LEFT = 46, TOP = 8, BOX = 38;
const X = col => LEFT + 12 + (col + 0.5) * COL, Y = q => TOP + (q + 0.5) * ROW;
const pretty = angle => String(angle).replace(/\s/g, '').replace(/pi/gi, 'π').replace(/\*?π/g, 'π').replace(/(\d\.\d\d)\d+/g, '$1');

function gateSvg(op, extra = '', style = '') {
  const gate = GATES[op.gate], x = X(op.col), [a, b] = span(op), controls = op.qubits.slice(0, gate.controls || 0);
  const targets = op.qubits.slice(gate.controls || 0);
  let s = `<g class="gate ${gate.kind} ${extra}" data-col="${op.col}"${style}>`;
  if (b > a) s += `<line class="link" x1="${x}" x2="${x}" y1="${Y(a)}" y2="${Y(b)}"/>`;
  for (const q of controls) s += `<circle class="dot" cx="${x}" cy="${Y(q)}" r="6"/>`;
  for (const q of targets) {
    const y = Y(q);
    if (gate.symbol === 'xor') s += `<circle class="xor" cx="${x}" cy="${y}" r="14"/><path class="plus" d="M${x} ${y - 8}v16M${x - 8} ${y}h16"/>`;
    else if (gate.symbol === 'swap') s += `<rect class="pad" x="${x - 12}" y="${y - 12}" width="24" height="24"/><path class="cross" d="M${x - 8} ${y - 8}l16 16M${x - 8} ${y + 8}l16 -16"/>`;
    else {
      const w = gate.angle ? 48 : BOX;
      s += `<rect class="box" x="${x - w/2}" y="${y - BOX/2}" width="${w}" height="${BOX}" rx="5"/>`;
      s += `<text x="${x}" y="${y + (gate.angle ? -3 : 5)}">${gate.box || gate.label}</text>`;
      if (gate.angle) {
        const label = pretty(op.angle).replace(/[<&>]/g, '');
        s += `<text class="angle" x="${x}" y="${y + 12}">${label.length > 8 ? label.slice(0, 7) + '…' : label}</text>`;
      }
    }
  }
  return s + '</g>';
}

export class Composer {
  constructor({canvas, palette, inspector, onChange, onSweep}) {
    Object.assign(this, {canvas, palette, inspector, onChange, onSweep});
    this.circuit = {n: 3, ops: []};
    this.past = [];
    this.future = [];
    this.armed = null;            // gate chosen in the palette
    this.pending = null;          // gate with several qubits, some of them still to choose
    this.selected = null;         // gate being edited
    this.cursor = null;           // cell under the pointer or of the keyboard
    this.message = '';
    this.step = null;             // number of columns simulated, null: all of them
    this.motion = null;           // position of the player while it moves, 2.5: in the middle of the third column
    this.fresh = null;            // {op or null for all, start}: gates that appear with an animation
    canvas.innerHTML = '<svg tabindex="0" role="application"></svg>';          // one element for ever: it keeps the focus and the clicks
    this.svg = canvas.firstChild;
    this._palette();
    this._events();
    this.draw();
  }

  /* ---- changes of the circuit */
  load(circuit, remember = true) {
    if (remember) this._remember();
    this.circuit = structuredClone(circuit);
    this._reset();
    this.fresh = {op: null, start: performance.now()};
    this._changed();
  }
  _reset() { this.pending = this.selected = null; this.message = ''; }
  _remember() {
    this.past.push(structuredClone(this.circuit));
    if (this.past.length > 100) this.past.shift();
    this.future = [];
  }
  _changed() { this.step = this.motion = null; this.draw(); this.onChange(this.circuit); }
  get steps() { return columnsOf(this.circuit).length; }
  /* the player rests after a number of columns: simulate only these */
  rest(step) {
    this.motion = null;
    this.step = step === this.steps ? null : step;
    this._marks();
  }
  /* the player moves: only the line and the classes of the gates change, nothing is drawn again */
  follow(position) { this.motion = position; this._marks(); }
  _marks() {
    const columns = columnsOf(this.circuit), at = this.motion ?? this.step, shown = at !== null && columns.length > 0;
    const [line, trace] = [this.svg.querySelector('.now'), this.svg.querySelector('.trace')];
    line.style.display = trace.style.display = shown ? '' : 'none';
    const done = shown ? Math.floor(at) : Infinity, active = this.motion !== null && at > done ? done : -1;
    if (this._marked !== `${done} ${active}`) {
      this._marked = `${done} ${active}`;
      const index = new Map(columns.map((c, i) => [String(c), i]));
      this.svg.querySelectorAll('.gate[data-col]:not(.ghost)').forEach(g => {
        const i = index.get(g.dataset.col);
        g.classList.toggle('later', i >= done && i !== active);
        g.classList.toggle('active', i === active);
      });
    }
    if (!shown) return;
    const edge = k => k ? X(columns[k - 1]) + COL/2 : X(columns[0]) - COL/2, k = Math.min(columns.length, done);
    const x = edge(k) + (at - k)*(edge(Math.min(columns.length, k + 1)) - edge(k));
    line.setAttribute('transform', `translate(${x.toFixed(1)} 0)`);
    trace.setAttribute('transform', `translate(${LEFT - 8} 0) scale(${(x - LEFT + 8).toFixed(1)} 1)`);
    // a long circuit scrolls with the line
    const view = this.canvas, now = performance.now();
    if (this.motion !== null && view.scrollWidth > view.clientWidth && now - (this._scrolled || 0) > 400 && (x > view.scrollLeft + 0.8*view.clientWidth || x < view.scrollLeft + 0.1*view.clientWidth)) {
      this._scrolled = now;
      view.scrollTo({left: x - 0.35*view.clientWidth, behavior: 'smooth'});
    }
  }
  /* the circuit up to the current step */
  get visible() {
    if (this.step === null) return this.circuit;
    const columns = columnsOf(this.circuit).slice(0, this.step);
    return {n: this.circuit.n, ops: this.circuit.ops.filter(o => columns.includes(o.col))};
  }
  setAngle(op, angle) {
    if (!this.circuit.ops.includes(op)) return;
    this._remember();
    op.angle = angle;
    this._shown = null;
    this.selected = op;
    this._changed();
  }
  /* the drawing as an SVG file: the colours of the page are written into it */
  svgFile() {
    this.selected = this.pending = this.armed = this.fresh = null;
    this.draw();
    const copy = this.svg.cloneNode(true), from = this.svg.querySelectorAll('*'), to = copy.querySelectorAll('*');
    from.forEach((e, i) => {
      const style = getComputedStyle(e);
      for (const p of ['fill', 'stroke', 'stroke-width', 'stroke-linecap', 'font-family', 'font-size', 'font-weight', 'text-anchor', 'opacity']) to[i].setAttribute(p, style.getPropertyValue(p));
      to[i].removeAttribute('class');
      to[i].removeAttribute('data-col');
      if (style.display === 'none') to[i].setAttribute('display', 'none');
      to[i].removeAttribute('style');
    });
    // only as wide as the circuit
    const width = Math.round(LEFT + 24 + (this._width() + 0.4)*COL), height = Number(this.svg.getAttribute('height'));
    for (const a of ['tabindex', 'role', 'style']) copy.removeAttribute(a);
    copy.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    copy.setAttribute('width', width);
    copy.setAttribute('viewBox', `0 0 ${width} ${height}`);
    return new XMLSerializer().serializeToString(copy);
  }
  _travel(from, to) {
    if (!from.length) return;
    to.push(this.circuit);
    this.circuit = from.pop();
    this._reset();
    this._changed();
  }
  undo() { this._travel(this.past, this.future); }
  redo() { this._travel(this.future, this.past); }
  clear() { this.load({n: this.circuit.n, ops: []}); }
  setQubits(n) {
    if (n < 1 || n > MAX_QUBITS || n === this.circuit.n) return;
    this.load({n, ops: this.circuit.ops.filter(o => Math.max(...o.qubits) < n)});
    if (GATES[this.armed]?.roles.length > n) this.arm(null);
  }
  /* put op in its column; when other gates are in the way, a new column is opened after them */
  _insert(op) {
    const ops = this.circuit.ops;
    if (ops.some(o => o !== op && o.col === op.col && overlap(o, op))) {
      ops.forEach(o => { if (o !== op && o.col > op.col) o.col++; });
      op.col++;
    }
    if (!ops.includes(op)) ops.push(op);
  }
  remove(op = this.selected) {
    if (!op) return;
    this._remember();
    this.circuit.ops = this.circuit.ops.filter(o => o !== op);
    this._reset();
    this._changed();
  }
  arm(name) {
    this.armed = this.armed === name ? null : name;
    this._reset();
    this.draw();
  }

  /* ---- a click (or Enter) on the cell of a column and a qubit */
  at(col, q) { return this.circuit.ops.find(o => o.col === col && span(o)[0] <= q && q <= span(o)[1]); }
  press(col, q, name = this.armed) {
    this.message = '';
    if (this.pending) {
      const p = this.pending;
      if (p.qubits.includes(q)) { this.pending = null; this.draw(); return; }
      p.qubits.push(q);
      if (p.qubits.length === GATES[p.gate].roles.length) this._place(p);
      this.draw();
      return;
    }
    const there = this.at(col, q);
    if (there) { this.selected = there; this.armed = null; this.draw(); return; }
    this.selected = null;
    if (name) {
      const op = {gate: name, qubits: [q], col, ...(GATES[name].angle ? {angle: 'pi/2'} : {})};
      if (GATES[name].roles.length > 1) this.pending = op; else this._place(op);
    }
    this.draw();
  }
  _place(op) {
    this.pending = null;
    if (this.circuit.ops.length >= 600 || this._width() >= MAX_COLUMNS - 2) { this.message = 'This circuit is as long as the composer allows. Continue in the Python editor.'; return; }
    this._remember();
    this._insert(op);
    this.selected = op;
    this.fresh = {op, start: performance.now()};
    this._changed();
  }
  move(op, dcol, dq) {
    const [a, b] = span(op), col = Math.max(0, op.col + dcol);
    if ((!dcol && !dq) || a + dq < 0 || b + dq >= this.circuit.n || col >= MAX_COLUMNS - 1) return;
    this._remember();
    op.col = col;
    op.qubits = op.qubits.map(q => q + dq);
    this._insert(op);
    this.selected = op;
    this._changed();
  }

  /* ---- drawing */
  _width() { return this.circuit.ops.reduce((m, o) => Math.max(m, o.col + 1), 0); }
  draw() {
    const {n, ops} = this.circuit;
    const columns = Math.max(this._width() + 2, Math.floor((this.canvas.clientWidth - LEFT - 24)/COL), 6);
    const width = LEFT + 24 + columns*COL, height = 2*TOP + n*ROW;
    let s = '';
    for (let q = 0; q < n; q++) s += `<text class="name" x="6" y="${Y(q) + 5}">q${q}</text><line class="wire" x1="${LEFT - 8}" x2="${width}" y1="${Y(q)}" y2="${Y(q)}"/>`;
    s += `<path class="trace" d="${Array.from({length: n}, (_, q) => `M0 ${Y(q)}H1`).join('')}"/>`;
    const c = this.cursor, p = this.pending;
    if (c && !this.dragging?.op && (this.armed || p || this.dragging || this.keyboard) && !(this.at(c.col, c.q) && !p)) {
      const gate = this.dragging?.name || this.armed;
      if (p) {
        const qubits = [...new Set([...p.qubits, c.q])];
        s += `<line class="hint" x1="${X(p.col)}" x2="${X(p.col)}" y1="${Y(Math.min(...qubits))}" y2="${Y(Math.max(...qubits))}"/><circle class="hint-dot" cx="${X(p.col)}" cy="${Y(c.q)}" r="8"/>`;
      } else if (gate && GATES[gate].roles.length === 1) s += gateSvg({gate, qubits: [c.q], col: c.col, angle: 'pi/2'}, 'ghost');
      else s += `<rect class="hint-box" x="${X(c.col) - BOX/2}" y="${Y(c.q) - BOX/2}" width="${BOX}" height="${BOX}" rx="5"/>`;
    }
    if (p) for (const q of p.qubits) s += `<circle class="hint-dot full" cx="${X(p.col)}" cy="${Y(q)}" r="8"/>`;
    const age = this.fresh ? performance.now() - this.fresh.start : Infinity;
    if (age > 800) this.fresh = null;
    const appears = o => this.fresh && (!this.fresh.op || this.fresh.op === o);
    for (const o of ops) {
      if (o === this.selected) { const [a, b] = span(o); s += `<rect class="selected" x="${X(o.col) - COL/2 + 1}" y="${Y(a) - ROW/2 + 2}" width="${COL - 2}" height="${(b - a + 1)*ROW - 4}" rx="7"/>`; }
      s += gateSvg(o, o === this.dragging?.op ? 'ghost' : appears(o) ? 'fresh' : '', appears(o) ? ` style="animation-delay:${Math.round((this.fresh.op ? 0 : Math.min(400, 25*o.col)) - age)}ms"` : '');
    }
    s += `<line class="now" y1="2" y2="${height - 2}"/>`;
    if (this.dragging?.op && c) {
      const o = this.dragging.op, dq = c.q - this.dragging.q, [a, b] = span(o);
      if (a + dq >= 0 && b + dq < n) s += gateSvg({...o, col: Math.max(0, o.col + c.col - this.dragging.col), qubits: o.qubits.map(q => q + dq)});
    }
    const list = ordered(ops).map(o => `${o.gate}${o.angle ? '(' + o.angle + ')' : ''} on ${o.qubits.join(', ')}`).join('; ');
    this.svg.setAttribute('width', width);
    this.svg.setAttribute('height', height);
    this.svg.setAttribute('aria-label', `Circuit with ${n} qubits. ${list || 'No gates yet'}. Arrow keys move, Enter places or selects, Delete removes.`);
    this.svg.innerHTML = s;
    this._marked = '';
    this._marks();
    this.palette.querySelectorAll('button').forEach(b => {
      b.setAttribute('aria-pressed', b.dataset.gate === this.armed);
      b.disabled = GATES[b.dataset.gate].roles.length > n;
    });
    this._inspect();
  }

  /* line under the circuit: what to do next, or the settings of the selected gate */
  _inspect() {
    const box = this.inspector, op = this.selected;
    if (op && box.dataset.gate === op.gate && this._shown === op && box.contains(document.activeElement)) return;     // do not disturb typing
    this._shown = op;
    box.dataset.gate = op?.gate || '';
    box.replaceChildren();
    const add = (tag, properties, parent = box) => { const e = Object.assign(document.createElement(tag), properties); parent.append(e); return e; };
    if (!op) {
      const p = this.pending;
      add('p', {textContent: this.message || (p ? `${GATES[p.gate].label}: now click the ${GATES[p.gate].roles[p.qubits.length]} on another wire. Esc cancels.`
        : this.armed ? `${GATES[this.armed].help}. Click a wire to place the ${GATES[this.armed].roles[0]}.`
        : this.circuit.ops.length ? 'Click a gate to edit it, or drag it to move it.' : 'Choose a gate, then click a wire. You can also drag gates onto the wires.')});
      return;
    }
    const gate = GATES[op.gate];
    add('strong', {textContent: gate.label, title: gate.help});
    gate.roles.forEach((role, i) => {
      const label = add('label', {textContent: role[0].toUpperCase() + role.slice(1) + ' '});
      const select = add('select', {}, label);
      for (let q = 0; q < this.circuit.n; q++) add('option', {value: q, textContent: 'q' + q, selected: op.qubits[i] === q}, select);
      select.onchange = () => {
        this._remember();
        const q = Number(select.value), j = op.qubits.indexOf(q);
        if (j >= 0) op.qubits[j] = op.qubits[i];                  // the two qubits change places
        op.qubits[i] = q;
        this._insert(op);
        this._shown = null;
        select.blur();
        this._changed();
      };
    });
    if (gate.angle) {
      const label = add('label', {textContent: 'Angle '}), text = add('input', {type: 'text', className: 'angle', value: op.angle, spellcheck: false, autocomplete: 'off'}, label);
      const slider = add('input', {type: 'range', min: -6.28, max: 6.28, step: 0.01, value: angleValue(op.angle), ariaLabel: 'Angle in radians'});
      let remembered = false;
      const set = value => {
        if (!remembered) { this._remember(); remembered = true; }          // one step of undo for one edit
        op.angle = value;
        this._changed();
      };
      text.oninput = () => {
        const value = angleValue(text.value), ok = !Number.isNaN(value);
        text.setAttribute('aria-invalid', !ok);
        text.title = ok ? '' : 'Write a number or an expression such as pi/4 or 3*pi/2';
        if (ok) { slider.value = value; set(text.value.trim()); }
      };
      slider.oninput = () => { text.value = Number(slider.value).toFixed(2); text.setAttribute('aria-invalid', false); set(text.value); };
      add('button', {type: 'button', textContent: 'Plot against angle', onclick: () => this.onSweep(op)});
      text.onchange = slider.onchange = () => { remembered = false; };
    }
    add('button', {type: 'button', className: 'quiet', textContent: 'Remove', onclick: () => this.remove(op)});
  }

  /* ---- pointer and keyboard */
  _palette() {
    for (const [name, gate] of Object.entries(GATES)) {
      const b = Object.assign(document.createElement('button'), {type: 'button', textContent: gate.label, title: gate.help, className: gate.kind});
      b.dataset.gate = name;
      b.setAttribute('aria-pressed', false);
      b.onclick = () => { if (!this.justDragged) this.arm(name); };
      b.onpointerdown = e => this._drag(e, {name});
      this.palette.append(b);
    }
  }
  _cell(e) {
    const r = this.svg.getBoundingClientRect(), v = this.canvas.getBoundingClientRect();
    const col = Math.floor((e.clientX - r.left - LEFT - 12)/COL), q = Math.floor((e.clientY - r.top - TOP)/ROW);
    const inside = e.clientX >= v.left && e.clientX <= v.right && e.clientY >= v.top && e.clientY <= v.bottom;
    return inside && q >= 0 && q < this.circuit.n && col >= -1 ? {col: Math.max(0, col), q} : null;
  }
  _drag(start, what) {
    if (start.button) return;
    let active = false;
    const move = e => {
      if (!active && Math.hypot(e.clientX - start.clientX, e.clientY - start.clientY) < 7) return;
      if (!active) { active = true; this._reset(); this.armed = null; this.dragging = what; document.body.classList.add('dragging'); }
      this.cursor = this._cell(e);
      this.draw();
    };
    const end = e => {
      removeEventListener('pointermove', move);
      removeEventListener('pointerup', end);
      removeEventListener('pointercancel', end);
      if (!active) return;
      this.dragging = null;
      document.body.classList.remove('dragging');
      this.justDragged = true;                                 // the click that follows is not a click
      const cell = e.type === 'pointerup' && this._cell(e);
      if (cell && what.op) this.move(what.op, cell.col - what.col, cell.q - what.q);
      else if (cell && what.name) {
        // a gate dropped on another one goes to a new column
        if (this.at(cell.col, cell.q) && GATES[what.name].roles.length === 1) this._place({gate: what.name, qubits: [cell.q], col: cell.col, ...(GATES[what.name].angle ? {angle: 'pi/2'} : {})});
        else this.press(cell.col, cell.q, what.name);
      }
      this.draw();
    };
    addEventListener('pointermove', move);
    addEventListener('pointerup', end);
    addEventListener('pointercancel', end);
  }
  _events() {
    const c = this.canvas;
    addEventListener('pointerdown', () => { this.justDragged = false; }, true);
    addEventListener('keydown', () => { this.justDragged = false; }, true);
    c.addEventListener('pointerdown', e => {
      this.keyboard = false;
      const cell = this._cell(e), op = cell && !this.pending && this.at(cell.col, cell.q);
      if (op && e.pointerType !== 'touch') this._drag(e, {op, ...cell});          // a finger scrolls the circuit
    });
    c.addEventListener('click', e => {
      const cell = this._cell(e);
      if (cell && !this.justDragged) this.press(this.pending ? this.pending.col : cell.col, cell.q);
    });
    c.addEventListener('pointermove', e => {
      if (this.dragging) return;
      const cell = this._cell(e);
      c.style.cursor = cell && (this.armed || this.pending || this.at(cell.col, cell.q)) ? 'pointer' : '';
      if (cell?.col === this.cursor?.col && cell?.q === this.cursor?.q) return;
      this.cursor = cell;
      if (this.armed || this.pending) this.draw();
    });
    c.addEventListener('pointerleave', () => { if (!this.dragging && this.cursor) { this.cursor = null; this.draw(); } });
    c.addEventListener('keydown', e => {
      const step = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[e.key];
      const now = this.cursor || {col: 0, q: 0};
      if (step) {
        this.cursor = this.keyboard ? {col: Math.min(MAX_COLUMNS - 2, Math.max(0, now.col + step[0])), q: Math.min(this.circuit.n - 1, Math.max(0, now.q + step[1]))} : now;
        this.keyboard = true;
        this.draw();
      } else if (e.key === 'Enter' || e.key === ' ') this.press(this.pending ? this.pending.col : now.col, now.q);
      else if (e.key === 'Delete' || e.key === 'Backspace') this.remove(this.selected || this.at(now.col, now.q));
      else return;
      e.preventDefault();
    });
    addEventListener('keydown', e => {
      if (this.canvas.offsetParent === null || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
      const key = e.key.toLowerCase(), command = e.ctrlKey || e.metaKey;
      if (key === 'escape') { this.armed = null; this._reset(); this.draw(); }
      else if (command && key === 'z') { e.preventDefault(); e.shiftKey ? this.redo() : this.undo(); }
      else if (command && key === 'y') { e.preventDefault(); this.redo(); }
      else if ((key === 'delete' || key === 'backspace') && this.selected) this.remove();
    });
    new ResizeObserver(() => this.draw()).observe(c);
  }
}
