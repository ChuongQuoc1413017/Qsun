/* Created on Thursday Dec 24, 2026
   Qsun Online: connects the composer, the editor and the Python worker */
import {Composer, GATES, MAX_QUBITS, angleValue, checkCircuit, circuitOf, columnsOf, inOrder, pythonCode, request} from './composer.js';
import {sweepChart} from './chart.js';
import {Notebook} from './notebook.js';
import {Spheres} from './bloch.js';
import {StateTable} from './states.js';
import {Player} from './player.js';

const $ = id => document.getElementById(id);
const memory = {
  get(key) { try { return localStorage.getItem('qsun-online-' + key); } catch { return null; } },
  set(key, value) { try { localStorage.setItem('qsun-online-' + key, value); } catch { /* private window */ } }
};
const make = (tag, properties = {}, ...children) => { const e = Object.assign(document.createElement(tag), properties); e.append(...children); return e; };

function toast(text) {
  $('toast').textContent = text;
  $('toast').classList.add('show');
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => $('toast').classList.remove('show'), 2600);
}
const ready = () => setStatus(`Ready · Qsun ${manifest.version}`, 'ready');
function setStatus(text, state = 'busy') { $('status').textContent = text; $('status').dataset.state = state; }
async function copy(text, message) {
  try { await navigator.clipboard.writeText(text); toast(message); } catch { prompt('Copy this text:', text); }
}
function save(name, data) {
  const url = URL.createObjectURL(new Blob([data]));
  make('a', {href: url, download: name}).click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

/* ------------------------------------------------------------------ Python worker */
const python = {
  worker: null, ready: null, output: null,             // output: where the running program prints
  waiting: new Map(), id: 0, uploads: new Map(),
  start() {
    this.worker = new Worker('worker.js', {type: 'module'});
    this.worker.onmessage = ({data}) => {
      if (data.type === 'status') setStatus(data.text);
      else if (data.type === 'output') this.output?.print(data.text, data.stream);
      else if (data.type === 'figure') this.output?.figure(data.image);
      else if (data.type === 'clear') this.output?.clear();
      else {
        const promise = this.waiting.get(data.id);
        this.waiting.delete(data.id);
        if (data.type === 'done') promise?.resolve(data.result); else promise?.reject(new Error(data.error));
      }
    };
    this.worker.onerror = e => this._fail(new Error(e.message || 'The Python worker did not start.'));
    this.ready = this._send('start', {archive: manifest.package}).then(async () => {
      for (const [name, data] of this.uploads) await this._send('write', {name, data});
      ready();
    });
    this.ready.catch(error => { if (!error.stopped) setStatus('Python did not load. Check the connection and reload the page.', 'error'); });
  },
  _send(action, data) {
    return new Promise((resolve, reject) => {
      this.waiting.set(++this.id, {resolve, reject});
      this.worker.postMessage({id: this.id, action, ...data});
    });
  },
  _fail(error) {
    const waiting = [...this.waiting.values()];
    this.waiting.clear();
    waiting.forEach(p => p.reject(error));
  },
  async call(action, data) { await this.ready; return this._send(action, data); },
  /* Python cannot be interrupted from outside: end the worker and start a new one */
  restart() {
    this.worker.terminate();
    this._fail(Object.assign(new Error('stopped'), {stopped: true}));
    notebook.forget();
    this.start();
  }
};

/* text and figures of a program */
class Output {
  constructor(element) { this.element = element; this.size = 0; }
  clear() { this.element.replaceChildren(); this.size = 0; }
  _bottom(add) {
    const o = this.element, follow = o.scrollHeight - o.scrollTop - o.clientHeight < 40;
    add(o);
    if (follow) o.scrollTop = o.scrollHeight;
  }
  print(text, stream) {
    if (this.size > 300000) return;
    this.size += text.length;
    if (this.size > 300000) text += '\n[The output is too long: the rest is not shown.]\n';
    this._bottom(o => {
      if (o.lastChild?.dataset?.stream === stream) o.lastChild.append(text);
      else { const pre = make('pre', {}, text); pre.dataset.stream = stream; o.append(pre); }
    });
  }
  figure(data) { this._bottom(o => o.append(make('img', {src: 'data:image/png;base64,' + data, alt: 'Figure drawn by the program'}))); }
}

/* CodeMirror in place of a textarea, or null when it could not be loaded */
function codeEditor(area, keys, onChange, options = {}) {
  if (!window.CodeMirror) {
    area.oninput = onChange;
    area.onkeydown = e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey || e.shiftKey) && (keys['Shift-Enter'] || !e.shiftKey)) { e.preventDefault(); keys['Ctrl-Enter'](); } };
    return null;
  }
  const mirror = CodeMirror.fromTextArea(area, {mode: 'python', indentUnit: 4, matchBrackets: true, inputStyle: 'contenteditable', screenReaderLabel: 'Python code', ...options,
    extraKeys: {'Ctrl-/': 'toggleComment', 'Cmd-/': 'toggleComment', 'Shift-Tab': 'indentLess',
      Tab: cm => cm.somethingSelected() ? cm.indentSelection('add') : cm.replaceSelection('    '), Esc: cm => cm.getInputField().blur(), ...keys}});
  mirror.on('change', onChange);
  return mirror;
}

/* ------------------------------------------------------------------ composer */
const PRESETS = {
  'Bell state': circuitOf(2, [['H', [0]], ['CNOT', [0, 1]]]),
  'GHZ state': circuitOf(3, [['H', [0]], ['CNOT', [0, 1]], ['CNOT', [1, 2]]]),
  'Interference': circuitOf(1, [['H', [0]], ['Phase', [0], 'pi/3'], ['H', [0]]]),
  'Teleportation (no measurement)': circuitOf(3, [['RY', [0], 'pi/3'], ['H', [1]], ['CNOT', [1, 2]], ['CNOT', [0, 1]], ['H', [0]], ['CNOT', [1, 2]], ['CPhase', [0, 2], 'pi']]),
  'Grover search for 11': circuitOf(2, [['H', [0]], ['H', [1]], ['CPhase', [0, 1], 'pi'], ['H', [0]], ['H', [1]], ['X', [0]], ['X', [1]], ['CPhase', [0, 1], 'pi'], ['X', [0]], ['X', [1]], ['H', [0]], ['H', [1]]]),
  'Fourier transform of 101': circuitOf(3, [['X', [0]], ['X', [2]], ['H', [0]], ['CPhase', [1, 0], 'pi/2'], ['CPhase', [2, 0], 'pi/4'], ['H', [1]], ['CPhase', [2, 1], 'pi/2'], ['H', [2]], ['SWAP', [0, 2]]]),
  'Variational layer': circuitOf(4, [0, 1, 2, 3].map(q => ['RY', [q], `${0.4 + 0.3*q}`.slice(0, 3)]).concat([[0, 1], [1, 2], [2, 3]].map(q => ['CNOT', q]), [0, 1, 2, 3].map(q => ['RZ', [q], 'pi/4'])))
};
const NOISY = 6;
const view = {
  format: 'python', result: null, busy: false, again: false,
  settings() {
    const quiet = composer.circuit.n > NOISY;
    return {shots: Number($('shots').value), noise: quiet ? 0 : Number($('noise').value), channel: $('channel').value,
      readout: quiet ? 0 : Number($('readout').value), observable: $('observable').value.trim().toUpperCase()};
  },
  /* settings of a shared link: only known values */
  restore(settings) {
    for (const id of ['shots', 'channel']) if ([...$(id).options].some(o => o.value === String(settings?.[id]))) $(id).value = settings[id];
    for (const id of ['noise', 'readout']) if (Number.isFinite(settings?.[id])) $(id).value = settings[id];
    if (typeof settings?.observable === 'string') $('observable').value = settings.observable.slice(0, MAX_QUBITS);
  },
  request(circuit = composer.visible) { return JSON.stringify({n: circuit.n, ops: request(circuit), ...this.settings()}); },
  /* simulate the circuit; while a simulation runs, only the latest change waits */
  async update() {
    const circuit = composer.circuit, settings = this.settings();
    memory.set('circuit', JSON.stringify(circuit));
    $('n-qubits').textContent = circuit.n;
    $('fewer').disabled = circuit.n === 1;
    $('more').disabled = circuit.n === MAX_QUBITS;
    $('undo').disabled = !composer.past.length;
    $('redo').disabled = !composer.future.length;
    $('noise').disabled = $('readout').disabled = $('channel').disabled = circuit.n > NOISY;
    for (const id of ['noise', 'readout']) $(id + '-value').textContent = settings[id] ? `${(100*settings[id]).toFixed(1)} %` : 'none';
    const {noise, channel} = settings;
    player.reset(JSON.stringify([circuit, noise, noise && channel]), circuit.n, composer.steps, composer.step ?? composer.steps);
    this.controls();
    sweep.update();
    this.code();
    if (this.busy) { this.again = true; return; }
    this.busy = true;
    try {
      this.result = await python.call('circuit', {request: this.request()});
      this.show();
      $('circuit-error').hidden = true;
    } catch (error) {
      if (error.stopped) this.again = true;
      else { $('circuit-error').textContent = error.message; $('circuit-error').hidden = false; }
    }
    this.busy = false;
    if (this.again) { this.again = false; this.update(); }
  },
  /* the buttons and the slider under the circuit */
  controls() {
    const at = player.position, k = Math.round(at), text = k === composer.steps && !player.moving ? 'all steps' : `${player.moving ? Math.min(composer.steps, Math.floor(at) + 1) : k} of ${composer.steps}`;
    if ($('step').textContent !== text) $('step').textContent = text;
    if ($('play').dataset.moving !== String(player.moving)) {
      $('play').dataset.moving = player.moving;
      $('play').lastChild.textContent = player.moving ? 'Pause' : 'Play';
    }
    $('seek').max = composer.steps || 1;
    $('seek').value = composer.steps ? at : 1;
    $('play').disabled = $('seek').disabled = !composer.steps;
    $('back').disabled = !composer.steps || (at === 0 && !player.moving);
    $('forward').disabled = !composer.steps || (at === composer.steps && !player.moving);
  },
  /* one frame of the player; the numbers are written only every fifth time */
  frame(at, frame, text) {
    composer.follow(at);
    this.controls();
    states.frame(frame.states, frame.probability, frame.amplitude, text);
    spheres.frame(frame.bloch, frame.trail, text);
    $('phase-key').hidden = !frame.amplitude;
    if (this.column !== frame.column) {
      this.column = frame.column;
      const gates = inOrder(composer.circuit).filter(o => o.col === columnsOf(composer.circuit)[frame.column]);
      $('rows-note').textContent = `Step ${frame.column + 1} of ${composer.steps}: ${gates.map(o => `${GATES[o.gate].label} on ${o.qubits.map(q => 'q' + q).join(', ')}`).join('; ')}. `
        + (frame.amplitude ? 'Each gate U is applied gradually, as Uᵗ with t from 0 to 1.' : 'With noise, the state between two steps is a mixture of both.');
    }
  },
  show() {
    if (player.moving) return;                          // the simulation runs again when the player rests
    this.column = null;
    const r = this.result, noisy = r.fidelity !== undefined;
    states.show(r, noisy);
    $('phase-key').hidden = noisy;
    const notes = [`${r.gates} gate${r.gates === 1 ? '' : 's'}, depth ${r.depth}.`];
    if (r.n_states > 16) notes.push(r.rows.length < r.n_nonzero ? `The ${r.rows.length} most likely of ${r.n_states} basis states.` : `Basis states with probability 0 are not listed.`);
    if (noisy) notes.push(`Fidelity with the ideal state ${r.fidelity.toFixed(4)}, purity ${r.purity.toFixed(4)}.`);
    if (composer.step !== null) notes.unshift(`State after step ${composer.step} of ${composer.steps}:`);
    if (r.shots) notes.push('The vertical mark is the measured frequency.');
    notes.push('Qubit 0 is the first bit.');
    $('rows-note').textContent = notes.join(' ');
    spheres.show(r.bloch);
    $('observable-value').textContent = r.observable === undefined ? '' : r.observable.toFixed(4).replace('-0.0000', '0.0000');
    $('observable-note').textContent = r.observable_error || 'One letter I, X, Y or Z per qubit, qubit 0 first.';
    $('observable-note').classList.toggle('error', Boolean(r.observable_error));
    this.code();
  },
  code() {
    $('code-out').textContent = this.format === 'python' ? pythonCode(composer.circuit, this.settings())
      : this.result ? this.result[this.format] : 'Python is loading.';
  }
};

/* results against the angle of one gate */
const sweep = {
  op: null, data: null, busy: false, again: false,
  open(op) {
    this.op = op;
    $('sweep').classList.add('opens');                  // the lines are drawn from left to right, once
    setTimeout(() => $('sweep').classList.remove('opens'), 1200);
    const n = composer.circuit.n;
    if (!$('observable').value.trim()) $('sweep-quantity').value = 'states';
    else if ($('observable').value.trim().length === n) $('sweep-quantity').value = 'observable';
    this.update();
    $('sweep').scrollIntoView({block: 'nearest'});
  },
  close() { this.op = null; $('sweep').hidden = true; },
  async update() {
    if (!this.op) return;
    const index = inOrder(composer.circuit).indexOf(this.op);
    if (index < 0 || !GATES[this.op.gate].angle) return this.close();
    $('sweep').hidden = false;
    $('sweep-title').textContent = `${GATES[this.op.gate].label} on ${this.op.qubits.map(q => 'q' + q).join(', ')}`;
    if (this.busy) { this.again = true; return; }
    this.busy = true;
    const quantity = $('sweep-quantity').value;
    try {
      const data = await python.call('sweep', {request: JSON.stringify({...JSON.parse(view.request(composer.circuit)), index, quantity})});
      this.data = data;
      const missing = quantity === 'observable' && data.quantity !== 'observable';
      const note = missing ? 'Write an observable below, one letter per qubit, to plot its expectation value. These are the probabilities.'
        : (data.quantity === 'states' && 2**composer.circuit.n > 4 ? 'The basis states that change the most. ' : '') + 'The dashed line is the present angle. Click the chart to choose another one.';
      $('sweep-note').textContent = note;
      if (this.op) $('sweep-chart').replaceChildren(sweepChart({...data, range: data.quantity === 'observable' ? [-1, 1] : [0, [0.2, 0.4, 1].find(top => top >= Math.max(...data.series.flatMap(s => s.values)) - 1e-9) ?? 1],
        yLabel: data.quantity === 'observable' ? 'expectation value' : 'probability', current: angleValue(this.op.angle),
        onPick: x => composer.setAngle(this.op, x.toFixed(4)), onHover: text => { $('sweep-note').textContent = text || note; }}));
    } catch (error) { if (error.stopped) this.again = true; else $('sweep-note').textContent = error.message; }
    this.busy = false;
    if (this.again) { this.again = false; this.update(); }
  },
  csv() {
    const {angles, series} = this.data;
    return [['angle', ...series.map(s => s.name)], ...angles.map((x, k) => [x, ...series.map(s => s.values[k])])].map(row => row.join(',')).join('\n') + '\n';
  }
};

/* a circuit of the Python side ([[gate, qubits, angle], ...]) for the composer; null when it is too long for it */
const fromPython = ({n, ops}) => checkCircuit(circuitOf(n, ops.map(([gate, qubits, angle]) => angle === null ? [gate, qubits] : [gate, qubits, angle])));

const importer = {
  async go() {
    $('import-error').textContent = '';
    $('import-go').disabled = true;
    try {
      const result = await python.call('importQasm', {source: $('qasm').value}), circuit = fromPython(result);
      if (!circuit) throw new Error('This circuit is too long for the composer. Use from_qasm in the Python editor.');
      composer.load(circuit);
      $('import-dialog').close();
      toast(result.rewritten ? `Imported. ${result.rewritten} gate${result.rewritten > 1 ? 's were' : ' was'} rewritten as RZ, RY and CNOT` : 'Imported');
    } catch (error) { $('import-error').textContent = error.message.replace(/^\w+Error: /, ''); }
    $('import-go').disabled = false;
  }
};

const optimizer = {
  circuit: null, id: 0,
  async go() {
    const id = ++this.id, box = $('optimize-result');
    this.circuit = null;
    $('optimize-use').disabled = true;
    box.replaceChildren(make('p', {className: 'note', textContent: 'Searching…'}));
    try {
      const result = await python.call('optimize', {request: JSON.stringify({n: composer.circuit.n, ops: request(composer.circuit), objective: $('objective').value})});
      if (id !== this.id) return;
      const names = {cx: 'Two-qubit gates (as CNOT)', two_qubit_depth: 'Two-qubit depth', t: 'T gates', rotations: 'Other rotations', gates: 'Gates', depth: 'Depth'};
      const main = {two_qubit: 'cx', t_count: 't', depth: 'two_qubit_depth', gates: 'gates'}[$('objective').value];
      const rows = Object.entries(names).map(([k, name]) => make('tr', {className: k === main ? 'main-row' : ''}, make('th', {scope: 'row', textContent: name}),
        make('td', {className: 'num', textContent: result.before[k]}), make('td', {className: 'num', textContent: result.after[k]})));
      const head = make('tr', {}, make('th', {textContent: 'Cost'}), make('th', {className: 'num', textContent: 'before'}), make('th', {className: 'num', textContent: 'after'}));
      this.circuit = fromPython(result);
      const {before, after} = result, keys = Object.keys(names);
      const better = after[main] < before[main] || (after[main] === before[main] && keys.every(k => after[k] <= before[k]) && keys.some(k => after[k] < before[k]));
      const toffoli = composer.circuit.ops.some(o => /CCNOT|CSWAP/.test(o.gate));
      box.replaceChildren(make('table', {}, make('thead', {}, head), make('tbody', {}, ...rows)), make('p', {className: 'note', textContent:
        (better ? 'Checked: both circuits do the same, up to a global phase. ' : 'The chosen cost is already as low as Qsun can make it. ')
        + (toffoli ? 'A Toffoli counts as 6 CNOT and 7 T gates, so the new circuit can have more gates and a lower cost.' : '') + (this.circuit ? '' : ' The new circuit is too long for the composer.')}));
      $('optimize-use').disabled = !this.circuit || !better;
    } catch (error) { if (id === this.id) box.replaceChildren(make('p', {className: 'error', textContent: error.stopped ? 'Stopped.' : error.message})); }
  }
};

/* ------------------------------------------------------------------ editor */
const editor = {
  mirror: null, output: null, running: false,
  get text() { return this.mirror ? this.mirror.getValue() : $('source').value; },
  set text(value) { if (this.mirror) this.mirror.setValue(value); else $('source').value = value; memory.set('code', value); },
  init() {
    const run = () => this.run();
    this.output = new Output($('output'));
    this.mirror = codeEditor($('source'), {'Ctrl-Enter': run, 'Cmd-Enter': run, Esc: () => $('run').focus()}, () => memory.set('code', this.text), {lineNumbers: true});
  },
  clear() { this.output.clear(); },
  async run() {
    if (this.running) return;
    if (notebook.running) { toast('A notebook is running. Stop it first.'); return; }
    this.running = true;
    this.clear();
    this.files([]);
    $('run').disabled = true;
    $('stop').disabled = false;
    $('time').textContent = '';
    let start = performance.now();
    try {
      await python.ready;
      start = performance.now();
      python.output = this.output;
      const result = await python.call('code', {code: this.text});
      $('time').textContent = `${result.ok ? 'Finished' : 'Stopped by an error'} after ${((performance.now() - start)/1000).toFixed(1)} s`;
      if (!$('output').childElementCount) $('output').append(make('p', {className: 'note', textContent: 'The program printed nothing. Use print() to see a value.'}));
      this.files(result.files);
      ready();
    } catch (error) {
      if (error.stopped) $('time').textContent = 'Stopped';
      else { this.output.print(error.message + '\n', 'err'); python.ready.then(ready, () => {}); }
    }
    this.running = false;
    $('run').disabled = false;
    $('stop').disabled = true;
  },
  files(names) {
    $('files').hidden = !names.length;
    $('files').replaceChildren('Files: ', ...names.map(name => make('button', {type: 'button', className: 'quiet', textContent: name, title: 'Download ' + name,
      onclick: async () => { try { save(name, await python.call('read', {name})); } catch (error) { if (!error.stopped) toast(error.message); } }})));
  },
  open(example) {
    this.text = example.code;
    this.clear();
    $('time').textContent = '';
    $('output').append(make('p', {className: 'note', textContent: example.about}));
    this.mark(example.id);
  },
  mark(id) {
    document.querySelectorAll('#examples button').forEach(b => b.setAttribute('aria-current', b.dataset.id === id));
    $('example-select').value = id || '';
  }
};

/* ------------------------------------------------------------------ notebooks */
const notebook = new Notebook({
  element: $('cells'), Output,
  editor: (area, keys, onChange) => codeEditor(area, keys, onChange, {viewportMargin: Infinity}),
  reset: () => python.call('reset'),
  canRun() { if (editor.running) toast('Stop the running program first.'); return !editor.running; },
  /* true: finished, false: error, null: stopped */
  async run(code, output, number) {
    try {
      await python.ready;
      python.output = output;
      const result = await python.call('cell', {code, number});
      ready();
      return result.ok;
    } catch (error) {
      if (error.stopped) return null;
      output.print(error.message + '\n', 'err');
      ready();
      return false;
    }
  },
  onState() {
    $('run-all').disabled = this.running || !this.cells?.length;
    $('stop-notebook').disabled = !this.running;
    if (this.running) $('notebook-state').textContent = 'Running';
    else if ($('notebook-state').textContent === 'Running') $('notebook-state').textContent = '';
  }
});
const library = {
  name: 'notebook',
  async open(id) {
    const entry = manifest.notebooks.find(e => e.id === id);
    if (!entry || !this.allowed()) return this.mark();
    $('notebook-state').textContent = 'Loading';
    try {
      const get = async (file, kind) => { const response = await fetch('notebooks/' + file); if (!response.ok) throw new Error('The notebook could not be loaded.'); return response[kind](); };
      const data = await get(id + '.ipynb', 'json');
      for (const file of entry.files) python.uploads.set(file, await get(file, 'arrayBuffer'));
      await python.ready;
      for (const file of entry.files) await python.call('write', {name: file, data: python.uploads.get(file)});
      await notebook.open(data, 'notebooks/');
      this.name = this.current = id;
      this.mark();
      $('notebook-state').textContent = '';
      $('cells').scrollTop = 0;
    } catch (error) { $('notebook-state').textContent = error.stopped ? '' : error.message; }
  },
  allowed() {
    if (notebook.running || editor.running) { toast('Stop the running program first.'); return false; }
    return !notebook.changed || confirm('Your changes to this notebook will be lost. Continue?');
  },
  mark() {
    document.querySelectorAll('#notebooks button').forEach(b => b.setAttribute('aria-current', b.dataset.id === this.current));
    $('notebook-select').value = this.current || '';
  },
  async file(file) {
    if (!file || !this.allowed()) return;
    try {
      await notebook.open(JSON.parse(await file.text()));
      this.name = file.name.replace(/\.ipynb$/, '');
      this.current = null;
      this.mark();
    } catch (error) { toast(error instanceof SyntaxError ? 'This file is not a Jupyter notebook.' : error.message); }
  }
};

/* ------------------------------------------------------------------ page */
const TABS = ['circuit', 'code', 'notebook'];
function show(tab) {
  for (const name of TABS) {
    $('view-' + name).hidden = name !== tab;
    $('tab-' + name).setAttribute('aria-selected', name === tab);
    $('tab-' + name).tabIndex = name === tab ? 0 : -1;
  }
  memory.set('tab', tab);
  if (tab === 'code') editor.mirror?.refresh();
  else if (tab === 'circuit') composer.draw();
  else notebook.cells.forEach(c => c.mirror?.refresh());
}
const encode = text => btoa(String.fromCharCode(...new TextEncoder().encode(text))).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
const decode = text => new TextDecoder().decode(Uint8Array.from(atob(text.replace(/-/g, '+').replace(/_/g, '/')), c => c.charCodeAt(0)));
const link = hash => location.href.split('#')[0] + '#' + hash;

/* #circuit=..., #code=... (shared links), #example=name or #notebook=name (used by the documentation); a program is never run by a link */
function openLink() {
  const [kind, value] = [location.hash.slice(1, location.hash.indexOf('=')), location.hash.slice(location.hash.indexOf('=') + 1)];
  if (!location.hash.includes('=')) return false;
  try {
    if (kind === 'circuit') {
      const data = JSON.parse(decode(value)), circuit = checkCircuit(data);
      if (!circuit) throw new Error();
      view.restore(data.settings);
      composer.load(circuit);
      show('circuit');
    } else if (kind === 'code') { editor.text = decode(value); editor.mark(''); show('code'); }
    else if (kind === 'example') {
      const example = manifest.examples.find(e => e.id === value);
      if (!example) throw new Error();
      editor.open(example);
      show('code');
    } else if (kind === 'notebook') {
      if (!manifest.notebooks.some(e => e.id === value)) throw new Error();
      show('notebook');
      library.open(value);
    } else return false;
  } catch { toast('This link is incomplete or damaged.'); return false; }
  history.replaceState(null, '', location.pathname + location.search);
  return true;
}

let manifest, composer, states, spheres, player;
async function main() {
  editor.init();
  states = new StateTable($('rows'));
  spheres = new Spheres($('bloch'));
  player = new Player({
    load: (first, last) => {
      const {circuit} = composer, columns = columnsOf(circuit), settings = view.settings();
      return python.call('frames', {request: JSON.stringify({n: circuit.n, ops: request(circuit), cols: inOrder(circuit).map(o => columns.indexOf(o.col)), noise: settings.noise, channel: settings.channel, first, last})});
    },
    onFrame: (at, frame, text) => view.frame(at, frame, text),
    onRest: at => { composer.rest(at); view.update(); },
    onError: error => toast(error.message)
  });
  composer = new Composer({canvas: $('canvas'), palette: $('palette'), inspector: $('inspector'), onChange: () => { $('preset').value = ''; view.update(); }, onSweep: op => sweep.open(op)});
  try {
    const response = await fetch('manifest.json', {cache: 'no-cache'});
    if (!response.ok) throw new Error();
    manifest = await response.json();
  } catch { setStatus('The page is not complete. Build it with: python docs/build_online.py', 'error'); return; }
  python.start();

  $('preset').append(make('option', {value: '', textContent: 'choose a circuit', disabled: true}), ...Object.keys(PRESETS).map(p => make('option', {value: p, textContent: p})));
  $('preset').onchange = e => { const name = e.target.value; composer.load(PRESETS[name]); e.target.value = name; };
  $('example-select').append(make('option', {value: '', textContent: 'choose', disabled: true}));
  for (const e of manifest.examples) {
    const b = make('button', {type: 'button', onclick: () => choose(e)}, make('b', {textContent: e.title}), make('span', {textContent: e.about}));
    b.dataset.id = e.id;
    $('examples').append(make('li', {}, b));
    $('example-select').append(make('option', {value: e.id, textContent: e.title}));
  }
  /* an example replaces the program: ask when it was written or changed by the user */
  function choose(e) {
    const own = editor.text.trim() && !manifest.examples.some(x => x.code === editor.text);
    if (own && !confirm('Replace your program with this example?')) { $('example-select').value = ''; return; }
    if (!editor.running) editor.open(e); else toast('Stop the running program first.');
  }
  $('example-select').onchange = e => choose(manifest.examples.find(x => x.id === e.target.value));

  for (const name of TABS) {
    $('tab-' + name).onclick = () => show(name);
    $('tab-' + name).onkeydown = e => { if (/^Arrow(Left|Right)$/.test(e.key)) { const other = TABS[(TABS.indexOf(name) + (e.key === 'ArrowRight' ? 1 : TABS.length - 1)) % TABS.length]; show(other); $('tab-' + other).focus(); } };
  }
  $('fewer').onclick = () => composer.setQubits(composer.circuit.n - 1);
  $('more').onclick = () => composer.setQubits(composer.circuit.n + 1);
  $('undo').onclick = () => composer.undo();
  $('redo').onclick = () => composer.redo();
  $('clear').onclick = () => composer.clear();
  $('shots').onchange = $('sample').onclick = $('noise').oninput = $('readout').oninput = $('channel').onchange = $('observable').oninput = () => view.update();
  $('play').onclick = () => { if (player.moving) player.pause(); else player.play(); view.controls(); };
  const walk = change => player.go((player.moving ? player.target : Math.round(player.position)) + change);
  $('back').onclick = () => walk(-1);
  $('forward').onclick = () => walk(1);
  $('seek').oninput = e => player.seek(Number(e.target.value));
  $('seek').onchange = e => player.go(Math.round(Number(e.target.value)));
  $('seek').onkeydown = e => {
    const change = {ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1}[e.key];
    if (change) { e.preventDefault(); walk(change); }
  };
  $('save-svg').onclick = () => save('qsun_circuit.svg', composer.svgFile());
  $('save-csv').onclick = async () => { try { save('qsun_state.csv', await python.call('table', {request: view.request()})); } catch (error) { if (!error.stopped) toast(error.message); } };
  $('sweep-quantity').onchange = () => sweep.update();
  $('sweep-close').onclick = () => sweep.close();
  $('sweep-save').onclick = () => { if (sweep.data) save('qsun_sweep.csv', sweep.csv()); };
  $('import').onclick = () => { $('import-error').textContent = ''; $('import-dialog').showModal(); };
  $('import-go').onclick = () => importer.go();
  $('qasm-open').onclick = () => $('qasm-file').click();
  $('qasm-file').onchange = async e => { if (e.target.files[0]) $('qasm').value = await e.target.files[0].text(); e.target.value = ''; };
  $('optimize').onclick = () => { $('optimize-dialog').showModal(); optimizer.go(); };
  $('objective').onchange = () => optimizer.go();
  $('optimize-use').onclick = () => { composer.load(optimizer.circuit); $('optimize-dialog').close(); toast('Optimized circuit loaded. Undo brings the old one back'); };
  document.querySelectorAll('[data-close]').forEach(b => { b.onclick = () => b.closest('dialog').close(); });

  $('notebook-select').append(make('option', {value: '', textContent: 'choose', disabled: true}));
  for (const e of manifest.notebooks) {
    const b = make('button', {type: 'button', onclick: () => library.open(e.id)}, make('b', {textContent: e.title}));
    b.dataset.id = e.id;
    $('notebooks').append(make('li', {}, b));
    $('notebook-select').append(make('option', {value: e.id, textContent: e.title}));
  }
  $('notebook-select').value = '';
  $('notebook-select').onchange = e => library.open(e.target.value);
  $('run-all').onclick = async () => { if (editor.running) { toast('Stop the running program first.'); return; } await python.call('reset').catch(() => {}); notebook.forget(); notebook.runAll(); };
  $('stop-notebook').onclick = () => { python.restart(); toast('Stopped. The variables of the notebook are cleared'); };
  $('add-cell').onclick = () => { if (notebook.cells.length) notebook.add('', true); else { $('cells').replaceChildren(); notebook.count = 0; notebook.add('', true); } notebook.onState(); };
  $('open-notebook').onclick = () => $('notebook-file').click();
  $('notebook-file').onchange = e => { library.file(e.target.files[0]); e.target.value = ''; };
  $('save-notebook').onclick = () => save(library.name + '.ipynb', JSON.stringify(notebook, null, 1));
  notebook.onState();
  $('formats').onclick = e => {
    if (!e.target.dataset.format) return;
    view.format = e.target.dataset.format;
    $('formats').querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b === e.target));
    view.code();
  };
  $('copy-code').onclick = () => copy($('code-out').textContent, 'Code copied');
  $('share-circuit').onclick = () => copy(link('circuit=' + encode(JSON.stringify({...composer.circuit, settings: view.settings()}))), 'Link to this circuit copied');
  $('to-editor').onclick = () => {
    const own = editor.text.trim() && !manifest.examples.some(x => x.code === editor.text) && editor.text !== editor.fromComposer;
    if (own && !confirm('Replace the program in the editor?')) return;
    editor.text = editor.fromComposer = pythonCode(composer.circuit, view.settings());
    editor.mark('');
    show('code');
    editor.run();
  };
  $('run').onclick = () => editor.run();
  $('stop').onclick = () => python.restart();
  $('share-code').onclick = () => copy(link('code=' + encode(editor.text)), 'Link to this program copied');
  $('download').onclick = () => save('qsun_program.py', editor.text);
  $('upload').onclick = () => $('file').click();
  $('file').onchange = async e => {
    for (const file of e.target.files) {
      const data = await file.arrayBuffer();
      python.uploads.set(file.name, data);
      try { editor.files(await python.call('write', {name: file.name, data})); toast(`${file.name} added: open it by its name in your program`); }
      catch (error) { if (!error.stopped) toast(error.message); }
    }
    e.target.value = '';
  };
  $('theme').onclick = () => {
    const root = document.documentElement, dark = root.dataset.theme === 'dark' || (root.dataset.theme !== 'light' && matchMedia('(prefers-color-scheme: dark)').matches);
    root.dataset.theme = dark ? 'light' : 'dark';
    try { localStorage.setItem('theme', root.dataset.theme); } catch { /* private window */ }
  };

  let stored = null;
  try { stored = checkCircuit(JSON.parse(memory.get('circuit'))); } catch { /* damaged */ }
  composer.load(stored || PRESETS['GHZ state'], false);
  const code = memory.get('code');
  if (code) { editor.text = code; editor.mark(manifest.examples.find(e => e.code === code)?.id); } else editor.open(manifest.examples[0]);
  if (!openLink()) show(TABS.includes(memory.get('tab')) ? memory.get('tab') : 'circuit');
  addEventListener('hashchange', openLink);
}
main();
