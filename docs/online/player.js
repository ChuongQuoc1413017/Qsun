/* Created on Thursday Dec 24, 2026
   Plays a circuit: the states between its columns come from Qsun (frames in runner.py), a few columns at a time.
   The position is a number between 0 (initial state) and the number of columns; it always comes to rest on a whole number */
import {animate, cancel, still} from './motion.js';
import {TRAIL} from './bloch.js';

const CHUNK = 6;                                        // columns of one request
const smooth = u => u*u*(3 - 2*u);
const mix = (a, i, size, s, out, start = 0) => { for (let k = 0; k < size; k++) out[start + k] = a[i*size + k] + (s ? s*(a[(i + 1)*size + k] - a[i*size + k]) : 0); };

export class Player {
  /* load(first, last): promise of the columns; onFrame(position, frame or null, new numbers?); onRest(position); onError(error) */
  constructor({load, onFrame, onRest, onError}) {
    Object.assign(this, {load, onFrame, onRest, onError, key: '', steps: 0, n: 1, position: 0, target: 0, moving: false, columns: [], chunks: new Map()});
  }
  /* another circuit or another noise: forget the frames */
  reset(key, n, steps, position) {
    if (key !== this.key) {
      this._stop();
      Object.assign(this, {key, n, steps, columns: Array(steps), chunks: new Map(), trail: new Float32Array(3*n*TRAIL)});
    }
    if (!this.moving) this.position = this.target = position;
  }
  _stop() { cancel('player'); this.moving = false; }
  _fetch(column) {
    const chunk = Math.floor(column/CHUNK);
    if (column >= this.steps || this.chunks.has(chunk)) return this.chunks.get(chunk);
    const {key} = this, first = chunk*CHUNK;
    const promise = this.load(first, Math.min(this.steps, first + CHUNK)).then(columns => {
      if (key === this.key) columns.forEach((c, i) => {
        this.columns[first + i] = {...c, bloch: Float32Array.from(c.bloch), probability: Float32Array.from(c.probability), amplitude: c.amplitude && Float32Array.from(c.amplitude)};
      });
    });
    promise.catch(error => {
      if (key !== this.key) return;
      this.chunks.delete(chunk);
      if (this.moving) { this._stop(); this.onRest(Math.round(this.position)); }
      if (!error.stopped) this.onError(error);
    });
    this.chunks.set(chunk, promise);
    return promise;
  }
  play() { this.go(this.steps, this.position >= this.steps ? 0 : this.position, Math.max(220, Math.min(900, 14000/this.steps))); }
  pause() { if (this.moving) this.target = this.target > this.position ? Math.ceil(this.position) : Math.floor(this.position); }
  /* move to the column target; duration: ms per column */
  go(target, from = this.position, duration = 450) {
    this.target = Math.max(0, Math.min(this.steps, target));
    this.position = from;
    if (this.position === this.target) { this._stop(); this.onRest(this.target); return; }
    this.moving = true;
    let last = null, count = 0;
    animate('player', time => {
      const forward = this.target > this.position, column = Math.min(this.steps - 1, forward ? Math.floor(this.position) : Math.ceil(this.position) - 1);
      const passed = last === null ? 0 : Math.min(50, time - last);
      last = time;
      if (!this.columns[column]) { this._fetch(column); return true; }                     // wait for Python
      this._fetch(column + CHUNK);
      const end = forward ? Math.min(this.target, column + 1) : Math.max(this.target, column);
      const next = this.position + (forward ? 1 : -1)*passed/duration;
      this.position = forward ? Math.min(end, next) : Math.max(end, next);
      this._show(column, count++ % 5 === 0);
      if (this.position !== this.target) return true;
      this.moving = false;
      this.onRest(this.target);
      return false;
    });
  }
  /* the slider: any position, without moving by itself */
  async seek(position) {
    this.moving = true;
    cancel('player');
    this.position = this.target = Math.max(0, Math.min(this.steps, position));
    const column = Math.min(this.steps - 1, Math.floor(this.position)), {key} = this;
    if (!this.columns[column]) await this._fetch(column)?.catch(() => {});
    if (key === this.key && this.moving && this.position === position && this.columns[column]) animate('player', () => { this._show(column, true); return false; });
  }
  /* place in the frames of a column: [number of the frame, part of the way to the next one] */
  _place(column, position) {
    const u = position - column, x = (still.matches ? Math.floor(u) : smooth(u))*(this.columns[column].count - 1), i = Math.min(this.columns[column].count - 1, Math.floor(x));
    return [i, x - i];
  }
  _show(column, text) {
    const c = this.columns[column], [i, s] = this._place(column, this.position), size = c.states.length;
    if (this.shown !== c) { this.shown = c; this.p = new Float32Array(size); this.a = c.amplitude && new Float32Array(2*size); this.b = new Float32Array(3*this.n); text = true; }
    mix(c.probability, i, size, s, this.p);
    if (c.amplitude) mix(c.amplitude, i, 2*size, s, this.a);
    mix(c.bloch, i, 3*this.n, s, this.b);
    let trail = null;
    if (!still.matches) {                               // the path of the last column and a quarter
      trail = this.trail;
      for (let j = 0; j < TRAIL; j++) {
        let at = Math.max(0, this.position - 1.25*(1 - j/TRAIL)), k = Math.min(this.steps - 1, Math.floor(at));
        if (!this.columns[k]) at = k = column;          // not loaded (after a jump): start at this column
        const [f, r] = this._place(k, at);
        mix(this.columns[k].bloch, f, 3*this.n, r, trail, 3*this.n*j);
      }
    }
    this.onFrame(this.position, {column, states: c.states, probability: this.p, amplitude: this.a, bloch: this.b, trail}, text);
  }
}
