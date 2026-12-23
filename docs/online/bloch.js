/* Created on Thursday Dec 24, 2026
   Bloch spheres on small 2D canvases: one per qubit, kept and drawn again only when something changes. Drag to turn them */
import {animate, cancel, onTheme, still} from './motion.js';

const SIZE = 104, R = 37, C = SIZE/2, TRAIL = 24;
const VIEW = [0.42, 0.32];                              // turn around z, height of the eye (radians): y to the right, x towards the reader
const number = v => (Math.abs(v) < 5e-3 ? 0 : v).toFixed(2).replace('-', '−');

/* from a to b at 0 <= s <= 1: turns the direction and changes the length, so a pure state stays on the sphere */
function between(a, b, s, out, k) {
  const la = Math.hypot(a[k], a[k + 1], a[k + 2]), lb = Math.hypot(b[k], b[k + 1], b[k + 2]);
  if (la < 0.02 || lb < 0.02) { for (let i = k; i < k + 3; i++) out[i] = a[i] + s*(b[i] - a[i]); return; }
  const u = [a[k]/la, a[k + 1]/la, a[k + 2]/la], v = [b[k]/lb, b[k + 1]/lb, b[k + 2]/lb];
  const c = Math.max(-1, Math.min(1, u[0]*v[0] + u[1]*v[1] + u[2]*v[2]));
  let w = v.map((x, i) => x - c*u[i]), size = Math.hypot(...w);
  if (size < 1e-3) {                                    // the same or the opposite direction: any perpendicular one
    w = Math.abs(u[0]) < 0.9 ? [1 - u[0]*u[0], -u[0]*u[1], -u[0]*u[2]] : [-u[1]*u[0], 1 - u[1]*u[1], -u[1]*u[2]];
    size = Math.hypot(...w);
  }
  const angle = s*Math.acos(c), length = la + s*(lb - la);
  for (let i = 0; i < 3; i++) out[k + i] = length*(Math.cos(angle)*u[i] + Math.sin(angle)*w[i]/size);
}

export class Spheres {
  constructor(element) {
    Object.assign(this, {element, items: [], now: new Float32Array(0), trail: null, turn: VIEW[0], tilt: VIEW[1], seen: true});
    this._colours();
    this._camera();
    onTheme(() => { this._colours(); this.draw(); });
    new IntersectionObserver(([e]) => { this.seen = e.isIntersecting; if (this.seen) this.draw(); }).observe(element);
    element.onpointerdown = e => {
      if (e.button || !e.target.closest('canvas')) return;
      const {turn, tilt} = this;
      element.setPointerCapture(e.pointerId);
      element.onpointermove = m => this.look(turn - (m.clientX - e.clientX)/70, tilt + (m.clientY - e.clientY)/70);
      element.onpointerup = element.onpointercancel = () => { element.onpointermove = null; };
    };
    element.ondblclick = () => this.look(...VIEW);
    element.onkeydown = e => {
      const step = {ArrowLeft: [0.15, 0], ArrowRight: [-0.15, 0], ArrowUp: [0, 0.15], ArrowDown: [0, -0.15]}[e.key];
      if (step) this.look(this.turn + step[0], this.tilt + step[1]); else if (e.key === 'Home') this.look(...VIEW); else return;
      e.preventDefault();
    };
  }
  look(turn, tilt) {
    this.turn = turn;
    this.tilt = Math.max(-1.5, Math.min(1.5, tilt));
    this._camera();
    animate('look', () => { this.draw(); return false; });                      // at most one drawing per frame
  }
  /* new vectors [[x, y, z], ...]: the arrows turn to them in a quarter of a second */
  show(vectors) {
    const next = Float32Array.from(vectors.flat());
    cancel('spheres');
    if (next.length === this.now.length && next.every((x, i) => Math.abs(x - this.now[i]) < 1e-3)) { this.now = next; this._text(); return; }
    this.trail = null;
    if (still.matches || next.length !== this.now.length) { this.now = next; this._count(); this.draw(); this._text(); return; }
    const from = this.now.slice(), start = performance.now();
    animate('spheres', time => {
      const s = Math.min(1, Math.max(0, (time - start)/250)), ease = 1 - (1 - s)**3;
      for (let k = 0; k < next.length; k += 3) between(from, next, ease, this.now, k);
      if (s === 1) this.now = next;
      this.draw();
      if (s === 1) this._text();
      return s < 1;
    });
  }
  /* one frame of the player. trail: positions of all the qubits at some earlier times, oldest first */
  frame(vectors, trail, text) {
    cancel('spheres');
    this.now = vectors;
    this.trail = trail;
    this._count();
    this.draw();
    if (text) this._text();
  }
  _count() {
    const n = this.now.length/3, ratio = Math.min(2, devicePixelRatio || 1);
    while (this.items.length > n) this.items.pop().figure.remove();
    while (this.items.length < n) {
      const figure = document.createElement('figure'), canvas = document.createElement('canvas'), caption = document.createElement('figcaption');
      canvas.width = canvas.height = SIZE*ratio;
      canvas.setAttribute('aria-hidden', true);                                // the numbers are in the caption
      caption.innerHTML = `<b>q${this.items.length}</b><span></span><span></span><span></span>`;
      figure.append(canvas, caption);
      this.element.append(figure);
      const context = canvas.getContext('2d');
      context.scale(ratio, ratio);
      context.lineCap = 'round';
      context.textAlign = 'center';
      context.textBaseline = 'middle';
      this.items.push({figure, context, spans: caption.querySelectorAll('span')});
    }
  }
  _text() {
    this.items.forEach(({spans}, q) => ['x', 'y', 'z'].forEach((axis, i) => {
      const text = `${axis} ${number(this.now[3*q + i])}`;
      if (spans[i].textContent !== text) spans[i].textContent = text;
    }));
  }
  _colours() {
    const style = getComputedStyle(document.documentElement);
    this.colour = Object.fromEntries(['panel', 'line', 'strong-line', 'muted', 'mix', 'bg'].map(name => [name, style.getPropertyValue('--' + name).trim()]));
  }
  /* position on the canvas, and depth (positive: in front) */
  _point(x, y, z) {
    const [st, ct, sp, cp] = this.angles, side = y*ct - x*st, front = x*ct + y*st;
    return [C + R*side, C - R*(z*cp - front*sp), front*cp + z*sp];
  }
  /* the grid of the sphere is the same for all the qubits: two paths, made again only when the view turns */
  _camera() {
    this.angles = [Math.sin(this.turn), Math.cos(this.turn), Math.sin(this.tilt), Math.cos(this.tilt)];
    this.front = new Path2D();
    this.back = new Path2D();
    for (const circle of [(c, s) => [c, s, 0], (c, s) => [c, 0, s], (c, s) => [0, c, s]]) {
      let last = this._point(...circle(1, 0));
      for (let i = 1; i <= 48; i++) {
        const p = this._point(...circle(Math.cos(i*Math.PI/24), Math.sin(i*Math.PI/24))), path = p[2] + last[2] > 0 ? this.front : this.back;
        path.moveTo(last[0], last[1]);
        path.lineTo(p[0], p[1]);
        last = p;
      }
    }
    this.labels = [['0', 0, 0, 1], ['1', 0, 0, -1], ['x', 1, 0, 0], ['y', 0, 1, 0]].map(([text, x, y, z]) => [text, ...this._point(1.24*x, 1.24*y, 1.24*z)]);
  }
  draw() { if (this.seen) for (let q = 0; q < this.items.length; q++) this._draw(this.items[q].context, q); }
  _draw(g, q) {
    const {colour} = this, line = (x1, y1, x2, y2) => { g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke(); };
    g.globalAlpha = 1;
    g.clearRect(0, 0, SIZE, SIZE);
    g.beginPath();
    g.arc(C, C, R, 0, 2*Math.PI);
    g.fillStyle = colour.panel;
    g.fill();
    g.lineWidth = 1;
    g.strokeStyle = colour['strong-line'];
    g.stroke();
    g.globalAlpha = 0.35;
    g.stroke(this.back);
    g.globalAlpha = 0.8;
    g.stroke(this.front);
    g.font = '10px ui-monospace, Menlo, Consolas, monospace';
    g.fillStyle = colour.muted;
    for (const [text, x, y, depth] of this.labels) { g.globalAlpha = depth < -0.1 ? 0.5 : 1; g.fillText(text, x, y); }

    const k = 3*q, [x, y, z] = [this.now[k], this.now[k + 1], this.now[k + 2]], tip = this._point(x, y, z);
    g.strokeStyle = g.fillStyle = colour.mix;
    if (this.trail) {
      g.lineWidth = 2;
      g.lineCap = 'butt';                               // no dots where the parts of the path meet
      const step = this.now.length, parts = this.trail.length/step;
      let last = null;
      for (let i = 0; i <= parts; i++) {
        const p = i === parts ? tip : this._point(this.trail[i*step + k], this.trail[i*step + k + 1], this.trail[i*step + k + 2]);
        if (last && Math.hypot(p[0] - last[0], p[1] - last[1]) > 0.05) { g.globalAlpha = 0.6*i/parts; line(last[0], last[1], p[0], p[1]); }
        last = p;
      }
      g.lineCap = 'round';
    }
    if (Math.hypot(x, y) > 0.05 && Math.abs(z) > 0.05) {                       // where the arrow is above or below the equator
      const foot = this._point(x, y, 0);
      g.globalAlpha = 0.5;
      g.lineWidth = 1;
      g.setLineDash([2, 3]);
      line(tip[0], tip[1], foot[0], foot[1]);
      g.setLineDash([]);
    }
    g.globalAlpha = tip[2] < -0.05 ? 0.65 : 1;
    g.lineWidth = 2.6;
    if (Math.hypot(x, y, z) > 0.01) line(C, C, tip[0], tip[1]);
    g.beginPath();
    g.arc(tip[0], tip[1], 3.8 + 0.8*tip[2], 0, 2*Math.PI);
    g.fill();
  }
}
export {TRAIL};
