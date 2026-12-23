/* Created on Friday Dec 25, 2026
   Line chart of an angle sweep, as SVG. series = [{name, values}], angles in radians between -2 pi and 2 pi */
const W = 720, H = 250, L = 64, R = 78, T = 14, B = 40;
const NS = 'http://www.w3.org/2000/svg';
const element = (tag, attributes, parent, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  parent?.append(e);
  return e;
};

/* range: [low, high] of the y axis; current: angle of the gate now; onPick(angle): click on the chart; onHover(text) */
export function sweepChart({angles, series, range, yLabel, current, onPick, onHover}) {
  const [low, high] = range, x0 = angles[0], x1 = angles.at(-1);
  const X = x => L + (x - x0)/(x1 - x0)*(W - L - R), Y = y => T + (high - y)/(high - low)*(H - T - B);
  const svg = element('svg', {viewBox: `0 0 ${W} ${H}`, class: 'chart', role: 'img',
    'aria-label': `${yLabel} for angles from -2 pi to 2 pi. ` + series.map(s => `${s.name}: from ${Math.min(...s.values).toFixed(3)} to ${Math.max(...s.values).toFixed(3)}`).join('; ')});
  for (let i = 0; i <= 4; i++) {
    const y = low + (high - low)*i/4;
    element('line', {class: 'grid', x1: L, x2: W - R, y1: Y(y), y2: Y(y)}, svg);
    element('text', {x: L - 8, y: Y(y) + 4, 'text-anchor': 'end'}, svg, String(Number(y.toFixed(3))).replace('-', '−'));
  }
  for (const [k, label] of [[-2, '−2π'], [-1, '−π'], [0, '0'], [1, 'π'], [2, '2π']]) element('text', {x: X(k*Math.PI), y: H - B + 18, 'text-anchor': 'middle'}, svg, label);
  element('text', {x: (L + W - R)/2, y: H - 4, 'text-anchor': 'middle'}, svg, 'angle (rad)');
  element('text', {transform: `translate(12 ${(T + H - B)/2}) rotate(-90)`, 'text-anchor': 'middle'}, svg, yLabel);
  if (current >= x0 && current <= x1) element('line', {class: 'current', x1: X(current), x2: X(current), y1: T, y2: H - B}, svg);

  // names at the end of the lines, moved apart when they overlap
  const ends = series.map((s, i) => ({i, y: Y(s.values.at(-1))})).sort((a, b) => a.y - b.y);
  ends.forEach((e, k) => { if (k) e.y = Math.max(e.y, ends[k - 1].y + 15); });
  const extra = Math.max(0, (ends.at(-1)?.y ?? 0) - (H - B));
  const lines = element('g', {class: 'lines'}, svg);
  series.forEach((s, i) => element('path', {class: `line s${i}`, d: s.values.map((v, k) => `${k ? 'L' : 'M'}${X(angles[k]).toFixed(1)} ${Y(v).toFixed(1)}`).join('')}, lines));
  if (current >= x0 && current <= x1) series.forEach((s, i) => {
    const x = (current - x0)/(x1 - x0)*(angles.length - 1), k = Math.min(angles.length - 2, Math.floor(x));
    element('circle', {class: `dot s${i}`, cx: X(current), cy: Y(s.values[k] + (x - k)*(s.values[k + 1] - s.values[k])), r: 5}, svg);
  });
  ends.forEach(e => element('text', {class: `label s${e.i}`, x: W - R + 8, y: e.y - extra + 4}, svg, series[e.i].name));

  const cursor = element('line', {class: 'cursor', y1: T, y2: H - B, visibility: 'hidden'}, svg);
  const nearest = e => {
    const r = svg.getBoundingClientRect(), x = x0 + ((e.clientX - r.left)/r.width*W - L)/(W - L - R)*(x1 - x0);
    return Math.max(0, Math.min(angles.length - 1, Math.round((x - x0)/(x1 - x0)*(angles.length - 1))));
  };
  svg.onpointermove = e => {
    const k = nearest(e);
    cursor.setAttribute('x1', X(angles[k]));
    cursor.setAttribute('x2', X(angles[k]));
    cursor.setAttribute('visibility', 'visible');
    onHover(`${(angles[k]/Math.PI).toFixed(3)}π: ` + series.map(s => `${s.name} = ${s.values[k].toFixed(3)}`).join(', '));
  };
  svg.onpointerleave = () => { cursor.setAttribute('visibility', 'hidden'); onHover(''); };
  svg.onclick = e => onPick(angles[nearest(e)]);
  return svg;
}
