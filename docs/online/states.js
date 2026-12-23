/* Created on Thursday Dec 24, 2026
   Table of the basis states. Its rows are kept: a change moves the bars (transform, without a new layout) and rewrites only the
   numbers that are different */
const number = x => (Math.abs(x) < 5e-4 ? 0 : x).toFixed(3);
const write = (element, text) => {                       // keeps the text node
  const node = element.firstChild;
  if (!node) element.textContent = text; else if (node.data !== text) node.data = text;
};
/* colour of a phase: orange for 0, green for pi/2, blue for pi, violet for -pi/2 */
export const phaseColour = phase => `oklch(var(--phase-l) var(--phase-c) ${Math.round(65 + 180*phase/Math.PI)})`;

export class StateTable {
  constructor(table) {
    this.table = table;
    this.body = table.tBodies[0];
    this.rows = [];
  }
  _row(i) {
    while (this.rows.length <= i) {
      const tr = document.createElement('tr');
      tr.innerHTML = '<th scope="row"></th><td class="wide"><span class="track"><span class="clip"><span class="fill"></span></span><span class="marks"><span class="mark"></span></span></span><span class="value"></span></td>'
        + '<td class="num"></td><td class="amp"><span class="dial"><i></i></span><span></span></td>';
      const find = s => tr.querySelector(s);
      this.rows.push({tr, state: find('th'), fill: find('.fill'), mark: find('.mark'), value: find('.value'), count: find('.num'), dial: find('.dial'), needle: find('i'), amp: find('.amp > :last-child')});
      this.body.append(tr);
    }
    return this.rows[i];
  }
  _set(i, state, p, re, im, text) {
    const r = this._row(i), size = Math.hypot(re, im), turned = size > 1e-3, phase = turned ? Math.atan2(im, re) : 0;
    r.fill.style.transform = `translateX(${(100*p - 100).toFixed(2)}%)`;
    r.fill.style.backgroundColor = r.needle.style.backgroundColor = turned ? phaseColour(phase) : '';
    if (turned) r.needle.style.transform = `rotate(${(-phase).toFixed(3)}rad)`;
    if (!text) return;
    r.tr.hidden = false;
    write(r.state, state);
    write(r.value, number(p));
    r.tr.classList.toggle('zero', p < 1e-9);
    r.dial.classList.toggle('on', turned);
    r.dial.title = turned ? `phase ${(phase/Math.PI).toFixed(3)} π` : 'zero amplitude';
    const b = number(im);
    write(r.amp, `${number(re)} ${b.startsWith('-') ? '−' : '+'} ${b.replace('-', '')}i`.replace(/^-/, '−'));
  }
  /* result of a simulation; amplitude is null with noise */
  show({rows, shots}, noisy) {
    this.table.classList.remove('moving');
    this.table.classList.toggle('no-shots', !shots);
    this.table.classList.toggle('no-amp', noisy);
    rows.forEach((row, i) => {
      this._set(i, row.state, row.probability, ...(row.amplitude || [0, 0]), true);
      const r = this.rows[i];
      write(r.count, String(row.count));
      r.mark.hidden = !row.count;
      r.mark.style.transform = `translateX(calc(${100*row.count/(shots || 1)}% - 1px))`;
      r.mark.title = `${row.count} of ${shots} shots`;
    });
    this.rows.splice(rows.length).forEach(r => r.tr.remove());
  }
  /* one frame of the player: the shots are hidden, and the table does not get shorter while it moves */
  frame(states, probability, amplitude, text) {
    this.table.classList.add('moving');
    this.table.classList.toggle('no-amp', !amplitude);
    for (let i = 0; i < Math.max(states.length, this.rows.length); i++) {
      const inside = i < states.length;
      this._set(i, inside ? states[i] : ' ', inside ? probability[i] : 0, inside && amplitude ? amplitude[2*i] : 0, inside && amplitude ? amplitude[2*i + 1] : 0, text);
    }
  }
}
