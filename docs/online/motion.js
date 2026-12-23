/* Created on Thursday Dec 24, 2026
   One clock for all the animations drawn by JavaScript. It runs only while something moves, and the browser pauses it for a hidden page */
export const still = matchMedia('(prefers-reduced-motion: reduce)');           // the user asked the system for less motion
const tasks = new Map();
let waiting = 0;

function tick(now) {
  waiting = 0;
  for (const [name, task] of tasks) if (!task(now) && tasks.get(name) === task) tasks.delete(name);
  if (tasks.size) waiting ||= requestAnimationFrame(tick);
}
/* task(time in ms) draws one frame and returns true while it is not finished; a new task replaces the one with the same name */
export function animate(name, task) { tasks.set(name, task); waiting ||= requestAnimationFrame(tick); }
export const cancel = name => tasks.delete(name);

/* calls f when the colours of the page change */
export function onTheme(f) {
  new MutationObserver(f).observe(document.documentElement, {attributeFilter: ['data-theme']});
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', f);
}
