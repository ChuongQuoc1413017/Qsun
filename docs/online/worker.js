/* Created on Thursday Dec 24, 2026
   Python (Pyodide) in a background thread, so the page never freezes. app.js sends one message at a time and stops a
   program by ending this worker and starting a new one. */
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/';
const WORK = '/home/pyodide/work';                    // folder of the programs: uploaded and saved files
let pyodide, runner;

/* output of the programs: sent at once, but a loop with many prints (more than 100 in 100 ms) is sent in blocks */
const output = {
  text: '', stream: 'out', window: 0, sent: 0,
  decoders: {out: new TextDecoder(), err: new TextDecoder()},
  write(stream, bytes) {
    if (stream !== this.stream) { this.flush(); this.stream = stream; }
    this.text += this.decoders[stream].decode(bytes, {stream: true});
    if (Date.now() - this.window > 100) { this.window = Date.now(); this.sent = 0; }
    if (this.sent < 100 || this.text.length > 20000) this.flush();
    return bytes.length;
  },
  flush() {
    if (this.text) postMessage({type: 'output', stream: this.stream, text: this.text});
    this.text = '';
    this.sent++;
  }
};

const status = text => postMessage({type: 'status', text});

async function get(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response;
}

async function start({archive}) {
  status('Loading Python');
  const {loadPyodide} = await import(PYODIDE + 'pyodide.mjs');
  const files = Promise.all([get(archive).then(r => r.arrayBuffer()), get('runner.py').then(r => r.text())]);
  pyodide = await loadPyodide({indexURL: PYODIDE, env: {HOME: '/home/pyodide', MPLBACKEND: 'Agg'}});
  status('Loading NumPy');
  await pyodide.loadPackage('numpy', {messageCallback() {}});
  status('Loading Qsun');
  const [zip, source] = await files;
  pyodide.unpackArchive(zip, 'zip', {extractDir: '/home/pyodide/qsun'});
  pyodide.FS.writeFile('/home/pyodide/qsun/runner.py', source);
  pyodide.FS.mkdirTree(WORK);
  pyodide.FS.chdir(WORK);
  pyodide.setStdout({write: b => output.write('out', b)});
  pyodide.setStderr({write: b => output.write('err', b)});
  pyodide.setStdin({error: true});
  pyodide.runPython('import sys; sys.path.insert(0, "/home/pyodide/qsun")');
  runner = pyodide.pyimport('runner');
}

async function download(names) {
  if (!names.length) return;
  status('Downloading ' + names.join(', '));
  await pyodide.loadPackage(names, {messageCallback() {}});
  status('Running');
}

function files() {
  return pyodide.FS.readdir(WORK).filter(name => name !== '.' && name !== '..' && pyodide.FS.isFile(pyodide.FS.stat(`${WORK}/${name}`).mode));
}

/* run(code, figure) is run_code of runner.py for a program, or run_cell for a cell of a notebook */
async function execute(code, run) {
  // packages imported by the program itself; draw() imports matplotlib inside Qsun
  status('Running');
  await pyodide.loadPackagesFromImports(code, {messageCallback() {}});
  if (/\bdraw\w*\s*\(/.test(code)) await download(['matplotlib']);
  const figure = image => { output.flush(); postMessage({type: 'figure', image}); };
  let result = run(code, figure);
  for (let i = 0; i < 3 && result !== 'ok' && result !== 'error'; i++) {       // the name of a missing package
    output.flush();
    postMessage({type: 'clear'});
    await download([result]);
    result = run(code, figure);
  }
  output.flush();
  return {ok: result === 'ok', files: files()};
}

const actions = {
  start,
  code: ({code}) => execute(code, runner.run_code),
  cell: ({code, number}) => execute(code, (c, figure) => runner.run_cell(c, figure, number)),
  reset: () => { runner.reset_notebook(); },
  circuit: ({request}) => JSON.parse(runner.run_circuit(request)),
  frames: ({request}) => JSON.parse(runner.frames(request)),
  sweep: ({request}) => JSON.parse(runner.sweep(request)),
  table: ({request}) => JSON.parse(runner.table(request)),
  optimize: ({request}) => JSON.parse(runner.optimize(request)),
  importQasm: ({source}) => JSON.parse(runner.import_qasm(source)),
  write: ({name, data}) => { pyodide.FS.writeFile(`${WORK}/${name}`, new Uint8Array(data)); return files(); },
  read: ({name}) => pyodide.FS.readFile(`${WORK}/${name}`)
};

onmessage = async ({data}) => {
  try {
    postMessage({type: 'done', id: data.id, result: await actions[data.action](data)});
  } catch (error) {
    output.flush();
    // a Python error: only its last line ("ValueError: ...") is useful for the composer
    const text = String(error.message || error).trim();
    postMessage({type: 'failed', id: data.id, error: error.name === 'PythonError' ? text.split('\n').pop() : text});
  }
};
