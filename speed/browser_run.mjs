import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { cpus, hostname, tmpdir, totalmem } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const MAC = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const CH = process.env.CHROME || (existsSync(MAC) ? MAC : 'google-chrome');
const OUT = process.env.OUT || join(ROOT, 'runs', 'browser');
const SLIDE = process.argv[2] === 'slide';
const WEB = resolve(process.env.WEB || (SLIDE ? join(ROOT, '..', 'TinyCellViM-web') : join(ROOT, 'web')));
const PORT = +(process.env.PORT || 9351);
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const [cmd, ...args] = process.argv.slice(2);
if (!['readout', 'slide'].includes(cmd) || (cmd === 'slide' && args.length < 2)) {
  console.error('node speed/browser_run.mjs readout [name]\nnode speed/browser_run.mjs slide <he|ihc> <slide file> [name]');
  process.exit(2);
}
if (!existsSync(join(WEB, SLIDE ? 'index.html' : 'readout.html'))) {
  console.error(SLIDE ? `no index.html in ${WEB}: set WEB to a copy of the TinyCellViM-web repository` : `no readout.html in ${WEB}`);
  process.exit(2);
}
const name = ((cmd === 'slide' ? args[2] : args[0]) || hostname()).replace(/[^a-z0-9]+/gi, '-');
mkdirSync(OUT, { recursive: true });

const profile = mkdtempSync(join(tmpdir(), 'tcv-chrome-'));
const flags = [process.env.HEADLESS === '0' ? null : '--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`, '--no-first-run',
  '--no-default-browser-check', '--window-size=1400,900', ...(process.env.CHROME_FLAGS || '').split(/\s+/).filter(Boolean), 'about:blank'].filter(Boolean);
const chrome = spawn(CH, flags, { stdio: 'ignore' });
const stop = () => { try { chrome.kill(); } catch (e) { } try { rmSync(profile, { recursive: true, force: true }); } catch (e) { } };
process.on('SIGINT', () => { stop(); process.exit(1); });
process.on('SIGTERM', () => { stop(); process.exit(1); });

async function attach(target) {
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((ok, no) => { ws.onopen = ok; ws.onerror = no; });
  let id = 0;
  const pending = new Map(), logs = [];
  const send = (method, params = {}) => new Promise((ok) => { pending.set(++id, ok); ws.send(JSON.stringify({ id, method, params })); });
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.id) { pending.get(d.id)(d); pending.delete(d.id); return; }
    if (d.method === 'Runtime.exceptionThrown') logs.push('exception: ' + (d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text));
    if (d.method === 'Page.javascriptDialogOpening') { logs.push('dialog: ' + d.params.message); send('Page.handleJavaScriptDialog', { accept: true }); }
  };
  await send('Page.enable'); await send('Runtime.enable');
  const ev = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.error || r.result.exceptionDetails) throw new Error(JSON.stringify(r.error || r.result.exceptionDetails).slice(0, 600));
    return r.result.result.value;
  };
  return { ev, send, logs };
}

try {
  let version = null;
  for (let i = 0; ; i++) {
    try { version = await (await fetch(`http://127.0.0.1:${PORT}/json/version`)).json(); break; } catch (e) { if (i > 150) throw new Error('Chrome did not start: ' + CH); await sleep(200); }
  }
  const tab = await (await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`, { method: 'PUT' })).json();
  const p = await attach(tab);
  await p.send('Page.bringToFront');
  const machine = { name, host: hostname(), cpu: cpus()[0]?.model, cores: cpus().length, ram_gb: Math.round(totalmem() / 2 ** 30), platform: process.platform, browser: version.Browser,
    headless: process.env.HEADLESS !== '0', flags: process.env.CHROME_FLAGS || '' };
  const t0 = Date.now();
  const since = () => Math.round((Date.now() - t0) / 1000);

  if (cmd === 'readout') {
    await p.send('Page.navigate', { url: pathToFileURL(join(WEB, 'readout.html')).href + '?name=' + name });
    let r = null;
    for (let last = 0; ;) {
      r = await p.ev('window.__READOUT__ ? JSON.stringify(window.__READOUT__) : ""').catch(() => '');
      r = r ? JSON.parse(r) : null;
      if (r && (r.done || r.error)) break;
      if (since() > 1800) throw new Error('no result after 30 minutes');
      if (Date.now() - last > 20000) { last = Date.now(); console.log(`readout: ${(await p.ev('document.getElementById("log").textContent').catch(() => '')).trim().split('\n').pop()} (${since()} s)`); }
      await sleep(500);
    }
    console.log(await p.ev('document.getElementById("log").textContent'));
    const file = join(OUT, `${name}_readout.json`);
    writeFileSync(file, JSON.stringify({ machine, ...r }, null, 1));
    console.log('written ' + file);
    if (r.error) process.exitCode = 1;
  } else {
    const [task, slide] = args;
    const path = resolve(slide);
    if (!existsSync(path)) throw new Error('no such slide: ' + path);
    await p.send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 800, deviceScaleFactor: 1, mobile: false });
    await p.send('Page.navigate', { url: pathToFileURL(join(WEB, 'index.html')).href + '?task=' + task });
    for (let i = 0; !(await p.ev('document.readyState === "complete" && !!window.__TCV__').catch(() => false)); i++) { if (i > 150) throw new Error('the page did not load'); await sleep(200); }
    await sleep(500);
    const doc = await p.send('DOM.getDocument', {});
    const node = await p.send('DOM.querySelector', { nodeId: doc.result.root.nodeId, selector: '#file' });
    await p.send('DOM.setFileInputFiles', { files: [path], nodeId: node.result.nodeId });
    let st = {};
    for (let last = 0; ;) {
      st = JSON.parse(await p.ev(`(() => { const S = window.__TCV__, r = S.res, s = S.src, sub = document.getElementById('sub');
        return JSON.stringify({ done: !!(r && r.done), bad: sub.className === 'bad' ? sub.textContent : '', busy: document.getElementById('busy').textContent,
          task: ${JSON.stringify(task)}, slide: S.name, W: s && s.W, H: s && s.H, mpp: s && s.mpp, bytes: s && s.bytes,
          tiles: r && r.tiles_run, seconds: r && r.seconds, n: r && r.n, counts: r && r.counts, gpu: r && r.gpu, dab_threshold: (r && r.threshold) || null, strength: (r && r.strength) || null,
          big: document.getElementById('big').textContent, unit: document.getElementById('unit').textContent, foot: document.getElementById('foot').textContent }); })()`));
      if (st.done || st.bad) break;
      if (p.logs.length) throw new Error(p.logs.join(' ; '));
      if (Date.now() - last > 30000) { last = Date.now(); console.log(`${task}: ${st.busy || 'starting'} (${since()} s)`); }
      await sleep(500);
    }
    if (!st.done) throw new Error(st.bad);
    await sleep(1500);
    const stem = join(OUT, `${name}_${task}_${basename(path).split('.')[0]}`);
    const shot = await p.send('Page.captureScreenshot', { format: 'jpeg', quality: 88 });
    if (shot.result) writeFileSync(stem + '.jpg', Buffer.from(shot.result.data, 'base64'));
    delete st.done; delete st.bad; delete st.busy;
    st.seconds = +st.seconds.toFixed(2); st.ms_per_tile = +(1000 * st.seconds / st.tiles).toFixed(2);
    writeFileSync(stem + '.json', JSON.stringify({ machine, ...st, wall_seconds: since(), taken: new Date().toISOString() }, null, 1));
    console.log(`${task}: ${st.big} ${st.unit} · ${st.foot}`);
    console.log('written ' + stem + '.json');
  }
} catch (e) {
  console.error('FAILED: ' + (e && e.message || e));
  process.exitCode = 1;
} finally { stop(); }
