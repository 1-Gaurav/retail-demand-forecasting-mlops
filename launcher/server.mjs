import { launcherVersion } from './config.mjs';
import { createServer } from 'node:http';
import { spawn } from 'node:child_process';
import { existsSync, statSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';
import { createInfrastructure, services } from './infrastructure.mjs';
import { createResults, parseCsv } from './results.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const ui = resolve(root, '.launcher', 'ui');
const port = Number(process.env.MLOPS_LAUNCHER_PORT ?? 4173);
if (!Number.isInteger(port) || port < 1024 || port > 65535) throw new Error('MLOPS_LAUNCHER_PORT must be 1024–65535.');
const origin = `http://127.0.0.1:${port}`;
const localhost = `http://localhost:${port}`;
const projectId = createHash('sha256').update(process.platform === 'win32' ? root.toLowerCase() : root).digest('hex');
const results = createResults(root);
const logs = [];
const steps = [];
let phase = { id: 'bootstrap', message: 'Preparing the control center', state: 'working' };
let operation = 'startup';
let pipelineOperation = false;
let pipelineState = null;
let pipelineRunId = null;
const frontend = { name: 'Prediction frontend', url: localhost + '/' };
function frontendHealth() {
  return { ...frontend, state: uiReady ? 'healthy' : 'starting',
    detail: uiReady ? 'Assets available' : 'Preparing frontend assets' };
}
let uiReady = false;
let sequence = 0;
let serviceState = services.map(service => ({ ...service, state: 'unknown', detail: 'Checking', url: `http://localhost:${service.port}${service.page}` }));
let refreshing;

function log(message) {
  const clean = String(message).replace(/\x1b\[[0-?]*[ -/]*[@-~]/g, '').replace(/[\x00-\x08\x0b-\x1f]/g, '').trim();
  if (!clean || /password|authorization:|access_token|secret[_ -]?key/i.test(clean)) return;
  if (pipelineOperation) {
    const submitted = /^Started Airflow run (\S+)/.exec(clean);
    if (submitted) pipelineRunId = submitted[1];
    if (submitted || clean.startsWith('Airflow  ')) pipelineState = clean;
  }
  logs.push({ id: ++sequence, time: new Date().toISOString(), text: clean.slice(0, 1800) });
  if (logs.length > 500) logs.shift();
}

function progress(id, message, state = 'working') {
  phase = { id, message, state };
  steps.push(phase);
  if (steps.length > 16) steps.shift();
  log(message);
  console.log(message);
}

const infrastructure = createInfrastructure(root, log, progress);

function refreshHealth() {
  refreshing ??= infrastructure.health()
    .then(value => { serviceState = value; })
    .finally(() => { refreshing = undefined; });
  return refreshing;
}

const chromePaths = [
  process.env.MLOPS_CHROME_PATH,
  process.env.ProgramFiles && join(process.env.ProgramFiles, 'Google', 'Chrome', 'Application', 'chrome.exe'),
  process.env['ProgramFiles(x86)'] && join(process.env['ProgramFiles(x86)'], 'Google', 'Chrome', 'Application', 'chrome.exe'),
  process.env.LOCALAPPDATA && join(process.env.LOCALAPPDATA, 'Google', 'Chrome', 'Application', 'chrome.exe'),
].filter(Boolean);

function openChrome(urls) {
  const chrome = chromePaths.find(existsSync) ?? (process.platform !== 'win32' ? 'google-chrome' : undefined);
  if (!chrome) throw new Error('Google Chrome executable was not found. Open ' + origin + ' in your browser.');
  const child = spawn(chrome, urls, { detached: true, stdio: 'ignore', windowsHide: false });
  child.on('error', error => log('Chrome: ' + error.message));
  child.unref();
}

async function execute(action, requestedWorkers) {
  try {
    if (action === 'start' || action === 'restart') {
      const preserved = await infrastructure.start(action === 'restart', health => { serviceState = health; }, requestedWorkers);
      if (preserved) {
        const unavailable = serviceState.filter(service => service.state !== 'healthy')
          .map(service => `${service.name} (${service.detail})`).join(', ');
        progress('ready', unavailable ? `Airflow run preserved. Services needing attention: ${unavailable}`
          : 'Airflow run preserved. All six services are ready.', unavailable ? 'degraded' : 'ready');
      } else {
        progress('ready', 'All six services are ready', 'ready');
      }
    } else if (action === 'stop') {
      await infrastructure.stop();
      await refreshHealth();
      progress('stopped', 'Project services stopped', 'idle');
    } else if (action === 'pipeline') {
      await infrastructure.pipeline();
      pipelineState = 'Pipeline completed and verified results were published.';
    }
  } catch (error) {
    if (action === 'pipeline') pipelineState = error.message;
    else progress('error', error.message, 'error');
  } finally {
    if (action === 'pipeline') pipelineOperation = false;
    else operation = null;
  }
}

function respond(response, status, content, headers = {}) {
  response.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff',
    'Referrer-Policy': 'no-referrer',
    'Content-Security-Policy': "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
    ...headers,
  });
  response.end(Buffer.isBuffer(content) || typeof content === 'string' ? content : JSON.stringify(content));
}

const types = { html: 'text/html; charset=utf-8', js: 'text/javascript; charset=utf-8', css: 'text/css; charset=utf-8',
  png: 'image/png', svg: 'image/svg+xml', webp: 'image/webp', jpg: 'image/jpeg' };

const auditReports = new Set([
  'airflow_task_status.csv', 'mlflow_runs.csv', 'test_case_details.csv', 'test_summary.csv',
  'model_training_summary.csv', 'model_metrics.csv', 'xgboost_results.csv',
  'prophet_results.csv', 'lstm_results.csv',
]);

const server = createServer(async (request, response) => {
  try {
    if (![`127.0.0.1:${port}`, `localhost:${port}`].includes(request.headers.host)) {
      return respond(response, 403, { error: 'This control center is local only.' });
    }
    const url = new URL(request.url, origin);
    if (request.method === 'POST') {
      if (![origin, localhost].includes(request.headers.origin) || request.headers['x-mlops-launcher'] !== '1') {
        return respond(response, 403, { error: 'Action must originate in this control center.' });
      }
      const action = url.pathname.split('/').pop();
      if (url.pathname !== '/api/action/' + action) return respond(response, 404, { error: 'Action unavailable' });
      if (action === 'refresh') {
        await refreshHealth();
        return respond(response, 200, { services: serviceState, frontend: frontendHealth() });
      }
      if (action === 'dashboards') {
        openChrome(serviceState.map(service => service.url));
        return respond(response, 200, { accepted: true });
      }
      if (!['start', 'stop', 'restart', 'pipeline'].includes(action)) return respond(response, 404, { error: 'Action unavailable' });
      if (action === 'pipeline') {
        if (pipelineOperation || operation) return respond(response, 409, { error: 'An operation is already running.' });
        pipelineOperation = true;
        pipelineRunId = null;
        pipelineState = 'Pipeline requested. Waiting for Airflow submission and completion.';
        void execute(action);
        return respond(response, 202, { accepted: true });
      }
      if (operation) return respond(response, 409, { error: 'An operation is already running.', operation });
      if (pipelineOperation && action !== 'start') {
        return respond(response, 409, { error: 'Wait for the pipeline operation before stopping or restarting.' });
      }
      operation = action;
      steps.length = 0;
      progress(action, { start: 'Starting project services', stop: 'Checking before stopping services', restart: 'Preparing to restart services', pipeline: 'Preparing a new pipeline run' }[action]);
      void execute(action, request.headers['x-mlops-ray-workers']);
      return respond(response, 202, { accepted: true });
    }
    if (request.method !== 'GET') return respond(response, 405, { error: 'Method unavailable' });
    if (url.pathname === '/api/identity') return respond(response, 200, { projectId, pid: process.pid, version: launcherVersion });
    if (url.pathname === '/api/state') return respond(response, 200, { phase, steps, operation, pipelineOperation, pipelineState, pipelineRunId, frontend: frontendHealth(), services: serviceState, logs });
    if (url.pathname === '/api/results') return respond(response, 200, { result: await results.describe(url.searchParams.get('sku')) });
    if (url.pathname === '/api/dataset') {
      const content = await readFile(join(root, 'results', 'dataset_validation.json'), 'utf8');
      return respond(response, 200, JSON.parse(content));
    }
    if (url.pathname === '/api/report') {
      const name = url.searchParams.get('file');
      if (!auditReports.has(name)) return respond(response, 404, { error: 'Report unavailable' });
      const csv = await readFile(join(root, 'results', name), 'utf8');
      if (url.searchParams.has('download')) {
        return respond(response, 200, csv, {
          'Content-Type': 'text/csv; charset=utf-8', 'Content-Disposition': `attachment; filename="${name}"`,
        });
      }
      return respond(response, 200, { rows: parseCsv(csv) });
    }
    if (url.pathname === '/api/download') {
      const archive = await results.download();
      if (!archive) return respond(response, 404, { error: 'No verified results are available.' });
      return respond(response, 200, Buffer.from(archive.bytes), {
        'Content-Type': 'application/zip', 'Content-Disposition': `attachment; filename="${archive.filename}"`,
      });
    }
    if (url.pathname.startsWith('/api/')) return respond(response, 404, { error: 'Endpoint unavailable' });
    if (!uiReady && url.pathname === '/') return respond(response, 503, 'Preparing the control center. Watch the launcher terminal for build progress.', { 'Content-Type': 'text/plain; charset=utf-8' });
    const path = resolve(ui, '.' + (url.pathname === '/' ? '/index.html' : decodeURIComponent(url.pathname)));
    const type = types[path.split('.').pop()];
    if (!path.startsWith(ui + sep) || !type) return respond(response, 404, { error: 'File unavailable' });
    const data = await readFile(path);
    return respond(response, 200, data, { 'Content-Type': type });
  } catch (error) {
    if (error.code !== 'ENOENT') log(error.message);
    respond(response, error.code === 'ENOENT' ? 404 : 500, { error: error.code === 'ENOENT' ? 'File unavailable' : 'Request could not complete. See Live Logs.' });
  }
});

async function listen() {
  try {
    await new Promise((resolveListen, reject) => {
      server.once('error', reject);
      server.listen(port, '127.0.0.1', resolveListen);
    });
    return true;
  } catch (error) {
    if (error.code !== 'EADDRINUSE') throw error;
    const identity = await fetch(origin + '/api/identity', { signal: AbortSignal.timeout(3000) })
      .then(response => response.json()).catch(() => null);
    if (identity?.projectId !== projectId) throw new Error(`Launcher port ${port} is already in use. Choose a free MLOPS_LAUNCHER_PORT.`);
    console.log(`Control center already running at ${origin} (PID ${identity.pid}).`);
    return false;
  }
}

async function main() {
  if (!await listen()) return;
  const shutdown = () => {
    infrastructure.close();
    server.close();
    process.exit(0);
  };
  process.once('SIGINT', shutdown);
  process.once('SIGTERM', shutdown);
  const assets = ['index.html', 'app.js', 'app.css', 'sigmoid-logo.png'];
  const hasAssets = () => assets.every(file => existsSync(join(ui, file)));
  try {
    const builder = join(root, 'node_modules', 'esbuild-wasm', 'package.json');
    const sources = ['launcher/main.jsx', 'launcher/index.html', 'launcher/style.css',
      'launcher/build.mjs', 'launcher/public/sigmoid-logo.png', 'package-lock.json'];
    const newestSource = Math.max(...sources.map(file => statSync(join(root, file)).mtimeMs));
    const built = assets.every(file => existsSync(join(ui, file)) && statSync(join(ui, file)).mtimeMs >= newestSource);
    if (!built && !existsSync(builder)) {
      const npmCli = process.env.npm_execpath ?? join(resolve(process.execPath, '..'), 'node_modules', 'npm', 'bin', 'npm-cli.js');
      progress('dependencies', 'Installing locked launcher dependencies');
      const npm = process.platform === 'win32' ? [process.execPath, npmCli] : ['npm'];
      await infrastructure.run([...npm, 'ci', '--no-fund', '--no-audit'], { timeout: 360000, live: true });
    }
    if (!built) await infrastructure.run([process.execPath, join(root, 'launcher', 'build.mjs')], { timeout: 120000 });
    uiReady = true;
    console.log(`Sigmoid MLOps Control Center · ${origin}`);
  } catch (error) {
    if (!hasAssets()) {
      progress('error', error.message, 'error');
      infrastructure.close();
      server.close();
      process.exitCode = 1;
      return;
    }
    uiReady = true;
    log(`Frontend rebuild failed. Serving the installed assets: ${error.message}`);
  }
  if (process.env.MLOPS_LAUNCHER_NO_BROWSER !== '1') {
    try { openChrome([localhost + '/']); } catch (error) { log(error.message); console.warn(error.message); }
  }
  const refreshLoop = async () => {
    while (server.listening) {
      if (!operation) await refreshHealth().catch(error => log(error.message));
      await delay(8000, undefined, { ref: false });
    }
  };
  void refreshLoop();
  const existing = await results.latest().catch(error => { log(error.message); return null; });
  if (existing) log(`Loaded verified forecasts from ${existing.airflowRun}`);
  if (process.env.MLOPS_LAUNCHER_EXTERNAL_START === '1') {
    operation = null;
    progress('ready', 'Control center is ready', 'ready');
  } else {
    await execute('start');
  }
}

main().catch(error => { console.error(error.message); process.exitCode = 1; });
