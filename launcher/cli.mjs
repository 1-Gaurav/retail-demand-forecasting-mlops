import { launcherVersion } from './config.mjs';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { closeSync, mkdirSync, openSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';
import { setTimeout as delay } from 'node:timers/promises';

const root = fileURLToPath(new URL('../', import.meta.url));
const port = Number(process.env.MLOPS_LAUNCHER_PORT ?? 4173);
const origin = `http://127.0.0.1:${port}`;
const frontendUrl = `http://localhost:${port}/`;
const projectId = createHash('sha256').update(process.platform === 'win32' ? root.toLowerCase() : root).digest('hex');
const headers = { Origin: origin, 'X-MLOps-Launcher': '1' };
const started = performance.now();

async function get(path) {
  const response = await fetch(origin + path, { signal: AbortSignal.timeout(3000) });
  if (!response.ok) throw new Error(`Launcher HTTP ${response.status}`);
  return response.json();
}

async function identity() {
  const current = await get('/api/identity').catch(() => null);
  if (current && current.projectId !== projectId) throw new Error(`Launcher port ${port} belongs to another checkout.`);
  return current;
}

async function connect() {
  const current = await identity();
  if (current?.version === launcherVersion) {
    while ((await get('/api/state')).operation === 'startup') await delay(250);
    return;
  }
  if (current) {
    // The prior control center has no shutdown API. Its identity is checkout-specific.
    for (;;) {
      const state = await get('/api/state');
      if (state.pipelineOperation || state.operation === 'pipeline') {
        return false;
      }
      if (!state.operation) break;
      await delay(500);
    }
    if ((await identity())?.pid === current.pid) process.kill(current.pid);
    for (let attempt = 0; attempt < 30 && await identity(); attempt++) await delay(100);
    if (await identity()) throw new Error('Close the previous control center and retry.');
  }
  mkdirSync(new URL('../.launcher/', import.meta.url), { recursive: true });
  const log = openSync(new URL('../.launcher/control-center.log', import.meta.url), 'a');
  let spawnError;
  try {
    const child = spawn(process.execPath, [fileURLToPath(new URL('server.mjs', import.meta.url))], {
      cwd: root, env: { ...process.env, MLOPS_LAUNCHER_NO_BROWSER: '1', MLOPS_LAUNCHER_EXTERNAL_START: '1' },
      detached: true, windowsHide: true, stdio: ['ignore', log, log],
    });
    child.once('error', error => { spawnError = error; });
    child.once('exit', code => {
      if (code !== 0) spawnError = new Error('Control center startup failed. See .launcher/control-center.log.');
    });
    child.unref();
  } finally {
    closeSync(log);
  }
  const deadline = performance.now() + 490000;
  while (performance.now() < deadline) {
    if (spawnError) throw spawnError;
    if ((await identity())?.version === launcherVersion && (await get('/api/state')).operation !== 'startup') return;
    await delay(250);
  }
  throw new Error('Control center did not bind its port. See .launcher/control-center.log.');
}

function openBrowser(url) {
  if (process.env.MLOPS_LAUNCHER_NO_BROWSER === '1') return;
  const command = process.platform === 'win32' ? ['rundll32.exe', 'url.dll,FileProtocolHandler']
    : process.platform === 'darwin' ? ['open'] : ['xdg-open'];
  const child = spawn(command[0], [...command.slice(1), url], { stdio: 'ignore', detached: true });
  child.on('error', () => console.warn(`Open ${url} in your browser.`));
  child.unref();
}

async function action(name) {
  const response = await fetch(origin + '/api/action/' + name, {
    method: 'POST',
    headers: name === 'start' ? { ...headers, 'X-MLOps-Ray-Workers': process.env.MLOPS_RAY_WORKERS ?? '3' } : headers,
    signal: AbortSignal.timeout(name === 'refresh' ? 45000 : 5000),
  });
  const body = await response.json();
  if (!response.ok && !(response.status === 409 && body.operation === name)) {
    throw new Error(body.error ?? `HTTP ${response.status}`);
  }
  return body;
}

async function waitForAction() {
  for (;;) {
    const state = await get('/api/state');
    if (!state.operation) {
      if (state.phase.state === 'error') throw new Error(state.phase.message);
      return;
    }
    await delay(500);
  }
}

async function main() {
  const flag = process.argv[2];
  if (process.argv.length > 3 || (flag && !['--status', '--stop', '--retrain'].includes(flag))) {
    throw new Error('Usage: bash demo.sh [--status|--stop|--retrain]');
  }
  const connected = await connect();
  if (connected === false) {
    if (flag) throw new Error('Wait for the previous control center to finish the pipeline.');
    openBrowser(frontendUrl);
    console.log(`Reusing the running frontend while Airflow is active. ${frontendUrl}`);
    return;
  }
  if (flag === '--status') {
    const { services, frontend } = await action('refresh');
    for (const service of [...services, frontend]) {
      console.log(`${service.name.padEnd(20)} ${service.state.padEnd(10)} ${service.url}  ${service.detail}`);
    }
    if ([...services, frontend].some(service => service.state !== 'healthy')) process.exitCode = 1;
    return;
  }
  if (flag === '--retrain') {
    await action('start');
    await waitForAction();
    await action('pipeline');
    const submissionDeadline = performance.now() + 60000;
    while (performance.now() < submissionDeadline) {
      const state = await get('/api/state');
      if (state.pipelineRunId) {
        console.log(`Airflow accepted ${state.pipelineRunId}. Follow training at ${frontendUrl}.`);
        return;
      }
      if (!state.pipelineOperation) throw new Error(state.pipelineState ?? 'Pipeline submission did not complete.');
      await delay(500);
    }
    throw new Error(`Airflow submission is still pending. See ${frontendUrl}.`);
  }
  if (flag === '--stop') {
    await action('stop');
    await waitForAction();
    console.log('Infrastructure containers stopped. Existing containers and volumes are retained.');
    return;
  }
  openBrowser(frontendUrl);
  await action('start');
  await waitForAction();
  const state = await get('/api/state');
  console.log(`${state.phase.message} (${((performance.now() - started) / 1000).toFixed(2)} s) ${frontendUrl}`);
  for (const service of state.services) {
    console.log(`${service.name.padEnd(20)} ${service.state.padEnd(10)} ${service.url}`);
  }
  console.log('Grafana uses the admin account and the password in .env.local. Airflow login is managed by its local metadata volume.');
}

main().catch(error => { console.error(error.message); process.exitCode = 1; });
