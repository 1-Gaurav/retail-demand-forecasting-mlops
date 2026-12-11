import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { open, readFile } from 'node:fs/promises';
import { randomBytes } from 'node:crypto';
import { join } from 'node:path';
import { parseEnv } from 'node:util';
import { setTimeout as delay } from 'node:timers/promises';

export const services = [
  { id: 'airflow', name: 'Airflow', role: 'Workflow orchestration', port: 8080, page: '/dags/sku_forecasting_pipeline', probe: '/api/v2/monitor/health' },
  { id: 'ray', name: 'Ray', role: 'Distributed training', port: 8265, page: '/', probe: '/api/v0/nodes' },
  { id: 'mlflow', name: 'MLflow', role: 'Experiments and registry', port: 5000, page: '/#/experiments/1', probe: '/health' },
  { id: 'prometheus', name: 'Prometheus', role: 'Metrics collection', port: 9090, page: '/targets', probe: '/api/v1/targets' },
  { id: 'grafana', name: 'Grafana', role: 'Live observability', port: 3000, page: '/d/local_mlops_overview', probe: '/api/health' },
  { id: 'api', name: 'FastAPI', role: 'Forecast serving', port: 8000, page: '/docs', probe: '/health' },
].map(service => ({
  ...service,
  port: Number(process.env[`MLOPS_${service.id.toUpperCase()}_PORT`] ?? service.port),
}));

const windows = process.platform === 'win32';
const workerMemoryMiB = 640;
const baseMemoryMiB = 2500;

export function planRayWorkers(cpus, memoryBytes, requested = '3') {
  if (!/^\d+$/.test(requested) || !Number.isSafeInteger(Number(requested))) {
    throw new Error('MLOPS_RAY_WORKERS must be a non-negative integer.');
  }
  if (!Number.isInteger(cpus) || cpus < 1 || !Number.isSafeInteger(memoryBytes) || memoryBytes < 1) {
    throw new Error('Docker did not report usable CPU and RAM limits.');
  }
  // Leave RAM for the Ray head, the other services, and the Docker VM during training.
  const memoryMiB = Math.floor(memoryBytes / 1048576);
  const capacity = Math.max(0, Math.min(cpus - 2, Math.floor((memoryMiB - baseMemoryMiB) / workerMemoryMiB)));
  return { cpus, memoryMiB, requested: Number(requested), workers: Math.min(Number(requested), capacity) };
}

export function createInfrastructure(root, log, progress) {
  const children = new Set();
  const desktopRoot = [
    join(process.env.ProgramFiles ?? 'C:/Program Files', 'Docker', 'Docker'),
    join(process.env.LOCALAPPDATA ?? 'C:/', 'Programs', 'DockerDesktop'),
  ].find(path => existsSync(join(path, 'Docker Desktop.exe')));
  const dockerDesktopCli = desktopRoot ? join(desktopRoot, 'resources', 'bin', 'docker.exe') : 'docker.exe';
  const nativeDocker = (...args) => [windows ? dockerDesktopCli : 'docker', ...args];
  const docker = (...args) => process.env.MLOPS_DOCKER_CLI
    ? [process.env.MLOPS_DOCKER_CLI, ...args] : nativeDocker(...args);
  const compose = (...args) => docker('compose', '--env-file', '.env.local', '-f', 'compose.local.yaml', ...args);
  let logFollower;
  let rayPlan;

  async function refreshRayPlan(requested) {
    if (requested === undefined) {
      const path = join(root, '.env.local');
      const file = existsSync(path) ? parseEnv(await readFile(path, 'utf8')) : {};
      requested = file.MLOPS_RAY_WORKERS ?? process.env.MLOPS_RAY_WORKERS ?? '3';
    }
    const { output } = await run(docker('info', '--format', '{{.NCPU}} {{.MemTotal}}'));
    rayPlan = planRayWorkers(...output.trim().split(/\s+/).map(Number), requested);
    process.env.MLOPS_CPU_BUDGET = String(Math.max(2, rayPlan.workers));
    process.env.MLOPS_RAY_HEAD_CPUS = rayPlan.workers ? '0' : '1';
    process.env.MLOPS_RAY_HEAD_MEMORY = rayPlan.workers ? '1100m' : '1400m';
    log(`Docker capacity: ${rayPlan.cpus} CPUs, ${rayPlan.memoryMiB} MiB RAM. Starting ${rayPlan.workers} of ${rayPlan.requested} requested Ray workers.`);
  }

  function headMatches(states) {
    return states.ray?.layout === 'head-v4-' + process.env.MLOPS_RAY_HEAD_CPUS;
  }

  function workersMatch(states) {
    return states.workers.every(worker => worker.layout === 'worker-v3');
  }

  function run(command, { timeout = 30000, live = false, allowFailure = false, env = process.env } = {}) {
    return new Promise((resolve, reject) => {
      const [file, ...args] = command;
      const child = spawn(file, args, { cwd: root, env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
      children.add(child);
      let output = '';
      let errors = '';
      let finished = false;
      const commandName = [file, ...args.slice(0, 4)].join(' ');
      const timer = setTimeout(() => {
        finished = true;
        children.delete(child);
        child.kill();
        child.stdout.destroy();
        child.stderr.destroy();
        if (allowFailure) resolve({ code: 1, output: output.replaceAll('\0', ''), errors: `${commandName} timed out` });
        else reject(new Error(`${commandName} timed out`));
      }, timeout).unref();
      for (const [stream, stderr] of [[child.stdout, false], [child.stderr, true]]) {
        let pending = '';
        stream.setEncoding('utf8');
        stream.on('data', chunk => {
          if (stderr) errors = (errors + chunk).slice(-65536);
          else output = (output + chunk).slice(-1048576);
          if (live) {
            const lines = (pending + chunk).split(/\r?\n/);
            pending = lines.pop().slice(-12000);
            lines.forEach(log);
          }
        });
        stream.on('end', () => { if (live && pending) log(pending); });
      }
      child.once('error', error => {
        clearTimeout(timer);
        children.delete(child);
        if (finished) return;
        finished = true;
        if (allowFailure) resolve({ code: 1, output, errors: error.message });
        else reject(error);
      });
      child.once('close', code => {
        clearTimeout(timer);
        children.delete(child);
        if (finished) return;
        finished = true;
        const detail = (errors.trim() ? errors : output).replaceAll('\0', '').trim().split(/\r?\n/).slice(-6).join(' ');
        if (!allowFailure && code !== 0) {
          reject(new Error(detail || `${commandName} exited with code ${code}`));
        } else {
          resolve({ code: code ?? 1, output: output.replaceAll('\0', ''), errors });
        }
      });
    });
  }

  async function retry(check, timeout, message) {
    const deadline = Date.now() + timeout;
    while (Date.now() < deadline) {
      if (await check()) return;
      await delay(2500);
    }
    throw new Error(typeof message === 'function' ? message() : message);
  }

  async function engineReady() {
    const result = await run(docker('version', '--format', '{{.Server.Os}}'), {
      timeout: 10000,
      allowFailure: true,
    });
    return result.code === 0 && result.output.trim() === 'linux';
  }

  async function prepare() {
    progress('docker', 'Waiting for Docker Desktop and the Linux engine');
    if (windows && !await engineReady()) {
      // Docker Desktop starts its own WSL distribution when using the WSL backend.
      const status = await run([dockerDesktopCli, 'desktop', 'status', '--format', 'json'], { allowFailure: true });
      if (!/"Status"\s*:\s*"running"/i.test(status.output)) {
        log('Starting Docker Desktop');
        const start = await run([dockerDesktopCli, 'desktop', 'start', '--detach'], { allowFailure: true, timeout: 30000 });
        if (start.code !== 0) {
          if (!desktopRoot) throw new Error('Docker Desktop could not start. Check that it is installed and permitted by Windows.');
          const desktop = spawn(join(desktopRoot, 'Docker Desktop.exe'), [], { detached: true, windowsHide: true, stdio: 'ignore' });
          desktop.on('error', error => log(error.message));
          desktop.unref();
        }
      }
    }
    await retry(engineReady, 240000, 'Docker Linux engine is unavailable. Check Docker Desktop and its WSL backend.');
    progress('compose', 'Checking Compose and persisted containers');
    await run(docker('compose', 'version'));
    const envFile = join(root, '.env.local');
    try {
      const file = await open(envFile, 'wx', 0o600);
      try {
        await file.writeFile('GRAFANA_ADMIN_PASSWORD=' + randomBytes(32).toString('hex') + '\n');
      } finally {
        await file.close();
      }
    } catch (error) {
      if (error.code !== 'EEXIST') throw error;
    }
    const variables = await readFile(envFile, 'utf8');
    if (!/^GRAFANA_ADMIN_PASSWORD=.+$/m.test(variables)) {
      throw new Error('.env.local must contain a Grafana admin password.');
    }
  }

  async function containers(timeout = 30000) {
    // Docker can query the Compose project labels directly, without launching the Compose plugin.
    const project = process.env.COMPOSE_PROJECT_NAME ?? 'azure_mlops_local';
    const { output } = await run(docker('ps', '--all', '--filter',
      'label=com.docker.compose.project=' + project, '--format', '{{json .}}'), { timeout });
    const rows = output.trim() ? output.trim().split('\n').map(line => JSON.parse(line)) : [];
    const states = { workers: [] };
    for (const row of rows) {
      const service = /(?:^|,)com\.docker\.compose\.service=([^,]+)/.exec(row.Labels)?.[1];
      if (!service) continue;
      const health = /\((healthy|unhealthy|health: starting)\)/.exec(row.Status)?.[1];
      const record = { ID: row.ID, State: row.State, Health: health?.replace('health: ', ''),
        layout: /(?:^|,)local\.mlops\.ray-layout=([^,]+)/.exec(row.Labels)?.[1] };
      if (service === 'ray-worker') states.workers.push(record);
      else states[service] = record;
    }
    return states;
  }

  async function probe(service) {
    try {
      const url = `http://127.0.0.1:${service.port}`;
      const response = await fetch(url + service.probe, { signal: AbortSignal.timeout(10000) });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      if (service.id === 'airflow') {
        const data = await response.json();
        const unhealthy = ['scheduler', 'dag_processor', 'metadatabase', 'triggerer']
          .filter(key => data[key]?.status !== 'healthy');
        if (unhealthy.length) throw new Error('Airflow reports unhealthy: ' + unhealthy.join(', '));
      } else if (service.id === 'ray') {
        const data = await response.json();
        const nodes = data.data?.result?.result?.filter(node => node.state === 'ALIVE') ?? [];
        if (!nodes.some(node => node.is_head_node)) throw new Error('Ray head is registering');
        const workers = nodes.filter(node => !node.is_head_node).length;
        if (rayPlan && workers !== rayPlan.workers) {
          throw new Error(`Ray has ${workers} of ${rayPlan.workers} worker nodes registered`);
        }
        return { healthy: true, detail: `1 head, ${workers} registered worker nodes` };
      } else if (service.id === 'grafana') {
        if ((await response.json()).database !== 'ok') throw new Error('Grafana database is starting');
      } else if (service.id === 'prometheus') {
        const data = await response.json();
        const jobs = new Set(data.data?.activeTargets?.filter(target => target.health === 'up')
          .map(target => target.labels.job));
        const rayTargets = data.data?.activeTargets?.filter(target => target.labels.job === 'ray') ?? [];
        if (['mlops-api', 'ray', 'prometheus'].some(job => !jobs.has(job))
            || (rayPlan && (rayTargets.length !== rayPlan.workers + 1 || rayTargets.some(target => target.health !== 'up')))) {
          throw new Error('Waiting for configured Prometheus targets to scrape successfully');
        }
      } else {
        await response.body?.cancel();
      }
      return { healthy: true, detail: 'Ready' };
    } catch (error) {
      return { healthy: false, detail: error.message === 'fetch failed' ? 'Endpoint unavailable' : error.message };
    }
  }

  async function health(states) {
    states ??= await containers().catch(() => ({}));
    return Promise.all(services.map(async service => {
      const container = states[service.id];
      const url = `http://localhost:${service.port}${service.page}`;
      if (!container || container.State !== 'running') {
        return { ...service, url, state: container?.State ?? 'unknown', detail: container ? 'Container is stopped' : 'Container unavailable' };
      }
      const endpoint = await probe(service);
      const state = endpoint.healthy && (!container.Health || container.Health === 'healthy')
        ? 'healthy' : container.Health === 'unhealthy' ? 'unhealthy' : 'starting';
      const detail = endpoint.healthy && state !== 'healthy'
        ? 'Container health check: ' + container.Health : endpoint.detail;
      return { ...service, url, state, detail };
    }));
  }

  async function activePipeline(states) {
    if (states.airflow?.State !== 'running') return false;
    const query = [
      "import sqlite3",
      "c = sqlite3.connect('file:/tmp/airflow/airflow.db?mode=ro', uri=True)",
      `print(int(c.execute("SELECT 1 FROM dag_run WHERE state IN ('queued','running') LIMIT 1").fetchone() is not None))`,
    ].join('\n');
    const { output } = await run(docker('exec', states.airflow.ID, 'python', '-c', query));
    if (!/^[01]$/.test(output.trim())) throw new Error('Could not confirm Airflow run state.');
    return output.trim() === '1';
  }

  async function forbidActivePipeline(states) {
    if (await activePipeline(states)) throw new Error('An Airflow run is active. Wait for it to finish before restarting or stopping services.');
  }

  async function ensureImages() {
    const { output } = await run(compose('config', '--format', 'json'));
    const config = JSON.parse(output);
    for (const service of ['airflow', 'mlflow']) {
      const image = config.services[service].image;
      const checked = await run(docker('image', 'inspect', image, '--format', '{{.Id}}'), { allowFailure: true });
      if (checked.code !== 0) {
        if (!/no such (image|object)/i.test(checked.errors + checked.output)) {
          throw new Error(`Docker could not verify the local image for ${service}. Check engine readiness and retry.`);
        }
        progress('images', `Building missing ${service} image with the Docker cache`);
        await run(compose('build', service), { live: true, timeout: 1200000 });
      }
    }
  }

  async function availablePorts(states) {
    const { createServer } = await import('node:net');
    for (const service of services) {
      if (states[service.id]?.State === 'running') continue;
      await new Promise((resolve, reject) => {
        const server = createServer();
        server.once('error', error => reject(new Error(`Port ${service.port} for ${service.name} is unavailable (${error.code}).`)));
        server.listen(service.port, '127.0.0.1', () => server.close(resolve));
      });
    }
  }

  function followLogs() {
    if (logFollower) return;
    const [file, ...args] = compose('logs', '--follow', '--tail', '12', '--no-color');
    const child = spawn(file, args, { cwd: root, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
    logFollower = child;
    children.add(child);
    for (const stream of [child.stdout, child.stderr]) {
      let pending = '';
      stream.setEncoding('utf8');
      stream.on('data', chunk => {
        const lines = (pending + chunk).split(/\r?\n/);
        pending = lines.pop().slice(-12000);
        lines.forEach(log);
      });
    }
    child.once('error', error => log(error.message));
    child.once('close', () => {
      children.delete(child);
      if (logFollower === child) logFollower = undefined;
    });
  }

  async function start(restart = false, onHealth = () => {}, requestedWorkers) {
    let states = !restart && existsSync(join(root, '.env.local'))
      ? await containers(10000).catch(() => null) : null;
    let currentHealth = [];
    if (states) await refreshRayPlan(requestedWorkers);
    if (states && headMatches(states) && workersMatch(states) && states.workers.length === rayPlan.workers
        && states.workers.every(worker => worker.State === 'running')
        && services.every(service => states[service.id]?.State === 'running')) {
      progress('compose', 'Checking the running project containers');
      currentHealth = await health(states);
      onHealth(currentHealth);
      if (currentHealth.every(service => service.state === 'healthy')) {
        log('Reusing running service and worker containers');
        followLogs();
        return;
      }
    }
    await prepare();
    if (!states) {
      states = await containers();
      await refreshRayPlan(requestedWorkers);
    }
    if (!restart && await activePipeline(states)) {
      currentHealth = await health(states);
      onHealth(currentHealth);
      followLogs();
      return true;
    }
    if (restart) {
      await forbidActivePipeline(states);
      progress('restart', 'Stopping project services and preserving their volumes');
      await run(compose('stop', '--timeout', '30'), { live: true, timeout: 240000 });
      states = await containers();
    }
    await availablePorts(states);
    await ensureImages();
    const scale = ['--scale', `ray-worker=${rayPlan.workers}`];
    if (!headMatches(states) || !workersMatch(states) || states.workers.length !== rayPlan.workers) {
      await forbidActivePipeline(states);
      if ((states.ray && !headMatches(states)) || !workersMatch(states)) {
        progress('ray', 'Applying Ray node resource limits');
        if (states.workers.some(worker => worker.State === 'running')) {
          await run(compose('stop', 'ray-worker'), { timeout: 120000 });
        }
        await run(compose('up', '-d', '--no-build', ...scale, 'ray', 'ray-worker'), { live: true, timeout: 600000 });
        states = await containers();
      }
    }
    const unhealthy = services.filter(({ id }) => states[id]?.State === 'running' && states[id].Health === 'unhealthy');
    if (!restart && unhealthy.length) {
      await forbidActivePipeline(states);
      progress('services', 'Restarting unhealthy services: ' + unhealthy.map(service => service.name).join(', '));
      await run(compose('restart', '--no-deps', '--timeout', '30', ...unhealthy.map(service => service.id)),
        { live: true, timeout: 240000 });
    }
    progress('services', `Starting project services and ${rayPlan.workers} Ray worker nodes`);
    await run(compose('up', '-d', '--no-build', ...scale),
      { live: true, timeout: 600000 });
    followLogs();
    progress('health', 'Verifying container and application readiness');
    const verifyHealth = async () => {
      currentHealth = await health();
      onHealth(currentHealth);
      return currentHealth.every(service => service.state === 'healthy');
    };
    const failedServices = () => currentHealth.filter(service => service.state !== 'healthy')
      .map(service => `${service.name} (${service.detail})`).join(', ');
    await retry(verifyHealth, 180000, () => 'Services still starting or unhealthy: ' + failedServices());
  }

  async function stop() {
    if (!await engineReady()) throw new Error('Docker Linux engine is unavailable.');
    await forbidActivePipeline(await containers());
    progress('stop', 'Stopping project containers');
    await run(compose('stop', '--timeout', '30'), { live: true, timeout: 240000 });
    logFollower?.kill();
  }

  async function pipeline() {
    const states = await containers();
    if (await activePipeline(states)) throw new Error('An Airflow pipeline is already queued or running.');
    const healthRows = await health(states);
    if (healthRows.some(service => service.state !== 'healthy')) throw new Error('Start the services before running the pipeline.');
    if (states.workers.filter(worker => worker.State === "running").length < 2) {
      throw new Error("Parallel training requires at least two Ray workers. Check Docker CPU and memory capacity.");
    }
    const [cli] = docker();
    const python = process.env.MLOPS_PYTHON ?? (windows ? 'python' : 'python3');
    await run([python, 'scripts/run_local_demo.py', 'retrain'], {
      live: true, timeout: 4 * 60 * 60 * 1000,
      env: {
        ...process.env, PYTHONUTF8: '1',
        MLOPS_DOCKER_CLI: cli, MLOPS_AIRFLOW_CONTAINER: states.airflow.ID,
        MLOPS_RAY_EXPECTED_WORKERS: String(rayPlan?.workers ?? states.workers.length),
      },
    });
  }

  return {
    start, stop, pipeline, health, run,
    close() { children.forEach(child => child.kill()); },
  };
}
