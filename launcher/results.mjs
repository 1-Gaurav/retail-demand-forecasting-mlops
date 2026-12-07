import { readdir, readFile, stat } from 'node:fs/promises';
import { join } from 'node:path';

const resultFiles = [
  'predictions.csv', 'sku_wise_results.csv', 'model_metrics.csv', 'training_summary.csv',
  'pipeline_health.csv', 'airflow_task_status.csv', 'ray_training_results.csv',
  'mlflow_runs.csv', 'result.txt',
];

export function parseCsv(content) {
  const records = [];
  let row = [];
  let field = '';
  let quoted = false;
  for (let i = 0; i < content.length; i++) {
    const char = content[i];
    if (char === '"') {
      if (quoted && content[i + 1] === '"') {
        field += '"';
        i++;
      } else {
        quoted = !quoted;
      }
    } else if (!quoted && (char === ',' || char === '\n')) {
      row.push(field);
      field = '';
      if (char === '\n') {
        records.push(row);
        row = [];
      }
    } else if (quoted || char !== '\r') {
      field += char;
    }
  }
  if (field || row.length) records.push([...row, field]);
  const header = records.shift() ?? [];
  return records.map(values => Object.fromEntries(header.map((key, i) => [key, values[i] ?? ''])));
}

export function createResults(root) {
  let cache;

  async function latest() {
    const published = join(root, 'results');
    const reportFile = join(published, 'result.txt');
    try {
      const { mtimeMs, size } = await stat(reportFile);
      if (cache?.mtimeMs === mtimeMs && cache.size === size) return cache;
      const report = await readFile(reportFile, 'utf8');
      const runId = report.match(/^Pipeline artifact ID: (airflow_[a-f0-9]{32})\s*$/m)?.[1];
      const airflowRun = report.match(/^Airflow DAG run: (\S+)/m)?.[1];
      if (!runId || !airflowRun) return null;
      const runDir = join(published, runId);
      const summary = parseCsv(await readFile(join(runDir, 'training_summary.csv'), 'utf8'))[0];
      const family = summary?.champion_family;
      const extension = new Map([['xgboost', 'json'], ['prophet', 'joblib'], ['lstm', 'pt']]).get(family);
      if (family && !extension) return null;
      const modelDir = family ? join(runDir, family, 'models') : join(root, 'models', 'parallel', runId);
      const [files, modelFiles, metricsText, predictionsText] = await Promise.all([
        Promise.all(resultFiles.map(async name => ({ name, bytes: (await stat(join(runDir, name))).size }))),
        readdir(modelDir, { withFileTypes: true }),
        readFile(join(runDir, 'model_metrics.csv'), 'utf8'),
        readFile(join(runDir, 'predictions.csv'), 'utf8'),
      ]);
      const metrics = parseCsv(metricsText);
      const rows = parseCsv(predictionsText).map(row => ({
        ...row,
        actual: Number(row.actual_demand?.trim() || row.actual?.trim() || NaN),
        forecast: Number(row.predicted_demand?.trim() || row.predicted?.trim() || NaN),
      }));
      const skus = [...new Set(rows.map(row => row.sku_id))].sort();
      const models = new Set(modelFiles.filter(file => file.isFile()).map(file => file.name));
      if (summary?.run_id !== runId || Number(summary.trained_skus) !== 100 ||
          files.some(file => file.bytes === 0) || skus.length !== 100 ||
          skus.some(sku => !models.has(sku + '.' + (extension ?? 'joblib'))) || rows.length !== 21600 ||
          rows.some(row => row.run_id !== runId || !Number.isFinite(row.actual) || !Number.isFinite(row.forecast)) || metrics.length !== 2) return null;
      cache = { mtimeMs, size, runDir, runId, airflowRun, report, files, summary, metrics, rows, skus };
      return cache;
    } catch (error) {
      if (error.code === 'ENOENT') return null;
      throw error;
    }
  }

  return {
    latest,
    async describe(sku) {
      const result = await latest();
      if (!result) return null;
      const { runId, airflowRun, report, files, summary, metrics, rows, skus } = result;
      const selected = skus.includes(sku) ? sku : skus[0];
      const samples = rows.filter(row => row.sku_id === selected).map(row => ({
        date: row.date, split: row.split, actual: row.actual, forecast: row.forecast,
      }));
      return { runId, airflowRun, report, files, summary, metrics, skus, selected, samples };
    },
    async download() {
      const result = await latest();
      if (!result) return null;
      const { zipSync } = await import('fflate');
      const files = await Promise.all(resultFiles.map(async name => [
        'results/' + name, await readFile(join(result.runDir, name)),
      ]));
      return { filename: result.runId + '.zip', bytes: zipSync(Object.fromEntries(files)) };
    },
  };
}
