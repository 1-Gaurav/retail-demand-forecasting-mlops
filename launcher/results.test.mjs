import assert from 'node:assert/strict';
import { mkdtemp, mkdir, rm, rmdir, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { createResults, parseCsv } from './results.mjs';

test('CSV preserves quoted commas, escaped quotes and CRLF', () => {
  assert.deepEqual(parseCsv('sku,detail\r\nSKU_001,"two, ""quoted""\nlines"\r\nSKU_002,ok'), [
    { sku: 'SKU_001', detail: 'two, "quoted"\nlines' }, { sku: 'SKU_002', detail: 'ok' },
  ]);
});

test('results require a published report and its associated artifacts', async () => {
  const root = await mkdtemp(join(tmpdir(), 'mlops-launcher-'));
  const dir = join(root, 'results');
  await mkdir(dir);
  try {
    const results = createResults(root);
    assert.equal(await results.describe('SKU_001'), null);
    await writeFile(join(dir, 'result.txt'), 'Pipeline artifact ID: ../../private');
    assert.equal(await results.download(), null);
    await writeFile(join(dir, 'result.txt'), 'Airflow DAG run: demo_test\nPipeline artifact ID: airflow_0123456789abcdef0123456789abcdef\n');
    assert.equal(await results.describe('SKU_001'), null);
  } finally {
    await rm(join(dir, 'result.txt'), { force: true });
    await rmdir(dir);
    await rmdir(root);
  }
});

test('results expose finite forecast points for both prediction column formats', async () => {
  const parent = tmpdir();
  const root = await mkdtemp(join(parent, 'mlops-predictions-'));
  assert.ok(root.startsWith(join(parent, 'mlops-predictions-')));
  const runId = 'airflow_0123456789abcdef0123456789abcdef';
  const dir = join(root, 'results', runId);
  const models = join(dir, 'prophet', 'models');
  try {
    await mkdir(models, { recursive: true });
    const skus = Array.from({ length: 100 }, (_, i) => 'SKU_' + String(i + 1).padStart(3, '0'));
    const predictions = ['sku_id,date,split,actual,predicted,actual_demand,predicted_demand,run_id'];
    for (const sku of skus) {
      await writeFile(join(models, sku + '.joblib'), 'fixture');
      for (let i = 0; i < 108; i++) {
        const date = new Date(Date.UTC(2026, 0, i + 1)).toISOString().slice(0, 10);
        predictions.push(`${sku},${date},validation,0,1.5,,,${runId}`);
        predictions.push(`${sku},${date},test,,,2,3.5,${runId}`);
      }
    }
    await Promise.all([
      writeFile(join(root, 'results', 'result.txt'), `Airflow DAG run: demo_test\nPipeline artifact ID: ${runId}\n`),
      writeFile(join(dir, 'predictions.csv'), predictions.join('\n')),
      writeFile(join(dir, 'training_summary.csv'), `run_id,trained_skus,champion_family\n${runId},100,prophet\n`),
      writeFile(join(dir, 'model_metrics.csv'), 'split,mae\nvalidation,1\ntest,2\n'),
      ...['sku_wise_results.csv', 'pipeline_health.csv', 'airflow_task_status.csv',
        'ray_training_results.csv', 'mlflow_runs.csv', 'result.txt'].map(name => writeFile(join(dir, name), 'fixture')),
    ]);
    const result = await createResults(root).describe('SKU_050');
    assert.equal(result.samples.length, 216);
    assert.deepEqual(result.samples.slice(0, 2), [
      { date: '2026-01-01', split: 'validation', actual: 0, forecast: 1.5 },
      { date: '2026-01-01', split: 'test', actual: 2, forecast: 3.5 },
    ]);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
